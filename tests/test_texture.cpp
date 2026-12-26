/**
 * Tests for textures and materials: the pixel derivatives the fill loop gives textured shaders, mip levels,
 * the samplers and level selection, mtl and usemtl parsing, loading materials from disk, the mesh build with
 * materials, which way up a texture ends up on screen, and cutouts: the holes they leave in the image and in
 * shadow maps.
 */

#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/texture_sample.hpp"
#include "test_common.hpp"
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using openrast::simd::pixel_rect_t;
using openrast::simd::raster_triangle_t;

namespace {

constexpr float CREASE = 1.0471976f;

float lane(const __m256 v, const int i) {
    alignas(32) float out[8];
    _mm256_store_ps(out, v);
    return out[i];
}

uint32_t channel(const uint32_t texel, const int c) { return (texel >> (c * 8)) & 0xFF; }

bool contains(const std::vector<std::string> &lines, const char *part) {
    for (const std::string &line : lines) {
        if (line.find(part) != std::string::npos) return true;
    }
    return false;
}

image_t random_image(const uint32_t w, const uint32_t h, const uint32_t seed) {
    std::mt19937 rng(seed);
    image_t image;
    image.width = w;
    image.height = h;
    image.pixels.resize(static_cast<size_t>(w) * h);
    for (uint32_t &p : image.pixels) p = rng();
    return image;
}

// ---- derivatives ----

/**
 * @brief writes one float per pixel: a varying or its derivative along x or y.
 *        varying 0 is a decoy, the derivatives are asked for 1 and 2
 */
struct derivative_probe_t {
    static constexpr int VARYINGS = 3;
    static constexpr int DERIVATIVE_FIRST = 1;
    static constexpr int DERIVATIVES = 2;
    int varying; // 0 or 1, counted from DERIVATIVE_FIRST
    int what;    // 0 the value, 1 d/dx, 2 d/dy

    __m256i shade(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        const __m256 out = what == 0 ? var[DERIVATIVE_FIRST + varying] : (what == 1 ? ddx[varying] : ddy[varying]);
        return _mm256_castps_si256(out);
    }
};

/**
 * @brief perspective correct value at screen position (sx, sy) in double: screen space barycentrics weighted by 1 / w
 */
double reference_varying(const float *x, const float *y, const float *w, const float *v, const double sx, const double sy) {
    const double d = (double(x[1]) - x[0]) * (double(y[2]) - y[0]) - (double(y[1]) - y[0]) * (double(x[2]) - x[0]);
    const double b1 = ((sx - x[0]) * (double(y[2]) - y[0]) - (sy - y[0]) * (double(x[2]) - x[0])) / d;
    const double b2 = ((double(x[1]) - x[0]) * (sy - y[0]) - (double(y[1]) - y[0]) * (sx - x[0])) / d;
    const double b0 = 1.0 - b1 - b2;
    return (b0 * v[0] / w[0] + b1 * v[1] / w[1] + b2 * v[2] / w[2]) / (b0 / w[0] + b1 / w[1] + b2 / w[2]);
}

/**
 * @brief the analytic derivatives of the fill loop against central differences of the exact interpolation
 */
void test_derivatives(const char *name, const uint32_t W, const uint32_t H, const float (&px)[3], const float (&py)[3], const float (&w)[3]) {
    buffers_t buf(W, H);
    const float u[3] = {0.1f, 2.5f, -1.0f};
    const float v[3] = {7.0f, 3.0f, 11.0f};

    float x[3], y[3];
    raster_triangle_t<derivative_probe_t::VARYINGS> tri{};
    for (int k = 0; k < 3; ++k) {
        x[k] = openrast::simd::snap_to_subpixel(px[k]);
        y[k] = openrast::simd::snap_to_subpixel(py[k]);
        tri.x[k] = x[k];
        tri.y[k] = y[k];
        tri.z[k] = 0.5f;
        tri.inv_w[k] = 1.0f / w[k];
        tri.var[k][0] = 1000.0f * static_cast<float>(k + 1); // changes fast, taking its derivative by mistake shows
        tri.var[k][1] = u[k];
        tri.var[k][2] = v[k];
    }

    const double area = openrast::simd::triangle_area_exact(x[0], y[0], x[1], y[1], x[2], y[2]);
    pixel_rect_t bounds;
    openrast::simd::triangle_pixel_bounds(x[0], y[0], x[1], y[1], x[2], y[2], buf.rect(), &bounds);

    const char *what_names[3] = {"value", "d/dx", "d/dy"};
    const double h = 1e-3;
    for (int varying = 0; varying < 2; ++varying) {
        const float *values = varying == 0 ? u : v;
        for (int what = 0; what < 3; ++what) {
            buf.clear();
            openrast::simd::fill_triangle_shaded(buf.fb, buf.db, tri, static_cast<float>(area), bounds, derivative_probe_t{varying, what});

            int checked = 0;
            double worst = 0.0;
            double largest = 0.0;
            for (uint32_t row = 0; row < H; ++row) {
                for (uint32_t col = 0; col < W; ++col) {
                    if (buf.db->buffer[row * W + col] == INFINITY) continue;
                    const double sx = col + 0.5;
                    const double sy = row + 0.5;
                    double expected = reference_varying(x, y, w, values, sx, sy);
                    if (what == 1) {
                        expected = (reference_varying(x, y, w, values, sx + h, sy) - reference_varying(x, y, w, values, sx - h, sy)) / (2.0 * h);
                    } else if (what == 2) {
                        expected = (reference_varying(x, y, w, values, sx, sy + h) - reference_varying(x, y, w, values, sx, sy - h)) / (2.0 * h);
                    }

                    float got;
                    std::memcpy(&got, &buf.fb->buffer[row * W + col], sizeof(got));
                    worst = std::max(worst, std::fabs(got - expected));
                    largest = std::max(largest, std::fabs(expected));
                    ++checked;
                }
            }

            CHECK(checked > 1000, "%s: only %d pixels drawn", name, checked);
            CHECK(largest > 1e-3, "%s: %s of varying %d is 0 everywhere, the test proves nothing", name, what_names[what], varying);
            CHECK(worst <= 1e-5 * largest, "%s: %s of varying %d off by %g, largest value %g", name, what_names[what], varying, worst, largest);
        }
    }
}

// ---- level selection ----

void test_fast_log2() {
    float worst_power = 0.0f;
    for (int e = -120; e <= 120; ++e) {
        worst_power = std::max(worst_power, std::fabs(lane(fast_log2(_mm256_set1_ps(std::ldexp(1.0f, e))), 0) - static_cast<float>(e)));
    }
    CHECK(worst_power == 0.0f, "fast_log2: off by %g for a power of two", worst_power);

    double worst = 0.0;
    for (int i = 0; i < 300000; ++i) {
        const float x = std::ldexp(1.0f + static_cast<float>(i) / 300000.0f, i % 61 - 30);
        worst = std::max(worst, std::fabs(lane(fast_log2(_mm256_set1_ps(x)), 0) - std::log2(static_cast<double>(x))));
    }
    CHECK(worst < 0.001, "fast_log2: off by up to %g", worst);
}

void test_lod() {
    texture_t t;
    t.width = 256;
    t.height = 128;

    struct lod_case_t {
        float dudx, dvdx, dudy, dvdy;
        double expected;
    };
    const lod_case_t cases[8] = {
        {1.0f / 256, 0.0f, 0.0f, 1.0f / 128, 0.0},        // one texel per pixel
        {4.0f / 256, 0.0f, 0.0f, 1.0f / 128, 2.0},        // 4 texels per pixel along x
        {1.0f / 256, 0.0f, 0.0f, 8.0f / 128, 3.0},        // the axis with more texels counts
        {3.0f / 256, 4.0f / 128, 0.0f, 0.0f, std::log2(5.0)}, // 3 and 4 texels diagonally are 5
        {-2.0f / 256, 0.0f, 0.0f, -2.0f / 128, 1.0},      // the direction doesn't matter
        {0.5f / 256, 0.0f, 0.0f, 0.25f / 128, -1.0},      // magnified
        {0.0f, 1.0f / 128, 1.0f / 256, 0.0f, 0.0},        // texture turned by 90 degrees
        {0.0f, 0.0f, 0.0f, 0.0f, -1000.0},                // no change at all, far below level 0
    };

    alignas(32) float dudx[8], dvdx[8], dudy[8], dvdy[8];
    for (int i = 0; i < 8; ++i) {
        dudx[i] = cases[i].dudx;
        dvdx[i] = cases[i].dvdx;
        dudy[i] = cases[i].dudy;
        dvdy[i] = cases[i].dvdy;
    }
    const __m256 lod = texture_lod(t, _mm256_load_ps(dudx), _mm256_load_ps(dvdx), _mm256_load_ps(dudy), _mm256_load_ps(dvdy));
    for (int i = 0; i < 7; ++i) {
        CHECK(std::fabs(lane(lod, i) - cases[i].expected) < 0.001, "lod: case %d is %g, expected %g", i, lane(lod, i), cases[i].expected);
    }
    CHECK(lane(lod, 7) < -50.0f, "lod: no change gives %g", lane(lod, 7));
}

// ---- mip levels ----

/**
 * @brief texel (x, y) of a level made from src, the area weighted average of what it covers, in double
 */
double reference_box(const uint32_t *src, const uint32_t sw, const uint32_t sh, const uint32_t dw, const uint32_t dh,
                     const uint32_t x, const uint32_t y, const int c) {
    const double x0 = static_cast<double>(x) * sw / dw;
    const double x1 = static_cast<double>(x + 1) * sw / dw;
    const double y0 = static_cast<double>(y) * sh / dh;
    const double y1 = static_cast<double>(y + 1) * sh / dh;
    double sum = 0.0;
    double area = 0.0;
    for (uint32_t j = static_cast<uint32_t>(y0); j < std::ceil(y1); ++j) {
        for (uint32_t i = static_cast<uint32_t>(x0); i < std::ceil(x1); ++i) {
            const double weight = (std::min(x1, i + 1.0) - std::max(x0, static_cast<double>(i))) *
                                  (std::min(y1, j + 1.0) - std::max(y0, static_cast<double>(j)));
            sum += weight * channel(src[static_cast<size_t>(j) * sw + i], c);
            area += weight;
        }
    }
    return sum / area;
}

void test_mip_levels() {
    struct size_case_t {
        uint32_t w, h;
        int levels;
    };
    const size_case_t sizes[] = {{1, 1, 1}, {2, 1, 2}, {5, 3, 3}, {8, 4, 4}, {37, 23, 6}, {3, 1, 2}, {1, 7, 3}, {64, 2, 7}, {6, 10, 4}};

    for (const size_case_t &size : sizes) {
        const image_t image = random_image(size.w, size.h, size.w * 1000 + size.h);
        const texture_t t = texture_build(image);

        CHECK(t.levels == size.levels, "mips %ux%u: %d levels, expected %d", size.w, size.h, t.levels, size.levels);
        CHECK(t.width == size.w && t.height == size.h, "mips %ux%u: size %ux%u", size.w, size.h, t.width, t.height);
        CHECK(std::equal(image.pixels.begin(), image.pixels.end(), t.texels.begin()), "mips %ux%u: level 0 isn't the image", size.w, size.h);

        size_t offset = 0;
        int wrong = 0;
        for (int level = 0; level < t.levels; ++level) {
            const uint32_t lw = level == 0 ? size.w : std::max(1, t.level_width[level - 1] / 2);
            const uint32_t lh = level == 0 ? size.h : std::max(1, t.level_height[level - 1] / 2);
            CHECK(t.level_width[level] == static_cast<int32_t>(lw) && t.level_height[level] == static_cast<int32_t>(lh) &&
                      t.level_offset[level] == static_cast<int32_t>(offset),
                  "mips %ux%u: level %d is %dx%d at %d, expected %ux%u at %zu", size.w, size.h, level, t.level_width[level],
                  t.level_height[level], t.level_offset[level], lw, lh, offset);
            offset += static_cast<size_t>(lw) * lh;
            if (level == 0) continue;

            // every level from the one before it
            const uint32_t *src = &t.texels[static_cast<size_t>(t.level_offset[level - 1])];
            const uint32_t *dst = &t.texels[static_cast<size_t>(t.level_offset[level])];
            const uint32_t sw = static_cast<uint32_t>(t.level_width[level - 1]);
            const uint32_t sh = static_cast<uint32_t>(t.level_height[level - 1]);
            for (uint32_t y = 0; y < lh; ++y) {
                for (uint32_t x = 0; x < lw; ++x) {
                    for (int c = 0; c < 4; ++c) {
                        const double expected = reference_box(src, sw, sh, lw, lh, x, y, c);
                        const double got = channel(dst[static_cast<size_t>(y) * lw + x], c);
                        // rounding can go either way when the exact value is right at .5
                        const bool tie = std::fabs(expected - std::floor(expected) - 0.5) < 1e-4;
                        wrong += tie ? std::fabs(got - expected) > 0.5001 : got != std::floor(expected + 0.5);
                    }
                }
            }
        }
        CHECK(offset == t.texels.size(), "mips %ux%u: %zu texels, the levels need %zu", size.w, size.h, t.texels.size(), offset);
        CHECK(wrong == 0, "mips %ux%u: %d channels differ from the area average", size.w, size.h, wrong);
    }

    // white last column: the old 2 x 2 average dropped it
    image_t edge;
    edge.width = 5;
    edge.height = 1;
    edge.pixels = {0, 0, 0, 0, 0xFFFFFFFFu};
    const texture_t t = texture_build(edge);
    CHECK(t.texels[6] == 0x66666666u, "mips: texel covering the white column is %08x, expected 66666666", t.texels[6]);

    const texture_t white = texture_white();
    CHECK(white.levels == 1 && white.width == 1 && white.texels.size() == 1 && white.texels[0] == 0xFFFFFFFFu, "mips: white texture is wrong");
    const texture_t empty = texture_build(image_t{});
    CHECK(empty.levels == 1 && empty.texels.size() == 1, "mips: an empty image has to give a usable texture");

    image_t wide;
    wide.width = 16384;
    wide.height = 1;
    wide.pixels.assign(16384, 0xFF102030u);
    const texture_t big = texture_build(wide);
    CHECK(big.levels == 15 && big.level_width[14] == 1 && big.texels.back() == 0xFF102030u,
          "mips: 16384 x 1 has %d levels, last texel %08x", big.levels, big.texels.back());
}

// ---- samplers ----

/**
 * @brief bilinear filtering of one channel as the sampler should do it, in double
 */
double reference_bilinear(const texture_t &t, const int level, const double u, const double v, const int c) {
    const int w = t.level_width[level];
    const int h = t.level_height[level];
    const uint32_t *texels = &t.texels[static_cast<size_t>(t.level_offset[level])];
    const double x = u * w - 0.5;
    const double y = v * h - 0.5;
    const double x_floor = std::floor(x);
    const double y_floor = std::floor(y);
    const int x0 = static_cast<int>(x_floor);
    const int y0 = static_cast<int>(y_floor);
    const double fx = x - x_floor;
    const double fy = y - y_floor;

    const auto at = [&](int i, int j) {
        i = ((i % w) + w) % w;
        j = ((j % h) + h) % h;
        return static_cast<double>(channel(texels[static_cast<size_t>(j) * w + i], c));
    };
    const double top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    const double bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    return top * (1.0 - fy) + bottom * fy;
}

double texel_channel(const texel8_t &t, const int lane_index, const int c) {
    return lane(c == 2 ? t.r : (c == 1 ? t.g : t.b), lane_index);
}

void test_wrap() {
    alignas(32) const float in[8] = {0.25f, 1.0f, -0.25f, -1e-9f, 7.5f, NAN, INFINITY, -INFINITY};
    const float expected[8] = {0.25f, 0.0f, 0.75f, 1.0f, 0.5f, 0.0f, 0.0f, 0.0f};
    const __m256 out = texture_wrap(_mm256_load_ps(in));
    for (int i = 0; i < 8; ++i) {
        CHECK(lane(out, i) == expected[i], "wrap: %g gives %g, expected %g", in[i], lane(out, i), expected[i]);
    }
}

void test_samplers() {
    const texture_t t = texture_build(random_image(37, 23, 99));
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> coord(-3.0f, 4.0f);
    std::uniform_real_distribution<float> lod_dist(-1.0f, static_cast<float>(t.levels) + 0.5f);

    // the edges and texel centers of level 0 show up on purpose
    const float special[] = {0.0f, 1.0f, -1e-9f, 0.5f / 37.0f, 1.0f - 0.5f / 37.0f, 0.5f / 23.0f, 18.0f / 37.0f, -0.0f};

    int nearest_wrong = 0;
    double worst_bilinear = 0.0;
    double worst_trilinear = 0.0;
    for (int round = 0; round < 3000; ++round) {
        alignas(32) float us[8], vs[8], lods[8];
        alignas(32) int32_t levels[8];
        for (int i = 0; i < 8; ++i) {
            us[i] = round % 3 == 0 ? special[(i + round / 3) % 8] : coord(rng);
            vs[i] = round % 5 == 0 ? special[(i * 3 + round / 5) % 8] : coord(rng);
            levels[i] = static_cast<int32_t>(rng() % static_cast<uint32_t>(t.levels));
            lods[i] = lod_dist(rng);
        }
        const __m256 u = texture_wrap(_mm256_load_ps(us));
        const __m256 v = texture_wrap(_mm256_load_ps(vs));

        const texel8_t nearest = texture_sample_nearest(t, u, v);
        const texel8_t bilinear = texture_sample_bilinear(t, u, v, _mm256_load_si256(reinterpret_cast<const __m256i *>(levels)));
        const texel8_t trilinear = texture_sample_trilinear(t, u, v, _mm256_load_ps(lods));

        for (int i = 0; i < 8; ++i) {
            const float uw = lane(u, i);
            const float vw = lane(v, i);
            // same float products as the sampler, the texel borders are exact there
            const int x = std::min(static_cast<int>(uw * 37.0f), 36);
            const int y = std::min(static_cast<int>(vw * 23.0f), 22);
            const uint32_t texel = t.texels[static_cast<size_t>(y) * 37 + x];

            const float lod = std::min(std::max(lods[i], 0.0f), static_cast<float>(t.levels - 1));
            const int level0 = static_cast<int>(lod);
            const int level1 = std::min(level0 + 1, t.levels - 1);
            const double fraction = lod - level0;

            for (int c = 0; c < 3; ++c) {
                nearest_wrong += texel_channel(nearest, i, c) != channel(texel, c);
                worst_bilinear = std::max(worst_bilinear, std::fabs(texel_channel(bilinear, i, c) - reference_bilinear(t, levels[i], uw, vw, c)));

                const double near = reference_bilinear(t, level0, uw, vw, c);
                const double far = reference_bilinear(t, level1, uw, vw, c);
                worst_trilinear = std::max(worst_trilinear, std::fabs(texel_channel(trilinear, i, c) - (near + (far - near) * fraction)));
            }
        }
    }
    CHECK(nearest_wrong == 0, "nearest: %d channels wrong", nearest_wrong);
    CHECK(worst_bilinear < 0.01, "bilinear: off by %g", worst_bilinear);
    CHECK(worst_trilinear < 0.01, "trilinear: off by %g", worst_trilinear);
}

/**
 * @return whether all channels of all lanes have the same bits, but for the lanes in skip
 */
template <typename Texel>
bool same_bits(const Texel &a, const Texel &b, const int skip = -1) {
    constexpr size_t COUNT = sizeof(Texel) / sizeof(uint32_t);
    uint32_t x[COUNT], y[COUNT];
    std::memcpy(x, &a, sizeof(Texel));
    std::memcpy(y, &b, sizeof(Texel));
    for (size_t i = 0; i < COUNT; ++i) {
        if (static_cast<int>(i % 8) != skip && x[i] != y[i]) return false;
    }
    return true;
}

/**
 * @brief how often a sampler gave other bits than another way to the same texels
 */
struct shortcut_t {
    int bilinear = 0, trilinear = 0, white = 0;
};

/**
 * @brief both ways for 8 places in one mip level
 * @param lods all in that level
 * @param other_level a lod in another one
 * @param moved the lane that gets it
 */
template <typename Texel, bool Repeats>
void compare_shortcuts(const texture_t &t, const __m256 u, const __m256 v, const int level, const float *lods, const float other_level, const int moved, shortcut_t *wrong) {
    wrong->bilinear += !same_bits(texture_sample_bilinear<Texel, Repeats>(t, u, v, level), texture_sample_bilinear<Texel, Repeats>(t, u, v, _mm256_set1_epi32(level)));
    if (t.levels == 1) return;
    // a lane that needs another level sends all of them the long way
    alignas(32) float mixed[8];
    std::copy(lods, lods + 8, mixed);
    mixed[moved] = other_level;
    wrong->trilinear += !same_bits(texture_sample_trilinear<Texel, Repeats>(t, u, v, _mm256_load_ps(lods)), texture_sample_trilinear<Texel, Repeats>(t, u, v, _mm256_load_ps(mixed)), moved);
}

/**
 * @brief pixels next to each other look into the same mip level and mostly not past its edges, which the samplers do with less
 *        work. that gives the same bits as the way that is right for all pixels: for textures of all shapes, in the middle,
 *        across the edges and for coordinates that aren't even in the texture
 */
void test_sampler_shortcuts() {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> share(0.0f, 1.0f), wide(-0.5f, 1.5f);
    const uint32_t sizes[][2] = {{1, 1}, {1, 7}, {9, 1}, {2, 2}, {3, 2}, {2, 5}, {5, 16}, {37, 23}, {64, 64}, {256, 1}, {200, 3}};
    const float strange[] = {0.0f, 1.0f, -0.0f, NAN, INFINITY, -INFINITY, 1e30f, -1e30f, 4e7f, -3.0f, 1.0000001f, -1e-9f};
    shortcut_t wrong;
    int middle = 0, edge = 0;
    for (const auto &size : sizes) {
        texture_t t = texture_build(random_image(size[0], size[1], 5 + size[0]));
        for (int round = 0; round < 1500; ++round) {
            // the big ones more often, in the small ones hardly any place is far from an edge
            const uint32_t levels = static_cast<uint32_t>(t.levels);
            const int level = static_cast<int>(std::min({rng() % levels, rng() % levels, rng() % levels}));
            const float w = static_cast<float>(t.level_width[level]), h = static_cast<float>(t.level_height[level]);
            alignas(32) float us[8], vs[8], lods[8];
            // a row of pixels less than a quarter of a texel or up to 1.5 texels apart, any places, or strange numbers
            const int kind = round % 8;
            const float reach = kind < 3 ? 0.15f : 1.0f;
            const float u0 = share(rng), v0 = share(rng), step_u = reach * wide(rng) / w, step_v = reach * wide(rng) / h;
            const bool all_blend = round % 3 != 0;
            for (int i = 0; i < 8; ++i) {
                us[i] = kind < 5 ? u0 + step_u * static_cast<float>(i) : share(rng);
                vs[i] = kind < 5 ? v0 + step_v * static_cast<float>(i) : share(rng);
                if (kind == 7 && rng() % 4 == 0) us[i] = strange[rng() % 12];
                if (kind == 7 && rng() % 4 == 0) vs[i] = strange[rng() % 12];
                // the next bigger number would be the next level
                lods[i] = static_cast<float>(level) + (all_blend ? std::min(share(rng), 0.9999f) : 0.0f);
            }
            // too far away for an int in all lanes
            if (kind == 7 && round / 8 % 4 == 1) std::fill(us, us + 8, 1e30f);
            if (kind == 7 && round / 8 % 4 == 2) std::fill(vs, vs + 8, 1e30f);
            if (level == 0 && round % 5 == 0) lods[rng() % 8] = round % 2 ? -3.0f : NAN;
            __m256 u = _mm256_load_ps(us), v = _mm256_load_ps(vs);
            if (kind != 7) {
                u = texture_wrap(u);
                v = texture_wrap(v);
                bool inside = true;
                for (int i = 0; i < 8; ++i) {
                    const float x = lane(u, i) * w - 0.5f, y = lane(v, i) * h - 0.5f;
                    inside &= x >= 0.0f && x < w - 1.0f && y >= 0.0f && y < h - 1.0f;
                }
                ++(inside ? middle : edge);
            }

            const int other = (level + 1 + static_cast<int>(rng() % static_cast<uint32_t>(std::max(t.levels - 1, 1)))) % t.levels;
            const float other_level = static_cast<float>(other) + 0.5f * share(rng);
            const int moved = static_cast<int>(rng() % 8);
            compare_shortcuts<texel8_t, true>(t, u, v, level, lods, other_level, moved, &wrong);
            compare_shortcuts<alpha8_t, true>(t, u, v, level, lods, other_level, moved, &wrong);
            compare_shortcuts<alpha_slope8_t, true>(t, u, v, level, lods, other_level, moved, &wrong);
            t.sampler.wrap_u = static_cast<texture_wrap_t>(rng() % WRAP_COUNT);
            t.sampler.wrap_v = static_cast<texture_wrap_t>(rng() % WRAP_COUNT);
            compare_shortcuts<texel8_t, false>(t, u, v, level, lods, other_level, moved, &wrong);
            compare_shortcuts<alpha8_t, false>(t, u, v, level, lods, other_level, moved, &wrong);
            compare_shortcuts<alpha_slope8_t, false>(t, u, v, level, lods, other_level, moved, &wrong);

            if (t.levels == 1) {
                // one texel is all there is, whatever the filter
                const __m256 d[2] = {_mm256_set1_ps(0.1f), _mm256_set1_ps(0.3f)};
                const texel8_t expected = texture_sample_nearest(t, u, v);
                for (int filter = 0; filter < FILTER_COUNT; ++filter) wrong.white += !same_bits(texture_sample(t, static_cast<texture_filter_t>(filter), u, v, d, d), expected);
            }
        }
    }
    CHECK(wrong.bilinear == 0, "one level: bilinear has other bits %d times", wrong.bilinear);
    CHECK(wrong.trilinear == 0, "one level: trilinear has other bits %d times", wrong.trilinear);
    CHECK(wrong.white == 0, "one texel: %d lookups give something else", wrong.white);
    CHECK(middle > 1500 && edge > 1500, "one level: %d times in the middle, %d times across an edge", middle, edge);
}

/**
 * @brief trilinear filtering of one channel in double, the lod clamped like the sampler does it
 */
double reference_trilinear(const texture_t &t, double lod, const double u, const double v, const int c) {
    lod = std::min(std::max(lod, 0.0), static_cast<double>(t.levels - 1));
    const int level0 = static_cast<int>(lod);
    const int level1 = std::min(level0 + 1, t.levels - 1);
    const double near = reference_bilinear(t, level0, u, v, c);
    return near + (reference_bilinear(t, level1, u, v, c) - near) * (lod - level0);
}

/**
 * @brief anisotropic filtering: how many samples, from which level and along which axis, for footprints of known
 *        shape; the samples against trilinear ones in double; one sample is exactly trilinear; and derivatives that
 *        are 0, nan or infinite get one sample and a color that makes sense
 */
void test_anisotropic() {
    const texture_t t = texture_build(random_image(64, 64, 7));
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> angle_dist(0.0, 6.283185307179586);
    std::uniform_real_distribution<float> coord(-2.0f, 3.0f);
    // long axis / short axis, away from whole numbers so that rounding errors can't change the count
    const double ratios[] = {1.3, 1.9, 3.3, 3.9, 7.2, 7.8, 15.4, 40.0};

    int wrong_counts = 0;
    int wrong_axes = 0;
    double worst_lod = 0.0;
    double worst_color = 0.0;
    for (int round = 0; round < 400; ++round) {
        alignas(32) float us[8], vs[8], dudx[8], dvdx[8], dudy[8], dvdy[8];
        int expected_count[8];
        double expected_lod[8];
        bool x_is_major[8];
        for (int i = 0; i < 8; ++i) {
            const double ratio = ratios[(round + i) % 8];
            const double length = std::ldexp(0.75, static_cast<int>(rng() % 7)); // the long axis, 0.75 to 48 texels
            const double angle = angle_dist(rng);
            // the long axis at angle, the short one across it, as steps of u and v of the 64 x 64 texture
            const float long_u = static_cast<float>(length * std::cos(angle) / 64.0);
            const float long_v = static_cast<float>(length * std::sin(angle) / 64.0);
            const float short_u = static_cast<float>(-length / ratio * std::sin(angle) / 64.0);
            const float short_v = static_cast<float>(length / ratio * std::cos(angle) / 64.0);
            x_is_major[i] = rng() % 2 == 0;
            dudx[i] = x_is_major[i] ? long_u : short_u;
            dvdx[i] = x_is_major[i] ? long_v : short_v;
            dudy[i] = x_is_major[i] ? short_u : long_u;
            dvdy[i] = x_is_major[i] ? short_v : long_v;
            expected_count[i] = std::min(static_cast<int>(std::ceil(ratio)), TEXTURE_MAX_ANISOTROPY);
            expected_lod[i] = std::log2(std::max(length / expected_count[i], length / ratio));
            us[i] = coord(rng);
            vs[i] = coord(rng);
        }
        const __m256 u = texture_wrap(_mm256_load_ps(us));
        const __m256 v = texture_wrap(_mm256_load_ps(vs));
        const anisotropy8_t a = texture_anisotropy(t, _mm256_load_ps(dudx), _mm256_load_ps(dvdx), _mm256_load_ps(dudy), _mm256_load_ps(dvdy));
        const texel8_t s = texture_sample_anisotropic(t, u, v, _mm256_load_ps(dudx), _mm256_load_ps(dvdx), _mm256_load_ps(dudy), _mm256_load_ps(dvdy));

        for (int i = 0; i < 8; ++i) {
            const int count = static_cast<int>(lane(a.count, i));
            wrong_counts += count != expected_count[i];
            wrong_axes += lane(a.axis_u, i) != (x_is_major[i] ? dudx[i] : dudy[i]) || lane(a.axis_v, i) != (x_is_major[i] ? dvdx[i] : dvdy[i]);
            worst_lod = std::max(worst_lod, std::fabs(lane(a.lod, i) - expected_lod[i]));
            // the samples it should have taken with that count, level and axis, in double
            for (int c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (int k = 0; k < count; ++k) {
                    const double offset = (k + 0.5) / count - 0.5;
                    double su = lane(u, i) + offset * lane(a.axis_u, i);
                    double sv = lane(v, i) + offset * lane(a.axis_v, i);
                    su -= std::floor(su);
                    sv -= std::floor(sv);
                    sum += reference_trilinear(t, lane(a.lod, i), su, sv, c);
                }
                worst_color = std::max(worst_color, std::fabs(texel_channel(s, i, c) - sum / count));
            }
        }
    }
    CHECK(wrong_counts == 0, "anisotropic: %d footprints got the wrong number of samples", wrong_counts);
    CHECK(wrong_axes == 0, "anisotropic: %d footprints got the wrong axis", wrong_axes);
    CHECK(worst_lod < 0.002, "anisotropic: lod off by %g", worst_lod);
    CHECK(worst_color < 0.02, "anisotropic: samples off by %g", worst_color);

    // a round footprint, both axes the same length: one sample, bit for bit what trilinear gives
    int different = 0;
    for (int round = 0; round < 200; ++round) {
        alignas(32) float us[8], vs[8], steps[8];
        for (int i = 0; i < 8; ++i) {
            steps[i] = std::ldexp(1.0f + static_cast<float>(rng() % 1000) / 1000.0f, static_cast<int>(rng() % 10) - 10);
            us[i] = coord(rng);
            vs[i] = coord(rng);
        }
        const __m256 u = texture_wrap(_mm256_load_ps(us));
        const __m256 v = texture_wrap(_mm256_load_ps(vs));
        const __m256 step = _mm256_load_ps(steps);
        const __m256 zero = _mm256_setzero_ps();
        const texel8_t aniso = texture_sample_anisotropic(t, u, v, step, zero, zero, step);
        const texel8_t tri = texture_sample_trilinear(t, u, v, texture_lod(t, step, zero, zero, step));
        for (int i = 0; i < 8; ++i) {
            for (int c = 0; c < 3; ++c) different += texel_channel(aniso, i, c) != texel_channel(tri, i, c);
        }
    }
    CHECK(different == 0, "anisotropic: %d channels of round footprints differ from trilinear", different);

    // nothing, nan, infinite, too big to square, too small to square: one sample. only u changing: a line, as many
    // samples as there can be
    alignas(32) const float odd_dudx[8] = {0.0f, NAN, INFINITY, -INFINITY, 1e30f, -1e-30f, 0.0f, 3.0f};
    alignas(32) const float odd_dvdy[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, NAN, 0.0f};
    const __m256 zero = _mm256_setzero_ps();
    const __m256 u = _mm256_set1_ps(0.3f);
    const __m256 v = _mm256_set1_ps(0.7f);
    const anisotropy8_t a = texture_anisotropy(t, _mm256_load_ps(odd_dudx), zero, zero, _mm256_load_ps(odd_dvdy));
    const texel8_t s = texture_sample_anisotropic(t, u, v, _mm256_load_ps(odd_dudx), zero, zero, _mm256_load_ps(odd_dvdy));
    for (int i = 0; i < 8; ++i) {
        const float expected = i == 7 ? static_cast<float>(TEXTURE_MAX_ANISOTROPY) : 1.0f;
        CHECK(lane(a.count, i) == expected, "anisotropic: du/dx %g, dv/dy %g gives %g samples, expected %g", odd_dudx[i], odd_dvdy[i],
              lane(a.count, i), expected);
        for (int c = 0; c < 3; ++c) {
            const double value = texel_channel(s, i, c);
            CHECK(value >= 0.0 && value <= 255.0, "anisotropic: du/dx %g, dv/dy %g gives channel %d = %g", odd_dudx[i], odd_dvdy[i], c, value);
        }
    }
}

/**
 * @brief every level a different gray, so the result tells which levels got used and how much of each.
 *        10 levels, the ones past 7 come from the second half of the level tables
 */
void test_level_lookup() {
    image_t image;
    image.width = 512;
    image.height = 2;
    image.pixels.assign(1024, 0);
    texture_t t = texture_build(image);
    CHECK(t.levels == 10, "level lookup: %d levels", t.levels);
    for (int level = 0; level < t.levels; ++level) {
        const uint32_t gray = 20u * static_cast<uint32_t>(level);
        const size_t count = static_cast<size_t>(t.level_width[level]) * t.level_height[level];
        std::fill_n(t.texels.begin() + t.level_offset[level], count, 0xFF000000u | gray << 16 | gray << 8 | gray);
    }

    alignas(32) const float lods[8] = {0.0f, 1.5f, 7.25f, 8.0f, 8.5f, 9.0f, 30.0f, NAN};
    const float expected[8] = {0.0f, 30.0f, 145.0f, 160.0f, 170.0f, 180.0f, 180.0f, 0.0f};
    const texel8_t s = texture_sample_trilinear(t, _mm256_set1_ps(0.3f), _mm256_set1_ps(0.6f), _mm256_load_ps(lods));
    for (int i = 0; i < 8; ++i) {
        CHECK(std::fabs(lane(s.r, i) - expected[i]) < 1e-3f && lane(s.r, i) == lane(s.g, i) && lane(s.g, i) == lane(s.b, i),
              "level lookup: lod %g gives %g, expected %g", lods[i], lane(s.r, i), expected[i]);
    }

    for (int first = 0; first < t.levels; first += 8) {
        alignas(32) int32_t levels[8];
        for (int i = 0; i < 8; ++i) levels[i] = std::min(first + i, t.levels - 1);
        const texel8_t b = texture_sample_bilinear(t, _mm256_set1_ps(0.9f), _mm256_set1_ps(0.1f), _mm256_load_si256(reinterpret_cast<const __m256i *>(levels)));
        for (int i = 0; i < 8; ++i) {
            CHECK(lane(b.g, i) == 20.0f * static_cast<float>(levels[i]), "level lookup: bilinear on level %d gives %g", levels[i], lane(b.g, i));
        }
    }
}

// ---- mtl and obj ----

void test_mtl_parse() {
    const std::vector<mtl_material_t> m = mtl_parse(
        "Kd 0 0 0\n" // before any newmtl, ignored
        "# materials\n"
        "newmtl  Red Paint  \n"
        "Ka 1 1 1\n"
        "Kd 0.8 0.1 0.05\n"
        "map_Kd -s 2 3 1 -o 0.5 -0.25 -clamp on -bm 0.2 textures\\Red Wood.png\n"
        "\n"
        "newmtl plain\r\n"
        "Kd 0.5 0.5 0.5 # gray\r\n"
        "map_Ka other.png\n"
        "newmtl empty\n"
        "Kd 1 2\n"
        "map_Kd\n");

    CHECK(m.size() == 3, "mtl: %zu materials", m.size());
    if (m.size() != 3) return;
    CHECK(m[0].name == "Red Paint", "mtl: name '%s'", m[0].name.c_str());
    CHECK(m[0].diffuse.x == 0.8f && m[0].diffuse.y == 0.1f && m[0].diffuse.z == 0.05f, "mtl: Kd %g %g %g", m[0].diffuse.x, m[0].diffuse.y, m[0].diffuse.z);
    CHECK(m[0].diffuse_map.file == "textures/Red Wood.png", "mtl: map '%s'", m[0].diffuse_map.file.c_str());
    CHECK(m[0].diffuse_map.uv_scale.x == 2.0f && m[0].diffuse_map.uv_scale.y == 3.0f, "mtl: -s %g %g", m[0].diffuse_map.uv_scale.x, m[0].diffuse_map.uv_scale.y);
    CHECK(m[0].diffuse_map.uv_offset.x == 0.5f && m[0].diffuse_map.uv_offset.y == -0.25f, "mtl: -o %g %g", m[0].diffuse_map.uv_offset.x, m[0].diffuse_map.uv_offset.y);
    CHECK(m[1].name == "plain" && m[1].diffuse.y == 0.5f && m[1].diffuse_map.file.empty(), "mtl: plain is '%s' map '%s'", m[1].name.c_str(), m[1].diffuse_map.file.c_str());
    CHECK(m[2].name == "empty" && m[2].diffuse.x == 1.0f && m[2].diffuse_map.file.empty() && m[2].diffuse_map.uv_scale.x == 1.0f,
          "mtl: empty got Kd %g map '%s'", m[2].diffuse.x, m[2].diffuse_map.file.c_str());
}

void test_obj_materials() {
    obj_model model{};
    const bool ok = load_obj_text(
        "mtllib a.mtl  b b.mtl \n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "f 1 2 3\n"
        "usemtl  stone wall \n"
        "f 1 2 3\n"
        "usemtl wood\n"
        "f 1 2 3\n"
        "usemtl stone wall\n"
        "f 1 2 3\n"
        "usemtl\n"
        "f 1 2 3\n"
        "usemtlx wood\n"
        "mtllib c.mtl\n", &model);

    CHECK(ok, "obj materials: parse failed");
    CHECK(model.material_name_count == 2 && std::strcmp(model.material_names[0], "stone wall") == 0 &&
              std::strcmp(model.material_names[1], "wood") == 0,
          "obj materials: %zu names", model.material_name_count);
    CHECK(model.material_lib_count == 2 && std::strcmp(model.material_libs[0], "a.mtl  b b.mtl") == 0 &&
              std::strcmp(model.material_libs[1], "c.mtl") == 0,
          "obj materials: %zu libraries", model.material_lib_count);

    const uint32_t expected[5] = {OBJ_IDX_NONE, 0, 1, 0, OBJ_IDX_NONE};
    CHECK(model.face_count == 5, "obj materials: %zu faces", model.face_count);
    for (size_t f = 0; f < 5 && f < model.face_count; ++f) {
        CHECK(model.faces[f].material == expected[f], "obj materials: face %zu has material %u, expected %u", f, model.faces[f].material, expected[f]);
    }
    obj_free(&model);
}

void test_materials_load() {
    const std::string path = std::string(OPENRAST_TEST_DATA_DIR) + "/materials/scene.obj";
    obj_model model{};
    CHECK(obj_load(path.c_str(), &model), "materials: can't read %s", path.c_str());

    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(materials_load(path.c_str(), &model, &library, &warnings), "materials: load failed");

    // wood, shared, no texture file, not defined, plain, broken
    CHECK(library.materials.size() == 6 && model.material_name_count == 6, "materials: %zu materials", library.materials.size());
    if (library.materials.size() == 6) {
        const material_t *m = library.materials.data();
        CHECK(m[0].image == 0 && m[0].diffuse.y == 0.5f && m[0].uv_scale.x == 2.0f, "materials: wood has image %d", m[0].image);
        CHECK(m[1].image == 0, "materials: shared has image %d, should reuse the one of wood", m[1].image);
        CHECK(m[2].image == -1 && m[3].image == -1 && m[5].image == -1, "materials: images %d %d %d for missing ones", m[2].image, m[3].image, m[5].image);
        CHECK(m[4].image == -1 && m[4].diffuse.x == 0.2f && m[4].diffuse.z == 0.6f, "materials: plain is wrong");
        CHECK(m[3].diffuse.x == 1.0f && m[3].diffuse.y == 1.0f, "materials: undefined material isn't white");
    }
    CHECK(library.images.size() == 1 && library.images[0].width == 37 && library.images[0].height == 23,
          "materials: %zu images", library.images.size());

    CHECK(warnings.size() == 4, "materials: %zu warnings", warnings.size());
    CHECK(contains(warnings, "missing.mtl"), "materials: no warning for the missing library");
    CHECK(contains(warnings, "nothere.png"), "materials: no warning for the missing texture");
    CHECK(contains(warnings, "not defined"), "materials: no warning for the undefined material");
    CHECK(contains(warnings, "broken.png"), "materials: no warning for the broken texture");
    for (const std::string &w : warnings) printf("    (expected) %s\n", w.c_str());

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "materials: mesh build failed");
    const std::vector<uint32_t> expected = {1, 2, 0, 0, 0, 0}; // the same image, but wood has -clamp on
    CHECK(mesh.textured() && mesh.textures.size() == 3 && mesh.triangle_textures == expected, "materials: textures of the triangles are wrong");
    if (mesh.textures.size() == 3) {
        CHECK(mesh.textures[1].sampler.wrap_u == WRAP_CLAMP && mesh.textures[1].sampler.wrap_v == WRAP_CLAMP && mesh.textures[2].sampler.is_plain(), "materials: -clamp");
    }
    obj_free(&model);

    CHECK(find_file("").empty(), "find_file: empty path");
    CHECK(find_file(std::string(OPENRAST_TEST_DATA_DIR) + "/MATERIALS/Textures/Wood.png") == std::string(OPENRAST_TEST_DATA_DIR) + "/materials/textures/wood.png",
          "find_file: case insensitive lookup failed");
    CHECK(find_file(std::string(OPENRAST_TEST_DATA_DIR) + "/materials/textures").empty(), "find_file: a directory isn't a file");
    CHECK(find_file(std::string(OPENRAST_TEST_DATA_DIR) + "/materials/textures/nothere.png").empty(), "find_file: found a missing file");
}

// ---- mesh build ----

void test_mesh_materials() {
    // two quads side by side sharing an edge, each in its own material, and a third quad with a plain color
    const char *text =
        "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv 3 -1 0\nv 3 1 0\nv 5 -1 0\nv 5 1 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "vn 0 0 1\n"
        "usemtl left\nf 1/1/1 2/2/1 3/3/1 4/4/1\n"
        "usemtl right\nf 2/1/1 5/2/1 6/3/1 3/4/1\n"
        "usemtl plain\nf 5/1/1 7/2/1 8/3/1 6/4/1\n"
        "usemtl left\nf 1//1 2//1 3//1\n";
    obj_model model{};
    CHECK(load_obj_text(text, &model), "mesh materials: parse failed");

    material_library_t library;
    library.materials.resize(3);
    library.materials[0].image = 1;
    library.materials[1].image = 0;
    library.materials[1].diffuse = {0.5f, 0.25f, 1.0f};
    library.materials[1].uv_scale = {2.0f, 2.0f};
    library.materials[1].uv_offset = {0.5f, 0.25f};
    library.materials[2].diffuse = {0.1f, 0.2f, 0.3f};
    library.images.push_back(random_image(4, 4, 1));
    library.images.push_back(random_image(8, 2, 2));

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "mesh materials: build failed");
    CHECK(mesh.textured() && mesh.textures.size() == 3 && mesh.uvs.size() == mesh.vertex_count(), "mesh materials: not textured");
    // 4 per quad, the shared edges split, plus 3 for the triangle without uvs (they are (0, 0), unlike the quad corners)
    CHECK(mesh.vertex_count() == 15, "mesh materials: %zu vertices, expected 15", mesh.vertex_count());
    const std::vector<uint32_t> textures = {2, 2, 1, 1, 0, 0, 2};
    CHECK(mesh.triangle_textures == textures, "mesh materials: wrong textures per triangle");
    // textures[i + 1] is images[i]
    CHECK(mesh.textures[1].width == 4 && mesh.textures[2].width == 8 && mesh.textures[0].width == 1, "mesh materials: textures in the wrong order");
    CHECK(!mesh.uniform_color, "mesh materials: the colors differ, can't be uniform");

    int wrong = 0;
    for (size_t t = 0; t < mesh.triangle_count(); ++t) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t i = mesh.indexes[t * 3 + k];
            const vec3f_t p = mesh.positions[i];
            const vec2f_t uv = mesh.uvs[i];
            const vec3f_t c = mesh.colors[i];
            if (t == 6) {
                wrong += uv.x != 0.0f || uv.y != 0.0f;
            } else if (t < 2) {
                // left: vt = (p + 1) / 2, v flipped
                wrong += uv.x != (p.x + 1.0f) * 0.5f || uv.y != 1.0f - (p.y + 1.0f) * 0.5f || c.x != 1.0f;
            } else if (t < 4) {
                // right: vt = ((p.x - 1) / 2, (p.y + 1) / 2) scaled by 2 and moved by (0.5, 0.25)
                const float s = (p.x - 1.0f) * 0.5f;
                const float r = (p.y + 1.0f) * 0.5f;
                wrong += uv.x != s * 2.0f + 0.5f || uv.y != 1.0f - (r * 2.0f + 0.25f) || c.x != 0.5f || c.y != 0.25f || c.z != 1.0f;
            } else {
                wrong += c.x != 0.1f || c.y != 0.2f || c.z != 0.3f;
            }
        }
    }
    CHECK(wrong == 0, "mesh materials: %d corners with the wrong uv or color", wrong);

    // the same materials without images: no textures at all, colors still from Kd
    library.materials[0].image = -1;
    library.materials[1].image = -1;
    mesh_t plain;
    CHECK(mesh_build(&model, &library, CREASE, &plain), "mesh materials: plain build failed");
    CHECK(!plain.textured() && plain.uvs.empty() && plain.triangle_textures.empty(), "mesh materials: textured without images");
    // still split by material (their colors differ), the triangle without uvs now shares the corners of the left quad
    CHECK(plain.vertex_count() == 12, "mesh materials: %zu vertices without textures, expected 12", plain.vertex_count());

    // an image number past the images of the library is like no image
    library.materials[1].image = 5;
    mesh_t bad_image;
    CHECK(mesh_build(&model, &library, CREASE, &bad_image), "mesh materials: bad image build failed");
    CHECK(!bad_image.textured(), "mesh materials: textured by an image that doesn't exist");

    // a library with fewer materials than the model names can't crash, the rest is like no material
    library.materials.resize(1);
    mesh_t short_library;
    CHECK(mesh_build(&model, &library, CREASE, &short_library), "mesh materials: short library build failed");
    CHECK(short_library.triangle_count() == 7, "mesh materials: short library lost triangles");
    obj_free(&model);
}

// ---- rendering ----

/**
 * @brief a quad facing the camera with vt (0, 0) bottom left and (1, 1) top right shows the image upright:
 *        its first row at the top, its first column on the left. from behind it is mirrored and just as bright,
 *        the normals turn around with the side that is seen
 */
void test_texture_orientation(const int uv_shift) {
    // the texture repeats, whole numbers added to the uvs change nothing
    char text[512];
    snprintf(text, sizeof(text), "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nvt %d %d\nvt %d %d\nvt %d %d\nvt %d %d\nvn 0 0 1\n"
             "usemtl quad\nf 1/1/1 2/2/1 3/3/1 4/4/1\n", uv_shift, uv_shift, uv_shift + 1, uv_shift, uv_shift + 1, uv_shift + 1, uv_shift, uv_shift + 1);
    obj_model model{};
    CHECK(load_obj_text(text, &model), "orientation: parse failed");

    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    image_t image;
    image.width = 2;
    image.height = 2;
    image.pixels = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu}; // red green / blue white
    library.images.push_back(image);

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "orientation: build failed");
    obj_free(&model);

    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(1);
    buffers_t buf(64, 64);

    // the quad covers about 13 to 51 px, its quarters are around 22 and 41
    struct probe_t {
        int x, y;
        const char *name;
        bool r, g, b;
    };
    const probe_t front[4] = {{22, 22, "top left red", true, false, false}, {41, 22, "top right green", false, true, false},
                              {22, 41, "bottom left blue", false, false, true}, {41, 41, "bottom right white", true, true, true}};
    const probe_t back[4] = {{22, 22, "top left green", false, true, false}, {41, 22, "top right red", true, false, false},
                             {22, 41, "bottom left white", true, true, true}, {41, 41, "bottom right blue", false, false, true}};

    for (const bool from_behind : {false, true}) {
        camera_t camera;
        camera.distance = 3.0f;
        camera.yaw = from_behind ? 3.14159265f : 0.0f;
        camera.pitch = 0.0f;
        const probe_t *probes = from_behind ? back : front;

        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
            for (int filter = 0; filter < FILTER_COUNT; ++filter) {
                render_settings_t settings;
                settings.shade = shade;
                settings.filter = static_cast<texture_filter_t>(filter);
                buf.clear();
                renderer.render_mesh(buf.fb, buf.db, &mesh, &identity, &camera, &settings, nullptr);

                for (int i = 0; i < 4; ++i) {
                    const probe_t &p = probes[i];
                    const uint32_t color = buf.fb->buffer[p.y * 64 + p.x];
                    const bool bright[3] = {channel(color, 2) > 150, channel(color, 1) > 150, channel(color, 0) > 150};
                    const bool dark[3] = {channel(color, 2) < 60, channel(color, 1) < 60, channel(color, 0) < 60};
                    const bool want[3] = {p.r, p.g, p.b};
                    bool ok = true;
                    for (int c = 0; c < 3; ++c) ok = ok && (want[c] ? bright[c] : dark[c]);
                    CHECK(ok, "orientation: uvs + %d, %s, %s, %s: %s pixel is %06x", uv_shift, from_behind ? "behind" : "front",
                          shade_mode_name(shade), texture_filter_name(settings.filter), p.name, color & 0xFFFFFF);
                }
            }
        }
    }
}

/**
 * @brief a checkerboard of single texels shrunk to a third of its size: nearest shows only black and white texels,
 *        bilinear blends some of them, trilinear takes levels 1 and 2 where the board is an even gray
 */
void test_filters_differ() {
    obj_model model{};
    CHECK(load_obj_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
                        "usemtl board\nf 1/1/1 2/2/1 3/3/1 4/4/1\n", &model),
          "filters: parse failed");
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    image_t board;
    board.width = 64;
    board.height = 64;
    for (uint32_t i = 0; i < 64 * 64; ++i) board.pixels.push_back((i / 64 + i % 64) % 2 ? 0xFFFFFFFFu : 0xFF000000u);
    library.images.push_back(board);
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "filters: build failed");
    obj_free(&model);

    // the quad is about 20 px wide, 3 texels per pixel
    camera_t camera;
    camera.distance = 5.5f;
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;
    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(1);
    buffers_t buf(64, 64);

    for (int filter = 0; filter < FILTER_COUNT; ++filter) {
        render_settings_t settings;
        settings.shade = SHADE_FLAT;
        settings.filter = static_cast<texture_filter_t>(filter);
        buf.clear();
        renderer.render_mesh(buf.fb, buf.db, &mesh, &identity, &camera, &settings, nullptr);

        // the inner part of the quad, black texels come out around 18, white ones around 232
        int lowest = 255;
        int highest = 0;
        int between = 0;
        int count = 0;
        for (int y = 25; y < 39; ++y) {
            for (int x = 25; x < 39; ++x) {
                const int g = static_cast<int>(channel(buf.fb->buffer[y * 64 + x], 1));
                lowest = std::min(lowest, g);
                highest = std::max(highest, g);
                between += g > 40 && g < 210;
                ++count;
            }
        }

        const char *name = texture_filter_name(settings.filter);
        if (filter == FILTER_NEAREST) {
            CHECK(between == 0 && highest - lowest > 150, "filters: %s has %d blended pixels, range %d to %d", name, between, lowest, highest);
        } else if (filter == FILTER_BILINEAR) {
            CHECK(between > count / 10 && highest - lowest > 100, "filters: %s has %d of %d blended pixels, range %d to %d", name, between, count, lowest, highest);
        } else {
            CHECK(highest - lowest <= 2 && lowest > 110 && highest < 140, "filters: %s ranges from %d to %d, should be an even gray", name, lowest, highest);
        }
    }
}

/**
 * @brief a triangle reaching from right in front of the camera far into the scene. with the near plane at 0.5 the
 *        clipper cuts off its front, at 0.01 it is drawn whole. x, y and w don't depend on the near plane, so where
 *        both draw, every varying has to come out the same: the clipped corners must carry them like the real ones
 */
void test_clipped_varyings() {
    // corners with different normals, colors and uvs, a texture with odd sizes
    const char *text =
        "v 0 -0.1 -0.2 1 0.2 0.1\nv -3 -1 -6 0.1 1 0.3\nv 3 -1.2 -6 0.2 0.3 1\n"
        "vt 0.1 0.2\nvt 4.5 -1\nvt -2 3.5\n"
        "vn 0 1 0.3\nvn -0.5 1 0\nvn 0.6 0.8 0.2\n"
        "usemtl m\nf 1/1/1 2/2/2 3/3/3\n";
    const char *backwards = // the same seen from its back side
        "v 0 -0.1 -0.2 1 0.2 0.1\nv -3 -1 -6 0.1 1 0.3\nv 3 -1.2 -6 0.2 0.3 1\n"
        "vt 0.1 0.2\nvt 4.5 -1\nvt -2 3.5\n"
        "vn 0 -1 -0.3\nvn 0.5 -1 0\nvn -0.6 -0.8 -0.2\n"
        "usemtl m\nf 1/1/1 3/3/3 2/2/2\n";

    material_library_t textured;
    textured.materials.resize(1);
    textured.materials[0].image = 0;
    textured.images.push_back(random_image(37, 23, 3));
    material_library_t plain;
    plain.materials.resize(1);

    struct case_t {
        const char *name;
        const char *text;
        const material_library_t *library;
        bool white;
    };
    const case_t cases[] = {
        {"vertex colors", text, &plain, false},
        {"vertex colors, back side", backwards, &plain, false},
        {"textured", text, &textured, false},
        {"textured, back side", backwards, &textured, false},
        {"textured white", text, &textured, true},
        {"textured white, back side", backwards, &textured, true},
    };

    constexpr uint32_t W = 320;
    constexpr uint32_t H = 240;
    buffers_t clipped(W, H);
    buffers_t whole(W, H);
    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(1);

    for (const case_t &c : cases) {
        obj_model model{};
        CHECK(load_obj_text(c.text, &model), "clipped varyings: parse failed");
        mesh_t mesh;
        CHECK(mesh_build(&model, c.library, CREASE, &mesh), "clipped varyings: build failed");
        obj_free(&model);
        if (c.white) {
            std::fill(mesh.colors.begin(), mesh.colors.end(), vec3f_t{1.0f, 1.0f, 1.0f});
            mesh.uniform_color = true;
        }

        for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
            render_settings_t settings;
            settings.shade = static_cast<shade_mode_t>(shade);
            camera_t camera;
            camera.distance = 0.0f;
            camera.yaw = 0.0f;
            camera.pitch = 0.0f;

            camera.near = 0.5f;
            clipped.clear();
            renderer.render_mesh(clipped.fb, clipped.db, &mesh, &identity, &camera, &settings, nullptr);
            camera.near = 0.01f;
            whole.clear();
            renderer.render_mesh(whole.fb, whole.db, &mesh, &identity, &camera, &settings, nullptr);

            int both = 0;
            int only_whole = 0;
            int only_clipped = 0;
            int differ = 0;
            int worst = 0;
            for (uint32_t p = 0; p < W * H; ++p) {
                const bool in_clipped = clipped.db->buffer[p] != INFINITY;
                const bool in_whole = whole.db->buffer[p] != INFINITY;
                only_whole += in_whole && !in_clipped;
                only_clipped += in_clipped && !in_whole;
                if (!in_clipped || !in_whole) continue;
                ++both;
                int d = 0;
                for (int ch = 0; ch < 3; ++ch) d = std::max(d, std::abs(static_cast<int>(channel(clipped.fb->buffer[p], ch)) - static_cast<int>(channel(whole.fb->buffer[p], ch))));
                worst = std::max(worst, d);
                differ += d > 2;
            }

            // the new edge along the near plane moves a little, a few pixels on the other edges may too
            CHECK(only_whole > 2000 && both > 3000 && only_clipped < 20, "clipped varyings: %s, %s: %d pixels only clipped, %d only whole, %d both",
                  c.name, shade_mode_name(settings.shade), only_clipped, only_whole, both);
            CHECK(differ <= both / 1000, "clipped varyings: %s, %s: %d of %d pixels differ, by up to %d", c.name,
                  shade_mode_name(settings.shade), differ, both, worst);
        }
    }
}

/**
 * @brief white vertex colors through the per vertex color policies have to look exactly like the uniform color ones
 */
void test_vertex_color_scale() {
    obj_model model{};
    CHECK(load_obj_text("v -1 -1 0 1 1 1\nv 1 -1 0 1 1 1\nv 0 1 0 1 1 1\nvt 0 0\nvt 3 0\nvt 0 2\nvn 0 0 1\nusemtl m\nf 1/1/1 2/2/1 3/3/1\n", &model),
          "vertex color scale: parse failed");
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.images.push_back(random_image(16, 16, 4));
    mesh_t uniform;
    CHECK(mesh_build(&model, &library, CREASE, &uniform), "vertex color scale: build failed");
    obj_free(&model);
    CHECK(uniform.uniform_color, "vertex color scale: white corners should be uniform");
    mesh_t per_vertex = uniform;
    per_vertex.uniform_color = false;

    buffers_t a(96, 96);
    buffers_t b(96, 96);
    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(1);
    camera_t camera;
    camera.distance = 2.5f;
    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
        render_settings_t settings;
        settings.shade = shade;
        a.clear();
        b.clear();
        renderer.render_mesh(a.fb, a.db, &uniform, &identity, &camera, &settings, nullptr);
        renderer.render_mesh(b.fb, b.db, &per_vertex, &identity, &camera, &settings, nullptr);
        int drawn = 0;
        for (uint32_t p = 0; p < 96 * 96; ++p) drawn += a.fb->buffer[p] != 0;
        CHECK(drawn > 1000 && std::memcmp(a.fb->buffer, b.fb->buffer, 96 * 96 * sizeof(uint32_t)) == 0,
              "vertex color scale: %s differs between uniform and per vertex white (%d pixels drawn)", shade_mode_name(shade), drawn);
    }
}

// ---- cutouts ----

/**
 * @brief how fast the alpha changes along u and v, per whole texture
 */
struct slope_t {
    double du = 0.0, dv = 0.0;
};

/**
 * @brief the slope of bilinear filtering: between the texel centers around u and v the blend is linear along each
 * @return false right at a texel center, where the slope jumps and rounding decides which one counts
 */
bool reference_bilinear_slope(const texture_t &t, const int level, const double u, const double v, slope_t *slope) {
    const double w = t.level_width[level], h = t.level_height[level];
    const double x = std::floor(u * w - 0.5), y = std::floor(v * h - 0.5);
    slope->du = (reference_bilinear(t, level, (x + 1.5) / w, v, 3) - reference_bilinear(t, level, (x + 0.5) / w, v, 3)) * w;
    slope->dv = (reference_bilinear(t, level, u, (y + 1.5) / h, 3) - reference_bilinear(t, level, u, (y + 0.5) / h, 3)) * h;
    const double fx = u * w - 0.5 - x, fy = v * h - 0.5 - y;
    return std::min(fx, fy) > 1e-3 && std::max(fx, fy) < 1.0 - 1e-3;
}

bool reference_trilinear_slope(const texture_t &t, double lod, const double u, const double v, slope_t *slope) {
    lod = std::min(std::max(lod, 0.0), static_cast<double>(t.levels - 1));
    const int level0 = static_cast<int>(lod);
    slope_t near, far;
    const bool near_smooth = reference_bilinear_slope(t, level0, u, v, &near);
    const bool far_smooth = reference_bilinear_slope(t, std::min(level0 + 1, t.levels - 1), u, v, &far);
    slope->du = near.du + (far.du - near.du) * (lod - level0);
    slope->dv = near.dv + (far.dv - near.dv) * (lod - level0);
    return near_smooth && far_smooth;
}

/**
 * @brief the alpha from the samplers is filtered just like the color: a texture whose alpha is its red gives the
 *        same numbers for both, to the bit, with every filter. and bilinear, and the slope of the alpha with every
 *        filter, against references in double
 */
void test_alpha_samplers() {
    image_t image = random_image(37, 23, 5);
    for (uint32_t &p : image.pixels) p = (p & 0x00FFFFFFu) | (((p >> 16) & 0xFF) << 24);
    const texture_t t = texture_build(image);
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> coord(-3.0f, 4.0f);
    std::uniform_real_distribution<float> lod_dist(-1.0f, static_cast<float>(t.levels) + 0.5f);
    std::uniform_real_distribution<float> step(-0.25f, 0.25f);

    int differ = 0;
    double worst = 0.0;
    for (int round = 0; round < 1000; ++round) {
        alignas(32) float us[8], vs[8], lods[8], d[4][8];
        alignas(32) int32_t levels[8];
        for (int i = 0; i < 8; ++i) {
            us[i] = coord(rng);
            vs[i] = coord(rng);
            lods[i] = lod_dist(rng);
            levels[i] = static_cast<int32_t>(rng() % static_cast<uint32_t>(t.levels));
            // footprints from a quarter of the texture down to less than a texel, round and long
            const float scale = std::ldexp(1.0f, -static_cast<int>(rng() % 8));
            for (float(&k)[8] : d) k[i] = step(rng) * scale;
        }
        const __m256 u = texture_wrap(_mm256_load_ps(us));
        const __m256 v = texture_wrap(_mm256_load_ps(vs));
        const __m256i level = _mm256_load_si256(reinterpret_cast<const __m256i *>(levels));
        const __m256 lod = _mm256_load_ps(lods);
        const __m256 dudx = _mm256_load_ps(d[0]), dvdx = _mm256_load_ps(d[1]), dudy = _mm256_load_ps(d[2]), dvdy = _mm256_load_ps(d[3]);

        const texel8_t color[4] = {texture_sample_nearest(t, u, v), texture_sample_bilinear(t, u, v, level), texture_sample_trilinear(t, u, v, lod),
                                   texture_sample_anisotropic(t, u, v, dudx, dvdx, dudy, dvdy)};
        const alpha8_t alpha[4] = {texture_sample_nearest<alpha8_t>(t, u, v), texture_sample_bilinear<alpha8_t>(t, u, v, level),
                                   texture_sample_trilinear<alpha8_t>(t, u, v, lod), texture_sample_anisotropic<alpha8_t>(t, u, v, dudx, dvdx, dudy, dvdy)};
        for (int f = 0; f < 4; ++f) {
            for (int i = 0; i < 8; ++i) differ += lane(color[f].r, i) != lane(alpha[f].a, i);
        }
        for (int i = 0; i < 8; ++i) worst = std::max(worst, std::fabs(lane(alpha[1].a, i) - reference_bilinear(t, levels[i], lane(u, i), lane(v, i), 3)));
    }
    CHECK(differ == 0, "alpha samplers: %d lanes differ from the red of the same texels", differ);
    CHECK(worst < 0.01, "alpha samplers: bilinear off by %g", worst);

    // with its slope: the same alpha, no slope for nearest and the exact slope of what the other filters blend
    int alpha_differs = 0, nearest_sloped = 0, not_finite = 0;
    int compared[3] = {};
    double worst_slope[3] = {};
    for (int round = 0; round < 1000; ++round) {
        alignas(32) float us[8], vs[8], lods[8], d[4][8];
        alignas(32) int32_t levels[8];
        for (int i = 0; i < 8; ++i) {
            us[i] = coord(rng);
            vs[i] = coord(rng);
            lods[i] = lod_dist(rng);
            levels[i] = static_cast<int32_t>(rng() % static_cast<uint32_t>(t.levels));
            const float scale = std::ldexp(1.0f, -static_cast<int>(rng() % 8));
            for (float(&k)[8] : d) k[i] = step(rng) * scale;
        }
        const __m256 u = texture_wrap(_mm256_load_ps(us));
        const __m256 v = texture_wrap(_mm256_load_ps(vs));
        const __m256i level = _mm256_load_si256(reinterpret_cast<const __m256i *>(levels));
        const __m256 lod = _mm256_load_ps(lods);
        const __m256 dudx = _mm256_load_ps(d[0]), dvdx = _mm256_load_ps(d[1]), dudy = _mm256_load_ps(d[2]), dvdy = _mm256_load_ps(d[3]);

        const alpha8_t alpha[4] = {texture_sample_nearest<alpha8_t>(t, u, v), texture_sample_bilinear<alpha8_t>(t, u, v, level),
                                   texture_sample_trilinear<alpha8_t>(t, u, v, lod), texture_sample_anisotropic<alpha8_t>(t, u, v, dudx, dvdx, dudy, dvdy)};
        const alpha_slope8_t sloped[4] = {texture_sample_nearest<alpha_slope8_t>(t, u, v), texture_sample_bilinear<alpha_slope8_t>(t, u, v, level),
                                          texture_sample_trilinear<alpha_slope8_t>(t, u, v, lod),
                                          texture_sample_anisotropic<alpha_slope8_t>(t, u, v, dudx, dvdx, dudy, dvdy)};
        const anisotropy8_t footprint = texture_anisotropy(t, dudx, dvdx, dudy, dvdy);
        for (int i = 0; i < 8; ++i) {
            for (int f = 0; f < 4; ++f) {
                alpha_differs += lane(alpha[f].a, i) != lane(sloped[f].a, i);
                not_finite += !std::isfinite(lane(sloped[f].da_du, i)) || !std::isfinite(lane(sloped[f].da_dv, i));
            }
            nearest_sloped += lane(sloped[0].da_du, i) != 0.0f || lane(sloped[0].da_dv, i) != 0.0f;

            // the slopes in double, compared per texel of level 0
            const double u0 = lane(u, i), v0 = lane(v, i);
            slope_t expected[3];
            bool smooth[3];
            smooth[0] = reference_bilinear_slope(t, levels[i], u0, v0, &expected[0]);
            smooth[1] = reference_trilinear_slope(t, lods[i], u0, v0, &expected[1]);
            smooth[2] = true;
            const int count = static_cast<int>(lane(footprint.count, i));
            for (int k = 0; k < count; ++k) {
                const double offset = (k + 0.5) / count - 0.5;
                slope_t one;
                smooth[2] = reference_trilinear_slope(t, lane(footprint.lod, i), u0 + offset * lane(footprint.axis_u, i),
                                                      v0 + offset * lane(footprint.axis_v, i), &one) && smooth[2];
                expected[2].du += one.du / count;
                expected[2].dv += one.dv / count;
            }
            for (int f = 0; f < 3; ++f) {
                if (!smooth[f]) continue;
                worst_slope[f] = std::max({worst_slope[f], std::fabs(lane(sloped[f + 1].da_du, i) - expected[f].du) / t.level_width[0],
                                           std::fabs(lane(sloped[f + 1].da_dv, i) - expected[f].dv) / t.level_height[0]});
                ++compared[f];
            }
        }
    }
    CHECK(alpha_differs == 0 && nearest_sloped == 0 && not_finite == 0,
          "alpha slope samplers: %d alphas differ from alpha8_t, %d nearest ones have a slope, %d slopes not finite", alpha_differs,
          nearest_sloped, not_finite);
    const char *names[3] = {"bilinear", "trilinear", "anisotropic"};
    for (int f = 0; f < 3; ++f) {
        CHECK(compared[f] > 6500 && worst_slope[f] < 0.01, "alpha slope samplers: %s slope off by %g per texel (%d of 8000 compared)", names[f],
              worst_slope[f], compared[f]);
    }
}

/**
 * @brief the share of the texels of a level that are solid, alpha at least cutoff * 255
 */
double level_coverage(const texture_t &t, const int level, const float cutoff) {
    const uint32_t *texels = &t.texels[static_cast<size_t>(t.level_offset[level])];
    const size_t n = static_cast<size_t>(t.level_width[level]) * static_cast<size_t>(t.level_height[level]);
    size_t solid = 0;
    for (size_t i = 0; i < n; ++i) solid += static_cast<float>(texels[i] >> 24) >= cutoff * 255.0f;
    return static_cast<double>(solid) / static_cast<double>(n);
}

/**
 * @brief the mip levels of a cutout keep about as much of it solid as level 0, while plain averaging thins thin
 *        things out. level 0 and the colors stay as they are, and a texture that needs nothing gets nothing
 */
void test_keep_coverage() {
    // thin random strokes with soft edges, like leaves and grass: solid a texel wide, see-through 1.25 texels from
    // their middle
    image_t image = random_image(256, 256, 9);
    std::vector<float> alpha(256 * 256, 0.0f);
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> where(0.0f, 256.0f);
    std::uniform_real_distribution<float> angle(0.0f, 6.2831853f);
    for (int stroke = 0; stroke < 150; ++stroke) {
        const float x0 = where(rng), y0 = where(rng), a = angle(rng);
        for (int step = 0; step < 120; ++step) {
            const float x = x0 + std::cos(a) * static_cast<float>(step) * 0.5f, y = y0 + std::sin(a) * static_cast<float>(step) * 0.5f;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const int px = static_cast<int>(std::floor(x)) + dx, py = static_cast<int>(std::floor(y)) + dy;
                    if (px < 0 || py < 0 || px >= 256 || py >= 256) continue;
                    const float cx = static_cast<float>(px) + 0.5f - x, cy = static_cast<float>(py) + 0.5f - y;
                    float &out = alpha[static_cast<size_t>(py) * 256 + px];
                    out = std::max(out, std::min(std::max((1.25f - std::sqrt(cx * cx + cy * cy)) / 0.75f, 0.0f), 1.0f));
                }
            }
        }
    }
    for (size_t i = 0; i < alpha.size(); ++i) {
        image.pixels[i] = (image.pixels[i] & 0x00FFFFFFu) | (static_cast<uint32_t>(alpha[i] * 255.0f + 0.5f) << 24);
    }

    const texture_t plain = texture_build(image);
    for (const float cutoff : {0.5f, 0.25f, 0.8f}) {
        texture_t t = plain;
        t.alpha_cutoff = cutoff;
        texture_keep_coverage(&t);
        const double wanted = level_coverage(t, 0, cutoff);
        CHECK(wanted > 0.1 && wanted < 0.5, "keep coverage: level 0 is %.3f solid", wanted);

        int colors_changed = 0;
        for (size_t i = 0; i < t.texels.size(); ++i) colors_changed += (t.texels[i] & 0x00FFFFFFu) != (plain.texels[i] & 0x00FFFFFFu);
        CHECK(colors_changed == 0 && std::equal(plain.texels.begin(), plain.texels.begin() + 256 * 256, t.texels.begin()),
              "keep coverage: cutoff %g changed %d colors or level 0", cutoff, colors_changed);

        // down to 16 x 16 the levels are as solid as level 0, give or take a texel and 2 %
        for (int level = 1; level <= 4; ++level) {
            const double got = level_coverage(t, level, cutoff);
            const double n = static_cast<double>(t.level_width[level]) * static_cast<double>(t.level_height[level]);
            CHECK(std::fabs(got - wanted) <= 0.02 + 1.0 / n, "keep coverage: cutoff %g, level %d is %.3f solid, level 0 %.3f", cutoff, level, got, wanted);
        }
        // the plain levels lose most of the thin strokes
        if (cutoff == 0.5f) {
            const double lost = level_coverage(plain, 3, cutoff);
            CHECK(lost < wanted * 0.5, "keep coverage: plain level 3 is %.3f solid, level 0 %.3f, the test proves nothing", lost, wanted);
        }
    }

    // no cutoff, a cutoff past 1, or levels as solid as level 0 already: nothing changes
    texture_t t = plain;
    texture_keep_coverage(&t);
    CHECK(t.texels == plain.texels, "keep coverage: changed a texture without a cutoff");
    t.alpha_cutoff = 1.5f;
    texture_keep_coverage(&t);
    CHECK(t.texels == plain.texels, "keep coverage: changed a texture that has no solid texel");
    image_t halves = random_image(64, 64, 10);
    for (uint32_t i = 0; i < 64 * 64; ++i) halves.pixels[i] = (halves.pixels[i] & 0x00FFFFFFu) | (i % 64 < 32 ? 0u : 0xFF000000u);
    const texture_t even = texture_build(halves);
    t = even;
    t.alpha_cutoff = 0.5f;
    texture_keep_coverage(&t);
    CHECK(t.texels == even.texels, "keep coverage: changed levels that were as solid as level 0");

    // everything see-through or everything solid stays that way on every level
    for (const uint32_t alpha : {0u, 255u}) {
        image_t flat = random_image(32, 32, 11);
        for (uint32_t &p : flat.pixels) p = (p & 0x00FFFFFFu) | (alpha << 24);
        t = texture_build(flat);
        t.alpha_cutoff = 0.5f;
        texture_keep_coverage(&t);
        for (int level = 0; level < t.levels; ++level) {
            CHECK(level_coverage(t, level, 0.5f) == (alpha ? 1.0 : 0.0), "keep coverage: alpha %u, level %d", alpha, level);
        }
    }
}

/**
 * @brief a color channel, averaged over what can be seen in a part of a level: every texel weighted by its alpha and by how much
 *        of it is inside. past the edges the texture goes on as its sampler says
 * @return without the last rounding, -1 where nothing can be seen
 */
double visible_average(const texture_t &t, const int level, const double x0, const double x1, const double y0, const double y1, const int c) {
    const int w = t.level_width[level], h = t.level_height[level];
    const auto inside = [](const int i, const int n, const texture_wrap_t wrap) {
        return wrap == WRAP_REPEAT ? (i % n + n) % n : std::min(std::max(i, 0), n - 1); // mirrored, the texel at the edge comes twice
    };
    double sum = 0.0, visible = 0.0;
    for (int j = static_cast<int>(std::floor(y0)); j < y1; ++j) {
        for (int i = static_cast<int>(std::floor(x0)); i < x1; ++i) {
            const uint32_t texel = t.texels[static_cast<size_t>(t.level_offset[level] + inside(j, h, t.sampler.wrap_v) * w + inside(i, w, t.sampler.wrap_u))];
            const double weight = (std::min(x1, i + 1.0) - std::max(x0, static_cast<double>(i))) *
                                  (std::min(y1, j + 1.0) - std::max(y0, static_cast<double>(j))) * channel(texel, 3);
            sum += weight * channel(texel, c);
            visible += weight;
        }
    }
    return visible > 0.0 ? sum / visible : -1.0;
}

/**
 * @brief texture_keep_colors() does what it says, texel by texel: what can be seen of a smaller level is the average of what can be
 *        seen of the bigger one, what can't has the color of what is next to it in the smaller one, and the rest stays as it is
 */
void test_keep_colors() {
    // every kind of alpha side by side, a few soft boxes with nothing around them, solid but for a few specks, and thin all over
    enum kind_t { MIXED, BOXES, SPECKS, THIN };
    const uint32_t sizes[][2] = {{1, 1}, {2, 1}, {1, 7}, {5, 3}, {16, 16}, {37, 23}, {48, 1}, {29, 64}, {128, 96}};
    for (const auto &size : sizes) {
        for (const kind_t kind : {MIXED, BOXES, SPECKS, THIN}) {
            image_t image = random_image(size[0], size[1], size[0] + size[1]);
            for (uint32_t i = 0; i < size[0] * size[1]; ++i) {
                const float x = static_cast<float>(i % size[0] % 48), y = static_cast<float>(i / size[0] % 64);
                const float box = std::min(13.0f - std::fabs(x - 15.5f), 9.0f - std::fabs(y - 12.5f));
                const uint32_t any = image.pixels[i] >> 24, mixed[4] = {0, 0, 255, any};
                const uint32_t alphas[4] = {mixed[image.pixels[i] >> 6 & 3], static_cast<uint32_t>(std::min(std::max(box, 0.0f), 1.0f) * 255.0f),
                                            image.pixels[i] % 40 == 0 ? any : 255, 128 + any / 2};
                image.pixels[i] = (image.pixels[i] & 0x00FFFFFFu) | alphas[kind] << 24;
            }
            const texture_t plain = texture_build(image);

            for (int wrap = 0; wrap < WRAP_COUNT * WRAP_COUNT; ++wrap) {
                texture_t t = plain;
                t.sampler.wrap_u = static_cast<texture_wrap_t>(wrap % WRAP_COUNT);
                t.sampler.wrap_v = static_cast<texture_wrap_t>(wrap / WRAP_COUNT);
                if (wrap % 2) t.see_through = true;
                else t.alpha_cutoff = 0.5f;
                texture_keep_colors(&t);

                int alphas_changed = 0, visible_changed = 0, wrong_averages = 0, wrong_neighbours = 0, averages = 0, neighbours = 0, lonely = 0;
                for (int level = 0; level < t.levels; ++level) {
                    const int w = t.level_width[level], h = t.level_height[level];
                    for (int i = 0; i < w * h; ++i) {
                        const int x = i % w, y = i / w;
                        const uint32_t got = t.texels[static_cast<size_t>(t.level_offset[level] + i)], before = plain.texels[static_cast<size_t>(t.level_offset[level] + i)];
                        alphas_changed += got >> 24 != before >> 24;
                        if (got >> 24 == 0) {
                            if (level + 1 == t.levels) continue;
                            // smoothly filtered at its center, which is an average over the area of a texel. of an odd size the
                            // last row and column have no texel of their own
                            const int nw = t.level_width[level + 1], nh = t.level_height[level + 1];
                            const double u = std::min((x - 0.5) / 2.0, nw - 0.75), v = std::min((y - 0.5) / 2.0, nh - 0.75);
                            const uint32_t nearest = t.texels[static_cast<size_t>(t.level_offset[level + 1] + std::min(y / 2, nh - 1) * nw + std::min(x / 2, nw - 1))];
                            for (int c = 0; c < 3; ++c) {
                                const double expected = visible_average(t, level + 1, u, u + 1.0, v, v + 1.0, c);
                                wrong_neighbours += channel(got, c) != (expected < 0.0 ? channel(nearest, c) : static_cast<uint32_t>(expected + 0.5));
                                (expected < 0.0 ? lonely : neighbours) += 1;
                            }
                        } else if (level == 0) {
                            visible_changed += got != before;
                        } else {
                            const double per_x = static_cast<double>(t.level_width[level - 1]) / w, per_y = static_cast<double>(t.level_height[level - 1]) / h;
                            const bool whole = std::floor(per_x) == per_x && std::floor(per_y) == per_y; // texels, no parts of them
                            for (int c = 0; c < 3; ++c) {
                                const double expected = visible_average(t, level - 1, x * per_x, (x + 1) * per_x, y * per_y, (y + 1) * per_y, c);
                                wrong_averages += whole ? channel(got, c) != static_cast<uint32_t>(expected + 0.5) : !(std::fabs(expected - channel(got, c)) <= 0.501);
                                ++averages;
                            }
                        }
                    }
                }
                CHECK(alphas_changed == 0 && visible_changed == 0 && wrong_averages == 0 && wrong_neighbours == 0,
                      "keep colors: %ux%u, kind %d, wrap %d: %d alphas and %d visible texels changed, %d of %d averages and %d of %d neighbours wrong",
                      size[0], size[1], kind, wrap, alphas_changed, visible_changed, wrong_averages, averages, wrong_neighbours, neighbours + lonely);
                CHECK(size[0] < 128 || (averages > 1000 && (neighbours > 1000) == (kind == MIXED || kind == BOXES) && (lonely > 1000) == (kind == BOXES)),
                      "keep colors: kind %d, %d averages, %d neighbours, %d without any", kind, averages, neighbours, lonely);
            }
        }
    }

    // nothing can be seen at all: everything gets the average of the image
    for (const uint32_t n : {5u, 64u}) {
        image_t image = random_image(n, n, 12);
        for (uint32_t &p : image.pixels) p &= 0x00FFFFFFu;
        texture_t t = texture_build(image);
        const uint32_t average = t.texels.back();
        t.see_through = true;
        texture_keep_colors(&t);
        CHECK(std::count(t.texels.begin(), t.texels.end(), average) == static_cast<long>(t.texels.size()), "keep colors: %u x %u invisible texels", n, n);
    }

    // nobody looks at the alpha, or it is solid: not a bit changes
    const texture_t holes = texture_build(random_image(37, 23, 5));
    for (const float cutoff : {0.0f, -1.0f, std::nanf("")}) {
        texture_t t = holes;
        t.alpha_cutoff = cutoff;
        texture_keep_colors(&t);
        CHECK(t.texels == holes.texels, "keep colors: changed a texture with a cutoff of %g", static_cast<double>(cutoff));
    }
    image_t image = random_image(37, 23, 6);
    for (uint32_t &p : image.pixels) p |= 0xFF000000u;
    const texture_t solid = texture_build(image);
    texture_t t = solid;
    t.alpha_cutoff = 0.5f;
    texture_keep_colors(&t);
    CHECK(t.texels == solid.texels, "keep colors: changed a solid texture");
}

/**
 * @brief the color of what can't be seen makes no difference: pictures with something see-through are the same bytes whatever it is,
 *        and when all that can be seen has one color, also the same as if everything had it. near and far, with every shading and
 *        filter, for cutouts and for what fades, and for what glows in the colors of the same image
 */
void test_invisible_colors() {
    constexpr uint32_t N = 64, S = 96;
    // dots with soft edges
    const auto dots = [](const int visible, const int invisible) {
        image_t image = random_image(N, N, 3);
        const image_t other = random_image(N, N, 4);
        for (uint32_t i = 0; i < N * N; ++i) {
            const float x = static_cast<float>(i % N % 16) - 7.5f, y = static_cast<float>(i / N % 16) - 7.5f;
            const uint32_t alpha = static_cast<uint32_t>(std::min(std::max(6.0f - std::sqrt(x * x + y * y), 0.0f), 2.0f) * 127.5f);
            const uint32_t seen = visible == 0 ? 0xC86432u : image.pixels[i] & 0x7F7F7Fu;
            const uint32_t unseen[4] = {seen, 0x000000u, 0xFFFFFFu, other.pixels[i] & 0xFFFFFFu};
            image.pixels[i] = alpha << 24 | (alpha ? seen : unseen[invisible]);
        }
        return image;
    };
    // a cutout on the left, smoke on the right, both leaned back, and a wall behind them
    obj_model model{};
    CHECK(load_obj_text("v -2 -1 1\nv 0 -1 1\nv 0 0.6 -3\nv -2 0.6 -3\nv 2 -1 1\nv 2 0.6 -3\nv -4 -3 -4\nv 4 -3 -4\nv 4 3 -4\nv -4 3 -4\n"
                        "vt 0 0\nvt 3 0\nvt 3 9\nvt 0 9\nusemtl cutout\nf 1/1 2/2 3/3 4/4\nusemtl smoke\nf 2/1 5/2 6/3 3/4\nusemtl wall\nf 7/1 8/2 9/3 10/4\n",
                        &model),
          "invisible colors: parse failed");
    material_library_t library;
    library.materials.resize(3);
    library.materials[0].image = 0;
    library.materials[0].alpha_cutoff = 0.5f;
    library.materials[1].image = 0;
    library.materials[1].blended = true;
    library.materials[2].diffuse = {0.2f, 0.3f, 0.5f};
    for (int m = 0; m < 2; ++m) {
        library.materials[m].surface.emissive = {0.5f, 0.5f, 0.5f};
        library.materials[m].surface.emissive_map = 0;
    }

    buffers_t a(S, S), b(S, S);
    const mat4f_t identity = mat4f_identity();
    const color_t background = 0xFF202020u;
    camera_t camera;
    camera.yaw = 0.0f;
    camera.pitch = 0.1f;
    renderer_t renderer(2);
    for (const int visible : {0, 1}) {
        std::vector<mesh_t> meshes(4);
        for (int invisible = 0; invisible < 4; ++invisible) {
            library.images = {dots(visible, invisible)};
            CHECK(mesh_build(&model, &library, CREASE, &meshes[invisible]), "invisible colors: build failed");
        }
        // the same without texture_keep_colors()
        mesh_t plain = meshes[1];
        for (texture_t &texture : plain.textures) {
            if (texture.width == N) texture.texels = texture_build(dots(visible, 1)).texels;
        }
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_NORMALS, SHADE_PBR}) {
            for (int filter = 0; filter < FILTER_COUNT; ++filter) {
                for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                    render_settings_t settings;
                    settings.shade = shade;
                    settings.filter = static_cast<texture_filter_t>(filter);
                    settings.msaa = msaa;
                    const auto differ = [&](const mesh_t &mesh) {
                        renderer.render_mesh(b.fb, b.db, &mesh, &identity, &camera, &settings, &background);
                        int out = 0;
                        for (uint32_t i = 0; i < S * S; ++i) out += a.fb->buffer[i] != b.fb->buffer[i];
                        return out;
                    };
                    // everything in one color is the truth. in many colors nobody knows it here, but it has to be the same one
                    renderer.render_mesh(a.fb, a.db, &meshes[visible], &identity, &camera, &settings, &background);
                    for (int invisible = visible + 1; invisible < 4; ++invisible) {
                        const int wrong = differ(meshes[invisible]);
                        CHECK(wrong == 0, "invisible colors: %s, %s, msaa %d, visible ones %d, invisible ones %d: %d pixels differ", shade_mode_name(shade),
                              texture_filter_name(settings.filter), msaa, visible, invisible, wrong);
                    }
                    if (shade != SHADE_NORMALS && filter != FILTER_NEAREST) CHECK(differ(plain) > 200, "invisible colors: the test proves nothing");
                }
            }
        }
    }
    obj_free(&model);
}

/**
 * @brief the texture of the cutout tests: red, and on its left half (u < 0.5) see-through and green, so that drawing
 *        a pixel there would show
 */
image_t half_cutout_image() {
    image_t image;
    image.width = 8;
    image.height = 8;
    for (uint32_t i = 0; i < 64; ++i) image.pixels.push_back(i % 8 < 4 ? 0x0000FF00u : 0xFFFF0000u);
    return image;
}

image_t solid_image(const uint32_t color) {
    image_t image;
    image.width = 2;
    image.height = 2;
    image.pixels.assign(4, color);
    return image;
}

/**
 * @brief obj text with materials front (image 0, the cutout) and back (image 1, solid), and a mesh of it
 */
mesh_t cutout_mesh(const std::string &text, const float cutoff) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model) && model.material_name_count == 2, "cutout: parse failed");
    material_library_t library;
    library.materials.resize(2);
    library.materials[0].image = 0;
    library.materials[0].alpha_cutoff = cutoff;
    library.materials[1].image = 1;
    library.images = {half_cutout_image(), solid_image(0xFF0000FFu)};
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "cutout: build failed");
    obj_free(&model);
    return mesh;
}

/**
 * @brief a square at z = 0.25 that shows the whole cutout texture, and a bigger blue one at z = -0.25 behind it.
 *        front false leaves out the faces of the front one, its material stays
 */
mesh_t cutout_scene(const bool front, const float cutoff) {
    std::string text = "v -1 -1 0.25\nv 1 -1 0.25\nv 1 1 0.25\nv -1 1 0.25\nv -1.5 -1.5 -0.25\nv 1.5 -1.5 -0.25\nv 1.5 1.5 -0.25\nv -1.5 1.5 -0.25\n"
                       "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nusemtl front\n";
    if (front) text += "f 1/1/1 2/2/1 3/3/1 4/4/1\n";
    return cutout_mesh(text + "usemtl back\nf 5/1/1 6/2/1 7/3/1 8/4/1\n", cutoff);
}

/**
 * @brief a cutout square in front of a solid one, and first in the mesh: where its texture is see-through the one
 *        behind shows, color and depth exactly as if the front one weren't there; where it is solid it looks exactly
 *        like a square that isn't a cutout. every shading (the normals view too), filter, msaa and thread count
 */
void test_cutout_render() {
    const mesh_t scene = cutout_scene(true, 0.5f);
    const mesh_t back_only = cutout_scene(false, 0.5f);
    const mesh_t solid = cutout_scene(true, 0.0f);
    CHECK(scene.textures.size() == 3 && scene.textures[1].alpha_cutoff == 0.5f && scene.textures[2].alpha_cutoff == 0.0f &&
              solid.textures[1].alpha_cutoff == 0.0f,
          "cutout render: the cutoffs of the textures");

    constexpr uint32_t S = 64;
    buffers_t a(S, S), b(S, S), c(S, S);
    const mat4f_t identity = mat4f_identity();
    const color_t background = 0xFF202020u;
    camera_t camera;
    camera.distance = 3.0f;
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;

    for (const unsigned threads : {1u, 3u}) {
        renderer_t renderer(threads);
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_NORMALS}) {
            for (int filter = 0; filter < FILTER_COUNT; ++filter) {
                for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                    render_settings_t settings;
                    settings.shade = shade;
                    settings.filter = static_cast<texture_filter_t>(filter);
                    settings.msaa = msaa;
                    // the normals view shows both squares in the same color
                    const bool colored = shade != SHADE_NORMALS;
                    renderer.render_mesh(a.fb, a.db, &scene, &identity, &camera, &settings, &background);
                    renderer.render_mesh(b.fb, b.db, &back_only, &identity, &camera, &settings, &background);
                    renderer.render_mesh(c.fb, c.db, &solid, &identity, &camera, &settings, &background);

                    // the front square covers x and y from about 11 to 53, see-through from 14 to 29 (the texture
                    // repeats, at its very edges the filters blend in the other side) and solid from 35 to 50
                    int hole_wrong = 0, hole_blue = 0, hole_differs = 0;
                    int solid_wrong = 0, solid_red = 0;
                    for (uint32_t y = 16; y < 48; ++y) {
                        for (uint32_t x = 16; x < 28; ++x) {
                            const uint32_t p = y * S + x;
                            const uint32_t color = a.fb->buffer[p];
                            hole_wrong += color != b.fb->buffer[p] || a.db->buffer[p] != b.db->buffer[p];
                            hole_differs += (color != c.fb->buffer[p] || !colored) && a.db->buffer[p] > c.db->buffer[p];
                            hole_blue += channel(color, 0) > channel(color, 2) + 80 || !colored;
                        }
                        for (uint32_t x = 36; x < 48; ++x) {
                            const uint32_t p = y * S + x;
                            const uint32_t color = a.fb->buffer[p];
                            solid_wrong += color != c.fb->buffer[p] || a.db->buffer[p] != c.db->buffer[p];
                            solid_red += channel(color, 2) > channel(color, 0) + 80 || !colored;
                        }
                    }
                    constexpr int AREA = 32 * 12;
                    CHECK(hole_wrong == 0 && hole_blue == AREA && hole_differs == AREA,
                          "cutout render: %s, %s, msaa %d, %u threads: %d pixels of the hole wrong, %d blue, %d behind the solid square",
                          shade_mode_name(shade), texture_filter_name(settings.filter), msaa, threads, hole_wrong, hole_blue, hole_differs);
                    CHECK(solid_wrong == 0 && solid_red == AREA, "cutout render: %s, %s, msaa %d, %u threads: %d solid pixels wrong, %d red",
                          shade_mode_name(shade), texture_filter_name(settings.filter), msaa, threads, solid_wrong, solid_red);
                }
            }
        }
    }
}

/**
 * @brief msaa smooths the edge of a hole like the edge of a triangle: every sample is see-through or solid by where it
 *        lies itself. the border between the halves of the cutout square runs slightly slanted across the screen, so
 *        the pixels along it have 0 to 4 solid samples and have to show exactly that share of the square and of the
 *        one behind it. nearest filtering has no slope to follow, there the whole pixel is what its center is, like
 *        without msaa
 * @param per_x, per_y a point x right of and y below the middle of the screen is solid where per_x * x + per_y * y > 0
 */
void test_cutout_msaa_edges(const int per_x, const int per_y) {
    // the camera sees the front square as exactly 40 x 40 pixels. its texture is solid where u > 0.5
    std::string squares = "v -1.25 -1.25 1\nv 1.25 -1.25 1\nv 1.25 1.25 1\nv -1.25 1.25 1\nv -2 -2 -1\nv 2 -2 -1\nv 2 2 -1\nv -2 2 -1\n"
                          "vn 0 0 1\nvn 0.6 0 0.8\n";
    for (const int corner : {0, 1, 2, 3}) {
        const int right = corner == 1 || corner == 2 ? 1 : -1, down = corner < 2 ? 1 : -1;
        squares += "vt " + std::to_string(0.5 + 0.01 * (per_x * right + per_y * down)) + " 0\n";
    }
    const std::string front = "usemtl front\nf 1/1/2 2/2/2 3/3/2 4/4/2\n";
    const std::string back = "usemtl back\nf 5/1/1 6/2/1 7/3/1 8/4/1\n";
    const mesh_t scene = cutout_mesh(squares + front + back, 0.5f);
    const mesh_t back_only = cutout_mesh(squares + "usemtl front\n" + back, 0.5f);
    // with the texels of the cutout, those of an image without a cutoff have other colors where nobody sees them
    mesh_t solid = scene;
    for (texture_t &texture : solid.textures) texture.alpha_cutoff = 0.0f;

    constexpr int S = 64;
    buffers_t a(S, S), b(S, S), c(S, S);
    const mat4f_t identity = mat4f_identity();
    const color_t background = 0xFF202020u;
    camera_t camera;
    camera.fov_y = 1.5707963f;
    camera.distance = 3.0f;
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;
    renderer_t renderer(1);

    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_NORMALS}) {
        for (int filter = 0; filter < FILTER_COUNT; ++filter) {
            for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                render_settings_t settings;
                settings.shade = shade;
                settings.filter = static_cast<texture_filter_t>(filter);
                settings.msaa = msaa;
                renderer.render_mesh(a.fb, a.db, &scene, &identity, &camera, &settings, &background);
                renderer.render_mesh(b.fb, b.db, &back_only, &identity, &camera, &settings, &background);
                renderer.render_mesh(c.fb, c.db, &solid, &identity, &camera, &settings, &background);

                const bool smooth = msaa == 4 && filter != FILTER_NEAREST;
                int pixels[5] = {}; // with 0 to 4 solid samples
                int wrong = 0, wrong_depth = 0;
                for (int y = 13; y < 51; ++y) {
                    for (int x = 13; x < 51; ++x) {
                        uint32_t share = 0;
                        bool on_border = false;
                        for (int s = 0; s < 4; ++s) {
                            // in 1/16 pixel, all exact
                            const float sample_x = smooth ? openrast::simd::MSAA_SAMPLE_X[s] : 0.0f;
                            const float sample_y = smooth ? openrast::simd::MSAA_SAMPLE_Y[s] : 0.0f;
                            const int side = per_x * static_cast<int>(16.0f * (static_cast<float>(x - S / 2) + 0.5f + sample_x)) +
                                             per_y * static_cast<int>(16.0f * (static_cast<float>(y - S / 2) + 0.5f + sample_y));
                            share += side > 0;
                            on_border = on_border || std::abs(side) < 4; // about 1/100 pixel, rounding decides
                        }
                        if (on_border) continue;
                        ++pixels[share];

                        const size_t p = static_cast<size_t>(y) * S + static_cast<size_t>(x);
                        for (int k = 0; k < 3; ++k) {
                            const uint32_t mix = share * channel(c.fb->buffer[p], k) + (4 - share) * channel(b.fb->buffer[p], k);
                            wrong += channel(a.fb->buffer[p], k) != (mix + 2) / 4;
                        }
                        wrong_depth += a.db->buffer[p] != (share > 0 ? c.db : b.db)->buffer[p];
                    }
                }
                CHECK(wrong == 0 && wrong_depth == 0, "cutout msaa edges: %s, %s, msaa %d: %d channels and %d depths wrong", shade_mode_name(shade),
                      texture_filter_name(settings.filter), msaa, wrong, wrong_depth);
                const int fewest = std::min({pixels[1], pixels[2], pixels[3]}), most = std::max({pixels[1], pixels[2], pixels[3]});
                CHECK(pixels[0] > 600 && pixels[4] > 600 && (smooth ? fewest >= 5 : most == 0),
                      "cutout msaa edges: %s, %s, msaa %d: %d %d %d %d %d pixels with 0 to 4 solid samples", shade_mode_name(shade),
                      texture_filter_name(settings.filter), msaa, pixels[0], pixels[1], pixels[2], pixels[3], pixels[4]);
            }
        }
    }
}

/**
 * @brief the texel of the shadow map world point p falls into
 */
float shadow_depth_at(const shadow_map_t &map, const vec3f_t p) {
    const mat4f_t &m = map.world_to_texel;
    const float x = m.m[0][0] * p.x + m.m[0][1] * p.y + m.m[0][2] * p.z + m.m[0][3];
    const float y = m.m[1][0] * p.x + m.m[1][1] * p.y + m.m[1][2] * p.z + m.m[1][3];
    const int i = static_cast<int>(std::floor(x));
    const int j = static_cast<int>(std::floor(y));
    if (i < 0 || j < 0 || i >= static_cast<int>(map.size) || j >= static_cast<int>(map.size)) return NAN;
    return map.depth[static_cast<size_t>(j) * map.size + i];
}

/**
 * @brief the light comes through the holes of a cutout: its shadow map is empty there and the same as without the
 *        cutout everywhere else. and a closed box with a cutout lid casts with its back faces too: through the hole
 *        the light falls on the inside of its floor
 */
void test_cutout_shadows() {
    lighting_t lighting;
    lighting.lights[0].direction = {0.0f, 1.0f, 0.0f};
    lighting.lights[0].follow_camera = false;
    camera_t camera;
    const mat4f_t identity = mat4f_identity();

    // a square at y = 0.25 facing up, u along x: the hole is where x < 0
    const std::string square = "v -0.5 0.25 0.5\nv 0.5 0.25 0.5\nv 0.5 0.25 -0.5\nv -0.5 0.25 -0.5\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 1 0\n"
                               "usemtl front\nf 1/1/1 2/2/1 3/3/1 4/4/1\nusemtl back\n";
    // a box with sides of 1, the lid at y = 0.5 is the cutout, u along x again
    const std::string box = "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n"
                            "v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                            "usemtl front\nf 4/1 8/4 7/3 3/2\n"
                            "usemtl back\nf 5/1 6/2 7/3 8/4\nf 2/1 1/2 4/3 3/4\nf 2/1 3/2 7/3 6/4\nf 1/1 5/2 8/3 4/4\nf 1/1 2/2 6/3 5/4\n";

    for (const unsigned threads : {1u, 3u}) {
        renderer_t renderer(threads);
        for (const uint32_t size : {256u, 1024u}) {
            const mesh_t cutout = cutout_mesh(square, 0.5f);
            const mesh_t plain = cutout_mesh(square, 0.0f);
            shadow_map_t with_hole, without;
            CHECK(shadow_map_aim(&with_hole, lighting, 0, camera, {0.0f, 0.25f, 0.0f}, 0.8f, size), "cutout shadows: aim failed");
            renderer.render_shadow_map(&with_hole, &cutout, &identity);
            shadow_map_aim(&without, lighting, 0, camera, {0.0f, 0.25f, 0.0f}, 0.8f, size);
            renderer.render_shadow_map(&without, &plain, &identity);

            int holes = 0, wrong_holes = 0, wrong_solid = 0;
            for (const float z : {-0.3f, 0.0f, 0.3f}) {
                for (const float x : {-0.4f, -0.3f, -0.2f, -0.1f}) wrong_holes += shadow_depth_at(with_hole, {x, 0.25f, z}) != INFINITY;
                for (const float x : {0.1f, 0.2f, 0.3f, 0.4f}) wrong_solid += !(shadow_depth_at(with_hole, {x, 0.25f, z}) < INFINITY);
            }
            int drawn = 0, changed = 0;
            for (size_t k = 0; k < with_hole.depth.size(); ++k) {
                drawn += without.depth[k] != INFINITY;
                holes += without.depth[k] != INFINITY && with_hole.depth[k] == INFINITY;
                changed += with_hole.depth[k] != INFINITY && with_hole.depth[k] != without.depth[k];
            }
            CHECK(wrong_holes == 0 && wrong_solid == 0, "cutout shadows: %u texels, %u threads: %d holes drawn, %d solid points empty", size, threads,
                  wrong_holes, wrong_solid);
            CHECK(changed == 0 && holes > drawn * 3 / 10 && holes < drawn * 6 / 10, "cutout shadows: %u texels, %u threads: %d of %d texels empty, %d changed",
                  size, threads, holes, drawn, changed);

            const mesh_t cage = cutout_mesh(box, 0.5f);
            CHECK(cage.closed, "cutout shadows: the box isn't closed");
            shadow_map_t map;
            shadow_map_aim(&map, lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 0.9f, size);
            renderer.render_shadow_map(&map, &cage, &identity);
            int floor_wrong = 0, lid_wrong = 0;
            float lid = INFINITY;
            for (const float z : {-0.25f, 0.0f, 0.25f}) lid = std::min(lid, shadow_depth_at(map, {0.25f, 0.5f, z}));
            for (const float z : {-0.25f, 0.0f, 0.25f}) {
                const float through = shadow_depth_at(map, {-0.25f, 0.5f, z});
                floor_wrong += !(through < INFINITY && through > lid);
                lid_wrong += !(std::fabs(shadow_depth_at(map, {0.25f, 0.5f, z}) - lid) < 1e-4f);
            }
            CHECK(lid < INFINITY && floor_wrong == 0 && lid_wrong == 0, "cutout shadows: %u texels, %u threads: the floor of the box gets no light "
                  "through the lid at %d points, lid depth %g", size, threads, floor_wrong, lid);
        }
    }
}

/**
 * @brief the alpha cutoff of a material goes into its texture. an image used with several cutoffs gets a texture for
 *        each, nan counts as 0, and an image that is also a normal map keeps 0 for that
 */
void test_cutout_textures() {
    obj_model model{};
    CHECK(load_obj_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n"
                        "usemtl a\nf 1/1/1 2/2/1 3/3/1\nusemtl b\nf 1/1/1 2/2/1 3/3/1\nusemtl a\nf 1/1/1 2/2/1 3/3/1\n"
                        "usemtl c\nf 1/1/1 2/2/1 3/3/1\nusemtl d\nf 1/1/1 2/2/1 3/3/1\nusemtl e\nf 1/1/1 2/2/1 3/3/1\n",
                        &model),
          "cutout textures: parse failed");
    material_library_t library;
    library.materials.resize(5);
    for (material_t &m : library.materials) m.image = 0;
    library.materials[0].alpha_cutoff = 0.5f;
    library.materials[2].alpha_cutoff = 0.25f;
    library.materials[3].alpha_cutoff = NAN;
    library.materials[4].image = 1; // with image 0 as its normal map
    library.materials[4].normal_image = 0;
    library.images = {random_image(4, 4, 1), random_image(2, 2, 2)};

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "cutout textures: build failed");
    // white, images 0 and 1, image 0 with 0.5 and with 0.25, the flat normal map
    const std::vector<uint32_t> expected = {3, 1, 3, 4, 1, 2};
    CHECK(mesh.textures.size() == 6 && mesh.triangle_textures == expected && mesh.triangle_normal_maps.size() == 6 && mesh.triangle_normal_maps[5] == 1,
          "cutout textures: %zu textures", mesh.textures.size());
    if (mesh.textures.size() == 6) {
        CHECK(mesh.textures[1].alpha_cutoff == 0.0f && mesh.textures[2].alpha_cutoff == 0.0f && mesh.textures[3].alpha_cutoff == 0.5f &&
                  mesh.textures[4].alpha_cutoff == 0.25f && mesh.textures[5].alpha_cutoff == 0.0f,
              "cutout textures: the cutoffs");
        for (const uint32_t i : {1u, 3u, 4u}) {
            texture_t t = texture_build(library.images[0]);
            t.alpha_cutoff = mesh.textures[i].alpha_cutoff;
            texture_keep_colors(&t);
            texture_keep_coverage(&t);
            CHECK(mesh.textures[i].texels == t.texels && (t.texels == mesh.textures[1].texels) == (i == 1), "cutout textures: the texels of texture %u", i);
        }
    }

    // the first triangle with an image sets the cutoff of its texture, a copy only for the others
    library.materials[4] = library.materials[1];
    CHECK(mesh_build(&model, &library, CREASE, &mesh), "cutout textures: second build failed");
    const std::vector<uint32_t> second = {1, 3, 1, 4, 3, 3};
    CHECK(mesh.textures.size() == 5 && mesh.triangle_textures == second && mesh.textures[1].alpha_cutoff == 0.5f && mesh.textures[3].alpha_cutoff == 0.0f,
          "cutout textures: %zu textures the second time", mesh.textures.size());
    obj_free(&model);
}

/**
 * @brief only who looks at the alpha of an image gets other colors where it can't be seen. a map of what glows, or of the surface,
 *        does when it is the image of the color too: the same texels of it can be seen. everyone else gets the image bit for bit,
 *        whoever comes first
 */
void test_colors_for_whom() {
    obj_model model{};
    std::string text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    const char *names[] = {"leaf", "lamp", "wall", "bumpy", "smoke"}; // what is see-through comes last in the mesh
    for (const char *name : names) text += std::string("usemtl ") + name + "\nf 1/1 2/2 3/3\n";
    CHECK(load_obj_text(text.c_str(), &model), "colors for whom: parse failed");
    material_library_t library;
    library.images = {random_image(37, 23, 1), random_image(4, 4, 2)};
    for (uint32_t i = 0; i < 37 * 23; i += 2) library.images[0].pixels[i] &= 0x00FFFFFFu;
    library.materials.resize(5);
    for (material_t &m : library.materials) m.surface.emissive_map = m.surface.surface_map = 0;
    library.materials[0].image = 0;
    library.materials[0].alpha_cutoff = 0.5f;
    library.materials[1].image = 1; // solid, but it glows in the colors of the leaf
    library.materials[2].image = 0;
    library.materials[3].image = 1;
    library.materials[4].image = 0;
    library.materials[4].blended = true;
    library.materials[4].alpha = 0.25f; // too thin for a shadow, so its texture has no cutoff
    library.materials[4].emissive_sampler.wrap_u = WRAP_CLAMP;

    for (const bool bumpy : {false, true}) {
        // normal maps get their textures first
        library.materials[3].normal_image = bumpy ? 0 : -1;
        mesh_t mesh;
        CHECK(mesh_build(&model, &library, CREASE, &mesh) && mesh.triangle_textures.size() == 5 && mesh.triangle_surfaces.size() == 5, "colors for whom: build failed");
        if (mesh.triangle_textures.size() != 5 || mesh.triangle_surfaces.size() != 5) break;
        const auto is = [&](const int texture, const float cutoff, const bool see_through, const texture_wrap_t wrap) {
            texture_t t = texture_build(library.images[0]);
            const texture_t plain = t;
            t.alpha_cutoff = cutoff;
            t.see_through = see_through;
            t.sampler.wrap_u = wrap;
            texture_keep_colors(&t);
            if (!see_through) texture_keep_coverage(&t);
            const texture_t &got = mesh.textures[static_cast<size_t>(texture)];
            CHECK((t.texels != plain.texels) == (cutoff > 0.0f || see_through), "colors for whom: the test proves nothing");
            return got.texels == t.texels && got.alpha_cutoff == cutoff && got.see_through == see_through && got.sampler == t.sampler;
        };
        const auto color = [&](const size_t triangle) { return static_cast<int>(mesh.triangle_textures[triangle]); };
        const auto surface = [&](const size_t triangle) { return mesh.surfaces[mesh.triangle_surfaces[triangle]]; };
        // leaf, as the color of wall, smoke, and what glows of smoke. image 1, white, and a flat normal map
        CHECK(mesh.textures.size() == (bumpy ? 7u : 6u), "colors for whom: %zu textures", mesh.textures.size());
        CHECK(is(color(0), 0.5f, false, WRAP_REPEAT) && surface(0).emissive_map == color(0) && surface(0).surface_map == color(0), "colors for whom: leaf");
        CHECK(is(color(2), 0.0f, false, WRAP_REPEAT) && surface(2).emissive_map == color(2) && surface(2).surface_map == color(2), "colors for whom: wall");
        CHECK(color(1) == 2 && surface(1).emissive_map == color(2) && surface(1).surface_map == color(2), "colors for whom: lamp");
        CHECK(is(color(4), 0.0f, true, WRAP_REPEAT) && surface(4).surface_map == color(4) && is(surface(4).emissive_map, 0.0f, true, WRAP_CLAMP), "colors for whom: smoke");
        if (bumpy) CHECK(mesh.triangle_normal_maps.size() == 5 && static_cast<int>(mesh.triangle_normal_maps[3]) == color(2) && color(2) == 1, "colors for whom: bumpy");
        else CHECK(color(0) == 1, "colors for whom: the first one didn't get the texture of the image");
    }
    obj_free(&model);
}

bool write_bytes(const std::string &path, const void *data, const size_t size) {
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = std::fwrite(data, 1, size, file) == size;
    return std::fclose(file) == 0 && ok;
}

/**
 * @brief a 32 bit tga, rows from the top: an image file with an alpha channel the tests can write
 */
std::vector<uint8_t> tga_of(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    std::vector<uint8_t> out(18, 0);
    out[2] = 2;
    out[12] = static_cast<uint8_t>(width);
    out[13] = static_cast<uint8_t>(width >> 8);
    out[14] = static_cast<uint8_t>(height);
    out[15] = static_cast<uint8_t>(height >> 8);
    out[16] = 32;
    out[17] = 0x28; // 8 bits of alpha, the first row at the top
    for (const uint32_t p : pixels) {
        const uint8_t bgra[4] = {static_cast<uint8_t>(p), static_cast<uint8_t>(p >> 8), static_cast<uint8_t>(p >> 16), static_cast<uint8_t>(p >> 24)};
        out.insert(out.end(), bgra, bgra + 4);
    }
    return out;
}

uint32_t brightness(const uint32_t p) { return (channel(p, 2) * 299 + channel(p, 1) * 587 + channel(p, 0) * 114 + 500) / 1000; }

/**
 * @brief map_d makes a cutout: the alpha of the texture of map_Kd comes from its image, from the channel -imfchan
 *        names, else the alpha of an image that has one and the brightness of one that hasn't
 */
void test_alpha_maps() {
    const std::vector<mtl_material_t> parsed = mtl_parse("newmtl a\nmap_d -imfchan r -s 2 3 1 -o 0.5 0.25 0 -clamp on leaf\\mask one.png\n"
                                                         "newmtl b\nmap_d -imfchan rg x.png\nnewmtl c\nmap_Kd y.png\n");
    CHECK(parsed.size() == 3, "alpha maps: %zu materials parsed", parsed.size());
    if (parsed.size() == 3) {
        const mtl_material_t &a = parsed[0];
        CHECK(a.alpha_map.file == "leaf/mask one.png" && a.alpha_map.channel == 'r' && a.alpha_map.uv_scale.x == 2.0f && a.alpha_map.uv_scale.y == 3.0f &&
                  a.alpha_map.uv_offset.x == 0.5f && a.alpha_map.uv_offset.y == 0.25f && a.diffuse_map.file.empty() && a.diffuse_map.uv_scale.x == 1.0f,
              "alpha maps: map_d of a is '%s', channel %d", a.alpha_map.file.c_str(), a.alpha_map.channel);
        CHECK(parsed[1].alpha_map.file == "x.png" && parsed[1].alpha_map.channel == 0, "alpha maps: -imfchan rg gives channel %d", parsed[1].alpha_map.channel);
        CHECK(parsed[2].alpha_map.file.empty(), "alpha maps: c has an alpha map");
    }

    char dir_template[] = "/tmp/openrast_alpha_XXXXXX";
    const char *dir = mkdtemp(dir_template);
    CHECK(dir != nullptr, "alpha maps: mkdtemp");
    if (!dir) return;
    const std::string base = std::string(dir) + "/";

    // a 2 x 2 color and a mask of the same size, a 4 x 4 color the mask gets stretched over, a tga with alpha
    const std::vector<uint32_t> color = {0xFF102030u, 0xFF405060u, 0xFF708090u, 0xFFA0B0C0u};
    const std::vector<uint32_t> mask = {0xFF000000u, 0xFFFFFFFFu, 0xFF808080u, 0xFF20C040u};
    const std::vector<uint32_t> rgba = {0x00FF0000u, 0x8000FF00u, 0xFF0000FFu, 0x40FFFFFFu};
    std::vector<uint32_t> big(16);
    for (uint32_t i = 0; i < 16; ++i) big[i] = 0xFF000000u | (i * 0x0F0F0Fu);
    std::string error;
    const std::vector<uint8_t> tga = tga_of(rgba, 2, 2);
    const uint8_t garbage[3] = {1, 2, 3};
    const std::string mtl =
        "newmtl leaf\nmap_Kd color.png\nmap_d mask.png\n"
        "newmtl same\nmap_Kd color.png\nmap_d mask.png\n"
        "newmtl green\nmap_Kd color.png\nmap_d -imfchan g mask.png\n"
        "newmtl rgba\nmap_Kd rgba.tga\nmap_d rgba.tga\n"
        "newmtl white\nKd 0.5 0.5 0.5\nmap_d -s 2 2 1 rgba.tga\n"
        "newmtl big\nmap_Kd big.png\nmap_d mask.png\n"
        "newmtl missing\nmap_Kd color.png\nmap_d nothere.png\n"
        "newmtl broken\nmap_Kd color.png\nmap_d broken.png\n"
        "newmtl moved\nmap_Kd -o 0.5 0 color.png\nmap_d mask.png\n";
    const char *names[] = {"leaf", "same", "green", "rgba", "white", "big", "missing", "broken", "moved"};
    std::string obj = "mtllib scene.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    for (const char *name : names) obj += std::string("usemtl ") + name + "\nf 1/1 2/2 3/3\n";
    const bool written = png_write((base + "color.png").c_str(), color.data(), 2, 2, &error) && png_write((base + "mask.png").c_str(), mask.data(), 2, 2, &error) &&
                         png_write((base + "big.png").c_str(), big.data(), 4, 4, &error) && write_bytes(base + "rgba.tga", tga.data(), tga.size()) &&
                         write_bytes(base + "broken.png", garbage, sizeof(garbage)) && write_bytes(base + "scene.mtl", mtl.data(), mtl.size()) &&
                         write_bytes(base + "scene.obj", obj.data(), obj.size());
    CHECK(written, "alpha maps: writing the files: %s", error.c_str());

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(obj_load((base + "scene.obj").c_str(), &model) && materials_load((base + "scene.obj").c_str(), &model, &library, &warnings),
          "alpha maps: loading failed");

    // leaf (same and moved too), green, rgba, white, big, and color.png as it is for missing and broken
    const int images[9] = {0, 0, 1, 2, 3, 4, 5, 5, 0};
    const float cutoffs[9] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.5f};
    CHECK(library.materials.size() == 9 && library.images.size() == 6, "alpha maps: %zu materials, %zu images", library.materials.size(),
          library.images.size());
    if (library.materials.size() == 9 && library.images.size() == 6) {
        for (int m = 0; m < 9; ++m) {
            CHECK(library.materials[m].image == images[m] && library.materials[m].alpha_cutoff == cutoffs[m], "alpha maps: %s has image %d, cutoff %g",
                  names[m], library.materials[m].image, library.materials[m].alpha_cutoff);
        }
        const auto with_alpha = [](const std::vector<uint32_t> &rgb, const std::vector<uint32_t> &alpha) {
            std::vector<uint32_t> out(rgb.size());
            for (size_t i = 0; i < rgb.size(); ++i) out[i] = (rgb[i] & 0x00FFFFFFu) | (alpha[i] << 24);
            return out;
        };
        std::vector<uint32_t> light(4), green(4), stretched(16);
        for (int i = 0; i < 4; ++i) {
            light[i] = brightness(mask[i]);
            green[i] = channel(mask[i], 1);
        }
        for (int i = 0; i < 16; ++i) stretched[i] = light[(i / 8) * 2 + (i % 4) / 2];
        CHECK(light[2] == 128 && light[3] == 130, "alpha maps: brightness %u %u", light[2], light[3]);
        CHECK(library.images[0].pixels == with_alpha(color, light), "alpha maps: the brightness of the mask");
        CHECK(library.images[1].pixels == with_alpha(color, green), "alpha maps: -imfchan g");
        CHECK(library.images[2].pixels == rgba, "alpha maps: the alpha of the image itself");
        CHECK(library.images[3].pixels == with_alpha(std::vector<uint32_t>(4, 0xFFFFFFFFu), {0x00, 0x80, 0xFF, 0x40}), "alpha maps: white without map_Kd");
        CHECK(library.images[4].width == 4 && library.images[4].pixels == with_alpha(big, stretched), "alpha maps: the mask stretched");
        CHECK(library.images[5].pixels == color, "alpha maps: color.png as it is");
        CHECK(library.materials[4].uv_scale.x == 2.0f && library.materials[4].diffuse.x == 0.5f, "alpha maps: white gets the -s of map_d");
        CHECK(library.materials[8].uv_offset.x == 0.5f, "alpha maps: moved gets the -o of map_Kd");
        CHECK(library.image_paths.size() == 6 && library.image_paths[3] == base + "rgba.tga", "alpha maps: image paths");
    }
    CHECK(warnings.size() == 3, "alpha maps: %zu warnings", warnings.size());
    CHECK(contains(warnings, "alpha map nothere.png of material missing not found"), "alpha maps: no warning for the missing alpha map");
    CHECK(contains(warnings, ("alpha map " + base + "broken.png: ").c_str()), "alpha maps: no warning for the broken alpha map");
    CHECK(contains(warnings, "the alpha map of material moved has other -s or -o options than its map_Kd, it uses those of map_Kd"),
          "alpha maps: no warning for the other -o");
    for (const std::string &w : warnings) printf("    (expected) %s\n", w.c_str());

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, CREASE, &mesh) && mesh.textures.size() == 7 && mesh.textures[1].alpha_cutoff == 0.5f &&
              mesh.textures[6].alpha_cutoff == 0.0f,
          "alpha maps: mesh textures");
    obj_free(&model);

    for (const char *name : {"color.png", "mask.png", "big.png", "rgba.tga", "broken.png", "scene.mtl", "scene.obj"}) std::remove((base + name).c_str());
    rmdir(dir);
}

} // namespace

void run_texture_tests() {
    const float small_x[3] = {2.0f, 60.0f, 5.0f};
    const float small_y[3] = {3.0f, 10.0f, 61.0f};
    const float flipped_x[3] = {2.0f, 5.0f, 60.0f};
    const float flipped_y[3] = {3.0f, 61.0f, 10.0f};
    const float big_x[3] = {10.0f, 1500.25f, 200.5f};
    const float big_y[3] = {20.0f, 300.75f, 1000.0f};
    test_derivatives("derivatives, small triangle", 64, 64, small_x, small_y, {1.0f, 4.0f, 9.0f});
    test_derivatives("derivatives, small triangle the other way round", 64, 64, flipped_x, flipped_y, {1.0f, 9.0f, 4.0f});
    // past EXACT_FLOAT_EXTENT, the edges come from the double path
    test_derivatives("derivatives, big triangle", 1600, 1100, big_x, big_y, {2.0f, 0.5f, 6.0f});

    test_fast_log2();
    test_lod();
    test_mip_levels();
    test_wrap();
    test_samplers();
    test_sampler_shortcuts();
    test_anisotropic();
    test_level_lookup();
    test_mtl_parse();
    test_obj_materials();
    test_materials_load();
    test_mesh_materials();
    for (const int shift : {0, 1, -3}) test_texture_orientation(shift);
    test_filters_differ();
    test_clipped_varyings();
    test_vertex_color_scale();
    test_alpha_samplers();
    test_keep_coverage();
    test_keep_colors();
    test_invisible_colors();
    test_cutout_render();
    test_cutout_msaa_edges(20, 3);
    test_cutout_msaa_edges(-3, 20);
    test_cutout_shadows();
    test_cutout_textures();
    test_colors_for_whom();
    test_alpha_maps();
}
