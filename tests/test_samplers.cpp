/**
 * Tests for how textures want to be looked up (texture_sampler_t): what they show past their edges and whether their texels
 * are squares up close. The samplers are compared with a second version in double, pictures with those of textures that have
 * everything past the edges in their image, and both loaders have to find what the files say.
 */

#include "../src/gltf/gltf.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/soft_shadows.hpp"
#include "../src/render/texture_sample.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr float NOT_A_NUMBER = NAN;

const char *wrap_name(const texture_wrap_t wrap) {
    return wrap == WRAP_REPEAT ? "repeat" : wrap == WRAP_CLAMP ? "clamp" : wrap == WRAP_MIRROR ? "mirror" : "?";
}

std::string name_of(const texture_sampler_t &s) {
    return std::string(wrap_name(s.wrap_u)) + "/" + wrap_name(s.wrap_v) + (s.blocky ? " blocky" : "");
}

/**
 * @brief all of them, the plain one first
 */
std::vector<texture_sampler_t> all_samplers() {
    std::vector<texture_sampler_t> out;
    for (const bool blocky : {false, true}) {
        for (int u = 0; u < WRAP_COUNT; ++u) {
            for (int v = 0; v < WRAP_COUNT; ++v) out.push_back({static_cast<texture_wrap_t>(u), static_cast<texture_wrap_t>(v), blocky});
        }
    }
    return out;
}

image_t random_image(const uint32_t w, const uint32_t h, const uint32_t seed) {
    std::mt19937 rng(seed);
    image_t image;
    image.width = w;
    image.height = h;
    for (uint32_t i = 0; i < w * h; ++i) image.pixels.push_back(static_cast<uint32_t>(rng()));
    return image;
}

float lane(const __m256 v, const int i) {
    alignas(32) float out[8];
    _mm256_store_ps(out, v);
    return out[i];
}

int channel(const uint32_t pixel, const int c) {
    return static_cast<int>(pixel >> (c * 8) & 0xFF);
}

// ---- the samplers in double ----

/**
 * @brief the texel number i of a row or column shows, as the OpenGL specification says it
 */
int texel_index(const int i, const int size, const texture_wrap_t wrap) {
    if (wrap == WRAP_CLAMP) return std::clamp(i, 0, size - 1);
    if (wrap == WRAP_REPEAT) return ((i % size) + size) % size;
    const int in_two = ((i % (2 * size)) + 2 * size) % (2 * size);
    return in_two < size ? in_two : 2 * size - 1 - in_two;
}

/**
 * @brief where the look of a texture comes from: u and v, and how big a pixel is
 */
struct place_t {
    double u, v;
    double pixel_u, pixel_v; // how much they change over a pixel
};

double reference_nearest(const texture_t &t, const place_t &p, const int c) {
    const int w = static_cast<int>(t.width), h = static_cast<int>(t.height);
    const int x = texel_index(static_cast<int>(std::floor(p.u * w)), w, t.sampler.wrap_u);
    const int y = texel_index(static_cast<int>(std::floor(p.v * h)), h, t.sampler.wrap_v);
    return channel(t.texels[static_cast<size_t>(y) * t.width + static_cast<size_t>(x)], c);
}

/**
 * @brief where a blocky texture is looked up: the change from one texel to the next takes one pixel
 */
double sharpened(const double u, const double size, const double pixel) {
    const double x = u * size, border = std::floor(x + 0.5);
    const double width = std::clamp(pixel * size, 1e-6, 1.0);
    return (border + std::clamp((x - border) / width, -0.5, 0.5)) / size;
}

double reference_bilinear(const texture_t &t, const int level, const place_t &p, const int c) {
    const int w = t.level_width[level], h = t.level_height[level];
    const uint32_t *texels = &t.texels[static_cast<size_t>(t.level_offset[level])];
    const double x = (t.sampler.blocky ? sharpened(p.u, t.width, p.pixel_u) : p.u) * w - 0.5;
    const double y = (t.sampler.blocky ? sharpened(p.v, t.height, p.pixel_v) : p.v) * h - 0.5;
    const double fx = x - std::floor(x), fy = y - std::floor(y);
    double sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        const int i = texel_index(static_cast<int>(std::floor(x)) + (k & 1), w, t.sampler.wrap_u);
        const int j = texel_index(static_cast<int>(std::floor(y)) + (k >> 1), h, t.sampler.wrap_v);
        sum += channel(texels[static_cast<size_t>(j) * static_cast<size_t>(w) + static_cast<size_t>(i)], c) * (k & 1 ? fx : 1.0 - fx) * (k >> 1 ? fy : 1.0 - fy);
    }
    return sum;
}

double reference_trilinear(const texture_t &t, const double lod, const place_t &p, const int c) {
    const double inside = std::clamp(lod, 0.0, static_cast<double>(t.levels - 1));
    const int level0 = static_cast<int>(inside), level1 = std::min(level0 + 1, t.levels - 1);
    const double near = reference_bilinear(t, level0, p, c);
    return near + (reference_bilinear(t, level1, p, c) - near) * (inside - level0);
}

/**
 * @brief what a filter gives at a place
 */
struct filtered_t {
    const texture_t &t;
    texture_filter_t filter;
    double lod;                    // trilinear and anisotropic
    int count;                     // of the samples of anisotropic, along axis_u and axis_v
    double axis_u, axis_v;

    double at(const place_t &p, const int c) const {
        if (filter == FILTER_NEAREST) return reference_nearest(t, p, c);
        if (filter == FILTER_BILINEAR) return reference_bilinear(t, 0, p, c);
        if (filter == FILTER_TRILINEAR) return reference_trilinear(t, lod, p, c);
        double sum = 0.0;
        for (int k = 0; k < count; ++k) {
            const double offset = (k + 0.5) / count - 0.5;
            sum += reference_trilinear(t, lod, {p.u + offset * axis_u, p.v + offset * axis_v, p.pixel_u, p.pixel_v}, c);
        }
        return sum / count;
    }
};

/**
 * @brief every sampler with every filter: the color, the alpha and its slope at random places and at the edges
 */
void test_against_reference() {
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> coordinate(-3.0f, 4.0f), step(-1.0f, 1.0f);
    const float special[] = {0.0f, 1.0f, -1.0f, 2.0f, 0.5f / 37.0f, 1.0f - 0.5f / 37.0f, 1.0f + 0.5f / 23.0f, -0.5f / 23.0f};
    texture_t t = texture_build(random_image(37, 23, 5));

    for (const texture_sampler_t &sampler : all_samplers()) {
        t.sampler = sampler;
        for (int f = 0; f < FILTER_COUNT; ++f) {
            const texture_filter_t filter = static_cast<texture_filter_t>(f);
            double worst = 0.0, worst_slope = 0.0;
            int alpha_differs = 0, compared = 0, slopes = 0;
            for (int round = 0; round < 150; ++round) {
                alignas(32) float us[8], vs[8], d[4][8];
                for (int i = 0; i < 8; ++i) {
                    us[i] = round % 5 == 0 ? special[rng() % 8] : coordinate(rng);
                    vs[i] = round % 7 == 0 ? special[rng() % 8] : coordinate(rng);
                    // a pixel is from 1/16 of a texel to many texels wide
                    const float scale = std::ldexp(1.0f, -static_cast<int>(rng() % 9)) * 0.5f;
                    for (float(&k)[8] : d) {
                        const float s = step(rng);
                        k[i] = std::copysign(0.25f + 0.75f * std::fabs(s), s) * scale;
                    }
                }
                const __m256 u = _mm256_load_ps(us), v = _mm256_load_ps(vs);
                const __m256 ddx[2] = {_mm256_load_ps(d[0]), _mm256_load_ps(d[1])}, ddy[2] = {_mm256_load_ps(d[2]), _mm256_load_ps(d[3])};
                const texel8_t color = texture_sample(t, filter, u, v, ddx, ddy);
                const alpha8_t alpha = texture_sample<alpha8_t>(t, filter, u, v, ddx, ddy);
                const alpha_slope8_t sloped = texture_sample<alpha_slope8_t>(t, filter, u, v, ddx, ddy);
                const anisotropy8_t footprint = texture_anisotropy(t, ddx[0], ddx[1], ddy[0], ddy[1]);
                const __m256 lod = texture_lod(t, ddx[0], ddx[1], ddy[0], ddy[1]);

                for (int i = 0; i < 8; ++i) {
                    const bool along = filter == FILTER_ANISOTROPIC;
                    const filtered_t expected = {t, filter, lane(along ? footprint.lod : lod, i), static_cast<int>(lane(footprint.count, i)),
                                                 lane(footprint.axis_u, i), lane(footprint.axis_v, i)};
                    // how wide a pixel is along u and v. of the long axis a sample of anisotropic filtering only has one part
                    const auto width = [&](const int axis, const double long_axis) {
                        const double x = d[axis][i], y = d[axis + 2][i];
                        const double rest = along ? long_axis * long_axis * (1.0 - 1.0 / (expected.count * expected.count)) : 0.0;
                        return std::sqrt(std::max(x * x + y * y - rest, 0.0));
                    };
                    const place_t p = {us[i], vs[i], width(0, expected.axis_u), width(1, expected.axis_v)};
                    alpha_differs += lane(alpha.a, i) != lane(sloped.a, i);

                    // next to the border of two texels rounding decides which of them is the nearest, but not right on it
                    const auto on_edge = [](const double x) { return std::fabs(x - std::round(x)) < 1e-3 && x != std::round(x); };
                    if (filter == FILTER_NEAREST && (on_edge(p.u * t.width) || on_edge(p.v * t.height))) continue;
                    // the narrower a pixel, the more a rounding error of the coordinate counts between two texels
                    const double narrowest = sampler.blocky ? std::min({p.pixel_u * t.width, p.pixel_v * t.height, 1.0}) : 1.0;
                    const double given[4] = {lane(color.b, i), lane(color.g, i), lane(color.r, i), lane(alpha.a, i)};
                    for (int c = 0; c < 4; ++c) worst = std::max(worst, std::fabs(given[c] - expected.at(p, c)) * narrowest);
                    ++compared;

                    // the slope from two places next to each other, where it is the same on both sides and a bit further away:
                    // rounding moves the places where it changes by up to 1e-4 of a texel
                    double slope[2] = {}, bend = 0.0;
                    for (int axis = 0; axis < 2; ++axis) {
                        const double size = axis == 0 ? t.width : t.height, tiny = 1e-4 * narrowest / size, far = 1e-4 / size;
                        const double here = expected.at(p, 3);
                        const auto towards = [&](const double by) {
                            return (expected.at({p.u + (axis == 0 ? by : 0.0), p.v + (axis == 1 ? by : 0.0), p.pixel_u, p.pixel_v}, 3) - here) / by;
                        };
                        slope[axis] = (towards(tiny) + towards(-tiny)) * 0.5;
                        for (const double by : {tiny, -tiny, far, -far}) bend = std::max(bend, std::fabs(towards(by) - slope[axis]) / size);
                    }
                    if (bend * narrowest * narrowest > 1e-3) continue;
                    worst_slope = std::max({worst_slope, std::fabs(lane(sloped.da_du, i) - slope[0]) / t.width * narrowest * narrowest,
                                            std::fabs(lane(sloped.da_dv, i) - slope[1]) / t.height * narrowest * narrowest});
                    ++slopes;
                }
            }
            const char *name = texture_filter_name(filter);
            CHECK(alpha_differs == 0, "%s, %s: %d alphas are different with their slope", name_of(sampler).c_str(), name, alpha_differs);
            CHECK(compared > 1100 && worst < 0.02, "%s, %s: colors up to %g off (%d compared)", name_of(sampler).c_str(), name, worst, compared);
            CHECK(slopes > 800 && worst_slope < 0.02, "%s, %s: slopes up to %g per texel off (%d compared)", name_of(sampler).c_str(), name, worst_slope, slopes);
        }
    }
}

/**
 * @brief coordinates that aren't numbers, are infinite or huge, and pixels that are: always a color of the texture
 */
void test_broken_numbers() {
    texture_t t = texture_build(random_image(16, 8, 3));
    const float odd[] = {NOT_A_NUMBER, INFINITY, -INFINITY, 1e30f, -1e30f, 1e-30f, 0.3f, 5e8f};
    int outside = 0;
    for (const texture_sampler_t &sampler : all_samplers()) {
        t.sampler = sampler;
        for (int f = 0; f < FILTER_COUNT; ++f) {
            for (int round = 0; round < 64; ++round) {
                alignas(32) float us[8], vs[8], steps[8];
                for (int i = 0; i < 8; ++i) {
                    us[i] = odd[i];
                    vs[i] = odd[(i + round) % 8];
                    steps[i] = odd[(i * 3 + round / 8) % 8];
                }
                const __m256 u = _mm256_load_ps(us), v = _mm256_load_ps(vs), s = _mm256_load_ps(steps);
                const __m256 ddx[2] = {s, _mm256_setzero_ps()}, ddy[2] = {_mm256_setzero_ps(), s};
                const texel8_t color = texture_sample(t, static_cast<texture_filter_t>(f), u, v, ddx, ddy);
                const alpha_slope8_t sloped = texture_sample<alpha_slope8_t>(t, static_cast<texture_filter_t>(f), u, v, ddx, ddy);
                for (int i = 0; i < 8; ++i) {
                    for (const __m256 c : {color.r, color.g, color.b, sloped.a}) outside += !(lane(c, i) >= -0.01f && lane(c, i) <= 255.01f);
                }
            }
        }
    }
    CHECK(outside == 0, "%d colors aren't between 0 and 255", outside);

    struct { float u; float expected[WRAP_COUNT]; } const cases[] = {
        {0.25f, {0.25f, 0.25f, 0.25f}}, {1.0f, {0.0f, 1.0f, 1.0f}},   {1.25f, {0.25f, 1.0f, 0.75f}}, {-0.25f, {0.75f, 0.0f, 0.25f}},
        {2.25f, {0.25f, 1.0f, 0.25f}},  {-1.75f, {0.25f, 0.0f, 0.25f}}, {NOT_A_NUMBER, {0.0f, 0.0f, 0.0f}}, {INFINITY, {0.0f, 0.0f, 0.0f}},
    };
    for (const auto &c : cases) {
        for (int w = 0; w < WRAP_COUNT; ++w) {
            const float at = texture_coordinate(c.u, static_cast<texture_wrap_t>(w));
            CHECK(at == c.expected[w], "%s: %g is at %g, expected %g", wrap_name(static_cast<texture_wrap_t>(w)), c.u, at, c.expected[w]);
        }
    }
}

// ---- pictures ----

/**
 * @brief 3 x 3 times the size of image, with what a sampler shows from -1 to 2 along both axes
 */
image_t unrolled(const image_t &image, const texture_sampler_t &sampler) {
    const int w = static_cast<int>(image.width), h = static_cast<int>(image.height);
    image_t out;
    out.width = image.width * 3;
    out.height = image.height * 3;
    for (int y = -h; y < 2 * h; ++y) {
        for (int x = -w; x < 2 * w; ++x) {
            out.pixels.push_back(image.pixels[static_cast<size_t>(texel_index(y, h, sampler.wrap_v) * w + texel_index(x, w, sampler.wrap_u))]);
        }
    }
    return out;
}

/**
 * @brief a slanted square with everything a material can have, its texture coordinates go from -0.8 to 1.8
 * @param unroll the images have everything the sampler shows, which isn't used then
 */
mesh_t make_square(const texture_sampler_t &sampler, const bool unroll, const float cutoff) {
    const auto smooth = [](const double fx, const double fy, const double shift) { return 128.0 + 60.0 * std::sin(fx + shift) + 60.0 * std::cos(fy * 2.0 + shift); };
    constexpr uint32_t SIZE = 32;
    // the texels at an edge that goes on are the same up to 8 texels from it. otherwise the smaller mip levels are different:
    // past the edge of a texture they show the average of the texels in front of it, in an unrolled one only the last ones
    const auto inside = [](const uint32_t i, const texture_wrap_t wrap) { return wrap == WRAP_CLAMP ? std::clamp(i, 7u, SIZE - 8) : i; };
    image_t images[4]; // color, normals, surface, emissive
    for (int k = 0; k < 4; ++k) {
        images[k].width = images[k].height = SIZE;
        for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
            const double fx = inside(i % SIZE, sampler.wrap_u) * 0.19634954, fy = inside(i / SIZE, sampler.wrap_v) * 0.19634954;
            uint32_t pixel = 0;
            for (int c = 0; c < 4; ++c) pixel |= static_cast<uint32_t>(smooth(fx, fy, k + c * 0.7)) << (c * 8);
            images[k].pixels.push_back(k == 1 ? (pixel | 0xFFu) : pixel);
        }
    }
    material_library_t library;
    library.materials.resize(1);
    material_t &m = library.materials[0];
    for (const image_t &image : images) library.images.push_back(unroll ? unrolled(image, sampler) : image);
    library.image_paths.resize(4);
    m.image = 0;
    m.normal_image = 1;
    m.surface.surface_map = 2;
    m.surface.emissive_map = 3;
    m.surface.emissive = {0.2f, 0.2f, 0.2f};
    m.surface.metallic = m.surface.roughness = 1.0f;
    m.alpha_cutoff = cutoff;
    if (!unroll) m.image_sampler = m.normal_sampler = m.surface_sampler = m.emissive_sampler = sampler;

    const auto coordinate = [&](const double u) { return std::to_string(unroll ? (u + 1.0) / 3.0 : u); };
    std::string text = "v -1 -1 0.5\nv 1 -1 0.5\nv 1 1 -0.5\nv -1 1 -0.5\n";
    for (const int corner : {0, 1, 2, 3}) text += "vt " + coordinate(corner == 1 || corner == 2 ? 1.8 : -0.8) + " " + coordinate(corner >= 2 ? 1.8 : -0.8) + "\n";
    text += "usemtl a\nf 1/1 2/2 3/3 4/4\n";
    obj_model model{};
    mesh_t mesh;
    CHECK(load_obj_text(text.c_str(), &model) && mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "make_square");
    obj_free(&model);
    return mesh;
}

/**
 * @brief a texture that ends, repeats or is mirrored at its edges looks like one whose image has all of that, with every
 *        shading and filter, for every map of the material, its holes included
 */
void test_pictures() {
    constexpr uint32_t WIDTH = 200, HEIGHT = 160;
    buffers_t a(WIDTH, HEIGHT), b(WIDTH, HEIGHT);
    renderer_t renderer(1);
    const mat4f_t identity = mat4f_identity();
    const color_t background = 0xFF203040u;
    for (const texture_sampler_t &sampler : all_samplers()) {
        if (sampler.blocky) continue;
        for (const float cutoff : {0.0f, 0.45f}) {
            const mesh_t mesh = make_square(sampler, false, cutoff), whole = make_square(sampler, true, cutoff);
            for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
                for (int f = 0; f < FILTER_COUNT; ++f) {
                    for (const uint8_t msaa : {1, 4}) {
                        if (msaa == 4 && cutoff == 0.0f) continue;
                        render_settings_t settings;
                        settings.shade = static_cast<shade_mode_t>(shade);
                        settings.filter = static_cast<texture_filter_t>(f);
                        settings.msaa = msaa;
                        camera_t camera;
                        camera.distance = 2.4f + 2.0f * static_cast<float>(f % 2);
                        renderer.render_mesh(a.fb, a.db, &mesh, &identity, &camera, &settings, &background);
                        renderer.render_mesh(b.fb, b.db, &whole, &identity, &camera, &settings, &background);
                        int far = 0, drawn = 0, holes = 0;
                        for (uint32_t i = 0; i < WIDTH * HEIGHT; ++i) {
                            int most = 0;
                            for (int c = 0; c < 3; ++c) most = std::max(most, std::abs(channel(a.fb->buffer[i], c) - channel(b.fb->buffer[i], c)));
                            // rounding decides about the texel at a border (nearest) and about pixels at the edge of a hole
                            far += most > 3;
                            drawn += a.db->buffer[i] < INFINITY;
                            holes += (a.db->buffer[i] < INFINITY) != (b.db->buffer[i] < INFINITY);
                        }
                        CHECK(drawn > 1500 && far <= drawn / 500 && holes <= drawn / 1000, "%s, %s, %s, msaa %d, cutoff %g: %d of %d pixels differ, %d of the holes",
                              name_of(sampler).c_str(), shade_mode_name(settings.shade), texture_filter_name(settings.filter), msaa, cutoff, far, drawn, holes);
                    }
                }
            }
        }
    }
}

/**
 * @brief a slanted square with an 8 x 8 texture, 21 texels wide
 * @param blocky its texels are squares because the sampler says so, otherwise because the image has 16 x 16 for each of them
 */
mesh_t make_blocky_square(const bool blocky, const texture_wrap_t wrap, const float cutoff) {
    image_t image = random_image(8, 8, 12);
    for (uint32_t &pixel : image.pixels) pixel = (pixel & 0xFFFFFFu) | (cutoff > 0.0f && (pixel >> 24) < 100 ? 0u : 0xFF000000u);
    if (!blocky) {
        const image_t small = std::exchange(image, image_t());
        image.width = image.height = 128;
        for (uint32_t i = 0; i < 128 * 128; ++i) image.pixels.push_back(small.pixels[i / 128 / 16 * 8 + i % 128 / 16]);
    }
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.materials[0].image_sampler = {wrap, wrap, blocky};
    library.materials[0].alpha_cutoff = cutoff;
    library.images.push_back(image);
    library.image_paths.resize(1);
    obj_model model{};
    mesh_t mesh;
    const char *text = "v -1 -1 0.5\nv 1 -1 0.5\nv 1 1 -0.5\nv -1 1 -0.5\nvt -0.8 -0.8\nvt 1.8 -0.8\nvt 1.8 1.8\nvt -0.8 1.8\nusemtl a\nf 1/1 2/2 3/3 4/4\n";
    CHECK(load_obj_text(text, &model) && mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "make_blocky_square");
    obj_free(&model);
    return mesh;
}

/**
 * @brief blocky texels look like squares drawn with many samples per pixel, whatever the filter is: sharp, but without steps
 *        at their edges. with holes of that shape too
 */
void test_blocky_pictures() {
    constexpr uint32_t WIDTH = 160, HEIGHT = 128, MORE = 8;
    buffers_t a(WIDTH, HEIGHT), b(WIDTH * MORE, HEIGHT * MORE);
    renderer_t renderer(2);
    const mat4f_t identity = mat4f_identity();
    const color_t background = 0xFF203040u;
    camera_t camera;
    camera.distance = 2.2f;
    camera.yaw = 0.3f;
    for (const texture_wrap_t wrap : {WRAP_REPEAT, WRAP_CLAMP, WRAP_MIRROR}) {
        for (const float cutoff : {0.0f, 0.5f}) {
            const mesh_t blocky = make_blocky_square(true, wrap, cutoff), squares = make_blocky_square(false, wrap, cutoff);
            render_settings_t settings;
            settings.shade = SHADE_FLAT;
            settings.filter = FILTER_BILINEAR;
            renderer.render_mesh(b.fb, b.db, &squares, &identity, &camera, &settings, &background);
            settings.msaa = cutoff > 0.0f ? 4 : 1;
            double errors[FILTER_COUNT] = {};
            for (int f = 0; f < FILTER_COUNT; ++f) {
                settings.filter = static_cast<texture_filter_t>(f);
                renderer.render_mesh(a.fb, a.db, &blocky, &identity, &camera, &settings, &background);
                int count = 0;
                for (uint32_t y = 24; y < HEIGHT - 24; ++y) {
                    for (uint32_t x = 40; x < WIDTH - 40; ++x) {
                        for (int c = 0; c < 3; ++c) {
                            int sum = 0;
                            for (uint32_t k = 0; k < MORE * MORE; ++k) sum += channel(b.fb->buffer[(y * MORE + k / MORE) * WIDTH * MORE + x * MORE + k % MORE], c);
                            errors[f] += std::fabs(channel(a.fb->buffer[y * WIDTH + x], c) - sum / static_cast<double>(MORE * MORE));
                            ++count;
                        }
                    }
                }
                errors[f] /= count;
            }
            // nearest leaves steps at the edges. with holes there are only 4 samples per pixel for their edges
            const double most = (cutoff > 0.0f ? 0.45 : 0.2) * errors[FILTER_NEAREST];
            for (const texture_filter_t f : {FILTER_BILINEAR, FILTER_TRILINEAR, FILTER_ANISOTROPIC}) {
                CHECK(errors[FILTER_NEAREST] > 2.0 && errors[f] < most, "blocky, %s, cutoff %g: %s is %g off on average, nearest %g", wrap_name(wrap), cutoff, texture_filter_name(f), errors[f],
                      errors[FILTER_NEAREST]);
            }
        }
    }
}

/**
 * @brief light that bounces off a surface has the color its texture has there
 */
void test_bounced_color() {
    renderer_t renderer(2);
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    for (const texture_sampler_t &sampler : all_samplers()) {
        if (sampler.blocky || sampler.is_plain()) continue;
        const mesh_t mesh = make_square(sampler, false, 0.0f), whole = make_square(sampler, true, 0.0f), plain = make_square({}, false, 0.0f);
        soft_shadows_t soft[3];
        for (int i = 0; i < 3; ++i) {
            const placed_mesh_t placed[] = {{i == 0 ? &mesh : i == 1 ? &whole : &plain, mat4f_identity()}};
            CHECK(soft_shadows_aim(&soft[i], placed, 1, -0.6f, settings, SOFT_SHADOWS_MIN_DIRECTIONS, 1), "aim");
            renderer.render_soft_shadows(&soft[i]);
        }
        double sums[3] = {};
        for (size_t i = 0; i < soft[0].bounced.size(); ++i) {
            sums[0] += std::fabs(soft[0].bounced[i]);
            for (int k = 1; k < 3; ++k) sums[k] += std::fabs(soft[0].bounced[i] - soft[k].bounced[i]);
        }
        CHECK(sums[0] > 0.0 && sums[1] < 0.01 * sums[0] && sums[2] > 2.0 * sums[1], "%s: bounced light %g, %g off, %g off without the sampler", name_of(sampler).c_str(),
              sums[0], sums[1], sums[2]);
    }
}

// ---- where samplers come from ----

/**
 * @brief materials that want the same image in different ways each get a texture that looks it up like that
 */
void test_mesh_textures() {
    const texture_sampler_t clamp = {WRAP_CLAMP, WRAP_CLAMP, false}, blocky = {WRAP_CLAMP, WRAP_CLAMP, true}, mirror = {WRAP_MIRROR, WRAP_CLAMP, false};
    material_library_t library;
    library.images = {random_image(4, 4, 1), random_image(8, 8, 2), random_image(2, 2, 3)};
    library.image_paths.resize(3);
    library.materials.resize(7);
    std::vector<material_t> &m = library.materials;
    m[0].image = 0;
    m[1].image = 0;
    m[1].image_sampler = clamp;
    m[2].image = 0;
    m[2].image_sampler = clamp;
    m[2].alpha_cutoff = 0.5f;
    m[3].image = 1;
    m[3].image_sampler = blocky;
    m[3].surface.surface_map = 0; // as material 1 has it
    m[3].surface_sampler = clamp;
    m[4].image = 0;
    m[4].normal_image = 1; // normals get their textures first, and here not looked up like the color
    m[4].normal_sampler = clamp;
    m[5].image = 0;
    m[5].image_sampler = mirror;
    m[6].image = 2; // a cutout that gives off light where it is bright, both from one image
    m[6].image_sampler = m[6].emissive_sampler = mirror;
    m[6].alpha_cutoff = 0.25f;
    m[6].surface.emissive_map = 2;
    std::string text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    for (const char *name : {"a", "b", "c", "d", "e", "f", "g"}) text += std::string("usemtl ") + name + "\nf 1/1 2/2 3/3\n";
    obj_model model{};
    mesh_t mesh;
    CHECK(load_obj_text(text.c_str(), &model) && mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh_build");
    obj_free(&model);

    const auto color = [&](const size_t t) -> const texture_t & { return mesh.textures[mesh.triangle_textures[t]]; };
    CHECK(color(0).sampler.is_plain() && color(1).sampler == clamp && color(2).sampler == clamp && color(3).sampler == blocky && color(4).sampler.is_plain() &&
          color(5).sampler == mirror && color(6).sampler == mirror, "samplers");
    CHECK(mesh.triangle_textures[0] == mesh.triangle_textures[4] && color(1).alpha_cutoff == 0.0f && color(2).alpha_cutoff == 0.5f, "cutoffs");
    const texture_t &normals = mesh.textures[mesh.triangle_normal_maps[4]];
    CHECK(normals.width == 8 && normals.sampler == clamp, "normal map");
    const surface_t &surface = mesh.surfaces[mesh.triangle_surfaces[3]];
    CHECK(surface.surface_map == static_cast<int>(mesh.triangle_textures[1]), "the surface map isn't the texture it could share");
    CHECK(mesh.surfaces[mesh.triangle_surfaces[6]].emissive_map == static_cast<int>(mesh.triangle_textures[6]), "the emissive map isn't the texture it could share");
    // white, 4 of the first image, 2 of the second and 1 of the third, flat normals
    CHECK(mesh.textures.size() == 9, "%zu textures", mesh.textures.size());
}

void test_mtl() {
    const std::vector<mtl_material_t> parsed = mtl_parse("newmtl a\nmap_Kd -clamp on a.png\nmap_Bump -bm 2 -clamp on -s 2 2 b.png\nmap_d -clamp off c.png\nmap_Ke d.png\n"
                                                         "newmtl b\nmap_Kd -clamp\n");
    CHECK(parsed.size() == 2 && parsed[0].diffuse_map.clamp && parsed[0].diffuse_map.file == "a.png" && parsed[0].bump_map.clamp && parsed[0].bump_map.file == "b.png" &&
          parsed[0].bump_map.uv_scale.x == 2.0f && !parsed[0].alpha_map.clamp && parsed[0].alpha_map.file == "c.png" && !parsed[0].emissive_map.clamp, "-clamp");

    // a slope towards the right: past its edges only a texture that repeats jumps back
    image_t heights;
    heights.width = 16;
    heights.height = 4;
    for (uint32_t i = 0; i < 64; ++i) heights.pixels.push_back(0xFF000000u | (i % 16 * 8u) * 0x010101u);
    constexpr float STEEP = 100.0f;
    const image_t repeats = normal_map_from_heights(heights, STEEP), ends = normal_map_from_heights(heights, STEEP, false);
    const auto lean = [](const image_t &image, const uint32_t x) { return channel(image.pixels[16 + x], 2) - 128; };
    CHECK(lean(ends, 0) < 0 && lean(ends, 15) < 0 && lean(ends, 0) > lean(ends, 1) && lean(repeats, 0) > 0 && lean(repeats, 15) > 0, "normals at the edges: %d %d %d, %d %d",
          lean(ends, 0), lean(ends, 1), lean(ends, 15), lean(repeats, 0), lean(repeats, 15));
    CHECK(std::equal(repeats.pixels.begin() + 17, repeats.pixels.begin() + 31, ends.pixels.begin() + 17), "normals inside are different");
    image_t turned = heights;
    std::swap(turned.width, turned.height);
    for (uint32_t i = 0; i < 64; ++i) turned.pixels[i] = 0xFF000000u | (i / 4 * 8u) * 0x010101u;
    const image_t down = normal_map_from_heights(turned, STEEP, false);
    const int upper = channel(down.pixels[1], 1) - 128, middle = channel(down.pixels[5], 1) - 128, lower = channel(down.pixels[61], 1) - 128;
    CHECK(std::abs(middle) > 20 && upper == lower && upper * middle > 0 && std::abs(upper) < std::abs(middle), "normals at the upper and lower edge: %d %d %d", upper, middle, lower);
}

/**
 * @brief -clamp of every map in files on disk, and that bump maps know about it
 */
void test_mtl_files() {
    char directory[] = "/tmp/openrast_samplers_XXXXXX";
    if (!mkdtemp(directory)) {
        CHECK(false, "no temporary directory");
        return;
    }
    const std::string dir = std::string(directory) + "/";
    image_t heights = random_image(12, 5, 9);
    for (uint32_t &pixel : heights.pixels) pixel = 0xFF000000u | (pixel & 0xFF) * 0x010101u;
    const image_t color = random_image(6, 4, 8);
    const auto write_text = [&](const char *name, const std::string &text) {
        FILE *file = std::fopen((dir + name).c_str(), "w");
        if (!file) return false;
        const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
        return std::fclose(file) == 0 && written;
    };
    std::string error, mtl, obj = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    for (const char *material : {"all -clamp on", "none -clamp off", "metal -clamp on", "holes -clamp on"}) {
        const std::string name = std::string(material).substr(0, std::string(material).find(' ')), option = std::string(material).substr(name.size());
        mtl += "newmtl " + name + "\n";
        if (name == "metal") mtl += "map_Pm" + option + " c.png\n";
        else if (name == "holes") mtl += "map_d" + option + " c.png\n";
        else mtl += "map_Kd" + option + " c.png\nbump" + option + " -bm 50 h.png\nmap_Pr" + option + " c.png\nmap_Ke" + option + " c.png\n";
        obj += "usemtl " + name + "\nf 1/1 2/2 3/3\n";
    }
    CHECK(png_write((dir + "c.png").c_str(), color.pixels.data(), color.width, color.height, &error) &&
          png_write((dir + "h.png").c_str(), heights.pixels.data(), heights.width, heights.height, &error) && write_text("m.mtl", mtl) && write_text("m.obj", obj),
          "writing the files: %s", error.c_str());

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(obj_load((dir + "m.obj").c_str(), &model) && materials_load((dir + "m.obj").c_str(), &model, &library, &warnings) && warnings.empty(), "loading the files");
    const std::vector<material_t> &m = library.materials;
    CHECK(m.size() == 4, "%zu materials", m.size());
    if (m.size() == 4) {
        const texture_sampler_t plain, clamp = {WRAP_CLAMP, WRAP_CLAMP, false};
        CHECK(m[0].image_sampler == clamp && m[0].normal_sampler == clamp && m[0].surface_sampler == clamp && m[0].emissive_sampler == clamp, "-clamp on");
        CHECK(m[1].image_sampler == plain && m[1].normal_sampler == plain && m[1].surface_sampler == plain && m[1].emissive_sampler == plain, "-clamp off");
        CHECK(m[2].surface_sampler == clamp && m[2].image_sampler == plain && m[3].image_sampler == clamp, "-clamp on of map_Pm and map_d");
        CHECK(m[0].image == m[1].image && m[0].normal_image >= 0 && m[1].normal_image >= 0 && m[0].normal_image != m[1].normal_image, "images");
        if (m[0].normal_image >= 0 && m[1].normal_image >= 0) {
            CHECK(library.images[static_cast<size_t>(m[0].normal_image)].pixels == normal_map_from_heights(heights, 50.0f, false).pixels, "the slopes of a bump map with -clamp on");
            CHECK(library.images[static_cast<size_t>(m[1].normal_image)].pixels == normal_map_from_heights(heights, 50.0f, true).pixels, "the slopes of a bump map that repeats");
        }
    }
    obj_free(&model);
    for (const char *name : {"c.png", "h.png", "m.mtl", "m.obj"}) unlink((dir + name).c_str());
    rmdir(directory);
}

void test_gltf() {
    // a 1 x 1 png
    const std::string png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const std::string json =
        "{\"asset\":{\"version\":\"2.0\"},\"images\":[{\"uri\":\"" + png + "\"}],"
        "\"samplers\":[{\"wrapS\":33071,\"wrapT\":33648},{\"magFilter\":9728,\"wrapS\":10497},{\"magFilter\":9729,\"minFilter\":9984,\"wrapS\":\"x\",\"wrapT\":5},{\"wrapS\":33648}],"
        "\"textures\":[{\"source\":0,\"sampler\":0},{\"source\":0,\"sampler\":1},{\"source\":0,\"sampler\":2},{\"source\":0},{\"source\":0,\"sampler\":9},{\"source\":0,\"sampler\":3}],"
        "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicRoughnessTexture\":{\"index\":1}},\"normalTexture\":{\"index\":5},"
        "\"emissiveTexture\":{\"index\":0},\"emissiveFactor\":[1,1,1]},"
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":2}},\"normalTexture\":{\"index\":3},\"occlusionTexture\":{\"index\":5}},"
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":4}}}]}";
    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    std::string error;
    const bool ok = gltf_parse(reinterpret_cast<const uint8_t *>(json.data()), json.size(), "", &model, &library, &warnings, &error);
    CHECK(ok && library.materials.size() == 3, "%s", error.c_str());
    if (ok && library.materials.size() == 3) {
        const texture_sampler_t plain, first = {WRAP_CLAMP, WRAP_MIRROR, false}, blocky = {WRAP_REPEAT, WRAP_REPEAT, true}, mirror = {WRAP_MIRROR, WRAP_REPEAT, false};
        const std::vector<material_t> &m = library.materials;
        CHECK(m[0].image == 0 && m[0].image_sampler == first && m[0].surface_sampler == blocky && m[0].normal_sampler == mirror && m[0].emissive_sampler == first, "first material");
        CHECK(m[1].image_sampler == plain && m[1].normal_sampler == plain && m[1].surface_sampler == mirror && m[1].emissive_sampler == plain, "second material");
        CHECK(m[2].image == 0 && m[2].image_sampler == plain, "a sampler that doesn't exist");
    }
    obj_free(&model);
}

} // namespace

/**
 * @brief how textures want to be looked up: wrap modes and blocky texels
 */
void run_sampler_tests() {
    test_against_reference();
    test_broken_numbers();
    test_pictures();
    test_blocky_pictures();
    test_bounced_color();
    test_mesh_textures();
    test_mtl();
    test_mtl_files();
    test_gltf();
}
