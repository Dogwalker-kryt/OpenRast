/**
 * Tests for the parts that are easy to get subtly wrong: the fill rule, perspective correct
 * interpolation, clipping and the mesh build. Run with `make test`, or only some of the groups in GROUPS (at
 * the end of this file) with `make test ARGS="raster texture"`.
 */

#include "../src/rasterizer/simd/triangle_shaded_avx2.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shading.hpp"
#include "../src/render/thread_pool.hpp"
#include "fuzz/fuzz_render.hpp"
#include "test_common.hpp"
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using openrast::simd::pixel_rect_t;
using openrast::simd::raster_triangle_t;

int g_checks = 0;
int g_failures = 0;

/**
 * @brief color and depth planes for 1 sample per pixel or 4 msaa samples, like the renderer keeps them
 */
struct sample_planes_t {
    int samples;
    uint32_t width;
    uint32_t height;
    std::vector<uint32_t> color;
    std::vector<float> depth;

    sample_planes_t(const int s, const uint32_t w, const uint32_t h)
        : samples(s), width(w), height(h), color(static_cast<size_t>(s) * w * h, 0), depth(static_cast<size_t>(s) * w * h, INFINITY) {}

    size_t plane() const { return static_cast<size_t>(width) * height; }
    size_t index(const int s, const int32_t x, const int32_t y) const {
        return static_cast<size_t>(s) * plane() + static_cast<size_t>(y) * width + static_cast<size_t>(x);
    }
    openrast::simd::sample_target_t target() { return {color.data(), depth.data(), width, plane()}; }
    pixel_rect_t rect() const { return {0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1}; }
    // where sample s sits relative to the pixel center
    float sample_x(const int s) const { return samples > 1 ? openrast::simd::MSAA_SAMPLE_X[s] : 0.0f; }
    float sample_y(const int s) const { return samples > 1 ? openrast::simd::MSAA_SAMPLE_Y[s] : 0.0f; }
};

/**
 * @brief fills tri into planes with as many samples as they have
 * @return false when it covers no pixel, else bounds are the pixels it could have drawn
 */
template <int N, typename Shader>
static bool fill_samples(sample_planes_t &planes, const raster_triangle_t<N> &tri, const Shader &shader, pixel_rect_t *bounds) {
    const double area = openrast::simd::triangle_area_exact(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2]);
    const float reach = planes.samples > 1 ? openrast::simd::MSAA_REACH : 0.0f;
    if (area == 0.0 || !openrast::simd::triangle_pixel_bounds(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2], planes.rect(), bounds, reach)) {
        return false;
    }

    if (planes.samples == 1) {
        openrast::simd::fill_triangle_shaded<1>(planes.target(), tri, static_cast<float>(area), *bounds, shader);
    } else {
        openrast::simd::fill_triangle_shaded<openrast::simd::MSAA_SAMPLES>(planes.target(), tri, static_cast<float>(area), *bounds, shader);
    }
    return true;
}

/**
 * @brief fills one flat triangle at depth 0, samples it draws get counted in hits and the planes cleared again
 */
static void fill_flat(sample_planes_t &planes, const float *x, const float *y, std::vector<int> &hits) {
    raster_triangle_t<0> tri{};
    for (int k = 0; k < 3; ++k) {
        tri.x[k] = openrast::simd::snap_to_subpixel(x[k]);
        tri.y[k] = openrast::simd::snap_to_subpixel(y[k]);
        tri.z[k] = 0.0f;
        tri.inv_w[k] = 1.0f;
    }

    pixel_rect_t bounds;
    if (!fill_samples(planes, tri, flat_shader_t{_mm256_set1_epi32(-1)}, &bounds)) return;

    // the fill never writes outside bounds, so only that part has to be counted and cleared
    for (int s = 0; s < planes.samples; ++s) {
        for (int32_t py = bounds.min_y; py <= bounds.max_y; ++py) {
            for (int32_t px = bounds.min_x; px <= bounds.max_x; ++px) {
                const size_t i = planes.index(s, px, py);
                hits[i] += planes.color[i] != 0;
                planes.color[i] = 0;
                planes.depth[i] = INFINITY;
            }
        }
    }
}

/**
 * @brief a tile whose pixels are the only memory around: every row has a page of its own, behind or in front of one nobody may
 *        touch, and the tile lies at the end of its pages or at their start
 */
struct guarded_tile_t {
    static constexpr size_t PAGE_PIXELS = 1024; // 4 bytes each
    static constexpr int32_t HEIGHT = 11;

    int samples;
    char *memory;

    explicit guarded_tile_t(const int s) : samples(s) {
        void *all = mmap(nullptr, bytes(), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(all != MAP_FAILED, "guarded tile: no memory");
        memory = static_cast<char *>(all);
        for (size_t row = 0; row < rows(); ++row) CHECK(mprotect(row_at(row), PAGE_PIXELS * 4, PROT_READ | PROT_WRITE) == 0, "guarded tile: no memory");
    }
    ~guarded_tile_t() { munmap(memory, bytes()); }
    guarded_tile_t(const guarded_tile_t &) = delete;
    guarded_tile_t &operator=(const guarded_tile_t &) = delete;

    // all rows of all color planes, then those of the depth planes
    size_t rows() const { return static_cast<size_t>(samples) * HEIGHT * 2; }
    size_t bytes() const { return (rows() * 2 + 1) * PAGE_PIXELS * 4; }
    char *row_at(const size_t row) const { return memory + (row * 2 + 1) * PAGE_PIXELS * 4; }
    openrast::simd::sample_target_t target() const {
        return {reinterpret_cast<uint32_t *>(row_at(0)), reinterpret_cast<float *>(row_at(rows() / 2)), PAGE_PIXELS * 2, PAGE_PIXELS * 2 * HEIGHT};
    }
};

/**
 * @brief triangles in tiles of every width, drawn with stores that write 8 pixels at once and with those that only touch what the
 *        triangle covers: both have to give the same, and nothing outside of the tile may be touched, it belongs to other threads
 */
template <int S, typename Shader>
static void test_tiles_of_every_width(const char *name, const uint32_t seed) {
    constexpr int32_t H = guarded_tile_t::HEIGHT, PAGE = guarded_tile_t::PAGE_PIXELS;
    const guarded_tile_t careful(S), whole(S);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> depth(-1.0f, 1.0f);
    int drawn = 0, different = 0;
    for (int32_t width = 1; width <= 40; ++width) {
        for (const bool at_the_end : {false, true}) {
            const int32_t left = at_the_end ? PAGE - width : 0;
            const pixel_rect_t tile = {left, 0, left + width - 1, H - 1};
            // every pixel has something of its own before, so it shows when one of them changes
            for (size_t row = 0; row < careful.rows(); ++row) {
                for (int32_t x = 0; x < PAGE; ++x) {
                    const uint32_t color = rng();
                    const float z = depth(rng);
                    std::memcpy(careful.row_at(row) + x * 4, row < careful.rows() / 2 ? static_cast<const void *>(&color) : &z, 4);
                }
                std::memcpy(whole.row_at(row), careful.row_at(row), PAGE * 4);
            }
            for (int i = 0; i < 40; ++i) {
                // most of them stick out of the tile, every second one is small
                const float size = i % 2 == 0 ? 6.0f : 60.0f;
                std::uniform_real_distribution<float> around(-size, size), over(-2.0f, 2.0f + static_cast<float>(width)), down(0.0f, H);
                const float middle_x = static_cast<float>(left) + over(rng), middle_y = down(rng);
                raster_triangle_t<0> tri{};
                for (int k = 0; k < 3; ++k) {
                    tri.x[k] = openrast::simd::snap_to_subpixel(middle_x + around(rng));
                    tri.y[k] = openrast::simd::snap_to_subpixel(middle_y + around(rng));
                    tri.z[k] = depth(rng);
                    tri.inv_w[k] = 1.0f;
                }
                const double area = openrast::simd::triangle_area_exact(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2]);
                pixel_rect_t bounds;
                if (area == 0.0 || !openrast::simd::triangle_pixel_bounds(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2], tile, &bounds,
                                                                          S > 1 ? openrast::simd::MSAA_REACH : 0.0f)) {
                    continue;
                }
                const Shader shader{_mm256_set1_epi32(static_cast<int>(rng()))};
                openrast::simd::fill_triangle_shaded<S>(careful.target(), tri, static_cast<float>(area), bounds, shader);
                openrast::simd::fill_triangle_shaded<S>(whole.target(), tri, static_cast<float>(area), bounds, tile, shader);
                ++drawn;
            }
            for (size_t row = 0; row < careful.rows(); ++row) different += std::memcmp(careful.row_at(row), whole.row_at(row), PAGE * 4) != 0;
        }
    }
    CHECK(drawn > 1500, "%s in tiles of every width: only %d triangles", name, drawn);
    CHECK(different == 0, "%s in tiles of every width: %d rows of pixels are different", name, different);
}

/**
 * @brief a shader for depth maps
 */
struct depth_probe_t {
    static constexpr bool DEPTH_ONLY = true;
    __m256i unused;
};

/**
 * @brief rasterizes a jittered grid of triangles that covers more than the whole framebuffer,
 *        one triangle at a time, and checks that every pixel (or msaa sample) got hit by exactly one triangle
 * @param snap rounds every vertex to a multiple of snap pixels (0 = no rounding), with 0.5 lots of
 *        vertices and edges go exactly through pixel centers, which is where the top left rule matters
 */
static void test_watertight_grid(const char *name, const uint32_t W, const uint32_t H, const float snap, const uint32_t seed, const int samples = 1) {
    constexpr int CELLS = 9;
    const float CELL = static_cast<float>(std::max(W, H)) / (CELLS - 2);

    sample_planes_t planes(samples, W, H);
    std::mt19937 rng(seed);
    // at most a fifth of a cell keeps every quad convex, so both diagonals split it into 2 triangles that don't overlap
    std::uniform_real_distribution<float> jitter(-0.2f * CELL, 0.2f * CELL);
    std::bernoulli_distribution coin(0.5);

    // grid points from -CELL to past the far edge, the border ones stay put so the grid covers everything
    float gx[CELLS + 1][CELLS + 1];
    float gy[CELLS + 1][CELLS + 1];
    for (int j = 0; j <= CELLS; ++j) {
        for (int i = 0; i <= CELLS; ++i) {
            const bool border = i == 0 || j == 0 || i == CELLS || j == CELLS;
            float x = -CELL + i * CELL + (border ? 0.0f : jitter(rng));
            float y = -CELL + j * CELL + (border ? 0.0f : jitter(rng));
            if (snap > 0.0f) {
                x = std::round(x / snap) * snap;
                y = std::round(y / snap) * snap;
            }
            gx[j][i] = x;
            gy[j][i] = y;
        }
    }

    std::vector<int> hits(planes.color.size(), 0);
    int triangles = 0;

    const auto add = [&](const int ja, const int ia, const int jb, const int ib, const int jc, const int ic) {
        float x[3] = {gx[ja][ia], gx[jb][ib], gx[jc][ic]};
        float y[3] = {gy[ja][ia], gy[jb][ib], gy[jc][ic]};
        // both windings have to work
        if (coin(rng)) {
            std::swap(x[1], x[2]);
            std::swap(y[1], y[2]);
        }

        fill_flat(planes, x, y, hits);
        ++triangles;
    };

    for (int j = 0; j < CELLS; ++j) {
        for (int i = 0; i < CELLS; ++i) {
            // split every cell along a random diagonal
            if (coin(rng)) {
                add(j, i, j, i + 1, j + 1, i + 1);
                add(j, i, j + 1, i + 1, j + 1, i);
            } else {
                add(j, i, j, i + 1, j + 1, i);
                add(j, i + 1, j + 1, i + 1, j + 1, i);
            }
        }
    }

    int holes = 0;
    int doubles = 0;
    for (const int h : hits) {
        holes += h == 0;
        doubles += h > 1;
    }

    CHECK(holes == 0 && doubles == 0, "%s, %d samples: %d triangles, %d samples never drawn, %d drawn more than once", name, samples, triangles, holes, doubles);
}

/**
 * @brief thin triangles around one shared vertex, the pixel (or sample) under it has to be drawn exactly once
 * @param radius small fans take the float path, big ones the double path
 */
static void test_watertight_fan(const char *name, const float cx, const float cy, const float radius, const int samples = 1) {
    constexpr uint32_t W = 40;
    constexpr uint32_t H = 40;
    constexpr int SLICES = 37;

    sample_planes_t planes(samples, W, H);
    std::vector<int> hits(planes.color.size(), 0);

    // the outer corners are snapped once, so neighbouring slices really share them
    float rim_x[SLICES];
    float rim_y[SLICES];
    for (int s = 0; s < SLICES; ++s) {
        const float a = 6.28318530718f * s / SLICES;
        rim_x[s] = openrast::simd::snap_to_subpixel(cx + radius * std::cos(a));
        rim_y[s] = openrast::simd::snap_to_subpixel(cy + radius * std::sin(a));
    }

    for (int s = 0; s < SLICES; ++s) {
        const int n = (s + 1) % SLICES;
        const float x[3] = {cx, rim_x[s], rim_x[n]};
        const float y[3] = {cy, rim_y[s], rim_y[n]};

        fill_flat(planes, x, y, hits);
    }

    // only samples well inside the fan count, the rim is a polygon and not a circle
    int bad = 0;
    for (int s = 0; s < samples; ++s) {
        for (int32_t y = 0; y < static_cast<int32_t>(H); ++y) {
            for (int32_t x = 0; x < static_cast<int32_t>(W); ++x) {
                const float dx = x + 0.5f + planes.sample_x(s) - cx;
                const float dy = y + 0.5f + planes.sample_y(s) - cy;
                if (dx * dx + dy * dy < 0.9f * radius * radius) bad += hits[planes.index(s, x, y)] != 1;
            }
        }
    }

    CHECK(bad == 0, "%s, %d samples: %d samples not hit exactly once", name, samples, bad);
}

/**
 * @brief blocks of all sizes in and around triangles of all sizes: what classify_block() says about them against every sample
 *        there, one by one
 */
static void test_blocks(const char *name, const int samples, const uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const float reach = samples > 1 ? openrast::simd::MSAA_REACH : 0.0f;
    int found[3] = {0, 0, 0}, wrong[3] = {0, 0, 0}, none = 0;
    for (int round = 0; round < 20000; ++round) {
        // up to 4096 pixels, every second one with corners in the middle of pixels
        const float size = std::exp2(1.0f + 11.0f * unit(rng));
        const float from_x = std::round(3000.0f * unit(rng)) - 1000.0f, from_y = std::round(3000.0f * unit(rng)) - 1000.0f;
        float x[3], y[3];
        for (int k = 0; k < 3; ++k) {
            const float step = round % 2 == 0 ? 1.0f : 16.0f;
            x[k] = openrast::simd::snap_to_subpixel(from_x + std::round(size * unit(rng) * step) / step + 0.5f);
            y[k] = openrast::simd::snap_to_subpixel(from_y + std::round(size * unit(rng) * step) / step + 0.5f);
        }
        const double area = openrast::simd::triangle_area_exact(x[0], y[0], x[1], y[1], x[2], y[2]);
        if (area == 0.0) continue;
        const int second = area < 0.0 ? 2 : 1, third = 3 - second;
        openrast::simd::edge_setup_t edges;
        openrast::simd::setup_edges(_mm_setr_ps(x[0], x[second], x[third], x[0]), _mm_setr_ps(y[0], y[second], y[third], y[0]), edges);
        const exact_triangle_t exact(x, y);

        const int32_t block_x = static_cast<int32_t>(from_x + size * unit(rng)) - 4, block_y = static_cast<int32_t>(from_y + size * unit(rng)) - 4;
        const int32_t longest = round % 8 == 0 ? 64 : 8;
        const pixel_rect_t block = {block_x, block_y, block_x + static_cast<int32_t>(rng() % longest), block_y + static_cast<int32_t>(rng() % longest)};
        int count = 0, inside = 0;
        for (int32_t py = block.min_y; py <= block.max_y; ++py) {
            for (int32_t px = block.min_x; px <= block.max_x; ++px) {
                for (int s = 0; s < samples; ++s) {
                    const int64_t to_x = samples > 1 ? std::lround(openrast::simd::MSAA_SAMPLE_X[s] * 16.0f) : 0;
                    const int64_t to_y = samples > 1 ? std::lround(openrast::simd::MSAA_SAMPLE_Y[s] * 16.0f) : 0;
                    inside += exact.inside(px * 16 + 8 + to_x, py * 16 + 8 + to_y);
                    ++count;
                }
            }
        }
        const openrast::simd::block_cover_t cover = openrast::simd::classify_block(edges, block, reach);
        ++found[cover];
        none += inside == 0;
        wrong[0] += cover == openrast::simd::BLOCK_OUTSIDE && inside != 0;
        wrong[1] += cover == openrast::simd::BLOCK_INSIDE && inside != count;
        // with one sample per pixel the corners it looks at are samples themselves
        wrong[2] += samples == 1 && inside == count && cover != openrast::simd::BLOCK_INSIDE;
    }
    CHECK(wrong[0] == 0 && wrong[1] == 0 && wrong[2] == 0, "%s: %d blocks aren't all outside, %d aren't all inside, %d are but it doesn't know", name,
          wrong[0], wrong[1], wrong[2]);
    CHECK(found[openrast::simd::BLOCK_INSIDE] > 500 && found[openrast::simd::BLOCK_PARTIAL] > 2000, "%s: only %d blocks inside, %d at edges", name,
          found[openrast::simd::BLOCK_INSIDE], found[openrast::simd::BLOCK_PARTIAL]);
    // most of those that nothing of the triangle is in lie all on the outer side of one edge
    CHECK(found[openrast::simd::BLOCK_OUTSIDE] > none * 9 / 10, "%s: found %d of %d blocks outside", name, found[openrast::simd::BLOCK_OUTSIDE], none);
}

/**
 * @brief hands the first varying through as raw float bits, so the test can read back the exact value
 */
struct passthrough_shader_t {
    __m256i shade(const __m256 *var) const { return _mm256_castps_si256(var[0]); }
};

/**
 * @brief a triangle with a different w at every corner, the varying has to follow the perspective
 */
static void test_perspective_interpolation() {
    constexpr uint32_t W = 64;
    constexpr uint32_t H = 64;
    buffers_t buf(W, H);
    buf.clear();

    const float x[3] = {2.0f, 60.0f, 5.0f};
    const float y[3] = {3.0f, 10.0f, 61.0f};
    const float w[3] = {1.0f, 4.0f, 9.0f};
    const float v[3] = {10.0f, -20.0f, 70.0f};

    raster_triangle_t<1> tri{};
    for (int k = 0; k < 3; ++k) {
        tri.x[k] = x[k];
        tri.y[k] = y[k];
        tri.z[k] = 0.5f;
        tri.inv_w[k] = 1.0f / w[k];
        tri.var[k][0] = v[k];
    }

    const double area = openrast::simd::triangle_area_exact(x[0], y[0], x[1], y[1], x[2], y[2]);
    pixel_rect_t bounds;
    openrast::simd::triangle_pixel_bounds(x[0], y[0], x[1], y[1], x[2], y[2], buf.rect(), &bounds);
    openrast::simd::fill_triangle_shaded(buf.fb, buf.db, tri, static_cast<float>(area), bounds, passthrough_shader_t{});

    int checked = 0;
    double worst = 0.0;
    for (uint32_t py = 0; py < H; ++py) {
        for (uint32_t px = 0; px < W; ++px) {
            if (buf.db->buffer[py * W + px] == INFINITY) continue;

            // reference in double: screen space barycentrics, then weighted by 1 / w
            const double sx = px + 0.5;
            const double sy = py + 0.5;
            const double d = (double(x[1]) - x[0]) * (double(y[2]) - y[0]) - (double(y[1]) - y[0]) * (double(x[2]) - x[0]);
            const double b1 = ((sx - x[0]) * (double(y[2]) - y[0]) - (sy - y[0]) * (double(x[2]) - x[0])) / d;
            const double b2 = ((double(x[1]) - x[0]) * (sy - y[0]) - (double(y[1]) - y[0]) * (sx - x[0])) / d;
            const double b0 = 1.0 - b1 - b2;
            const double expected = (b0 * v[0] / w[0] + b1 * v[1] / w[1] + b2 * v[2] / w[2]) / (b0 / w[0] + b1 / w[1] + b2 / w[2]);

            float got;
            std::memcpy(&got, &buf.fb->buffer[py * W + px], sizeof(got));
            worst = std::max(worst, std::fabs(got - expected));
            ++checked;
        }
    }

    CHECK(checked > 1000, "perspective: only %d pixels were drawn", checked);
    CHECK(worst < 1e-3, "perspective: worst error %g over %d pixels", worst, checked);
}

static vec3f_t sub3(const vec3f_t a, const vec3f_t b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

/**
 * @return how many triangles are wound against their vertex normals
 */
static int count_misoriented(const mesh_t &mesh) {
    int bad = 0;
    for (size_t t = 0; t < mesh.triangle_count(); ++t) {
        const uint32_t *i = &mesh.indexes[t * 3];
        const vec3f_t n = vec3f_cross(sub3(mesh.positions[i[1]], mesh.positions[i[0]]), sub3(mesh.positions[i[2]], mesh.positions[i[0]]));
        const vec3f_t s = {
            mesh.normals[i[0]].x + mesh.normals[i[1]].x + mesh.normals[i[2]].x,
            mesh.normals[i[0]].y + mesh.normals[i[1]].y + mesh.normals[i[2]].y,
            mesh.normals[i[0]].z + mesh.normals[i[1]].z + mesh.normals[i[2]].z,
        };
        bad += vec3f_dot(n, s) <= 0.0f;
    }
    return bad;
}

static const char *CUBE_POSITIONS = "v -1 -1 -1\nv -1 -1 1\nv -1 1 -1\nv -1 1 1\nv 1 -1 -1\nv 1 -1 1\nv 1 1 -1\nv 1 1 1\n";

static mesh_t build_mesh_from_text(const std::string &text, const char *name) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "%s: parse failed", name);

    mesh_t mesh;
    CHECK(mesh_build(&model, nullptr, 1.0471976f, &mesh), "%s: build failed", name);
    obj_free(&model);
    return mesh;
}

static int count_outward(const mesh_t &mesh) {
    int outward = 0;
    for (size_t v = 0; v < mesh.vertex_count(); ++v) outward += vec3f_dot(mesh.normals[v], mesh.positions[v]) > 0.0f;
    return outward;
}

/**
 * @brief no normals in the file and 2 of the 6 faces wound the wrong way round
 */
static void test_mesh_cube_mixed_winding() {
    const std::string text = std::string(CUBE_POSITIONS) +
        "f 1 2 4 3\nf 5 6 8 7\nf 1 5 6 2\nf 3 7 8 4\nf 1 3 7 5\nf 2 6 8 4\n";
    const mesh_t mesh = build_mesh_from_text(text, "mixed cube");

    CHECK(mesh.triangle_count() == 12, "mixed cube: %zu triangles", mesh.triangle_count());
    // 90 deg edges are sharper than the crease angle, every corner of every face needs its own normal
    CHECK(mesh.vertex_count() == 24, "mixed cube: %zu render vertices, expected 24", mesh.vertex_count());
    CHECK(mesh.reoriented_triangles == 4, "mixed cube: %zu triangles flipped, expected the 2 wrong quads", mesh.reoriented_triangles);
    CHECK(count_misoriented(mesh) == 0, "mixed cube: %d triangles wound against their normals", count_misoriented(mesh));
    CHECK(count_outward(mesh) == 24, "mixed cube: %d of 24 normals point out, the majority was outward", count_outward(mesh));
    CHECK(mesh.uniform_color, "mixed cube: should have one color");
}

/**
 * @brief consistently wound inside out, that is how the file wants it and has to stay that way
 */
static void test_mesh_cube_inside_out() {
    const std::string text = std::string(CUBE_POSITIONS) +
        "f 1 3 4 2\nf 5 6 8 7\nf 1 2 6 5\nf 3 7 8 4\nf 1 5 7 3\nf 2 4 8 6\n";
    const mesh_t mesh = build_mesh_from_text(text, "inside out cube");

    CHECK(mesh.reoriented_triangles == 0, "inside out cube: %zu triangles flipped, a consistent mesh must stay as it is", mesh.reoriented_triangles);
    CHECK(count_outward(mesh) == 0, "inside out cube: %d of 24 normals point out, expected all in", count_outward(mesh));
}

/**
 * @brief a box whose top folds back over itself, with smooth normals from the file. the fold is wound like the triangles
 *        around it but faces away from its normals, and has to stay that way. so do 2 triangles of the caps, the fan of a
 *        polygon with a dent has some that lie the other way round
 */
static void test_mesh_fold() {
    const float outline[6][2] = {{-2.0f, -1.0f}, {2.0f, -1.0f}, {2.0f, 1.0f}, {-0.2f, 1.0f}, {0.2f, 1.1f}, {-2.0f, 1.1f}};
    std::string points, normals;
    for (const float z : {-1.0f, 1.0f}) {
        for (const auto &p : outline) {
            char line[2][64];
            snprintf(line[0], sizeof(line[0]), "v %g %g %g\n", p[0], p[1], z);
            snprintf(line[1], sizeof(line[1]), "vn %g %g %g\n", p[0], p[1], z); // away from the middle
            points += line[0];
            normals += line[1];
        }
    }

    for (const bool inside_out : {false, true}) {
        // corners that go around counter clockwise seen from outside, or the other way round
        const auto face = [&](std::vector<int> corners) {
            if (inside_out) std::reverse(corners.begin(), corners.end());
            std::string line = "f";
            for (const int c : corners) line += " " + std::to_string(c) + "//" + std::to_string(c);
            return line + "\n";
        };
        std::string faces = face({7, 8, 9, 10, 11, 12}) + face({6, 5, 4, 3, 2, 1});
        for (int i = 0; i < 6; ++i) faces += face({i + 1, (i + 1) % 6 + 1, (i + 1) % 6 + 7, i + 7});

        const char *name = inside_out ? "inside out fold" : "fold";
        const mesh_t mesh = build_mesh_from_text(points + normals + faces, name);
        CHECK(mesh.triangle_count() == 20 && mesh.vertex_count() == 12, "%s: %zu triangles, %zu vertices", name, mesh.triangle_count(), mesh.vertex_count());
        CHECK(mesh.reoriented_triangles == 0, "%s: %zu triangles flipped", name, mesh.reoriented_triangles);
        CHECK(mesh.closed, "%s: not closed, some triangle was turned against its neighbours", name);
        CHECK(count_misoriented(mesh) == 4, "%s: %d triangles face away from their normals, expected those of the fold", name, count_misoriented(mesh));
    }
}

/**
 * @brief a cube wound all right, but the normals of one face in the file point in: the face goes with its normals, so it is
 *        lit from the side that is seen
 */
static void test_mesh_wrong_normals() {
    const std::string text = std::string(CUBE_POSITIONS) + "vn 1 0 0\nvn -1 0 0\nvn 0 1 0\nvn 0 -1 0\nvn 0 0 1\nvn 0 0 -1\n" +
        "f 1//2 2//2 4//2 3//2\nf 5//1 7//1 8//1 6//1\nf 1//4 5//4 6//4 2//4\nf 3//4 4//4 8//4 7//4\nf 1//6 3//6 7//6 5//6\nf 2//5 6//5 8//5 4//5\n";
    const mesh_t mesh = build_mesh_from_text(text, "wrong normals");
    CHECK(mesh.reoriented_triangles == 0 && mesh.file_normal_corners == 36, "wrong normals: %zu triangles flipped, %zu normals of the file",
          mesh.reoriented_triangles, mesh.file_normal_corners);
    CHECK(count_misoriented(mesh) == 0, "wrong normals: %d triangles wound against their normals", count_misoriented(mesh));
    CHECK(count_outward(mesh) == 20 && !mesh.closed, "wrong normals: %d of 24 normals point out, expected all but those of the top", count_outward(mesh));
}

static void test_mesh_smooth_sphere() {
    // uv sphere with 24 x 12 segments and no normals, neighbouring faces are within the crease angle
    std::string text;
    constexpr int SEG = 24;
    constexpr int RINGS = 12;
    char line[128];
    for (int r = 1; r < RINGS; ++r) {
        for (int s = 0; s < SEG; ++s) {
            const float theta = 3.14159265f * r / RINGS;
            const float phi = 6.28318531f * s / SEG;
            snprintf(line, sizeof(line), "v %f %f %f\n", std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi));
            text += line;
        }
    }
    text += "v 0 1 0\nv 0 -1 0\n";
    const int top = (RINGS - 1) * SEG + 1;
    const int bottom = top + 1;
    for (int s = 0; s < SEG; ++s) {
        const int s1 = (s + 1) % SEG;
        snprintf(line, sizeof(line), "f %d %d %d\n", top, 1 + s1, 1 + s);
        text += line;
        for (int r = 0; r + 1 < RINGS - 1; ++r) {
            snprintf(line, sizeof(line), "f %d %d %d %d\n", 1 + r * SEG + s, 1 + r * SEG + s1, 1 + (r + 1) * SEG + s1, 1 + (r + 1) * SEG + s);
            text += line;
        }
        snprintf(line, sizeof(line), "f %d %d %d\n", bottom, 1 + (RINGS - 2) * SEG + s, 1 + (RINGS - 2) * SEG + s1);
        text += line;
    }

    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "sphere: parse failed");
    mesh_t mesh;
    CHECK(mesh_build(&model, nullptr, 1.0471976f, &mesh), "sphere: build failed");
    const size_t positions = model.vertex_count;
    obj_free(&model);

    CHECK(mesh.vertex_count() == positions, "sphere: %zu render vertices for %zu positions, smooth vertices should be shared", mesh.vertex_count(), positions);
    CHECK(count_misoriented(mesh) == 0, "sphere: %d triangles wound against their normals", count_misoriented(mesh));

    float worst = 0.0f;
    for (size_t v = 0; v < mesh.vertex_count(); ++v) {
        // on a unit sphere the smooth normal is close to the position
        worst = std::max(worst, 1.0f - vec3f_dot(mesh.normals[v], mesh.positions[v]));
    }
    CHECK(worst < 0.02f, "sphere: a smooth normal is off by 1 - cos = %f", worst);
}

/**
 * @brief a huge floor that reaches behind the camera, it has to be clipped at the near plane and the guard band
 */
static void test_clipping_floor() {
    constexpr uint32_t W = 320;
    constexpr uint32_t H = 200;
    buffers_t buf(W, H);
    buf.clear();

    mesh_t floor;
    floor.positions = {{-1000.0f, -1.0f, -1000.0f}, {1000.0f, -1.0f, -1000.0f}, {1000.0f, -1.0f, 1000.0f}, {-1000.0f, -1.0f, 1000.0f}};
    floor.normals = {{0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}};
    floor.colors = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    floor.indexes = {0, 2, 1, 0, 3, 2};
    floor.face_normals = {{0, 1, 0}, {0, 1, 0}};
    floor.face_colors = {{1, 1, 1}, {1, 1, 1}};

    camera_t camera;
    camera.distance = 0.0f;
    camera.yaw = 0.3f;
    camera.pitch = 0.3f; // looking down, the horizon is above the middle of the screen

    const mat4f_t model = mat4f_identity();
    render_settings_t settings;
    renderer_t renderer(1);
    renderer.render_mesh(buf.fb, buf.db, &floor, &model, &camera, &settings, nullptr);

    // horizon: tan(pitch) / tan(fov / 2) above the center
    const float horizon_y = (1.0f - std::tan(0.3f) / std::tan(camera.fov_y * 0.5f)) * H * 0.5f;
    int sky_drawn = 0;
    int floor_missing = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const bool drawn = buf.fb->buffer[y * W + x] != 0;
            if (y + 3 < horizon_y) sky_drawn += drawn;
            if (y > horizon_y + 3) floor_missing += !drawn;
        }
    }

    CHECK(sky_drawn == 0, "clipping: %d pixels drawn above the horizon (y %.1f)", sky_drawn, horizon_y);
    CHECK(floor_missing == 0, "clipping: %d floor pixels missing below the horizon (y %.1f)", floor_missing, horizon_y);
}

/**
 * @brief obj text of a scene with everything the binning has to get right: thousands of triangles over several
 *        chunks, exact duplicates in other colors much later in the mesh (whoever is drawn first has to win the
 *        depth tie), a floor running behind the camera that needs clipping, and triangles spanning many tiles
 */
static std::string soup_obj_text(const uint32_t seed, const bool textured = false) {
    constexpr int TRIANGLES = 2500;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center(-1.2f, 1.2f);
    std::uniform_real_distribution<float> offset(-0.25f, 0.25f);
    std::uniform_real_distribution<float> big_offset(-1.5f, 1.5f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    std::string text;
    char line[160];
    float corners[TRIANGLES][3][3];
    for (int t = 0; t < TRIANGLES; ++t) {
        const bool big = t % 97 == 0;
        const float c[3] = {center(rng), center(rng), center(rng)};
        for (int k = 0; k < 3; ++k) {
            for (int a = 0; a < 3; ++a) corners[t][k][a] = c[a] + (big ? big_offset(rng) : offset(rng));
        }
    }
    // the same positions twice, the second copy in other colors
    for (int copy = 0; copy < 2; ++copy) {
        for (int t = 0; t < TRIANGLES; ++t) {
            for (int k = 0; k < 3; ++k) {
                snprintf(line, sizeof(line), "v %f %f %f %f %f %f\n", corners[t][k][0], corners[t][k][1], corners[t][k][2], unit(rng), unit(rng), unit(rng));
                text += line;
            }
        }
    }

    // textured: uvs past 0 and 1 so they wrap, three materials taking turns
    std::uniform_real_distribution<float> uv(-2.0f, 3.0f);
    const char *materials[3] = {"checker", "gradient", "plain"};
    if (textured) {
        for (int i = 0; i < 6 * TRIANGLES; ++i) {
            snprintf(line, sizeof(line), "vt %f %f\n", uv(rng), uv(rng));
            text += line;
        }
    }
    for (int t = 0; t < 2 * TRIANGLES; ++t) {
        if (textured) {
            snprintf(line, sizeof(line), "usemtl %s\nf %d/%d %d/%d %d/%d\n", materials[t % 3], 3 * t + 1, 3 * t + 1, 3 * t + 2, 3 * t + 2, 3 * t + 3, 3 * t + 3);
        } else {
            snprintf(line, sizeof(line), "f %d %d %d\n", 3 * t + 1, 3 * t + 2, 3 * t + 3);
        }
        text += line;
    }

    // floor far past the camera in every direction
    const int base = 6 * TRIANGLES;
    text += "v -60 -1.4 -60 0.8 0.8 0.8\nv 60 -1.4 -60 0.8 0.8 0.8\nv 60 -1.4 60 0.8 0.8 0.8\nv -60 -1.4 60 0.8 0.8 0.8\n";
    if (textured) {
        text += "vt 0 0\nvt 80 0\nvt 80 80\nvt 0 80\nusemtl floor\n";
        snprintf(line, sizeof(line), "f %d/%d %d/%d %d/%d %d/%d\n", base + 1, base + 1, base + 4, base + 4, base + 3, base + 3, base + 2, base + 2);
    } else {
        snprintf(line, sizeof(line), "f %d %d %d %d\n", base + 1, base + 4, base + 3, base + 2);
    }
    text += line;
    return text;
}

/**
 * @brief the soup with its materials: two textures (one with odd sizes), a plain color and a repeating floor
 */
static mesh_t build_textured_soup(const std::string &text, const bool normal_maps = false) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "textured soup: parse failed");

    material_library_t library;
    library.materials.resize(model.material_name_count);
    for (size_t i = 0; i < model.material_name_count; ++i) {
        const std::string name = model.material_names[i];
        material_t &m = library.materials[i];
        if (name == "checker") {
            m.image = 0;
        } else if (name == "gradient") {
            m.image = 1;
            m.diffuse = {1.0f, 0.8f, 0.6f};
        } else if (name == "floor") {
            m.image = 0;
            m.uv_scale = {0.5f, 0.5f};
            m.uv_offset = {0.25f, 0.0f};
        } else {
            m.diffuse = {0.3f, 0.6f, 0.9f};
        }
    }

    image_t checker;
    checker.width = 16;
    checker.height = 16;
    for (uint32_t i = 0; i < 256; ++i) checker.pixels.push_back(((i / 16 + i % 16) / 2) % 2 ? 0xFFF0E0D0u : 0xFF203040u);
    image_t gradient;
    gradient.width = 37;
    gradient.height = 23;
    for (uint32_t i = 0; i < 37 * 23; ++i) gradient.pixels.push_back(0xFF000000u | (i % 37 * 7) << 16 | (i / 37 * 11) << 8 | (i * 13 & 0xFF));
    library.images = {checker, gradient};
    if (normal_maps) {
        // bumps from the gradient for two materials, the others get the flat normal map
        library.images.push_back(normal_map_from_heights(gradient, 4.0f));
        for (size_t i = 0; i < model.material_name_count; ++i) {
            const std::string name = model.material_names[i];
            if (name == "checker" || name == "floor") library.materials[i].normal_image = 2;
        }
    }

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, 1.0471976f, &mesh), "textured soup: build failed");
    obj_free(&model);
    return mesh;
}

/**
 * @brief every thread count has to give the bit for bit same color and depth as one thread that draws the triangles one after the other:
 *        renders mesh with every settings in a few sizes and views, and with several thread counts. one of them is a single thread that
 *        may sort the triangles into tiles too
 * @return how many renders differ from those with the triangles one after the other
 */
static int compare_threads(const mesh_t &mesh, const char *name, const std::vector<render_settings_t> &settings_list, int *cases) {
    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF203040;
    // 1100 x 1000 is big enough for 64 px tiles, the others get 32 px ones
    const uint32_t sizes[][2] = {{333, 217}, {64, 64}, {1, 1}, {130, 7}, {1100, 1000}};
    const unsigned thread_counts[] = {1, 3, 8, 0};

    struct view_t {
        float distance, yaw, pitch;
    };
    // outside, close up, and inside the soup with the floor behind the camera
    const view_t views[] = {{4.0f, 0.4f, 0.3f}, {1.6f, 2.0f, -0.2f}, {0.0f, 1.0f, 0.15f}};

    mesh_t without_samples = mesh;
    without_samples.samples.clear();
    renderer_t single(1);
    std::vector<std::unique_ptr<renderer_t>> threaded;
    for (const unsigned n : thread_counts) threaded.push_back(std::make_unique<renderer_t>(n));

    int mismatched = 0;
    for (const auto &size : sizes) {
        buffers_t expected(size[0], size[1]);
        buffers_t actual(size[0], size[1]);
        const size_t pixels = static_cast<size_t>(size[0]) * size[1];

        for (const view_t &view : views) {
            camera_t camera;
            camera.distance = view.distance;
            camera.yaw = view.yaw;
            camera.pitch = view.pitch;

            for (const render_settings_t &settings : settings_list) {
                single.render_mesh(expected.fb, expected.db, &without_samples, &model, &camera, &settings, &background);

                for (const auto &renderer : threaded) {
                    // garbage first, the clear has to reach every pixel
                    std::fill_n(actual.fb->buffer, pixels, 0xDEADBEEFu);
                    std::fill_n(actual.db->buffer, pixels, -1.0f);
                    renderer->render_mesh(actual.fb, actual.db, &mesh, &model, &camera, &settings, &background);

                    ++*cases;
                    const bool same = std::memcmp(expected.fb->buffer, actual.fb->buffer, pixels * sizeof(uint32_t)) == 0 &&
                                      std::memcmp(expected.db->buffer, actual.db->buffer, pixels * sizeof(float)) == 0;
                    if (!same && mismatched++ < 5) {
                        printf("    differs: %s, %ux%u, %u threads, view %d, %s, %s, culling %s, msaa %d\n", name, size[0], size[1], renderer->threads(),
                               static_cast<int>(&view - views), shade_mode_name(settings.shade), texture_filter_name(settings.filter),
                               culling_name(settings.culling), settings.msaa);
                    }
                }
            }
        }
    }
    return mismatched;
}

static void test_threads_match_single() {
    const mesh_t mesh = build_mesh_from_text(soup_obj_text(7), "soup");
    CHECK(mesh.triangle_count() > 4000, "soup: only %zu triangles, needs several binning chunks", mesh.triangle_count());

    std::vector<render_settings_t> settings_list;
    for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
        for (const culling_t culling : {CULLING_AUTO, CULLING_ON}) {
            render_settings_t settings;
            settings.shade = static_cast<shade_mode_t>(shade);
            settings.culling = culling;
            settings_list.push_back(settings);
        }
        render_settings_t settings;
        settings.shade = static_cast<shade_mode_t>(shade);
        settings.msaa = 4;
        settings_list.push_back(settings);
    }
    // several colored lights take another path through the shaders
    render_settings_t studio;
    studio.lighting = lighting_preset(LIGHTING_STUDIO);
    settings_list.push_back(studio);
    int cases = 0;
    const int mismatched = compare_threads(mesh, "soup", settings_list, &cases);
    CHECK(mismatched == 0, "threads: %d of %d renders differ from the single threaded one", mismatched, cases);

    // the soup has to actually show up, else the comparison proves nothing
    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF203040;
    renderer_t single(1);
    buffers_t buf(200, 150);
    camera_t camera;
    camera.distance = 4.0f;
    render_settings_t settings;
    single.render_mesh(buf.fb, buf.db, &mesh, &model, &camera, &settings, &background);
    int drawn = 0;
    for (size_t p = 0; p < 200 * 150; ++p) drawn += buf.fb->buffer[p] != background;
    CHECK(drawn > 200 * 150 / 4, "threads: only %d pixels of the soup drawn", drawn);
}

/**
 * @brief the textured policies through the bins: clipped triangles carry the most varyings (normal, uv, color, and
 *        with normal maps the tangent), every filter
 * @param white one color for the whole mesh, which takes the policies without vertex colors
 */
static void test_threads_match_single_textured(const char *name, const bool normal_maps, const bool white) {
    mesh_t mesh = build_textured_soup(soup_obj_text(8, true), normal_maps);
    CHECK(mesh.textured() && mesh.textures.size() >= 3 && mesh.normal_mapped() == normal_maps && !mesh.uniform_color,
          "%s: %zu textures, normal maps %d", name, mesh.textures.size(), mesh.normal_mapped());
    if (white) {
        std::fill(mesh.colors.begin(), mesh.colors.end(), vec3f_t{1.0f, 1.0f, 1.0f});
        mesh.uniform_color = true;
    }

    std::vector<render_settings_t> settings_list;
    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_PBR}) {
        if (normal_maps && shade == SHADE_FLAT) continue; // only per pixel lighting uses them
        for (int filter = 0; filter < FILTER_COUNT; ++filter) {
            if (shade == SHADE_PBR && filter != FILTER_TRILINEAR) continue; // it takes the same code for all of them
            for (const culling_t culling : {CULLING_AUTO, CULLING_ON}) {
                render_settings_t settings;
                settings.shade = shade;
                settings.filter = static_cast<texture_filter_t>(filter);
                settings.culling = culling;
                settings_list.push_back(settings);
            }
        }
        render_settings_t studio;
        studio.shade = shade;
        studio.lighting = lighting_preset(LIGHTING_STUDIO);
        settings_list.push_back(studio);
    }
    // msaa with the filter that needs the derivatives
    render_settings_t msaa;
    msaa.shade = SHADE_SMOOTH;
    msaa.msaa = 4;
    settings_list.push_back(msaa);

    int cases = 0;
    const int mismatched = compare_threads(mesh, name, settings_list, &cases);
    CHECK(mismatched == 0, "threads: %s, %d of %d renders differ from the single threaded one", name, mismatched, cases);
}

/**
 * @brief inputs the fuzzer found undefined behavior with (the asan build has ubsan, which reports it)
 */
static void test_hostile_input() {
    // nan, -inf and inf colors: clamped like pack_rgb() does, nan becomes 0 instead of an undefined conversion
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const color_t color = rgb_to_color({nan, -INFINITY, INFINITY});
    CHECK(color == 0xFF0000FFu, "hostile: rgb_to_color(nan, -inf, inf) is %08x, expected ff0000ff", color);

    // face indexes at the ends of long: -LONG_MIN overflows, they have to be rejected like any index out of range
    const char *triangle = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    for (const char *face : {"f -9223372036854775808 1 2\n", "f 9223372036854775807 1 2\n", "f 1 2 -99999999999999999999\n"}) {
        obj_model model{};
        const std::string text = std::string(triangle) + face;
        CHECK(!load_obj_text(text.c_str(), &model), "hostile: \"%.30s\" was accepted", face);
        obj_free(&model);
    }
    obj_model ok{};
    CHECK(load_obj_text((std::string(triangle) + "f -3 -2 -1\n").c_str(), &ok) && ok.face_count == 1, "hostile: negative indexes broke");
    obj_free(&ok);

    // the parser refuses nan and inf, but finite values near FLT_MAX overflow to inf in sums and give nan in the
    // model matrix, the normals and the colors: such a model draws something or nothing, but never crashes
    obj_model model{};
    const char *text =
        "v 0 0 0 3e38 0.5 1\nv 1 0 0 3e38 3e38 0\nv 0 1 0 -3e38 1 3e38\nv 3e38 3e38 0\nv -3e38 0 3e38\nv 0 0 -3e38\n"
        "f 1 2 3\nf 1 2 4\nf 1 4 5\nf 2 3 6\nf 4 5 6\n";
    CHECK(load_obj_text(text, &model), "hostile: the huge model did not parse");
    mesh_t mesh;
    CHECK(mesh_build(&model, nullptr, 1.0471976f, &mesh), "hostile: mesh_build failed");
    obj_free(&model);
    buffers_t buffers(64, 48);
    renderer_t renderer(2);
    const mat4f_t matrix = fit_model_matrix(&mesh);
    for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
        for (const float distance : {0.3f, 3.0f}) {
            camera_t camera;
            camera.distance = distance;
            render_settings_t settings;
            settings.shade = static_cast<shade_mode_t>(shade);
            const color_t clear = 0xFF000000u;
            renderer.render_mesh(buffers.fb, buffers.db, &mesh, &matrix, &camera, &settings, &clear);
        }
    }
}


// ---- msaa ----

/**
 * @brief msaa shades once per pixel: at the pixel center when the triangle covers it, so a covered center gives the
 *        same value as without msaa, else at a covered sample, so the value never comes from outside the triangle.
 *        perspective slivers make that matter: their varyings run off to infinity just past their edges
 */
static void test_msaa_shading_point() {
    // big enough for triangles past OFFSET_EDGES_EXTENT and EXACT_FLOAT_EXTENT, the three ways to get the edge values
    constexpr uint32_t W = 300;
    constexpr uint32_t H = 300;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> small_coord(1.0f, 63.0f);
    std::uniform_real_distribution<float> big_coord(1.0f, 299.0f);
    std::uniform_real_distribution<float> thin(-1.5f, 1.5f);
    std::uniform_real_distribution<float> log_w(-3.0f, 4.0f);
    std::uniform_real_distribution<float> value(-50.0f, 50.0f);

    sample_planes_t single(1, W, H);
    sample_planes_t msaa(openrast::simd::MSAA_SAMPLES, W, H);
    int same = 0;
    int center_changed = 0;
    int edge_samples = 0;
    int outside_range = 0;
    for (int t = 0; t < 300; ++t) {
        // every other one a sliver: two corners close together, the third far away
        raster_triangle_t<1> tri{};
        float v_min = INFINITY;
        float v_max = -INFINITY;
        std::uniform_real_distribution<float> &coord = t % 3 == 0 ? big_coord : small_coord;
        for (int k = 0; k < 3; ++k) {
            const bool near_first = t % 2 == 0 && k == 2;
            tri.x[k] = openrast::simd::snap_to_subpixel(near_first ? tri.x[1] + thin(rng) : coord(rng));
            tri.y[k] = openrast::simd::snap_to_subpixel(near_first ? tri.y[1] + thin(rng) : coord(rng));
            tri.z[k] = 0.5f;
            tri.inv_w[k] = std::exp(-log_w(rng));
            tri.var[k][0] = value(rng);
            v_min = std::min(v_min, tri.var[k][0]);
            v_max = std::max(v_max, tri.var[k][0]);
        }

        single.color.assign(single.color.size(), 0);
        single.depth.assign(single.depth.size(), INFINITY);
        msaa.color.assign(msaa.color.size(), 0);
        msaa.depth.assign(msaa.depth.size(), INFINITY);
        pixel_rect_t bounds;
        if (!fill_samples(msaa, tri, passthrough_shader_t{}, &bounds)) continue;
        pixel_rect_t single_bounds;
        fill_samples(single, tri, passthrough_shader_t{}, &single_bounds);

        const float slack = 1e-4f * (v_max - v_min) + 1e-4f;
        for (int32_t y = bounds.min_y; y <= bounds.max_y; ++y) {
            for (int32_t x = bounds.min_x; x <= bounds.max_x; ++x) {
                const bool center = single.depth[single.index(0, x, y)] != INFINITY;
                for (int s = 0; s < msaa.samples; ++s) {
                    const size_t i = msaa.index(s, x, y);
                    if (msaa.depth[i] == INFINITY) continue;
                    if (center) {
                        const bool equal = msaa.color[i] == single.color[single.index(0, x, y)];
                        same += equal;
                        center_changed += !equal;
                    } else {
                        float got;
                        std::memcpy(&got, &msaa.color[i], sizeof(got));
                        ++edge_samples;
                        outside_range += !(got >= v_min - slack && got <= v_max + slack);
                    }
                }
            }
        }
    }

    CHECK(same > 10000 && center_changed == 0, "msaa shading: %d samples of covered pixel centers differ from one sample per pixel (%d match)", center_changed, same);
    CHECK(edge_samples > 1000 && outside_range == 0, "msaa shading: %d of %d samples of uncovered pixel centers got a value from outside the triangle",
          outside_range, edge_samples);
}

/**
 * @brief what a triangle looks like in a pixel doesn't depend on what is in front of it there: when some of its samples are
 *        hidden, the others still get the color that all of them would have
 */
static void test_msaa_hidden_samples() {
    constexpr uint32_t W = 300;
    constexpr uint32_t H = 300;
    std::mt19937 rng(44);
    std::uniform_real_distribution<float> small_coord(1.0f, 63.0f);
    std::uniform_real_distribution<float> big_coord(1.0f, 299.0f);
    std::uniform_real_distribution<float> thin(-1.5f, 1.5f);
    std::uniform_real_distribution<float> value(-50.0f, 50.0f);

    sample_planes_t alone(openrast::simd::MSAA_SAMPLES, W, H);
    sample_planes_t behind(openrast::simd::MSAA_SAMPLES, W, H);
    int drawn = 0, partly = 0, changed = 0, wrong_depth = 0;
    for (int t = 0; t < 300; ++t) {
        raster_triangle_t<1> tri{};
        std::uniform_real_distribution<float> &coord = t % 3 == 0 ? big_coord : small_coord;
        for (int k = 0; k < 3; ++k) {
            const bool near_first = t % 2 == 0 && k == 2;
            tri.x[k] = openrast::simd::snap_to_subpixel(near_first ? tri.x[1] + thin(rng) : coord(rng));
            tri.y[k] = openrast::simd::snap_to_subpixel(near_first ? tri.y[1] + thin(rng) : coord(rng));
            tri.z[k] = 0.5f;
            tri.inv_w[k] = 1.0f;
            tri.var[k][0] = value(rng);
        }
        std::fill(alone.color.begin(), alone.color.end(), 0u);
        std::fill(alone.depth.begin(), alone.depth.end(), INFINITY);
        std::fill(behind.color.begin(), behind.color.end(), 0u);
        for (float &z : behind.depth) z = rng() % 2 ? 0.25f : 0.75f;
        pixel_rect_t bounds;
        if (!fill_samples(alone, tri, passthrough_shader_t{}, &bounds)) continue;
        fill_samples(behind, tri, passthrough_shader_t{}, &bounds);

        for (int32_t y = bounds.min_y; y <= bounds.max_y; ++y) {
            for (int32_t x = bounds.min_x; x <= bounds.max_x; ++x) {
                int hidden = 0, seen = 0;
                for (int s = 0; s < alone.samples; ++s) {
                    const size_t i = alone.index(s, x, y);
                    if (alone.depth[i] == INFINITY) continue;
                    if (behind.depth[i] == 0.25f) {
                        ++hidden;
                        continue;
                    }
                    ++seen;
                    changed += behind.color[i] != alone.color[i];
                    wrong_depth += behind.depth[i] != 0.5f;
                }
                drawn += seen;
                partly += hidden > 0 && seen > 0;
            }
        }
    }
    CHECK(changed == 0 && wrong_depth == 0 && drawn > 10000 && partly > 5000, "msaa hidden samples: %d of %d samples change their color, %d have the wrong depth, %d pixels partly hidden",
          changed, drawn, wrong_depth, partly);
}

/**
 * @brief no pixel is nearer than the nearest corner of its triangle by more than DEPTH_ERROR, and no msaa sample at all: what is
 *        behind something with its nearest corner doesn't have to be drawn. the worst are extremely thin triangles, their third
 *        corner is almost on the opposite side
 */
static void test_nearest_depth() {
    constexpr uint32_t W = 300;
    constexpr uint32_t H = 300;
    std::mt19937 rng(45);
    std::uniform_real_distribution<float> small_coord(1.0f, 20.0f), big_coord(1.0f, 299.0f), along(0.0f, 1.0f), off(-0.12f, 0.12f), depth(-1.0f, 1.0f);
    for (const int samples : {1, openrast::simd::MSAA_SAMPLES}) {
        sample_planes_t planes(samples, W, H);
        double worst = 0.0;
        int covered = 0, thin = 0;
        for (int t = 0; t < 40000; ++t) {
            raster_triangle_t<0> tri{};
            std::uniform_real_distribution<float> &coord = t % 16 == 0 ? big_coord : small_coord;
            const float a = along(rng);
            for (int k = 0; k < 3; ++k) {
                const bool on_side = t % 8 != 0 && k == 2;
                tri.x[k] = openrast::simd::snap_to_subpixel(on_side ? tri.x[0] + a * (tri.x[1] - tri.x[0]) + off(rng) : coord(rng));
                tri.y[k] = openrast::simd::snap_to_subpixel(on_side ? tri.y[0] + a * (tri.y[1] - tri.y[0]) + off(rng) : coord(rng));
                tri.z[k] = depth(rng);
                tri.inv_w[k] = 1.0f;
            }
            pixel_rect_t bounds;
            if (!fill_samples(planes, tri, depth_probe_t{}, &bounds)) continue;
            const float nearest = std::min(std::min(tri.z[0], tri.z[1]), tri.z[2]);
            for (int s = 0; s < samples; ++s) {
                for (int32_t y = bounds.min_y; y <= bounds.max_y; ++y) {
                    for (int32_t x = bounds.min_x; x <= bounds.max_x; ++x) {
                        float &z = planes.depth[planes.index(s, x, y)];
                        if (z == INFINITY) continue;
                        worst = std::max(worst, static_cast<double>(nearest) - static_cast<double>(z));
                        ++covered;
                        thin += t % 8 != 0;
                        z = INFINITY;
                    }
                }
            }
        }
        CHECK(worst <= (samples == 1 ? static_cast<double>(openrast::simd::DEPTH_ERROR) : 0.0) && covered > 100000 && thin > 5000,
              "nearest depth, %d per pixel: up to %g nearer than the nearest corner, %d covered, %d of them by thin triangles", samples, worst, covered, thin);
    }
}

/**
 * @brief a cutout that stays where its varying is at least 0
 */
struct margin_shader_t {
    static constexpr int DERIVATIVE_FIRST = 0;
    static constexpr int DERIVATIVES = 1;
    static constexpr bool CUTOUT = true;
    static constexpr bool cutout = true;

    struct margin8_t {
        __m256 margin;
        __m256 dx, dy;
    };

    __m256i cover(const __m256 *var, const __m256 *, const __m256 *) const {
        return _mm256_castps_si256(_mm256_cmp_ps(var[0], _mm256_setzero_ps(), _CMP_GE_OQ));
    }
    margin8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const { return {var[0], ddx[0], ddy[0]}; }
    __m256i shade(const __m256 *, const __m256 *, const __m256 *) const { return _mm256_set1_epi32(-1); }
};

/**
 * @brief a cutout keeps exactly the samples of a triangle that lie where its margin is positive, wherever the pixel
 *        was shaded, and leaves the color and depth of the others alone. random triangles and slivers of every size,
 *        whose margin runs across them linearly and is 0 somewhere inside
 */
static void test_cutout_samples() {
    constexpr uint32_t W = 300;
    constexpr uint32_t H = 300;
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> small_coord(1.0f, 63.0f);
    std::uniform_real_distribution<float> big_coord(1.0f, 299.0f);
    std::uniform_real_distribution<float> thin(-3.0f, 3.0f);
    std::uniform_real_distribution<float> value(1.0f, 50.0f);

    for (const int samples : {1, openrast::simd::MSAA_SAMPLES}) {
        sample_planes_t all(samples, W, H);
        sample_planes_t cut(samples, W, H);
        int kept = 0, left_out = 0, split_pixels = 0, wrong = 0;
        for (int t = 0; t < 400; ++t) {
            raster_triangle_t<1> tri{};
            std::uniform_real_distribution<float> &coord = t % 3 == 0 ? big_coord : small_coord;
            for (int k = 0; k < 3; ++k) {
                const bool near_first = t % 2 == 0 && k == 2;
                tri.x[k] = openrast::simd::snap_to_subpixel(near_first ? tri.x[1] + thin(rng) : coord(rng));
                tri.y[k] = openrast::simd::snap_to_subpixel(near_first ? tri.y[1] + thin(rng) : coord(rng));
                tri.z[k] = 0.5f;
                tri.inv_w[k] = 1.0f; // no perspective, then the margin is linear on the screen too
                tri.var[k][0] = k == t % 3 ? -value(rng) : value(rng);
            }

            std::fill(all.depth.begin(), all.depth.end(), INFINITY);
            std::fill(cut.depth.begin(), cut.depth.end(), INFINITY);
            std::fill(cut.color.begin(), cut.color.end(), 0u);
            pixel_rect_t bounds;
            if (!fill_samples(all, tri, passthrough_shader_t{}, &bounds)) continue;
            fill_samples(cut, tri, margin_shader_t{}, &bounds);

            // the margin as a plane over the screen, in double
            const double x10 = double(tri.x[1]) - tri.x[0], y10 = double(tri.y[1]) - tri.y[0];
            const double x20 = double(tri.x[2]) - tri.x[0], y20 = double(tri.y[2]) - tri.y[0];
            const double m10 = double(tri.var[1][0]) - tri.var[0][0], m20 = double(tri.var[2][0]) - tri.var[0][0];
            const double area = x10 * y20 - x20 * y10;
            const double per_x = (m10 * y20 - m20 * y10) / area;
            const double per_y = (m20 * x10 - m10 * x20) / area;
            for (int32_t y = bounds.min_y; y <= bounds.max_y; ++y) {
                for (int32_t x = bounds.min_x; x <= bounds.max_x; ++x) {
                    int stay = 0, go = 0;
                    for (int s = 0; s < samples; ++s) {
                        const size_t i = cut.index(s, x, y);
                        const bool drawn = cut.depth[i] == 0.5f && cut.color[i] == 0xFFFFFFFFu;
                        const bool untouched = cut.depth[i] == INFINITY && cut.color[i] == 0;
                        if (all.depth[i] == INFINITY) {
                            wrong += !untouched;
                            continue;
                        }
                        const double margin = tri.var[0][0] + per_x * (x + 0.5 + cut.sample_x(s) - tri.x[0]) + per_y * (y + 0.5 + cut.sample_y(s) - tri.y[0]);
                        // rounding decides within 1/500 pixel of the border
                        if (std::fabs(margin) < 0.002 * (std::fabs(per_x) + std::fabs(per_y)) + 1e-3) continue;
                        wrong += margin > 0.0 ? !drawn : !untouched;
                        stay += margin > 0.0;
                        go += margin < 0.0;
                    }
                    kept += stay;
                    left_out += go;
                    split_pixels += stay > 0 && go > 0;
                }
            }
        }
        CHECK(wrong == 0 && kept > 5000 && left_out > 5000 && (samples == 1 || split_pixels > 1000),
              "cutout samples, %d per pixel: %d wrong, %d kept, %d left out, %d pixels split", samples, wrong, kept, left_out, split_pixels);
    }
}

/**
 * @brief a quad in normals mode has one color, so with msaa every pixel has to be exactly k / 4 of it and
 *        (4 - k) / 4 of the background, rounded to nearest per channel, and a depth when k > 0
 */
static void test_msaa_resolve() {
    constexpr uint32_t W = 160;
    constexpr uint32_t H = 120;
    mesh_t quad;
    quad.positions = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}};
    quad.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    quad.colors = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    quad.indexes = {0, 1, 2, 0, 2, 3};
    quad.face_normals = {{0, 0, 1}, {0, 0, 1}};
    quad.face_colors = {{1, 1, 1}, {1, 1, 1}};

    camera_t camera;
    camera.yaw = 0.3f; // slanted edges, so every coverage from 1 to 3 samples shows up
    camera.pitch = 0.2f;
    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF102030u;

    for (const unsigned threads : {1u, 4u}) {
        renderer_t renderer(threads);
        buffers_t single(W, H);
        buffers_t msaa(W, H);
        render_settings_t settings;
        settings.shade = SHADE_NORMALS;
        renderer.render_mesh(single.fb, single.db, &quad, &model, &camera, &settings, &background);
        settings.msaa = 4;
        renderer.render_mesh(msaa.fb, msaa.db, &quad, &model, &camera, &settings, &background);

        const uint32_t color = single.fb->buffer[(H / 2) * W + W / 2];
        int coverage[5] = {};
        int bad = 0;
        for (size_t p = 0; p < static_cast<size_t>(W) * H; ++p) {
            int found = -1;
            for (int k = 0; k <= 4 && found < 0; ++k) {
                uint32_t expected = 0;
                for (int shift = 0; shift < 32; shift += 8) {
                    const uint32_t c = color >> shift & 0xFF;
                    const uint32_t b = background >> shift & 0xFF;
                    expected |= (k * c + (4 - k) * b + 2) / 4 << shift;
                }
                if (msaa.fb->buffer[p] == expected) found = k;
            }
            if (found < 0 || (found > 0) != (msaa.db->buffer[p] != INFINITY)) {
                ++bad;
                continue;
            }
            ++coverage[found];
        }

        CHECK(color != background && bad == 0, "msaa resolve, %u threads: %d pixels are no k / 4 mix of %08x and %08x or have the wrong depth",
              threads, bad, color, background);
        CHECK(coverage[1] > 20 && coverage[2] > 20 && coverage[3] > 20 && coverage[4] > 1000,
              "msaa resolve, %u threads: pixels with 0..4 samples covered: %d %d %d %d %d", threads, coverage[0], coverage[1], coverage[2],
              coverage[3], coverage[4]);
    }
}

/**
 * @brief triangles [first, last) of mesh as a mesh of their own, it keeps all the vertices
 */
static mesh_t mesh_slice(const mesh_t &mesh, const size_t first, const size_t last) {
    mesh_t out = mesh;
    out.indexes.assign(mesh.indexes.begin() + 3 * first, mesh.indexes.begin() + 3 * last);
    out.face_normals.assign(mesh.face_normals.begin() + first, mesh.face_normals.begin() + last);
    out.face_colors.assign(mesh.face_colors.begin() + first, mesh.face_colors.begin() + last);
    if (!mesh.triangle_textures.empty()) out.triangle_textures.assign(mesh.triangle_textures.begin() + first, mesh.triangle_textures.begin() + last);
    return out;
}

/**
 * @brief msaa keeps its samples from call to call: a mesh drawn in two calls has to give the same picture as drawn in one,
 *        and when fb got drawn some other way in between the samples have to start over from fb
 */
static void test_msaa_several_calls() {
    const mesh_t soup = build_mesh_from_text(soup_obj_text(9), "msaa soup");
    const size_t half = soup.triangle_count() / 2;
    const mesh_t first = mesh_slice(soup, 0, half);
    const mesh_t second = mesh_slice(soup, half, soup.triangle_count());

    constexpr uint32_t W = 301;
    constexpr uint32_t H = 203;
    const size_t pixels = static_cast<size_t>(W) * H;
    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF203040u;
    camera_t camera;
    camera.distance = 3.5f;

    const auto same = [&](const buffers_t &a, const buffers_t &b) {
        return std::memcmp(a.fb->buffer, b.fb->buffer, pixels * sizeof(uint32_t)) == 0 &&
               std::memcmp(a.db->buffer, b.db->buffer, pixels * sizeof(float)) == 0;
    };

    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
        render_settings_t msaa;
        msaa.shade = shade;
        msaa.msaa = 4;
        render_settings_t plain = msaa;
        plain.msaa = 1;

        for (const unsigned threads : {1u, 3u}) {
            renderer_t renderer(threads);

            buffers_t whole(W, H);
            renderer.render_mesh(whole.fb, whole.db, &soup, &model, &camera, &msaa, &background);

            buffers_t parts(W, H);
            renderer.render_mesh(parts.fb, parts.db, &first, &model, &camera, &msaa, &background);
            renderer.render_mesh(parts.fb, parts.db, &second, &model, &camera, &msaa, nullptr);
            CHECK(same(whole, parts), "msaa calls, %s, %u threads: two calls draw something else than one", shade_mode_name(shade), threads);

            // the samples hold the whole soup now. the first half without msaa, then the second with: it has to start
            // from what fb shows, like a renderer that never had samples
            buffers_t stale(W, H);
            renderer.render_mesh(stale.fb, stale.db, &soup, &model, &camera, &msaa, &background);
            renderer.render_mesh(stale.fb, stale.db, &first, &model, &camera, &plain, &background);
            renderer.render_mesh(stale.fb, stale.db, &second, &model, &camera, &msaa, nullptr);

            renderer_t fresh(threads);
            buffers_t expected(W, H);
            fresh.render_mesh(expected.fb, expected.db, &first, &model, &camera, &plain, &background);
            fresh.render_mesh(expected.fb, expected.db, &second, &model, &camera, &msaa, nullptr);
            CHECK(same(stale, expected), "msaa calls, %s, %u threads: samples left from before a call without msaa got used", shade_mode_name(shade), threads);

            // the same when the samples belong to other buffers
            buffers_t other(W, H);
            renderer.render_mesh(other.fb, other.db, &soup, &model, &camera, &msaa, &background);
            buffers_t switched(W, H);
            std::memcpy(switched.fb->buffer, expected.fb->buffer, pixels * sizeof(uint32_t));
            std::memcpy(switched.db->buffer, expected.db->buffer, pixels * sizeof(float));
            fresh.render_mesh(expected.fb, expected.db, &second, &model, &camera, &msaa, nullptr);
            renderer.render_mesh(switched.fb, switched.db, &second, &model, &camera, &msaa, nullptr);
            CHECK(same(switched, expected), "msaa calls, %s, %u threads: samples of other buffers got used", shade_mode_name(shade), threads);

            int differ = 0;
            for (size_t p = 0; p < pixels; ++p) differ += whole.fb->buffer[p] != stale.fb->buffer[p];
            CHECK(differ > 100, "msaa calls: starting the samples over should lose the smooth edges of the first half, only %d pixels differ", differ);
        }
    }
}

/**
 * @brief many small meshes, one render_mesh() call each, like the objects of a game: small calls get drawn on the
 *        calling thread and only the tiles they reach get looked at, the image still has to be the same with any
 *        number of threads. some cubes stick out of the screen or reach behind the camera
 */
static void test_small_calls() {
    const mesh_t cube = build_mesh_from_text(std::string(CUBE_POSITIONS) + "f 1 2 4 3\nf 5 7 8 6\nf 1 5 6 2\nf 3 4 8 7\nf 1 3 7 5\nf 2 6 8 4\n", "small cube");
    const color_t background = 0xFF203040u;
    camera_t camera;
    camera.distance = 9.0f;
    camera.yaw = 0.3f;
    camera.pitch = 0.4f;

    std::vector<mat4f_t> placements;
    for (int i = 0; i < 70; ++i) {
        mat4f_t m = mat4f_identity();
        const float scale = i % 7 == 0 ? 1.5f : 0.3f;
        m.m[0][0] = m.m[1][1] = m.m[2][2] = scale;
        m.m[0][3] = (i % 10) * 1.4f - 6.3f;
        m.m[1][3] = (i / 10) * 1.2f - 4.0f;
        m.m[2][3] = i % 9 == 0 ? 7.5f : -0.5f * (i % 5); // these reach behind the near plane
        placements.push_back(m);
    }

    renderer_t single(1);
    renderer_t three(3);
    renderer_t all(0);
    int mismatched = 0;
    int cases = 0;
    for (const auto &size : {std::pair<uint32_t, uint32_t>{333, 217}, {1100, 1000}}) {
        const size_t pixels = static_cast<size_t>(size.first) * size.second;
        for (const uint8_t samples : {uint8_t{1}, uint8_t{4}}) {
            for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
                render_settings_t settings;
                settings.shade = shade;
                settings.msaa = samples;

                const auto render = [&](renderer_t &renderer, buffers_t &buf) {
                    const mat4f_t nowhere = mat4f_identity();
                    // the clear comes with a mesh of its own, the cubes follow without one
                    renderer.render_mesh(buf.fb, buf.db, &cube, &nowhere, &camera, &settings, &background);
                    for (const mat4f_t &m : placements) renderer.render_mesh(buf.fb, buf.db, &cube, &m, &camera, &settings, nullptr);
                };

                buffers_t expected(size.first, size.second);
                render(single, expected);
                int drawn = 0;
                for (size_t p = 0; p < pixels; ++p) drawn += expected.fb->buffer[p] != background;
                CHECK(drawn > static_cast<int>(pixels / 10), "small calls: only %d pixels drawn", drawn);

                for (renderer_t *renderer : {&three, &all}) {
                    buffers_t actual(size.first, size.second);
                    render(*renderer, actual);
                    ++cases;
                    const bool same = std::memcmp(expected.fb->buffer, actual.fb->buffer, pixels * sizeof(uint32_t)) == 0 &&
                                      std::memcmp(expected.db->buffer, actual.db->buffer, pixels * sizeof(float)) == 0;
                    if (!same && mismatched++ < 5) {
                        printf("    differs: small calls, %ux%u, %u threads, %s, msaa %d\n", size.first, size.second, renderer->threads(),
                               shade_mode_name(shade), samples);
                    }
                }
            }
        }
    }
    CHECK(mismatched == 0, "small calls: %d of %d threaded renders differ from the single threaded one", mismatched, cases);
}

/**
 * @brief the fill rule, for one sample per pixel and for msaa, cutouts, and what msaa makes of the samples
 */
void run_raster_tests() {
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        test_watertight_grid("small grid, random", 61, 47, 0.0f, seed);
        test_watertight_grid("small grid, half pixel corners", 61, 47, 0.5f, 100 + seed);
        test_watertight_grid("small grid, whole pixel corners", 61, 47, 1.0f, 200 + seed);
    }
    // ~200 px cells stay on the float path, ~290 px cells are past EXACT_FLOAT_EXTENT and take the double path
    for (uint32_t seed = 1; seed <= 4; ++seed) {
        test_watertight_grid("big grid, random", 1400, 900, 0.0f, 300 + seed);
        test_watertight_grid("big grid, half pixel corners", 1400, 900, 0.5f, 400 + seed);
        test_watertight_grid("huge grid, random", 2000, 1500, 0.0f, 500 + seed);
        test_watertight_grid("huge grid, half pixel corners", 2000, 1500, 0.5f, 550 + seed);
    }
    test_watertight_fan("small fan around a pixel center", 20.5f, 19.5f, 30.0f);
    test_watertight_fan("small fan around a pixel corner", 20.0f, 19.0f, 30.0f);
    // spokes this long have products far past 2^24 subpixel units, a float only rasterizer gets the center wrong
    test_watertight_fan("huge fan around a pixel center", 20.5f, 19.5f, 1000.0f);
    test_watertight_fan("huge fan around a pixel corner", 20.0f, 19.0f, 1000.0f);
    // the same for every msaa sample
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        test_watertight_grid("small grid, random", 61, 47, 0.0f, 600 + seed, 4);
        test_watertight_grid("small grid, half pixel corners", 61, 47, 0.5f, 700 + seed, 4);
        test_watertight_grid("small grid, sample grid corners", 61, 47, 0.125f, 800 + seed, 4);
    }
    test_watertight_grid("big grid, random", 1400, 900, 0.0f, 901, 4);
    test_watertight_grid("huge grid, random", 2000, 1500, 0.0f, 902, 4);
    test_watertight_fan("small fan around a pixel center", 20.5f, 19.5f, 30.0f, 4);
    test_watertight_fan("small fan around a sample", 20.5f - 0.125f, 19.5f - 0.375f, 30.0f, 4);
    test_watertight_fan("huge fan around a pixel center", 20.5f, 19.5f, 1000.0f, 4);
    test_watertight_fan("huge fan around a sample", 20.5f + 0.375f, 19.5f - 0.125f, 1000.0f, 4);
    test_blocks("blocks", 1, 1101);
    test_blocks("blocks with msaa", 4, 1102);
    test_tiles_of_every_width<1, flat_shader_t>("triangles", 1001);
    test_tiles_of_every_width<1, depth_probe_t>("depth maps", 1002);
    test_tiles_of_every_width<openrast::simd::MSAA_SAMPLES, flat_shader_t>("triangles with msaa", 1003);
    test_msaa_shading_point();
    test_msaa_hidden_samples();
    test_nearest_depth();
    test_cutout_samples();
    test_msaa_resolve();
    test_msaa_several_calls();
}

/**
 * @brief what the fuzzers do with a model, for every flag byte: all kinds of settings together, with and without
 *        materials. nothing to compare, but it must not crash and the sanitizers must not find anything
 */
void test_every_setting() {
    obj_model model{};
    CHECK(load_obj_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv 0 0 1\nvt 0 0\nvt 2 0\nvt 2 2\nvt 0 2\nvt 1 1\nusemtl a\nf 1/1 2/2 5/5\nf 2/2 3/3 5/5\n"
                        "usemtl b\nf 3/3 4/4 5/5\nf 4/4 1/1 5/5\n",
                        &model),
          "every setting: parse failed");
    material_library_t library;
    image_t image;
    image.width = image.height = 4;
    for (uint32_t i = 0; i < 16; ++i) image.pixels.push_back((i * 17u) << 24 | (i % 3 ? 0x40C080u : 0xF0E0D0u));
    library.images.push_back(image);
    library.images.push_back(normal_map_from_heights(image, 1.0f));
    library.materials.resize(2);
    library.materials[0].image = 0;
    library.materials[0].normal_image = 1;
    library.materials[0].alpha_cutoff = 0.4f;
    library.materials[0].surface = {1.0f, 0.4f, {0.2f, 0.1f, 0.0f}, 0, 0};
    mesh_t with_materials, without, see_through, unlit, nothing;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &with_materials) && mesh_build(&model, nullptr, 0.0f, &without), "every setting: build failed");
    library.materials[0].blended = library.materials[1].blended = true;
    library.materials[1].alpha = 0.6f;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &see_through) && see_through.blended_triangles == 4, "every setting: build failed");
    library.materials[0].blended = false;
    library.materials[0].surface.unlit = library.materials[1].surface.unlit = true;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &unlit) && unlit.blended_triangles == 2, "every setting: build failed");
    obj_free(&model);
    for (int flags = 0; flags < 256; ++flags) {
        for (const mesh_t *mesh : {&with_materials, &without, &see_through, &unlit, &nothing}) fuzz_render(*mesh, static_cast<uint8_t>(flags));
    }
}

/**
 * @brief interpolation, the mesh build, clipping and broken input
 */
void run_render_tests() {
    test_small_calls();
    test_perspective_interpolation();
    test_mesh_cube_mixed_winding();
    test_mesh_cube_inside_out();
    test_mesh_fold();
    test_mesh_wrong_normals();
    test_mesh_smooth_sphere();
    test_clipping_floor();
    test_hostile_input();
    test_every_setting();
}

/**
 * @brief the tests in groups that don't need each other, so they can run side by side
 */
struct test_group_t {
    const char *name;
    void (*run)();
};

// the slowest first, they start first: drawing everything again with several thread counts takes far longer than all the
// others together
constexpr test_group_t GROUPS[] = {
    {"threads_texture", [] { test_threads_match_single_textured("textured soup", false, false); }},
    {"threads_texture_white", [] { test_threads_match_single_textured("white textured soup", false, true); }},
    {"threads_normal_map", [] { test_threads_match_single_textured("normal mapped soup", true, false); }},
    {"threads_normal_map_white", [] { test_threads_match_single_textured("white normal mapped soup", true, true); }},
    {"threads", test_threads_match_single},
    {"bounced_light", run_bounced_light_tests},
    {"soft_shadows", run_soft_shadow_tests},
    {"raster", run_raster_tests},
    {"render", run_render_tests},
    {"visible_first", run_visible_first_tests},
    {"eights", run_eights_tests},
    {"blended", run_blended_tests},
    {"shadow_filter", run_shadow_filter_tests},
    {"unlit", run_unlit_tests},
    {"tile_shares", run_tile_share_tests},
    {"image", run_image_tests},
    {"webp", run_webp_tests},
    {"texture", run_texture_tests},
    {"samplers", run_sampler_tests},
    {"lighting", run_lighting_tests},
    {"environment", run_environment_tests},
    {"pbr", run_pbr_tests},
    {"background", run_background_tests},
    {"glow", run_glow_tests},
    {"culling", run_culling_tests},
    {"sky", run_sky_tests},
    {"materials", run_material_tests},
    {"thread_pool", run_thread_pool_tests},
    {"normal_map", run_normal_map_tests},
    {"obj", run_obj_tests},
    {"gltf", run_gltf_tests},
    {"animation", run_animation_tests},
    {"application", run_application_tests},
};
constexpr size_t GROUP_COUNT = std::size(GROUPS);

/**
 * @brief how a group went, in memory the processes share
 */
struct group_result_t {
    int checks;
    int failures;
    bool finished; // false when its process ended before its last test
};

void run_group(const test_group_t &group, group_result_t *result) {
    const int checks = g_checks, failures = g_failures;
    const auto start = std::chrono::steady_clock::now();
    group.run();
    const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    *result = {g_checks - checks, g_failures - failures, true};
    printf("%s: %d checks, %d failed, %.1f s\n", group.name, result->checks, result->failures, seconds.count());
}

/**
 * @brief runs every group in a process of its own, as many at a time as it may use cpus. what a group prints goes
 *        to a file first and is shown when it is done, so the groups don't mix
 * @return false when a process couldn't be started
 */
bool run_groups_side_by_side(group_result_t *results) {
    pid_t pids[GROUP_COUNT] = {};
    FILE *outputs[GROUP_COUNT] = {};
    const size_t at_once = thread_pool_t::hardware_threads();
    size_t started = 0, done = 0;
    while (done < GROUP_COUNT) {
        if (started < GROUP_COUNT && started - done < at_once) {
            outputs[started] = std::tmpfile();
            fflush(nullptr);
            const pid_t pid = outputs[started] ? fork() : -1;
            if (pid < 0) return false;
            if (pid == 0) {
                dup2(fileno(outputs[started]), STDOUT_FILENO);
                dup2(fileno(outputs[started]), STDERR_FILENO);
                run_group(GROUPS[started], &results[started]);
                std::exit(0);
            }
            pids[started++] = pid;
            continue;
        }

        int status = 0;
        const pid_t pid = wait(&status);
        if (pid < 0) return false;
        const size_t g = static_cast<size_t>(std::find(pids, pids + started, pid) - pids);
        if (g == started) continue;
        ++done;
        std::rewind(outputs[g]);
        char block[4096];
        for (size_t n; (n = fread(block, 1, sizeof(block), outputs[g])) > 0;) fwrite(block, 1, n, stdout);
        fclose(outputs[g]);
        // it crashed, or a sanitizer found something, maybe only when the process ended (memory leaks)
        if (!results[g].finished || status != 0) {
            printf("  FAIL %s: its process ended with %s %d\n", GROUPS[g].name, WIFSIGNALED(status) ? "signal" : "exit code",
                   WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
            ++results[g].failures;
        }
        fflush(stdout);
    }
    return true;
}

int main(const int argc, char **argv) {
    // line by line also into a file or a pipe, so a crash doesn't take the output before it along
    setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    printf("openrast tests\n");
    void *shared = mmap(nullptr, sizeof(group_result_t) * GROUP_COUNT, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) {
        fprintf(stderr, "no memory\n");
        return 2;
    }
    group_result_t *results = static_cast<group_result_t *>(shared);

    if (argc == 1) {
        if (!run_groups_side_by_side(results)) {
            fprintf(stderr, "can't start a process for every group\n");
            return 2;
        }
    }
    // named groups run one after the other in this process, which is easier to debug
    for (int i = 1; i < argc; ++i) {
        const test_group_t *group =
            std::find_if(std::begin(GROUPS), std::end(GROUPS), [&](const test_group_t &g) { return std::strcmp(g.name, argv[i]) == 0; });
        if (group == std::end(GROUPS)) {
            fprintf(stderr, "there is no test group %s, only", argv[i]);
            for (const test_group_t &g : GROUPS) fprintf(stderr, " %s", g.name);
            fprintf(stderr, "\n");
            return 2;
        }
        run_group(*group, &results[group - std::begin(GROUPS)]);
    }

    int checks = 0, failures = 0;
    for (size_t g = 0; g < GROUP_COUNT; ++g) {
        checks += results[g].checks;
        failures += results[g].failures;
    }
    printf("%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
