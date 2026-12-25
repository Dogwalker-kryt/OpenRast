/**
 * Tests for looking at 8 vertices or 8 triangles at once. everything has to come out the same to the bit as one after the other, which
 * is how those are done that are left over at the end, or that have to be clipped.
 */

#include "../src/rasterizer/simd/triangles8.hpp"
#include "../src/rasterizer/simd/vectors8.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/renderer_detail.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace openrast::render_detail;
using openrast::simd::MSAA_REACH;
using openrast::simd::pixel_rect_t;
using openrast::simd::snap_to_subpixel;

int32_t random_int(std::mt19937 &rng, const int32_t first, const int32_t last) {
    return std::uniform_int_distribution<int32_t>(first, last)(rng);
}

float random_float(std::mt19937 &rng, const float first, const float last) {
    return std::uniform_real_distribution<float>(first, last)(rng);
}

uint32_t bits_of(const float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

/**
 * @brief also when both aren't a number, whichever kind of that they are
 */
bool same_bits(const float a, const float b) { return bits_of(a) == bits_of(b) || (std::isnan(a) && std::isnan(b)); }
bool same_bits(const vec3f_t &a, const vec3f_t &b) { return same_bits(a.x, b.x) && same_bits(a.y, b.y) && same_bits(a.z, b.z); }
bool same_bits(const vec4f_t &a, const vec4f_t &b) { return same_bits(vec3f_t{a.x, a.y, a.z}, vec3f_t{b.x, b.y, b.z}) && same_bits(a.w, b.w); }

struct lanes_t {
    alignas(32) float v[8];

    explicit lanes_t(const __m256 from) { _mm256_store_ps(v, from); }
};

struct int_lanes_t {
    alignas(32) int32_t v[8];

    explicit int_lanes_t(const __m256i from) { _mm256_store_si256(reinterpret_cast<__m256i *>(v), from); }
};

// ---- the parts ----

/**
 * @brief 8 vectors get into their lanes and back to where they were, and nothing around them changes
 */
void test_vectors() {
    std::vector<vec3f_t> three(10);
    std::vector<vec4f_t> four(10);
    for (size_t i = 0; i < 10; ++i) {
        const float f = static_cast<float>(i) * 10.0f;
        three[i] = {f + 1.0f, f + 2.0f, f + 3.0f};
        four[i] = {f + 1.0f, f + 2.0f, f + 3.0f, f + 4.0f};
    }
    const openrast::simd::vec3x8_t a = openrast::simd::load_vectors8(&three[1]), b = openrast::simd::load_vectors8(&four[1]);
    int wrong = 0;
    for (const auto &v : {a, b}) {
        const lanes_t x(v.x), y(v.y), z(v.z);
        for (size_t i = 0; i < 8; ++i) wrong += !same_bits(vec3f_t{x.v[i], y.v[i], z.v[i]}, three[i + 1]);
    }
    CHECK(wrong == 0, "eights: %d of 16 vectors are in the wrong lane", wrong);

    std::vector<vec3f_t> three_out(10, vec3f_t{-1.0f, -1.0f, -1.0f});
    std::vector<vec4f_t> four_out(10, vec4f_t{-1.0f, -1.0f, -1.0f, -1.0f});
    openrast::simd::store_vectors8(a, &three_out[1]);
    openrast::simd::store_vectors8(b, _mm256_setr_ps(14.0f, 24.0f, 34.0f, 44.0f, 54.0f, 64.0f, 74.0f, 84.0f), &four_out[1]);
    for (size_t i = 0; i < 10; ++i) {
        const bool around = i == 0 || i == 9;
        wrong += !same_bits(three_out[i], around ? vec3f_t{-1.0f, -1.0f, -1.0f} : three[i]);
        wrong += !same_bits(four_out[i], around ? vec4f_t{-1.0f, -1.0f, -1.0f, -1.0f} : four[i]);
    }
    CHECK(wrong == 0, "eights: %d of 20 places are wrong after storing 8 vectors", wrong);
}

/**
 * @brief corners on the subpixel grid, from less than a pixel to several screens apart. some triangles are as thin as a hair, some have no
 *        area at all
 */
void random_triangle(std::mt19937 &rng, vec4f_t *corners) {
    const float size = std::exp2(random_float(rng, -4.0f, 14.0f)), x = random_float(rng, -3000.0f, 6000.0f), y = random_float(rng, -3000.0f, 6000.0f);
    const auto at = [&](const float px, const float py) { return vec4f_t{snap_to_subpixel(px), snap_to_subpixel(py), random_float(rng, -1.0f, 1.0f), 1.0f}; };
    const auto near_it = [&] { return at(x + random_float(rng, -size, size), y + random_float(rng, -size, size)); };
    for (int k = 0; k < 3; ++k) corners[k] = near_it();
    switch (random_int(rng, 0, 7)) {
        case 0: // about on the line between the other two
        case 1: {
            const float t = random_float(rng, -1.0f, 2.0f);
            corners[2] = at(corners[0].x + t * (corners[1].x - corners[0].x), corners[0].y + t * (corners[1].y - corners[0].y));
            break;
        }
        case 2: corners[random_int(rng, 1, 2)] = corners[0]; break;
        case 3: // exactly on it
            corners[2].x = corners[0].x + 3.0f * (corners[1].x - corners[0].x);
            corners[2].y = corners[0].y + 3.0f * (corners[1].y - corners[0].y);
            break;
        case 4: corners[1].y = corners[0].y; break; // one edge along the pixels
        default: break;
    }
}

/**
 * @brief areas and pixels of 8 triangles are those of each on its own. an area that isn't quite right says so, and its sign is right
 */
void test_areas_and_bounds() {
    std::mt19937 rng(81);
    int wrong_corners = 0, wrong_sign = 0, wrong_area = 0, wrong_empty = 0, wrong_bounds = 0;
    int off = 0, without_area = 0, empty = 0, seen = 0;
    double worst = 0.0;
    std::vector<uint32_t> shuffled(24);
    std::iota(shuffled.begin(), shuffled.end(), 0u);
    for (int round = 0; round < 20000; ++round) {
        // a screen or a part of it, and its triangles have their corners anywhere
        const int32_t x0 = random_int(rng, 0, 3000), y0 = random_int(rng, 0, 3000);
        const int32_t size = round % 3 == 0 ? 4000 : round % 3 == 1 ? 64 : random_int(rng, 1, 40);
        const pixel_rect_t rect = {x0, y0, x0 + size - 1, y0 + random_int(rng, 1, size) - 1};
        const float reach = round % 2 ? MSAA_REACH : 0.0f;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        std::vector<vec4f_t> corners(24);
        for (size_t t = 0; t < 8; ++t) {
            vec4f_t c[3];
            random_triangle(rng, c);
            for (size_t k = 0; k < 3; ++k) corners[shuffled[3 * t + k]] = c[k];
        }

        const openrast::simd::triangles8_t t = load_triangles8(corners.data(), [&](const int lane) { return &shuffled[static_cast<size_t>(lane) * 3]; });
        uint32_t rounded = 0, none = 0;
        const lanes_t areas(openrast::simd::triangle_areas(t, &rounded));
        const openrast::simd::bounds8_t bounds = openrast::simd::pixel_bounds8(t, rect, reach, &none);
        const int_lanes_t min_x(bounds.min_x), min_y(bounds.min_y), max_x(bounds.max_x), max_y(bounds.max_y);
        const lanes_t ax(t.a.x), ay(t.a.y), bx(t.b.x), by(t.b.y), cx(t.c.x), cy(t.c.y);
        for (size_t i = 0; i < 8; ++i) {
            const vec4f_t &a = corners[shuffled[3 * i]], &b = corners[shuffled[3 * i + 1]], &c = corners[shuffled[3 * i + 2]];
            wrong_corners += ax.v[i] != a.x || ay.v[i] != a.y || bx.v[i] != b.x || by.v[i] != b.y || cx.v[i] != c.x || cy.v[i] != c.y;

            const double exact = openrast::simd::triangle_area_exact(a.x, a.y, b.x, b.y, c.x, c.y), area = static_cast<double>(areas.v[i]);
            wrong_sign += (exact > 0.0) != (area > 0.0) || (exact < 0.0) != (area < 0.0);
            without_area += exact == 0.0;
            if (rounded >> i & 1) {
                ++off;
                if (exact != 0.0) worst = std::max(worst, std::fabs(area / exact - 1.0));
            } else {
                wrong_area += areas.v[i] != static_cast<float>(exact);
            }

            pixel_rect_t expected;
            const bool any = openrast::simd::triangle_pixel_bounds(a.x, a.y, b.x, b.y, c.x, c.y, rect, &expected, reach);
            wrong_empty += any == ((none >> i & 1) != 0);
            empty += !any;
            seen += any;
            wrong_bounds += any && (min_x.v[i] != expected.min_x || min_y.v[i] != expected.min_y || max_x.v[i] != expected.max_x || max_y.v[i] != expected.max_y);
        }
    }
    CHECK(wrong_corners == 0, "eights: %d triangles got other corners", wrong_corners);
    CHECK(wrong_sign == 0 && without_area > 10000, "eights: %d areas have the wrong sign, %d triangles have none", wrong_sign, without_area);
    CHECK(wrong_area == 0 && off > 1000 && off < 80000, "eights: %d areas are off and don't say so, %d do", wrong_area, off);
    CHECK(worst < 3e-7, "eights: an area is off by %g of it", worst);
    CHECK(wrong_empty == 0 && wrong_bounds == 0 && empty > 10000 && seen > 10000, "eights: %d of %d triangles in the picture have other pixels, for %d it's wrong whether they have any",
          wrong_bounds, seen, wrong_empty);
}

// ---- vertices ----

/**
 * @brief a mesh whose triangles are all over the place, and a camera that may be in the middle of it
 */
struct scene_t {
    mesh_t mesh;
    render_scratch_t scratch;
    frame_t frame = {};

    static constexpr float UNTOUCHED = 12345.0f;

    scene_t(std::mt19937 &rng, const size_t vertices, const size_t triangles) {
        const auto any = [&](const float reach) { return vec3f_t{random_float(rng, -reach, reach), random_float(rng, -reach, reach), random_float(rng, -reach, reach)}; };
        for (size_t i = 0; i < vertices; ++i) {
            mesh.positions.push_back(any(1.0f));
            mesh.normals.push_back(any(1.0f));
            const vec3f_t tangent = any(1.0f);
            mesh.tangents.push_back({tangent.x, tangent.y, tangent.z, i % 2 ? 1.0f : -1.0f});
        }
        for (size_t i = 0; i < 3 * triangles; ++i) mesh.indexes.push_back(static_cast<uint32_t>(random_int(rng, 0, static_cast<int32_t>(vertices) - 1)));

        frame.mesh = &mesh;
        frame.indexes = mesh.indexes.data();
        frame.first = 0;
        frame.last = triangles;
        frame.scratch = &scratch;
        frame.samples = 1;
        frame.half_width = 0.5f * static_cast<float>(random_int(rng, 1, 2000));
        frame.half_height = 0.5f * static_cast<float>(random_int(rng, 1, 2000));
        const float yaw = random_float(rng, -3.0f, 3.0f), pitch = random_float(rng, -1.5f, 1.5f);
        const float distance = random_int(rng, 0, 2) ? random_float(rng, 1.9f, 8.0f) : random_float(rng, 0.0f, 1.9f); // from its middle, outside or inside
        const mat4f_t view = mat4f_mul(mat4f_translate(0.0f, 0.0f, -distance), mat4f_mul(mat4f_rotate_x(pitch), mat4f_rotate_y(yaw)));
        frame.mvp = mat4f_mul(mat4f_perspective(random_float(rng, 0.3f, 2.0f), frame.half_width / frame.half_height, 0.1f, random_int(rng, 0, 4) ? 100.0f : distance), view);
        const mat4f_t other = mat4f_rotate_y(random_float(rng, -3.0f, 3.0f));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) frame.normal_matrix.m[r][c] = view.m[r][c];
        }
        mat4f_t to_texels = mat4f_translate(100.0f, 90.0f, 0.2f);
        to_texels.m[0][0] = 70.0f;
        to_texels.m[1][1] = -70.0f;
        to_texels.m[2][2] = 0.3f;
        frame.model_to_shadow = mat4f_mul(to_texels, other);
        frame.shadow.texel = 0.004f;
        frame.shadow.right = {other.m[0][0], other.m[0][1], other.m[0][2]};
        frame.shadow.up = {other.m[1][0], other.m[1][1], other.m[1][2]};
        frame.shadow.towards = {other.m[2][0], other.m[2][1], other.m[2][2]};
    }

    scene_t(const scene_t &) = delete;
    scene_t &operator=(const scene_t &) = delete;

    /**
     * @brief a file can have anything in it, or a number gets too big on its way
     */
    void break_some(std::mt19937 &rng) {
        for (vec3f_t &p : mesh.positions) {
            if (random_int(rng, 0, 9) != 0) continue;
            const float broken[] = {NAN, INFINITY, -INFINITY, 3e38f};
            float *f[] = {&p.x, &p.y, &p.z};
            *f[random_int(rng, 0, 2)] = broken[random_int(rng, 0, 3)];
        }
    }

    void clear_scratch() {
        const size_t n = mesh.vertex_count();
        scratch.screen.assign(n, {UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED});
        scratch.outcodes.assign(n, 0xFFFF);
        scratch.normals.assign(n, {UNTOUCHED, UNTOUCHED, UNTOUCHED});
        scratch.tangents.assign(n, {UNTOUCHED, UNTOUCHED, UNTOUCHED});
        scratch.shadow.assign(n, {UNTOUCHED, UNTOUCHED, UNTOUCHED});
    }
};

uint16_t outcode_of(const vec4f_t &c) {
    const float guard = GUARD_BAND * c.w;
    uint16_t code = 0;
    if (c.x < -c.w) code |= OUT_LEFT;
    if (c.x > c.w) code |= OUT_RIGHT;
    if (c.y < -c.w) code |= OUT_BOTTOM;
    if (c.y > c.w) code |= OUT_TOP;
    if (c.z < -c.w) code |= OUT_NEAR;
    if (c.z > c.w) code |= OUT_FAR;
    if (c.x < -guard) code |= OUT_GUARD_LEFT;
    if (c.x > guard) code |= OUT_GUARD_RIGHT;
    if (c.y < -guard) code |= OUT_GUARD_BOTTOM;
    if (c.y > guard) code |= OUT_GUARD_TOP;
    return code;
}

/**
 * @brief every vertex comes out as if it had been transformed on its own, and only those that were asked for change
 */
void test_vertices() {
    std::mt19937 rng(8);
    int wrong_codes = 0, wrong_places = 0, wrong_marks = 0, wrong_directions = 0, wrong_shadows = 0, wrong_total = 0, touched = 0;
    int all = 0, near_ones = 0, beyond_guard = 0, broken = 0;
    for (int round = 0; round < 3000; ++round) {
        const size_t count = static_cast<size_t>(random_int(rng, 1, 40));
        scene_t scene(rng, count, 0);
        if (round % 4 == 0) scene.break_some(rng);
        frame_t &frame = scene.frame;
        const bool need_normals = round % 2 == 0;
        frame.shadows = round % 3 != 0;
        frame.tangents = round % 5 == 0;
        scene.clear_scratch();
        const size_t first = round % 7 == 0 ? static_cast<size_t>(random_int(rng, 0, static_cast<int32_t>(count) - 1)) : 0;
        const size_t last = round % 7 == 0 ? static_cast<size_t>(random_int(rng, static_cast<int32_t>(first), static_cast<int32_t>(count))) : count;
        const uint16_t total = transform_vertices(frame, need_normals, &scene.scratch, first, last);

        uint16_t expected_total = 0;
        for (size_t i = 0; i < count; ++i) {
            const vec4f_t screen = scene.scratch.screen[i];
            const vec3f_t normal = scene.scratch.normals[i], tangent = scene.scratch.tangents[i], shadow = scene.scratch.shadow[i];
            const vec3f_t nothing = {scene_t::UNTOUCHED, scene_t::UNTOUCHED, scene_t::UNTOUCHED};
            const bool asked = i >= first && i < last;
            touched += !asked && (screen.x != scene_t::UNTOUCHED || screen.w != scene_t::UNTOUCHED || scene.scratch.outcodes[i] != 0xFFFF);
            touched += !(asked && need_normals) && !same_bits(normal, nothing);
            touched += !(asked && frame.tangents) && !same_bits(tangent, nothing);
            touched += !(asked && frame.shadows) && !same_bits(shadow, nothing);
            if (!asked) continue;

            const vec3f_t p = scene.mesh.positions[i];
            const vec4f_t clip = mat4f_mul_vec4f(&frame.mvp, {p.x, p.y, p.z, 1.0f});
            const uint16_t code = outcode_of(clip);
            expected_total |= code;
            wrong_codes += scene.scratch.outcodes[i] != code;
            if (code & CLIP_MASK) {
                wrong_marks += screen.x != (code & OUT_NEAR ? INFINITY : -INFINITY);
                near_ones += (code & OUT_NEAR) != 0;
                beyond_guard += (code & OUT_NEAR) == 0;
            } else {
                wrong_places += !same_bits(screen, project_to_screen(clip, frame.half_width, frame.half_height));
                broken += std::isnan(screen.x);
            }
            const vec3f_t expected_normal = mat3f_mul_vec3f(frame.normal_matrix, scene.mesh.normals[i]);
            const vec4f_t along = scene.mesh.tangents[i];
            if (need_normals) wrong_directions += !same_bits(normal, expected_normal);
            if (frame.tangents) wrong_directions += !same_bits(tangent, mat3f_mul_vec3f(frame.normal_matrix, {along.x, along.y, along.z}));
            if (frame.shadows) {
                const vec4f_t q = mat4f_mul_vec4f(&frame.model_to_shadow, {p.x, p.y, p.z, 1.0f});
                const vec3f_t place = {q.x, q.y, q.z};
                wrong_shadows += !same_bits(shadow, need_normals ? frame.shadow.lift_off(place, expected_normal) : place);
            }
            ++all;
        }
        wrong_total += total != expected_total;
    }
    CHECK(touched == 0, "eights: %d vertices changed though nobody asked for them", touched);
    CHECK(wrong_codes == 0 && wrong_total == 0, "eights: %d of %d vertices are on the wrong side of a plane, %d times all together say something else", wrong_codes, all, wrong_total);
    CHECK(wrong_places == 0 && wrong_marks == 0, "eights: %d of %d vertices are in another place, %d don't say that they need clipping", wrong_places, all, wrong_marks);
    CHECK(wrong_directions == 0 && wrong_shadows == 0, "eights: %d directions and %d places in the shadow map are different", wrong_directions, wrong_shadows);
    CHECK(near_ones > 1000 && beyond_guard > 1000 && broken > 100 && near_ones + beyond_guard < all / 2, "eights: %d vertices, %d behind the near plane, %d beyond the guard band, %d broken",
          all, near_ones, beyond_guard, broken);
}

// ---- triangles ----

/**
 * @brief the smallest policy that wants to know everything there is about the triangles of a tile
 */
struct number_policy_t {
    static constexpr int N = 1;
    static constexpr float NEAR_TO_FAR = 1.0f;

    void load(const frame_t &, const uint32_t vertex, float *out) const { *out = static_cast<float>(vertex); }
};

/**
 * @brief writes down which triangles it gets
 */
struct list_sink_t {
    struct entry_t {
        size_t triangle;
        pixel_rect_t bounds;
        float area;
        vec4f_t corners[3]; // only of clipped ones
        float var[3];

        bool operator==(const entry_t &o) const {
            bool same = triangle == o.triangle && bounds.min_x == o.bounds.min_x && bounds.min_y == o.bounds.min_y && bounds.max_x == o.bounds.max_x &&
                        bounds.max_y == o.bounds.max_y && (same_bits(area, o.area) || std::fabs(area - o.area) <= 3e-7f * std::fabs(area));
            for (int k = 0; k < 3; ++k) same = same && same_bits(corners[k], o.corners[k]) && same_bits(var[k], o.var[k]);
            return same;
        }
    };

    const frame_t &frame;
    pixel_rect_t rect;
    std::vector<entry_t> entries = {};
    int one_by_one = 0, eights = 0, clipped = 0;

    const pixel_rect_t &screen_rect() const { return rect; }

    void mesh_triangle(const size_t triangle, const uint32_t *corner) {
        const std::vector<vec4f_t> &screen = frame.scratch->screen;
        ++one_by_one;
        pixel_rect_t bounds;
        double area;
        if (visible_bounds(frame, triangle, screen[corner[0]], screen[corner[1]], screen[corner[2]], rect, &bounds, &area)) {
            entries.push_back({triangle, bounds, static_cast<float>(area), {}, {}});
        }
    }

    void mesh_triangles(const size_t first, const uint32_t *corners, const seen8_t &eight) {
        const int_lanes_t min_x(eight.bounds.min_x), min_y(eight.bounds.min_y), max_x(eight.bounds.max_x), max_y(eight.bounds.max_y);
        const lanes_t area(eight.area);
        ++eights;
        for (size_t i = 0; i < 8; ++i) {
            if (!(eight.seen >> i & 1)) continue;
            // the corners are those of these triangles
            const bool right = corners == &frame.indexes[first * 3];
            entries.push_back({right ? first + i : SIZE_MAX, {min_x.v[i], min_y.v[i], max_x.v[i], max_y.v[i]}, area.v[i], {}, {}});
        }
    }

    void clipped_triangle(const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const float *const *var) {
        ++clipped;
        entries.push_back({triangle, {}, 0.0f, {s0, s1, s2}, {var[0][0], var[1][0], var[2][0]}});
    }
};

/**
 * @brief walk_triangles() finds the same triangles in the same order as walk_one_by_one(), whatever the camera and the mesh are, and sorts
 *        them into the same tiles
 */
void test_triangles() {
    std::mt19937 rng(88);
    int wrong = 0, wrong_tiles = 0, listed = 0, eights = 0, one_by_one = 0, clipped = 0, with_far = 0, in_tiles = 0;
    const number_policy_t policy;
    for (int round = 0; round < 6000; ++round) {
        const size_t triangles = static_cast<size_t>(random_int(rng, 0, 150));
        scene_t scene(rng, static_cast<size_t>(random_int(rng, 3, 60)), triangles);
        if (round % 5 == 0) scene.break_some(rng);
        frame_t &frame = scene.frame;
        frame.mirrored = random_int(rng, 0, 1) != 0;
        frame.sample_reach = random_int(rng, 0, 1) ? MSAA_REACH : 0.0f;
        // the sides and what hides them, for the camera, for a light, or anything at all
        std::vector<uint8_t> sides(triangles);
        for (uint8_t &s : sides) s = static_cast<uint8_t>(random_int(rng, 0, 15));
        frame.sides = random_int(rng, 0, 1) && triangles > 0 ? sides.data() : nullptr;
        frame.common_sides = static_cast<uint8_t>(random_int(rng, 0, 15));
        for (uint8_t &hidden : frame.hidden) hidden = static_cast<uint8_t>(random_int(rng, 0, 2) ? random_int(rng, 0, 15) : 0);
        scene.clear_scratch();
        scene.scratch.all_outcodes = transform_vertices(frame, false, &scene.scratch, 0, scene.mesh.vertex_count());
        with_far += (scene.scratch.all_outcodes & OUT_FAR) != 0;

        const pixel_rect_t screen = {0, 0, static_cast<int32_t>(2.0f * frame.half_width) - 1, static_cast<int32_t>(2.0f * frame.half_height) - 1};
        const size_t last = round % 2 ? triangles : static_cast<size_t>(random_int(rng, 0, static_cast<int32_t>(triangles)));
        const size_t first = round % 3 ? 0 : static_cast<size_t>(random_int(rng, 0, static_cast<int32_t>(last)));
        list_sink_t got = {frame, screen}, expected = {frame, screen};
        walk_triangles(frame, policy, first, last, got);
        walk_one_by_one(frame, policy, first, last, expected);
        wrong += !(got.entries == expected.entries);
        listed += static_cast<int>(expected.entries.size());
        eights += got.eights;
        one_by_one += got.one_by_one;
        clipped += got.clipped;

        const tile_grid_t grid = tile_grid_t::make(screen, round % 2 + 1);
        bin_chunk_t chunk, expected_chunk;
        chunk.reset(grid.count());
        expected_chunk.reset(grid.count());
        bin_sink_t<number_policy_t> sink{frame, grid, chunk, scene.scratch.screen.data()}, expected_sink{frame, grid, expected_chunk, scene.scratch.screen.data()};
        walk_triangles(frame, policy, first, last, sink);
        walk_one_by_one(frame, policy, first, last, expected_sink);
        bool same = chunk.used == expected_chunk.used && chunk.clipped.size() == expected_chunk.clipped.size();
        for (size_t tile = 0; tile < grid.count(); ++tile) {
            const tile_list_t &a = chunk.tiles[tile], &b = expected_chunk.tiles[tile];
            // a broken vertex can be so far away that the area isn't a number any more
            same = same && a.entries == b.entries && (same_bits(a.area, b.area) || std::fabs(a.area - b.area) <= 1e-5f * b.area);
            in_tiles += static_cast<int>(b.entries.size());
        }
        wrong_tiles += !same;
    }
    CHECK(wrong == 0, "eights: other triangles or another order in %d of 6000 scenes", wrong);
    CHECK(wrong_tiles == 0, "eights: the tiles have other triangles in %d of 6000 scenes", wrong_tiles);
    CHECK(listed > 50000 && in_tiles > listed, "eights: only %d triangles can be seen, %d in tiles", listed, in_tiles);
    CHECK(eights > 10000 && one_by_one > 10000 && clipped > 10000 && with_far > 500 && with_far < 3000,
          "eights: %d times 8 at once, %d one by one, %d clipped, %d scenes reach beyond the far plane", eights, one_by_one, clipped, with_far);
}

// ---- pictures ----

/**
 * @brief a wavy sheet of small triangles, dozens of them in every tile but only one or two behind each other
 */
mesh_t make_sheet() {
    constexpr uint32_t N = 36;
    mesh_t mesh;
    mesh.uniform_color = false;
    for (uint32_t y = 0; y <= N; ++y) {
        for (uint32_t x = 0; x <= N; ++x) {
            const float u = static_cast<float>(x) / N * 2.0f - 1.0f, v = static_cast<float>(y) / N * 2.0f - 1.0f;
            mesh.positions.push_back({1.3f * u, 1.3f * v, 0.3f * std::sin(5.0f * u) * std::cos(4.0f * v)});
            const vec3f_t n = {-1.5f * std::cos(5.0f * u) * std::cos(4.0f * v) / 1.3f, 1.2f * std::sin(5.0f * u) * std::sin(4.0f * v) / 1.3f, 1.0f};
            const float length = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            mesh.normals.push_back({n.x / length, n.y / length, n.z / length});
            mesh.colors.push_back({0.5f + 0.5f * u, 0.5f + 0.5f * v, 0.7f});
        }
    }
    for (uint32_t y = 0; y < N; ++y) {
        for (uint32_t x = 0; x < N; ++x) {
            const uint32_t a = y * (N + 1) + x, c = a + N + 1;
            for (const uint32_t i : {a, a + 1, c + 1, a, c + 1, c}) mesh.indexes.push_back(i);
        }
    }
    for (size_t t = 0; t < mesh.triangle_count(); ++t) {
        const uint32_t *corner = &mesh.indexes[3 * t];
        const vec3f_t p = mesh.positions[corner[0]], q = mesh.positions[corner[1]], r = mesh.positions[corner[2]];
        const vec3f_t a = {q.x - p.x, q.y - p.y, q.z - p.z}, b = {r.x - p.x, r.y - p.y, r.z - p.z};
        const vec3f_t n = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        const float length = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        mesh.face_normals.push_back({n.x / length, n.y / length, n.z / length});
        mesh.face_colors.push_back(mesh.colors[corner[0]]);
    }
    return mesh;
}

/**
 * @brief a mesh gives the same colors and depths to the bit when it is drawn at once, in two calls, or 7 triangles at a time, for which
 *        there are never 8 to look at together
 */
void test_pictures() {
    const mesh_t mesh = make_sheet();
    const size_t triangles = mesh.triangle_count();
    const auto part_of = [&](const size_t first, const size_t last) {
        mesh_t part = mesh;
        part.indexes.assign(mesh.indexes.begin() + static_cast<ptrdiff_t>(3 * first), mesh.indexes.begin() + static_cast<ptrdiff_t>(3 * last));
        part.face_normals.assign(mesh.face_normals.begin() + static_cast<ptrdiff_t>(first), mesh.face_normals.begin() + static_cast<ptrdiff_t>(last));
        part.face_colors.assign(mesh.face_colors.begin() + static_cast<ptrdiff_t>(first), mesh.face_colors.begin() + static_cast<ptrdiff_t>(last));
        return part;
    };
    std::vector<mesh_t> sevens;
    for (size_t t = 0; t < triangles; t += 7) sevens.push_back(part_of(t, std::min(t + 7, triangles)));
    const mesh_t first = part_of(0, triangles / 3), second = part_of(triangles / 3, triangles);

    const mat4f_t model = mat4f_identity();
    const color_t background = 0xFF203040u;
    renderer_t one(1), three(3);
    int wrong = 0, pictures = 0;
    for (const float distance : {3.0f, 0.9f}) { // all of it, and the camera close to it
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_NORMALS, SHADE_PBR}) {
            for (const uint8_t samples : {uint8_t{1}, uint8_t{openrast::simd::MSAA_SAMPLES}}) {
                camera_t camera;
                camera.distance = distance;
                camera.yaw = 0.7f;
                camera.pitch = 0.3f;
                render_settings_t settings;
                settings.shade = shade;
                settings.msaa = samples;
                buffers_t expected(210, 150);
                for (size_t i = 0; i < sevens.size(); ++i) {
                    one.render_mesh(expected.fb, expected.db, &sevens[i], &model, &camera, &settings, i == 0 ? &background : nullptr);
                }
                const size_t pixels = static_cast<size_t>(expected.fb->width) * expected.fb->height;
                for (renderer_t *renderer : {&one, &three}) {
                    for (const bool parts : {false, true}) {
                        buffers_t got(210, 150);
                        renderer->render_mesh(got.fb, got.db, parts ? &first : &mesh, &model, &camera, &settings, &background);
                        if (parts) renderer->render_mesh(got.fb, got.db, &second, &model, &camera, &settings, nullptr);
                        ++pictures;
                        wrong += std::memcmp(got.fb->buffer, expected.fb->buffer, pixels * sizeof(uint32_t)) != 0 ||
                                 std::memcmp(got.db->buffer, expected.db->buffer, pixels * sizeof(float)) != 0;
                    }
                }
            }
        }
    }
    CHECK(wrong == 0, "eights: %d of %d pictures differ from those drawn 7 triangles at a time", wrong, pictures);
}

} // namespace

void run_eights_tests() {
    test_vectors();
    test_areas_and_bounds();
    test_vertices();
    test_triangles();
    test_pictures();
}
