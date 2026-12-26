#pragma once

/**
 * @file
 * @brief the inside of renderer_t: vertex stage, rejecting and clipping, binning into tiles, drawing the tiles on all
 *        threads, the shade mode policies. not part of the library's interface: renderer.cpp includes it, and so do
 *        the files that compile the textured and the pbr draws, so they all build in parallel (renderer_*.cpp)
 */

#include "renderer.hpp"
#include "glow.hpp"
#include "layers.hpp"
#include "pbr.hpp"
#include "shading.hpp"
#include "../rasterizer/simd/triangle_shaded_avx2.hpp"
#include "../rasterizer/simd/triangles8.hpp"
#include "../rasterizer/simd/vectors8.hpp"
#include "thread_pool.hpp"
#include "tile_shares.hpp"
#include "visible_first.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace openrast::render_detail {

using openrast::simd::pixel_rect_t;
using openrast::simd::raster_triangle_t;


/**
 * @brief per vertex buffers, kept between frames so rendering doesn't allocate every frame
 */
struct render_scratch_t {
    std::vector<vec4f_t> screen;    // x and y in pixels, NDC depth, 1 / w. x is infinite where triangles have to be clipped
    std::vector<vec3f_t> normals;   // view space (that of the environment for SHADE_PBR), only set when the shade mode needs them
    std::vector<uint16_t> outcodes; // clip planes the vertex is outside of
    uint16_t all_outcodes = 0;      // those of all vertices together
    std::vector<vec3f_t> shadow;    // shadow map texel x, y and NDC depth, only set with shadows
    std::vector<vec3f_t> tangents;  // in the space of the normals, only set with normal maps
};

enum outcode_bits : uint16_t {
    OUT_LEFT = 1 << 0,
    OUT_RIGHT = 1 << 1,
    OUT_BOTTOM = 1 << 2,
    OUT_TOP = 1 << 3,
    OUT_NEAR = 1 << 4,
    OUT_FAR = 1 << 5,
    OUT_GUARD_LEFT = 1 << 6,
    OUT_GUARD_RIGHT = 1 << 7,
    OUT_GUARD_BOTTOM = 1 << 8,
    OUT_GUARD_TOP = 1 << 9,
};

// all 3 vertices outside the same one of these planes = the triangle can't be visible
constexpr uint16_t REJECT_MASK = OUT_LEFT | OUT_RIGHT | OUT_BOTTOM | OUT_TOP | OUT_NEAR | OUT_FAR;

// any vertex outside one of these = the triangle has to be clipped before it can be rasterized
constexpr uint16_t CLIP_MASK = OUT_NEAR | OUT_GUARD_LEFT | OUT_GUARD_RIGHT | OUT_GUARD_BOTTOM | OUT_GUARD_TOP;
constexpr uint16_t CLIP_PLANES[] = {OUT_NEAR, OUT_GUARD_LEFT, OUT_GUARD_RIGHT, OUT_GUARD_BOTTOM, OUT_GUARD_TOP};

// vertices can be this many half viewports away from the center before the triangle gets clipped against
// the guard band. triangles poking a bit out of the screen skip clipping, huge ones keep the edge math precise
constexpr float GUARD_BAND = 4.0f;

// a triangle clipped by all 5 planes has at most 3 + 5 corners
constexpr int MAX_CLIPPED_VERTEXES = 9;

/**
 * @return the outcode_bits of 8 places in clip space
 */
__always_inline __m256i compute_outcodes(const openrast::simd::vec3x8_t &c, const __m256 w) {
    const __m256 sign = _mm256_set1_ps(-0.0f), guard = _mm256_mul_ps(_mm256_set1_ps(GUARD_BAND), w);
    const auto outside = [sign](const __m256 v, const __m256 limit, const outcode_bits below, const outcode_bits above) {
        const __m256i under = _mm256_castps_si256(_mm256_cmp_ps(v, _mm256_xor_ps(limit, sign), _CMP_LT_OQ));
        const __m256i over = _mm256_castps_si256(_mm256_cmp_ps(v, limit, _CMP_GT_OQ));
        return _mm256_or_si256(_mm256_and_si256(under, _mm256_set1_epi32(below)), _mm256_and_si256(over, _mm256_set1_epi32(above)));
    };
    const __m256i screen = _mm256_or_si256(outside(c.x, w, OUT_LEFT, OUT_RIGHT), outside(c.y, w, OUT_BOTTOM, OUT_TOP));
    const __m256i far_away = _mm256_or_si256(outside(c.x, guard, OUT_GUARD_LEFT, OUT_GUARD_RIGHT), outside(c.y, guard, OUT_GUARD_BOTTOM, OUT_GUARD_TOP));
    return _mm256_or_si256(_mm256_or_si256(screen, far_away), outside(c.z, w, OUT_NEAR, OUT_FAR));
}

/**
 * @return >= 0 when p is on the visible side of plane
 */
__always_inline float plane_distance(const uint16_t plane, const vec4f_t p) {
    switch (plane) {
        case OUT_NEAR: return p.z + p.w;
        case OUT_GUARD_LEFT: return p.x + GUARD_BAND * p.w;
        case OUT_GUARD_RIGHT: return GUARD_BAND * p.w - p.x;
        case OUT_GUARD_BOTTOM: return p.y + GUARD_BAND * p.w;
        default: return GUARD_BAND * p.w - p.y;
    }
}

struct mat3f_t {
    float m[3][3];
};

__always_inline vec3f_t mat3f_mul_vec3f(const mat3f_t &mat, const vec3f_t v) {
    return {
        mat.m[0][0] * v.x + mat.m[0][1] * v.y + mat.m[0][2] * v.z,
        mat.m[1][0] * v.x + mat.m[1][1] * v.y + mat.m[1][2] * v.z,
        mat.m[2][0] * v.x + mat.m[2][1] * v.y + mat.m[2][2] * v.z
    };
}

/**
 * @return whether something can be looked up in map
 */
inline bool shadow_map_ready(const shadow_map_t *map) {
    return map && map->light >= 0 && !map->empty && map->size > 0 && map->depth.size() == static_cast<size_t>(map->size) * map->size;
}

/**
 * @param to_normals turns world space into that of the normals that lit() gets
 * @param search gets ready for the map, on all threads of pool. null looks at the map for every place, with equally sharp edges
 *        whatever the size of the light: for a few lookups in many maps
 */
inline shadow8_t shadow_lookup(const shadow_map_t &map, const mat4f_t &to_normals, shadow_search_t *search, thread_pool_t *pool) {
    shadow8_t out;
    out.depth = map.depth.data();
    out.size = static_cast<int32_t>(map.size);
    out.texel = map.texel / map.radius;
    out.bias = SHADOW_DEPTH_BIAS * out.texel;
    const auto turned = [&to_normals](const float x, const float y, const float z) -> vec3f_t {
        const vec4f_t v = mat4f_mul_vec4f(&to_normals, {x, y, z, 0.0f});
        return vec3f_normalize({v.x, v.y, v.z});
    };
    const auto &m = map.world_to_texel.m;
    out.right = turned(m[0][0], m[0][1], m[0][2]);
    out.up = turned(-m[1][0], -m[1][1], -m[1][2]); // texels go down
    out.towards = turned(map.direction.x, map.direction.y, map.direction.z);
    if (search) {
        if (map.disc > 0.0f && std::isfinite(map.disc)) {
            out.spread = map.disc / out.texel;
            out.wide = SHADOW_LEAST_RADIUS / out.spread;
        }
        // enough for something as near to the light as possible around places as far away as possible, both on the map
        const float most = std::clamp(2.0f * out.spread, SHADOW_LEAST_RADIUS, SHADOW_MOST_RADIUS);
        search->build(map.depth.data(), map.size, most, map.drawing, pool);
        out.set_search(search);
    }
    return out;
}

/**
 * @brief turns v the other way round than the rotation m
 */
inline vec3f_t turn_back(const mat4f_t &m, const vec3f_t v) {
    return {m.m[0][0] * v.x + m.m[1][0] * v.y + m.m[2][0] * v.z,
            m.m[0][1] * v.x + m.m[1][1] * v.y + m.m[2][1] * v.z,
            m.m[0][2] * v.x + m.m[1][2] * v.y + m.m[2][2] * v.z};
}

/**
 * @brief the environment of SHADE_PBR
 */
inline const environment_t &environment_of(const render_settings_t &settings) {
    return settings.environment && !settings.environment->empty() ? *settings.environment : environment_studio();
}

/**
 * @brief everything the triangle stage needs for one frame
 */
struct frame_t {
    openrast::FB2 *fb;
    openrast::DB *db;
    openrast::simd::sample_target_t target; // where triangles get drawn: fb and db, or the msaa samples
    int samples;                            // per pixel, 1 or openrast::simd::MSAA_SAMPLES
    float sample_reach;                     // 0, or openrast::simd::MSAA_REACH with msaa
    const mesh_t *mesh;
    bool cutouts;            // mesh->has_cutouts()
    const light8_t *unlit;   // the light of unlit surfaces (surface_t::unlit), null when the mesh has none, see is_unlit()
    const uint32_t *indexes; // those of the mesh, or as many others
    size_t first, last;      // the triangles that get drawn are [first, last)
    const render_scratch_t *scratch;
    mat4f_t mvp;
    mat3f_t normal_matrix; // model space -> view space (that of the environment for SHADE_PBR), without the scale
    frame_lights_t lights;
    float half_width;
    float half_height;
    bool mirrored; // see is_mirrored()
    bool tangents; // shading with normal maps: transform_vertices() fills scratch->tangents

    // a triangle is left out when one of the bits of hidden[whether its back is seen] is set in its sides (triangle_side_t)
    const uint8_t *sides; // mesh_t::triangle_sides, null = common_sides for all
    uint8_t common_sides;
    uint8_t hidden[2];

    // shadows: transform_vertices() fills scratch->shadow and the policies with Shadow read it
    bool shadows;
    mat4f_t model_to_shadow; // model space -> shadow map texel x, y and NDC depth
    shadow8_t shadow;
};

/**
 * @return whether a triangle has an unlit surface, for flat and smooth shading
 */
__always_inline bool is_unlit(const frame_t &frame, const size_t triangle) {
    if (__builtin_expect(!frame.unlit, 1)) return false;
    const mesh_t &mesh = *frame.mesh;
    const size_t surface = mesh.triangle_surfaces.empty() ? 0 : mesh.triangle_surfaces[triangle];
    return surface < mesh.surfaces.size() && mesh.surfaces[surface].unlit;
}

/**
 * @return whether a model matrix makes the mirror image of a mesh. its front faces go around the other way then
 */
inline bool is_mirrored(const mat4f_t &model_matrix) {
    const auto &m = model_matrix.m;
    const float determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                              m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    return determinant < 0.0f;
}

/**
 * @brief sets frame.sides and common_sides from what mesh_build() found out
 */
inline void find_sides(frame_t &frame) {
    const mesh_t &mesh = *frame.mesh;
    frame.sides = mesh.triangle_sides.empty() ? nullptr : mesh.triangle_sides.data();
    frame.common_sides = mesh.closed && !frame.cutouts ? SIDE_BACK_HIDDEN : 0;
}

/**
 * @brief decides which triangles of frame.mesh the camera gets to see
 * @param cut some of the mesh is nearer than the near plane or behind the camera: the camera can be inside of it then, or see
 *        its inside through the cut
 */
inline void hide_sides(frame_t &frame, const culling_t culling, const bool cut) {
    if (culling == CULLING_AUTO) {
        find_sides(frame);
        frame.hidden[0] = SIDE_NO_FRONT;
        frame.hidden[1] = cut ? SIDE_NO_BACK : SIDE_NO_BACK | SIDE_BACK_HIDDEN;
    } else {
        frame.sides = nullptr;
        frame.common_sides = culling == CULLING_ON ? SIDE_NO_BACK : 0;
        frame.hidden[0] = 0;
        frame.hidden[1] = SIDE_NO_BACK;
    }
}

/**
 * @param back whether the triangle is seen from the back
 */
__always_inline bool is_hidden(const frame_t &frame, const size_t triangle, const bool back) {
    const uint8_t sides = frame.sides ? frame.sides[triangle] : frame.common_sides;
    return (sides & frame.hidden[back]) != 0;
}

/**
 * @return x and y in pixels snapped to the subpixel grid, NDC depth, 1 / w
 */
__always_inline vec4f_t project_to_screen(const vec4f_t c, const float half_width, const float half_height) {
    const float inv_w = 1.0f / c.w;
    return {
        openrast::simd::snap_to_subpixel((c.x * inv_w + 1.0f) * half_width),
        openrast::simd::snap_to_subpixel((1.0f - c.y * inv_w) * half_height),
        c.z * inv_w,
        inv_w
    };
}

/**
 * @brief a matrix with every number in all 8 lanes. it does the same as mat4f_mul_vec4f() and mat3f_mul_vec3f(), step by step, so the
 *        results are the same to the last bit
 */
struct matrix8_t {
    __m256 m[3][3];

    template <typename Matrix>
    explicit matrix8_t(const Matrix &from) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) m[r][c] = _mm256_set1_ps(from.m[r][c]);
        }
    }

    __always_inline openrast::simd::vec3x8_t direction(const openrast::simd::vec3x8_t &v) const { return {row(m[0], v), row(m[1], v), row(m[2], v)}; }

    static __always_inline __m256 row(const __m256 (&r)[3], const openrast::simd::vec3x8_t &v) {
        return _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(r[0], v.x), _mm256_mul_ps(r[1], v.y)), _mm256_mul_ps(r[2], v.z));
    }
};

__always_inline __m256 snap8(const __m256 v) {
    const __m256 steps = _mm256_mul_ps(v, _mm256_set1_ps(openrast::simd::SUBPIXEL_STEPS));
    return _mm256_mul_ps(_mm256_round_ps(steps, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC), _mm256_set1_ps(1.0f / openrast::simd::SUBPIXEL_STEPS));
}

/**
 * @brief where 8 vertices are looked up in the shadow map
 */
struct shadow_place8_t {
    matrix8_t turn;
    __m256 move[3], right[3], up[3], towards[3], offset, down;

    explicit shadow_place8_t(const frame_t &frame)
        : turn(frame.model_to_shadow), offset(_mm256_set1_ps(SHADOW_NORMAL_OFFSET)), down(_mm256_set1_ps(SHADOW_NORMAL_OFFSET * frame.shadow.texel)) {
        for (int r = 0; r < 3; ++r) move[r] = _mm256_set1_ps(frame.model_to_shadow.m[r][3]);
        const auto all = [](const vec3f_t &v, __m256 (&out)[3]) {
            out[0] = _mm256_set1_ps(v.x);
            out[1] = _mm256_set1_ps(v.y);
            out[2] = _mm256_set1_ps(v.z);
        };
        all(frame.shadow.right, right);
        all(frame.shadow.up, up);
        all(frame.shadow.towards, towards);
    }

    __always_inline openrast::simd::vec3x8_t operator()(const openrast::simd::vec3x8_t &position) const {
        const openrast::simd::vec3x8_t d = turn.direction(position);
        return {_mm256_add_ps(d.x, move[0]), _mm256_add_ps(d.y, move[1]), _mm256_add_ps(d.z, move[2])};
    }

    /**
     * @brief shadow8_t::lift_off() for all of them
     */
    __always_inline openrast::simd::vec3x8_t lifted(const openrast::simd::vec3x8_t &position, const openrast::simd::vec3x8_t &n) const {
        const openrast::simd::vec3x8_t p = (*this)(position);
        const auto along = [&n](const __m256 (&axis)[3]) {
            return _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(n.x, axis[0]), _mm256_mul_ps(n.y, axis[1])), _mm256_mul_ps(n.z, axis[2]));
        };
        return {_mm256_add_ps(p.x, _mm256_mul_ps(offset, along(right))), _mm256_sub_ps(p.y, _mm256_mul_ps(offset, along(up))),
                _mm256_sub_ps(p.z, _mm256_mul_ps(down, along(towards)))};
    }
};

/**
 * @brief 8 vectors from v on, or all that are left: the last one is in the other lanes too then
 */
template <typename Vector>
__always_inline openrast::simd::vec3x8_t load_next_vectors(const Vector *v, const size_t left) {
    if (__builtin_expect(left >= 8, 1)) return openrast::simd::load_vectors8(v);
    Vector some[8];
    for (size_t i = 0; i < 8; ++i) some[i] = v[std::min(i, left - 1)];
    return openrast::simd::load_vectors8(some);
}

/**
 * @brief stores as many vectors as load_next_vectors() has loaded
 * @param v what store_vectors8() takes in front of the place to store to
 */
template <typename Vector, typename... Lanes>
__always_inline void store_next_vectors(Vector *out, const size_t left, const Lanes &...v) {
    if (__builtin_expect(left >= 8, 1)) {
        openrast::simd::store_vectors8(v..., out);
        return;
    }
    Vector some[8];
    openrast::simd::store_vectors8(v..., some);
    std::copy_n(some, left, out);
}

/**
 * @return the outcodes of all these vertices together
 */
inline uint16_t transform_vertices(const frame_t &frame, const bool need_normals, render_scratch_t *scratch, const size_t first, const size_t last) {
    using openrast::simd::vec3x8_t;
    const matrix8_t to_clip(frame.mvp), turn(frame.normal_matrix);
    const __m256 move[4] = {_mm256_set1_ps(frame.mvp.m[0][3]), _mm256_set1_ps(frame.mvp.m[1][3]), _mm256_set1_ps(frame.mvp.m[2][3]), _mm256_set1_ps(frame.mvp.m[3][3])};
    const __m256 to_w[3] = {_mm256_set1_ps(frame.mvp.m[3][0]), _mm256_set1_ps(frame.mvp.m[3][1]), _mm256_set1_ps(frame.mvp.m[3][2])};
    const __m256 half_width = _mm256_set1_ps(frame.half_width), half_height = _mm256_set1_ps(frame.half_height);
    const __m256 one = _mm256_set1_ps(1.0f), infinity = _mm256_set1_ps(INFINITY), sign = _mm256_set1_ps(-0.0f);
    const shadow_place8_t to_shadow(frame);
    __m256i all_codes = _mm256_setzero_si256();

    for (size_t i = first; i < last; i += 8) {
        const size_t left = last - i;
        const vec3x8_t p = load_next_vectors(&frame.mesh->positions[i], left);
        const vec3x8_t d = to_clip.direction(p);
        const vec3x8_t c = {_mm256_add_ps(d.x, move[0]), _mm256_add_ps(d.y, move[1]), _mm256_add_ps(d.z, move[2])};
        const __m256 w = _mm256_add_ps(matrix8_t::row(to_w, p), move[3]);

        const __m256i codes = compute_outcodes(c, w);
        all_codes = _mm256_or_si256(all_codes, codes);
        alignas(16) uint16_t code[8];
        _mm_store_si128(reinterpret_cast<__m128i *>(code), _mm_packus_epi32(_mm256_castsi256_si128(codes), _mm256_extracti128_si256(codes, 1)));
        std::copy_n(code, std::min<size_t>(left, 8), &scratch->outcodes[i]);

        // project_to_screen() for all of them
        const __m256 inv_w = _mm256_div_ps(one, w);
        __m256 x = snap8(_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(c.x, inv_w), one), half_width));
        const __m256 y = snap8(_mm256_mul_ps(_mm256_sub_ps(one, _mm256_mul_ps(c.y, inv_w)), half_height));
        const __m256i clips = _mm256_and_si256(codes, _mm256_set1_epi32(CLIP_MASK));
        if (__builtin_expect(!_mm256_testz_si256(clips, clips), 0)) {
            // the triangles of these vertices get clipped, so nobody asks for their place. walk_triangles() finds them by it: behind the
            // near plane is at infinity, and beyond the guard band at minus infinity
            const __m256i not_near = _mm256_cmpeq_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(OUT_NEAR)), _mm256_setzero_si256());
            const __m256 mark = _mm256_or_ps(infinity, _mm256_and_ps(_mm256_castsi256_ps(not_near), sign));
            x = _mm256_blendv_ps(mark, x, _mm256_castsi256_ps(_mm256_cmpeq_epi32(clips, _mm256_setzero_si256())));
        }
        store_next_vectors(&scratch->screen[i], left, vec3x8_t{x, y, _mm256_mul_ps(c.z, inv_w)}, inv_w);

        vec3x8_t normal{};
        if (need_normals) {
            normal = turn.direction(load_next_vectors(&frame.mesh->normals[i], left));
            store_next_vectors(&scratch->normals[i], left, normal);
        }
        // directions along the surface turn like the normals, the model matrix only scales uniformly
        if (frame.tangents) store_next_vectors(&scratch->tangents[i], left, turn.direction(load_next_vectors(&frame.mesh->tangents[i], left)));
        if (frame.shadows) store_next_vectors(&scratch->shadow[i], left, need_normals ? to_shadow.lifted(p, normal) : to_shadow(p));
    }

    alignas(32) uint32_t codes[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(codes), all_codes);
    return static_cast<uint16_t>(codes[0] | codes[1] | codes[2] | codes[3] | codes[4] | codes[5] | codes[6] | codes[7]);
}

/**
 * @brief the frame of a mesh of which only the depth gets drawn, as a light sees it
 * @param depth size * size
 */
inline frame_t make_depth_frame(const mesh_t &mesh, const mat4f_t &view_projection, const mat4f_t &model_matrix, float *depth, const uint32_t size,
                                const render_scratch_t *scratch) {
    frame_t frame{};
    frame.target = {nullptr, depth, size, static_cast<size_t>(size) * size};
    frame.samples = 1;
    frame.sample_reach = 0.0f;
    frame.mesh = &mesh;
    frame.cutouts = mesh.has_cutouts();
    frame.indexes = mesh.indexes.data();
    frame.first = 0;
    frame.last = mesh.triangle_count();
    frame.scratch = scratch;
    frame.mvp = mat4f_mul(view_projection, model_matrix);
    frame.half_width = static_cast<float>(size) * 0.5f;
    frame.half_height = frame.half_width;
    // the first the light meets of a closed surface is always a front face. all others cast with both sides, those with
    // cutout textures too (the light comes in through their holes), and one-sided materials
    frame.mirrored = is_mirrored(model_matrix);
    find_sides(frame);
    frame.hidden[0] = SIDE_NO_SHADOW;
    frame.hidden[1] = SIDE_NO_SHADOW | SIDE_BACK_HIDDEN;
    return frame;
}

// a policy says which varyings a shade mode needs and builds its shader. load() gets those of a vertex for the front of its
// triangle, and turn() makes those of all three corners fit the side that is seen: facing is -1 when that is the back and else 1

/**
 * @brief the shadow map coordinates of a vertex, the last 3 varyings of a policy with shadows
 */
__always_inline void load_shadow(const frame_t &frame, const uint32_t vertex, float *out) {
    const vec3f_t s = frame.scratch->shadow[vertex];
    out[0] = s.x;
    out[1] = s.y;
    out[2] = s.z;
}

/**
 * @brief shading with normals looks up places above the front of the surface, this takes them to the other side when that is seen
 * @param var the normals come first, turned to it already
 * @param first which varying the shadow map coordinates begin with
 */
template <size_t N>
__always_inline void turn_shadows(const frame_t &frame, const float facing, float (&var)[3][N], const int first) {
    if (__builtin_expect(facing > 0.0f, 1)) return;
    for (float *corner : {var[0], var[1], var[2]}) {
        float *place = corner + first;
        const vec3f_t turned = frame.shadow.lift_off({place[0], place[1], place[2]}, {corner[0], corner[1], corner[2]}, 2.0f * SHADOW_NORMAL_OFFSET);
        place[0] = turned.x;
        place[1] = turned.y;
        place[2] = turned.z;
    }
}

/**
 * @brief the normal of a vertex, the first 3 varyings of a policy with normals
 */
__always_inline void load_normal(const frame_t &frame, const uint32_t vertex, float *out) {
    const vec3f_t n = frame.scratch->normals[vertex];
    out[0] = n.x;
    out[1] = n.y;
    out[2] = n.z;
}

/**
 * @brief turns a direction of all three corners to the side that is seen
 * @param first which varying its x is
 */
template <size_t N>
__always_inline void turn_directions(const float facing, float (&var)[3][N], const int first) {
    for (float *corner : {var[0], var[1], var[2]}) {
        for (int i = first; i < first + 3; ++i) corner[i] *= facing;
    }
}

/**
 * @return the normal of a triangle on the side that is seen, in the space of the lights
 */
__always_inline vec3f_t seen_normal(const frame_t &frame, const size_t triangle, const float facing) {
    const vec3f_t n = mat3f_mul_vec3f(frame.normal_matrix, frame.mesh->face_normals[triangle]);
    return {n.x * facing, n.y * facing, n.z * facing};
}

/**
 * @brief flat shading looks up places above the triangle itself, on the side that is seen
 * @param first which varying the shadow map coordinates begin with
 */
template <size_t N>
__always_inline void lift_shadows(const frame_t &frame, const size_t triangle, const float facing, float (&var)[3][N], const int first) {
    const vec3f_t lift = frame.shadow.lift_off({0.0f, 0.0f, 0.0f}, seen_normal(frame, triangle, facing));
    for (float *corner : {var[0], var[1], var[2]}) {
        corner[first] += lift.x;
        corner[first + 1] += lift.y;
        corner[first + 2] += lift.z;
    }
}

/**
 * @brief the color a flat lit triangle gets, base times light plus highlight. with shadows split into the part
 *        without the shadowed light (rest) and what that light adds (add)
 */
__always_inline void flat_light(const frame_t &frame, const size_t triangle, const vec3f_t normal, const vec3f_t base, vec3f_t *rest, vec3f_t *add) {
    if (is_unlit(frame, triangle)) {
        *rest = base;
        *add = {0.0f, 0.0f, 0.0f};
        return;
    }
    vec3f_t lit, shine, shadow_lit, shadow_shine;
    light_terms_scalar(frame.lights, normal, &lit, &shine, &shadow_lit, &shadow_shine);
    *rest = {base.x * lit.x + shine.x, base.y * lit.y + shine.y, base.z * lit.z + shine.z};
    *add = {base.x * shadow_lit.x + shadow_shine.x, base.y * shadow_lit.y + shadow_shine.y, base.z * shadow_lit.z + shadow_shine.z};
}

template <bool Shadow>
struct flat_policy_t {
    static constexpr int N = Shadow ? 3 : 0;
    static constexpr float VISIBLE_FIRST = Shadow ? 1.6f : 2.2f;
    static constexpr int UV = 0;
    texture_filter_t texture_filter() const { return FILTER_NEAREST; }

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        if constexpr (Shadow) load_shadow(frame, vertex, out);
    }
    template <size_t M>
    __always_inline void turn(const frame_t &frame, const size_t triangle, const float facing, float (&var)[3][M]) const {
        if constexpr (Shadow) lift_shadows(frame, triangle, facing, var, 0);
    }

    __always_inline auto shader(const frame_t &frame, const size_t triangle, const float facing) const {
        const vec3f_t normal = seen_normal(frame, triangle, facing);
        if constexpr (Shadow) {
            vec3f_t rest, add;
            flat_light(frame, triangle, normal, frame.mesh->face_colors[triangle], &rest, &add);
            return flat_shadow_shader_t{&frame.shadow, {_mm256_set1_ps(normal.x), _mm256_set1_ps(normal.y), _mm256_set1_ps(normal.z)},
                                        _mm256_set1_ps(rest.x), _mm256_set1_ps(rest.y), _mm256_set1_ps(rest.z),
                                        _mm256_set1_ps(add.x), _mm256_set1_ps(add.y), _mm256_set1_ps(add.z)};
        } else {
            const vec3f_t base = frame.mesh->face_colors[triangle];
            const color_t color = rgb_to_color(is_unlit(frame, triangle) ? base : shade_scalar(frame.lights, normal, base));
            return flat_shader_t{_mm256_set1_epi32(static_cast<int>(color))};
        }
    }
};

template <bool VertexColor, bool Shadow>
struct smooth_policy_t {
    using shader_t = phong_shader_t<VertexColor, Shadow>;
    static constexpr int N = shader_t::VARYINGS;
    static constexpr float VISIBLE_FIRST = 1.6f;
    static constexpr int UV = 0;
    texture_filter_t texture_filter() const { return FILTER_NEAREST; }
    shader_t phong;
    const shader_t *unlit; // the same with the light of frame_t::unlit

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        load_normal(frame, vertex, out);
        if constexpr (VertexColor) {
            const vec3f_t c = frame.mesh->colors[vertex];
            out[3] = c.x;
            out[4] = c.y;
            out[5] = c.z;
        }
        if constexpr (Shadow) load_shadow(frame, vertex, out + shader_t::SHADOW);
    }

    template <size_t M>
    __always_inline void turn(const frame_t &frame, size_t, const float facing, float (&var)[3][M]) const {
        turn_directions(facing, var, 0);
        if constexpr (Shadow) turn_shadows(frame, facing, var, shader_t::SHADOW);
    }

    __always_inline const shader_t &shader(const frame_t &frame, const size_t triangle, float) const { return is_unlit(frame, triangle) ? *unlit : phong; }
};

/**
 * @brief calls draw(policy) with the policy above for the mesh of a frame
 */
template <bool VertexColor, bool Shadow, typename Draw>
void with_smooth_policy(const frame_t &frame, const light8_t &light, const Draw &draw) {
    using policy_t = smooth_policy_t<VertexColor, Shadow>;
    const vec3f_t base = frame.mesh->uniform_rgb;
    const typename policy_t::shader_t unlit(frame.unlit ? *frame.unlit : light, base, &frame.shadow);
    draw(policy_t{{light, base, &frame.shadow}, &unlit});
}

/**
 * @brief texture times color, lit once per triangle like flat_policy_t
 */
template <bool VertexColor, bool Shadow>
struct textured_flat_policy_t {
    using shader_t = textured_shader_t<false, VertexColor, Shadow>;
    static constexpr int N = shader_t::VARYINGS;
    static constexpr float VISIBLE_FIRST = 1.2f;
    static constexpr int UV = 0;
    texture_filter_t filter;
    texture_filter_t texture_filter() const { return filter; }
    __m256 base_r, base_g, base_b; // uniform color / 255

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        const vec2f_t uv = frame.mesh->uvs[vertex];
        out[0] = uv.x;
        out[1] = uv.y;
        if constexpr (VertexColor) {
            const vec3f_t c = frame.mesh->colors[vertex];
            out[2] = c.x;
            out[3] = c.y;
            out[4] = c.z;
        }
        if constexpr (Shadow) load_shadow(frame, vertex, out + shader_t::SHADOW);
    }

    template <size_t M>
    __always_inline void turn(const frame_t &frame, const size_t triangle, const float facing, float (&var)[3][M]) const {
        if constexpr (Shadow) lift_shadows(frame, triangle, facing, var, shader_t::SHADOW);
    }

    __always_inline shader_t shader(const frame_t &frame, const size_t triangle, const float facing) const {
        const vec3f_t normal = seen_normal(frame, triangle, facing);
        vec3f_t lit, shine, shadow_lit, shadow_shine;
        light_terms_scalar(frame.lights, normal, &lit, &shine, Shadow ? &shadow_lit : nullptr, Shadow ? &shadow_shine : nullptr);
        if (is_unlit(frame, triangle)) {
            lit = {1.0f, 1.0f, 1.0f};
            shine = shadow_lit = shadow_shine = {0.0f, 0.0f, 0.0f};
        }

        shader_t s;
        s.texture = &frame.mesh->textures[frame.mesh->triangle_textures[triangle]];
        s.cutout = s.texture->alpha_cutoff > 0.0f;
        s.cutoff = _mm256_set1_ps(s.texture->alpha_cutoff * 255.0f);
        s.light = nullptr;
        s.lit[0] = _mm256_set1_ps(lit.x);
        s.lit[1] = _mm256_set1_ps(lit.y);
        s.lit[2] = _mm256_set1_ps(lit.z);
        s.shine[0] = _mm256_set1_ps(shine.x);
        s.shine[1] = _mm256_set1_ps(shine.y);
        s.shine[2] = _mm256_set1_ps(shine.z);
        if constexpr (Shadow) {
            s.shadow_lit[0] = _mm256_set1_ps(shadow_lit.x);
            s.shadow_lit[1] = _mm256_set1_ps(shadow_lit.y);
            s.shadow_lit[2] = _mm256_set1_ps(shadow_lit.z);
            s.shadow_shine[0] = _mm256_set1_ps(shadow_shine.x);
            s.shadow_shine[1] = _mm256_set1_ps(shadow_shine.y);
            s.shadow_shine[2] = _mm256_set1_ps(shadow_shine.z);
            s.face[0] = _mm256_set1_ps(normal.x);
            s.face[1] = _mm256_set1_ps(normal.y);
            s.face[2] = _mm256_set1_ps(normal.z);
        }
        s.base_r = base_r;
        s.base_g = base_g;
        s.base_b = base_b;
        s.shadow = &frame.shadow;
        s.filter = filter;
        return s;
    }
};

/**
 * @brief the varyings of the shaders that light textured meshes per pixel: the normal, the tangent with NormalMap, u v
 *        when Textured, rgb when VertexColor and the shadow map coordinates when Shadow. Shader says where they go
 */
template <typename Shader, bool Textured, bool NormalMap, bool VertexColor, bool Shadow>
__always_inline void load_lit_varyings(const frame_t &frame, const uint32_t vertex, float *out) {
    load_normal(frame, vertex, out);
    if constexpr (NormalMap) {
        const vec3f_t t = frame.scratch->tangents[vertex];
        out[Shader::TANGENT] = t.x;
        out[Shader::TANGENT + 1] = t.y;
        out[Shader::TANGENT + 2] = t.z;
    }
    if constexpr (Textured) {
        const vec2f_t uv = frame.mesh->uvs[vertex];
        out[Shader::UV] = uv.x;
        out[Shader::UV + 1] = uv.y;
    }
    if constexpr (VertexColor) {
        const vec3f_t c = frame.mesh->colors[vertex];
        out[Shader::COLOR] = c.x;
        out[Shader::COLOR + 1] = c.y;
        out[Shader::COLOR + 2] = c.z;
    }
    if constexpr (Shadow) load_shadow(frame, vertex, out + Shader::SHADOW);
}

/**
 * @brief turns them to the side that is seen
 */
template <typename Shader, bool NormalMap, bool Shadow, size_t M>
__always_inline void turn_lit_varyings(const frame_t &frame, const float facing, float (&var)[3][M]) {
    turn_directions(facing, var, 0);
    if constexpr (NormalMap) turn_directions(facing, var, Shader::TANGENT);
    if constexpr (Shadow) turn_shadows(frame, facing, var, Shader::SHADOW);
}

/**
 * @return the handedness of the tangents of a triangle on the screen, times its facing. its corners all have the same one,
 *         mesh_build() doesn't share vertices across it
 */
__always_inline float bitangent_sign(const frame_t &frame, const size_t triangle, const float facing) {
    const float sign = frame.mesh->tangents[frame.mesh->indexes[triangle * 3]].w * facing;
    return frame.mirrored ? -sign : sign;
}

/**
 * @brief texture times color, lit per pixel like smooth_policy_t
 */
template <bool VertexColor, bool Shadow, bool NormalMap = false>
struct textured_smooth_policy_t {
    using shader_t = textured_shader_t<true, VertexColor, Shadow, NormalMap>;
    static constexpr int N = shader_t::VARYINGS;
    static constexpr float VISIBLE_FIRST = 1.2f;
    static constexpr int UV = shader_t::UV;
    texture_filter_t filter;
    texture_filter_t texture_filter() const { return filter; }
    __m256 base_r, base_g, base_b;
    const light8_t *light;

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        load_lit_varyings<shader_t, true, NormalMap, VertexColor, Shadow>(frame, vertex, out);
    }

    template <size_t M>
    __always_inline void turn(const frame_t &frame, size_t, const float facing, float (&var)[3][M]) const {
        turn_lit_varyings<shader_t, NormalMap, Shadow>(frame, facing, var);
    }

    __always_inline shader_t shader(const frame_t &frame, const size_t triangle, [[maybe_unused]] const float facing) const {
        shader_t s;
        s.texture = &frame.mesh->textures[frame.mesh->triangle_textures[triangle]];
        s.cutout = s.texture->alpha_cutoff > 0.0f;
        s.cutoff = _mm256_set1_ps(s.texture->alpha_cutoff * 255.0f);
        s.normal_map = nullptr;
        s.bitangent_sign = _mm256_setzero_ps();
        if constexpr (NormalMap) {
            s.normal_map = &frame.mesh->textures[frame.mesh->triangle_normal_maps[triangle]];
            s.bitangent_sign = _mm256_set1_ps(bitangent_sign(frame, triangle, facing));
        }
        s.light = is_unlit(frame, triangle) ? frame.unlit : light;
        for (int i = 0; i < 3; ++i) s.lit[i] = s.shine[i] = s.shadow_lit[i] = s.shadow_shine[i] = s.face[i] = _mm256_setzero_ps();
        s.base_r = base_r;
        s.base_g = base_g;
        s.base_b = base_b;
        s.shadow = &frame.shadow;
        s.filter = filter;
        return s;
    }
};

/**
 * @brief physically based shading, see pbr.hpp
 */
template <bool Textured, bool NormalMap, bool VertexColor, bool Shadow>
struct pbr_policy_t {
    using shader_t = pbr_shader_t<Textured, NormalMap, VertexColor, Shadow>;
    static constexpr int N = shader_t::VARYINGS;
    static constexpr float VISIBLE_FIRST = 1.2f;
    static constexpr int UV = Textured ? shader_t::UV : 0;
    using collector_t = pbr_collector_t<typename shader_t::layout_t>;
    const pbr_frame_t *pbr;
    const pbr_surface_t *surfaces; // those of the mesh
    const uint32_t *triangle_surfaces; // null = all triangles have the first one
    collector_t *collector = nullptr;  // see with_collector()

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        load_lit_varyings<shader_t, Textured, NormalMap, VertexColor, Shadow>(frame, vertex, out);
    }

    template <size_t M>
    __always_inline void turn(const frame_t &frame, size_t, const float facing, float (&var)[3][M]) const {
        turn_lit_varyings<shader_t, NormalMap, Shadow>(frame, facing, var);
    }

    texture_filter_t texture_filter() const { return pbr->filter; }

    __always_inline shader_t shader(const frame_t &frame, const size_t triangle, [[maybe_unused]] const float facing) const {
        shader_t s;
        s.frame = pbr;
        s.collector = collector;
        s.material = {triangle_surfaces ? &surfaces[triangle_surfaces[triangle]] : surfaces, nullptr, nullptr};
        s.bitangent_sign = 0.0f;
        s.cutout = false;
        s.cutoff = _mm256_setzero_ps();
        if constexpr (Textured) {
            // textures[0] is plain white, there is nothing to look up
            const uint32_t index = frame.mesh->triangle_textures[triangle];
            if (index != 0) {
                const texture_t &texture = frame.mesh->textures[index];
                s.material.texture = &texture;
                s.cutout = texture.alpha_cutoff > 0.0f;
                s.cutoff = _mm256_set1_ps(texture.alpha_cutoff * 255.0f);
            }
        }
        if constexpr (NormalMap) {
            s.material.normal_map = &frame.mesh->textures[frame.mesh->triangle_normal_maps[triangle]];
            s.bitangent_sign = bitangent_sign(frame, triangle, facing);
        }
        return s;
    }
};

/**
 * @brief a policy with static constexpr float VISIBLE_FIRST has colors that take longer than finding out who is seen: where the
 *        triangles of a tile cover it more than that many times, it gets drawn in two steps, see draw_tile_visible_first(). UV says
 *        where the texture coordinates are among its varyings and texture_filter() how to read the textures, both only for meshes
 *        with cutouts
 */
template <typename Policy, typename = void>
struct policy_visible_first {
    static constexpr bool value = false;
};

template <typename Policy>
struct policy_visible_first<Policy, std::void_t<decltype(Policy::VISIBLE_FIRST)>> {
    static constexpr bool value = true;
};

/**
 * @brief a policy with static constexpr float NEAR_TO_FAR draws nothing but the depth, which comes out the same in any order: where
 *        the triangles of a tile cover it more than that many times, the nearest come first, see draw_depth_near_to_far()
 */
template <typename Policy, typename = void>
struct policy_near_to_far {
    static constexpr bool value = false;
};

template <typename Policy>
struct policy_near_to_far<Policy, std::void_t<decltype(Policy::NEAR_TO_FAR)>> {
    static constexpr bool value = true;
};

/**
 * @brief how many times the triangles of a tile have to cover it before it pays to look which of them are the nearest, 0 = never
 */
template <typename Policy>
constexpr float layers_from() {
    if constexpr (policy_visible_first<Policy>::value) return Policy::VISIBLE_FIRST;
    if constexpr (policy_near_to_far<Policy>::value) return Policy::NEAR_TO_FAR;
    return 0.0f;
}

/**
 * @param area how much the triangles of a tile cover together, in pixels
 * @param pixels of the tile
 * @param count of the triangles
 * @return above 0 when it pays to look which of them are the nearest. another order than that of the mesh costs something for every
 *         pixel, and for every triangle about what a quarter of a pixel does
 */
template <typename Policy>
__always_inline float saved_pixels(const float area, const float pixels, const float count) {
    return area - layers_from<Policy>() * pixels - 0.25f * count;
}

template <typename Policy, typename = void>
struct policy_collects {
    static constexpr bool value = false;
};

template <typename Policy>
struct policy_collects<Policy, std::void_t<typename Policy::collector_t>> {
    static constexpr bool value = true;
};

/**
 * @brief calls draw(policy), where a policy whose shader collects pixels has got something to collect them in. afterwards all
 *        of them are drawn
 */
template <typename Policy, typename Draw>
__always_inline void with_collector(const frame_t &frame, const Policy &policy, const Draw &draw) {
    if constexpr (policy_collects<Policy>::value) {
        typename Policy::collector_t collector(*policy.pbr, frame.target);
        Policy collecting = policy;
        collecting.collector = &collector;
        draw(collecting);
        collector.flush();
    } else {
        draw(policy);
    }
}

/**
 * @brief only the depth, for shadow maps
 */
struct depth_only_shader_t {
    static constexpr bool DEPTH_ONLY = true;

    __always_inline __m256i shade(const __m256 *) const { return _mm256_setzero_si256(); }
};

struct depth_policy_t {
    static constexpr int N = 0;
    static constexpr float NEAR_TO_FAR = 1.2f;

    __always_inline void load(const frame_t &, uint32_t, float *) const {}
    template <size_t M>
    __always_inline void turn(const frame_t &, size_t, float, float (&)[3][M]) const {}
    __always_inline depth_only_shader_t shader(const frame_t &, size_t, float) const { return {}; }
};

/**
 * @brief only the depth, for shadow maps of a mesh with cutout textures: the holes in them let the light through
 */
struct depth_cutout_shader_t {
    static constexpr bool DEPTH_ONLY = true;
    static constexpr bool CUTOUT = true;
    static constexpr int VARYINGS = 2; // u v
    static constexpr int DERIVATIVE_FIRST = 0;
    static constexpr int DERIVATIVES = 2;

    const texture_t *texture;
    bool cutout;
    __m256 cutoff;

    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*texture, var[0], var[1], ddx, ddy, FILTER_TRILINEAR, cutoff);
    }
    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*texture, var[0], var[1], ddx, ddy, FILTER_TRILINEAR, cutoff);
    }
    __always_inline __m256i shade(const __m256 *, const __m256 *, const __m256 *) const { return _mm256_setzero_si256(); }
};

struct depth_cutout_policy_t {
    static constexpr int N = depth_cutout_shader_t::VARYINGS;
    static constexpr float NEAR_TO_FAR = 1.2f;

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        const vec2f_t uv = frame.mesh->uvs[vertex];
        out[0] = uv.x;
        out[1] = uv.y;
    }
    template <size_t M>
    __always_inline void turn(const frame_t &, size_t, float, float (&)[3][M]) const {}
    __always_inline depth_cutout_shader_t shader(const frame_t &frame, const size_t triangle, float) const {
        const texture_t &texture = frame.mesh->textures[frame.mesh->triangle_textures[triangle]];
        return {&texture, texture.alpha_cutoff > 0.0f, _mm256_set1_ps(texture.alpha_cutoff * 255.0f)};
    }
};

struct normals_policy_t {
    static constexpr int N = normal_shader_t::VARYINGS;
    normal_shader_t normal_shader;

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const { load_normal(frame, vertex, out); }

    template <size_t M>
    __always_inline void turn(const frame_t &, size_t, const float facing, float (&var)[3][M]) const {
        turn_directions(facing, var, 0);
    }

    __always_inline const normal_shader_t &shader(const frame_t &, size_t, float) const { return normal_shader; }
};

/**
 * @brief the normals of a mesh with cutout textures: their holes stay holes
 */
struct normal_cutout_shader_t {
    static constexpr bool CUTOUT = true;
    static constexpr int VARYINGS = 5; // normal xyz, u v
    static constexpr int DERIVATIVE_FIRST = 3;
    static constexpr int DERIVATIVES = 2;

    const texture_t *texture;
    bool cutout;
    __m256 cutoff;
    texture_filter_t filter;

    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*texture, var[3], var[4], ddx, ddy, filter, cutoff);
    }
    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*texture, var[3], var[4], ddx, ddy, filter, cutoff);
    }
    __always_inline __m256i shade(const __m256 *var, const __m256 *, const __m256 *) const { return normal_shader_t{}.shade(var); }
};

struct normals_cutout_policy_t {
    static constexpr int N = normal_cutout_shader_t::VARYINGS;
    texture_filter_t filter;

    __always_inline void load(const frame_t &frame, const uint32_t vertex, float *out) const {
        load_normal(frame, vertex, out);
        const vec2f_t uv = frame.mesh->uvs[vertex];
        out[3] = uv.x;
        out[4] = uv.y;
    }

    template <size_t M>
    __always_inline void turn(const frame_t &, size_t, const float facing, float (&var)[3][M]) const {
        turn_directions(facing, var, 0);
    }

    __always_inline normal_cutout_shader_t shader(const frame_t &frame, const size_t triangle, float) const {
        const texture_t &texture = frame.mesh->textures[frame.mesh->triangle_textures[triangle]];
        return {&texture, texture.alpha_cutoff > 0.0f, _mm256_set1_ps(texture.alpha_cutoff * 255.0f), filter};
    }
};

/**
 * @brief a shader that only draws where its triangle can be seen, the second step of draw_tile_visible_first()
 */
template <typename Shader>
struct owned_shader_t : Shader {
    static constexpr bool OWNED = true;
    static constexpr bool CUTOUT = false; // nobody can be seen in its holes

    const tile_owners_t *owners;
    __m256i number;

    __always_inline __m256i owned(const int32_t x, const int32_t y, const int s) const { return _mm256_cmpeq_epi32(owners->load(x, y, s), number); }
};

template <int N>
struct clip_vertex_t {
    vec4f_t pos;
    float var[N > 0 ? N : 1];
};

/**
 * @brief sutherland hodgman, keeps the part of the polygon on the visible side of plane
 * @return vertex count of out
 */
template <int N>
int clip_polygon(const clip_vertex_t<N> *in, const int count, clip_vertex_t<N> *out, const uint16_t plane) {
    int out_count = 0;

    for (int i = 0; i < count; ++i) {
        const clip_vertex_t<N> &a = in[i];
        const clip_vertex_t<N> &b = in[i + 1 == count ? 0 : i + 1];
        const float da = plane_distance(plane, a.pos);
        const float db = plane_distance(plane, b.pos);
        const bool a_inside = da >= 0.0f;
        const bool b_inside = db >= 0.0f;

        if (a_inside) out[out_count++] = a;
        if (a_inside == b_inside) continue;

        // always go from the inside vertex to the outside one, so a neighbour sharing this edge gets the exact same point
        const clip_vertex_t<N> &inside = a_inside ? a : b;
        const clip_vertex_t<N> &outside = a_inside ? b : a;
        const float d_inside = a_inside ? da : db;
        const float d_outside = a_inside ? db : da;
        const float t = d_inside / (d_inside - d_outside);

        clip_vertex_t<N> &v = out[out_count++];
        v.pos = {
            inside.pos.x + (outside.pos.x - inside.pos.x) * t,
            inside.pos.y + (outside.pos.y - inside.pos.y) * t,
            inside.pos.z + (outside.pos.z - inside.pos.z) * t,
            inside.pos.w + (outside.pos.w - inside.pos.w) * t
        };
        for (int k = 0; k < N; ++k) v.var[k] = inside.var[k] + (outside.var[k] - inside.var[k]) * t;
    }

    return out_count;
}

template <int N>
__always_inline void set_raster_vertex(raster_triangle_t<N> &tri, const int k, const vec4f_t screen) {
    tri.x[k] = screen.x;
    tri.y[k] = screen.y;
    tri.z[k] = screen.z;
    tri.inv_w[k] = screen.w;
}

/**
 * @brief grows rect so it also covers add
 */
__always_inline void grow_rect(pixel_rect_t &rect, const pixel_rect_t &add) {
    rect.min_x = std::min(rect.min_x, add.min_x);
    rect.min_y = std::min(rect.min_y, add.min_y);
    rect.max_x = std::max(rect.max_x, add.max_x);
    rect.max_y = std::max(rect.max_y, add.max_y);
}

constexpr pixel_rect_t EMPTY_RECT = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};

/**
 * @return how many there are in a rect that isn't empty
 */
__always_inline float pixels_of(const pixel_rect_t &rect) {
    return static_cast<float>((rect.max_x - rect.min_x + 1) * (rect.max_y - rect.min_y + 1));
}

/**
 * @brief fills a screen space triangle
 * @param rect the pixels only this thread draws to
 * @param bounds the ones in there that the triangle can cover
 * @param area from triangle_area_exact()
 * @param load_varyings called with float (&)[3][N] to fill those of all corners, when there are any
 */
template <int N, typename LoadVaryings, typename Shader>
__always_inline void fill_triangle(const frame_t &frame, const pixel_rect_t &rect, const pixel_rect_t &bounds, const double area, const vec4f_t s0,
                                   const vec4f_t s1, const vec4f_t s2, const LoadVaryings &load_varyings, const Shader &shader) {
    raster_triangle_t<N> tri;
    set_raster_vertex(tri, 0, s0);
    set_raster_vertex(tri, 1, s1);
    set_raster_vertex(tri, 2, s2);
    if constexpr (N > 0) load_varyings(tri.var);

    // the exact area is a multiple of 1/256, rounding it to float keeps it away from 0
    if (frame.samples == 1) {
        openrast::simd::fill_triangle_shaded<1>(frame.target, tri, static_cast<float>(area), bounds, rect, shader);
    } else {
        openrast::simd::fill_triangle_shaded<openrast::simd::MSAA_SAMPLES>(frame.target, tri, static_cast<float>(area), bounds, rect, shader);
    }
}

/**
 * @return -1 when the back side of a triangle is visible: its normals have to be flipped to light the side that faces the camera.
 *         else 1. a multiply instead of a branch, facing is random per triangle and a branch would mispredict half the time
 */
__always_inline float facing_of(const frame_t &frame, const double area) {
    // counter clockwise in NDC is the front, the y flip to screen space makes the front side negative
    return (area > 0.0) != frame.mirrored ? -1.0f : 1.0f;
}

/**
 * @brief area, culling and pixel bounds of a screen space triangle, without drawing it
 * @param area gets what triangle_area_exact() says: twice as much, and negative for one that is wound the other way round
 * @return false when it has no area, gets culled or covers no pixel center inside rect
 */
__always_inline bool visible_bounds(const frame_t &frame, const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2,
                                    const pixel_rect_t &rect, pixel_rect_t *bounds, double *area) {
    *area = openrast::simd::triangle_area_exact(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y);
    if (!(std::fabs(*area) > 0.0)) return false; // degenerate, or nan from a broken vertex
    if (is_hidden(frame, triangle, (*area > 0.0) != frame.mirrored)) return false;
    return openrast::simd::triangle_pixel_bounds(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y, rect, bounds, frame.sample_reach);
}

/**
 * @brief fills a screen space triangle that is known to be visible
 * @param bounds, area from visible_bounds()
 * @param var_source called as var_source(k, float *out) to load the varyings of corner k
 */
template <typename Policy, typename VarSource>
__always_inline void shade_and_fill(const frame_t &frame, const Policy &policy, const pixel_rect_t &rect, const size_t triangle, const pixel_rect_t &bounds,
                                    const double area, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const VarSource &var_source) {
    const float facing = facing_of(frame, area);
    const auto load_varyings = [&](auto &var) {
        for (int k = 0; k < 3; ++k) var_source(k, var[k]);
        policy.turn(frame, triangle, facing, var);
    };
    fill_triangle<Policy::N>(frame, rect, bounds, area, s0, s1, s2, load_varyings, policy.shader(frame, triangle, facing));
}

/**
 * @brief fills a screen space triangle if it is visible
 * @param drawn when not null, grows to cover the pixels the triangle could have drawn
 */
template <typename Policy, typename VarSource>
__always_inline void shade_and_fill(const frame_t &frame, const Policy &policy, const pixel_rect_t &rect, const size_t triangle,
                                    const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const VarSource &var_source, pixel_rect_t *drawn) {
    pixel_rect_t bounds;
    double area;
    if (!visible_bounds(frame, triangle, s0, s1, s2, rect, &bounds, &area)) return;
    if (drawn) grow_rect(*drawn, bounds);
    shade_and_fill(frame, policy, rect, triangle, bounds, area, s0, s1, s2, var_source);
}

/**
 * @brief draws a mesh triangle that needed no clipping, its corners are in scratch->screen
 */
template <typename Policy>
__always_inline void draw_mesh_triangle(const frame_t &frame, const Policy &policy, const pixel_rect_t &rect, const vec4f_t *screen,
                                        const size_t triangle, const uint32_t *corner, pixel_rect_t *drawn = nullptr) {
    shade_and_fill(frame, policy, rect, triangle, screen[corner[0]], screen[corner[1]], screen[corner[2]],
                   [&](const int c, float *out) { policy.load(frame, corner[c], out); }, drawn);
}

/**
 * @brief draws one triangle of a clipped polygon, var are the varyings of its corners before the policy turns them
 */
template <typename Policy>
__always_inline void draw_clipped_triangle(const frame_t &frame, const Policy &policy, const pixel_rect_t &rect, const size_t triangle,
                                           const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const float *const *var,
                                           pixel_rect_t *drawn = nullptr) {
    shade_and_fill(frame, policy, rect, triangle, s0, s1, s2,
                   [&](const int c, float *out) { std::copy_n(var[c], Policy::N, out); }, drawn);
}

/**
 * @brief clips a triangle against the planes, projects the polygon and fans it out into sink.clipped_triangle()
 */
template <typename Policy, typename Sink>
__attribute__((noinline, cold)) void clip_triangle(const frame_t &frame, const Policy &policy, const size_t triangle, const uint32_t *corner,
                   const uint16_t planes, Sink &sink) {
    constexpr int N = Policy::N;
    clip_vertex_t<N> buffers[2][MAX_CLIPPED_VERTEXES];
    int count = 3;

    for (int k = 0; k < 3; ++k) {
        // recomputed instead of stored for every vertex, few triangles need clipping. same math, same result
        const vec3f_t p = frame.mesh->positions[corner[k]];
        buffers[0][k].pos = mat4f_mul_vec4f(&frame.mvp, {p.x, p.y, p.z, 1.0f});
        policy.load(frame, corner[k], buffers[0][k].var);
    }

    int current = 0;
    for (const uint16_t plane : CLIP_PLANES) {
        if (!(planes & plane)) continue;
        count = clip_polygon<N>(buffers[current], count, buffers[current ^ 1], plane);
        current ^= 1;
        if (count < 3) return;
    }

    const clip_vertex_t<N> *poly = buffers[current];
    vec4f_t screen[MAX_CLIPPED_VERTEXES];
    for (int k = 0; k < count; ++k) screen[k] = project_to_screen(poly[k].pos, frame.half_width, frame.half_height);

    // the clipped polygon is convex, fan it out from its first corner
    for (int k = 1; k + 1 < count; ++k) {
        const float *var[3] = {poly[0].var, poly[k].var, poly[k + 1].var};
        sink.clipped_triangle(triangle, screen[0], screen[k], screen[k + 1], var);
    }
}

/**
 * @brief what is known of 8 mesh triangles that need no clipping
 */
struct seen8_t {
    uint32_t seen;    // a bit for each that can be seen, nothing else is known of the others
    uint32_t rounded; // a bit for each whose area isn't quite right
    __m256 area;      // see triangle_areas()
    openrast::simd::bounds8_t bounds;
};

/**
 * @param corner_of called with the number of a triangle from 0 to 7, returns where its 3 vertexes are
 */
template <typename CornerOf>
__always_inline openrast::simd::triangles8_t load_triangles8(const vec4f_t *screen, const CornerOf &corner_of) {
    const auto corners = [&](const int k) {
        return openrast::simd::load_corners8([&](const int lane) { return &screen[corner_of(lane)[k]]; });
    };
    return {corners(0), corners(1), corners(2)};
}

/**
 * @brief draws those of 8 mesh triangles that can be seen
 * @param triangle_of called with a lane, returns which one of the mesh it is
 * @param drawn when not null, grows to cover the pixels the triangles could have drawn
 */
template <typename Policy, typename Triangle>
__always_inline void draw_mesh_triangles(const frame_t &frame, const Policy &policy, const pixel_rect_t &rect, const vec4f_t *screen, const seen8_t &eight,
                                         const Triangle &triangle_of, pixel_rect_t *drawn = nullptr) {
    alignas(32) int32_t min_x[8], min_y[8], max_x[8], max_y[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(min_x), eight.bounds.min_x);
    _mm256_store_si256(reinterpret_cast<__m256i *>(min_y), eight.bounds.min_y);
    _mm256_store_si256(reinterpret_cast<__m256i *>(max_x), eight.bounds.max_x);
    _mm256_store_si256(reinterpret_cast<__m256i *>(max_y), eight.bounds.max_y);
    alignas(32) float area[8];
    _mm256_store_ps(area, eight.area);
    for (uint32_t left = eight.seen; left != 0; left &= left - 1) {
        const size_t i = static_cast<size_t>(__builtin_ctz(left));
        const size_t triangle = triangle_of(i);
        const uint32_t *corner = &frame.indexes[triangle * 3];
        const vec4f_t s0 = screen[corner[0]], s1 = screen[corner[1]], s2 = screen[corner[2]];
        const pixel_rect_t bounds = {min_x[i], min_y[i], max_x[i], max_y[i]};
        if (drawn) grow_rect(*drawn, bounds);
        // the same one as everywhere else, to the last bit
        const double exact = __builtin_expect(eight.rounded >> i & 1, 0) ? openrast::simd::triangle_area_exact(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y)
                                                                         : static_cast<double>(area[i]);
        shade_and_fill(frame, policy, rect, triangle, bounds, exact, s0, s1, s2, [&](const int c, float *out) { policy.load(frame, corner[c], out); });
    }
}

/**
 * @brief says which of 8 triangles can be seen
 */
struct look8_t {
    const frame_t &frame;
    const vec4f_t *screen;
    pixel_rect_t rect;
    // the bits of the sides that hide a triangle whose area is above 0, and one below 0
    __m128i hidden_above, hidden_below;
    uint32_t common_above, common_below; // 0xFF when that hides all, for a mesh whose triangles are all alike

    look8_t(const frame_t &f, const pixel_rect_t &r) : frame(f), screen(f.scratch->screen.data()), rect(r) {
        // see is_hidden(), above 0 is the back unless the mesh is mirrored
        const uint8_t above = f.hidden[!f.mirrored], below = f.hidden[f.mirrored];
        hidden_above = _mm_set1_epi8(static_cast<char>(above));
        hidden_below = _mm_set1_epi8(static_cast<char>(below));
        common_above = f.common_sides & above ? 0xFF : 0;
        common_below = f.common_sides & below ? 0xFF : 0;
    }

    /**
     * @param corner the vertexes of the first one, those of the others follow
     * @return false when one of them has to be clipped, or has a broken vertex. then nothing is known about any of them
     */
    __always_inline bool operator()(const size_t triangle, const uint32_t *corner, seen8_t *out) const {
        const openrast::simd::triangles8_t t = load_triangles8(screen, [corner](const int lane) { return corner + 3 * lane; });

        // transform_vertices() puts a vertex behind the near plane at infinity, and one beyond the guard band at minus infinity
        const __m256 infinity = _mm256_set1_ps(INFINITY);
        const __m256 sum = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_add_ps(_mm256_add_ps(t.a.x, t.b.x), t.c.x));
        const uint32_t finite = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(sum, infinity, _CMP_LT_OQ)));
        if (__builtin_expect(finite != 0xFF, 0)) {
            // nothing is left of a triangle that is behind the near plane as a whole. min takes the other one for nan, the sum doesn't
            const __m256 nearest = _mm256_min_ps(_mm256_min_ps(t.a.x, t.b.x), t.c.x);
            const __m256 behind = _mm256_and_ps(_mm256_cmp_ps(nearest, infinity, _CMP_EQ_OQ), _mm256_cmp_ps(sum, infinity, _CMP_EQ_OQ));
            if ((finite | static_cast<uint32_t>(_mm256_movemask_ps(behind))) != 0xFF) return false;
        }

        out->area = openrast::simd::triangle_areas(t, &out->rounded);
        const __m256 zero = _mm256_setzero_ps();
        const uint32_t above = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(out->area, zero, _CMP_GT_OQ)));
        const uint32_t below = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(out->area, zero, _CMP_LT_OQ)));
        uint32_t hides_above = common_above, hides_below = common_below;
        if (frame.sides) {
            const __m128i sides = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(frame.sides + triangle)), none = _mm_setzero_si128();
            hides_above = ~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(sides, hidden_above), none)));
            hides_below = ~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(sides, hidden_below), none)));
        }
        out->seen = finite & ((above & ~hides_above) | (below & ~hides_below));
        if (out->seen == 0) return true;

        uint32_t empty;
        out->bounds = openrast::simd::pixel_bounds8(t, rect, frame.sample_reach, &empty);
        out->seen &= ~empty;
        return true;
    }
};

/**
 * @brief rejects and clips the triangles [first, last) in order and hands every screen space triangle to sink:
 *        sink.mesh_triangle(triangle, corner) when it needed no clipping, else sink.clipped_triangle() for
 *        every triangle the clipped polygon gets split into
 */
template <typename Policy, typename Sink>
void walk_one_by_one(const frame_t &frame, const Policy &policy, const size_t first, const size_t last, Sink &sink) {
    const uint32_t *indexes = frame.indexes;
    const uint16_t *outcodes = frame.scratch->outcodes.data();

    for (size_t t = first; t < last; ++t) {
        const uint32_t *corner = &indexes[t * 3];
        const uint16_t o0 = outcodes[corner[0]];
        const uint16_t o1 = outcodes[corner[1]];
        const uint16_t o2 = outcodes[corner[2]];

        if (o0 & o1 & o2 & REJECT_MASK) continue;

        const uint16_t any = o0 | o1 | o2;
        if (any & CLIP_MASK) {
            clip_triangle(frame, policy, t, corner, any & CLIP_MASK, sink);
            continue;
        }

        sink.mesh_triangle(t, corner);
    }
}

/**
 * @brief walk_one_by_one(), but it looks at 8 triangles at a time: sink.mesh_triangles(triangle, corner, seen8_t) gets those that
 *        can be seen, and only what has to be clipped or is left over at the end goes one by one
 */
template <typename Policy, typename Sink>
void walk_triangles(const frame_t &frame, const Policy &policy, const size_t first, const size_t last, Sink &sink) {
    size_t t = first;
    // a triangle beyond the far plane is gone as a whole or not at all, and only the outcodes know that
    if (!(frame.scratch->all_outcodes & OUT_FAR)) {
        const look8_t look(frame, sink.screen_rect());
        for (; t + 8 <= last; t += 8) {
            const uint32_t *corner = &frame.indexes[t * 3];
            seen8_t eight;
            if (__builtin_expect(look(t, corner, &eight), 1)) {
                if (eight.seen) sink.mesh_triangles(t, corner, eight);
            } else {
                walk_one_by_one(frame, policy, t, t + 8, sink);
            }
        }
    }
    walk_one_by_one(frame, policy, t, last, sink);
}

/**
 * @brief draws every triangle right away, the single threaded path without msaa
 */
template <typename Policy>
struct direct_sink_t {
    const frame_t &frame;
    const Policy &policy;
    pixel_rect_t rect;
    const vec4f_t *screen; // scratch->screen, cached because the pixel stores could alias it

    const pixel_rect_t &screen_rect() const { return rect; }

    __always_inline void mesh_triangle(const size_t triangle, const uint32_t *corner) {
        draw_mesh_triangle(frame, policy, rect, screen, triangle, corner);
    }

    __always_inline void mesh_triangles(const size_t first, const uint32_t *, const seen8_t &eight) {
        draw_mesh_triangles(frame, policy, rect, screen, eight, [first](const size_t lane) { return first + lane; });
    }

    __always_inline void clipped_triangle(const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const float *const *var) {
        draw_clipped_triangle(frame, policy, rect, triangle, s0, s1, s2, var);
    }
};

// ---- multi threaded path: bin the triangles into screen tiles, then every thread draws whole tiles ----

// tiles are this big when the screen still gets enough of them, else half as big. small tiles balance the
// threads better, big ones cost less per triangle (fewer triangles land in more than one tile)
constexpr int32_t TILE_SHIFT_BIG = 6;
static_assert(1 << TILE_SHIFT_BIG == LARGEST_TILE, "the size of the buffers for drawing in two steps");
constexpr size_t MIN_BIG_TILES = 256;

// one thread guesses how many layers of triangles there are in at most this many parts of the picture, see tiles_pay_off()
constexpr size_t MAX_GUESSES = 256;

// most varyings a policy can have, clipped triangles store them in the bins
constexpr int MAX_VARYINGS = 15;

// bin entries are triangle indexes, or with this bit set an index into bin_chunk_t::clipped
constexpr uint32_t CLIPPED_BIT = 1u << 31;

// smallest triangle range one binning job gets, below that the job overhead wins
constexpr size_t MIN_CHUNK_TRIANGLES = 1024;

// chunks per thread, more chunks balance uneven chunks better but every tile has to look at every chunk
constexpr size_t CHUNKS_PER_THREAD = 4;

constexpr size_t VERTEX_BLOCK = 4096;

// at most this many triangles in all tiles together get drawn on the calling thread, see render_mesh()
constexpr size_t INLINE_TILE_ENTRIES = 64;

struct clipped_triangle_t {
    vec4f_t screen[3];
    float var[3][MAX_VARYINGS];
    uint32_t triangle;
};

/**
 * @brief the triangles of a chunk that touch a tile
 */
struct tile_list_t {
    std::vector<uint32_t> entries; // in mesh order
    float area = 0.0f;             // about how many pixels of the tile they cover, all of them together. only for the policies that ask

    void clear() {
        entries.clear();
        area = 0.0f;
    }
};

/**
 * @brief the triangles of one consecutive range of the mesh, sorted into the tiles they touch
 */
struct bin_chunk_t {
    std::vector<tile_list_t> tiles;
    std::vector<uint32_t> used; // the tiles with entries, so a small mesh costs nothing per empty tile
    std::vector<clipped_triangle_t> clipped;

    void reset(const size_t tile_count) {
        if (tiles.size() != tile_count) {
            tiles.resize(tile_count);
            for (tile_list_t &list : tiles) list.clear();
        } else {
            for (const uint32_t tile : used) tiles[tile].clear();
        }
        used.clear();
        clipped.clear();
    }
};

struct tile_grid_t {
    int32_t shift; // tiles are 1 << shift pixels wide and high
    int32_t tiles_x;
    int32_t tiles_y;
    pixel_rect_t screen;

    /**
     * @param threads that draw the tiles. a single one always gets big ones
     */
    static tile_grid_t make(const pixel_rect_t &screen, const unsigned threads) {
        tile_grid_t grid{TILE_SHIFT_BIG, 0, 0, screen};
        grid.resize();
        if (threads > 1 && grid.count() < MIN_BIG_TILES) {
            grid.shift = TILE_SHIFT_BIG - 1;
            grid.resize();
        }
        return grid;
    }

    void resize() {
        tiles_x = ((screen.max_x + 1) + (1 << shift) - 1) >> shift;
        tiles_y = ((screen.max_y + 1) + (1 << shift) - 1) >> shift;
    }

    size_t count() const { return static_cast<size_t>(tiles_x) * static_cast<size_t>(tiles_y); }

    size_t tile_at(const int32_t x, const int32_t y) const { return static_cast<size_t>(y) * static_cast<size_t>(tiles_x) + static_cast<size_t>(x); }

    /**
     * @return the pixels of count tiles side by side
     */
    pixel_rect_t tile_rect(const size_t tile, const uint32_t count = 1) const {
        const int32_t size = 1 << shift;
        const int32_t x = static_cast<int32_t>(tile % static_cast<size_t>(tiles_x)) * size;
        const int32_t y = static_cast<int32_t>(tile / static_cast<size_t>(tiles_x)) * size;
        return {x, y, std::min(x + static_cast<int32_t>(count) * size - 1, screen.max_x), std::min(y + size - 1, screen.max_y)};
    }
};

/**
 * @brief calls add(tile, covered) for a triangle that reaches several tiles, where covered is about how many pixels of the tile it covers
 * @param tiles in x and y, from the first one in the box around the triangle to the last one. it doesn't reach those in the corners of the
 *        box, and a big one covers some completely
 * @param bounds, area from visible_bounds()
 */
template <typename Add>
__always_inline void add_to_tiles(const tile_grid_t &grid, const pixel_rect_t &tiles, const pixel_rect_t &bounds, const double area, const float sample_reach,
                                  const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const Add &add) {
    // of a tile that it covers in part, about as much as of the whole box
    const float width = std::max({s0.x, s1.x, s2.x}) - std::min({s0.x, s1.x, s2.x}), height = std::max({s0.y, s1.y, s2.y}) - std::min({s0.y, s1.y, s2.y});
    const float share = 0.5f * static_cast<float>(std::fabs(area)) / (width * height);
    // it reaches every tile of a box that is only one tile wide or high
    const bool has_corners = tiles.min_x != tiles.max_x && tiles.min_y != tiles.max_y;
    openrast::simd::edge_setup_t edges;
    if (has_corners) {
        const vec4f_t &a = area < 0.0 ? s2 : s1, &b = area < 0.0 ? s1 : s2;
        openrast::simd::setup_edges(_mm_setr_ps(s0.x, a.x, b.x, s0.x), _mm_setr_ps(s0.y, a.y, b.y, s0.y), edges);
    }

    for (int32_t y = tiles.min_y; y <= tiles.max_y; ++y) {
        for (int32_t x = tiles.min_x; x <= tiles.max_x; ++x) {
            const pixel_rect_t part = {std::max(bounds.min_x, x << grid.shift), std::max(bounds.min_y, y << grid.shift),
                                       std::min(bounds.max_x, ((x + 1) << grid.shift) - 1), std::min(bounds.max_y, ((y + 1) << grid.shift) - 1)};
            float covered = share;
            if (has_corners) {
                const openrast::simd::block_cover_t cover = openrast::simd::classify_block(edges, part, sample_reach);
                if (cover == openrast::simd::BLOCK_OUTSIDE) continue;
                if (cover == openrast::simd::BLOCK_INSIDE) covered = 1.0f;
            }
            add(grid.tile_at(x, y), covered * pixels_of(part));
        }
    }
}

/**
 * @brief the tiles in the box around a triangle, in x and y
 * @param bounds clamped to the screen, never negative
 */
__always_inline pixel_rect_t tiles_around(const tile_grid_t &grid, const pixel_rect_t &bounds) {
    return {bounds.min_x >> grid.shift, bounds.min_y >> grid.shift, bounds.max_x >> grid.shift, bounds.max_y >> grid.shift};
}

template <typename Policy>
struct bin_sink_t {
    static_assert(Policy::N <= MAX_VARYINGS, "raise MAX_VARYINGS");
    static constexpr bool AREAS = layers_from<Policy>() > 0.0f;

    const frame_t &frame;
    const tile_grid_t &grid;
    bin_chunk_t &chunk;
    const vec4f_t *screen;

    const pixel_rect_t &screen_rect() const { return grid.screen; }

    __always_inline void mesh_triangle(const size_t triangle, const uint32_t *corner) {
        const vec4f_t s0 = screen[corner[0]], s1 = screen[corner[1]], s2 = screen[corner[2]];
        pixel_rect_t bounds;
        double area;
        if (!visible_bounds(frame, triangle, s0, s1, s2, grid.screen, &bounds, &area)) return;
        add(static_cast<uint32_t>(triangle), bounds, area, s0, s1, s2);
    }

    __always_inline void mesh_triangles(const size_t first, const uint32_t *corners, const seen8_t &eight) {
        const openrast::simd::bounds8_t &b = eight.bounds;
        const __m256i shift = _mm256_set1_epi32(grid.shift);
        const __m256i x0 = _mm256_srlv_epi32(b.min_x, shift), y0 = _mm256_srlv_epi32(b.min_y, shift);
        const __m256i x1 = _mm256_srlv_epi32(b.max_x, shift), y1 = _mm256_srlv_epi32(b.max_y, shift);
        const __m256i one = _mm256_and_si256(_mm256_cmpeq_epi32(x0, x1), _mm256_cmpeq_epi32(y0, y1));
        const uint32_t one_tile = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(one)));
        alignas(32) uint32_t tile[8];
        alignas(32) float area[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(tile), _mm256_add_epi32(_mm256_mullo_epi32(y0, _mm256_set1_epi32(grid.tiles_x)), x0));
        _mm256_store_ps(area, _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), eight.area), _mm256_set1_ps(0.5f)));
        for (uint32_t left = eight.seen; left != 0; left &= left - 1) {
            const size_t i = static_cast<size_t>(__builtin_ctz(left));
            if (__builtin_expect(one_tile >> i & 1, 1)) {
                add_to_tile(tile[i], static_cast<uint32_t>(first + i), area[i]);
            } else {
                mesh_triangle(first + i, corners + 3 * i);
            }
        }
    }

    void clipped_triangle(const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const float *const *var) {
        pixel_rect_t bounds;
        double area;
        if (!visible_bounds(frame, triangle, s0, s1, s2, grid.screen, &bounds, &area)) return;

        clipped_triangle_t &out = chunk.clipped.emplace_back();
        out.screen[0] = s0;
        out.screen[1] = s1;
        out.screen[2] = s2;
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < Policy::N; ++i) out.var[k][i] = var[k][i];
        }
        out.triangle = static_cast<uint32_t>(triangle);
        add(CLIPPED_BIT | static_cast<uint32_t>(chunk.clipped.size() - 1), bounds, area, s0, s1, s2);
    }

    /**
     * @param area of the triangle, from visible_bounds()
     */
    __always_inline void add(const uint32_t entry, const pixel_rect_t &bounds, const double area, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2) {
        const pixel_rect_t tiles = tiles_around(grid, bounds);
        if (tiles.min_x == tiles.max_x && tiles.min_y == tiles.max_y) {
            add_to_tile(grid.tile_at(tiles.min_x, tiles.min_y), entry, 0.5f * static_cast<float>(std::fabs(area)));
        } else {
            add_to_several(tiles, entry, bounds, area, s0, s1, s2);
        }
    }

    /**
     * @param area how many pixels of the tile the triangle covers
     */
    __always_inline void add_to_tile(const size_t tile, const uint32_t entry, const float area) {
        tile_list_t &list = chunk.tiles[tile];
        if (list.entries.empty()) chunk.used.push_back(static_cast<uint32_t>(tile));
        list.entries.push_back(entry);
        if (AREAS) list.area += area;
    }

    __attribute__((noinline)) void add_to_several(const pixel_rect_t &tiles, const uint32_t entry, const pixel_rect_t &bounds, const double area,
                                                  const vec4f_t s0, const vec4f_t s1, const vec4f_t s2) {
        add_to_tiles(grid, tiles, bounds, area, frame.sample_reach, s0, s1, s2, [&](const size_t tile, const float covered) { add_to_tile(tile, entry, covered); });
    }
};

/**
 * @brief what some of the triangles of a mesh say about how much of a tile all of them cover, see mesh_sample()
 */
struct tile_guess_t {
    float area = 0.0f;      // pixels
    float triangles = 0.0f;
};

/**
 * @brief adds up what a picture will have in its tiles, every triangle of mesh_t::samples for all those it stands for
 */
struct guess_sink_t {
    const frame_t &frame;
    const tile_grid_t &grid;
    tile_guess_t *guesses;
    const vec4f_t *screen;
    float stands_for = 1.0f;
    pixel_rect_t reached = EMPTY_RECT; // the tiles with a triangle are in there, in x and y

    void mesh_triangle(const size_t triangle, const uint32_t *corner) { add(triangle, screen[corner[0]], screen[corner[1]], screen[corner[2]]); }

    void clipped_triangle(const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2, const float *const *) { add(triangle, s0, s1, s2); }

    __always_inline void add(const size_t triangle, const vec4f_t s0, const vec4f_t s1, const vec4f_t s2) {
        pixel_rect_t bounds;
        double area;
        if (!visible_bounds(frame, triangle, s0, s1, s2, grid.screen, &bounds, &area)) return;
        if (stands_for > 1.0f) {
            // about as much of the part of it on the screen as of the box around it
            const float width = std::max({s0.x, s1.x, s2.x}) - std::min({s0.x, s1.x, s2.x}), height = std::max({s0.y, s1.y, s2.y}) - std::min({s0.y, s1.y, s2.y});
            spread(bounds, stands_for * 0.5f * static_cast<float>(std::fabs(area)) / (width * height) * pixels_of(bounds));
            return;
        }
        const pixel_rect_t tiles = tiles_around(grid, bounds);
        grow_rect(reached, tiles);
        const auto add_to_tile = [&](const size_t tile, const float covered) {
            guesses[tile].area += covered;
            guesses[tile].triangles += 1.0f;
        };
        if (tiles.min_x == tiles.max_x && tiles.min_y == tiles.max_y) {
            add_to_tile(grid.tile_at(tiles.min_x, tiles.min_y), 0.5f * static_cast<float>(std::fabs(area)));
        } else {
            add_to_tiles(grid, tiles, bounds, area, frame.sample_reach, s0, s1, s2, add_to_tile);
        }
    }

    /**
     * @brief the triangles a sample stands for are around it, nobody knows where. so it spreads them over a square with four times
     *        their area, which overlaps with those of its neighbours. without that a few tiles would get all and others nothing
     * @param area of all of them together, pixels
     */
    __always_inline void spread(const pixel_rect_t &bounds, const float area) {
        const int32_t half = static_cast<int32_t>(std::sqrt(std::min(area, 1e9f)));
        const int32_t x = (bounds.min_x + bounds.max_x) / 2, y = (bounds.min_y + bounds.max_y) / 2;
        const pixel_rect_t square = {std::max(x - half, 0), std::max(y - half, 0), std::min(x + half, grid.screen.max_x), std::min(y + half, grid.screen.max_y)};
        const pixel_rect_t tiles = tiles_around(grid, square);
        grow_rect(reached, tiles);
        const float each = 1.0f / pixels_of(square);
        for (int32_t ty = tiles.min_y; ty <= tiles.max_y; ++ty) {
            for (int32_t tx = tiles.min_x; tx <= tiles.max_x; ++tx) {
                const pixel_rect_t part = {std::max(square.min_x, tx << grid.shift), std::max(square.min_y, ty << grid.shift),
                                           std::min(square.max_x, ((tx + 1) << grid.shift) - 1), std::min(square.max_y, ((ty + 1) << grid.shift) - 1)};
                const float share = pixels_of(part) * each;
                guesses[grid.tile_at(tx, ty)].area += share * area;
                guesses[grid.tile_at(tx, ty)].triangles += share * stands_for;
            }
        }
    }
};

/**
 * @brief what one thread pays for drawing tile by tile and what it gets for that
 */
struct tile_gain_t {
    float saved = 0.0f; // pixels that it doesn't have to draw
    float cost = 0.0f;  // the time for the tiles, as so many pixels

    /**
     * @brief adds a tile with triangles. sorting a triangle into the tiles takes as long as shading a pixel, or as long as 8 pixels of
     *        a shadow map, which has nothing but the depth
     */
    template <typename Policy>
    void add(const tile_guess_t &guess, const float pixels) {
        saved += std::max(saved_pixels<Policy>(guess.area, pixels, guess.triangles), 0.0f);
        cost += 0.1f * pixels + (policy_near_to_far<Policy>::value ? 8.0f : 1.2f) * guess.triangles;
    }
};

/**
 * @brief fb gets color and db infinity in rect, a frame without fb (a shadow map) only gets its depth cleared
 */
inline void clear_rect(const frame_t &frame, const pixel_rect_t &rect, const color_t color) {
    if (!frame.fb) {
        const size_t count = static_cast<size_t>(rect.max_x - rect.min_x + 1);
        for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
            std::fill_n(frame.target.depth + static_cast<size_t>(y) * frame.target.stride + static_cast<size_t>(rect.min_x), count, INFINITY);
        }
        return;
    }
    const size_t stride = frame.fb->width;
    const size_t count = static_cast<size_t>(rect.max_x - rect.min_x + 1);
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const size_t row = static_cast<size_t>(y) * stride + static_cast<size_t>(rect.min_x);
        std::fill_n(frame.fb->buffer + row, count, color);
        std::fill_n(frame.db->buffer + row, count, INFINITY);
    }
}

/**
 * @brief clear_rect() for the whole picture or shadow map
 */
inline void clear_all(const frame_t &frame, const color_t color) {
    if (frame.fb) {
        openrast::clear_buf_FB2(frame.fb, color);
        openrast::clear_DB(frame.db, INFINITY);
    } else {
        std::fill_n(frame.target.depth, frame.target.plane, INFINITY);
    }
}

// ---- msaa: the triangles go into one color and depth plane per sample, fb and db get resolved from them ----

/**
 * @brief what the msaa samples of a tile hold. clearing and loading only set this, the planes get written when the
 *        first triangle reaches the tile, so tiles nothing gets drawn into cost no sample memory traffic at all
 */
enum tile_samples_t : uint8_t {
    TILE_CLEARED, // every sample has the clear color of msaa_buffers_t and infinity, not written yet
    TILE_MIRROR,  // every sample has the pixel of fb and db, not written yet
    TILE_DRAWN,   // the planes hold the samples
};

/**
 * @brief the msaa sample planes, kept from call to call so several meshes can be drawn into the same samples
 */
struct msaa_buffers_t {
    std::unique_ptr<uint32_t[]> color;
    std::unique_ptr<float[]> depth;
    size_t capacity = 0; // pixels per plane there is room for
    std::vector<uint8_t> tiles; // tile_samples_t of every tile
    color_t clear_color = 0;
    // whose picture the samples hold, fb is null when they hold none
    const openrast::FB2 *fb = nullptr;
    const openrast::DB *db = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;

    bool hold(const openrast::FB2 *f, const openrast::DB *d) const {
        return fb && fb == f && db == d && width == f->width && height == f->height;
    }
};

/**
 * @brief writes the samples of a tile that are only marked as cleared or as a copy of fb and db
 */
inline void materialize_samples(const frame_t &frame, const pixel_rect_t &rect, const tile_samples_t state, const color_t clear_color) {
    const openrast::simd::sample_target_t &t = frame.target;
    const size_t count = static_cast<size_t>(rect.max_x - rect.min_x + 1);
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const size_t row = static_cast<size_t>(y) * t.stride + static_cast<size_t>(rect.min_x);
        for (int s = 0; s < frame.samples; ++s) {
            uint32_t *color = t.color + static_cast<size_t>(s) * t.plane + row;
            float *depth = t.depth + static_cast<size_t>(s) * t.plane + row;
            if (state == TILE_CLEARED) {
                std::fill_n(color, count, clear_color);
                std::fill_n(depth, count, INFINITY);
            } else {
                std::memcpy(color, frame.fb->buffer + row, count * sizeof(uint32_t));
                std::memcpy(depth, frame.db->buffer + row, count * sizeof(float));
            }
        }
    }
}

/**
 * @brief the average of 4 colors for 8 pixels, every channel rounded to nearest. where some of them are too bright for the
 *        screen, that light gets averaged and not the byte that says how much it is, see keep_brightness()
 */
__always_inline __m256i average_samples(const __m256i a, const __m256i b, const __m256i c, const __m256i d) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i two = _mm256_set1_epi16(2);
    // every channel to 16 bits, unpack and pack work on the same 128 bit halves, so the pixels stay in order
    __m256i low = _mm256_add_epi16(_mm256_add_epi16(_mm256_unpacklo_epi8(a, zero), _mm256_unpacklo_epi8(b, zero)),
                                   _mm256_add_epi16(_mm256_unpacklo_epi8(c, zero), _mm256_unpacklo_epi8(d, zero)));
    __m256i high = _mm256_add_epi16(_mm256_add_epi16(_mm256_unpackhi_epi8(a, zero), _mm256_unpackhi_epi8(b, zero)),
                                    _mm256_add_epi16(_mm256_unpackhi_epi8(c, zero), _mm256_unpackhi_epi8(d, zero)));
    low = _mm256_srli_epi16(_mm256_add_epi16(low, two), 2);
    high = _mm256_srli_epi16(_mm256_add_epi16(high, two), 2);
    const __m256i average = _mm256_packus_epi16(low, high);
    if (__builtin_expect(!any_too_bright(_mm256_and_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, d))), 1)) return average;

    const __m256 sum = _mm256_add_ps(_mm256_add_ps(brightness_of(a), brightness_of(b)), _mm256_add_ps(brightness_of(c), brightness_of(d)));
    const __m256i opaque = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
    return keep_brightness(_mm256_or_si256(average, opaque), _mm256_mul_ps(sum, _mm256_set1_ps(0.25f)), _mm256_set1_epi32(-1));
}

/**
 * @brief fb gets the average of the 4 sample colors (every channel rounded to nearest), db the closest sample depth
 * @note 4 equal samples resolve to exactly that color and depth, so a pixel no triangle reached keeps its value
 */
inline void resolve_samples(const frame_t &frame, const pixel_rect_t &rect) {
    static_assert(openrast::simd::MSAA_SAMPLES == 4, "the resolve averages 4 samples");
    const openrast::simd::sample_target_t &t = frame.target;
    const uint32_t *c0 = t.color;
    const uint32_t *c1 = t.color + t.plane;
    const uint32_t *c2 = t.color + 2 * t.plane;
    const uint32_t *c3 = t.color + 3 * t.plane;
    const float *d0 = t.depth;
    const float *d1 = t.depth + t.plane;
    const float *d2 = t.depth + 2 * t.plane;
    const float *d3 = t.depth + 3 * t.plane;

    const auto load = [](const uint32_t *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); };

    // every row ends with a group that may have less than 8 pixels. the others look like black ones, which aren't too bright
    const int32_t left = (rect.max_x - rect.min_x + 1) % 8;
    const __m256i rest = _mm256_cmpgt_epi32(_mm256_set1_epi32(left), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    const __m256i black = _mm256_andnot_si256(rest, _mm256_set1_epi32(static_cast<int>(0xFF000000u)));
    const auto load_rest = [rest, black](const uint32_t *p) {
        return _mm256_or_si256(_mm256_maskload_epi32(reinterpret_cast<const int *>(p), rest), black);
    };

    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const size_t row = static_cast<size_t>(y) * t.stride;
        size_t i = row + static_cast<size_t>(rect.min_x);
        const size_t end = row + static_cast<size_t>(rect.max_x) + 1;

        for (; i + 8 <= end; i += 8) {
            const __m256i color = average_samples(load(c0 + i), load(c1 + i), load(c2 + i), load(c3 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(frame.fb->buffer + i), color);

            const __m256 depth = _mm256_min_ps(_mm256_min_ps(_mm256_loadu_ps(d0 + i), _mm256_loadu_ps(d1 + i)),
                                               _mm256_min_ps(_mm256_loadu_ps(d2 + i), _mm256_loadu_ps(d3 + i)));
            _mm256_storeu_ps(frame.db->buffer + i, depth);
        }
        if (left == 0) continue;

        const __m256i color = average_samples(load_rest(c0 + i), load_rest(c1 + i), load_rest(c2 + i), load_rest(c3 + i));
        _mm256_maskstore_epi32(reinterpret_cast<int *>(frame.fb->buffer + i), rest, color);
        const __m256 depth = _mm256_min_ps(_mm256_min_ps(_mm256_maskload_ps(d0 + i, rest), _mm256_maskload_ps(d1 + i, rest)),
                                           _mm256_min_ps(_mm256_maskload_ps(d2 + i, rest), _mm256_maskload_ps(d3 + i, rest)));
        _mm256_maskstore_ps(frame.db->buffer + i, rest, depth);
    }
}

/**
 * @brief what a thread needs for the tiles it draws in two steps and for those with something see-through, kept from frame to frame
 */
struct alignas(64) tile_scratch_t {
    std::vector<tile_triangle_t> triangles;
    std::vector<seen_pixels_t> seen;
    tile_owners_t owners;
    tile_layers_t layers;
};

/**
 * @brief the triangles in a tile
 */
struct tile_view_t {
    const std::vector<bin_chunk_t> *chunks;
    size_t chunk_count;
    size_t tile;
    pixel_rect_t rect; // its pixels
    size_t count;      // of triangles
    bool cleared;      // nothing has been drawn to it yet
};

/**
 * @brief the first step of draw_tile_visible_first(): writes the depth of the tile and finds out which triangle can be seen where
 * @param uv where the texture coordinates are among the varyings of clipped triangles, only for a mesh with cutouts
 * @param scratch gets the triangles of the tile in mesh order, the pixels each of them was drawn to, and who has them in the end
 */
void find_visible(const frame_t &frame, const tile_view_t &view, int uv, texture_filter_t filter, tile_scratch_t *scratch);

/**
 * @brief draws the depth of a tile, and nothing else, roughly from near to far: what is hidden by then doesn't even get looked at.
 *        that saves the most where triangles have holes, because their textures get read for every pixel that isn't hidden
 * @param frame with depth_policy_t, or with depth_cutout_policy_t when its mesh has cutouts
 */
void draw_depth_near_to_far(const frame_t &frame, const tile_view_t &view, tile_scratch_t *scratch);

/**
 * @brief draws a tile in two steps: first which triangle can be seen at every pixel, then the colors of these. so no pixel gets a
 *        color twice, however many triangles are behind each other, and those behind others don't even get looked at. the picture
 *        is the same to the bit as with triangle after triangle
 * @return the pixels that changed
 */
template <typename Policy>
pixel_rect_t draw_tile_visible_first(const frame_t &frame, const Policy &policy, const tile_view_t &view, tile_scratch_t *scratch) {
    find_visible(frame, view, Policy::UV, policy.texture_filter(), scratch);
    const pixel_rect_t &rect = view.rect;
    const seen_pixels_t *seen = scratch->seen.data();
    // the colors in mesh order, which keeps the triangles of a material together
    pixel_rect_t all = EMPTY_RECT;
    with_collector(frame, policy, [&](const Policy &p) {
        using shader_t = std::decay_t<decltype(p.shader(frame, 0, 1.0f))>;
        for (size_t n = 0; n < view.count; ++n) {
            if (seen[n].min_x > seen[n].max_x) continue;
            const pixel_rect_t bounds = {rect.min_x + seen[n].min_x, rect.min_y + seen[n].min_y, rect.min_x + seen[n].max_x, rect.min_y + seen[n].max_y};
            grow_rect(all, bounds);
            const tile_triangle_t &t = scratch->triangles[n];
            const auto fill = [&](const size_t triangle, const vec4f_t &s0, const vec4f_t &s1, const vec4f_t &s2, const auto &var_source) {
                const double area = openrast::simd::triangle_area_exact(s0.x, s0.y, s1.x, s1.y, s2.x, s2.y);
                const float facing = facing_of(frame, area);
                const owned_shader_t<shader_t> shader = {p.shader(frame, triangle, facing), &scratch->owners, _mm256_set1_epi32(static_cast<int>(n))};
                const auto load_varyings = [&](auto &var) {
                    for (int k = 0; k < 3; ++k) var_source(k, var[k]);
                    p.turn(frame, triangle, facing, var);
                };
                fill_triangle<Policy::N>(frame, rect, bounds, area, s0, s1, s2, load_varyings, shader);
            };
            if (t.entry & CLIPPED_BIT) {
                const clipped_triangle_t &clipped = (*view.chunks)[t.chunk].clipped[t.entry & ~CLIPPED_BIT];
                fill(clipped.triangle, clipped.screen[0], clipped.screen[1], clipped.screen[2],
                     [&](const int k, float *out) { std::copy_n(clipped.var[k], Policy::N, out); });
            } else {
                const uint32_t *corner = &frame.indexes[static_cast<size_t>(t.entry) * 3];
                const vec4f_t *screen = frame.scratch->screen.data();
                fill(t.entry, screen[corner[0]], screen[corner[1]], screen[corner[2]],
                     [&](const int k, float *out) { p.load(frame, corner[k], out); });
            }
        }
    });
    return all;
}

/**
 * @brief draws a tile triangle after triangle in mesh order
 * @param drawn grows to hold every pixel that may have changed, null when nobody wants to know
 */
template <typename Policy>
void draw_tile_in_order(const frame_t &frame, const Policy &policy, const tile_view_t &view, pixel_rect_t *drawn) {
    const uint32_t *indexes = frame.indexes;
    const vec4f_t *screen = frame.scratch->screen.data();
    with_collector(frame, policy, [&](const Policy &p) {
        for (size_t c = 0; c < view.chunk_count; ++c) {
            const bin_chunk_t &chunk = (*view.chunks)[c];
            const std::vector<uint32_t> &entries = chunk.tiles[view.tile].entries;
            size_t e = 0;
            for (; e + 8 <= entries.size(); e += 8) {
                const uint32_t *next = &entries[e];
                static_assert(CLIPPED_BIT == 1u << 31, "the sign of an int");
                if (_mm256_movemask_ps(_mm256_loadu_ps(reinterpret_cast<const float *>(next))) != 0) break;
                // all of them can be seen, only their pixels in this tile are still to be found
                const openrast::simd::triangles8_t t = load_triangles8(screen, [&](const int lane) { return &indexes[static_cast<size_t>(next[lane]) * 3]; });
                seen8_t eight;
                uint32_t empty;
                eight.area = openrast::simd::triangle_areas(t, &eight.rounded);
                eight.bounds = openrast::simd::pixel_bounds8(t, view.rect, frame.sample_reach, &empty);
                eight.seen = ~empty & 0xFF;
                draw_mesh_triangles(frame, p, view.rect, screen, eight, [next](const size_t lane) { return static_cast<size_t>(next[lane]); }, drawn);
            }
            for (; e < entries.size(); ++e) {
                const uint32_t entry = entries[e];
                if (entry & CLIPPED_BIT) {
                    const clipped_triangle_t &clipped = chunk.clipped[entry & ~CLIPPED_BIT];
                    const float *var[3] = {clipped.var[0], clipped.var[1], clipped.var[2]};
                    draw_clipped_triangle(frame, p, view.rect, clipped.triangle, clipped.screen[0], clipped.screen[1], clipped.screen[2], var, drawn);
                } else {
                    draw_mesh_triangle(frame, p, view.rect, screen, entry, &indexes[static_cast<size_t>(entry) * 3], drawn);
                }
            }
        }
    });
}

/**
 * @brief draws the triangles binned into a tile, at least one, chunk by chunk, so the order is the same as single threaded
 * @param msaa the sample planes when frame.samples > 1, else null
 * @param scratch of the thread that calls it
 */
template <typename Policy>
void draw_tile(const frame_t &frame, const Policy &policy, const std::vector<bin_chunk_t> &chunks, const size_t chunk_count,
               const tile_grid_t &grid, const size_t tile, const color_t *clear_color, msaa_buffers_t *msaa, [[maybe_unused]] tile_scratch_t *scratch) {
    const pixel_rect_t rect = grid.tile_rect(tile);

    size_t count = 0;
    float area = 0.0f;
    for (size_t c = 0; c < chunk_count; ++c) {
        count += chunks[c].tiles[tile].entries.size();
        area += chunks[c].tiles[tile].area;
    }
    bool cleared = clear_color != nullptr;

    if (msaa) {
        uint8_t &state = msaa->tiles[tile];
        cleared = state == TILE_CLEARED;
        if (state != TILE_DRAWN) materialize_samples(frame, rect, static_cast<tile_samples_t>(state), msaa->clear_color);
        state = TILE_DRAWN;
    } else if (clear_color) {
        clear_rect(frame, rect, *clear_color);
    }

    // msaa resolves only the pixels the triangles reached: everywhere else fb already shows the samples
    pixel_rect_t drawn = EMPTY_RECT;
    const tile_view_t view = {&chunks, chunk_count, tile, rect, count, cleared};
    if (layers_from<Policy>() == 0.0f || !(saved_pixels<Policy>(area, pixels_of(rect), static_cast<float>(count)) > 0.0f)) {
        draw_tile_in_order(frame, policy, view, msaa ? &drawn : nullptr);
    } else if constexpr (policy_visible_first<Policy>::value) {
        drawn = draw_tile_visible_first(frame, policy, view, scratch);
    } else if constexpr (policy_near_to_far<Policy>::value) {
        draw_depth_near_to_far(frame, view, scratch);
    }

    if (msaa) {
        // with a clear the rest of the tile still has to show it, fb wasn't cleared
        if (clear_color) {
            resolve_samples(frame, rect);
        } else if (drawn.min_x <= drawn.max_x) {
            resolve_samples(frame, drawn);
        }
    }
}

/**
 * @brief what a renderer_t keeps between calls: its threads and the buffers it reuses
 */
struct render_state_t {
    thread_pool_t pool;
    render_scratch_t scratch;
    std::vector<bin_chunk_t> chunks;
    std::vector<uint32_t> tile_triangles; // how many there are in every tile
    std::vector<uint32_t> used_tiles;     // the tiles that have some
    size_t tile_entries = 0;              // how many there are in all tiles together
    tile_shares_t picture_shares;
    tile_shares_t shadow_shares;          // a shadow map has other tiles
    shadow_search_t shadow_search;        // for the last shadow map
    std::vector<tile_scratch_t> tile_scratch; // one per thread
    std::vector<pbr_surface_t> surfaces; // those of the mesh, for SHADE_PBR
    std::vector<tile_guess_t> guesses;   // per tile, zero between two calls
    msaa_buffers_t msaa;
    glow_buffers_t glow;

    explicit render_state_t(const unsigned threads) : pool(threads) {}

    /**
     * @brief transforms the vertices [first, last) of frame.mesh into scratch, on all threads
     * @return whether some of them are nearer than the near plane or behind the camera
     */
    bool transform(const frame_t &frame, const bool need_normals, const size_t first, const size_t last) {
        const size_t vertex_count = frame.mesh->vertex_count();
        scratch.screen.resize(vertex_count);
        scratch.outcodes.resize(vertex_count);
        scratch.all_outcodes = 0;
        if (need_normals) scratch.normals.resize(vertex_count);
        if (frame.shadows) scratch.shadow.resize(vertex_count);
        if (frame.tangents) scratch.tangents.resize(vertex_count);

        if (pool.size() > 1) {
            const size_t blocks = (last - first + VERTEX_BLOCK - 1) / VERTEX_BLOCK;
            std::atomic<uint16_t> codes{0};
            pool.parallel_for(blocks, [&](const size_t block, unsigned) {
                const size_t from = first + block * VERTEX_BLOCK;
                codes.fetch_or(transform_vertices(frame, need_normals, &scratch, from, std::min(from + VERTEX_BLOCK, last)), std::memory_order_relaxed);
            });
            scratch.all_outcodes = codes.load(std::memory_order_relaxed);
        } else {
            scratch.all_outcodes = transform_vertices(frame, need_normals, &scratch, first, last);
        }
        return (scratch.all_outcodes & OUT_NEAR) != 0;
    }

    /**
     * @brief draws the triangles [frame.first, frame.last) of frame.mesh, their vertices transformed already
     * @param clear_color clears all of the picture first when set
     * @param samples the msaa planes, null without msaa
     */
    template <typename Policy>
    void draw(const frame_t &frame, const Policy &policy, const tile_grid_t &grid, const color_t *clear_color, msaa_buffers_t *samples) {
        // msaa always draws tile by tile, even on one thread: it keeps track of its samples per tile, and a tile's samples stay in
        // the cache from the first triangle to the resolve
        if (pool.size() == 1 && !samples && !tiles_pay_off(frame, policy, grid)) {
            if (clear_color) clear_all(frame, *clear_color);
            with_collector(frame, policy, [&](const Policy &p) {
                direct_sink_t<Policy> sink{frame, p, grid.screen, scratch.screen.data()};
                walk_triangles(frame, p, frame.first, frame.last, sink);
            });
            return;
        }

        const size_t chunk_count = bin(frame, policy, grid);
        const auto draw_one = [&](const size_t tile, const unsigned thread) {
            draw_tile(frame, policy, chunks, chunk_count, grid, tile, clear_color, samples, &tile_scratch[thread]);
        };
        if (clear_color) {
            draw_tiles(frame, grid, clear_color, draw_one);
        } else {
            draw_used_tiles(frame, grid, draw_one);
        }
    }

    /**
     * @brief looks at the samples of the mesh to find out whether one thread is quicker when it sorts the triangles into tiles first,
     *        instead of drawing them right away: then it shades only what can be seen where they lie several layers deep
     */
    template <typename Policy>
    bool tiles_pay_off(const frame_t &frame, const Policy &policy, tile_grid_t grid) {
        if (layers_from<Policy>() == 0.0f || frame.mesh->samples.empty()) return false;
        // there aren't many samples, and only several of them together know how much of a place is covered
        while (grid.count() > MAX_GUESSES) {
            ++grid.shift;
            grid.resize();
        }
        const tile_gain_t gain = guess_gain(frame, policy, grid);
        return gain.saved > gain.cost;
    }

    /**
     * @return what the samples of the mesh say about drawing it in the tiles of grid
     */
    template <typename Policy>
    tile_gain_t guess_gain(const frame_t &frame, const Policy &policy, const tile_grid_t &grid) {
        if (guesses.size() < grid.count()) guesses.resize(grid.count());
        guess_sink_t sink{frame, grid, guesses.data(), scratch.screen.data()};
        for (const mesh_sample_t &s : frame.mesh->samples) {
            if (s.triangle >= frame.last) continue; // somebody has taken triangles away since
            sink.stands_for = s.stands_for;
            walk_one_by_one(frame, policy, s.triangle, s.triangle + size_t{1}, sink);
        }

        tile_gain_t gain;
        for (int32_t y = sink.reached.min_y; y <= sink.reached.max_y; ++y) {
            for (int32_t x = sink.reached.min_x; x <= sink.reached.max_x; ++x) {
                tile_guess_t &guess = guesses[grid.tile_at(x, y)];
                if (guess.triangles == 0.0f) continue;
                gain.add<Policy>(guess, pixels_of(grid.tile_rect(grid.tile_at(x, y))));
                guess = {};
            }
        }
        return gain;
    }

    /**
     * @brief clears every tile, all there is to do for a mesh without triangles
     */
    void clear(const frame_t &frame, const tile_grid_t &grid, const color_t color) {
        forget_tiles(grid);
        draw_tiles(frame, grid, &color, [](size_t, unsigned) {});
    }

    /**
     * @brief sorts the triangles [frame.first, frame.last) into the tiles of grid, for draw_used_tiles()
     * @return how many of chunks they are in
     */
    template <typename Policy>
    size_t bin(const frame_t &frame, const Policy &policy, const tile_grid_t &grid) {
        const size_t triangle_count = frame.last - frame.first;
        const size_t max_chunks = pool.size() == 1 ? 1 : static_cast<size_t>(pool.size()) * CHUNKS_PER_THREAD;
        const size_t chunk_count = std::clamp<size_t>((triangle_count + MIN_CHUNK_TRIANGLES - 1) / MIN_CHUNK_TRIANGLES, 1, max_chunks);
        const size_t chunk_size = (triangle_count + chunk_count * 8 - 1) / (chunk_count * 8) * 8; // walk_triangles() likes them in eights
        if (chunks.size() < chunk_count) chunks.resize(chunk_count);

        pool.parallel_for(chunk_count, [&](const size_t c, unsigned) {
            bin_chunk_t &chunk = chunks[c];
            chunk.reset(grid.count());
            bin_sink_t<Policy> sink{frame, grid, chunk, scratch.screen.data()};
            const size_t first = c * chunk_size;
            walk_triangles(frame, policy, frame.first + std::min(first, triangle_count), frame.first + std::min(first + chunk_size, triangle_count), sink);
        });

        forget_tiles(grid);
        tile_entries = 0;
        for (size_t c = 0; c < chunk_count; ++c) {
            for (const uint32_t tile : chunks[c].used) {
                if (tile_triangles[tile] == 0) used_tiles.push_back(tile);
                const size_t entries = chunks[c].tiles[tile].entries.size();
                tile_triangles[tile] += static_cast<uint32_t>(entries);
                tile_entries += entries;
            }
        }
        if (tile_scratch.size() < pool.size()) tile_scratch.resize(pool.size());
        return chunk_count;
    }

    /**
     * @brief calls draw(tile, thread) for every tile that has triangles, the others stay as they are
     */
    template <typename Draw>
    void draw_used_tiles(const frame_t &frame, const tile_grid_t &grid, const Draw &draw) {
        if (tile_entries <= INLINE_TILE_ENTRIES) {
            // a few small triangles: waking the other threads would take longer than drawing them
            for (const uint32_t tile : used_tiles) draw(tile, 0);
        } else {
            draw_tiles(frame, grid, nullptr, draw);
        }
    }

private:
    /**
     * @brief no tile has triangles any more. only looks at those that had some, a mesh may be drawn in a small part of a big picture
     */
    void forget_tiles(const tile_grid_t &grid) {
        if (tile_triangles.size() != grid.count()) {
            tile_triangles.assign(grid.count(), 0);
        } else {
            for (const uint32_t tile : used_tiles) tile_triangles[tile] = 0;
        }
        used_tiles.clear();
    }

    /**
     * @brief calls draw(tile, thread) for each of used_tiles, and clears the others when clear_color is set
     */
    template <typename Draw>
    void draw_tiles(const frame_t &frame, const tile_grid_t &grid, const color_t *clear_color, const Draw &draw) {
        tile_shares_t &shares = frame.fb ? picture_shares : shadow_shares;
        shares.resize(grid.count(), static_cast<size_t>(grid.tiles_x), pool.size());
        shares.plan(&used_tiles, tile_triangles, clear_color != nullptr);
        const auto draw_run = [&](const size_t i, const unsigned thread) {
            const tile_run_t &run = shares.runs()[i];
            const uint64_t begin = __rdtsc();
            if (run.triangles) {
                draw(run.tile, thread);
            } else {
                clear_rect(frame, grid.tile_rect(run.tile, run.count), *clear_color);
            }
            shares.took(run, __rdtsc() - begin);
        };
        pool.parallel_shares([&](const unsigned thread) { return shares.first_run(thread); }, draw_run);
    }
};

/**
 * @brief what render_mesh() hands over to draw a textured mesh
 */
struct textured_draw_t {
    render_state_t *state;
    const frame_t *frame;
    const tile_grid_t *grid;
    const color_t *clear_color;
    msaa_buffers_t *samples;
    bool smooth;              // per pixel lighting, else per triangle
    bool normal_mapped;       // smooth with the normal maps of mesh_t, frame_t::tangents is set
    bool vertex_color;        // the vertices have different colors, else every one has mesh_t::uniform_rgb
    texture_filter_t filter;
    __m256 base_r, base_g, base_b;
    const light8_t *light8;
};

/**
 * @brief draws a textured mesh, with or without shadows
 * @note every policy compiles into its own pixel loops, and the textured ones are the biggest. they are compiled in
 *       renderer_textured.cpp (without shadows) and renderer_textured_shadows.cpp (with), not where they are used
 */
template <bool Shadow>
void draw_textured(const textured_draw_t &d) {
    const auto draw = [&](const auto &policy) { d.state->draw(*d.frame, policy, *d.grid, d.clear_color, d.samples); };
    if (!d.smooth) {
        if (d.vertex_color) {
            draw(textured_flat_policy_t<true, Shadow>{d.filter, d.base_r, d.base_g, d.base_b});
        } else {
            draw(textured_flat_policy_t<false, Shadow>{d.filter, d.base_r, d.base_g, d.base_b});
        }
    } else if (d.normal_mapped) {
        if (d.vertex_color) {
            draw(textured_smooth_policy_t<true, Shadow, true>{d.filter, d.base_r, d.base_g, d.base_b, d.light8});
        } else {
            draw(textured_smooth_policy_t<false, Shadow, true>{d.filter, d.base_r, d.base_g, d.base_b, d.light8});
        }
    } else if (d.vertex_color) {
        draw(textured_smooth_policy_t<true, Shadow>{d.filter, d.base_r, d.base_g, d.base_b, d.light8});
    } else {
        draw(textured_smooth_policy_t<false, Shadow>{d.filter, d.base_r, d.base_g, d.base_b, d.light8});
    }
}

extern template void draw_textured<false>(const textured_draw_t &d);
extern template void draw_textured<true>(const textured_draw_t &d);

/**
 * @brief what render_mesh() hands over to draw a mesh with SHADE_PBR
 */
struct pbr_draw_t {
    render_state_t *state;
    const frame_t *frame;
    const tile_grid_t *grid;
    const color_t *clear_color;
    msaa_buffers_t *samples;
    const pbr_frame_t *pbr;   // its surfaces are in state->surfaces
};

/**
 * @brief draws a mesh with SHADE_PBR. compiled in renderer_pbr.cpp, like the textured draws in files of their own
 */
void draw_pbr(const pbr_draw_t &d);

/**
 * @brief what render_mesh() hands over to draw the triangles of a mesh that can be seen through
 */
struct blended_draw_t {
    render_state_t *state;
    const frame_t *frame;
    const tile_grid_t *grid;
    msaa_buffers_t *samples;
    shade_mode_t shade;
    texture_filter_t filter;
    bool keep_brightness;     // the pixels say how bright they are, see keep_brightness()
    const light8_t *light8;   // null with SHADE_PBR
    const pbr_frame_t *pbr;   // null with all others
};

/**
 * @brief draws what is see-through, see blended.hpp. compiled in renderer_blended.cpp, and for SHADE_PBR in renderer_blended_pbr.cpp
 */
void draw_blended(const blended_draw_t &d);
void draw_blended_pbr(const blended_draw_t &d);

} // namespace openrast::render_detail
