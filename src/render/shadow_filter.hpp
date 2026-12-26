#pragma once

/**
 * @file
 * @brief looking up a shadow map: how much of the light with the map gets to a place
 */

#include "../rasterizer/simd/loads.hpp"
#include "../rasterizer/vector/vec.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace openrast {

class thread_pool_t;

// the lookups start this many texels off a surface, along its normal. one that is tilted against the light would shadow itself
// otherwise (shadow acne): with n texels no flat one does within n texels around the place, however far it is tilted
constexpr float SHADOW_NORMAL_OFFSET = 2.0f;
// and a surface has to be this many texels behind the stored depth to be in shadow
constexpr float SHADOW_DEPTH_BIAS = 1.0f;
// a lookup looks at the texels in a circle, and that is the smallest one, its radius in texels. smaller ones would show the texels
// as stairs along the edges of shadows
constexpr float SHADOW_LEAST_RADIUS = 1.5f;
// and the biggest one
constexpr float SHADOW_MOST_RADIUS = 192.0f;
// a circle is looked up in the first of several copies of the map, each with a quarter of the texels of the one before, in whose
// texels its radius is at most this
constexpr float SHADOW_COPY_RADIUS = 7.0f;

/**
 * @brief what lookups need besides a shadow map to be fast: what is around every place, how near and how far away, and copies of
 *        the map with fewer texels
 */
class shadow_search_t {
public:
    // tables with cells of 4, 8, 16 ... 256 texels
    static constexpr int TABLES = 7;
    static constexpr int FIRST_CELL_BITS = 2;
    // copy number n has one texel for every 1 << n of the map in both directions. number 0 is the map itself, not a copy
    static constexpr int COPIES = 7;

    /**
     * @brief makes them for a shadow map
     * @param depth size * size
     * @param least_most the cells know what is in circles with at least this radius, texels
     * @param drawing shadow_map_t::drawing: nothing happens when they were made for the same one already
     */
    void build(const float *depth, uint32_t size, float least_most, uint64_t drawing, thread_pool_t *pool);

    // what is around every cell of 8 x 8 texels. mostly that is all a lookup needs to know
    struct alignas(32) cell_t {
        // two parallel planes with everything between them: to_right * u + down * v + low, and + high, are the smallest and the
        // biggest depth that the smallest circle around a place (u, v) in the cell can have. a surface that is tilted against the
        // light is deep between its nearest and its farthest texel, but close to such a plane
        float to_right, down, low, high;
        // the smallest and the biggest depth in all circles around places in the cell, up to the radius most
        float nearest, farthest;
    };
    static constexpr int CELL_BITS = 3;
    std::vector<cell_t> cells; // the first one is (-1, -1), and the last ones are outside of the map too
    int32_t cells_per_row = 0;
    float most = 0.0f; // texels

    // table t: the smallest and the biggest depth in the 3 x 3 cells around every one, both in turn. it begins with cell (-2, -2),
    // the last cells are as far outside of the map on the other side. outside nothing is in the way, that is infinitely far
    std::vector<float> table;
    // where the tables begin and how long their rows are, both in cells, and the last column and row. for tables with 1 << n texels
    // per cell at n & 7
    alignas(32) int32_t table_begin[8] = {};
    alignas(32) int32_t table_stride[8] = {};
    alignas(32) int32_t table_last[8] = {};

    // texel (i, j) of copy n is texel ((i << n) + spread(j), (j << n) + spread(i)) of the map: every row and column of the map
    // has some of them, so nothing thin gets lost
    std::vector<float> copies;
    size_t copy_begin[COPIES] = {};
    int32_t copy_size[COPIES] = {}; // texels per side

private:
    uint64_t drawing_ = 0;
    uint32_t size_ = 0;
    std::vector<float> nearest_, farthest_; // of every cell of the tables alone
    std::vector<float> around_[2];          // and of the cells with everything around them
};

/**
 * @brief 8 places that are looked up, and what is known about them
 */
struct shadow_places_t {
    __m256 u, v, z;          // see shadow8_t::lit()
    __m256 normal[3], facing; // facing: how far the normal goes towards the light
    __m256 open, blocked;    // whether none or all of the texels in the smallest circle are in the way, as far as the planes know
    __m256 near;             // whether nothing around is far away, as far as the cells know
    __m256 lit;              // how much light gets to the lanes that are done already, 0 in the others
    __m256 rest;             // a mask of the others
};

struct shadow8_t;

/**
 * @brief shadow8_t::lit() where the cells don't know it
 */
__m256 shadow_at_edges(const shadow8_t &shadow, const shadow_places_t &places);

/**
 * @brief looks up the smallest circle around the places in rest, without a shadow_search_t
 */
__m256 shadow_close_by(const shadow8_t &shadow, __m256 u, __m256 v, __m256 z, __m256 rest);

/**
 * @brief looks up a shadow map for 8 pixels
 * @note percentage closer filtering: every texel in a circle around the place is in the way of the light or not, and the share
 *       of those that aren't is the share of the light. a light with a size makes the edges of shadows wider the farther away
 *       the thing is that casts them, so the circle gets as big as the part of the light's cone that looks at it
 */
struct shadow8_t {
    const float *depth = nullptr; // size * size, see shadow_map_t
    int32_t size = 0;
    float texel = 0.0f;               // how wide one is, as NDC depth
    float bias = 0.0f;                // NDC depth, what is in the way of the light has to be nearer to it by more than this
    float spread = 0.0f;              // how many texels the radius of the circle grows per NDC depth
    float wide = INFINITY;            // what is farther away than that needs a bigger circle than the smallest one, NDC depth
    vec3f_t right = {}, up = {}, towards = {}; // where the map's axes and the light are, in the space of the normals

    // set_search() sets these
    const shadow_search_t *search = nullptr;
    struct lanes_t {
        __m256 towards[3], bias, wide, deepest, hidden_from, last_cell;
        __m256i cells_per_row;
    } lanes = {}; // what lit() needs, the same in all of them

    /**
     * @brief everything else has to be there already
     * @param s made for the same map
     */
    void set_search(const shadow_search_t *s) {
        search = s;
        lanes.towards[0] = _mm256_set1_ps(towards.x);
        lanes.towards[1] = _mm256_set1_ps(towards.y);
        lanes.towards[2] = _mm256_set1_ps(towards.z);
        lanes.bias = _mm256_set1_ps(bias);
        lanes.wide = _mm256_set1_ps(wide);
        // at deeper places than this something as near to the light as possible gets a bigger circle than the cells know about
        lanes.deepest = _mm256_set1_ps(spread > 0.0f && s->most < SHADOW_MOST_RADIUS ? s->most / spread - 1.0f : INFINITY);
        lanes.hidden_from = _mm256_mul_ps(reach_of(_mm256_set1_ps(s->most)), _mm256_set1_ps(texel));
        lanes.last_cell = _mm256_set1_ps(static_cast<float>(s->cells_per_row - 1));
        lanes.cells_per_row = _mm256_set1_epi32(s->cells_per_row);
    }

    /**
     * @return the radius of the circle that something as near to the light as possible gets, for places z deep. the smallest one
     *         for nan
     */
    __always_inline __m256 biggest_circle(const __m256 z) const {
        const __m256 radius = _mm256_mul_ps(_mm256_add_ps(z, _mm256_set1_ps(1.0f)), _mm256_set1_ps(spread));
        return _mm256_min_ps(_mm256_max_ps(radius, _mm256_set1_ps(SHADOW_LEAST_RADIUS)), _mm256_set1_ps(SHADOW_MOST_RADIUS));
    }

    /**
     * @return how far away the middle of a texel can be that a circle covers a bit of. those of a copy are bigger than the map's, by
     *         less than 2 / SHADOW_COPY_RADIUS of the circle's radius
     */
    static __always_inline __m256 reach_of(const __m256 radius) {
        return _mm256_fmadd_ps(radius, _mm256_set1_ps(1.0f + 1.0f / SHADOW_COPY_RADIUS), _mm256_set1_ps(0.5f));
    }

    /**
     * @return the lanes that something on the map can be in the way of, all others are lit
     */
    __always_inline __m256 on_map(const __m256 u, const __m256 v, const __m256 z) const {
        const __m256 reach = reach_of(biggest_circle(z));
        const __m256 end = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_set1_epi32(size)), reach);
        return _mm256_and_ps(_mm256_cmp_ps(_mm256_add_ps(_mm256_min_ps(u, v), reach), _mm256_setzero_ps(), _CMP_GT_OQ),
                             _mm256_cmp_ps(_mm256_max_ps(u, v), end, _CMP_LT_OQ));
    }

    /**
     * @return whether on_map() can be true for places in a box
     * @param low, high its corners, u and v
     * @param deepest the biggest z in it
     */
    bool touches_map(const vec2f_t low, const vec2f_t high, const float deepest) const {
        const float reach = _mm256_cvtss_f32(reach_of(biggest_circle(_mm256_set1_ps(deepest)))), end = static_cast<float>(size) + reach;
        return !(high.x + reach <= 0.0f || high.y + reach <= 0.0f || low.x >= end || low.y >= end);
    }

    /**
     * @brief lifts a place off the surface it is on: one that is in the map too would shadow itself otherwise
     * @param place its u, v and z, see lit()
     * @param normal on the side that is seen
     * @param offset texels
     */
    __always_inline vec3f_t lift_off(const vec3f_t place, const vec3f_t normal, const float offset = SHADOW_NORMAL_OFFSET) const {
        const auto along = [&normal](const vec3f_t axis) { return normal.x * axis.x + normal.y * axis.y + normal.z * axis.z; };
        // texels go down, and to the light is to smaller depths
        return {place.x + offset * along(right), place.y - offset * along(up), place.z - offset * texel * along(towards)};
    }

    /**
     * @param u texel x, see shadow_map_t::world_to_texel
     * @param v texel y
     * @param z NDC depth seen from the light
     * @param nx, ny, nz the normal of the surface on the side that is seen, interpolated ones can be shorter than 1
     * @param wanted the lanes that matter, the others get 0
     * @return how much light reaches the 8 pixels, 0 to 1. outside the map everything is lit, a surface that is turned away from
     *         the light and nan are in shadow
     */
    __always_inline __m256 lit(const __m256 u, const __m256 v, const __m256 z, const __m256 nx, const __m256 ny, const __m256 nz, const __m256 wanted) const {
        const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
        const __m256 facing = _mm256_fmadd_ps(nx, lanes.towards[0], _mm256_fmadd_ps(ny, lanes.towards[1], _mm256_mul_ps(nz, lanes.towards[2])));
        const __m256 front = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(facing, zero, _CMP_GT_OQ), _mm256_cmp_ps(u, v, _CMP_ORD_Q)), wanted);
        if (_mm256_testz_ps(front, front)) return zero;

        // the cells that the places are in, those outside of the map have one next to them. nan gets the first one
        const auto cell = [&](const __m256 place) {
            const __m256 number = _mm256_fmadd_ps(place, _mm256_set1_ps(1.0f / (1 << shadow_search_t::CELL_BITS)), one);
            return _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(number, zero), lanes.last_cell));
        };
        // both numbers and the product have room in 16 and 32 bits, for them this is a quicker way to multiply
        const __m256i index = _mm256_add_epi32(_mm256_madd_epi16(cell(v), lanes.cells_per_row), cell(u));
        openrast::simd::indexes8_t i;
        openrast::simd::store_indexes(_mm256_slli_epi32(index, 2), &i);
        static_assert(sizeof(shadow_search_t::cell_t) == 32);
        const char *cells = reinterpret_cast<const char *>(search->cells.data());
        const auto two = [&](const int a, const int b, const size_t first) __attribute__((always_inline)) {
            const auto half = [&](const int lane) { return _mm_load_ps(reinterpret_cast<const float *>(cells + size_t{i.at[lane]} * 8 + first)); };
            return _mm256_insertf128_ps(_mm256_castps128_ps256(half(a)), half(b), 1);
        };
        const __m256 p04 = two(0, 4, 0), p15 = two(1, 5, 0), p26 = two(2, 6, 0), p37 = two(3, 7, 0);
        const __m256 a = _mm256_unpacklo_ps(p04, p15), b = _mm256_unpackhi_ps(p04, p15), c = _mm256_unpacklo_ps(p26, p37), d = _mm256_unpackhi_ps(p26, p37);
        const __m256 to_right = _mm256_shuffle_ps(a, c, _MM_SHUFFLE(1, 0, 1, 0)), down = _mm256_shuffle_ps(a, c, _MM_SHUFFLE(3, 2, 3, 2));
        const __m256 low = _mm256_shuffle_ps(b, d, _MM_SHUFFLE(1, 0, 1, 0)), high = _mm256_shuffle_ps(b, d, _MM_SHUFFLE(3, 2, 3, 2));
        const __m256 e = _mm256_unpacklo_ps(two(0, 4, 16), two(1, 5, 16)), f = _mm256_unpacklo_ps(two(2, 6, 16), two(3, 7, 16));
        const __m256 nearest = _mm256_shuffle_ps(e, f, _MM_SHUFFLE(1, 0, 1, 0)), farthest = _mm256_shuffle_ps(e, f, _MM_SHUFFLE(3, 2, 3, 2));

        // for places that are too deep nothing is known. nan makes all comparisons false
        const __m256 depth_there = _mm256_or_ps(z, _mm256_cmp_ps(z, lanes.deepest, _CMP_GT_OQ));
        // when nothing around is far away only the smallest circle counts. mostly the place is on a surface there with nothing in
        // the way, or something hides all of the light
        const __m256 reference = _mm256_sub_ps(depth_there, lanes.bias);
        const __m256 above = _mm256_fnmadd_ps(to_right, u, _mm256_fnmadd_ps(down, v, reference));
        const __m256 open = _mm256_cmp_ps(low, above, _CMP_GE_OQ), blocked = _mm256_cmp_ps(high, above, _CMP_LT_OQ);
        // else all is dark where even the farthest thing hides the light from all of the surface that is under the biggest circle:
        // it rises by less than 1 / facing per texel
        const __m256 near = _mm256_cmp_ps(nearest, _mm256_sub_ps(depth_there, lanes.wide), _CMP_GE_OQ);
        const __m256 hidden = _mm256_cmp_ps(_mm256_mul_ps(_mm256_sub_ps(reference, farthest), facing), lanes.hidden_from, _CMP_GT_OQ);
        const __m256 light = _mm256_and_ps(near, open), dark = _mm256_blendv_ps(hidden, blocked, near);
        const __m256 rest = _mm256_andnot_ps(_mm256_or_ps(light, dark), front);
        const __m256 lit = _mm256_and_ps(_mm256_and_ps(light, front), one);
        if (__builtin_expect(_mm256_testz_ps(rest, rest), 1)) return lit;
        return shadow_at_edges(*this, {u, v, z, {nx, ny, nz}, facing, open, blocked, near, lit, rest});
    }

    /**
     * @brief lit() without set_search(), for a few places: it looks at the map for every one of them. the light has no size then
     */
    __always_inline __m256 lit_unprepared(const __m256 u, const __m256 v, const __m256 z, const vec3f_t normal) const {
        const __m256 zero = _mm256_setzero_ps();
        if (!(normal.x * towards.x + normal.y * towards.y + normal.z * towards.z > 0.0f)) return zero;
        return shadow_close_by(*this, u, v, z, _mm256_cmp_ps(u, v, _CMP_ORD_Q));
    }
};

} // namespace openrast
