#pragma once

/**
 * @file
 * @brief avx2 texture sampling: texture_sample() with every filter and sampler, and what it is made of: nearest, bilinear,
 *        trilinear, anisotropic, and the mip level from the derivatives
 */

#include "../rasterizer/simd/loads.hpp"
#include "texture.hpp"
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace openrast {

/**
 * @brief 8 texels, channels as floats from 0 to 255
 */
struct texel8_t {
    __m256 r, g, b;
};

/**
 * @brief the alpha of 8 texels, as floats from 0 (transparent) to 255. the samplers give it instead of texel8_t
 *        when asked for it: texture_sample_bilinear<alpha8_t>(...)
 */
struct alpha8_t {
    __m256 a;
};

/**
 * @brief the alpha of 8 texels like alpha8_t, and how fast it changes along u and v (per whole texture, u and v from
 *        0 to 1). bilinear filtering gives the slope of its blend, trilinear and anisotropic blend the slopes like the
 *        alpha, nearest has none
 */
struct alpha_slope8_t {
    __m256 a;
    __m256 da_du, da_dv;
};

namespace texture_detail {

/**
 * @brief table[level] per lane, the table holds TEXTURE_MAX_LEVELS = 16 entries
 */
__always_inline __m256i lookup_level(const int32_t *table, const __m256i level) {
    const __m256i low = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(table)), level);
    const __m256i high = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(table + 8)), level);
    return _mm256_blendv_epi8(low, high, _mm256_cmpgt_epi32(level, _mm256_set1_epi32(7)));
}

__always_inline __m256i clamp_index(const __m256i v, const __m256i max) {
    return _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), max);
}

// the channels of 8 packed ARGB texels, the color or the alpha. red and green stay where they are in a texel, 65536 and 256
// times as large as they should be, which saves shifting them. blending them gives the same bits: in a float only the
// exponent is another one. true_size() makes them right at the end
__always_inline void unpack(const __m256i t, texel8_t *out) {
    *out = {
        _mm256_cvtepi32_ps(_mm256_and_si256(t, _mm256_set1_epi32(0xFF0000))),
        _mm256_cvtepi32_ps(_mm256_and_si256(t, _mm256_set1_epi32(0xFF00))),
        _mm256_cvtepi32_ps(_mm256_and_si256(t, _mm256_set1_epi32(0xFF)))
    };
}

__always_inline void unpack(const __m256i t, alpha8_t *out) {
    *out = {_mm256_cvtepi32_ps(_mm256_srli_epi32(t, 24))};
}

__always_inline void unpack(const __m256i t, alpha_slope8_t *out) {
    *out = {_mm256_cvtepi32_ps(_mm256_srli_epi32(t, 24)), _mm256_setzero_ps(), _mm256_setzero_ps()};
}

__always_inline texel8_t true_size(const texel8_t &t) {
    return {_mm256_mul_ps(t.r, _mm256_set1_ps(1.0f / 65536.0f)), _mm256_mul_ps(t.g, _mm256_set1_ps(1.0f / 256.0f)), t.b};
}
__always_inline alpha8_t true_size(const alpha8_t &t) { return t; }
__always_inline alpha_slope8_t true_size(const alpha_slope8_t &t) { return t; }

template <typename Texel>
__always_inline Texel unpack(const __m256i t) {
    Texel out;
    unpack(t, &out);
    return out;
}

__always_inline texel8_t lerp(const texel8_t &a, const texel8_t &b, const __m256 f) {
    return {
        _mm256_fmadd_ps(_mm256_sub_ps(b.r, a.r), f, a.r),
        _mm256_fmadd_ps(_mm256_sub_ps(b.g, a.g), f, a.g),
        _mm256_fmadd_ps(_mm256_sub_ps(b.b, a.b), f, a.b)
    };
}

__always_inline alpha8_t lerp(const alpha8_t &a, const alpha8_t &b, const __m256 f) {
    return {_mm256_fmadd_ps(_mm256_sub_ps(b.a, a.a), f, a.a)};
}

__always_inline alpha_slope8_t lerp(const alpha_slope8_t &a, const alpha_slope8_t &b, const __m256 f) {
    return {
        _mm256_fmadd_ps(_mm256_sub_ps(b.a, a.a), f, a.a),
        _mm256_fmadd_ps(_mm256_sub_ps(b.da_du, a.da_du), f, a.da_du),
        _mm256_fmadd_ps(_mm256_sub_ps(b.da_dv, a.da_dv), f, a.da_dv)
    };
}

/**
 * @brief the bilinear blend of the texels t00, t10 (right of it), t01 (below it) and t11, at fx and fy between them
 */
template <typename Texel>
__always_inline Texel blend4(const Texel &t00, const Texel &t10, const Texel &t01, const Texel &t11, const __m256 fx, const __m256 fy,
                             __m256 /* w */, __m256 /* h */) {
    return lerp(lerp(t00, t10, fx), lerp(t01, t11, fx), fy);
}

/**
 * @brief the same blend, and its slope: per texel of the level the blend changes by the difference of the columns
 *        along x and of the rows along y, and the level has w x h texels per texture
 */
__always_inline alpha_slope8_t blend4(const alpha_slope8_t &t00, const alpha_slope8_t &t10, const alpha_slope8_t &t01,
                                      const alpha_slope8_t &t11, const __m256 fx, const __m256 fy, const __m256 w, const __m256 h) {
    const __m256 step_top = _mm256_sub_ps(t10.a, t00.a);
    const __m256 step_bottom = _mm256_sub_ps(t11.a, t01.a);
    const __m256 top = _mm256_fmadd_ps(step_top, fx, t00.a);
    const __m256 bottom = _mm256_fmadd_ps(step_bottom, fx, t01.a);
    const __m256 step_x = _mm256_fmadd_ps(_mm256_sub_ps(step_bottom, step_top), fy, step_top);
    const __m256 step_y = _mm256_sub_ps(bottom, top);
    return {_mm256_fmadd_ps(step_y, fy, top), _mm256_mul_ps(step_x, w), _mm256_mul_ps(step_y, h)};
}

// sum + s * weight, channel by channel
__always_inline void add_weighted(texel8_t *sum, const texel8_t &s, const __m256 weight) {
    sum->r = _mm256_fmadd_ps(s.r, weight, sum->r);
    sum->g = _mm256_fmadd_ps(s.g, weight, sum->g);
    sum->b = _mm256_fmadd_ps(s.b, weight, sum->b);
}

__always_inline void add_weighted(alpha8_t *sum, const alpha8_t &s, const __m256 weight) {
    sum->a = _mm256_fmadd_ps(s.a, weight, sum->a);
}

__always_inline void add_weighted(alpha_slope8_t *sum, const alpha_slope8_t &s, const __m256 weight) {
    sum->a = _mm256_fmadd_ps(s.a, weight, sum->a);
    sum->da_du = _mm256_fmadd_ps(s.da_du, weight, sum->da_du);
    sum->da_dv = _mm256_fmadd_ps(s.da_dv, weight, sum->da_dv);
}

__always_inline void set_zero(texel8_t *t) {
    t->r = t->g = t->b = _mm256_setzero_ps();
}

__always_inline void set_zero(alpha8_t *t) {
    t->a = _mm256_setzero_ps();
}

__always_inline void set_zero(alpha_slope8_t *t) {
    t->a = t->da_du = t->da_dv = _mm256_setzero_ps();
}

// slopes along u and v times these, the color and the alpha have none
__always_inline void scale_slopes(texel8_t *, const __m256 /* u */, const __m256 /* v */) {}
__always_inline void scale_slopes(alpha8_t *, const __m256 /* u */, const __m256 /* v */) {}
__always_inline void scale_slopes(alpha_slope8_t *t, const __m256 u, const __m256 v) {
    t->da_du = _mm256_mul_ps(t->da_du, u);
    t->da_dv = _mm256_mul_ps(t->da_dv, v);
}

/**
 * @brief unpacks the texels first and second in a row
 * @param apart second isn't first + 1 in all lanes, some are at an edge
 */
template <typename Texel>
__always_inline void fetch_two(const texture_t &t, const __m256i row, const __m256i first, const __m256i second, const bool apart, Texel *a, Texel *b) {
    if (apart) {
        *a = unpack<Texel>(openrast::simd::load8(t.texels.data(), _mm256_add_epi32(row, first)));
        *b = unpack<Texel>(openrast::simd::load8(t.texels.data(), _mm256_add_epi32(row, second)));
    } else {
        const openrast::simd::two8_t two = openrast::simd::load8_twice(t.texels.data(), _mm256_add_epi32(row, first));
        *a = unpack<Texel>(two.first);
        *b = unpack<Texel>(two.second);
    }
}

} // namespace texture_detail

/**
 * @brief u - floor(u), the texture repeats. nan and infinity become 0, the result is in [0, 1]
 */
__always_inline __m256 texture_wrap(const __m256 u) {
    // max gives its second operand for nan
    return _mm256_max_ps(_mm256_sub_ps(u, _mm256_floor_ps(u)), _mm256_setzero_ps());
}

/**
 * @param u, v from texture_wrap()
 * @tparam Texel texel8_t for the color, alpha8_t for the alpha, alpha_slope8_t for the alpha and its slope
 */
template <typename Texel = texel8_t>
__always_inline Texel texture_sample_nearest(const texture_t &t, const __m256 u, const __m256 v) {
    using namespace texture_detail;
    const __m256i w = _mm256_set1_epi32(t.level_width[0]);
    const __m256i h = _mm256_set1_epi32(t.level_height[0]);
    const __m256i one = _mm256_set1_epi32(1);

    // u = 1 can come out of the wrap, the clamp keeps it on the last texel
    const __m256i x = clamp_index(_mm256_cvttps_epi32(_mm256_mul_ps(u, _mm256_cvtepi32_ps(w))), _mm256_sub_epi32(w, one));
    const __m256i y = clamp_index(_mm256_cvttps_epi32(_mm256_mul_ps(v, _mm256_cvtepi32_ps(h))), _mm256_sub_epi32(h, one));
    return true_size(unpack<Texel>(openrast::simd::load8(t.texels.data(), _mm256_add_epi32(_mm256_mullo_epi32(y, w), x))));
}

namespace texture_detail {

/**
 * @brief blends the 4 texels around (u, v), wherever they are. see texture_sample_bilinear()
 * @param w, h the size of the mip level of each lane
 * @param offset where its texels begin
 * @return the channels as unpack() has them
 */
template <typename Texel, bool Repeats>
__always_inline Texel blend_around(const texture_t &t, const __m256 u, const __m256 v, const __m256i w, const __m256i h, const __m256i offset) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i w_last = _mm256_sub_epi32(w, one);
    const __m256i h_last = _mm256_sub_epi32(h, one);

    // texel centers are at +0.5, so the 4 texels around x are floor(x - 0.5) and the one after it
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 w_float = _mm256_cvtepi32_ps(w);
    const __m256 h_float = _mm256_cvtepi32_ps(h);
    const __m256 x = _mm256_fmsub_ps(u, w_float, half);
    const __m256 y = _mm256_fmsub_ps(v, h_float, half);
    const __m256 x_floor = _mm256_floor_ps(x);
    const __m256 y_floor = _mm256_floor_ps(y);
    const __m256 fx = _mm256_sub_ps(x, x_floor);
    const __m256 fy = _mm256_sub_ps(y, y_floor);

    // x0 is in [-1, w - 1]: -1 wraps to the last texel, the right neighbour w wraps to 0. where nothing repeats they stay
    // what they are until they get clamped
    __m256i around_x = w, around_y = h;
    if constexpr (!Repeats) {
        if (t.sampler.wrap_u != WRAP_REPEAT) around_x = zero;
        if (t.sampler.wrap_v != WRAP_REPEAT) around_y = zero;
    }
    __m256i x0 = _mm256_cvttps_epi32(x_floor);
    __m256i y0 = _mm256_cvttps_epi32(y_floor);
    x0 = _mm256_add_epi32(x0, _mm256_and_si256(around_x, _mm256_cmpgt_epi32(zero, x0)));
    y0 = _mm256_add_epi32(y0, _mm256_and_si256(around_y, _mm256_cmpgt_epi32(zero, y0)));
    __m256i x1 = _mm256_add_epi32(x0, one);
    __m256i y1 = _mm256_add_epi32(y0, one);
    x1 = _mm256_sub_epi32(x1, _mm256_and_si256(around_x, _mm256_cmpgt_epi32(x1, w_last)));
    y1 = _mm256_sub_epi32(y1, _mm256_and_si256(around_y, _mm256_cmpgt_epi32(y1, h_last)));

    // whatever the input was, every index stays inside its level
    x0 = clamp_index(x0, w_last);
    x1 = clamp_index(x1, w_last);
    y0 = clamp_index(y0, h_last);
    y1 = clamp_index(y1, h_last);

    const __m256i row0 = _mm256_add_epi32(offset, _mm256_mullo_epi32(y0, w));
    const __m256i row1 = _mm256_add_epi32(offset, _mm256_mullo_epi32(y1, w));
    // two texels next to each other are one load, which is what all lanes have nearly everywhere
    const bool apart = !openrast::simd::all_lanes(_mm256_cmpgt_epi32(x1, x0));
    Texel t00, t10, t01, t11;
    fetch_two(t, row0, x0, x1, apart, &t00, &t10);
    fetch_two(t, row1, x0, x1, apart, &t01, &t11);
    return blend4(t00, t10, t01, t11, fx, fy, w_float, h_float);
}

/**
 * @brief blend_around() kept out of line, for the few pixels that need it
 */
template <typename Texel, bool Repeats>
__attribute__((noinline)) Texel blend_around_call(const texture_t &t, const __m256 u, const __m256 v, const __m256i w, const __m256i h, const __m256i offset) {
    return blend_around<Texel, Repeats>(t, u, v, w, h, offset);
}

/**
 * @brief the same with the mip level of each lane
 */
template <typename Texel, bool Repeats>
__attribute__((noinline)) Texel blend_in_levels(const texture_t &t, const __m256 u, const __m256 v, const __m256i level) {
    return blend_around<Texel, Repeats>(t, u, v, lookup_level(t.level_width, level), lookup_level(t.level_height, level), lookup_level(t.level_offset, level));
}

/**
 * @brief blend_around() when all lanes have the same level, which is nearly always so: they are pixels next to each other.
 *        where also none of the texels is past an edge, they need no wrapping, and those of the second row are just one
 *        row further on. the result has the same bits
 */
template <typename Texel, bool Repeats>
__always_inline Texel blend_in_level(const texture_t &t, const __m256 u, const __m256 v, const int level) {
    const int32_t width = t.level_width[level], height = t.level_height[level];
    const __m256i w = _mm256_set1_epi32(width);
    const __m256i h = _mm256_set1_epi32(height);
    const auto any_place = [&] { return blend_around_call<Texel, Repeats>(t, u, v, w, h, _mm256_set1_epi32(t.level_offset[level])); };
    // two texels next to each other are never both inside
    if (__builtin_expect(width == 1 || height == 1, 0)) return any_place();

    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 w_float = _mm256_cvtepi32_ps(w);
    const __m256 h_float = _mm256_cvtepi32_ps(h);
    const __m256 x = _mm256_fmsub_ps(u, w_float, half);
    const __m256 y = _mm256_fmsub_ps(v, h_float, half);
    // rounds towards 0, which is down unless they are negative
    const __m256i x0 = _mm256_cvttps_epi32(x);
    const __m256i y0 = _mm256_cvttps_epi32(y);

    // a sign bit where x or y is left of or above the first center, or x0 + 1 or y0 + 1 past the last texel. what is no number
    // or too big for an int became INT_MIN, which gives one too
    const __m256i right = _mm256_sub_epi32(_mm256_set1_epi32(width - 2), x0);
    const __m256i below = _mm256_sub_epi32(_mm256_set1_epi32(height - 2), y0);
    const __m256 past = _mm256_or_ps(_mm256_or_ps(x, y), _mm256_castsi256_ps(_mm256_or_si256(right, below)));
    if (__builtin_expect(_mm256_movemask_ps(past) != 0, 0)) return any_place();

    const __m256 fx = _mm256_sub_ps(x, _mm256_cvtepi32_ps(x0));
    const __m256 fy = _mm256_sub_ps(y, _mm256_cvtepi32_ps(y0));
    openrast::simd::indexes8_t index;
    openrast::simd::store_indexes(_mm256_add_epi32(_mm256_mullo_epi32(y0, w), x0), &index);
    const uint32_t *texels = t.texels.data() + t.level_offset[level];
    const openrast::simd::two8_t top = openrast::simd::load8_twice(texels, index);
    const openrast::simd::two8_t bottom = openrast::simd::load8_twice(texels + width, index);
    return blend4(unpack<Texel>(top.first), unpack<Texel>(top.second), unpack<Texel>(bottom.first), unpack<Texel>(bottom.second), fx, fy, w_float, h_float);
}

/**
 * @brief texture_sample_trilinear() with the channels as unpack() has them
 */
template <typename Texel, bool Repeats>
__always_inline Texel blend_levels(const texture_t &t, const __m256 u, const __m256 v, __m256 lod) {
    // max returns its second operand for nan, so a nan lod becomes 0
    lod = _mm256_min_ps(_mm256_max_ps(lod, _mm256_setzero_ps()), _mm256_set1_ps(static_cast<float>(t.levels - 1)));
    const __m256i level0 = _mm256_cvttps_epi32(lod);
    const __m256 fraction = _mm256_sub_ps(lod, _mm256_cvtepi32_ps(level0));
    // in the last level and where the texture is magnified there is nothing to blend with
    const bool two = _mm256_movemask_ps(_mm256_cmp_ps(fraction, _mm256_setzero_ps(), _CMP_GT_OQ)) != 0;

    const __m128i first = _mm256_castsi256_si128(level0);
    if (__builtin_expect(openrast::simd::all_lanes(_mm256_cmpeq_epi32(level0, _mm256_broadcastd_epi32(first))), 1)) {
        const int level = _mm_cvtsi128_si32(first);
        const Texel near = blend_in_level<Texel, Repeats>(t, u, v, level);
        if (!two) return near;
        return lerp(near, blend_in_level<Texel, Repeats>(t, u, v, level + 1), fraction);
    }
    const Texel near = blend_in_levels<Texel, Repeats>(t, u, v, level0);
    if (!two) return near;
    const __m256i level1 = _mm256_min_epi32(_mm256_add_epi32(level0, _mm256_set1_epi32(1)), _mm256_set1_epi32(t.levels - 1));
    return lerp(near, blend_in_levels<Texel, Repeats>(t, u, v, level1), fraction);
}

} // namespace texture_detail

/**
 * @brief blends the 4 texels around (u, v) of the mip level of each lane
 * @param u, v from texture_wrap()
 * @param level per lane, in [0, t.levels)
 * @tparam Repeats what comes after the texels at one edge are those at the other one. false = only along the axes where
 *         t.sampler repeats, else they are followed by themselves
 */
template <typename Texel = texel8_t, bool Repeats = true>
__always_inline Texel texture_sample_bilinear(const texture_t &t, const __m256 u, const __m256 v, const __m256i level) {
    return texture_detail::true_size(texture_detail::blend_in_levels<Texel, Repeats>(t, u, v, level));
}

/**
 * @brief the same with one level for all lanes, with less work
 * @param level in [0, t.levels)
 */
template <typename Texel = texel8_t, bool Repeats = true>
__always_inline Texel texture_sample_bilinear(const texture_t &t, const __m256 u, const __m256 v, const int level) {
    return texture_detail::true_size(texture_detail::blend_in_level<Texel, Repeats>(t, u, v, level));
}

/**
 * @brief log2 for positive normal x, less than 0.001 off and exact for powers of two, plenty for picking mip levels
 */
__always_inline __m256 fast_log2(const __m256 x) {
    const __m256i bits = _mm256_castps_si256(x);
    const __m256 exponent = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127)));
    // mantissa as 1 + f with f in [0, 1). the cubic is the best one through log2(1) = 0 and log2(2) = 1,
    // so the octaves join up without a step
    const __m256 f = _mm256_sub_ps(
        _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000))),
        _mm256_set1_ps(1.0f));
    __m256 p = _mm256_fmadd_ps(f, _mm256_set1_ps(0.15689319f), _mm256_set1_ps(-0.57889319f));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.422f));
    return _mm256_fmadd_ps(f, p, exponent);
}

/**
 * @brief the mip level whose texels are about one pixel big: log2 of how many level 0 texels one pixel step covers,
 *        along the screen axis where that is more
 * @param dudx etc how much u and v change from one pixel to the next
 */
__always_inline __m256 texture_lod(const texture_t &t, const __m256 dudx, const __m256 dvdx, const __m256 dudy, const __m256 dvdy) {
    const __m256 w = _mm256_set1_ps(static_cast<float>(t.width));
    const __m256 h = _mm256_set1_ps(static_cast<float>(t.height));
    const __m256 ax = _mm256_mul_ps(dudx, w);
    const __m256 ay = _mm256_mul_ps(dvdx, h);
    const __m256 bx = _mm256_mul_ps(dudy, w);
    const __m256 by = _mm256_mul_ps(dvdy, h);
    const __m256 length_x = _mm256_fmadd_ps(ax, ax, _mm256_mul_ps(ay, ay));
    const __m256 length_y = _mm256_fmadd_ps(bx, bx, _mm256_mul_ps(by, by));

    // log2 of the length is half the log2 of the squared length
    return _mm256_mul_ps(fast_log2(_mm256_max_ps(length_x, length_y)), _mm256_set1_ps(0.5f));
}

/**
 * @brief bilinear in the two levels around lod, blended by its fraction. below 0 the texture is magnified
 *        and only level 0 is used
 * @tparam Repeats see texture_sample_bilinear()
 */
template <typename Texel = texel8_t, bool Repeats = true>
__always_inline Texel texture_sample_trilinear(const texture_t &t, const __m256 u, const __m256 v, const __m256 lod) {
    return texture_detail::true_size(texture_detail::blend_levels<Texel, Repeats>(t, u, v, lod));
}

/**
 * @brief how anisotropic filtering samples a pixel: count trilinear samples at lod, spread along the axis
 */
struct anisotropy8_t {
    __m256 count;          // a whole number from 1 to TEXTURE_MAX_ANISOTROPY
    __m256 lod;
    __m256 axis_u, axis_v; // the long axis of the footprint in u and v, 0 where the footprint isn't finite
};

/**
 * @brief a pixel covers an ellipse of the texture, long and thin where the surface is seen at a grazing angle. its
 *        long axis gets count = long / short samples, rounded up and at most TEXTURE_MAX_ANISOTROPY, each from the
 *        level that fits one part of the axis, but not smaller than the short axis
 * @param dudx etc how much u and v change from one pixel to the next
 */
__always_inline anisotropy8_t texture_anisotropy(const texture_t &t, const __m256 dudx, const __m256 dvdx, const __m256 dudy,
                                                 const __m256 dvdy) {
    // the two axes in texels, as texture_lod() has them
    const __m256 w = _mm256_set1_ps(static_cast<float>(t.width));
    const __m256 h = _mm256_set1_ps(static_cast<float>(t.height));
    const __m256 ax = _mm256_mul_ps(dudx, w);
    const __m256 ay = _mm256_mul_ps(dvdx, h);
    const __m256 bx = _mm256_mul_ps(dudy, w);
    const __m256 by = _mm256_mul_ps(dvdy, h);
    const __m256 length_x = _mm256_fmadd_ps(ax, ax, _mm256_mul_ps(ay, ay));
    const __m256 length_y = _mm256_fmadd_ps(bx, bx, _mm256_mul_ps(by, by));
    const __m256 major = _mm256_max_ps(length_x, length_y);
    const __m256 minor = _mm256_min_ps(length_x, length_y);

    // 0 / 0 gives nan, which max turns into 1 (it returns its second operand); a footprint that is infinite or nan
    // anywhere gets one sample, where the pixel is
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 finite = _mm256_cmp_ps(_mm256_add_ps(length_x, length_y), _mm256_set1_ps(INFINITY), _CMP_LT_OQ);
    __m256 count = _mm256_ceil_ps(_mm256_sqrt_ps(_mm256_div_ps(major, minor)));
    count = _mm256_min_ps(_mm256_max_ps(count, one), _mm256_set1_ps(static_cast<float>(TEXTURE_MAX_ANISOTROPY)));
    count = _mm256_blendv_ps(one, count, finite);

    // with one sample it is texture_lod()
    const __m256 part = _mm256_max_ps(_mm256_div_ps(major, _mm256_mul_ps(count, count)), minor);
    const __m256 lod = _mm256_mul_ps(fast_log2(part), _mm256_set1_ps(0.5f));

    const __m256 x_is_major = _mm256_cmp_ps(length_x, length_y, _CMP_GE_OQ);
    return {count, lod, _mm256_and_ps(_mm256_blendv_ps(dudy, dudx, x_is_major), finite),
            _mm256_and_ps(_mm256_blendv_ps(dvdy, dvdx, x_is_major), finite)};
}

namespace texture_detail {

/**
 * @return the most samples one of the lanes takes
 */
__always_inline int most_samples(const __m256 count) {
    __m256 most = _mm256_max_ps(count, _mm256_permute2f128_ps(count, count, 1));
    most = _mm256_max_ps(most, _mm256_shuffle_ps(most, most, _MM_SHUFFLE(1, 0, 3, 2)));
    most = _mm256_max_ps(most, _mm256_shuffle_ps(most, most, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<int>(_mm256_cvtss_f32(most));
}

/**
 * @brief averages the samples along the long axis of a footprint
 * @param samples from most_samples()
 * @param sample gives the one at an offset from the middle, from -1/2 to 1/2 of the axis
 */
template <typename Texel, typename Sample>
__always_inline Texel average_along(const __m256 count, const int samples, const Sample &sample) {
    // lanes with fewer samples than the others give the extra ones no weight
    const __m256 weight = _mm256_div_ps(_mm256_set1_ps(1.0f), count);
    const __m256 half = _mm256_set1_ps(0.5f);
    Texel sum;
    set_zero(&sum);
    for (int i = 0; i < samples; ++i) {
        const __m256 index = _mm256_set1_ps(static_cast<float>(i));
        const __m256 lane_weight = _mm256_and_ps(weight, _mm256_cmp_ps(index, count, _CMP_LT_OQ));
        add_weighted(&sum, sample(_mm256_fmsub_ps(_mm256_add_ps(index, half), weight, half)), lane_weight);
    }
    return sum;
}

} // namespace texture_detail

/**
 * @brief anisotropic filtering: trilinear blurs along the short axis of the footprint because it picks its level
 *        for the long one. this takes the samples texture_anisotropy() says along the long axis instead, sample i of
 *        N in the middle of the i-th of N equal parts, and averages them. where N is 1 it is the same as
 *        texture_sample_trilinear() with texture_lod()
 * @param u, v from texture_wrap()
 * @param dudx etc how much u and v change from one pixel to the next
 */
template <typename Texel = texel8_t>
__always_inline Texel texture_sample_anisotropic(const texture_t &t, const __m256 u, const __m256 v, const __m256 dudx, const __m256 dvdx,
                                                 const __m256 dudy, const __m256 dvdy) {
    const anisotropy8_t a = texture_anisotropy(t, dudx, dvdx, dudy, dvdy);
    const int samples = texture_detail::most_samples(a.count);
    if (samples <= 1) return texture_sample_trilinear<Texel>(t, u, v, a.lod);
    return texture_detail::true_size(texture_detail::average_along<Texel>(a.count, samples, [&](const __m256 offset) {
        return texture_detail::blend_levels<Texel, true>(t, texture_wrap(_mm256_fmadd_ps(offset, a.axis_u, u)), texture_wrap(_mm256_fmadd_ps(offset, a.axis_v, v)), a.lod);
    }));
}

namespace texture_detail {

/**
 * @brief texture_sample_anisotropic() kept out of line: it is big, and inlined into the textured shaders it would make
 *        their fill loop slower with the other filters too
 */
__attribute__((noinline)) inline texel8_t sample_anisotropic(const texture_t &t, const __m256 u, const __m256 v, const __m256 *ddx,
                                                             const __m256 *ddy) {
    return texture_sample_anisotropic(t, u, v, ddx[0], ddx[1], ddy[0], ddy[1]);
}

/**
 * @brief a coordinate moved to where a sampler wants the texture to be looked up
 */
struct moved8_t {
    __m256 at;    // from 0 to 1
    __m256 slope; // how fast it changes with the coordinate
};

/**
 * @param u any numbers
 * @param wrap along this axis
 * @param size how many texels level 0 has along it
 * @param pixel null, or for blocky textures how much u changes from one pixel to the next
 */
__always_inline moved8_t move_coordinate(__m256 u, const texture_wrap_t wrap, const float size, const __m256 *pixel) {
    const __m256 zero = _mm256_setzero_ps(), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f);
    __m256 slope = one;
    if (pixel) {
        // bilinear filtering goes from one texel to the next all the way between their centers. here it only gets to do that
        // on the pixel around the border between them, so nothing flickers, and stays at a center everywhere else. where a
        // pixel is as wide as a texel that is the same
        const __m256 texels = _mm256_set1_ps(size);
        const __m256 x = _mm256_mul_ps(u, texels);
        const __m256 border = _mm256_floor_ps(_mm256_add_ps(x, half));
        const __m256 width = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(*pixel, texels), _mm256_set1_ps(1e-6f)), one);
        const __m256 away = _mm256_div_ps(_mm256_sub_ps(x, border), width);
        const __m256 step = _mm256_min_ps(_mm256_max_ps(away, _mm256_set1_ps(-0.5f)), half);
        u = _mm256_div_ps(_mm256_add_ps(border, step), texels);
        // where a pixel is as wide as a texel it moves everywhere, whatever rounding does right between two borders
        const __m256 moves = _mm256_or_ps(_mm256_cmp_ps(step, away, _CMP_EQ_OQ), _mm256_cmp_ps(width, one, _CMP_EQ_OQ));
        slope = _mm256_and_ps(_mm256_div_ps(one, width), moves);
    }

    if (wrap == WRAP_REPEAT) return {texture_wrap(u), slope};
    if (wrap == WRAP_CLAMP) return {_mm256_min_ps(_mm256_max_ps(u, zero), one), slope}; // max gives its second operand for nan
    // from 0 to 2, the second half goes back
    const __m256 share = texture_wrap(_mm256_mul_ps(u, half));
    const __m256 twice = _mm256_add_ps(share, share);
    const __m256 back = _mm256_cmp_ps(twice, one, _CMP_GT_OQ);
    return {_mm256_blendv_ps(twice, _mm256_sub_ps(_mm256_set1_ps(2.0f), twice), back), _mm256_xor_ps(slope, _mm256_and_ps(back, _mm256_set1_ps(-0.0f)))};
}

/**
 * @brief texture_sample() for a texture whose sampler isn't plain. kept out of line, few have one
 */
template <typename Texel>
__attribute__((noinline)) Texel sample_moved(const texture_t &t, const texture_filter_t filter, const __m256 u, const __m256 v, const __m256 *ddx,
                                             const __m256 *ddy) {
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    anisotropy8_t footprint = {one, zero, zero, zero};
    if (filter == FILTER_ANISOTROPIC) footprint = texture_anisotropy(t, ddx[0], ddx[1], ddy[0], ddy[1]);

    const bool blocky = t.sampler.blocky && filter != FILTER_NEAREST;
    __m256 pixel[2] = {zero, zero};
    if (blocky) {
        // of the long axis each sample only stands for one part
        const __m256 part = _mm256_div_ps(one, footprint.count);
        const __m256 rest = _mm256_fnmadd_ps(part, part, one);
        const __m256 axis[2] = {footprint.axis_u, footprint.axis_v};
        for (int i = 0; i < 2; ++i) {
            const __m256 all = _mm256_fmadd_ps(ddx[i], ddx[i], _mm256_mul_ps(ddy[i], ddy[i]));
            pixel[i] = _mm256_sqrt_ps(_mm256_max_ps(_mm256_fnmadd_ps(_mm256_mul_ps(axis[i], axis[i]), rest, all), zero));
        }
    }
    const auto at = [&](const __m256 at_u, const __m256 at_v, const auto &look_up) {
        const moved8_t x = move_coordinate(at_u, t.sampler.wrap_u, static_cast<float>(t.width), blocky ? &pixel[0] : nullptr);
        const moved8_t y = move_coordinate(at_v, t.sampler.wrap_v, static_cast<float>(t.height), blocky ? &pixel[1] : nullptr);
        Texel texel = look_up(x.at, y.at);
        scale_slopes(&texel, x.slope, y.slope);
        return texel;
    };

    if (filter == FILTER_NEAREST) return at(u, v, [&](const __m256 x, const __m256 y) { return texture_sample_nearest<Texel>(t, x, y); });
    if (filter == FILTER_BILINEAR) {
        return at(u, v, [&](const __m256 x, const __m256 y) { return texture_sample_bilinear<Texel, false>(t, x, y, 0); });
    }
    if (filter == FILTER_TRILINEAR) {
        const __m256 lod = texture_lod(t, ddx[0], ddx[1], ddy[0], ddy[1]);
        return at(u, v, [&](const __m256 x, const __m256 y) { return texture_sample_trilinear<Texel, false>(t, x, y, lod); });
    }
    return average_along<Texel>(footprint.count, most_samples(footprint.count), [&](const __m256 offset) {
        return at(_mm256_fmadd_ps(offset, footprint.axis_u, u), _mm256_fmadd_ps(offset, footprint.axis_v, v),
                  [&](const __m256 x, const __m256 y) { return texture_sample_trilinear<Texel, false>(t, x, y, footprint.lod); });
    });
}

} // namespace texture_detail

/**
 * @brief a texture at (u, v) with any filter, as its sampler says
 * @param u, v any numbers, 0 and 1 are the edges of the texture
 * @param ddx, ddy how much u and v change from one pixel to the next one to the right, and from one row to the next
 * @tparam Texel texel8_t for the color, alpha8_t for the alpha, alpha_slope8_t for the alpha and its slope
 * @note there is one filter for a whole frame and nearly all textures repeat, so the branches always go the same way
 */
template <typename Texel = texel8_t>
__always_inline Texel texture_sample(const texture_t &t, const texture_filter_t filter, const __m256 u, const __m256 v, const __m256 *ddx,
                                     const __m256 *ddy) {
    // 1 x 1, what triangles without a texture (or without a normal map) have in a mesh where others have one
    if (t.levels == 1) return texture_detail::true_size(texture_detail::unpack<Texel>(_mm256_set1_epi32(static_cast<int>(t.texels[0]))));
    if (__builtin_expect(!t.sampler.is_plain(), 0)) return texture_detail::sample_moved<Texel>(t, filter, u, v, ddx, ddy);
    const __m256 x = texture_wrap(u), y = texture_wrap(v);
    if (filter == FILTER_TRILINEAR) return texture_sample_trilinear<Texel>(t, x, y, texture_lod(t, ddx[0], ddx[1], ddy[0], ddy[1]));
    if (filter == FILTER_ANISOTROPIC) {
        if constexpr (std::is_same_v<Texel, texel8_t>) {
            return texture_detail::sample_anisotropic(t, x, y, ddx, ddy);
        } else {
            return texture_sample_anisotropic<Texel>(t, x, y, ddx[0], ddx[1], ddy[0], ddy[1]);
        }
    }
    if (filter == FILTER_BILINEAR) return texture_sample_bilinear<Texel>(t, x, y, 0);
    return texture_sample_nearest<Texel>(t, x, y);
}

} // namespace openrast
