#pragma once

/**
 * @file
 * @brief looking up 8 directions at a time in an environment
 */

#include "../rasterizer/simd/loads.hpp"
#include "environment.hpp"
#include <immintrin.h>

namespace openrast {

/**
 * @brief 8 linear colors
 */
struct rgb8_t {
    __m256 r, g, b;
};

/**
 * @brief where 8 directions are in an octahedral map, u and v from 0 to 1
 * @param x, y, z any length but 0. nan and lengths of 0 give some place inside the map
 */
__always_inline void octahedral_uv(const __m256 x, const __m256 y, const __m256 z, __m256 *u, __m256 *v) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 ax = _mm256_andnot_ps(sign, x);
    const __m256 ay = _mm256_andnot_ps(sign, y);
    const __m256 az = _mm256_andnot_ps(sign, z);

    // onto the octahedron |x| + |y| + |z| = 1, seen from above its upper half fills the diamond in the middle
    const __m256 inverse = _mm256_div_ps(one, _mm256_add_ps(_mm256_add_ps(ax, ay), az));
    const __m256 px = _mm256_mul_ps(x, inverse);
    const __m256 pz = _mm256_mul_ps(z, inverse);
    // the lower half folds outwards over the diamond's edges into the corners of the square
    const __m256 fold_x = _mm256_or_ps(_mm256_sub_ps(one, _mm256_andnot_ps(sign, pz)), _mm256_and_ps(sign, x));
    const __m256 fold_z = _mm256_or_ps(_mm256_sub_ps(one, _mm256_andnot_ps(sign, px)), _mm256_and_ps(sign, z));
    const __m256 qx = _mm256_blendv_ps(px, fold_x, y);
    const __m256 qz = _mm256_blendv_ps(pz, fold_z, y);

    // max(nan, 0) is 0
    const auto clamp = [&](const __m256 q) { return _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(q, half, half), _mm256_setzero_ps()), one); };
    *u = clamp(qx);
    *v = clamp(qz);
}

/**
 * @brief 8 texels of an octahedral map. green and blue stay where they are in a texel, 2^9 and 2^18 times as large as they
 *        should be, until octahedral_true_size(): that saves shifting them, and blending them gives the same bits
 */
__always_inline rgb8_t octahedral_unpack(const __m256i t) {
    const auto channel = [t](const int mask) { return _mm256_cvtepi32_ps(_mm256_and_si256(t, _mm256_set1_epi32(mask))); };
    // 2^(exponent - 15 - 9), its bits put together
    const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_srli_epi32(t, 27), _mm256_set1_epi32(127 - 24)), 23));
    return {_mm256_mul_ps(channel(0x1FF), scale), _mm256_mul_ps(channel(0x1FF << 9), scale), _mm256_mul_ps(channel(0x1FF << 18), scale)};
}

__always_inline rgb8_t octahedral_true_size(const rgb8_t &c) {
    return {c.r, _mm256_mul_ps(c.g, _mm256_set1_ps(1.0f / (1 << 9))), _mm256_mul_ps(c.b, _mm256_set1_ps(1.0f / (1 << 18)))};
}

__always_inline rgb8_t rgb_lerp(const rgb8_t &a, const rgb8_t &b, const __m256 f) {
    return {
        _mm256_fmadd_ps(_mm256_sub_ps(b.r, a.r), f, a.r),
        _mm256_fmadd_ps(_mm256_sub_ps(b.g, a.g), f, a.g),
        _mm256_fmadd_ps(_mm256_sub_ps(b.b, a.b), f, a.b)
    };
}

/**
 * @brief bilinear in one level
 * @param u, v from octahedral_uv()
 * @param size of the level
 * @param index gets the first of the 4 texels around each place, counted from the first one of the level
 * @param fx, fy get how far the place is from that one to the next ones
 */
__always_inline void octahedral_texels(const __m256 u, const __m256 v, const __m256i size, __m256i *index, __m256 *fx, __m256 *fy) {
    // the border moves everything 1 texel, and texel centers are at +0.5. nothing is negative, so this rounds down
    const __m256 size_float = _mm256_cvtepi32_ps(size);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 x = _mm256_fmadd_ps(u, size_float, half);
    const __m256 y = _mm256_fmadd_ps(v, size_float, half);
    const __m256i column = _mm256_cvttps_epi32(x);
    const __m256i row = _mm256_cvttps_epi32(y);
    *fx = _mm256_sub_ps(x, _mm256_cvtepi32_ps(column));
    *fy = _mm256_sub_ps(y, _mm256_cvtepi32_ps(row));
    *index = _mm256_add_epi32(_mm256_mullo_epi32(row, _mm256_add_epi32(size, _mm256_set1_epi32(2))), column);
}

/**
 * @brief bilinear in one level
 * @param u, v from octahedral_uv()
 * @param level per lane, from 0 to levels - 1
 * @return the color before octahedral_true_size()
 */
__always_inline rgb8_t octahedral_sample_level(const octahedral_map_t &map, const __m256 u, const __m256 v, const __m256i level) {
    const __m256i size = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(map.level_size)), level);
    const __m256i offset = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(map.level_offset)), level);
    __m256i index;
    __m256 fx, fy;
    octahedral_texels(u, v, size, &index, &fx, &fy);
    const auto row = [&](const __m256i start) {
        const openrast::simd::two8_t two = openrast::simd::load8_twice(map.texels.data(), _mm256_add_epi32(start, index));
        return rgb_lerp(octahedral_unpack(two.first), octahedral_unpack(two.second), fx);
    };
    return rgb_lerp(row(offset), row(_mm256_add_epi32(_mm256_add_epi32(offset, size), _mm256_set1_epi32(2))), fy);
}

/**
 * @brief the same with one level for all lanes, with less work
 */
__always_inline rgb8_t octahedral_sample_level(const octahedral_map_t &map, const __m256 u, const __m256 v, const int level) {
    const int32_t size = map.level_size[level];
    __m256i index;
    __m256 fx, fy;
    octahedral_texels(u, v, _mm256_set1_epi32(size), &index, &fx, &fy);
    openrast::simd::indexes8_t places;
    openrast::simd::store_indexes(index, &places);
    const auto row = [&](const uint32_t *texels) {
        const openrast::simd::two8_t two = openrast::simd::load8_twice(texels, places);
        return rgb_lerp(octahedral_unpack(two.first), octahedral_unpack(two.second), fx);
    };
    const uint32_t *texels = map.texels.data() + map.level_offset[level];
    return rgb_lerp(row(texels), row(texels + size + 2), fy);
}

/**
 * @brief trilinear, bilinear in the two levels around lod, blended
 * @param lod per lane, clamped to the levels the map has, nan counts as 0
 * @param one_lod all lanes have the same one, which is less work. the result has the same bits
 */
__always_inline rgb8_t octahedral_sample(const octahedral_map_t &map, const __m256 x, const __m256 y, const __m256 z, const __m256 lod, const bool one_lod = false) {
    __m256 u, v;
    octahedral_uv(x, y, z, &u, &v);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(lod, _mm256_setzero_ps()), _mm256_set1_ps(static_cast<float>(map.levels - 1)));
    const __m256i level0 = _mm256_cvttps_epi32(clamped);
    const __m256 fraction = _mm256_sub_ps(clamped, _mm256_cvtepi32_ps(level0));
    if (one_lod) {
        const int level = _mm_cvtsi128_si32(_mm256_castsi256_si128(level0));
        const rgb8_t near = octahedral_sample_level(map, u, v, level);
        if (_mm256_cvtss_f32(fraction) == 0.0f) return octahedral_true_size(near); // the last level too
        return octahedral_true_size(rgb_lerp(near, octahedral_sample_level(map, u, v, level + 1), fraction));
    }
    const __m256i level1 = _mm256_min_epi32(_mm256_add_epi32(level0, _mm256_set1_epi32(1)), _mm256_set1_epi32(map.levels - 1));
    return octahedral_true_size(rgb_lerp(octahedral_sample_level(map, u, v, level0), octahedral_sample_level(map, u, v, level1), fraction));
}

/**
 * @brief what 8 surfaces reflect of the environment, looking in the mirror directions (x, y, z)
 * @param roughness from 0 to 1
 * @param one_roughness it is the same for all 8, which is less work
 */
__always_inline rgb8_t environment_reflection(const environment_t &environment, const __m256 x, const __m256 y, const __m256 z, const __m256 roughness,
                                              const bool one_roughness = false) {
    const __m256 lod = _mm256_mul_ps(roughness, _mm256_set1_ps(static_cast<float>(ENVIRONMENT_LEVELS - 1)));
    return octahedral_sample(environment.reflections, x, y, z, lod, one_roughness);
}

/**
 * @brief the light on 8 surfaces with the normals (x, y, z), see environment_t::irradiance
 */
__always_inline rgb8_t environment_irradiance(const environment_t &environment, const __m256 x, const __m256 y, const __m256 z) {
    __m256 u, v;
    octahedral_uv(x, y, z, &u, &v);
    return octahedral_true_size(octahedral_sample_level(environment.irradiance, u, v, 0));
}

} // namespace openrast
