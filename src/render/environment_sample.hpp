#pragma once

/**
 * @file
 * @brief looking up 8 directions at a time in an environment
 */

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

__always_inline rgb8_t rgb9e5_unpack8(const __m256i t) {
    const __m256i mask = _mm256_set1_epi32(0x1FF);
    // 2^(exponent - 15 - 9), its bits put together
    const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_srli_epi32(t, 27), _mm256_set1_epi32(127 - 24)), 23));
    return {
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(t, mask)), scale),
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(t, 9), mask)), scale),
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(t, 18), mask)), scale)
    };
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
 * @param level per lane, from 0 to levels - 1
 */
__always_inline rgb8_t octahedral_sample_level(const octahedral_map_t &map, const __m256 u, const __m256 v, const __m256i level) {
    const __m256i size = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(map.level_size)), level);
    const __m256i offset = _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(map.level_offset)), level);
    const __m256 size_float = _mm256_cvtepi32_ps(size);

    // the border moves everything 1 texel, and texel centers are at +0.5
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 x = _mm256_fmadd_ps(u, size_float, half);
    const __m256 y = _mm256_fmadd_ps(v, size_float, half);
    const __m256 x_floor = _mm256_floor_ps(x);
    const __m256 y_floor = _mm256_floor_ps(y);
    const __m256 fx = _mm256_sub_ps(x, x_floor);
    const __m256 fy = _mm256_sub_ps(y, y_floor);

    const __m256i stride = _mm256_add_epi32(size, _mm256_set1_epi32(2));
    const __m256i i00 = _mm256_add_epi32(_mm256_add_epi32(offset, _mm256_mullo_epi32(_mm256_cvttps_epi32(y_floor), stride)),
                                         _mm256_cvttps_epi32(x_floor));
    const __m256i i01 = _mm256_add_epi32(i00, stride);
    const int *texels = reinterpret_cast<const int *>(map.texels.data());
    const rgb8_t t00 = rgb9e5_unpack8(_mm256_i32gather_epi32(texels, i00, 4));
    const rgb8_t t10 = rgb9e5_unpack8(_mm256_i32gather_epi32(texels + 1, i00, 4));
    const rgb8_t t01 = rgb9e5_unpack8(_mm256_i32gather_epi32(texels, i01, 4));
    const rgb8_t t11 = rgb9e5_unpack8(_mm256_i32gather_epi32(texels + 1, i01, 4));
    return rgb_lerp(rgb_lerp(t00, t10, fx), rgb_lerp(t01, t11, fx), fy);
}

/**
 * @brief trilinear, bilinear in the two levels around lod, blended
 * @param lod per lane, clamped to the levels the map has, nan counts as 0
 */
__always_inline rgb8_t octahedral_sample(const octahedral_map_t &map, const __m256 x, const __m256 y, const __m256 z, const __m256 lod) {
    __m256 u, v;
    octahedral_uv(x, y, z, &u, &v);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(lod, _mm256_setzero_ps()), _mm256_set1_ps(static_cast<float>(map.levels - 1)));
    const __m256 floor = _mm256_floor_ps(clamped);
    const __m256i level0 = _mm256_cvttps_epi32(floor);
    const __m256i level1 = _mm256_min_epi32(_mm256_add_epi32(level0, _mm256_set1_epi32(1)), _mm256_set1_epi32(map.levels - 1));
    return rgb_lerp(octahedral_sample_level(map, u, v, level0), octahedral_sample_level(map, u, v, level1), _mm256_sub_ps(clamped, floor));
}

/**
 * @brief what 8 surfaces reflect of the environment, looking in the mirror directions (x, y, z)
 * @param roughness from 0 to 1
 */
__always_inline rgb8_t environment_reflection(const environment_t &environment, const __m256 x, const __m256 y, const __m256 z, const __m256 roughness) {
    return octahedral_sample(environment.reflections, x, y, z, _mm256_mul_ps(roughness, _mm256_set1_ps(static_cast<float>(ENVIRONMENT_LEVELS - 1))));
}

/**
 * @brief the light on 8 surfaces with the normals (x, y, z), see environment_t::irradiance
 */
__always_inline rgb8_t environment_irradiance(const environment_t &environment, const __m256 x, const __m256 y, const __m256 z) {
    __m256 u, v;
    octahedral_uv(x, y, z, &u, &v);
    return octahedral_sample_level(environment.irradiance, u, v, _mm256_setzero_si256());
}

} // namespace openrast
