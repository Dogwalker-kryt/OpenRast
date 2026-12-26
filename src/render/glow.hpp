#pragma once

/**
 * @file
 * @brief how bright a pixel really is, kept in the byte of it that nothing else uses, and the glow made from that
 */

#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../rasterizer/always_inline.h"
#include "../rasterizer/colors.h"

namespace openrast {

class thread_pool_t;

// the highest byte of a pixel is 255 when the screen can show all of its light. every step below that means 2^(1 / 64) times as
// much light in its brightest channel (with straight lines between the powers of 2). the lowest one, for all that is even
// brighter, is almost 16 times: more than that would only make small highlights flicker
constexpr int GLOW_STEP_BITS = 17; // the bits of a float's mantissa that are left out

/**
 * @brief puts how bright 8 pixels are into them
 * @param pixels packed ARGB, with an A of 255
 * @param peak the light of the brightest channel, 1 = as bright as the screen gets
 * @param on -1 in every lane, or 0: then the pixels stay as they are
 */
__always_inline __m256i keep_brightness(const __m256i pixels, const __m256 peak, const __m256i on) {
    const __m256i above = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_castps_si256(peak), _mm256_castps_si256(_mm256_set1_ps(1.0f))), GLOW_STEP_BITS);
    const __m256i steps = _mm256_and_si256(_mm256_min_epi32(_mm256_max_epi32(above, _mm256_setzero_si256()), _mm256_set1_epi32(255)), on);
    return _mm256_xor_si256(pixels, _mm256_slli_epi32(steps, 24)); // 255 ^ steps is 255 - steps
}

/**
 * @brief how many of these steps 8 pixels are brighter than the screen, and what is between two of them
 * @param peak see keep_brightness()
 */
__always_inline __m256 brightness_steps(const __m256 peak) {
    const __m256i above = _mm256_sub_epi32(_mm256_castps_si256(peak), _mm256_castps_si256(_mm256_set1_ps(1.0f)));
    const __m256 steps = _mm256_mul_ps(_mm256_cvtepi32_ps(above), _mm256_set1_ps(1.0f / (1 << GLOW_STEP_BITS)));
    return _mm256_min_ps(_mm256_max_ps(steps, _mm256_setzero_ps()), _mm256_set1_ps(255.0f));
}

/**
 * @brief how bright 8 pixels are: 1 for those the screen can show, up to 16
 */
__always_inline __m256 brightness_of(const __m256i pixels) {
    const __m256i steps = _mm256_xor_si256(_mm256_srli_epi32(pixels, 24), _mm256_set1_epi32(255));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(steps, GLOW_STEP_BITS), _mm256_castps_si256(_mm256_set1_ps(1.0f))));
}

/**
 * @brief whether some of 8 pixels are too bright for the screen
 */
__always_inline bool any_too_bright(const __m256i pixels) {
    return _mm256_testc_si256(pixels, _mm256_set1_epi32(static_cast<int>(0xFF000000u))) == 0;
}

/**
 * @brief what add_glow() needs from picture to picture, kept so that it doesn't allocate every time
 */
struct glow_buffers_t {
    std::vector<float> texels;  // of all sizes of the picture, one after another
    std::vector<float> between; // two rows of texels for every strip of the picture
    std::vector<uint8_t> found; // for every strip whether something too bright is in it
    std::vector<float> lines;   // a row of texels for every thread
    std::vector<uint8_t> lit;   // and a bit for each of these texels
};

/**
 * @brief spreads the light that is too bright for the screen over the pixels around, and gives all of them an A of 255 again
 * @param pixels ARGB, width * height, see keep_brightness()
 * @param strength how much of that light goes to other places, 0 to 1
 */
void add_glow(color_t *pixels, uint32_t width, uint32_t height, float strength, thread_pool_t *pool, glow_buffers_t *buffers);

} // namespace openrast
