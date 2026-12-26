#pragma once

/**
 * @file
 * @brief the tone mapping of SHADE_PBR, which turns light of any brightness into what a screen can show, and the way back
 */

#include <immintrin.h>

#include "environment_sample.hpp"
#include "srgb.hpp"

namespace openrast {

// tone_map() leaves light below the first one as it is, the second one is what there is left for all that is brighter
constexpr float TONE_START = 0.8f - 0.04f, TONE_ROOM = 1.0f - TONE_START;
constexpr float TONE_WHITER = 0.15f; // how quickly bright colors fade to white

/**
 * @brief how bright tone_map() makes the brightest channel
 * @param peak the light in it, at least TONE_START
 */
__always_inline __m256 tone_peak(const __m256 peak) {
    return _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_div_ps(_mm256_set1_ps(TONE_ROOM * TONE_ROOM), _mm256_add_ps(peak, _mm256_set1_ps(TONE_ROOM - TONE_START))));
}

/**
 * @brief squeezes light of any brightness into 0 to 1 (the PBR neutral tone mapper of the Khronos group). colors up to
 *        about 0.8 stay what they are, brighter ones come closer and closer to 1 and lose some of their color
 * @tparam Surface less the 0.04 that every surface mirrors: a base color looks on the screen like it was chosen. the sky
 *         isn't a surface, without that it would be too dark
 * @note nan becomes 0, infinity white
 */
template <bool Surface = true>
__always_inline rgb8_t tone_map(const rgb8_t &in) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const auto clean = [](const __m256 v) { return _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1e6f)); };
    __m256 r = clean(in.r), g = clean(in.g), b = clean(in.b);

    if constexpr (Surface) {
        const __m256 darkest = _mm256_min_ps(r, _mm256_min_ps(g, b));
        const __m256 toe = _mm256_fnmadd_ps(_mm256_mul_ps(darkest, _mm256_set1_ps(6.25f)), darkest, darkest);
        const __m256 offset = _mm256_blendv_ps(_mm256_set1_ps(0.04f), toe, _mm256_cmp_ps(darkest, _mm256_set1_ps(0.08f), _CMP_LT_OQ));
        r = _mm256_sub_ps(r, offset);
        g = _mm256_sub_ps(g, offset);
        b = _mm256_sub_ps(b, offset);
    }

    // above TONE_START the brightest channel approaches 1, the others keep their share of it, then fade to white
    const __m256 start = _mm256_set1_ps(TONE_START);
    const __m256 peak = _mm256_max_ps(r, _mm256_max_ps(g, b));
    const __m256 is_bright = _mm256_cmp_ps(peak, start, _CMP_GE_OQ);
    // below TONE_START the divisions could be by 0, their result isn't used there
    const __m256 bright = _mm256_max_ps(peak, start);
    const __m256 new_peak = tone_peak(bright);
    const __m256 scale = _mm256_div_ps(new_peak, bright);
    const __m256 keep = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(TONE_WHITER), _mm256_sub_ps(bright, new_peak), one));
    const __m256 white = _mm256_mul_ps(new_peak, _mm256_sub_ps(one, keep));
    const __m256 share = _mm256_mul_ps(scale, keep);
    const auto squeeze = [&](const __m256 v) { return _mm256_blendv_ps(v, _mm256_fmadd_ps(v, share, white), is_bright); };
    return {squeeze(r), squeeze(g), squeeze(b)};
}

/**
 * @brief 8 pixels as the screen shows them
 */
struct developed8_t {
    rgb8_t colors; // sRGB, from 0 to 1
    __m256 peak;   // the light of the brightest channel, 1 = as bright as the screen gets
};

/**
 * @param light linear
 * @tparam Surface see tone_map()
 */
template <bool Surface>
__always_inline developed8_t develop(const rgb8_t &light, const float exposure) {
    const __m256 e = _mm256_set1_ps(exposure);
    const rgb8_t exposed = {_mm256_mul_ps(light.r, e), _mm256_mul_ps(light.g, e), _mm256_mul_ps(light.b, e)};
    const rgb8_t mapped = tone_map<Surface>(exposed);
    // max(nan, 0) is 0
    const auto clean = [](const __m256 v) { return _mm256_max_ps(v, _mm256_setzero_ps()); };
    return {{linear_to_srgb(mapped.r), linear_to_srgb(mapped.g), linear_to_srgb(mapped.b)},
            _mm256_max_ps(clean(exposed.r), _mm256_max_ps(clean(exposed.g), clean(exposed.b)))};
}

/**
 * @brief the way back from tone_peak()
 * @param shown at least TONE_START and less than 1
 */
__always_inline __m256 tone_peak_back(const __m256 shown) {
    const __m256 left = _mm256_sub_ps(_mm256_set1_ps(1.0f), shown);
    return _mm256_sub_ps(_mm256_div_ps(_mm256_set1_ps(TONE_ROOM * TONE_ROOM), left), _mm256_set1_ps(TONE_ROOM - TONE_START));
}

/**
 * @brief the light that tone_map<false>() made these colors of
 * @param shown linear, from 0 to 1
 * @param peak how bright the brightest channel was, at least TONE_START
 */
__always_inline rgb8_t tone_map_back(const rgb8_t &shown, const __m256 peak) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 new_peak = tone_peak(peak);
    const __m256 more = _mm256_fmadd_ps(_mm256_set1_ps(TONE_WHITER), _mm256_sub_ps(peak, new_peak), one); // 1 / keep there
    const __m256 white = _mm256_mul_ps(new_peak, _mm256_sub_ps(one, _mm256_div_ps(one, more)));
    const __m256 scale = _mm256_mul_ps(_mm256_div_ps(peak, new_peak), more);
    const auto spread = [&](const __m256 v) { return _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, white), scale), _mm256_setzero_ps()); };
    return {spread(shown.r), spread(shown.g), spread(shown.b)};
}

__always_inline rgb8_t times(const rgb8_t &c, const __m256 v) { return {_mm256_mul_ps(c.r, v), _mm256_mul_ps(c.g, v), _mm256_mul_ps(c.b, v)}; }
__always_inline rgb8_t plus(const rgb8_t &a, const rgb8_t &b) { return {_mm256_add_ps(a.r, b.r), _mm256_add_ps(a.g, b.g), _mm256_add_ps(a.b, b.b)}; }
__always_inline __m256 peak_of(const rgb8_t &c) { return _mm256_max_ps(c.r, _mm256_max_ps(c.g, c.b)); }
__always_inline rgb8_t to_linear(const rgb8_t &c) { return {srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)}; }

/**
 * @brief 8 pixels as sRGB values from 0 to 1
 */
__always_inline rgb8_t colors_of(const __m256i pixels) {
    const __m256i low = _mm256_set1_epi32(0xFF);
    const __m256 scale = _mm256_set1_ps(1.0f / 255.0f);
    const auto channel = [&](const __m256i v) { return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(v, low)), scale); };
    return {channel(_mm256_srli_epi32(pixels, 16)), channel(_mm256_srli_epi32(pixels, 8)), channel(pixels)};
}

} // namespace openrast
