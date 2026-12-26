/**
 * @file
 * @brief the parts of drawing see-through triangles that don't depend on how they are shaded, compiled only once: the buffers of the
 *        layers, and mixing them
 */

#include "blended.hpp"

#include "tone.hpp"

namespace openrast::render_detail {

void tile_layers_t::make_planes(const int room, const int samples) {
    const auto bigger = [room](auto &buffer, const int from_room, const int parts, const int old_parts) {
        using number_t = std::decay_t<decltype(buffer[0])>;
        const size_t part = static_cast<size_t>(room) * PLANE, old_part = static_cast<size_t>(from_room) * PLANE;
        std::unique_ptr<number_t[]> to(new number_t[static_cast<size_t>(parts) * part]);
        for (int i = 0; i < old_parts; ++i) std::copy_n(buffer.get() + static_cast<size_t>(i) * old_part, old_part, to.get() + static_cast<size_t>(i) * part);
        buffer = std::move(to);
    };
    bigger(colors_, room_, 1, 1);
    bigger(alphas_, room_, 1, 1);
    bigger(depths_, room_, samples, samples_);
    room_ = room;
    samples_ = samples;
}

namespace {

/**
 * @brief 8 pixels before something see-through gets in front of them
 */
struct behind8_t {
    rgb8_t light; // before the tone mapping of SHADE_PBR
    rgb8_t rest;  // the colors less what the tone mapping makes of that light: other kinds of shading have some that it never makes
    // how much of a pixel shows that light, the rest of it is dark. it is less than 1 where a pixel looks darker than something as bright
    // as it says: it is the average of a lamp and what is next to it, or of some of its samples
    __m256 share;
    bool partly; // some of them show less than all of it
};

/**
 * @brief the light of 8 pixels before the tone mapping of SHADE_PBR
 * @param more also gets the other things, null for a layer
 * @note a pixel that doesn't say how bright it is counts as at most as bright as the screen
 */
__always_inline rgb8_t light_from(const __m256i pixels, behind8_t *more) {
    const __m256 one = _mm256_set1_ps(1.0f), start = _mm256_set1_ps(TONE_START), zero = _mm256_setzero_ps();
    const rgb8_t colors = colors_of(pixels);
    rgb8_t shown = to_linear(colors);
    if (more) *more = {shown, {zero, zero, zero}, one, false};
    // the tone mapping leaves everything as it is that isn't bright
    __m256 brightest = peak_of(shown);
    const __m256 at_least = brightness_of(pixels);
    const __m256 knows = _mm256_cmp_ps(at_least, one, _CMP_GT_OQ);
    const __m256 bright = _mm256_or_ps(_mm256_cmp_ps(brightest, start, _CMP_GT_OQ), knows);
    if (__builtin_expect(_mm256_movemask_ps(bright) == 0, 1)) return shown;

    // it is somewhere between two steps, in the middle of them it is never far off
    __m256 known = _mm256_or_ps(at_least, _mm256_castsi256_ps(_mm256_set1_epi32(1 << (GLOW_STEP_BITS - 1))));
    if (more) {
        const __m256 partly = _mm256_and_ps(knows, _mm256_cmp_ps(brightest, _mm256_mul_ps(tone_peak(known), _mm256_set1_ps(0.95f)), _CMP_LT_OQ));
        if (__builtin_expect(_mm256_movemask_ps(partly) != 0, 0)) {
            // as if the lamp was white at first, that is already close
            const __m256 looks = _mm256_max_ps(peak_of(colors), _mm256_set1_ps(1.0f / 255.0f));
            const __m256 share = _mm256_min_ps(_mm256_div_ps(looks, linear_to_srgb(tone_peak(_mm256_div_ps(known, looks)))), one);
            more->share = _mm256_blendv_ps(one, share, partly);
            more->partly = true;
            const __m256 whole = _mm256_div_ps(one, more->share);
            known = _mm256_mul_ps(known, whole);
            shown = to_linear(times(colors, whole));
            brightest = peak_of(shown);
        }
    }
    const __m256 guess = _mm256_min_ps(tone_peak_back(_mm256_min_ps(_mm256_max_ps(brightest, start), _mm256_set1_ps(0.999f))), one);
    const __m256 peak = _mm256_blendv_ps(guess, known, knows);
    const __m256 as_bright = _mm256_div_ps(tone_peak(peak), _mm256_max_ps(brightest, _mm256_set1_ps(1e-4f)));
    const rgb8_t before = tone_map_back(times(shown, as_bright), peak);
    const auto choose = [&](const __m256 a, const __m256 b) { return _mm256_blendv_ps(a, b, bright); };
    const rgb8_t light = {choose(shown.r, before.r), choose(shown.g, before.g), choose(shown.b, before.b)};
    if (more) {
        const rgb8_t again = tone_map<false>(light);
        more->light = light;
        more->rest = {_mm256_sub_ps(shown.r, again.r), _mm256_sub_ps(shown.g, again.g), _mm256_sub_ps(shown.b, again.b)};
    }
    return light;
}

/**
 * @brief mixes the layers of 8 pixels, sorted from the farthest to the nearest, into what is behind them
 * @tparam LIGHT, UNLIT see mixing_t
 * @param pixels as they are
 * @param glow -1 in every lane, or 0: the pixels don't say how bright they are, see keep_brightness()
 */
template <bool LIGHT, bool UNLIT>
__always_inline __m256i mix(const __m256i pixels, const __m256i *color, const __m256 *alpha, const int count, const __m256i glow) {
    const __m256 one = _mm256_set1_ps(1.0f);
    // exactly what is there with an alpha of 0, and exactly the layer with one of 1
    const auto towards = [](const __m256 from, const __m256 to, const __m256 share, const __m256 rest) { return _mm256_fmadd_ps(to, share, _mm256_mul_ps(from, rest)); };
    const auto to_srgb = [](const rgb8_t &c) { return rgb8_t{linear_to_srgb(c.r), linear_to_srgb(c.g), linear_to_srgb(c.b)}; };
    // their alpha has no meaning without the glow, whoever cleared them can have put anything there
    const __m256i no_alpha = _mm256_andnot_si256(glow, _mm256_set1_epi32(static_cast<int>(0xFF000000u)));
    const __m256i behind = _mm256_or_si256(pixels, no_alpha);

    if constexpr (LIGHT) {
        behind8_t start;
        rgb8_t light = light_from(behind, &start);
        __m256 through = one;                          // how much can still be seen of what was there
        __m256i as_it_is = _mm256_setzero_si256();     // the color of the nearest layer, where that is solid
        __m256 is_solid = _mm256_setzero_ps();
        // what can be seen of unlit layers. their color is no light: the screen shall show just that, so it goes past the tone mapping
        rgb8_t unlit = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int i = 0; i < count; ++i) {
            rgb8_t layer = light_from(color[i], nullptr);
            const __m256 left = _mm256_sub_ps(one, alpha[i]);
            __m256i pixel = color[i];
            if constexpr (UNLIT) {
                const __m256i is_unlit = _mm256_cmpeq_epi32(_mm256_srli_epi32(pixel, 24), _mm256_setzero_si256());
                const __m256 mask = _mm256_castsi256_ps(is_unlit);
                const rgb8_t c = to_linear(colors_of(pixel));
                unlit = {towards(unlit.r, _mm256_and_ps(mask, c.r), alpha[i], left), towards(unlit.g, _mm256_and_ps(mask, c.g), alpha[i], left),
                         towards(unlit.b, _mm256_and_ps(mask, c.b), alpha[i], left)};
                layer = {_mm256_andnot_ps(mask, layer.r), _mm256_andnot_ps(mask, layer.g), _mm256_andnot_ps(mask, layer.b)};
                pixel = _mm256_or_si256(pixel, _mm256_slli_epi32(is_unlit, 24));
            }
            light = {towards(light.r, layer.r, alpha[i], left), towards(light.g, layer.g, alpha[i], left), towards(light.b, layer.b, alpha[i], left)};
            through = _mm256_mul_ps(through, left);
            const __m256 solid = _mm256_cmp_ps(alpha[i], one, _CMP_GE_OQ);
            is_solid = _mm256_blendv_ps(is_solid, solid, _mm256_cmp_ps(alpha[i], _mm256_setzero_ps(), _CMP_GT_OQ));
            as_it_is = _mm256_blendv_epi8(as_it_is, pixel, _mm256_castps_si256(solid));
        }
        __m256 peak = peak_of(light);
        rgb8_t shown = light;
        if (_mm256_movemask_ps(_mm256_cmp_ps(peak, _mm256_set1_ps(TONE_START), _CMP_GT_OQ)) != 0) shown = tone_map<false>(light);
        shown = plus(shown, times(start.rest, through));
        // both together can be more than the screen has
        const auto with_unlit = [&](const rgb8_t &c) {
            if constexpr (!UNLIT) return c;
            else return rgb8_t{_mm256_min_ps(_mm256_add_ps(c.r, unlit.r), one), _mm256_min_ps(_mm256_add_ps(c.g, unlit.g), one), _mm256_min_ps(_mm256_add_ps(c.b, unlit.b), one)};
        };
        rgb8_t colors = to_srgb(with_unlit(shown));
        if (__builtin_expect(start.partly, 0)) {
            // the dark part of a pixel has the same layers in front of it, and nothing behind them
            const auto without = [&](const __m256 all, const __m256 there) { return _mm256_max_ps(_mm256_fnmadd_ps(there, through, all), _mm256_setzero_ps()); };
            const rgb8_t dark = {without(light.r, start.light.r), without(light.g, start.light.g), without(light.b, start.light.b)};
            const rgb8_t dark_colors = to_srgb(with_unlit(tone_map<false>(dark)));
            const __m256 left = _mm256_sub_ps(one, start.share);
            colors = {towards(dark_colors.r, colors.r, start.share, left), towards(dark_colors.g, colors.g, start.share, left), towards(dark_colors.b, colors.b, start.share, left)};
            peak = towards(peak_of(dark), peak, start.share, left);
        }
        const __m256i mixed = keep_brightness(pack_rgb(colors.r, colors.g, colors.b), peak, glow);
        // turned into light and back, the color of something solid could be another one by a step
        return _mm256_blendv_epi8(mixed, _mm256_or_si256(as_it_is, no_alpha), _mm256_castps_si256(is_solid));
    } else {
        rgb8_t sum = colors_of(behind);
        for (int i = 0; i < count; ++i) {
            const rgb8_t layer = colors_of(color[i]);
            const __m256 left = _mm256_sub_ps(one, alpha[i]);
            sum = {towards(sum.r, layer.r, alpha[i], left), towards(sum.g, layer.g, alpha[i], left), towards(sum.b, layer.b, alpha[i], left)};
        }
        __m256i mixed = pack_rgb(sum.r, sum.g, sum.b);
        if (__builtin_expect(any_too_bright(behind), 0)) {
            __m256 brightness = brightness_of(behind);
            for (int i = 0; i < count; ++i) brightness = towards(brightness, one, alpha[i], _mm256_sub_ps(one, alpha[i]));
            mixed = keep_brightness(mixed, brightness, _mm256_set1_epi32(-1));
        }
        return mixed;
    }
}

/**
 * @brief the layers of 8 pixels at one of their samples. those that a pixel doesn't have there are infinitely far away and hide nothing
 */
struct sample_layers_t {
    __m256i color[MOST_LAYERS];
    __m256 alpha[MOST_LAYERS], depth[MOST_LAYERS];

    /**
     * @brief the farthest ones first. where two are equally far away the one that came later stays on top
     */
    __always_inline void sort(const int count) {
        // often most of them are in order already, and behind the last two that change places all of them are
        for (int last = count - 1, turned = 0; last > 0; last = turned) {
            turned = 0;
            for (int i = 0; i < last; ++i) {
                const __m256 turn = _mm256_cmp_ps(depth[i], depth[i + 1], _CMP_LT_OQ);
                if (_mm256_testz_ps(turn, turn)) continue;
                turned = i;
                const auto swap = [turn](__m256 &p, __m256 &q) {
                    const __m256 old = p;
                    p = _mm256_blendv_ps(p, q, turn);
                    q = _mm256_blendv_ps(q, old, turn);
                };
                swap(depth[i], depth[i + 1]);
                swap(alpha[i], alpha[i + 1]);
                const __m256i old = color[i];
                color[i] = _mm256_blendv_epi8(color[i], color[i + 1], _mm256_castps_si256(turn));
                color[i + 1] = _mm256_blendv_epi8(color[i + 1], old, _mm256_castps_si256(turn));
            }
        }
    }

    __always_inline bool looks_like(const sample_layers_t &other, const int count) const {
        __m256i differs = _mm256_setzero_si256();
        for (int i = 0; i < count; ++i) {
            const __m256i alphas = _mm256_xor_si256(_mm256_castps_si256(alpha[i]), _mm256_castps_si256(other.alpha[i]));
            differs = _mm256_or_si256(differs, _mm256_or_si256(alphas, _mm256_xor_si256(color[i], other.color[i])));
        }
        return _mm256_testz_si256(differs, differs) != 0;
    }
};

template <int S, bool LIGHT, bool UNLIT>
pixel_rect_t mix_all(const frame_t &frame, const bool keep_brightness, tile_layers_t *layers) {
    using openrast::simd::store_lanes, openrast::simd::load_lanes;
    const openrast::simd::sample_target_t &target = frame.target;
    const pixel_rect_t &rect = layers->rect();
    const __m256i glow = _mm256_set1_epi32(keep_brightness ? -1 : 0);
    const __m256 infinity = _mm256_set1_ps(INFINITY);

    pixel_rect_t all = EMPTY_RECT;
    __m256i color[MOST_LAYERS];
    __m256 alpha[MOST_LAYERS];
    sample_layers_t samples[S > 1 ? 2 : 1]; // the last one that got mixed, and the next one
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        const uint64_t columns = layers->take_row(y);
        if (columns == 0) continue;
        grow_rect(all, {rect.min_x + __builtin_ctzll(columns), y, rect.min_x + 63 - __builtin_clzll(columns), y});
        for (int32_t column = 0; column < 64; column += 8) {
            if ((columns >> column & 0xFF) == 0) continue;
            const int32_t x = rect.min_x + column;
            const __m256i counts = layers->take_counts(x, y);
            const bool whole = x + 7 <= rect.max_x;
            const size_t index = static_cast<size_t>(y) * target.stride + static_cast<size_t>(x);

            int count = 0;
            for (__m256i there; count < MOST_LAYERS; ++count) {
                there = _mm256_cmpgt_epi32(counts, _mm256_set1_epi32(count));
                if (_mm256_testz_si256(there, there)) break;
                color[count] = layers->color(x, y, count);
                alpha[count] = _mm256_and_ps(layers->alpha(x, y, count), _mm256_castsi256_ps(there));
            }

            sample_layers_t *now = &samples[0], *before = nullptr;
            __m256i behind_before = _mm256_setzero_si256(), mixed = behind_before;
            for (int s = 0; s < S; ++s) {
                __m256 covered = _mm256_setzero_ps();
                for (int i = 0; i < count; ++i) {
                    const __m256 depth = layers->depth(x, y, i, s);
                    const __m256 there = _mm256_and_ps(_mm256_cmp_ps(alpha[i], _mm256_setzero_ps(), _CMP_GT_OQ), _mm256_cmp_ps(depth, infinity, _CMP_LT_OQ));
                    now->color[i] = color[i];
                    now->alpha[i] = _mm256_and_ps(alpha[i], there);
                    now->depth[i] = _mm256_blendv_ps(infinity, depth, there);
                    covered = _mm256_or_ps(covered, there);
                }
                if (_mm256_testz_ps(covered, covered)) continue;
                now->sort(count);

                const size_t plane = static_cast<size_t>(s) * target.plane + index;
                const __m256i mask = _mm256_castps_si256(covered);
                const __m256i behind = load_lanes(target.color + plane, mask, whole);
                // away from the edges all samples of a pixel have the same layers in front of the same thing
                const __m256i other = _mm256_xor_si256(behind, behind_before);
                if (!before || !_mm256_testz_si256(other, other) || !now->looks_like(*before, count)) {
                    mixed = mix<LIGHT, UNLIT>(behind, now->color, now->alpha, count, glow);
                    behind_before = behind;
                    before = now;
                    if constexpr (S > 1) now = now == &samples[0] ? &samples[1] : &samples[0];
                }
                store_lanes(target.color + plane, mask, mixed, whole);
            }
        }
    }
    return all;
}

template <int S>
pixel_rect_t mix_samples(const frame_t &frame, const mixing_t &mixing, tile_layers_t *layers) {
    if (mixing.unlit) return mix_all<S, true, true>(frame, mixing.keep_brightness, layers);
    return mixing.light ? mix_all<S, true, false>(frame, mixing.keep_brightness, layers) : mix_all<S, false, false>(frame, mixing.keep_brightness, layers);
}

} // namespace

pixel_rect_t mix_layers(const frame_t &frame, const mixing_t &mixing, tile_layers_t *layers) {
    return frame.samples == 1 ? mix_samples<1>(frame, mixing, layers) : mix_samples<openrast::simd::MSAA_SAMPLES>(frame, mixing, layers);
}

} // namespace openrast::render_detail
