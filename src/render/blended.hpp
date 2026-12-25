#pragma once

/**
 * @file
 * @brief drawing what can be seen through: glass, smoke, things that fade away. their triangles come after everything solid, tile by tile.
 *        every pixel collects its layers in any order (layers.hpp), and mixes them once all of them are there. only for the files that
 *        compile these draws (renderer_blended*.cpp)
 * @note where a layer is solid after all, a leaf for example whose texture only fades at its edge, it writes its depth right away.
 *       what comes later and is behind it doesn't become a layer then, which saves its color. the picture is the same without that
 */

#include "renderer_detail.hpp"

namespace openrast::render_detail {

// a layer hides everything from this alpha on, so that rounding doesn't make solid things see-through
constexpr float SOLID_ALPHA = 1.0f - 1.0f / 1024.0f;
// and it is left out below that one: even the brightest light that a pixel can hold wouldn't show
constexpr float LEAST_ALPHA = 1e-5f;

/**
 * @brief makes layers of the pixels of Shader instead of drawing them
 * @tparam ALPHA which varying has the alpha of the vertices
 */
template <typename Shader, int ALPHA>
struct blended_shader_t {
    static constexpr bool LAYERS = true;
    static constexpr bool WINS_TIES = true;
    static constexpr int DERIVATIVES = openrast::simd::shader_derivatives<Shader>::count; // those of u and v
    static constexpr int DERIVATIVE_FIRST = openrast::simd::shader_derivatives<Shader>::first;

    Shader shader;
    tile_layers_t *layers;
    const texture_t *texture; // null when it has no alpha
    texture_filter_t filter;

    // what lies right on top of something solid can be seen
    __always_inline __m256i wins_tie(int32_t, int32_t, int) const { return _mm256_set1_epi32(-1); }

    /**
     * @return where nothing can be seen through it
     */
    template <int S>
    __always_inline __m256i add_layer(const __m256 *var, const __m256 *ddx, const __m256 *ddy, const __m256 w, const int32_t x, const int32_t y, const __m256i any,
                                   const __m256i *pass, const __m256 *z) const {
        __m256 alpha = var[ALPHA];
        if constexpr (DERIVATIVES > 0) {
            if (texture) alpha = _mm256_mul_ps(alpha, alpha_at(*texture, var[DERIVATIVE_FIRST], var[DERIVATIVE_FIRST + 1], ddx, ddy, filter));
        }
        const __m256 solid = _mm256_cmp_ps(alpha, _mm256_set1_ps(SOLID_ALPHA), _CMP_GE_OQ);
        alpha = _mm256_blendv_ps(alpha, _mm256_set1_ps(1.0f), solid);
        __m256i some = _mm256_and_si256(any, _mm256_castps_si256(_mm256_cmp_ps(alpha, _mm256_set1_ps(LEAST_ALPHA), _CMP_GE_OQ)));
        if (_mm256_testz_si256(some, some)) return some;

        constexpr bool COLLECTS = openrast::simd::shader_collect<Shader>::value;
        if (__builtin_expect(layers->full(x, y, some), 0)) {
            if constexpr (COLLECTS) shader.collector->flush();
            some = layers->make_room<S>(x, y, some, pass, z);
            if constexpr (COLLECTS) shader.collector->move_to(layers->colors());
            if (_mm256_testz_si256(some, some)) return some;
        }
        const __m256i hides = _mm256_and_si256(some, _mm256_castps_si256(solid));

        if constexpr (COLLECTS) {
            const auto mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(some)));
            if (mask != 0xFF) {
                shader.shade_later(var, ddx, ddy, w, x, y, mask, layers->add<S>(x, y, some, pass, z, alpha, nullptr));
                return hides;
            }
        }
        __m256i color;
        if constexpr (openrast::simd::shader_position<Shader>::value) {
            color = shader.shade(var, ddx, ddy, w, x, y);
        } else if constexpr (DERIVATIVES > 0) {
            color = shader.shade(var, ddx, ddy);
        } else {
            color = shader.shade(var);
        }
        layers->add<S>(x, y, some, pass, z, alpha, &color);
        return hides;
    }
};

/**
 * @brief a policy that makes layers of what Policy draws
 */
template <typename Policy>
struct blended_policy_t {
    static constexpr int N = Policy::N + 1; // the last one is the alpha
    Policy policy;
    texture_filter_t filter;
    tile_layers_t *layers = nullptr; // those of the tile

    __always_inline void load(const frame_t &frame, const uint32_t vertex, const float facing, float *out) const {
        policy.load(frame, vertex, facing, out);
        out[N - 1] = frame.mesh->alphas[vertex];
    }

    __always_inline void copy(const float *var, const float facing, float *out) const {
        policy.copy(var, facing, out);
        out[N - 1] = var[N - 1];
    }

    __always_inline auto shader(const frame_t &frame, const size_t triangle, const float facing) const {
        using shader_t = std::decay_t<decltype(policy.shader(frame, triangle, facing))>;
        const texture_t *texture = nullptr;
        if constexpr (openrast::simd::shader_derivatives<shader_t>::count > 0) {
            texture = &frame.mesh->textures[frame.mesh->triangle_textures[triangle]];
            if (!texture->see_through) texture = nullptr;
        }
        return blended_shader_t<shader_t, N - 1>{policy.shader(frame, triangle, facing), layers, texture, filter};
    }
};

/**
 * @brief what is the same for all tiles of a draw with layers
 */
struct mixing_t {
    bool light;           // mix the light there was before the tone mapping of SHADE_PBR, not what can be seen on the screen
    bool keep_brightness; // see keep_brightness()
};

/**
 * @brief mixes the layers of a tile into the pixels behind them, from the farthest to the nearest, afterwards there are none any more
 * @return the pixels that had some
 */
pixel_rect_t mix_layers(const frame_t &frame, const mixing_t &mixing, tile_layers_t *layers);

/**
 * @brief draws the see-through triangles in a tile, at least one
 * @param msaa the sample planes when frame.samples > 1, else null
 * @param scratch of the thread that calls it
 */
template <typename Policy>
void draw_tile_blended(const frame_t &frame, const blended_policy_t<Policy> &policy, const mixing_t &mixing, const std::vector<bin_chunk_t> &chunks,
                       const size_t chunk_count, const tile_grid_t &grid, const size_t tile, msaa_buffers_t *msaa, tile_scratch_t *scratch) {
    const pixel_rect_t rect = grid.tile_rect(tile);
    if (msaa) {
        uint8_t &state = msaa->tiles[tile];
        if (state != TILE_DRAWN) materialize_samples(frame, rect, static_cast<tile_samples_t>(state), msaa->clear_color);
        state = TILE_DRAWN;
    }

    const tile_view_t view = {&chunks, chunk_count, tile, rect, 0, false};
    tile_layers_t &layers = scratch->layers;
    layers.begin(rect, frame.samples);
    blended_policy_t<Policy> with_layers = policy;
    with_layers.layers = &layers;
    if constexpr (policy_collects<Policy>::value) {
        typename Policy::collector_t collector(*policy.policy.pbr, layers.colors());
        with_layers.policy.collector = &collector;
        draw_tile_in_order(frame, with_layers, view, nullptr);
        collector.flush();
    } else {
        draw_tile_in_order(frame, with_layers, view, nullptr);
    }

    const pixel_rect_t drawn = mix_layers(frame, mixing, &layers);
    if (msaa && drawn.min_x <= drawn.max_x) resolve_samples(frame, drawn);
}

/**
 * @brief draws the see-through triangles of frame.mesh with the colors that Policy gives them, always tile by tile
 */
template <typename Policy>
void draw_layers(const blended_draw_t &d, const Policy &policy) {
    const mixing_t mixing = {d.pbr != nullptr, d.keep_brightness};
    const blended_policy_t<Policy> blended = {policy, d.filter};
    render_state_t &state = *d.state;
    const size_t chunk_count = state.bin(*d.frame, blended, *d.grid);
    state.draw_used_tiles(*d.frame, *d.grid, [&](const size_t tile, const unsigned thread) {
        draw_tile_blended(*d.frame, blended, mixing, state.chunks, chunk_count, *d.grid, tile, d.samples, &state.tile_scratch[thread]);
    });
}

} // namespace openrast::render_detail
