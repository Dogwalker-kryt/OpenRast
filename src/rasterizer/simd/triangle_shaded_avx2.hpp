#pragma once

/**
 * @file
 * @brief the rasterizer of renderer_t: exact edge functions, the top left rule, depth test, perspective correct varyings and their derivatives,
 *        with one sample per pixel or 4x msaa
 */

#include "../Framebuffer/Framebuffer.hpp"
#include "stores.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

namespace openrast::simd {

/**
 * @brief inclusive pixel rectangle a triangle gets clamped to, the whole framebuffer or one tile of it
 */
struct pixel_rect_t {
    int32_t min_x;
    int32_t min_y;
    int32_t max_x;
    int32_t max_y;
};

/**
 * @brief triangle in screen space for fill_triangle_shaded()
 * @tparam N float varyings per vertex, they get interpolated perspective correct and handed to the shader
 */
template <int N>
struct raster_triangle_t {
    float x[3];
    float y[3];
    float z[3];     // NDC depth (z / w), smaller = closer
    float inv_w[3]; // 1 / clip space w
    float var[3][N > 0 ? N : 1];
};

/**
 * @brief screen positions get snapped to multiples of 1 / SUBPIXEL_STEPS pixels before rasterizing.
 *        on that grid the edge functions can be computed exactly, see fill_triangle_shaded()
 */
constexpr float SUBPIXEL_STEPS = 16.0f;

/**
 * @brief triangles at most this many pixels wide and high get the fast float path.
 *        E = fma(-dy, px - ax, dx * (py - ay)): the differences are exact on the 1/16 grid and the fma rounds only
 *        once at the end, which can never change the sign or turn a value into 0 or away from 0. the one product
 *        rounded on its own is dx * (py - ay), it stays below 255 * 255 px = 2^24 subpixel units and fits the
 *        float mantissa, so the sign of E is always exact. msaa samples are up to MSAA_REACH from the pixel center
 *        and pixels up to MSAA_REACH outside the triangle get drawn, |py - ay| still stays below 256 px and
 *        255 * 16 * 256 * 16 < 2^24
 */
constexpr float EXACT_FLOAT_EXTENT = 255.0f;

/**
 * @brief with one sample per pixel a pixel can be up to that much nearer than the nearest corner of its triangle: the depth is that
 *        of a corner plus two steps, which are at most 2 long together and have 5 roundings each, and two sums, so 12 roundings of
 *        2^-24. msaa samples are never nearer than the nearest corner
 */
constexpr float DEPTH_ERROR = 1e-6f;

/**
 * @brief edge values are multiples of 1 / 256 (two 1/16 factors multiplied), so anything above half of that is > 0
 */
constexpr float POSITIVE_EDGE_THRESHOLD = 1.0f / 512.0f;

/**
 * @brief samples per pixel with msaa on
 */
constexpr int MSAA_SAMPLES = 4;

/**
 * @brief where the msaa samples sit, relative to the pixel center: the rotated grid of the usual 4x pattern
 *        ((-2, -6), (6, -2), (-6, 2), (2, 6) in 1/16 pixels). every sample is on the subpixel grid, so the edge
 *        functions stay exact and the top left rule keeps working for each sample on its own
 */
constexpr float MSAA_SAMPLE_X[MSAA_SAMPLES] = {-2.0f / SUBPIXEL_STEPS, 6.0f / SUBPIXEL_STEPS, -6.0f / SUBPIXEL_STEPS, 2.0f / SUBPIXEL_STEPS};
constexpr float MSAA_SAMPLE_Y[MSAA_SAMPLES] = {-6.0f / SUBPIXEL_STEPS, -2.0f / SUBPIXEL_STEPS, 2.0f / SUBPIXEL_STEPS, 6.0f / SUBPIXEL_STEPS};

/**
 * @brief how far the msaa samples reach past the pixel center, in x and in y
 */
constexpr float MSAA_REACH = 6.0f / SUBPIXEL_STEPS;

/**
 * @brief where fill_triangle_shaded() draws to: one color and one depth plane per sample, each indexed like the framebuffer
 */
struct sample_target_t {
    uint32_t *color; // plane of sample 0, ARGB
    float *depth;    // plane of sample 0
    size_t stride;   // pixels per row
    size_t plane;    // pixels from one plane to the next, unused with one sample
};

/**
 * @brief fb and db as the target of one sample per pixel
 */
__always_inline sample_target_t single_sample_target(FB2 *fb, DB *db) {
    return {fb->buffer, db->buffer, fb->width, 0};
}

/**
 * @brief rounds a screen coordinate to the subpixel grid, |v| must stay below 2^19 so the grid is representable
 */
__always_inline float snap_to_subpixel(const float v) {
    return std::nearbyint(v * SUBPIXEL_STEPS) * (1.0f / SUBPIXEL_STEPS);
}

/**
 * @brief exact signed area (times 2) of a triangle with snapped corners, (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
 * @note in double every step is exact for any on screen coordinates, so the sign (facing) is never wrong
 */
__always_inline double triangle_area_exact(const float x0, const float y0, const float x1, const float y1, const float x2, const float y2) {
    return (static_cast<double>(x1) - x0) * (static_cast<double>(y2) - y0) - (static_cast<double>(y1) - y0) * (static_cast<double>(x2) - x0);
}

/**
 * @brief the 3 edges of a positive area triangle, lane k is the edge from vertex k to vertex k + 1 (lane 3 unused)
 *        E(p) = dx * (py - ay) - dy * (px - ax), a pixel is inside when E >= threshold for all 3 edges
 */
struct edge_setup_t {
    alignas(16) float ax[4];
    alignas(16) float ay[4];
    alignas(16) float dx[4];
    alignas(16) float dy[4];
    alignas(16) float threshold[4]; // 0 for top left edges (E >= 0 is inside), else POSITIVE_EDGE_THRESHOLD (E > 0)
};

/**
 * @brief all 3 edges at once and without branches, the top left decision is random per triangle and a branch
 *        on it would mispredict all the time
 */
__always_inline void setup_edges(const __m128 x, const __m128 y, edge_setup_t &out) {
    const __m128 x_end = _mm_shuffle_ps(x, x, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 y_end = _mm_shuffle_ps(y, y, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 zero = _mm_setzero_ps();

    const __m128 dx = _mm_sub_ps(x_end, x);
    const __m128 dy = _mm_sub_ps(y_end, y);

    // screen y points down, so for a positive area triangle the left edges go up and the top edge goes right.
    // a pixel center exactly on an edge belongs to the triangle only for top left edges, together with exact
    // edge values that gives every pixel to exactly one triangle, also on vertices shared by many triangles
    const __m128 top_left = _mm_or_ps(_mm_cmplt_ps(dy, zero), _mm_and_ps(_mm_cmpeq_ps(dy, zero), _mm_cmpgt_ps(dx, zero)));

    _mm_store_ps(out.ax, x);
    _mm_store_ps(out.ay, y);
    _mm_store_ps(out.dx, dx);
    _mm_store_ps(out.dy, dy);
    _mm_store_ps(out.threshold, _mm_blendv_ps(_mm_set1_ps(POSITIVE_EDGE_THRESHOLD), zero, top_left));
}

/**
 * @brief edge values for 8 pixels of a row in float, exact for triangles up to EXACT_FLOAT_EXTENT
 * @note ox and oy move the point from the pixel center to a sample, all in exact steps of the subpixel grid
 */
struct float_edges_t {
    __m256 dy[3];
    __m256 px_a[3];
    __m256 lane_x; // x of every lane's point relative to the left pixel of the block
    float ax[3];
    float ay[3];
    float dx[3];
    float row_y; // y of the point relative to the top of its pixel

    float_edges_t() = default;

    __always_inline explicit float_edges_t(const edge_setup_t &e, const float ox = 0.0f, const float oy = 0.0f) {
        for (int k = 0; k < 3; ++k) {
            dy[k] = _mm256_set1_ps(e.dy[k]);
            ax[k] = e.ax[k];
            ay[k] = e.ay[k];
            dx[k] = e.dx[k];
        }
        lane_x = _mm256_add_ps(_mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f), _mm256_set1_ps(ox));
        row_y = 0.5f + oy;
    }

    __always_inline void begin_tile(const int32_t tile_x) {
        const __m256 px = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(tile_x)), lane_x);
        for (int k = 0; k < 3; ++k) px_a[k] = _mm256_sub_ps(px, _mm256_set1_ps(ax[k]));
    }

    __always_inline void row(const int32_t y, __m256 *out) const {
        const float py = static_cast<float>(y) + row_y;
        for (int k = 0; k < 3; ++k) out[k] = _mm256_fnmadd_ps(dy[k], px_a[k], _mm256_set1_ps(dx[k] * (py - ay[k])));
    }
};

/**
 * @brief the same in double for big triangles, exact for any coordinate on the subpixel grid. the values get
 *        rounded to float afterwards, which keeps their sign and never turns them into 0
 */
struct double_edges_t {
    __m256d dy[3];
    __m256d px_a_low[3];
    __m256d px_a_high[3];
    __m256d lane_x_low;
    __m256d lane_x_high;
    double ax[3];
    double ay[3];
    double dx[3];
    double row_y;

    double_edges_t() = default;

    __always_inline explicit double_edges_t(const edge_setup_t &e, const float ox = 0.0f, const float oy = 0.0f) {
        for (int k = 0; k < 3; ++k) {
            dy[k] = _mm256_set1_pd(e.dy[k]);
            ax[k] = e.ax[k];
            ay[k] = e.ay[k];
            dx[k] = e.dx[k];
        }
        lane_x_low = _mm256_add_pd(_mm256_setr_pd(0.5, 1.5, 2.5, 3.5), _mm256_set1_pd(ox));
        lane_x_high = _mm256_add_pd(_mm256_setr_pd(4.5, 5.5, 6.5, 7.5), _mm256_set1_pd(ox));
        row_y = 0.5 + static_cast<double>(oy);
    }

    __always_inline void begin_tile(const int32_t tile_x) {
        const __m256d x = _mm256_set1_pd(static_cast<double>(tile_x));
        const __m256d px_low = _mm256_add_pd(x, lane_x_low);
        const __m256d px_high = _mm256_add_pd(x, lane_x_high);
        for (int k = 0; k < 3; ++k) {
            px_a_low[k] = _mm256_sub_pd(px_low, _mm256_set1_pd(ax[k]));
            px_a_high[k] = _mm256_sub_pd(px_high, _mm256_set1_pd(ax[k]));
        }
    }

    __always_inline void row(const int32_t y, __m256 *out) const {
        const double py = static_cast<double>(y) + row_y;
        for (int k = 0; k < 3; ++k) {
            const __m256d c = _mm256_set1_pd(dx[k] * (py - ay[k]));
            const __m128 low = _mm256_cvtpd_ps(_mm256_fnmadd_pd(dy[k], px_a_low[k], c));
            const __m128 high = _mm256_cvtpd_ps(_mm256_fnmadd_pd(dy[k], px_a_high[k], c));
            out[k] = _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
        }
    }
};

/**
 * @brief the edge values of every sample, each one computed on its own with Base (float_edges_t or double_edges_t)
 * @note row() gives ev[s][k], edge k at sample s, and with msaa also the edges at the pixel centers when center
 *       isn't null. center_row() gives only those, with one sample too
 */
template <int S, typename Base>
struct per_sample_edges_t {
    Base samples[S];
    Base pixel_center; // only used with msaa, with one sample the sample is the pixel center

    __always_inline explicit per_sample_edges_t(const edge_setup_t &e) {
        if constexpr (S == 1) {
            samples[0] = Base(e);
        } else {
            for (int s = 0; s < S; ++s) samples[s] = Base(e, MSAA_SAMPLE_X[s], MSAA_SAMPLE_Y[s]);
            pixel_center = Base(e);
        }
    }

    __always_inline void begin_tile(const int32_t tile_x) {
        for (int s = 0; s < S; ++s) samples[s].begin_tile(tile_x);
        if constexpr (S > 1) pixel_center.begin_tile(tile_x);
    }

    __always_inline void row(const int32_t y, __m256 (*ev)[3], __m256 *center) const {
        for (int s = 0; s < S; ++s) samples[s].row(y, ev[s]);
        if (center) center_row(y, center);
    }

    __always_inline void center_row(const int32_t y, __m256 *out) const {
        if constexpr (S == 1) {
            samples[0].row(y, out);
        } else {
            pixel_center.row(y, out);
        }
    }
};

/**
 * @brief triangles up to this many pixels wide and high have edge values below 2^24 / 256 = 65536 px^2, even for lanes up
 *        to 8 px past their bounds: |E| <= 2 * 160 * (160 + 9) < 65536. so every edge value is exact in float, and so
 *        is the sum of two of them, the value at a sample is the one at the pixel center plus an exact constant
 */
constexpr float OFFSET_EDGES_EXTENT = 160.0f;

/**
 * @brief msaa edge values for triangles up to OFFSET_EDGES_EXTENT: one exact evaluation at the pixel center, then
 *        one add per sample instead of a whole evaluation
 */
template <int S>
struct center_offset_edges_t {
    float_edges_t pixel_center;
    __m256 offset[S][3]; // how much edge k changes from the pixel center to sample s, exact multiples of 1 / 256

    __always_inline explicit center_offset_edges_t(const edge_setup_t &e) : pixel_center(e) {
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < 3; ++k) {
                // dx and dy are multiples of 1/16 and the offsets too, all exact in double and still exact back in float
                const double change = static_cast<double>(e.dx[k]) * MSAA_SAMPLE_Y[s] - static_cast<double>(e.dy[k]) * MSAA_SAMPLE_X[s];
                offset[s][k] = _mm256_set1_ps(static_cast<float>(change));
            }
        }
    }

    __always_inline void begin_tile(const int32_t tile_x) { pixel_center.begin_tile(tile_x); }

    __always_inline void row(const int32_t y, __m256 (*ev)[3], __m256 *center) const {
        __m256 at_center[3];
        pixel_center.row(y, at_center);
        for (int s = 0; s < S; ++s) {
            for (int k = 0; k < 3; ++k) ev[s][k] = _mm256_add_ps(at_center[k], offset[s][k]);
        }
        if (center) {
            for (int k = 0; k < 3; ++k) center[k] = at_center[k];
        }
    }

    __always_inline void center_row(const int32_t y, __m256 *out) const {
        pixel_center.row(y, out);
    }
};

/**
 * @brief edge values for triangles of every size in one pixel loop, the one the cutouts take: the fast ones up to the
 *        size they are exact for (center_offset_edges_t with msaa, float_edges_t without), double_edges_t above it
 * @note a cutout has a pixel loop of its own, and one for every size would make the build much slower. a branch per
 *       row costs far less than the alpha test, and every kind of edge value is exact, so the pixels are the same
 */
template <int S>
struct any_size_edges_t {
    using fast_t = std::conditional_t<(S > 1), center_offset_edges_t<S>, per_sample_edges_t<S, float_edges_t>>;
    using exact_t = per_sample_edges_t<S, double_edges_t>;
    static constexpr float FAST_EXTENT = S > 1 ? OFFSET_EDGES_EXTENT : EXACT_FLOAT_EXTENT;

    union {
        fast_t fast;
        exact_t exact;
    };
    bool is_fast;

    __always_inline explicit any_size_edges_t(const edge_setup_t &e) {
        // the width and the height of a triangle are the longest steps of its edges
        float extent = 0.0f;
        for (int k = 0; k < 3; ++k) extent = std::max({extent, std::fabs(e.dx[k]), std::fabs(e.dy[k])});
        is_fast = extent <= FAST_EXTENT;
        if (is_fast) {
            new (&fast) fast_t(e);
        } else {
            new (&exact) exact_t(e);
        }
    }

    __always_inline void begin_tile(const int32_t tile_x) {
        if (is_fast) {
            fast.begin_tile(tile_x);
        } else {
            exact.begin_tile(tile_x);
        }
    }

    __always_inline void row(const int32_t y, __m256 (*ev)[3], __m256 *center) const {
        if (is_fast) {
            fast.row(y, ev, center);
        } else {
            exact.row(y, ev, center);
        }
    }

    __always_inline void center_row(const int32_t y, __m256 *out) const {
        if (is_fast) {
            fast.center_row(y, out);
        } else {
            exact.center_row(y, out);
        }
    }
};

enum block_cover_t {
    BLOCK_OUTSIDE, // no sample of the block is inside the triangle
    BLOCK_PARTIAL, // some may be
    BLOCK_INSIDE,  // every sample is
};

/**
 * @brief whether all samples of the pixels in block are inside the triangle, or none
 * @param reach how far the samples are from the pixel centers, 0 for one sample per pixel, MSAA_REACH for msaa
 * @note exact: the rectangle around the samples has its corners on the subpixel grid, where double holds the edge values
 *       exactly, and an edge function is linear, so its smallest and largest value in the rectangle are at the corners
 */
__always_inline block_cover_t classify_block(const edge_setup_t &e, const pixel_rect_t &block, const float reach) {
    const double x0 = block.min_x + (0.5 - static_cast<double>(reach));
    const double x1 = block.max_x + (0.5 + static_cast<double>(reach));
    const double y0 = block.min_y + (0.5 - static_cast<double>(reach));
    const double y1 = block.max_y + (0.5 + static_cast<double>(reach));
    const __m256d cx = _mm256_setr_pd(x0, x1, x0, x1);
    const __m256d cy = _mm256_setr_pd(y0, y0, y1, y1);

    bool inside = true;
    for (int k = 0; k < 3; ++k) {
        const __m256d dy_px = _mm256_mul_pd(_mm256_set1_pd(e.dy[k]), _mm256_sub_pd(cx, _mm256_set1_pd(e.ax[k])));
        const __m256d value = _mm256_fmsub_pd(_mm256_set1_pd(e.dx[k]), _mm256_sub_pd(cy, _mm256_set1_pd(e.ay[k])), dy_px);
        const int at_least = _mm256_movemask_pd(_mm256_cmp_pd(value, _mm256_set1_pd(e.threshold[k]), _CMP_GE_OQ));
        if (at_least == 0) return BLOCK_OUTSIDE;
        inside &= at_least == 0xF;
    }
    return inside ? BLOCK_INSIDE : BLOCK_PARTIAL;
}

/**
 * @brief smallest / largest of lanes 0 to 2, lane 3 has to be a copy of one of them
 */
__always_inline float min_lane(__m128 v) {
    v = _mm_min_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(_mm_min_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1))));
}

__always_inline float max_lane(__m128 v) {
    v = _mm_max_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(_mm_max_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1))));
}

/**
 * @brief clamps v to [lo, hi] before converting, so huge coordinates can't overflow the int
 */
__always_inline int32_t clamp_to_int(const float v, const int32_t lo, const int32_t hi) {
    return static_cast<int32_t>(std::min(std::max(v, static_cast<float>(lo)), static_cast<float>(hi)));
}

/**
 * @brief the pixels whose center (x + 0.5, y + 0.5) can be inside the triangle, clamped to rect
 * @param reach 0 for one sample per pixel, MSAA_REACH for msaa: then it's the pixels with any sample that can be inside
 * @return false when there is no such pixel, tiny triangles often fall between pixel centers
 */
__always_inline bool triangle_pixel_bounds(const float x0, const float y0, const float x1, const float y1,
                                           const float x2, const float y2, const pixel_rect_t &rect, pixel_rect_t *out,
                                           const float reach = 0.0f) {
    const __m128 xs = _mm_setr_ps(x0, x1, x2, x0);
    const __m128 ys = _mm_setr_ps(y0, y1, y2, y0);

    out->min_x = clamp_to_int(std::ceil(min_lane(xs) - (0.5f + reach)), rect.min_x, rect.max_x + 1);
    out->max_x = clamp_to_int(std::floor(max_lane(xs) - (0.5f - reach)), rect.min_x - 1, rect.max_x);
    out->min_y = clamp_to_int(std::ceil(min_lane(ys) - (0.5f + reach)), rect.min_y, rect.max_y + 1);
    out->max_y = clamp_to_int(std::floor(max_lane(ys) - (0.5f - reach)), rect.min_y - 1, rect.max_y);
    return out->min_x <= out->max_x && out->min_y <= out->max_y;
}

/**
 * @brief a shader can ask for the screen space derivatives of some of its varyings, a texture needs them to pick
 *        its mip level: static constexpr int DERIVATIVES (how many), DERIVATIVE_FIRST (index of the first one).
 *        it then gets shade(var, ddx, ddy) with d var / dx and d var / dy of those varyings for every pixel
 */
template <typename Shader, typename = void>
struct shader_derivatives {
    static constexpr int count = 0;
    static constexpr int first = 0;
};

template <typename Shader>
struct shader_derivatives<Shader, std::void_t<decltype(Shader::DERIVATIVES)>> {
    static constexpr int count = Shader::DERIVATIVES;
    static constexpr int first = Shader::DERIVATIVE_FIRST;
};

/**
 * @brief a shader that has static constexpr bool DEPTH_ONLY = true only gets the depth written, no color
 */
template <typename Shader, typename = void>
struct shader_depth_only {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_depth_only<Shader, std::void_t<decltype(Shader::DEPTH_ONLY)>> {
    static constexpr bool value = Shader::DEPTH_ONLY;
};

/**
 * @brief a shader that has static constexpr bool POSITION = true gets told where its pixels are, with
 *        shade(var, ddx, ddy, w, x, y): the w of the surface there, how far ahead of the camera it is, and the leftmost of
 *        the 8 pixels. ddx and ddy are null without DERIVATIVES
 */
template <typename Shader, typename = void>
struct shader_position {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_position<Shader, std::void_t<decltype(Shader::POSITION)>> {
    static constexpr bool value = Shader::POSITION;
};

/**
 * @brief a shader that has static constexpr bool DRAWN = true gets one more argument at the end: a mask of the pixels that take
 *        their color, so that it can spare itself the work for the others
 */
template <typename Shader, typename = void>
struct shader_drawn {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_drawn<Shader, std::void_t<decltype(Shader::DRAWN)>> {
    static constexpr bool value = Shader::DRAWN;
};

template <typename Shader, typename... What>
__always_inline __m256i shade_drawn(const Shader &shader, [[maybe_unused]] const __m256i drawn, const What... what) {
    if constexpr (shader_drawn<Shader>::value) {
        return shader.shade(what..., drawn);
    } else {
        return shader.shade(what...);
    }
}

/**
 * @brief asks a shader for the colors of 8 pixels, with what it wants to know about them
 */
template <typename Shader>
__always_inline __m256i shade_pixels(const Shader &shader, const __m256 *var, [[maybe_unused]] const __m256 *ddx, [[maybe_unused]] const __m256 *ddy,
                                     [[maybe_unused]] const __m256 w, [[maybe_unused]] const int32_t x, [[maybe_unused]] const int32_t y, const __m256i drawn) {
    if constexpr (shader_position<Shader>::value) {
        return shade_drawn(shader, drawn, var, ddx, ddy, w, x, y);
    } else if constexpr (shader_derivatives<Shader>::count > 0) {
        return shade_drawn(shader, drawn, var, ddx, ddy);
    } else {
        return shade_drawn(shader, drawn, var);
    }
}

/**
 * @brief a shader that has static constexpr bool COLLECT = true gets asked first with collect<S>(var, ddx, ddy, w, x, y, any,
 *        pass), where any has the lanes that count and pass the same for each of the S samples. it can take these pixels and
 *        draw them later on its own, for a small triangle covers only a few of the 8 and there are more to come. it returns
 *        false when it wants to shade() them right away
 */
template <typename Shader, typename = void>
struct shader_collect {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_collect<Shader, std::void_t<decltype(Shader::COLLECT)>> {
    static constexpr bool value = Shader::COLLECT;
};

/**
 * @brief a shader that has static constexpr bool CUTOUT = true can leave out pixels, as if the surface had holes:
 *        when its member cutout is set, cover(var, ddx, ddy) gives the lanes that stay, before their depth gets
 *        written. msaa asks cover_slope(var, ddx, ddy) instead: its margin is how far a pixel is from being left out
 *        at the shading point (it stays where margin >= 0), its dx and dy how much margin changes per pixel step,
 *        and every sample gets the margin moved to it. both need the derivatives of the varyings they look at
 */
template <typename Shader, typename = void>
struct shader_cutout {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_cutout<Shader, std::void_t<decltype(Shader::CUTOUT)>> {
    static constexpr bool value = Shader::CUTOUT;
};

/**
 * @brief a shader that has static constexpr bool WINS_TIES = true also draws where its triangle is exactly as far away as what is
 *        there, in the lanes that wins_tie(x, y, s) gives it: of sample s, for the 8 pixels from x, y on
 */
template <typename Shader, typename = void>
struct shader_wins_ties {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_wins_ties<Shader, std::void_t<decltype(Shader::WINS_TIES)>> {
    static constexpr bool value = Shader::WINS_TIES;
};

/**
 * @brief a shader that has static constexpr bool OWNED = true knows already where its triangle can be seen: it gets the lanes
 *        that owned(x, y, s) gives it, of sample s for the 8 pixels from x, y on. their depth is there already, too
 */
template <typename Shader, typename = void>
struct shader_owned {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_owned<Shader, std::void_t<decltype(Shader::OWNED)>> {
    static constexpr bool value = Shader::OWNED;
};

/**
 * @brief a shader that has static constexpr bool LAYERS = true draws something see-through: instead of being asked for colors it
 *        gets everything there is with add_layer<S>(var, ddx, ddy, w, x, y, any, pass, z). that is what collect() gets, and how far
 *        away each of the S samples is. it returns a mask: the depth is only written where nothing can be seen through it after all
 */
template <typename Shader, typename = void>
struct shader_layers {
    static constexpr bool value = false;
};

template <typename Shader>
struct shader_layers<Shader, std::void_t<decltype(Shader::LAYERS)>> {
    static constexpr bool value = Shader::LAYERS;
};

/**
 * @brief the pixel loop of fill_triangle_shaded(), Edges computes the edge values of a row for every sample
 *        (per_sample_edges_t, center_offset_edges_t or any_size_edges_t)
 * @tparam S samples per pixel, 1 or MSAA_SAMPLES
 * @param left where the first block of 8 pixels starts, see fill_triangle_shaded()
 * @param whole all 8 pixels of every block may be written, those that aren't drawn with what they have
 * @param classify_blocks look for blocks that are all inside or outside first, only pays off for bigger triangles
 */
template <int N, int S, typename Edges, bool Cut, typename Shader>
inline void fill_triangle_core(const sample_target_t &target, const raster_triangle_t<N> &tri, const int i1, const int i2, const float area,
                               const edge_setup_t &edges, const pixel_rect_t &bounds, const int32_t left, const bool whole, const bool classify_blocks,
                               const Shader &shader) {
    static_assert(S == 1 || S == MSAA_SAMPLES, "1 sample or msaa");

    Edges edge_values(edges);

    const __m256 threshold01 = _mm256_set1_ps(edges.threshold[0]);
    const __m256 threshold12 = _mm256_set1_ps(edges.threshold[1]);
    const __m256 threshold20 = _mm256_set1_ps(edges.threshold[2]);

    // edge values: ev01 is the barycentric weight of v2 times area, ev12 the one of v0 and ev20 the one of v1
    // value = v0 + (v1 - v0) * ev20 / area + (v2 - v0) * ev01 / area
    const float inv_area = 1.0f / area;
    const __m256 z0 = _mm256_set1_ps(tri.z[0]);
    const __m256 z_step1 = _mm256_set1_ps((tri.z[i1] - tri.z[0]) * inv_area);
    const __m256 z_step2 = _mm256_set1_ps((tri.z[i2] - tri.z[0]) * inv_area);

    // perspective correct varyings: interpolate 1 / w in screen space, weight every vertex by its own 1 / w
    const __m256 inv_w0 = _mm256_set1_ps(tri.inv_w[0]);
    const __m256 inv_w_step1 = _mm256_set1_ps((tri.inv_w[i1] - tri.inv_w[0]) * inv_area);
    const __m256 inv_w_step2 = _mm256_set1_ps((tri.inv_w[i2] - tri.inv_w[0]) * inv_area);
    const __m256 weight1 = _mm256_set1_ps(tri.inv_w[i1] * inv_area);
    const __m256 weight2 = _mm256_set1_ps(tri.inv_w[i2] * inv_area);

    // derivatives are exact, not finite differences: edge value k changes by -dy[k] per pixel in x and by dx[k] in y,
    // and b1 = ev20 * weight1 * w differentiates to w * (weight1 * d ev20 - b1 * d(1 / w)), the same for b2 and ev01
    constexpr int D = shader_derivatives<Shader>::count;
    constexpr int DF = shader_derivatives<Shader>::first;
    static_assert(D == 0 || (DF >= 0 && DF + D <= N), "derivatives of varyings the shader doesn't have");
    constexpr bool DEPTH_ONLY = shader_depth_only<Shader>::value;
    static_assert(!Cut || (shader_cutout<Shader>::value && D > 0), "cover() of a cutout shader, it gets the derivatives");
    constexpr bool OWNED = shader_owned<Shader>::value;
    static_assert(!OWNED || (!Cut && !DEPTH_ONLY), "what can be seen has been decided and has its depth");
    constexpr bool LAYERS = shader_layers<Shader>::value;
    static_assert(!LAYERS || (!Cut && !OWNED && !DEPTH_ONLY), "what is see-through has a depth only where it isn't");

    const float dev20_dx = -edges.dy[2];
    const float dev20_dy = edges.dx[2];
    const float dev01_dx = -edges.dy[0];
    const float dev01_dy = edges.dx[0];
    const float inv_w_slope1 = (tri.inv_w[i1] - tri.inv_w[0]) * inv_area;
    const float inv_w_slope2 = (tri.inv_w[i2] - tri.inv_w[0]) * inv_area;
    const __m256 dinv_w_dx = _mm256_set1_ps(inv_w_slope1 * dev20_dx + inv_w_slope2 * dev01_dx);
    const __m256 dinv_w_dy = _mm256_set1_ps(inv_w_slope1 * dev20_dy + inv_w_slope2 * dev01_dy);
    const __m256 g1x = _mm256_set1_ps(tri.inv_w[i1] * inv_area * dev20_dx);
    const __m256 g1y = _mm256_set1_ps(tri.inv_w[i1] * inv_area * dev20_dy);
    const __m256 g2x = _mm256_set1_ps(tri.inv_w[i2] * inv_area * dev01_dx);
    const __m256 g2y = _mm256_set1_ps(tri.inv_w[i2] * inv_area * dev01_dy);

    __m256 var0[N > 0 ? N : 1];
    __m256 var_step1[N > 0 ? N : 1];
    __m256 var_step2[N > 0 ? N : 1];
    for (int i = 0; i < N; ++i) {
        var0[i] = _mm256_set1_ps(tri.var[0][i]);
        var_step1[i] = _mm256_set1_ps(tri.var[i1][i] - tri.var[0][i]);
        var_step2[i] = _mm256_set1_ps(tri.var[i2][i] - tri.var[0][i]);
    }

    // msaa takes the depth at the pixel center and adds how much it changes from there to each sample. that makes
    // a sample's depth the same however its edge values were found (or not at all, inside a BLOCK_INSIDE block).
    // the center can be outside of a triangle, and when that is extremely thin the depth there is huge. what rounding leaves of
    // the sum could be nearer than any corner then, so that is as near as it gets
    [[maybe_unused]] const __m256 z_nearest = _mm256_set1_ps(std::min(std::min(tri.z[0], tri.z[1]), tri.z[2]));
    [[maybe_unused]] __m256 z_offset[S];
    if constexpr (S > 1) {
        for (int s = 0; s < S; ++s) {
            const float change20 = edges.dx[2] * MSAA_SAMPLE_Y[s] - edges.dy[2] * MSAA_SAMPLE_X[s];
            const float change01 = edges.dx[0] * MSAA_SAMPLE_Y[s] - edges.dy[0] * MSAA_SAMPLE_X[s];
            z_offset[s] = _mm256_set1_ps((tri.z[i1] - tri.z[0]) * inv_area * change20 + (tri.z[i2] - tri.z[0]) * inv_area * change01);
        }
    }

    // with one sample per pixel and in float the edge values take no longer than a second way without them
    constexpr bool INSIDE_COUNTS = S > 1 || std::is_same_v<Edges, per_sample_edges_t<S, double_edges_t>>;
    const __m256i lane_index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256 one = _mm256_set1_ps(1.0f);
    [[maybe_unused]] const __m256 zero = _mm256_setzero_ps();
    const size_t stride = target.stride;

    for (int32_t tile_y = bounds.min_y; tile_y <= bounds.max_y; tile_y += 8) {
        const int32_t rows = std::min(8, bounds.max_y - tile_y + 1);

        for (int32_t tile_x = left; tile_x <= bounds.max_x; tile_x += 8) {
            const __m256i valid = _mm256_cmpgt_epi32(_mm256_set1_epi32(bounds.max_x - tile_x + 1), lane_index);

            // blocks that are all inside or all outside are known without looking at the samples, which
            // saves most of the work for big triangles
            [[maybe_unused]] bool all_inside = false;
            if (!OWNED && classify_blocks) {
                const block_cover_t cover = classify_block(edges, {tile_x, tile_y, tile_x + 7, tile_y + rows - 1}, S > 1 ? MSAA_REACH : 0.0f);
                if (cover == BLOCK_OUTSIDE) continue;
                all_inside = INSIDE_COUNTS && cover == BLOCK_INSIDE;
            }
            edge_values.begin_tile(tile_x);

            for (int32_t row = 0; row < rows; ++row) {
                const int32_t y = tile_y + row;

                __m256i pass[S];
                __m256i any_pass = _mm256_setzero_si256();
                if constexpr (OWNED) {
                    for (int s = 0; s < S; ++s) {
                        pass[s] = shader.owned(tile_x, y, s);
                        any_pass = _mm256_or_si256(any_pass, pass[s]);
                    }
                    if (_mm256_testz_si256(any_pass, any_pass)) continue;
                }

                // ev[s][0] is ev01, [1] ev12, [2] ev20 at sample s, center the same at the pixel centers
                __m256 ev[S][3];
                [[maybe_unused]] __m256 center[3];
                __m256i coverage[S];
                if (INSIDE_COUNTS && all_inside) {
                    edge_values.center_row(y, center);
                    for (int s = 0; s < S; ++s) {
                        coverage[s] = valid;
                        // with msaa never read when all samples are inside, set anyway so the compiler can see that ev
                        // is always initialized (with big shaders inlined, gcc can't tell)
                        for (int k = 0; k < 3; ++k) ev[s][k] = center[k];
                    }
                } else {
                    edge_values.row(y, ev, S > 1 ? center : nullptr);
                    __m256i any_coverage = _mm256_setzero_si256();
                    for (int s = 0; s < S; ++s) {
                        coverage[s] = _mm256_and_si256(
                            _mm256_and_si256(
                                _mm256_castps_si256(_mm256_cmp_ps(ev[s][0], threshold01, _CMP_GE_OQ)),
                                _mm256_castps_si256(_mm256_cmp_ps(ev[s][1], threshold12, _CMP_GE_OQ))),
                            _mm256_and_si256(
                                _mm256_castps_si256(_mm256_cmp_ps(ev[s][2], threshold20, _CMP_GE_OQ)),
                                valid));
                        any_coverage = _mm256_or_si256(any_coverage, coverage[s]);
                    }
                    if (!OWNED && _mm256_testz_si256(any_coverage, any_coverage)) continue;
                }

                const size_t index = static_cast<size_t>(y) * stride + static_cast<size_t>(tile_x);

                [[maybe_unused]] __m256 z[S];
                if constexpr (S == 1) {
                    z[0] = _mm256_fmadd_ps(z_step1, ev[0][2], _mm256_fmadd_ps(z_step2, ev[0][0], z0));
                } else {
                    const __m256 z_center = _mm256_fmadd_ps(z_step1, center[2], _mm256_fmadd_ps(z_step2, center[0], z0));
                    for (int s = 0; s < S; ++s) z[s] = _mm256_max_ps(z_nearest, _mm256_add_ps(z_center, z_offset[s]));
                }

                [[maybe_unused]] const auto depth_at = [&target, index](const int s) { return target.depth + static_cast<size_t>(s) * target.plane + index; };
                if constexpr (!OWNED) {
                    for (int s = 0; s < S; ++s) {
                        const __m256 stored_z = load_lanes(depth_at(s), coverage[s], whole);
                        __m256i nearer = _mm256_castps_si256(_mm256_cmp_ps(z[s], stored_z, _CMP_LT_OQ));
                        if constexpr (shader_wins_ties<Shader>::value) {
                            const __m256i tie = _mm256_castps_si256(_mm256_cmp_ps(z[s], stored_z, _CMP_EQ_OQ));
                            nearer = _mm256_or_si256(nearer, _mm256_and_si256(tie, shader.wins_tie(tile_x, y, s)));
                        }
                        pass[s] = _mm256_and_si256(coverage[s], nearer);
                        any_pass = _mm256_or_si256(any_pass, pass[s]);
                    }
                    if (_mm256_testz_si256(any_pass, any_pass)) continue;
                }

                // a cutout's depth waits for cover()
                if constexpr (!Cut && !OWNED && !LAYERS) {
                    for (int s = 0; s < S; ++s) store_lanes(depth_at(s), pass[s], z[s], whole);
                    if constexpr (DEPTH_ONLY) continue;
                }

                // msaa shades once per pixel: at the center when the triangle covers it, so the inside of a triangle looks
                // just like without msaa, else at the first sample it covers, so it never shades outside the triangle.
                // when all samples are inside the center is too, it's their average and the edge functions are linear
                __m256 ev01;
                __m256 ev20;
                // a cutout with msaa needs to know where that is, relative to the pixel center
                [[maybe_unused]] __m256 shade_x = zero;
                [[maybe_unused]] __m256 shade_y = zero;
                if constexpr (S == 1) {
                    ev01 = ev[0][0];
                    ev20 = ev[0][2];
                } else if (all_inside) {
                    ev01 = center[0];
                    ev20 = center[2];
                } else {
                    ev01 = ev[S - 1][0];
                    ev20 = ev[S - 1][2];
                    if constexpr (Cut) {
                        shade_x = _mm256_set1_ps(MSAA_SAMPLE_X[S - 1]);
                        shade_y = _mm256_set1_ps(MSAA_SAMPLE_Y[S - 1]);
                    }
                    for (int s = S - 2; s >= 0; --s) {
                        const __m256 mask = _mm256_castsi256_ps(coverage[s]);
                        ev01 = _mm256_blendv_ps(ev01, ev[s][0], mask);
                        ev20 = _mm256_blendv_ps(ev20, ev[s][2], mask);
                        if constexpr (Cut) {
                            shade_x = _mm256_blendv_ps(shade_x, _mm256_set1_ps(MSAA_SAMPLE_X[s]), mask);
                            shade_y = _mm256_blendv_ps(shade_y, _mm256_set1_ps(MSAA_SAMPLE_Y[s]), mask);
                        }
                    }

                    const __m256 inside = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(center[0], zero, _CMP_GE_OQ), _mm256_cmp_ps(center[1], zero, _CMP_GE_OQ)),
                                                        _mm256_cmp_ps(center[2], zero, _CMP_GE_OQ));
                    ev01 = _mm256_blendv_ps(ev01, center[0], inside);
                    ev20 = _mm256_blendv_ps(ev20, center[2], inside);
                    if constexpr (Cut) {
                        shade_x = _mm256_andnot_ps(inside, shade_x);
                        shade_y = _mm256_andnot_ps(inside, shade_y);
                    }
                }

                // the varyings at the shading point, and the derivatives the shader asks for
                [[maybe_unused]] __m256 var[N > 0 ? N : 1];
                [[maybe_unused]] __m256 ddx[D > 0 ? D : 1];
                [[maybe_unused]] __m256 ddy[D > 0 ? D : 1];
                [[maybe_unused]] __m256 w = one;
                if constexpr (N > 0) {
                    const __m256 inv_w = _mm256_fmadd_ps(inv_w_step1, ev20, _mm256_fmadd_ps(inv_w_step2, ev01, inv_w0));
                    w = _mm256_div_ps(one, inv_w);
                    const __m256 b1 = _mm256_mul_ps(_mm256_mul_ps(ev20, weight1), w);
                    const __m256 b2 = _mm256_mul_ps(_mm256_mul_ps(ev01, weight2), w);

                    for (int i = 0; i < N; ++i) {
                        var[i] = _mm256_fmadd_ps(var_step1[i], b1, _mm256_fmadd_ps(var_step2[i], b2, var0[i]));
                    }

                    if constexpr (D > 0) {
                        const __m256 db1dx = _mm256_mul_ps(w, _mm256_fnmadd_ps(b1, dinv_w_dx, g1x));
                        const __m256 db2dx = _mm256_mul_ps(w, _mm256_fnmadd_ps(b2, dinv_w_dx, g2x));
                        const __m256 db1dy = _mm256_mul_ps(w, _mm256_fnmadd_ps(b1, dinv_w_dy, g1y));
                        const __m256 db2dy = _mm256_mul_ps(w, _mm256_fnmadd_ps(b2, dinv_w_dy, g2y));
                        for (int i = 0; i < D; ++i) {
                            ddx[i] = _mm256_fmadd_ps(var_step1[DF + i], db1dx, _mm256_mul_ps(var_step2[DF + i], db2dx));
                            ddy[i] = _mm256_fmadd_ps(var_step1[DF + i], db1dy, _mm256_mul_ps(var_step2[DF + i], db2dy));
                        }
                    }
                }

                // a cutout leaves out the pixels where the surface has holes: they keep the depth and color behind
                // them. msaa asks once, at the shading point, how far the pixel is from being left out and how much that
                // changes per pixel, and moves it to every sample: the edges of the holes get smoothed like the edges
                // of triangles. the sample at the shading point gets just what one sample per pixel would
                if constexpr (Cut) {
                    if constexpr (S == 1) {
                        pass[0] = _mm256_and_si256(pass[0], shader.cover(var, ddx, ddy));
                        any_pass = pass[0];
                    } else {
                        const auto slope = shader.cover_slope(var, ddx, ddy);
                        any_pass = _mm256_setzero_si256();
                        for (int s = 0; s < S; ++s) {
                            const __m256 step_x = _mm256_sub_ps(_mm256_set1_ps(MSAA_SAMPLE_X[s]), shade_x);
                            const __m256 step_y = _mm256_sub_ps(_mm256_set1_ps(MSAA_SAMPLE_Y[s]), shade_y);
                            const __m256 margin = _mm256_fmadd_ps(slope.dx, step_x, _mm256_fmadd_ps(slope.dy, step_y, slope.margin));
                            pass[s] = _mm256_and_si256(pass[s], _mm256_castps_si256(_mm256_cmp_ps(margin, zero, _CMP_GE_OQ)));
                            any_pass = _mm256_or_si256(any_pass, pass[s]);
                        }
                    }
                    if (_mm256_testz_si256(any_pass, any_pass)) continue;
                    for (int s = 0; s < S; ++s) store_lanes(depth_at(s), pass[s], z[s], whole);
                }

                if constexpr (LAYERS) {
                    const __m256i solid = shader.template add_layer<S>(var, D > 0 ? ddx : nullptr, D > 0 ? ddy : nullptr, w, tile_x, y, any_pass, pass, z);
                    if (_mm256_testz_si256(solid, solid) == 0) {
                        for (int s = 0; s < S; ++s) store_lanes(depth_at(s), _mm256_and_si256(pass[s], solid), z[s], whole);
                    }
                }
                if constexpr (shader_collect<Shader>::value && !LAYERS) {
                    if (shader.template collect<S>(var, D > 0 ? ddx : nullptr, D > 0 ? ddy : nullptr, w, tile_x, y, any_pass, pass)) continue;
                }
                if constexpr (!DEPTH_ONLY && !LAYERS) {
                    const __m256i color = shade_pixels(shader, N > 0 ? var : nullptr, D > 0 ? ddx : nullptr, D > 0 ? ddy : nullptr, w, tile_x, y, any_pass);
                    for (int s = 0; s < S; ++s) store_lanes(target.color + static_cast<size_t>(s) * target.plane + index, pass[s], color, whole);
                }
            }
        }
    }
}

/**
 * @brief fill_triangle_core() with the edge values that suit the size of the triangle
 * @note a cutout takes any_size_edges_t, one pixel loop for every size, and so do a triangle that knows where it can be seen and one
 *       that is see-through
 */
template <int S, bool Cut, int N, typename Shader>
inline void fill_triangle_edges(const sample_target_t &target, const raster_triangle_t<N> &tri, const int i1, const int i2, const float area,
                                const edge_setup_t &edges, const pixel_rect_t &bounds, const int32_t left, const bool whole, const float extent,
                                const Shader &shader) {
    // below that a triangle has few blocks that are all inside or outside, the test would cost more than it saves
    const bool classify_blocks = extent >= (S > 1 ? 16.0f : 48.0f);
    if constexpr (Cut || shader_owned<Shader>::value || shader_layers<Shader>::value) {
        fill_triangle_core<N, S, any_size_edges_t<S>, Cut>(target, tri, i1, i2, area, edges, bounds, left, whole, classify_blocks, shader);
    } else {
        if constexpr (S > 1) {
            if (extent <= OFFSET_EDGES_EXTENT) {
                fill_triangle_core<N, S, center_offset_edges_t<S>, false>(target, tri, i1, i2, area, edges, bounds, left, whole, classify_blocks, shader);
                return;
            }
        }
        if (extent <= EXACT_FLOAT_EXTENT) {
            fill_triangle_core<N, S, per_sample_edges_t<S, float_edges_t>, false>(target, tri, i1, i2, area, edges, bounds, left, whole, classify_blocks, shader);
        } else {
            fill_triangle_core<N, S, per_sample_edges_t<S, double_edges_t>, false>(target, tri, i1, i2, area, edges, bounds, left, whole, classify_blocks, shader);
        }
    }
}

/**
 * @brief depth tests and shades every pixel center (or msaa sample) inside the triangle, 8 pixels at a time
 * @tparam S samples per pixel: 1, or MSAA_SAMPLES for 4x msaa, which tests coverage and depth for every sample
 *         but shades once per pixel and stores that color in every sample that passed
 * @param target the planes to draw to, single_sample_target() for a plain fb and db
 * @param tri corners must be snapped with snap_to_subpixel()
 * @param area from triangle_area_exact(), either winding gets filled, must not be 0
 * @param bounds from triangle_pixel_bounds() (with MSAA_REACH for msaa), must lie inside the target
 * @param tile the pixels only this thread draws to, bounds have to lie inside. those next to the triangle get written with what
 *        they have, so nobody else may use them at the same time
 * @param shader __m256i shade(const __m256 *varyings) const, returns 8 packed ARGB colors.
 *        it only runs for pixels that passed the depth test. with static constexpr bool DEPTH_ONLY = true it
 *        never runs and only the depth gets written, target.color can be null then. with static constexpr bool
 *        CUTOUT = true and its member cutout set, its cover() can leave out pixels after the depth test, see
 *        shader_cutout. shader_derivatives, shader_position and shader_drawn say what else shade() can get, and
 *        shader_collect is for shaders that wait until they have 8 pixels. shader_wins_ties and shader_owned are for drawing
 *        in two steps: first which triangle can be seen where, then the colors. shader_layers is for what is see-through
 * @note the edge functions are computed exactly (in float for small triangles, in double for big ones), so
 *       the top left rule works: triangles sharing edges or vertices never leave a gap or draw a pixel (or sample) twice
 * @note the result of a pixel never depends on bounds, so splitting the screen into tiles gives the same image
 */
template <int S = 1, int N, typename Shader>
inline void fill_triangle_shaded(const sample_target_t &target, const raster_triangle_t<N> &tri, const float area, const pixel_rect_t &bounds,
                                 const pixel_rect_t &tile, const Shader &shader) {
    // walk the corners as 0, i1, i2 so the area is always positive
    const int flip = area < 0.0f;
    const int i1 = 1 + flip;
    const int i2 = 2 - flip;

    const __m128 xs = _mm_setr_ps(tri.x[0], tri.x[i1], tri.x[i2], tri.x[0]);
    const __m128 ys = _mm_setr_ps(tri.y[0], tri.y[i1], tri.y[i2], tri.y[0]);

    edge_setup_t edges;
    setup_edges(xs, ys, edges);

    // blocks start where the triangle does, few small triangles need more than one then. where the last one would reach out of the
    // tile they start further left. only tiles that are too narrow for that need stores with a mask, see store_lanes()
    const int32_t beyond = std::max(0, bounds.min_x + ((bounds.max_x - bounds.min_x) | 7) - tile.max_x);
    const bool whole = bounds.min_x - beyond >= tile.min_x;
    const int32_t left = whole ? bounds.min_x - beyond : bounds.min_x;

    // a triangle of a cutout gets its own copy of the pixel loop, the others don't pay for it
    const float extent = std::max(max_lane(xs) - min_lane(xs), max_lane(ys) - min_lane(ys));
    if constexpr (shader_cutout<Shader>::value) {
        if (shader.cutout) {
            fill_triangle_edges<S, true>(target, tri, i1, i2, std::fabs(area), edges, bounds, left, whole, extent, shader);
            return;
        }
    }
    fill_triangle_edges<S, false>(target, tri, i1, i2, std::fabs(area), edges, bounds, left, whole, extent, shader);
}

/**
 * @brief the same for threads that share a target without tiles: only pixels the triangle covers get written
 */
template <int S = 1, int N, typename Shader>
inline void fill_triangle_shaded(const sample_target_t &target, const raster_triangle_t<N> &tri, const float area, const pixel_rect_t &bounds,
                                 const Shader &shader) {
    constexpr pixel_rect_t NOTHING = {0, 0, -1, -1};
    fill_triangle_shaded<S>(target, tri, area, bounds, NOTHING, shader);
}

/**
 * @brief one sample per pixel straight into fb and db
 */
template <int N, typename Shader>
inline void fill_triangle_shaded(FB2 *fb, DB *db, const raster_triangle_t<N> &tri, const float area, const pixel_rect_t &bounds, const Shader &shader) {
    fill_triangle_shaded<1>(single_sample_target(fb, db), tri, area, bounds, shader);
}

} // namespace openrast::simd
