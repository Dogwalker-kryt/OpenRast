#pragma once

/**
 * @file
 * @brief physically based shading for SHADE_PBR: microfacets (GGX), light from all around and from the lights of
 *        lighting_t, tone mapping, and the shader. everything is in linear colors and in the space of the environment,
 *        which is world space unless render_settings_t::environment_turn turns it
 */

#include "../rasterizer/simd/lane_collector.hpp"
#include "../rasterizer/simd/loads.hpp"
#include "../rasterizer/simd/triangle_shaded_avx2.hpp"
#include "../rasterizer/vector/vec.h"
#include "environment_sample.hpp"
#include "lighting.hpp"
#include "shading.hpp"
#include "soft_shadows_sample.hpp"
#include "srgb.hpp"
#include "texture_sample.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace openrast {

// the highlight of a light would be smaller than a pixel below this roughness, and too bright for a float below 0.01
constexpr float PBR_MIN_ROUGHNESS = 0.045f;

// how much of the light straight ahead everything that isn't a metal mirrors: plastic, glass, wood, skin, ...
constexpr float PBR_DIELECTRIC_REFLECTANCE = 0.04f;

/**
 * @brief 1 / sqrt(v), good to about 1e-7 of it. 0 gives a big number instead of infinity
 */
__always_inline __m256 pbr_inverse_sqrt(const __m256 v) {
    const __m256 x = _mm256_max_ps(v, _mm256_set1_ps(1e-30f));
    const __m256 estimate = _mm256_rsqrt_ps(x);
    // one newton step
    return _mm256_mul_ps(estimate, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), estimate), estimate, _mm256_set1_ps(1.5f)));
}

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

/**
 * @brief how much of evenly bright surroundings microfacets reflect, for SIZE x SIZE view angles and roughnesses: with
 *        the reflectance F0 straight ahead it is F0 * (all - edge) + edge. all is what is left of the light for F0 = 1,
 *        the rest hits other microfacets on its way out. edge is what Schlick's Fresnel adds towards grazing angles
 * @note the integral has no closed form. every entry is all * 65535 in the high and edge * 65535 in the low 16 bits, a row
 *       per roughness from 0 to 1, a column per sqrt(n . v) from 0 to 1 (it changes quickly at grazing angles)
 */
struct reflectance_table_t {
    static constexpr int SIZE = 16;
    alignas(32) uint32_t entries[SIZE * SIZE];
};

/**
 * @brief the table, which gets computed when it is asked for the first time (about 5 ms on 4 cores). safe to call from
 *        several threads
 */
const reflectance_table_t &reflectance_table();

struct reflectance8_t {
    __m256 all;
    __m256 edge;
};

/**
 * @brief looks up reflectance_table_t for 8 pixels, bilinear
 * @param n_dot_v, roughness from 0 to 1
 */
__always_inline reflectance8_t reflectance_lookup(const reflectance_table_t &table, const __m256 n_dot_v, const __m256 roughness) {
    constexpr int SIZE = reflectance_table_t::SIZE;
    const __m256 last = _mm256_set1_ps(static_cast<float>(SIZE - 1));
    const __m256 x = _mm256_mul_ps(_mm256_sqrt_ps(n_dot_v), last);
    const __m256 y = _mm256_mul_ps(roughness, last);
    // the entry before, but never the last one: there is one after it
    const __m256 before_last = _mm256_set1_ps(static_cast<float>(SIZE - 2));
    const __m256 x0 = _mm256_min_ps(_mm256_floor_ps(x), before_last);
    const __m256 y0 = _mm256_min_ps(_mm256_floor_ps(y), before_last);
    const __m256 fx = _mm256_sub_ps(x, x0);
    const __m256 fy = _mm256_sub_ps(y, y0);
    const __m256i index = _mm256_cvttps_epi32(_mm256_fmadd_ps(y0, _mm256_set1_ps(static_cast<float>(SIZE)), x0));

    const auto unpack = [](const __m256i e) -> reflectance8_t {
        return {_mm256_cvtepi32_ps(_mm256_srli_epi32(e, 16)), _mm256_cvtepi32_ps(_mm256_and_si256(e, _mm256_set1_epi32(0xFFFF)))};
    };
    const auto blend = [](const reflectance8_t &a, const reflectance8_t &b, const __m256 f) -> reflectance8_t {
        return {_mm256_fmadd_ps(_mm256_sub_ps(b.all, a.all), f, a.all), _mm256_fmadd_ps(_mm256_sub_ps(b.edge, a.edge), f, a.edge)};
    };
    openrast::simd::indexes8_t entries;
    openrast::simd::store_indexes(index, &entries);
    const auto row = [&](const int first) {
        const openrast::simd::two8_t two = openrast::simd::load8_twice(table.entries + first, entries);
        return blend(unpack(two.first), unpack(two.second), fx);
    };
    const reflectance8_t r = blend(row(0), row(SIZE), fy);
    const __m256 scale = _mm256_set1_ps(1.0f / 65535.0f);
    return {_mm256_mul_ps(r.all, scale), _mm256_mul_ps(r.edge, scale)};
}

/**
 * @brief what is the same for every pixel of a draw with SHADE_PBR
 */
struct pbr_frame_t {
    // from a pixel towards the camera, any length: view[0] + view[1] * x + view[2] * y, x and y in pixels
    vec3f_t view[3];
    const environment_t *environment;
    const reflectance_table_t *reflectance;
    float environment_brightness;
    float exposure;
    __m256i glow; // -1 in every lane: the pixels say how bright they are, see keep_brightness(). 0: they don't
    vec3f_t base; // linear, the color all vertices have when there are no vertex colors
    texture_filter_t filter;

    int light_count;
    int shadowed; // the light the shadow map dims, -1 = none
    struct {
        vec3f_t direction; // unit, towards the light
        vec3f_t color;     // linear, what a white dull surface facing the light looks like
    } lights[MAX_LIGHTS];
    const shadow8_t *shadow;
    soft_lookup_t soft; // its points are null when there are no soft shadows
};

/**
 * @brief a surface_t of the mesh, ready for shading
 */
struct pbr_surface_t {
    float metallic;
    float roughness;
    vec3f_t emissive;            // linear
    const texture_t *surface_map;  // red occlusion, green roughness, blue metallic, null = none
    const texture_t *emissive_map; // null = none
};

/**
 * @brief what the pixels of a triangle look up
 */
struct pbr_material_t {
    const pbr_surface_t *surface;
    const texture_t *texture;    // null = white
    const texture_t *normal_map; // null = none

    bool operator==(const pbr_material_t &other) const {
        return surface == other.surface && texture == other.texture && normal_map == other.normal_map;
    }
};

/**
 * @brief the middle of the 8 pixels from x on in a row
 */
__always_inline __m256 pixel_middles_x(const int32_t x) {
    return _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f));
}
__always_inline __m256 pixel_middles_y(const int32_t y) { return _mm256_set1_ps(static_cast<float>(y) + 0.5f); }

/**
 * @brief 8 pixels with the same material, the pointers are to their varyings, null for what the draw doesn't have
 */
struct pbr_pixels_t {
    const __m256 *normal;  // xyz, not unit length
    const __m256 *tangent; // xyz, with a normal map
    const __m256 *uv;
    const __m256 *ddx;     // the derivatives of uv
    const __m256 *ddy;
    const __m256 *color;   // rgb, sRGB from 0 to 1
    const __m256 *shadow;  // shadow map coordinates
    __m256 w;              // how far ahead of the camera they are
    __m256 x, y;           // the middle of the pixels on the screen
    __m256 bitangent_sign; // the handedness of the tangents times the facing
};

/**
 * @brief shades 8 pixels
 * @return packed ARGB
 * @note one function for everything a mesh can have: it is far too big to be worth a copy in the pixel loop of every
 *       kind of draw, and next to its cost the call and the branches, which always go the same way in a draw, are nothing
 */
__m256i pbr_shade(const pbr_frame_t &frame, const pbr_material_t &material, const pbr_pixels_t &pixels);

/**
 * @brief what is the same for every pixel of renderer_t::render_background()
 */
struct background_frame_t {
    vec3f_t view[3]; // from the camera to a pixel, otherwise like in pbr_frame_t
    const hdr_image_t *panorama; // not empty
    float brightness;
    float exposure;
    __m256i glow; // see pbr_frame_t

    int disc_count;
    struct {
        vec3f_t direction; // unit, towards its middle
        vec3f_t color;     // linear, added to the panorama
        float edge, slope; // how much of it is there: slope * (its direction . the direction of a pixel - edge), from 0 to 1
    } discs[MAX_LIGHTS];

    // below the horizon a pixel shows the ground at camera + view * (above / -view.y)
    bool ground;
    float above; // how high the camera is
    float eye;   // see ground_t
    vec3f_t camera;
    vec3f_t shadow_share;    // how much of the light is missing in a shadow
    vec3f_t shadow_camera;   // where the camera is in the shadow map: texel x and y, and depth
    vec3f_t shadow_view[3];  // and how that changes along view
    shadow8_t shadow;        // its depth is null when there are no shadows
    vec3f_t around_share;    // how much of the light comes from all around, what soft shadows can take away
    vec3f_t per_light;       // how much brighter the light from surfaces makes the ground, for every unit of it
    soft_lookup_t soft;      // its ground is null when there are none
};

/**
 * @brief the panorama behind 8 pixels, with the exposure and the tone mapping of pbr_shade()
 * @param x, y the leftmost of the 8 pixels
 * @return packed ARGB
 */
__m256i pbr_background(const background_frame_t &frame, int32_t x, int32_t y);

/**
 * @brief what a draw with SHADE_PBR has for a pixel, one after the other: its varyings, and what else pbr_shade() needs of it
 */
template <bool Textured, bool NormalMap, bool VertexColor, bool Shadow>
struct pbr_layout_t {
    static constexpr int NORMAL = 0, TANGENT = 3;
    static constexpr int UV = NormalMap ? 6 : 3;
    static constexpr int COLOR = UV + (Textured ? 2 : 0);
    static constexpr int SHADOW = COLOR + (VertexColor ? 3 : 0);
    static constexpr int VARYINGS = SHADOW + (Shadow ? 3 : 0);

    static constexpr int DDX = VARYINGS;
    static constexpr int DDY = DDX + (Textured ? 2 : 0);
    static constexpr int W = DDY + (Textured ? 2 : 0), X = W + 1, Y = W + 2;
    static constexpr int SAMPLES = W + 3; // a bit for each sample it covers, as an integer
    static constexpr int BITANGENT_SIGN = W + 4;
    static constexpr int COUNT = BITANGENT_SIGN + (NormalMap ? 1 : 0);

    /**
     * @param var the varyings, ddx, ddy those of u and v
     */
    static __always_inline pbr_pixels_t pixels(const __m256 *var, const __m256 *ddx, const __m256 *ddy, const __m256 w, const __m256 x, const __m256 y,
                                               const __m256 bitangent_sign) {
        pbr_pixels_t p;
        p.normal = var + NORMAL;
        p.tangent = NormalMap ? var + TANGENT : nullptr;
        p.uv = Textured ? var + UV : nullptr;
        p.ddx = Textured ? ddx : nullptr;
        p.ddy = Textured ? ddy : nullptr;
        p.color = VertexColor ? var + COLOR : nullptr;
        p.shadow = Shadow ? var + SHADOW : nullptr;
        p.w = w;
        p.x = x;
        p.y = y;
        p.bitangent_sign = bitangent_sign;
        return p;
    }
};

/**
 * @brief pixels that wait until there are 8 of them. a triangle of a detailed model covers one or two of the 8 pixels next to
 *        each other that the rasterizer looks at, and pbr_shade() takes as long for them as for 8
 * @note one for every thread and tile. flush() has to come before anybody looks at the colors
 */
template <typename Layout>
class pbr_collector_t {
public:
    pbr_collector_t(const pbr_frame_t &frame, const openrast::simd::sample_target_t &target) : frame_(frame), target_(target) {}
    pbr_collector_t(const pbr_collector_t &) = delete;
    pbr_collector_t &operator=(const pbr_collector_t &) = delete;

    /**
     * @param v Layout::COUNT numbers of 8 pixels
     * @param mask which of them count, not 0
     */
    __attribute__((noinline)) void add(const __m256 *v, const uint32_t mask, const pbr_material_t &material) {
        if (pixels_.count > 0 && !(material == material_)) flush();
        material_ = material;
        pixels_.add(v, mask);
        if (pixels_.count < 8) return;
        draw(8);
        pixels_.next();
    }

    /**
     * @brief whether one of the 8 pixels from x, y on is waiting to be drawn, or was a moment ago
     */
    __always_inline bool waits_for(const int32_t x, const int32_t y) const {
        if (pixels_.count == 0) return false;
        const __m256 right = _mm256_sub_ps(pixels_.lanes[Layout::X], _mm256_set1_ps(static_cast<float>(x)));
        const __m256 inside = _mm256_and_ps(_mm256_cmp_ps(right, _mm256_setzero_ps(), _CMP_GT_OQ), _mm256_cmp_ps(right, _mm256_set1_ps(8.0f), _CMP_LT_OQ));
        const __m256 row = _mm256_cmp_ps(pixels_.lanes[Layout::Y], pixel_middles_y(y), _CMP_EQ_OQ);
        return _mm256_movemask_ps(_mm256_and_ps(inside, row)) != 0;
    }

    /**
     * @brief draws those that still wait
     */
    __attribute__((noinline)) void flush() {
        if (pixels_.count > 0) draw(pixels_.count);
        pixels_.count = 0;
    }

private:
    // in the order they came, so where two are the same pixel the later one stays, which is closer
    void draw(const int count) {
        const __m256 *v = pixels_.lanes;
        const __m256 sign = Layout::COUNT > Layout::BITANGENT_SIGN ? v[Layout::COUNT - 1] : _mm256_setzero_ps();
        alignas(32) int32_t color[8], x[8], y[8], samples[8];
        const auto store = [](int32_t *out, const __m256i n) { _mm256_store_si256(reinterpret_cast<__m256i *>(out), n); };
        store(color, pbr_shade(frame_, material_, Layout::pixels(v, v + Layout::DDX, v + Layout::DDY, v[Layout::W], v[Layout::X], v[Layout::Y], sign)));
        store(x, _mm256_cvttps_epi32(v[Layout::X]));
        store(y, _mm256_cvttps_epi32(v[Layout::Y]));
        store(samples, _mm256_castps_si256(v[Layout::SAMPLES]));
        for (int i = 0; i < count; ++i) {
            uint32_t *pixel = target_.color + static_cast<size_t>(y[i]) * target_.stride + static_cast<size_t>(x[i]);
            for (int left = samples[i]; left != 0; left &= left - 1) pixel[static_cast<size_t>(__builtin_ctz(static_cast<uint32_t>(left))) * target_.plane] = static_cast<uint32_t>(color[i]);
        }
    }

    openrast::simd::lane_collector_t<Layout::COUNT> pixels_;
    pbr_material_t material_ = {nullptr, nullptr, nullptr};
    const pbr_frame_t &frame_;
    const openrast::simd::sample_target_t target_;
};

/**
 * @brief the shader of SHADE_PBR in the pixel loops, it hands over to pbr_shade()
 * @note varyings: normal xyz, tangent xyz with NormalMap, u v when Textured, rgb when VertexColor, then the shadow map
 *       coordinates when Shadow
 */
template <bool Textured, bool NormalMap, bool VertexColor, bool Shadow>
struct pbr_shader_t {
    static_assert(Textured || !NormalMap, "a normal map needs texture coordinates");
    using layout_t = pbr_layout_t<Textured, NormalMap, VertexColor, Shadow>;
    static constexpr bool POSITION = true;
    static constexpr bool COLLECT = true;
    static constexpr bool CUTOUT = Textured;
    static constexpr int TANGENT = layout_t::TANGENT;
    static constexpr int UV = layout_t::UV;
    static constexpr int COLOR = layout_t::COLOR;
    static constexpr int SHADOW = layout_t::SHADOW;
    static constexpr int VARYINGS = layout_t::VARYINGS;
    static constexpr int DERIVATIVE_FIRST = UV;
    static constexpr int DERIVATIVES = Textured ? 2 : 0;

    const pbr_frame_t *frame;
    pbr_collector_t<layout_t> *collector;
    pbr_material_t material;
    float bitangent_sign;
    bool cutout;                 // only with a texture
    __m256 cutoff;

    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*material.texture, var[UV], var[UV + 1], ddx, ddy, frame->filter, cutoff);
    }

    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*material.texture, var[UV], var[UV + 1], ddx, ddy, frame->filter, cutoff);
    }

    template <int S>
    __always_inline bool collect(const __m256 *var, const __m256 *ddx, const __m256 *ddy, const __m256 w, const int32_t x, const int32_t y,
                                 const __m256i any, const __m256i *pass) const {
        const auto mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(any)));
        if (mask == 0xFF) {
            // all 8 at once, but not before those that were there earlier
            if (collector->waits_for(x, y)) collector->flush();
            return false;
        }
        __m256 v[layout_t::COUNT];
        std::copy(var, var + VARYINGS, v);
        for (int i = 0; i < DERIVATIVES; ++i) {
            v[layout_t::DDX + i] = ddx[i];
            v[layout_t::DDY + i] = ddy[i];
        }
        v[layout_t::W] = w;
        v[layout_t::X] = pixel_middles_x(x);
        v[layout_t::Y] = pixel_middles_y(y);
        __m256i samples = _mm256_setzero_si256();
        for (int s = 0; s < S; ++s) samples = _mm256_or_si256(samples, _mm256_and_si256(pass[s], _mm256_set1_epi32(1 << s)));
        v[layout_t::SAMPLES] = _mm256_castsi256_ps(samples);
        if constexpr (NormalMap) v[layout_t::BITANGENT_SIGN] = _mm256_set1_ps(bitangent_sign);
        collector->add(v, mask, material);
        return true;
    }

    __always_inline __m256i shade(const __m256 *var, const __m256 *ddx, const __m256 *ddy, const __m256 w, const int32_t x, const int32_t y) const {
        return pbr_shade(*frame, material, layout_t::pixels(var, ddx, ddy, w, pixel_middles_x(x), pixel_middles_y(y), _mm256_set1_ps(bitangent_sign)));
    }
};

} // namespace openrast
