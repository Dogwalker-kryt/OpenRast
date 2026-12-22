#pragma once

/**
 * @file
 * @brief physically based shading for SHADE_PBR: microfacets (GGX), light from all around and from the lights of
 *        lighting_t, tone mapping, and the shader. everything is in linear colors and in the space of the environment,
 *        which is world space unless render_settings_t::environment_turn turns it
 */

#include "../rasterizer/simd/loads.hpp"
#include "../rasterizer/vector/vec.h"
#include "environment_sample.hpp"
#include "lighting.hpp"
#include "shading.hpp"
#include "soft_shadows_sample.hpp"
#include "srgb.hpp"
#include "texture_sample.hpp"
#include <immintrin.h>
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

    // above START the brightest channel approaches 1, the others keep their share of it, then fade to white
    constexpr float START = 0.8f - 0.04f, ROOM = 1.0f - START;
    const __m256 start = _mm256_set1_ps(START);
    const __m256 peak = _mm256_max_ps(r, _mm256_max_ps(g, b));
    const __m256 is_bright = _mm256_cmp_ps(peak, start, _CMP_GE_OQ);
    // below START the divisions could be by 0, their result isn't used there
    const __m256 bright = _mm256_max_ps(peak, start);
    const __m256 new_peak = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(ROOM * ROOM), _mm256_add_ps(bright, _mm256_set1_ps(ROOM - START))));
    const __m256 scale = _mm256_div_ps(new_peak, bright);
    const __m256 keep = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.15f), _mm256_sub_ps(bright, new_peak), one));
    const __m256 white = _mm256_mul_ps(new_peak, _mm256_sub_ps(one, keep));
    const __m256 share = _mm256_mul_ps(scale, keep);
    const auto squeeze = [&](const __m256 v) { return _mm256_blendv_ps(v, _mm256_fmadd_ps(v, share, white), is_bright); };
    return {squeeze(r), squeeze(g), squeeze(b)};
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
    const auto row = [&](const int first) {
        const openrast::simd::two8_t two = openrast::simd::load8_twice(table.entries + first, index);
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
 * @brief 8 pixels of a triangle, the pointers are to its varyings, null for what the draw doesn't have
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
    int32_t x, y;          // the leftmost of the 8 pixels
    const pbr_surface_t *surface;
    const texture_t *texture;    // null = white
    const texture_t *normal_map;
    float bitangent_sign;  // the handedness of the tangents times the facing
};

/**
 * @brief shades 8 pixels
 * @return packed ARGB
 * @note one function for everything a mesh can have: it is far too big to be worth a copy in the pixel loop of every
 *       kind of draw, and next to its cost the call and the branches, which always go the same way in a draw, are nothing
 */
__m256i pbr_shade(const pbr_frame_t &frame, const pbr_pixels_t &pixels);

/**
 * @brief what is the same for every pixel of renderer_t::render_background()
 */
struct background_frame_t {
    vec3f_t view[3]; // from the camera to a pixel, otherwise like in pbr_frame_t
    const hdr_image_t *panorama; // not empty
    float brightness;
    float exposure;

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
    soft_lookup_t soft;      // its ground is null when there are none
};

/**
 * @brief the panorama behind 8 pixels, with the exposure and the tone mapping of pbr_shade()
 * @param x, y the leftmost of the 8 pixels
 * @return packed ARGB
 */
__m256i pbr_background(const background_frame_t &frame, int32_t x, int32_t y);

/**
 * @brief the shader of SHADE_PBR in the pixel loops, it hands over to pbr_shade()
 * @note varyings: normal xyz, tangent xyz with NormalMap, u v when Textured, rgb when VertexColor, then the shadow map
 *       coordinates when Shadow
 */
template <bool Textured, bool NormalMap, bool VertexColor, bool Shadow>
struct pbr_shader_t {
    static_assert(Textured || !NormalMap, "a normal map needs texture coordinates");
    static constexpr bool POSITION = true;
    static constexpr bool CUTOUT = Textured;
    static constexpr int TANGENT = 3;
    static constexpr int UV = NormalMap ? 6 : 3;
    static constexpr int COLOR = UV + (Textured ? 2 : 0);
    static constexpr int SHADOW = COLOR + (VertexColor ? 3 : 0);
    static constexpr int VARYINGS = SHADOW + (Shadow ? 3 : 0);
    static constexpr int DERIVATIVE_FIRST = UV;
    static constexpr int DERIVATIVES = Textured ? 2 : 0;

    const pbr_frame_t *frame;
    const pbr_surface_t *surface;
    const texture_t *texture;    // null = white
    const texture_t *normal_map; // null without NormalMap
    float bitangent_sign;
    bool cutout;                 // only with a texture
    __m256 cutoff;

    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*texture, var[UV], var[UV + 1], ddx, ddy, frame->filter, cutoff);
    }

    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*texture, var[UV], var[UV + 1], ddx, ddy, frame->filter, cutoff);
    }

    __always_inline __m256i shade(const __m256 *var, const __m256 *ddx, const __m256 *ddy, const __m256 w, const int32_t x, const int32_t y) const {
        pbr_pixels_t pixels;
        pixels.normal = var;
        pixels.tangent = NormalMap ? var + TANGENT : nullptr;
        pixels.uv = Textured ? var + UV : nullptr;
        pixels.ddx = ddx;
        pixels.ddy = ddy;
        pixels.color = VertexColor ? var + COLOR : nullptr;
        pixels.shadow = Shadow ? var + SHADOW : nullptr;
        pixels.w = w;
        pixels.x = x;
        pixels.y = y;
        pixels.surface = surface;
        pixels.texture = texture;
        pixels.normal_map = normal_map;
        pixels.bitangent_sign = bitangent_sign;
        return pbr_shade(*frame, pixels);
    }
};

} // namespace openrast
