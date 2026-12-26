#pragma once

/**
 * @file
 * @brief the colors of what renderer_t::render_background() shows behind the meshes: a panorama or one color, the ground with the
 *        shadows on it, and the discs of lights
 */

#include "../image/image.hpp"
#include "../rasterizer/vector/vec.h"
#include "lighting.hpp"
#include "shadow_filter.hpp"
#include "soft_shadows_sample.hpp"
#include <immintrin.h>
#include <cstdint>

namespace openrast {

/**
 * @brief what is the same for every pixel of renderer_t::render_background()
 */
struct background_frame_t {
    vec3f_t view[3]; // from the camera to a pixel, otherwise like in pbr_frame_t
    const hdr_image_t *panorama; // not empty. null: everything has the same color, and there is no tone mapping
    vec3f_t plain;               // that color, linear
    color_t page;                // and as the screen shows it
    // the ground of a page fades into its color toward the borders of the picture, on this many pixels. 0: it doesn't
    float fade;
    float width, height; // of the picture, for that
    float brightness;
    float exposure;
    __m256i glow; // see pbr_frame_t

    int disc_count;
    struct {
        vec3f_t direction; // unit, towards its middle
        vec3f_t color;     // linear, added to the panorama
        float edge, slope; // how much of it is there: slope * (its direction . the direction of a pixel - edge), from 0 to 1
        float close;       // where that product is less for all points of a block, no pixel between them shows any of it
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

// the pixels are computed in blocks of this many times this many
constexpr int BACKGROUND_BLOCK = 16;
// the points of a block that are computed when that is enough can be this many pixels away from the closest one of the others
constexpr float BACKGROUND_REACH = 4.0f;

/**
 * @brief the colors of a block, packed ARGB
 */
struct background_block_t {
    alignas(32) uint32_t pixels[BACKGROUND_BLOCK * BACKGROUND_BLOCK];
};

/**
 * @brief the panorama and the ground behind a block of pixels, with the exposure and the tone mapping of pbr_shade()
 * @param x, y its first pixel, both multiples of BACKGROUND_BLOCK
 * @param wanted two bits for every row, beginning with the lowest ones: whether somebody will look at its left 8 pixels, and at
 *        its right ones. the others are left as they are
 */
void background_block(const background_frame_t &frame, int32_t x, int32_t y, uint32_t wanted, background_block_t *out);

} // namespace openrast
