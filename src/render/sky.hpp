#pragma once

/**
 * @file
 * @brief a computed clear sky as a panorama, and the light of the sun that belongs to it
 */

#include "../image/image.hpp"
#include "../rasterizer/vector/vec.h"
#include "lighting.hpp"
#include <cstdint>

namespace openrast {

/**
 * @brief the outdoors for SHADE_PBR: panorama goes into environment_from_panorama() and renderer_t::render_background(),
 *        sun into render_settings_t::lighting
 * @note an environment of 256 texels per side has everything there is to see in the sky
 * @note when render_settings_t::environment_turn turns the panorama, the direction of the sun has to turn with it
 */
struct sky_t {
    hdr_image_t panorama;    // the sky and the ground, without the sun itself, only the glow around it
    directional_light_t sun; // linear, black when it is below the horizon
};

/**
 * @brief computes how the air scatters the light of the sun: blue more than red, haze mostly forwards. a high sun gives a
 *        blue sky, a low one the colors of a sunset
 * @param to_sun towards the sun in world space, y up, any length but 0. about 10 degrees below the horizon it is night
 * @param haze how much dust and water there is in the air: 0 none, 1 on a clear day, 10 when the sun hardly gets through
 * @param ground the color of the ground, linear, from 0 to 1
 * @param width of the panorama in pixels, from 2 to IMAGE_MAX_SIDE. it is half as high
 * @note takes 10 to 20 ms on 4 cores. the brightness fits render_settings_t::exposure = 1 at every time of the day, as if a
 *       camera chose it: a white surface that faces the sun is as bright as 1. only from dusk to dawn it is darker
 */
sky_t sky_build(vec3f_t to_sun, float haze = 1.0f, vec3f_t ground = {0.3f, 0.3f, 0.3f}, uint32_t width = 1024);

} // namespace openrast
