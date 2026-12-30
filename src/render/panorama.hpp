#pragma once

/**
 * @file
 * @brief panoramas, pictures of everything around a point: for environment_from_panorama(), which makes light of them, and
 *        for renderer_t::render_background(), which shows them behind the meshes
 * @note they are 360 degrees wide and 180 high (equirectangular), and their middle is straight ahead of the camera at yaw 0,
 *       towards -z. hdr_load() reads one from a file, sky_build() computes one
 */

#include "../image/image.hpp"
#include "../rasterizer/vector/vec.h"
#include "lighting.hpp"
#include <cstdint>
#include <functional>

namespace openrast {

/**
 * @brief a panorama of computed surroundings, width x width / 2 pixels
 * @param radiance gives the light coming from a direction (unit length, world space, y up), linear, not negative. it gets
 *        called once for the middle of every pixel
 * @param width from 2 to IMAGE_MAX_SIDE
 * @param threads that many call radiance at the same time, 0: one per cpu core
 */
hdr_image_t panorama_build(const std::function<vec3f_t(vec3f_t)> &radiance, uint32_t width = 1024, unsigned threads = 1);

/**
 * @brief a panorama as a camera sees it that is focused on something close: every pixel is the average of a circle around
 *        it that fades out towards its edge. small bright lights become discs. behind a model it draws less attention
 * @param radius of the circle in radians, up to 1. the blurred panorama has only as many pixels as it needs for that
 * @note it is for looking at: a light that would still be more than 64 times as bright as the average, like the sun, gets
 *       about that brightness. on a screen it is as white as before, but without jagged edges
 */
hdr_image_t panorama_blur(const hdr_image_t &panorama, float radius);

/**
 * @brief takes the sun out of a panorama, or another light that is as small and strong. as a directional light it can cast
 *        shadows, and highlights and the picture of it get sharp
 * @param panorama what is brighter than its surroundings within 3 degrees of the sun gets as bright as they are, so that
 *        panorama and sun together give the same light as before
 * @param sun gets the light, for render_settings_t::lighting: its direction in world space and the size of its disc too
 * @return false when there is none that gives a surface facing it at least a fifth of its light. then nothing changes
 */
bool panorama_take_sun(hdr_image_t *panorama, directional_light_t *sun);

/**
 * @brief the way back: adds the disc of a light to a panorama, so that it can be blurred along with the rest for example. all
 *        of its light gets there, even when the disc is smaller than a pixel
 * @param light its direction counts as world space, without a disc it changes nothing
 */
void panorama_add_disc(hdr_image_t *panorama, const directional_light_t &light);

/**
 * @brief red, green and blue as a pixel of an hdr_image_t, rounded to nearest. negative and nan channels become 0
 */
uint32_t rgbe_pack(vec3f_t rgb);

vec3f_t rgbe_unpack(uint32_t pixel);

} // namespace openrast
