#pragma once

/**
 * @file
 * @brief the light that reaches a surface from all around, for SHADE_PBR
 */

#include "../image/image.hpp"
#include "../rasterizer/vector/vec.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace openrast {

// an octahedral map has at most this many levels, their sizes and offsets fit one 8 lane register
constexpr int OCTAHEDRAL_MAX_LEVELS = 8;

/**
 * @brief a color for every direction, with levels like a texture has mip levels
 * @note octahedral: the sphere is folded onto a square, y up is in the middle of it and y down in its corners, see
 *       octahedral_uv(). finding the texel of a direction takes a few additions and one division, no trigonometry
 * @note texels are RGB9E5: 9 bits per channel and an exponent they share, so sunlight fits as well as deep shadow.
 *       every level has a border of 1 texel around it with the texels that lie next to its edges on the sphere, so
 *       bilinear filtering just works there
 */
struct octahedral_map_t {
    int levels = 0;
    alignas(32) int32_t level_size[OCTAHEDRAL_MAX_LEVELS] = {};   // texels per side, without the border
    alignas(32) int32_t level_offset[OCTAHEDRAL_MAX_LEVELS] = {}; // of the first border texel in texels
    std::vector<uint32_t> texels;
};

// the reflections get blurred for roughness 0, 0.2, 0.4, 0.6, 0.8 and 1
constexpr int ENVIRONMENT_LEVELS = 6;

/**
 * @brief what a surface sees of its surroundings: directions are in world space, y up, colors linear
 */
struct environment_t {
    // level k has what a surface of roughness k / (ENVIRONMENT_LEVELS - 1) reflects when its mirror direction is the
    // one looked up, seen straight on (the split sum approximation)
    octahedral_map_t reflections;
    // the average of the light on a surface facing that direction, weighted by its cosine: what a white dull surface
    // looks like
    octahedral_map_t irradiance;

    bool empty() const { return reflections.texels.empty(); }
};

/**
 * @brief builds the maps of an environment, which takes about 25 ms on 4 cores
 * @param radiance gives the light coming from a direction (unit length, world space, y up), linear, not negative
 * @param size texels per side of the sharp reflections, from 16 to 512, rounded down to a power of 2
 */
environment_t environment_build(const std::function<vec3f_t(vec3f_t)> &radiance, int size = 256);

/**
 * @brief an environment from a panorama as cameras and renderers make them, see panorama.hpp. a sun in it can be taken out
 *        beforehand with panorama_take_sun(), it casts shadows then
 */
environment_t environment_from_panorama(const hdr_image_t &panorama, int size = 512);

/**
 * @brief environment_from_panorama() of a Radiance .hdr file. hdr_load() gives the panorama itself, to show it behind
 *        the meshes with renderer_t::render_background()
 * @return false when the file can't be read or isn't one
 */
bool environment_load(const char *path, environment_t *environment, std::string *error);

/**
 * @brief the light coming from direction in the built-in photo studio: a soft light from the upper left, a weaker one
 *        from the right, a strip from behind, and a room fading to a darker floor
 */
vec3f_t environment_studio_radiance(vec3f_t direction);

/**
 * @brief the environment of environment_studio_radiance(), what SHADE_PBR uses when render_settings_t has none. built
 *        when it is asked for the first time (about 25 ms on 4 cores), safe to call from several threads
 */
const environment_t &environment_studio();

/**
 * @brief rgb to RGB9E5, rounded to nearest. negative and nan channels become 0, too big ones 65408
 */
uint32_t rgb9e5_pack(vec3f_t rgb);

vec3f_t rgb9e5_unpack(uint32_t packed);

} // namespace openrast
