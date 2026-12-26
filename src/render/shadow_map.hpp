#pragma once

/**
 * @file
 * @brief shadow maps: the depth of the scene as seen from one directional light
 */

#include "../rasterizer/math/mat4.h"
#include "camera.hpp"
#include "lighting.hpp"
#include <cstdint>
#include <vector>

namespace openrast {

// a shadow map has at most this many texels per side (64 MiB of depth)
constexpr uint32_t SHADOW_MAP_MAX_SIZE = 4096;

/**
 * @brief what one directional light sees of the scene, for shadows
 * @note shadow_map_aim() points it at the scene, renderer_t::render_shadow_map() draws the meshes that cast
 *       shadows into it, render_settings_t::shadows hands it to renderer_t::render_mesh()
 */
struct shadow_map_t {
    uint32_t size = 0;         // texels per side
    int light = -1;            // index of the light in the lighting it was aimed with, -1 = not aimed
    vec3f_t direction = {};    // world space, unit, towards the light
    float radius = 0.0f;       // of the sphere it covers, world units
    float texel = 0.0f;        // world units per texel
    mat4f_t view_projection;   // world space -> clip space of the light, orthographic
    mat4f_t world_to_texel;    // world space -> texel x, texel y (texel (i, j) covers [i, i + 1) x [j, j + 1)), NDC depth
    std::vector<float> depth;  // size * size, row by row, NDC depth seen from the light, infinity where nothing is
    bool empty = true;         // nothing drawn since it was aimed, render_shadow_map() clears it first
    // how big the light looks, the radius of its disc in radians: that of the light it was aimed with, but it can be changed at any
    // time. the edges of shadows get wider with the distance from what casts them, 0 makes all equally sharp
    float disc = 0.0f;
    // which drawing depth has, render_shadow_map() gives every one another number. after changing depth by hand it has to be 0
    uint64_t drawing = 0;
};

/**
 * @brief points map along light number light of lighting at the sphere (center, radius) in world space
 * @param camera turns a light that follows the camera into world space, so the map has to be aimed again when
 *        such a light moves with the camera
 * @param size texels per side, at most SHADOW_MAP_MAX_SIZE. more make sharper shadows; when the sphere about fills
 *        the view, as many as the shorter side of the view has pixels is enough
 * @note only what is inside the sphere casts shadows, so it has to hold everything that should. what receives
 *       shadows can be anywhere: a floor around the sphere gets the shadows that fall onto it
 * @return false when the light doesn't exist or has no direction, map then makes no shadows
 */
bool shadow_map_aim(shadow_map_t *map, const lighting_t &lighting, int light, const camera_t &camera, vec3f_t center, float radius, uint32_t size);

} // namespace openrast
