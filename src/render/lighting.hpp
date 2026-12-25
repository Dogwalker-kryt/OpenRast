#pragma once

/**
 * @file
 * @brief the lights of a scene: ambient light and up to MAX_LIGHTS directional lights with colors
 */

#include "../rasterizer/vector/vec.h"

namespace openrast {

constexpr int MAX_LIGHTS = 4;
constexpr float SUN_DISC = 0.0047f; // directional_light_t::disc of the real sun

/**
 * @brief a light infinitely far away, like the sun: it comes from the same direction everywhere
 * @note surfaces get diffuse * max(n · l, 0) of their color and specular * max(n · h, 0)^32 on top (blinn phong,
 *       h is halfway between the light and the viewer, who counts as infinitely far away)
 */
struct directional_light_t {
    vec3f_t direction = {0.4f, 0.6f, 1.0f};   // towards the light, any length but 0
    vec3f_t diffuse = {0.85f, 0.85f, 0.85f};  // how much it lights a surface that faces it, per channel
    vec3f_t specular = {0.35f, 0.35f, 0.35f}; // the highlight, per channel, added on top of the surface color
    // true: direction is in view space (x right, y up, z towards the viewer) and the light moves with the camera.
    // false: world space, the light stays where it is when the camera moves
    bool follow_camera = true;
    // the radius of its disc in the sky in radians, like SUN_DISC. when it isn't 0 renderer_t::render_background() shows it, and the
    // edges of its shadows get softer with the distance from what casts them, see shadow_map_t::disc
    float disc = 0.0f;
};

/**
 * @brief ambient light plus count directional lights, the default is one white light from the upper right that
 *        moves with the camera
 */
struct lighting_t {
    vec3f_t ambient = {0.15f, 0.15f, 0.15f}; // every surface gets this much of its color, per channel
    int count = 1;                           // lights[0] to lights[count - 1] are used, at most MAX_LIGHTS
    directional_light_t lights[MAX_LIGHTS];
};

enum lighting_preset_t : uint8_t {
    LIGHTING_CAMERA, // the default: one light from the upper right that moves with the camera
    LIGHTING_SUN,    // one white light high up in the world, shadows fall down onto a floor
    LIGHTING_STUDIO, // a warm key light, a cool fill light from the other side and a rim light from behind
    LIGHTING_NONE,   // no light at all, for SHADE_PBR: it has the light of the environment
    LIGHTING_PRESET_COUNT
};

/**
 * @return the lights of preset, LIGHTING_CAMERA for anything unknown
 */
lighting_t lighting_preset(lighting_preset_t preset);

const char *lighting_preset_name(lighting_preset_t preset);

/**
 * @return false if name isn't one of "camera", "sun", "studio", "none"
 */
bool lighting_preset_parse(const char *name, lighting_preset_t *preset);

} // namespace openrast
