/**
 * @file
 * @brief the lighting presets
 */

#include "lighting.hpp"
#include <cstring>

namespace openrast {

lighting_t lighting_preset(const lighting_preset_t preset) {
    lighting_t lighting;

    switch (preset) {
        case LIGHTING_SUN: {
            lighting.ambient = {0.22f, 0.23f, 0.26f}; // a bit of blue sky in the shadows
            directional_light_t &sun = lighting.lights[0];
            sun.direction = {0.45f, 1.0f, 0.3f};
            sun.diffuse = {0.85f, 0.83f, 0.78f};
            sun.specular = {0.35f, 0.34f, 0.32f};
            sun.follow_camera = false;
            break;
        }

        case LIGHTING_STUDIO: {
            lighting.ambient = {0.07f, 0.07f, 0.09f};
            lighting.count = 3;
            // key: warm, from the upper left in front
            lighting.lights[0].direction = {-0.6f, 0.7f, 0.8f};
            lighting.lights[0].diffuse = {0.9f, 0.76f, 0.6f};
            lighting.lights[0].specular = {0.4f, 0.36f, 0.3f};
            // fill: cool and weak, from the right
            lighting.lights[1].direction = {0.9f, 0.05f, 0.45f};
            lighting.lights[1].diffuse = {0.16f, 0.24f, 0.4f};
            lighting.lights[1].specular = {0.0f, 0.0f, 0.0f};
            // rim: from behind and above, lights the outline
            lighting.lights[2].direction = {0.25f, 0.6f, -1.0f};
            lighting.lights[2].diffuse = {0.55f, 0.6f, 0.7f};
            lighting.lights[2].specular = {0.3f, 0.32f, 0.36f};
            break;
        }

        case LIGHTING_NONE:
            lighting.ambient = {0.0f, 0.0f, 0.0f};
            lighting.count = 0;
            break;

        case LIGHTING_CAMERA:
        default:
            break;
    }
    return lighting;
}

const char *lighting_preset_name(const lighting_preset_t preset) {
    switch (preset) {
        case LIGHTING_CAMERA: return "camera";
        case LIGHTING_SUN: return "sun";
        case LIGHTING_STUDIO: return "studio";
        case LIGHTING_NONE: return "none";
        default: return "?";
    }
}

bool lighting_preset_parse(const char *name, lighting_preset_t *preset) {
    for (int i = 0; i < LIGHTING_PRESET_COUNT; ++i) {
        if (std::strcmp(name, lighting_preset_name(static_cast<lighting_preset_t>(i))) == 0) {
            *preset = static_cast<lighting_preset_t>(i);
            return true;
        }
    }
    return false;
}

} // namespace openrast
