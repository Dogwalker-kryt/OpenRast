/**
 * @file
 * @brief what the model fuzzers do with a mesh they could build: render it into a small framebuffer with 2 threads,
 *        the flag byte of the input picks the shading, culling, filter, camera, lights, shadows and the background. the
 *        tests run it with every flag byte
 */
#pragma once

#include "../../src/render/camera.hpp"
#include "../../src/render/mesh.hpp"
#include "../../src/render/renderer.hpp"
#include "../../src/render/shadow_map.hpp"
#include <cstdint>

inline void fuzz_render(const openrast::mesh_t &mesh, const uint8_t flags) {
    using namespace openrast;
    static renderer_t renderer(2);
    static openrast::FB2 *fb = openrast::create_FB2(67, 45);
    static openrast::DB *db = openrast::create_DB(67, 45);
    camera_t camera;
    camera.yaw = (flags & 7) * 0.9f;
    camera.pitch = ((flags >> 3) & 3) * 0.5f - 0.7f;
    camera.distance = (flags & 32) ? 0.3f : fit_camera_distance(&camera, 67.0f / 45.0f); // close: near plane clipping
    const mat4f_t matrix = fit_model_matrix(&mesh);
    render_settings_t settings;
    settings.shade = static_cast<shade_mode_t>(flags % SHADE_MODE_COUNT);
    settings.cull_backfaces = (flags & 16) != 0;
    settings.filter = static_cast<texture_filter_t>((flags >> 2) % FILTER_COUNT);
    settings.msaa = ((flags >> 1) ^ (flags >> 5)) & 1 ? 4 : 1;
    settings.lighting = lighting_preset(static_cast<lighting_preset_t>((flags / 3) % LIGHTING_PRESET_COUNT));
    settings.lighting.lights[0].disc = 0.1f;
    settings.environment_turn = static_cast<float>(flags) * 0.4f;

    // shadows from one of the lights if there are any, into a small map of any size, not only powers of two
    static shadow_map_t shadow_map;
    if (settings.lighting.count > 0 && (((flags >> 2) ^ (flags >> 6)) & 1)) {
        const int light = (flags >> 4) % settings.lighting.count;
        if (shadow_map_aim(&shadow_map, settings.lighting, light, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 5 + flags % 61)) {
            renderer.render_shadow_map(&shadow_map, &mesh, &matrix);
            settings.shadows = &shadow_map;
        }
    }
    const color_t clear = 0xFF000000u;
    renderer.render_mesh(fb, db, &mesh, &matrix, &camera, &settings, &clear);

    // noise of any brightness behind it, with and without a ground
    static const hdr_image_t noise = [] {
        hdr_image_t image;
        image.width = 7;
        image.height = 3;
        for (uint32_t i = 0; i < image.width * image.height; ++i) image.pixels.push_back((i + 1) * 0x9E3779B9u);
        return image;
    }();
    if (((flags >> 1) ^ (flags >> 7)) & 1) {
        ground_t ground;
        ground.height = -0.8f;
        ground.eye = (flags & 8) ? 1.5f : 0.0f;
        if (flags & 16) ground.shadow = {0.9f, 0.6f, 0.3f};
        renderer.render_background(fb, db, &noise, &camera, &settings, (flags & 1) ? &ground : nullptr);
    }
}
