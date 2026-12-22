#pragma once

/**
 * @file
 * @brief application state shared by the command line, the window and the benchmark: loading the model, drawing a frame, the benchmark loop
 */

#include "rasterizer/openrast_rasterizer.hpp"
#include "rasterizer/math/mat4.h"
#include "obj_parser/obj_parser.h"
#include "gltf/gltf.hpp"
#include "render/camera.hpp"
#include "render/environment.hpp"
#include "render/mesh.hpp"
#include "render/renderer.hpp"
#include "render/shadow_map.hpp"
#include "log.h"
#if OPENRAST_HAVE_GTK
#include <gtk/gtk.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

// the viewer uses the whole library, and this header is only part of the viewer (it is not installed)
using namespace openrast;

// half the side of the -floor square, the model fits into a sphere with radius 1
constexpr float FLOOR_HALF_SIZE = 3.0f;
constexpr vec3f_t FLOOR_COLOR = {0.72f, 0.72f, 0.72f};

constexpr float MIN_EXPOSURE = 0.001f, MAX_EXPOSURE = 1000.0f;
// pbr shading with lights: this much of the environment and a light are together about as bright as the environment alone,
// and shadows are dark enough to see
constexpr float ENVIRONMENT_BESIDE_LIGHTS = 0.5f;

struct application_t {
    openrast::FB2 *frame_buffer_ = nullptr;
    openrast::DB *depth_buffer = nullptr;

#if OPENRAST_HAVE_GTK
    GtkApplication *gtk_app_ = nullptr;
    GtkWidget *window_ = nullptr;
    GtkWidget *area_ = nullptr;
#endif

    bool use_gtk_ = false;
    bool write_ppm = false;
    char ppm_file_name[256];
    const char *png_file_path = nullptr; // -png, points into argv
    bool use_depth_buffer = false;
    uint64_t width = WIDTH;
    uint64_t height = HEIGHT;

    const char *model_path = nullptr; // -model (or -obj), points into argv
    mesh_t mesh{};
    bool has_model = false;
    mat4f_t model_matrix = mat4f_identity();
    camera_t camera{};
    camera_t home_camera{}; // what R in the window resets to
    render_settings_t settings{}; // rasterize_frame() fills in the lights, the shadows and the environment
    lighting_preset_t lights = LIGHTING_CAMERA;   // of flat and smooth shading
    lighting_preset_t pbr_lights = LIGHTING_NONE; // of pbr shading, on top of the light of the environment
    const char *environment_path = nullptr; // -env, points into argv
    environment_t environment;              // of that file, empty: the built-in one
    float metallic = -1.0f;                 // -metallic and -roughness of all materials, below 0: what they say
    float roughness = -1.0f;
    bool shadows = false;    // -shadows: the first light casts shadows
    bool show_floor = false; // -floor: a floor under the model
    shadow_map_t shadow_map;
    mesh_t floor_mesh;
    unsigned threads = 0; // 0 = one per cpu core
    std::unique_ptr<renderer_t> renderer;

    uint32_t bench_frames = 0;
    float zoom = 1.0f; // -zoom, multiplies the camera distance load_model() fits

    // interactive window
    bool spinning = true;        // camera turns by itself until the model gets dragged
    bool needs_render = true;    // something changed since the last frame
    float drag_start_yaw = 0.0f;
    float drag_start_pitch = 0.0f;
    vec3f_t drag_start_target{};

    // real time stats for the gtk window title
    int64_t last_frame_time_us = 0;
    int64_t stats_window_start_us = 0;
    uint32_t stats_frames = 0;
    double stats_raster_ms = 0.0;
    uint64_t realtime_frames = 0;
    double realtime_raster_ms = 0.0;

    int8_t exit_code{0};
};

inline void free_state(application_t *state) {
    if (state->frame_buffer_) {
        openrast::destroy_FB2(state->frame_buffer_);
        state->frame_buffer_ = nullptr;
    }

    if (state->depth_buffer) {
        openrast::destroy_DB(state->depth_buffer);
        state->depth_buffer = nullptr;
    }

    state->mesh = mesh_t{};
    state->renderer.reset();
    state->has_model = false;
}

inline double elapsed_ms(const std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

/**
 * @brief texels per side of the shadow map for -shadows: the power of two at or above the shorter side of the view.
 *        the model fills a bit less than that side, so this is about a texel per pixel or more; twice as many
 *        texels look the same and cost twice as much
 */
inline uint32_t shadow_map_size(const application_t *state) {
    const uint32_t wanted = std::min(state->width, state->height);
    uint32_t size = 256;
    while (size < wanted && size < SHADOW_MAP_MAX_SIZE) size *= 2;
    return size;
}

/**
 * @brief the lights of the shading mode that is on. pbr shading has the light of the environment and gets along without
 *        any, but only a light casts shadows
 */
inline lighting_preset_t current_lights(const application_t *state) {
    if (state->settings.shade != SHADE_PBR) return state->lights;
    return state->pbr_lights == LIGHTING_NONE && state->shadows ? LIGHTING_SUN : state->pbr_lights;
}

/**
 * @brief a square floor at height y, side 2 * half, facing up
 */
inline mesh_t make_floor(const float y, const float half, const vec3f_t color) {
    mesh_t floor;
    floor.positions = {{-half, y, -half}, {-half, y, half}, {half, y, half}, {half, y, -half}};
    floor.normals.assign(4, {0.0f, 1.0f, 0.0f});
    floor.colors.assign(4, color);
    floor.indexes = {0, 1, 2, 0, 2, 3}; // counter clockwise seen from above
    floor.face_normals.assign(2, {0.0f, 1.0f, 0.0f});
    floor.face_colors.assign(2, color);
    floor.uniform_color = true;
    floor.uniform_rgb = color;
    return floor;
}

/**
 * @brief -metallic and -roughness take the place of what a material says. its maps still vary it
 */
inline void override_surface(const application_t *state, surface_t *surface) {
    if (state->metallic >= 0.0f) surface->metallic = state->metallic;
    if (state->roughness >= 0.0f) surface->roughness = state->roughness;
}

/**
 * @brief reads the panorama of -env
 */
inline bool load_environment(application_t *state) {
    const auto start = std::chrono::steady_clock::now();
    std::string error;
    if (!environment_load(state->environment_path, &state->environment, &error)) {
        log_error("%s: %s", state->environment_path, error.c_str());
        return false;
    }
    log_info("environment   " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " · loaded in %.0f ms" ANSI_RESET, state->environment_path, elapsed_ms(start));
    return true;
}

/**
 * @brief reads state->model_path (obj, or glTF 2.0 when it ends in .gltf or .glb), builds the render mesh and points
 *        the camera at it
 */
inline bool load_model(application_t *state) {
    const auto start = std::chrono::steady_clock::now();
    const bool gltf = is_gltf_path(state->model_path);

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    double materials_ms = -1.0; // a glTF file brings its materials along, they take part of the parse time
    if (gltf) {
        std::string error;
        if (!gltf_load(state->model_path, &model, &library, &warnings, &error)) {
            log_error("%s: %s", state->model_path, error.c_str());
            obj_free(&model);
            return false;
        }
    } else if (!obj_load(state->model_path, &model)) {
        log_error("%s", model.error);
        obj_free(&model);
        return false;
    }
    const double parse_ms = elapsed_ms(start);

    if (!gltf) {
        const auto materials_start = std::chrono::steady_clock::now();
        if (!materials_load(state->model_path, &model, &library, &warnings)) {
            obj_free(&model);
            log_error("out of memory while loading the materials");
            return false;
        }
        materials_ms = elapsed_ms(materials_start);
    }

    for (material_t &material : library.materials) override_surface(state, &material.surface);
    override_surface(state, &library.default_surface);

    const auto build_start = std::chrono::steady_clock::now();
    const bool built = mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &state->mesh);
    const size_t obj_vertices = model.vertex_count;
    const size_t obj_faces = model.face_count;
    const size_t material_count = model.material_name_count;
    obj_free(&model);

    if (!built) {
        log_error("out of memory while building the mesh");
        return false;
    }
    const double build_ms = elapsed_ms(build_start);

    state->has_model = true;
    state->model_matrix = fit_model_matrix(&state->mesh);

    // the floor touches the lowest point of the model
    float lowest = state->mesh.positions.empty() ? -1.0f : INFINITY;
    for (const vec3f_t &p : state->mesh.positions) {
        lowest = std::min(lowest, mat4f_mul_vec4f(&state->model_matrix, {p.x, p.y, p.z, 1.0f}).y);
    }
    state->floor_mesh = make_floor(lowest, FLOOR_HALF_SIZE, FLOOR_COLOR);
    state->camera.distance = fit_camera_distance(&state->camera, static_cast<float>(state->width) / static_cast<float>(state->height));
    state->home_camera = state->camera;

    const mesh_t &mesh = state->mesh;
    log_info("model         " ANSI_BOLD "%s" ANSI_RESET, state->model_path);
    log_info("              " ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " vertices · " ANSI_RESET
             ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " faces · " ANSI_RESET
             ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " triangles" ANSI_RESET,
             obj_vertices, obj_faces, mesh.triangle_count());
    log_info("              " ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " render vertices · normals " ANSI_RESET "%s"
             ANSI_GRAY " · " ANSI_RESET "%s" ANSI_GRAY " · parsed in %.0f ms, built in %.0f ms" ANSI_RESET,
             mesh.vertex_count(),
             mesh.computed_normal_corners == 0 ? "from file" : (mesh.file_normal_corners == 0 ? "computed" : "file + computed"),
             mesh.uniform_color ? "one color" : "vertex colors",
             parse_ms, build_ms);

    if (material_count > 0) {
        char loaded[48] = "loaded with the model";
        if (materials_ms >= 0.0) std::snprintf(loaded, sizeof(loaded), "loaded in %.0f ms", materials_ms);
        log_info("              " ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " materials · " ANSI_RESET ANSI_BOLD "%zu" ANSI_RESET
                 ANSI_GRAY " textures%s · %s" ANSI_RESET,
                 material_count, library.images.size(), mesh.textured() ? "" : " (none used)", loaded);
        // the images of cutout materials
        std::vector<bool> cutout(library.images.size(), false);
        for (const material_t &m : library.materials) {
            if (m.image >= 0 && static_cast<size_t>(m.image) < cutout.size() && m.alpha_cutoff > 0.0f) cutout[static_cast<size_t>(m.image)] = true;
        }
        for (size_t i = 0; i < library.images.size(); ++i) {
            log_info("              " ANSI_GRAY "texture " ANSI_RESET "%s" ANSI_GRAY " · %u × %u · %d mip levels%s" ANSI_RESET,
                     library.image_paths[i].c_str(), library.images[i].width, library.images[i].height,
                     mesh.textured() ? mesh.textures[i + 1].levels : 0, cutout[i] ? " · cutout" : "");
        }
    }
    for (const std::string &warning : warnings) log_warn("%s", warning.c_str());

    if (mesh.reoriented_triangles > 0) {
        log_info("              " ANSI_GRAY "flipped " ANSI_RESET ANSI_BOLD "%zu" ANSI_RESET
                 ANSI_GRAY " triangles wound against their neighbours" ANSI_RESET, mesh.reoriented_triangles);
    }
    if (mesh.triangle_count() == 0) log_warn("the model has no faces, nothing will be drawn");
    return true;
}

/**
 * @brief the built in demo, 4 flat triangles without depth
 */
inline void draw_triangles(openrast::FB2 *fb) {
    vertex_t v0 = {{600.0f, 180.0f, 0.0f, 1.0f}, WHITE};
    vertex_t v0_1 = {{500.0f, 180.0f, 0.0f, 1.0f}, WHITE};
    vertex_t v1 = {{500.0f, 260.0f, 0.0f, 1.0f}, WHITE};
    vertex_t v2 = {{600.0f, 260.0f, 0.0f, 1.0f}, WHITE};
    vertex_t master_point = {{550.0f, 100.0f, 0.0f, 1.0f}, WHITE};

    triangle_t tri1 = {master_point, v1, v0_1};
    triangle_t tri2 = {master_point, v1, v2};
    triangle_t tri3 = {master_point, v0_1, v0};
    triangle_t tri4 = {master_point, v2, v0};

    openrast::fill_triangle_avx2(fb, &tri3, RED);
    openrast::fill_triangle_avx2(fb, &tri1, WHITE);
    openrast::fill_triangle_avx2(fb, &tri2, GREEN);
    openrast::fill_triangle_avx2(fb, &tri4, BLUE);
}

/**
 * @brief clears the buffers and draws one frame, the loaded model or the demo triangles
 */
inline void rasterize_frame(application_t *state) {
    if (state->has_model) {
        render_settings_t settings = state->settings;
        settings.lighting = lighting_preset(current_lights(state));
        settings.environment = state->environment.empty() ? nullptr : &state->environment;
        if (current_lights(state) != LIGHTING_NONE) settings.environment_brightness = ENVIRONMENT_BESIDE_LIGHTS;
        settings.shadows = nullptr;
        // the model fits into a sphere with radius 1 around the origin, everything that casts shadows. aimed every
        // frame, the light may follow the camera
        if (state->shadows && shadow_map_aim(&state->shadow_map, settings.lighting, 0, state->camera, {0.0f, 0.0f, 0.0f}, 1.0f, shadow_map_size(state))) {
            state->renderer->render_shadow_map(&state->shadow_map, &state->mesh, &state->model_matrix);
            settings.shadows = &state->shadow_map;
        }

        // the renderer clears its tiles itself, every thread its own
        const color_t background = BLACK;
        state->renderer->render_mesh(state->frame_buffer_, state->depth_buffer, &state->mesh, &state->model_matrix,
                                     &state->camera, &settings, &background);
        if (state->show_floor) {
            const mat4f_t identity = mat4f_identity();
            state->renderer->render_mesh(state->frame_buffer_, state->depth_buffer, &state->floor_mesh, &identity,
                                         &state->camera, &settings, nullptr);
        }
        return;
    }

    openrast::clear_buf_FB2(state->frame_buffer_, BLACK);
    if (state->depth_buffer) openrast::clear_DB(state->depth_buffer, INFINITY);
    draw_triangles(state->frame_buffer_);
}

/**
 * @return how long rasterize_frame() took in milliseconds
 */
inline double rasterize_frame_timed(application_t *state) {
    const auto start = std::chrono::steady_clock::now();
    rasterize_frame(state);
    return elapsed_ms(start);
}

inline size_t frame_triangle_count(const application_t *state) {
    return state->has_model ? state->mesh.triangle_count() : 4;
}

/**
 * @brief renders bench_frames frames while the camera does one full turn and prints frame time stats
 * @note the camera yaw is restored afterwards
 */
inline void run_benchmark(application_t *state) {
    constexpr uint32_t warmup_frames = 5;
    constexpr float two_pi = 6.28318530718f;
    const float start_yaw = state->camera.yaw;
    const uint32_t frames = state->bench_frames;

    log_bench(ANSI_BOLD "%u" ANSI_RESET " frames" ANSI_GRAY " (+%u warmup) · " ANSI_RESET
              ANSI_BOLD "%lu × %lu" ANSI_RESET ANSI_GRAY " · " ANSI_RESET "%s" ANSI_GRAY " shading · culling " ANSI_RESET "%s"
              ANSI_GRAY " · msaa " ANSI_RESET "%s" ANSI_GRAY " · lights " ANSI_RESET "%s" ANSI_GRAY " · shadows " ANSI_RESET "%s%s"
              ANSI_GRAY " · " ANSI_RESET ANSI_BOLD "%u" ANSI_RESET ANSI_GRAY " threads · " ANSI_RESET
              ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " triangles per frame" ANSI_RESET,
              frames, warmup_frames, state->width, state->height,
              shade_mode_name(state->settings.shade), state->settings.cull_backfaces ? "on" : "off",
              state->settings.msaa == 4 ? "4x" : "off", lighting_preset_name(current_lights(state)), state->shadows ? "on" : "off",
              state->show_floor ? ANSI_GRAY " · floor" ANSI_RESET : "",
              state->renderer ? state->renderer->threads() : 1u, frame_triangle_count(state));

    for (uint32_t i = 0; i < warmup_frames; ++i) rasterize_frame(state);

    std::vector<double> times(frames);
    double total_ms = 0.0;

    for (uint32_t i = 0; i < frames; ++i) {
        state->camera.yaw = start_yaw + two_pi * static_cast<float>(i) / static_cast<float>(frames);
        times[i] = rasterize_frame_timed(state);
        total_ms += times[i];
    }

    state->camera.yaw = start_yaw;
    std::sort(times.begin(), times.end());

    const double avg_ms = total_ms / frames;
    const double median_ms = times[frames / 2];
    const double p99_ms = times[std::min<size_t>(frames - 1, static_cast<size_t>(frames * 0.99))];
    const double fps = 1000.0 / avg_ms;
    const double tris_per_sec = static_cast<double>(frame_triangle_count(state)) * fps;

    log_bench("avg " ANSI_BOLD "%.3f ms" ANSI_RESET ANSI_GRAY "  →  " ANSI_RESET ANSI_BOLD ANSI_GREEN "%.1f fps" ANSI_RESET
              ANSI_GRAY "  ·  " ANSI_RESET ANSI_BOLD "%.2f M" ANSI_RESET " triangles/s",
              avg_ms, fps, tris_per_sec / 1.0e6);
    log_bench(ANSI_GRAY "median " ANSI_RESET "%.3f" ANSI_GRAY "  min " ANSI_RESET "%.3f"
              ANSI_GRAY "  max " ANSI_RESET "%.3f" ANSI_GRAY "  p99 " ANSI_RESET "%.3f" ANSI_GRAY " ms" ANSI_RESET,
              median_ms, times.front(), times.back(), p99_ms);
}
