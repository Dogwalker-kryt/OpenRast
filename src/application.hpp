#pragma once

/**
 * @file
 * @brief application state shared by the command line, the window and the benchmark: loading the model, drawing a frame, the benchmark loop
 */

#include "rasterizer/openrast_rasterizer.hpp"
#include "rasterizer/math/mat4.h"
#include "obj_parser/obj_parser.h"
#include "gltf/gltf.hpp"
#include "image/alpha.hpp"
#include "image/image.hpp"
#include "render/animation.hpp"
#include "render/camera.hpp"
#include "render/environment.hpp"
#include "render/mesh.hpp"
#include "render/panorama.hpp"
#include "render/renderer.hpp"
#include "render/shadow_map.hpp"
#include "render/sky.hpp"
#include "render/soft_shadows.hpp"
#include "log.h"
#if OPENRAST_HAVE_GTK
#include <gtk/gtk.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <new>
#include <string>
#include <vector>

// the viewer uses the whole library, and this header is only part of the viewer (it is not installed)
using namespace openrast;

// half the side of the -floor square, the model fits into a sphere with radius 1
constexpr float FLOOR_HALF_SIZE = 3.0f;
// how far it lies below the model. some have a floor of their own, both would show through each other at the same height
constexpr float FLOOR_GAP = 1e-3f;
constexpr vec3f_t FLOOR_COLOR = {0.72f, 0.72f, 0.72f};

constexpr float MIN_EXPOSURE = 0.001f, MAX_EXPOSURE = 1000.0f;
constexpr float GLOW = 0.2f; // enough for a lamp to look like one, and hardly anything around a highlight
// pbr shading with lights: this much of the environment and a light are together about as bright as the environment alone,
// and shadows are dark enough to see
constexpr float ENVIRONMENT_BESIDE_LIGHTS = 0.5f;

// the benchmark shows an animation as fast as most monitors do, one frame after the other. the keys , and . step through it
constexpr double ANIMATION_FRAME = 1.0 / 60.0, ANIMATION_STEP = 1.0 / 30.0;

constexpr float RADIANS_TO_DEGREES = 57.2957795f;
// where the sun of the sky is, in degrees: to the right behind the camera at the start, and not lower than at night
constexpr float SUN_SIDE = 165.0f, SUN_MIN_HEIGHT = -18.0f, SUN_MAX_HEIGHT = 90.0f;
// how much a blurred background is blurred, in radians: 3 degrees
constexpr float BACKGROUND_BLUR = 0.052f;
// how high above the ground a panorama was taken, in world units. the model has a radius of 1, so most panoramas show the
// ground around something about 1 m big
constexpr float PANORAMA_EYE = 3.0f;

// soft shadows of a model that moves may take this many milliseconds in the window, and longer only in fewer frames in a row than this
constexpr double SOFT_MOST_MS = 1000.0 / 30.0;
constexpr uint32_t SOFT_SLOW_FRAMES = 5;

// where the light from all around comes from in pbr shading
enum environment_kind_t : uint8_t { ENVIRONMENT_STUDIO, ENVIRONMENT_SKY, ENVIRONMENT_FILE, ENVIRONMENT_KIND_COUNT };
// how it looks behind the model, off: application_t::page is there
enum background_t : uint8_t { BACKGROUND_OFF, BACKGROUND_SHARP, BACKGROUND_BLURRED, BACKGROUND_COUNT };

/**
 * @brief what soft shadows depend on, besides the model
 */
struct soft_scene_t {
    uint32_t directions = 0;  // 0 = there is no scene
    bool quick = false;       // see SOFT_SHADOWS_QUICK. they make do with a quarter of the directions
    uint32_t pose = 0;        // application_t::pose_number
    uint32_t bounces = 0;
    uint32_t environment = 0; // application_t::environment_number
    float turn = 0.0f;        // of the environment
    bool ground = false;
    bool shadows = false;     // of the first light
    bool sun = false;         // the environment has one, that is the first light then
    lighting_preset_t lights = LIGHTING_NONE;
    culling_t culling = CULLING_AUTO;

    bool operator==(const soft_scene_t &other) const {
        return directions == other.directions && quick == other.quick && pose == other.pose && bounces == other.bounces && environment == other.environment && turn == other.turn &&
               ground == other.ground && shadows == other.shadows && sun == other.sun && lights == other.lights && culling == other.culling;
    }
};

constexpr float PAGE_FADE = 0.15f; // see ground_t::fade

constexpr double TURNTABLE_SECONDS = 6.0; // about how long an animated picture is when nobody says it
constexpr uint32_t TURNTABLE_FPS = 25;
constexpr float WEBP_QUALITY = 85.0f;

/**
 * @brief -turntable: an animated picture for which the camera goes around the model, and an animation goes on meanwhile
 */
struct turntable_t {
    bool wanted = false;
    double seconds = 0.0;                       // 0 = see turntable_seconds()
    uint32_t frames_per_second = TURNTABLE_FPS; // -fps
    float turns = 1.0f;                         // -turns: 0 = the camera stands still, less = the other way around
};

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
    const char *png_file_path = nullptr;  // -png, points into argv
    const char *webp_file_path = nullptr; // -webp, the same
    float webp_quality = WEBP_QUALITY;    // -quality
    turntable_t turntable;                // those become animated ones
    bool use_depth_buffer = false;
    size_t width = WIDTH;
    size_t height = HEIGHT;

    const char *model_path = nullptr; // -model (or -obj), points into argv
    mesh_t mesh{};
    bool has_model = false;
    mat4f_t model_matrix = mat4f_identity();
    const char *animation_name = nullptr; // -animation, points into argv: the name or the number of a clip, or off. null = all that go together
    animation_t animation;                // what moves in the model, empty when nothing does
    std::vector<std::vector<size_t>> plays; // what the model can do: each one is some clips that play at the same time
    size_t play = 0;                      // the one it does, in there
    double animation_time = 0.0;          // -time, in seconds, and how far it has got since
    double posed_time = NAN;              // when the pose is from the model is in. NAN = it has to get a new one
    uint32_t pose_number = 0;             // every pose gets another one
    camera_t camera{};
    camera_t home_camera{}; // what R in the window resets to
    render_settings_t settings{}; // rasterize_frame() fills in the lights, the shadows, the environment and the glow
    lighting_preset_t lights = LIGHTING_CAMERA;   // of flat and smooth shading
    lighting_preset_t pbr_lights = LIGHTING_NONE; // of pbr shading, on top of the light of the environment
    environment_kind_t environment_kind = ENVIRONMENT_STUDIO; // -env
    const char *environment_path = nullptr; // the file of -env, points into argv
    float sun_height = 35.0f;               // -sun, in degrees
    background_t background = BACKGROUND_OFF; // -background sets this and the next two
    color_t page = BLACK;                     // what is behind the model without a background, in every shading mode
    bool transparent = false;                 // nobody knows that yet, for -png and -webp: see rasterize_transparent()
    // load_environment() makes these, they are empty for the studio, which is built in
    environment_t environment;     // without the sun
    hdr_image_t panorama;          // the picture of it
    hdr_image_t blurred_panorama;  // empty until it is needed
    bool has_sun = false;          // the sky has one, and some panoramas do
    directional_light_t sun;       // before the environment gets turned. its disc is 0 when panorama shows it already
    float sun_size = SUN_DISC;     // how big its disc is, for the edges of the shadows
    float metallic = -1.0f;        // -metallic and -roughness of all materials, below 0: what they say
    float roughness = -1.0f;
    uint32_t environment_number = 0; // of the environment load_environment() made last
    bool shadows = false;    // -shadows: the first light casts shadows
    bool show_floor = false; // -floor: a floor under the model
    shadow_map_t shadow_map;
    uint32_t shadow_pose = 0;    // the number of the pose in there
    float ground_height = -1.0f; // the lowest point of the model
    mesh_t floor_mesh;
    bool soft = true;        // -softshadows: those in the light of the environment
    uint32_t soft_directions = SOFT_SHADOWS_DIRECTIONS;
    uint32_t bounces = SOFT_SHADOWS_BOUNCES; // -bounces: how often light goes on from surface to surface
    float glow = GLOW; // -glow: how much light very bright things give what is around them in the picture, 0 = none. only with pbr
    uint32_t soft_per_frame = UINT32_MAX;    // see render_soft_shadows(). the window spreads the work over frames
    soft_shadows_t soft_shadows, next_soft_shadows; // the frames use the first until the next are done
    soft_scene_t soft_scene, next_soft_scene;       // and what they are for
    uint32_t soft_slow_frames = 0;                  // in a row, in which those for a model that moves took too long for the window
    bool soft_said = false;                         // how long they take. in an animated picture every frame can need others
    unsigned threads = 0; // 0 = one per cpu core
    std::unique_ptr<renderer_t> renderer;

    uint32_t bench_frames = 0;
    float zoom = 1.0f; // -zoom, multiplies the camera distance load_model() fits

    // files that came after the command line, model_path and environment_path point to them then
    std::string opened_model, opened_environment;

    // interactive window
    std::vector<std::string> to_open; // files that were dropped or chosen. they are opened a moment later
    std::string notice;               // the title says this for a while, instead of how fast the frames come
    int64_t notice_until_us = 0;
    bool playing = false;        // the animation goes on, in the benchmark too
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
    uint32_t stats_in_a_row = 0; // frames that came right after another one, and how long after it all together
    int64_t stats_in_a_row_us = 0;
    bool rendered_before = false; // the last time there was something to draw too
    size_t realtime_frames = 0;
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
    state->animation = animation_t{};
    state->plays.clear();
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
 * @brief whether the sun of the environment lights the model
 */
inline bool sun_shines(const application_t *state) {
    return state->settings.shade == SHADE_PBR && state->has_sun;
}

/**
 * @brief the lights of the shading mode that is on, without the sun of the environment. pbr shading has the light of the
 *        environment and gets along without any, but only a light casts shadows
 */
inline lighting_preset_t current_lights(const application_t *state) {
    if (state->settings.shade != SHADE_PBR) return state->lights;
    return state->pbr_lights == LIGHTING_NONE && state->shadows && !sun_shines(state) ? LIGHTING_SUN : state->pbr_lights;
}

inline const char *environment_name(const application_t *state) {
    switch (state->environment_kind) {
        case ENVIRONMENT_SKY: return "sky";
        case ENVIRONMENT_FILE: return "panorama";
        default: return "studio";
    }
}

/**
 * @brief current_lights() in words, with the sun of the environment
 */
inline std::string current_lights_name(const application_t *state) {
    const lighting_preset_t lights = current_lights(state);
    if (!sun_shines(state)) return lighting_preset_name(lights);
    std::string name = environment_name(state);
    if (lights != LIGHTING_NONE) name.append(" + ").append(lighting_preset_name(lights));
    return name;
}

/**
 * @brief what -background says: off, sharp, blurred, transparent, white, black, or a color as 6 hex digits with or without a # before them
 * @return false when it is something else, then nothing changes
 */
inline bool background_parse(const char *text, application_t *state) {
    const std::string name = text;
    background_t background = BACKGROUND_OFF;
    color_t page = BLACK;
    if (name == "sharp") {
        background = BACKGROUND_SHARP;
    } else if (name == "blurred") {
        background = BACKGROUND_BLURRED;
    } else if (name == "white") {
        page = WHITE;
    } else if (name != "off" && name != "black" && name != "transparent") {
        const std::string digits = name.substr(name[0] == '#' ? 1 : 0);
        if (digits.size() != 6 || digits.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return false;
        page = 0xFF000000u | static_cast<color_t>(std::stoul(digits, nullptr, 16));
    }
    state->background = background;
    state->page = page;
    state->transparent = name == "transparent";
    return true;
}

inline std::string background_name(const application_t *state) {
    if (state->transparent) return "transparent";
    if (state->background == BACKGROUND_SHARP) return "sharp";
    if (state->background == BACKGROUND_BLURRED) return "blurred";
    if (state->page == BLACK) return "off";
    if (state->page == WHITE) return "white";
    char name[8];
    snprintf(name, sizeof(name), "#%06x", state->page & 0xFFFFFFu);
    return name;
}

inline bool background_visible(const application_t *state) {
    return state->settings.shade == SHADE_PBR && state->background != BACKGROUND_OFF;
}

/**
 * @brief whether the floor is the ground of what is behind the model. that goes on forever, and on a page only the shadows on it can be
 *        seen. otherwise it is a gray mesh: a page that is black has no shadows, and without pbr there is no telling how dark they are
 */
inline bool floor_is_ground(const application_t *state) {
    return state->settings.shade == SHADE_PBR && (state->background != BACKGROUND_OFF || state->transparent || state->page != BLACK);
}

/**
 * @return whether every frame shows another pose of the model
 */
inline bool model_moves(const application_t *state) {
    return state->playing && !state->plays.empty();
}

/**
 * @brief a model that moves needs new ones for every frame. when that takes too long it has none in the window until it stops
 */
inline bool soft_shadows_visible(const application_t *state) {
    return state->settings.shade == SHADE_PBR && state->soft && !(model_moves(state) && state->soft_slow_frames >= SOFT_SLOW_FRAMES);
}

inline bool glow_visible(const application_t *state) {
    return state->settings.shade == SHADE_PBR && state->glow > 0.0f;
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
 * @brief makes the light from all around of state->environment_kind: computes the sky or reads the file
 * @return false when the file can't be read
 */
inline bool load_environment(application_t *state) {
    const auto start = std::chrono::steady_clock::now();
    ++state->environment_number;
    if (state->environment_kind == ENVIRONMENT_SKY) {
        const float up = state->sun_height / RADIANS_TO_DEGREES, side = SUN_SIDE / RADIANS_TO_DEGREES;
        sky_t sky = sky_build({std::cos(up) * std::sin(side), std::sin(up), -std::cos(up) * std::cos(side)});
        state->panorama = std::move(sky.panorama);
        state->has_sun = true;
        state->sun = sky.sun;
        state->sun_size = sky.sun.disc;
        // nothing in the sky needs more texels, and with 512 moving the sun takes twice as long
        state->environment = environment_from_panorama(state->panorama, 256);
        log_info("environment   " ANSI_BOLD "sky" ANSI_RESET ANSI_GRAY " · sun " ANSI_RESET ANSI_BOLD "%.1f°" ANSI_RESET ANSI_GRAY " high · computed in %.0f ms" ANSI_RESET,
                 state->sun_height, elapsed_ms(start));
    } else if (state->environment_kind == ENVIRONMENT_FILE) {
        hdr_image_t panorama;
        std::string error;
        if (!hdr_load(state->environment_path, &panorama, &error)) {
            log_error("%s: %s", state->environment_path, error.c_str());
            return false;
        }
        // the picture keeps its sun, only the light from all around has to do without it
        state->panorama = panorama;
        state->has_sun = panorama_take_sun(&panorama, &state->sun);
        state->sun_size = state->sun.disc;
        state->sun.disc = 0.0f;
        state->environment = environment_from_panorama(panorama);
        char sun[64] = "";
        if (state->has_sun) snprintf(sun, sizeof(sun), " · sun " ANSI_RESET ANSI_BOLD "%.1f°" ANSI_RESET ANSI_GRAY " high", std::asin(state->sun.direction.y) * RADIANS_TO_DEGREES);
        log_info("environment   " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " · %u × %u%s · loaded in %.0f ms" ANSI_RESET, state->environment_path, panorama.width, panorama.height, sun,
                 elapsed_ms(start));
    } else {
        state->environment = {};
        state->panorama = {};
        state->has_sun = false;
        log_info("environment   " ANSI_BOLD "studio" ANSI_RESET);
    }
    state->blurred_panorama = {};
    return true;
}

/**
 * @brief the panorama to show behind the model, sharp or blurred. it is made when it is needed for the first time
 */
inline const hdr_image_t *background_panorama(application_t *state) {
    if (state->panorama.pixels.empty()) state->panorama = panorama_build(environment_studio_radiance);
    if (state->background != BACKGROUND_BLURRED) return &state->panorama;
    if (state->blurred_panorama.pixels.empty()) {
        if (state->has_sun && state->sun.disc > 0.0f) {
            hdr_image_t panorama = state->panorama;
            panorama_add_disc(&panorama, state->sun);
            state->blurred_panorama = panorama_blur(panorama, BACKGROUND_BLUR);
        } else {
            state->blurred_panorama = panorama_blur(state->panorama, BACKGROUND_BLUR);
        }
    }
    return &state->blurred_panorama;
}

/**
 * @brief the lights to draw a frame with
 * @param environment_brightness the sun belongs to the environment, so it counts for it too
 */
inline lighting_t frame_lights(const application_t *state, const float environment_brightness) {
    lighting_t lighting = lighting_preset(current_lights(state));
    if (!sun_shines(state)) return lighting;

    // the sun comes first, the first light casts the shadows
    const int others = std::min(lighting.count, MAX_LIGHTS - 1);
    std::copy_backward(lighting.lights, lighting.lights + others, lighting.lights + others + 1);
    lighting.count = others + 1;
    directional_light_t &sun = lighting.lights[0];
    sun = state->sun;
    const mat4f_t turn = mat4f_rotate_y(state->settings.environment_turn);
    const vec4f_t direction = mat4f_mul_vec4f(&turn, {sun.direction.x, sun.direction.y, sun.direction.z, 0.0f});
    sun.direction = {direction.x, direction.y, direction.z};
    sun.diffuse = {sun.diffuse.x * environment_brightness, sun.diffuse.y * environment_brightness, sun.diffuse.z * environment_brightness};
    // a blurred panorama has the blurred sun in it already
    if (state->background == BACKGROUND_BLURRED) sun.disc = 0.0f;
    return lighting;
}

/**
 * @brief how far a clip has got that plays again and again
 */
inline float clip_moment(const animation_clip_t &clip, const double seconds) {
    const double length = static_cast<double>(clip.duration);
    if (seconds >= 0.0 && seconds <= length) return static_cast<float>(seconds); // its very end can be looked at too
    if (!(length > 0.0)) return 0.0f;
    const double rest = std::fmod(seconds, length);
    return static_cast<float>(rest < 0.0 ? rest + length : rest);
}

/**
 * @brief puts the model into the pose it has after so many seconds
 */
inline void pose_model(application_t *state, const double seconds) {
    pose_t pose = animation_rest(state->animation);
    for (const size_t clip : state->plays[state->play]) animation_sample(state->animation, clip, clip_moment(state->animation.clips[clip], seconds), &pose);
    state->renderer->pose_mesh(state->animation, pose, &state->mesh);
    state->posed_time = seconds;
    ++state->pose_number;
}

/**
 * @brief how long it takes until the longest clip that plays begins anew, in seconds
 */
inline double play_length(const application_t *state) {
    float longest = 0.0f;
    for (const size_t clip : state->plays[state->play]) longest = std::max(longest, state->animation.clips[clip].duration);
    return static_cast<double>(longest);
}

/**
 * @brief the clips that play, in words
 */
inline std::string play_name(const application_t *state) {
    const std::vector<size_t> &clips = state->plays[state->play];
    if (clips.size() > 1) return clips.size() == state->animation.clips.size() ? "all" : std::to_string(clips.size()) + " of " + std::to_string(state->animation.clips.size());
    const std::string &name = state->animation.clips[clips[0]].name;
    return name.empty() ? "number " + std::to_string(clips[0] + 1) : name;
}

/**
 * @brief finds out what the model can do, and what of that state->animation_name wants
 * @return false when it can't do that
 */
inline bool choose_animation(application_t *state) {
    const std::vector<animation_clip_t> &clips = state->animation.clips;
    state->plays.clear();
    state->play = 0;
    const std::vector<size_t> together = animation_together(state->animation);
    if (together.size() > 1) state->plays.push_back(together);
    const size_t alone = state->plays.size();
    for (size_t i = 0; i < clips.size(); ++i) state->plays.push_back({i});
    // nothing plays, so the mesh always stays as it is
    if (clips.empty()) state->animation = animation_t{};
    if (!state->animation_name || std::strcmp(state->animation_name, "off") == 0) return true;

    size_t wanted = state->animation.find_clip(state->animation_name);
    if (wanted == clips.size()) {
        // no name, then it is a number
        char *end = nullptr;
        const unsigned long number = std::strtoul(state->animation_name, &end, 10);
        if (state->animation_name[0] >= '0' && state->animation_name[0] <= '9' && *end == '\0' && number >= 1 && number <= clips.size()) wanted = number - 1;
    }
    if (wanted == clips.size()) {
        log_error(clips.empty() ? "%s has no animations" : "%s has no animation " ANSI_BOLD "%s" ANSI_RESET, state->model_path, state->animation_name);
        return false;
    }
    state->play = alone + wanted;
    return true;
}

/**
 * @brief scales and moves the model so that it fits into a sphere with radius 1 around the origin, wherever it moves, and finds out how
 *        low it gets
 */
inline void fit_model(application_t *state) {
    float lowest = state->mesh.positions.empty() ? -1.0f : INFINITY;
    if (state->plays.empty()) {
        state->model_matrix = fit_model_matrix(&state->mesh);
        for (const vec3f_t &p : state->mesh.positions) {
            lowest = std::min(lowest, mat4f_mul_vec4f(&state->model_matrix, {p.x, p.y, p.z, 1.0f}).y);
        }
    } else {
        // at some moments from the start to the end, fewer for a big model
        const size_t moments = std::clamp<size_t>((size_t{1} << 22) / std::max<size_t>(state->mesh.vertex_count(), 1), 8, 64);
        const auto each_place = [&](const auto &look) {
            for (size_t i = 0; i < moments; ++i) {
                pose_model(state, play_length(state) * static_cast<double>(i) / static_cast<double>(moments - 1));
                for (const vec3f_t &p : state->mesh.positions) look(p);
            }
        };
        vec3f_t low = {INFINITY, INFINITY, INFINITY}, high = {-INFINITY, -INFINITY, -INFINITY};
        each_place([&](const vec3f_t &p) {
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        });
        const vec3f_t center = {(low.x + high.x) * 0.5f, (low.y + high.y) * 0.5f, (low.z + high.z) * 0.5f};
        float radius_squared = 0.0f;
        each_place([&](const vec3f_t &p) {
            const vec3f_t d = {p.x - center.x, p.y - center.y, p.z - center.z};
            radius_squared = std::max(radius_squared, d.x * d.x + d.y * d.y + d.z * d.z);
        });
        const float scale = radius_squared > 0.0f ? 1.0f / std::sqrt(radius_squared) : 1.0f;
        state->model_matrix = mat4f_mul(mat4f_scale(scale), mat4f_translate(-center.x, -center.y, -center.z));
        if (low.y <= high.y) lowest = (low.y - center.y) * scale;
        state->posed_time = NAN;
    }
    state->ground_height = lowest;
    state->floor_mesh = make_floor(lowest - FLOOR_GAP, FLOOR_HALF_SIZE, FLOOR_COLOR);
}

/**
 * @brief reads state->model_path (obj, or glTF 2.0 when it ends in .gltf or .glb), builds the render mesh and points
 *        the camera at it
 * @note the renderer has to be there already, it moves the model
 */
inline bool load_model(application_t *state) {
    const auto start = std::chrono::steady_clock::now();
    const bool gltf = is_gltf_path(state->model_path);

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    double materials_ms = -1.0; // a glTF file brings its materials along, they take part of the parse time
    animation_t *const animation = state->animation_name && std::strcmp(state->animation_name, "off") == 0 ? nullptr : &state->animation;
    if (gltf) {
        std::string error;
        if (!gltf_load(state->model_path, &model, &library, &warnings, &error, animation)) {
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
    const bool built = mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &state->mesh, animation);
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
    if (!choose_animation(state)) return false;
    fit_model(state);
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
    if (!state->plays.empty()) {
        constexpr size_t MOST = 12;
        std::string list;
        const std::vector<animation_clip_t> &clips = state->animation.clips;
        for (size_t i = 0; i < std::min(clips.size(), MOST); ++i) {
            char clip[128];
            std::snprintf(clip, sizeof(clip), "%s" ANSI_BOLD "%zu" ANSI_RESET " %.40s" ANSI_GRAY " %.1f s" ANSI_RESET, i == 0 ? "" : ANSI_GRAY " · " ANSI_RESET, i + 1,
                          clips[i].name.c_str(), static_cast<double>(clips[i].duration));
            list += clip;
        }
        if (clips.size() > MOST) list += ANSI_GRAY " · and " + std::to_string(clips.size() - MOST) + " more" ANSI_RESET;
        log_info("animations    %s", list.c_str());
        log_info("              " ANSI_GRAY "playing " ANSI_RESET ANSI_BOLD "%s" ANSI_RESET, play_name(state).c_str());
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
 * @brief after a big change none are better than the old ones until the next are done
 */
inline void forget_soft_shadows(application_t *state) {
    state->soft_shadows = {};
    state->next_soft_shadows = {};
    state->soft_scene = {};
    state->next_soft_scene = {};
}

/**
 * @brief shows another model instead of the one that is there. the light, the shading and so on stay as they are
 * @param again it is the same model once more, after someone has worked on it: the camera and the animation stay where they are
 * @return false when it can't be read. the old one stays then
 */
inline bool open_model(application_t *state, const std::string &path, const bool again = false) {
    const bool still = state->animation_name && std::strcmp(state->animation_name, "off") == 0;
    if (!state->renderer) state->renderer = std::make_unique<renderer_t>(state->threads);
    if (!state->depth_buffer) state->depth_buffer = openrast::create_DB(static_cast<uint32_t>(state->width), static_cast<uint32_t>(state->height));

    // load_model() leaves its marks even when it fails, so it gets a state of its own, and only borrows the threads
    struct borrowed_t {
        application_t *from;
        std::unique_ptr<application_t> next = std::make_unique<application_t>();
        explicit borrowed_t(application_t *owner) : from(owner) { next->renderer = std::move(from->renderer); }
        ~borrowed_t() { from->renderer = std::move(next->renderer); }
        borrowed_t(const borrowed_t &) = delete;
        borrowed_t &operator=(const borrowed_t &) = delete;
    } borrowed(state);
    application_t &next = *borrowed.next;
    next.model_path = path.c_str();
    next.animation_name = still ? "off" : nullptr; // any other name was one of the old model
    next.width = state->width;
    next.height = state->height;
    next.metallic = state->metallic;
    next.roughness = state->roughness;
    next.camera.yaw = state->home_camera.yaw;
    next.camera.pitch = state->home_camera.pitch;
    if (!load_model(&next)) return false;
    const bool goes_on = again && next.plays.size() == state->plays.size();
    if (goes_on && state->play != 0) {
        next.play = state->play;
        fit_model(&next);
    }

    if (state->opened_model != path) state->opened_model = path; // path can be this one
    state->model_path = state->opened_model.c_str();
    state->animation_name = next.animation_name;
    state->has_model = true;
    state->mesh = std::move(next.mesh);
    state->animation = std::move(next.animation);
    state->plays = std::move(next.plays);
    state->play = next.play;
    state->posed_time = NAN;
    if (!goes_on) {
        state->animation_time = 0.0;
        state->playing = true;
    }
    state->model_matrix = next.model_matrix;
    state->ground_height = next.ground_height;
    state->floor_mesh = std::move(next.floor_mesh);
    if (!again) state->camera = state->home_camera = next.camera;
    // the shadows are those of the old one
    ++state->pose_number;
    state->soft_slow_frames = 0;
    forget_soft_shadows(state);
    return true;
}

/**
 * @brief lights the model with a panorama, a .hdr file, and shows it. only pbr shading does that, so it is on afterwards
 * @return false when it can't be read. everything stays as it is then
 */
inline bool open_environment(application_t *state, const std::string &path) {
    const auto next = std::make_unique<application_t>();
    next->environment_kind = ENVIRONMENT_FILE;
    next->environment_path = path.c_str();
    if (!load_environment(next.get())) return false;

    if (state->opened_environment != path) state->opened_environment = path;
    state->environment_path = state->opened_environment.c_str();
    state->environment_kind = ENVIRONMENT_FILE;
    state->environment = std::move(next->environment);
    state->panorama = std::move(next->panorama);
    state->blurred_panorama = {};
    state->has_sun = next->has_sun;
    state->sun = next->sun;
    state->sun_size = next->sun_size;
    ++state->environment_number;
    state->settings.shade = SHADE_PBR;
    if (state->background == BACKGROUND_OFF) state->background = BACKGROUND_SHARP;
    return true;
}

/**
 * @return the last part of a path
 */
inline std::string file_name(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

/**
 * @return whether the name of a file ends like that, in upper or lower case
 */
inline bool has_ending(const std::string &path, const std::string &ending) {
    const auto lower = [](const char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
    return path.size() >= ending.size() && std::equal(ending.rbegin(), ending.rend(), path.rbegin(), [&](const char a, const char b) { return lower(a) == lower(b); });
}

/**
 * @brief opens what someone drops onto the window: the first model, and the first panorama. whatever else comes along, like the
 *        textures of a model, is found by its name when it is needed
 * @return what went wrong, for the title of the window. empty when nothing did
 */
inline std::string open_files(application_t *state, const std::vector<std::string> &paths) {
    const auto first_of = [&](const std::initializer_list<const char *> endings) {
        return std::find_if(paths.begin(), paths.end(), [&](const std::string &path) {
            return std::any_of(endings.begin(), endings.end(), [&](const char *ending) { return has_ending(path, ending); });
        });
    };
    const auto model = first_of({".obj", ".gltf", ".glb"}), panorama = first_of({".hdr"});
    if (model == paths.end() && panorama == paths.end()) {
        const std::string what = paths.size() == 1 ? file_name(paths[0]) + " is" : "these are";
        log_error("%s no model " ANSI_GRAY "(.obj, .gltf or .glb)" ANSI_RESET " and no panorama " ANSI_GRAY "(.hdr)" ANSI_RESET, what.c_str());
        return what + " no model and no panorama";
    }
    std::string failed;
    const auto open = [&](const std::string &path, const auto &how) {
        bool opened = false;
        try {
            opened = how(path);
        } catch (const std::bad_alloc &) {
            log_error("%s: out of memory", path.c_str());
        } catch (const std::exception &e) {
            log_error("%s: %s", path.c_str(), e.what());
        }
        if (!opened) failed += (failed.empty() ? "can't open " : " and ") + file_name(path);
    };
    if (model != paths.end()) open(*model, [&](const std::string &path) { return open_model(state, path); });
    if (panorama != paths.end()) open(*panorama, [&](const std::string &path) { return open_environment(state, path); });
    return failed;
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
 * @brief hands settings the shadow map, and draws it again when the light isn't where it was, or the model has moved: a light that
 *        follows the camera moves with every frame, but the sun stays
 * @param settings the lights are there already
 */
inline void update_shadow_map(application_t *state, render_settings_t *settings) {
    settings->shadows = nullptr;
    if (!state->shadows) return;
    shadow_map_t &map = state->shadow_map;
    const bool drawn = map.light >= 0 && !map.empty;
    const mat4f_t before = map.world_to_texel, &now = map.world_to_texel; // the size of the map is in there too
    // the model fits into a sphere with radius 1 around the origin, everything that casts shadows
    if (!shadow_map_aim(&map, settings->lighting, 0, state->camera, {0.0f, 0.0f, 0.0f}, 1.0f, shadow_map_size(state))) return;
    map.disc = sun_shines(state) ? state->sun_size : SUN_DISC;
    if (drawn && state->shadow_pose == state->pose_number && std::equal(&before.m[0][0], &before.m[0][0] + 16, &now.m[0][0])) {
        map.empty = false; // it still shows the model
    } else {
        state->renderer->render_shadow_map(&map, &state->mesh, &state->model_matrix);
        state->shadow_pose = state->pose_number;
    }
    settings->shadows = &map;
}

/**
 * @brief hands settings the soft shadows, and brings them up to date. until that is done the old ones stay. only a model in a new
 *        pose can't wait for that: it gets quick ones at once, and fine ones when it stands still
 * @param settings everything else is there already, the shadow map too
 */
inline void update_soft_shadows(application_t *state, render_settings_t *settings) {
    const bool moves = model_moves(state), in_window = state->soft_per_frame != UINT32_MAX;
    if (!moves) state->soft_slow_frames = 0;
    if (!soft_shadows_visible(state)) {
        // the model has moved on when they are wanted again
        if (moves) forget_soft_shadows(state);
        return;
    }
    soft_scene_t scene;
    scene.directions = state->soft_directions;
    scene.quick = moves;
    scene.pose = state->pose_number;
    scene.bounces = state->bounces;
    scene.environment = state->environment_number;
    scene.turn = settings->environment_turn;
    scene.ground = state->show_floor;
    scene.shadows = settings->shadows != nullptr;
    scene.sun = sun_shines(state);
    scene.lights = current_lights(state);
    scene.culling = settings->culling;
    const auto aim = [&](soft_shadows_t *soft, const bool quick) {
        const placed_mesh_t mesh = {&state->mesh, state->model_matrix};
        const uint32_t directions = quick ? std::max(scene.directions / 4, SOFT_SHADOWS_MIN_DIRECTIONS) : scene.directions;
        soft_shadows_aim(soft, &mesh, 1, scene.ground ? state->ground_height : -INFINITY, *settings, directions, scene.bounces, quick ? SOFT_SHADOWS_QUICK : SOFT_SHADOWS_FINE);
    };

    const auto start = std::chrono::steady_clock::now();
    if (state->next_soft_scene.pose != scene.pose) state->next_soft_scene = {}; // the model isn't what they looked at so far
    const bool other_pose = state->soft_scene.directions == 0 || state->soft_scene.pose != scene.pose;
    const bool hurry = moves ? !(scene == state->soft_scene) : in_window && other_pose;
    if (hurry) {
        aim(&state->soft_shadows, true);
        state->renderer->render_soft_shadows(&state->soft_shadows);
        state->soft_scene = scene;
        state->soft_scene.quick = true;
        const double ms = elapsed_ms(start);
        state->soft_slow_frames = moves && in_window && ms > SOFT_MOST_MS ? state->soft_slow_frames + 1 : 0;
        if (state->soft_slow_frames == SOFT_SLOW_FRAMES) log_info("no soft shadows while the model moves" ANSI_GRAY " · they take " ANSI_RESET ANSI_BOLD "%.0f ms" ANSI_RESET, ms);
    }
    const auto aim_next = [&] {
        if (moves || state->next_soft_scene.directions != 0 || scene == state->soft_scene) return;
        aim(&state->next_soft_shadows, false);
        state->next_soft_scene = scene;
    };
    aim_next();
    if (state->next_soft_scene.directions != 0 && !hurry) {
        const bool done = state->renderer->render_soft_shadows(&state->next_soft_shadows, state->soft_per_frame);
        const double ms = elapsed_ms(start);
        if (done) {
            std::swap(state->soft_shadows, state->next_soft_shadows);
            state->soft_scene = state->next_soft_scene;
            state->next_soft_scene = {};
            aim_next(); // the light can have changed since they were begun
        }
        if (!in_window) {
            if (!state->soft_said) {
                log_info("soft shadows  " ANSI_BOLD "%u" ANSI_RESET ANSI_GRAY " directions · " ANSI_RESET ANSI_BOLD "%u" ANSI_RESET ANSI_GRAY " bounces of light · computed in %.0f ms" ANSI_RESET,
                         scene.directions, scene.bounces, ms);
            }
            state->soft_said = true;
        } else {
            // as much as fits into every frame without anyone noticing, but something for every thread
            const uint32_t threads = state->renderer->threads();
            if (ms > 10.0) state->soft_per_frame = std::max(state->soft_per_frame - std::min(threads, state->soft_per_frame), threads);
            if (ms < 5.0 && !done) state->soft_per_frame += threads;
        }
    }
    settings->soft_shadows = &state->soft_shadows;
}

/**
 * @brief everything a frame needs that doesn't depend on what is behind the model: its pose, the lights and the shadows
 */
inline render_settings_t prepare_frame(application_t *state) {
    if (!state->plays.empty() && state->posed_time != state->animation_time) pose_model(state, state->animation_time);
    render_settings_t settings = state->settings;
    settings.environment = state->environment.empty() ? nullptr : &state->environment;
    if (current_lights(state) != LIGHTING_NONE) settings.environment_brightness = ENVIRONMENT_BESIDE_LIGHTS;
    settings.lighting = frame_lights(state, settings.environment_brightness);
    settings.glow = glow_visible(state) ? state->glow : 0.0f;
    update_shadow_map(state, &settings);
    update_soft_shadows(state, &settings);
    return settings;
}

/**
 * @brief clears the buffers and draws the model with what is behind it, everything but the glow
 * @param settings from prepare_frame()
 * @param page what is there without a background
 * @param ground see floor_is_ground(), null = none
 */
inline void draw_model(application_t *state, render_settings_t settings, const color_t page, const ground_t *ground) {
    // the renderer clears its tiles itself, every thread its own
    settings.parts = PARTS_SOLID;
    state->renderer->render_mesh(state->frame_buffer_, state->depth_buffer, &state->mesh, &state->model_matrix, &state->camera, &settings, &page);
    if (background_visible(state)) {
        state->renderer->render_background(state->frame_buffer_, state->depth_buffer, background_panorama(state), &state->camera, &settings, ground);
    } else if (ground) {
        state->renderer->render_plain_background(state->frame_buffer_, state->depth_buffer, page, &state->camera, &settings, ground);
    } else if (state->show_floor && !floor_is_ground(state)) {
        const mat4f_t identity = mat4f_identity();
        state->renderer->render_mesh(state->frame_buffer_, state->depth_buffer, &state->floor_mesh, &identity, &state->camera, &settings, nullptr);
    }
    // glass comes last: everything else can be seen through it
    settings.parts = PARTS_BLENDED;
    state->renderer->render_mesh(state->frame_buffer_, state->depth_buffer, &state->mesh, &state->model_matrix, &state->camera, &settings, nullptr);
}

inline void draw_demo(application_t *state, const color_t page) {
    openrast::clear_buf_FB2(state->frame_buffer_, page);
    if (state->depth_buffer) openrast::clear_DB(state->depth_buffer, INFINITY);
    draw_triangles(state->frame_buffer_);
}

/**
 * @brief the ground the model stands on, when floor_is_ground()
 */
inline ground_t ground_of(const application_t *state) {
    ground_t ground;
    ground.height = state->ground_height;
    // the sky and the studio look the same from everywhere on their ground
    if (state->environment_kind == ENVIRONMENT_FILE) ground.eye = PANORAMA_EYE;
    ground.fade = PAGE_FADE;
    return ground;
}

/**
 * @brief clears the buffers and draws one frame, the loaded model or the demo triangles
 */
inline void rasterize_frame(application_t *state) {
    if (!state->has_model) {
        draw_demo(state, state->page);
        return;
    }
    const render_settings_t settings = prepare_frame(state);
    const ground_t ground = ground_of(state);
    draw_model(state, settings, state->page, state->show_floor && floor_is_ground(state) ? &ground : nullptr);
    state->renderer->render_glow(state->frame_buffer_, &settings);
}

/**
 * @brief the same without a background, for a page that isn't known yet: the frame buffer gets a picture with alpha, see picture_with_alpha()
 */
inline void rasterize_transparent(application_t *state) {
    openrast::FB2 *fb = state->frame_buffer_;
    const size_t pixels = static_cast<size_t>(fb->width) * fb->height;
    const auto copy = [&] { return std::vector<uint32_t>(fb->buffer, fb->buffer + pixels); };
    alpha_pictures_t pictures;
    if (!state->has_model) {
        draw_demo(state, WHITE);
        const std::vector<uint32_t> on_white = copy();
        draw_demo(state, BLACK);
        pictures.on_black = fb->buffer;
        pictures.on_white = on_white.data();
        picture_with_alpha(pictures, pixels, fb->buffer);
        return;
    }

    const render_settings_t settings = prepare_frame(state);
    std::vector<uint32_t> shadows;
    if (state->show_floor && floor_is_ground(state)) {
        // the ground without the model, whose shadows are there already
        const mesh_t nothing;
        const color_t page = WHITE;
        const ground_t ground = ground_of(state);
        state->renderer->render_mesh(fb, state->depth_buffer, &nothing, &state->model_matrix, &state->camera, &settings, &page);
        state->renderer->render_plain_background(fb, state->depth_buffer, page, &state->camera, &settings, &ground);
        shadows = copy();
        pictures.shadows = shadows.data();
    }
    draw_model(state, settings, WHITE, nullptr);
    const std::vector<uint32_t> on_white = copy();
    draw_model(state, settings, BLACK, nullptr);
    const std::vector<uint32_t> on_black = copy();
    state->renderer->render_glow(fb, &settings);
    pictures.on_black = on_black.data();
    pictures.on_white = on_white.data();
    pictures.glowing = fb->buffer;
    picture_with_alpha(pictures, pixels, fb->buffer);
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
 * @brief how long an animated picture takes: as -turntable says, or as often as the animation fits into TURNTABLE_SECONDS, at least once.
 *        when the camera stands still once is enough, the rest would look the same
 */
inline double turntable_seconds(const application_t *state) {
    if (state->turntable.seconds > 0.0) return state->turntable.seconds;
    const double length = state->plays.empty() ? 0.0 : play_length(state);
    if (!(length > 0.0)) return TURNTABLE_SECONDS;
    return state->turntable.turns == 0.0f ? length : length * std::max(1.0, std::round(TURNTABLE_SECONDS / length));
}

inline uint32_t turntable_frames(const application_t *state) {
    if (state->turntable.turns == 0.0f && state->plays.empty()) return 1; // nothing moves
    return static_cast<uint32_t>(std::max(1L, std::lround(turntable_seconds(state) * state->turntable.frames_per_second)));
}

/**
 * @brief how big the files of an animated picture are
 */
struct turntable_bytes_t {
    uint64_t png = 0, webp = 0;
};

/**
 * @brief draws all frames of an animated picture into the files of -png and -webp. after the last one the first can follow, so it can
 *        go on forever: for that the animation is a bit faster or slower, when it doesn't fit in a whole number of times
 * @param progress called with the number of every frame, from 1
 * @note the camera and the animation are where they were afterwards
 */
template <typename Progress>
bool write_turntable(application_t *state, turntable_bytes_t *bytes, std::string *error, Progress &&progress) {
    constexpr double TWO_PI = 6.283185307179586;
    const turntable_t &turntable = state->turntable;
    const uint32_t frames = turntable_frames(state);
    const float start_yaw = state->camera.yaw;
    const double start_time = state->animation_time;
    const double length = state->plays.empty() ? 0.0 : play_length(state);
    const double played = length > 0.0 ? length * std::max(1.0, std::round(turntable_seconds(state) / length)) : 0.0;

    const image_alpha_t alpha = state->transparent ? IMAGE_WITH_ALPHA : IMAGE_WITHOUT_ALPHA;
    const FB2 *fb = state->frame_buffer_;
    png_animation_t png;
    webp_animation_t webp;
    std::vector<animated_image_t *> files;
    if (state->png_file_path) files.push_back(&png);
    if (state->webp_file_path) files.push_back(&webp);
    bool ok = (!state->png_file_path || png.open(state->png_file_path, fb->width, fb->height, turntable.frames_per_second, error, alpha)) &&
              (!state->webp_file_path || webp.open(state->webp_file_path, fb->width, fb->height, turntable.frames_per_second, state->webp_quality, error, alpha));
    for (uint32_t i = 0; i < frames && ok; ++i) {
        const double share = static_cast<double>(i) / frames;
        state->camera.yaw = start_yaw + static_cast<float>(TWO_PI * static_cast<double>(turntable.turns) * share);
        state->animation_time = start_time + played * share;
        if (state->transparent) rasterize_transparent(state);
        else rasterize_frame(state);
        for (animated_image_t *file : files) ok = ok && file->add(fb->buffer, error);
        progress(i + 1);
    }
    for (animated_image_t *file : files) ok = ok && file->close(error);
    *bytes = {png.size(), webp.size()};
    state->camera.yaw = start_yaw;
    state->animation_time = start_time;
    return ok;
}

/**
 * @brief renders bench_frames frames while the camera does one full turn and an animation goes on, and prints frame time stats
 * @note the camera and the animation are where they were afterwards
 */
inline void run_benchmark(application_t *state) {
    constexpr uint32_t warmup_frames = 5;
    constexpr float two_pi = 6.28318530718f;
    const float start_yaw = state->camera.yaw;
    const double start_time = state->animation_time;
    const uint32_t frames = state->bench_frames;
    state->playing = true;

    log_bench(ANSI_BOLD "%u" ANSI_RESET " frames" ANSI_GRAY " (+%u warmup) · " ANSI_RESET
              ANSI_BOLD "%zu × %zu" ANSI_RESET ANSI_GRAY " · " ANSI_RESET "%s" ANSI_GRAY " shading · culling " ANSI_RESET "%s"
              ANSI_GRAY " · msaa " ANSI_RESET "%s" ANSI_GRAY " · lights " ANSI_RESET "%s" ANSI_GRAY " · shadows " ANSI_RESET "%s%s%s%s%s%s"
              ANSI_GRAY " · " ANSI_RESET ANSI_BOLD "%u" ANSI_RESET ANSI_GRAY " threads · " ANSI_RESET
              ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " triangles per frame" ANSI_RESET,
              frames, warmup_frames, state->width, state->height,
              shade_mode_name(state->settings.shade), culling_name(state->settings.culling),
              state->settings.msaa == 4 ? "4x" : "off", current_lights_name(state).c_str(), state->shadows ? "on" : "off",
              soft_shadows_visible(state) ? ANSI_GRAY " · soft shadows" ANSI_RESET : "", glow_visible(state) ? ANSI_GRAY " · glow" ANSI_RESET : "",
              state->show_floor ? ANSI_GRAY " · floor" ANSI_RESET : "", background_visible(state) ? ANSI_GRAY " · background" ANSI_RESET : "",
              state->plays.empty() ? "" : ANSI_GRAY " · animation" ANSI_RESET, state->renderer ? state->renderer->threads() : 1u, frame_triangle_count(state));

    for (uint32_t i = 0; i < warmup_frames; ++i) rasterize_frame(state);

    std::vector<double> times(frames);
    double total_ms = 0.0;

    for (uint32_t i = 0; i < frames; ++i) {
        state->camera.yaw = start_yaw + two_pi * static_cast<float>(i) / static_cast<float>(frames);
        state->animation_time = start_time + ANIMATION_FRAME * static_cast<double>(i + 1);
        times[i] = rasterize_frame_timed(state);
        total_ms += times[i];
    }

    state->camera.yaw = start_yaw;
    state->animation_time = start_time;
    state->playing = false;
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
