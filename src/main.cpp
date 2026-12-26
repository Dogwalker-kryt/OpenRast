/**
 * @file
 * @brief command line parsing and program start: creates the buffers and the renderer, then benchmarks, opens the window or renders once
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <new>
#include <string>
#include "rasterizer/openrast_rasterizer.hpp"
#include "image/image.hpp"
#if OPENRAST_HAVE_GTK
#include "gtkui/ui.hpp"
#endif
#include "application.hpp"
#include "log.h"

#ifndef OPENRAST_VERSION
#define OPENRAST_VERSION "dev"
#endif

namespace {

constexpr unsigned long MAX_FRAMEBUFFER_SIDE = 16384;
constexpr unsigned long MAX_THREADS = 256;
constexpr float TURNTABLE_MIN_SECONDS = 0.1f, TURNTABLE_MAX_SECONDS = 600.0f;
constexpr unsigned long TURNTABLE_MAX_FPS = 60; // browsers slow down what is much faster

void print_usage() {
    printf(
        "usage: openrast <model> [options]\n"
        "\n"
        "shows a model in a window: wavefront .obj, glTF 2.0 .gltf or .glb. with -png, -webp, -ppm or -bench it does that\n"
        "instead\n"
        "\n"
        "  -model <path>      the same model, but no window without -gtk. without a model there are demo triangles\n"
        "  -obj <path>        the same as -model\n"
        "  -gtk               open the window, whatever else there is to do\n"
        "  -png <path>        write the rendered frame as a png image\n"
        "  -webp <path>       write the rendered frame as a webp image, which is a lot smaller\n"
        "  -quality <0-100>   of the webp image: with less the file gets smaller, 100 is lossless (default %.0f)\n"
        "  -ppm <path>        write the rendered frame as a binary ppm image\n"
        "  -turntable [seconds]  the -png or -webp is an animated one that goes on and on: the camera goes around the model,\n"
        "                     and an animation plays (default %.0f seconds, or about as many when that fits the animation)\n"
        "  -fps <n>           its frames per second (default %u)\n"
        "  -turns <n>         how often the camera goes around it, 0 = it stands still, < 0 = the other way (default 1)\n"
        "  -w, -width <px>    framebuffer width (default %d)\n"
        "  -h, -height <px>   framebuffer height (default %d)\n"
        "  -shade <mode>      flat, smooth, normals or pbr, the physically based one (default smooth)\n"
        "  -filter <mode>     texture filter: nearest, bilinear, trilinear or anisotropic (default trilinear)\n"
        "  -normalmaps <on|off>  the normal and bump maps of the materials, in smooth and pbr shading (default on)\n"
        "  -cull [auto|on|off]  leave out triangles that face away: those nobody sees, which are the backs of closed models\n"
        "                     and of one-sided glTF materials (auto, the default), all (on, holes in open models) or none\n"
        "  -msaa <1|4>        samples per pixel, 4 smooths the edges (default 1)\n"
        "  -lights <preset>   camera (one light moving with the camera), sun, studio (three colored lights) or none\n"
        "  -shadows           the first light casts shadows\n"
        "  -softshadows <on|off|directions>  pbr: soft shadows in the light from all around, looked at from 128 directions\n"
        "                     or as many as you say, %u to %u (default on). a model that moves has quicker ones, from a\n"
        "                     quarter as many\n"
        "  -bounces <n>       pbr: how often light goes on from one surface to the next, up to %u, 0 = never (default %u).\n"
        "                     only together with soft shadows\n"
        "  -floor             a floor under the model, catches the shadows. with a background its ground does that\n"
        "  -env <what>        pbr: the light from all around: studio (a photo studio, the default), sky (computed, with a\n"
        "                     sun) or a panorama, a .hdr file. a sun in it becomes a light of its own\n"
        "  -sun <degrees>     pbr: how high the sun of the sky is, less than 0 after sunset (default 35)\n"
        "  -envturn <degrees> pbr: turns the environment around the model, its sun too\n"
        "  -background <what> pbr: off, or the environment behind the model: sharp or blurred (default sharp with -env, else\n"
        "                     off). with every shading: white, black or a color like ff8800, or transparent for a -png\n"
        "                     or -webp with alpha\n"
        "  -exposure <factor> pbr: all light times this (default 1)\n"
        "  -glow <on|off|0-1> pbr: very bright things shine onto what is around them in the picture. a number says with how\n"
        "                     much of their light (default on, which is %.1f)\n"
        "  -metallic <0-1>    pbr: how metallic all materials are, instead of what they say (maps still vary it)\n"
        "  -roughness <0-1>   pbr: the same, from polished (0) to dull (1)\n"
        "  -animation <what>  the name or the number of one of the animations in a glTF file, or off (default all those that\n"
        "                     can play at the same time, which is the first when all of them move the same things)\n"
        "  -time <seconds>    how far the animation has got: in a picture, or when the window opens (default 0)\n"
        "  -threads <n>       render threads, 0 = one per cpu core it may use (default 0)\n"
        "  -bench <frames>    render frames during one camera turn and print frame times. an animation goes on by 1/60 s\n"
        "  -yaw <degrees>     turn the camera around the model (default 34.4)\n"
        "  -pitch <degrees>   look from above (> 0) or below (< 0), up to 88.8 (default 20.1)\n"
        "  -zoom <factor>     camera distance times factor, < 1 is closer (default 1)\n"
        "  -z, -depth         depth buffer for the demo triangles (always on for models)\n"
        "  -help              show this\n"
        "\n"
        "window controls:\n"
        "  left drag  orbit                 right drag  pan\n"
        "  scroll     zoom                  space       start / stop spinning\n"
        "  1 2 3 4    flat / smooth / normals / pbr    m   next shading mode\n"
        "  c          culling: auto, off, on           r   reset camera\n"
        "  t          next texture filter              a   msaa (smooth edges) on / off\n"
        "  l          next lights                      s   shadows on / off\n"
        "  f          floor on / off                   n   normal maps on / off\n"
        "  k          stop / go on with the animation  x   next animation\n"
        "  , .        one step back / forward in it    p   screenshot (openrast-<date>-<time>.png)\n"
        "  ctrl+o     open a model or a panorama. dropping their files onto the window does that too\n"
        "  f5         read the model again             q, esc  quit\n"
        "and for pbr:\n"
        "  e          next environment                 b   background off / sharp / blurred\n"
        "  left right turn the environment             up down  the sun of the sky\n"
        "  + -        exposure                         o   soft shadows on / off\n"
        "  i          bounced light on / off           g   glow on / off\n"
        "\n",
        static_cast<double>(WEBP_QUALITY), TURNTABLE_SECONDS, TURNTABLE_FPS, WIDTH, HEIGHT, SOFT_SHADOWS_MIN_DIRECTIONS, SOFT_SHADOWS_MAX_DIRECTIONS, SOFT_SHADOWS_MAX_BOUNCES, SOFT_SHADOWS_BOUNCES, static_cast<double>(GLOW));
}

/**
 * @brief whole string has to be a number in [min, max]
 */
bool parse_uint(const char *text, const unsigned long min, const unsigned long max, unsigned long *out) {
    // strtoul happily accepts "-1" and wraps it around
    if (!text || *text < '0' || *text > '9') return false;

    char *end = nullptr;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || *end != '\0' || value < min || value > max) return false;

    *out = value;
    return true;
}

/**
 * @brief whole string has to be a finite number in [min, max]
 */
bool parse_float(const char *text, const float min, const float max, float *out) {
    if (!text || *text == '\0') return false;

    char *end = nullptr;
    errno = 0;
    const float value = strtof(text, &end);
    if (errno != 0 || *end != '\0' || !std::isfinite(value) || value < min || value > max) return false;

    *out = value;
    return true;
}

/**
 * @param show_window a model was given without an option, so a window should show it unless there is something else to do
 * @return false on bad input, the reason was already printed
 */
bool parse_args(const int argc, char **argv, application_t *state, bool *show_help, bool *show_window) {
    bool shade_given = false, pbr_wanted = false, no_lights = false, env_given = false, sun_given = false, background_given = false;
    const char *only_for_turntables = nullptr; // an option that is
    bool quality_given = false;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : nullptr;

        const auto is = [arg](const char *a, const char *b = nullptr) {
            return strcmp(arg, a) == 0 || (b && strcmp(arg, b) == 0);
        };

        const auto need_value = [&](const char *what) {
            if (value) return true;
            log_error(ANSI_BOLD "%s" ANSI_RESET " needs %s", arg, what);
            return false;
        };

        if (is("-help", "--help")) {
            *show_help = true;
        } else if (is("-gtk")) {
#if OPENRAST_HAVE_GTK
            state->use_gtk_ = true;
#else
            log_error(ANSI_BOLD "-gtk" ANSI_RESET " is not available, this build has no GTK4 " ANSI_GRAY
                      "(install libgtk-4-dev and rebuild)" ANSI_RESET);
            return false;
#endif
        } else if (is("-z", "-depth")) {
            state->use_depth_buffer = true;
        } else if (is("-cull")) {
            // on without a value
            state->settings.culling = CULLING_ON;
            if (value && culling_parse(value, &state->settings.culling)) ++i;
        } else if (is("-model", "-obj")) {
            if (!need_value("a file path")) return false;
            state->model_path = value;
            ++i;
        } else if (is("-png")) {
            if (!need_value("a file name")) return false;
            state->png_file_path = value;
            ++i;
        } else if (is("-webp")) {
            if (!need_value("a file name")) return false;
            state->webp_file_path = value;
            ++i;
        } else if (is("-quality")) {
            if (!need_value("a number")) return false;
            if (!parse_float(value, 0.0f, 100.0f, &state->webp_quality)) {
                log_error(ANSI_BOLD "-quality" ANSI_RESET " needs a number between " ANSI_BOLD "0" ANSI_RESET " and " ANSI_BOLD "100" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            quality_given = true;
            ++i;
        } else if (is("-turntable")) {
            float seconds = 0.0f;
            state->turntable.wanted = true;
            // what isn't a number is something else
            if (parse_float(value, -INFINITY, INFINITY, &seconds)) {
                if (seconds < TURNTABLE_MIN_SECONDS || seconds > TURNTABLE_MAX_SECONDS) {
                    log_error(ANSI_BOLD "-turntable" ANSI_RESET " needs between " ANSI_BOLD "%g" ANSI_RESET " and " ANSI_BOLD "%g" ANSI_RESET " seconds, or none, got "
                              ANSI_BOLD "%s" ANSI_RESET, TURNTABLE_MIN_SECONDS, TURNTABLE_MAX_SECONDS, value);
                    return false;
                }
                ++i;
            }
            state->turntable.seconds = static_cast<double>(seconds);
        } else if (is("-fps")) {
            unsigned long frames = 0;
            if (!need_value("a number")) return false;
            if (!parse_uint(value, 1, TURNTABLE_MAX_FPS, &frames)) {
                log_error(ANSI_BOLD "-fps" ANSI_RESET " needs a number between " ANSI_BOLD "1" ANSI_RESET " and " ANSI_BOLD "%lu" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET,
                          TURNTABLE_MAX_FPS, value);
                return false;
            }
            state->turntable.frames_per_second = static_cast<uint32_t>(frames);
            only_for_turntables = "-fps";
            ++i;
        } else if (is("-turns")) {
            if (!need_value("a number")) return false;
            if (!parse_float(value, -100.0f, 100.0f, &state->turntable.turns)) {
                log_error(ANSI_BOLD "-turns" ANSI_RESET " needs a number between " ANSI_BOLD "-100" ANSI_RESET " and " ANSI_BOLD "100" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            only_for_turntables = "-turns";
            ++i;
        } else if (is("-ppm")) {
            if (!need_value("a file name")) return false;
            if (snprintf(state->ppm_file_name, sizeof(state->ppm_file_name), "%s", value) >= static_cast<int>(sizeof(state->ppm_file_name))) {
                log_error("ppm file name is longer than " ANSI_BOLD "%zu" ANSI_RESET " chars", sizeof(state->ppm_file_name) - 1);
                return false;
            }
            state->write_ppm = true;
            ++i;
        } else if (is("-w", "-width") || is("-h", "-height")) {
            unsigned long size = 0;
            if (!need_value("a size in pixels")) return false;
            if (!parse_uint(value, 1, MAX_FRAMEBUFFER_SIDE, &size)) {
                log_error(ANSI_BOLD "%s" ANSI_RESET " needs a size between " ANSI_BOLD "1" ANSI_RESET " and " ANSI_BOLD "%lu" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET,
                          arg, MAX_FRAMEBUFFER_SIDE, value);
                return false;
            }
            if (arg[1] == 'w') state->width = size;
            else state->height = size;
            ++i;
        } else if (is("-shade")) {
            if (!need_value("flat, smooth, normals or pbr")) return false;
            if (!shade_mode_parse(value, &state->settings.shade)) {
                log_error("unknown shading mode " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (flat, smooth, normals or pbr)" ANSI_RESET, value);
                return false;
            }
            shade_given = true;
            ++i;
        } else if (is("-env")) {
            if (!need_value("studio, sky or a .hdr file")) return false;
            state->environment_path = nullptr;
            if (strcmp(value, "studio") == 0) {
                state->environment_kind = ENVIRONMENT_STUDIO;
            } else if (strcmp(value, "sky") == 0) {
                state->environment_kind = ENVIRONMENT_SKY;
            } else {
                state->environment_kind = ENVIRONMENT_FILE;
                state->environment_path = value;
            }
            env_given = true;
            pbr_wanted = true;
            ++i;
        } else if (is("-sun")) {
            if (!need_value("an angle in degrees")) return false;
            if (!parse_float(value, SUN_MIN_HEIGHT, SUN_MAX_HEIGHT, &state->sun_height)) {
                log_error(ANSI_BOLD "-sun" ANSI_RESET " needs an angle between " ANSI_BOLD "%.0f" ANSI_RESET " and " ANSI_BOLD "%.0f" ANSI_RESET " degrees, got " ANSI_BOLD "%s" ANSI_RESET,
                          SUN_MIN_HEIGHT, SUN_MAX_HEIGHT, value);
                return false;
            }
            sun_given = true;
            pbr_wanted = true;
            ++i;
        } else if (is("-background")) {
            if (!need_value("off, sharp, blurred, transparent or a color")) return false;
            if (!background_parse(value, state)) {
                log_error("unknown background " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (off, sharp, blurred, transparent, white, black or a color like ff8800)" ANSI_RESET, value);
                return false;
            }
            background_given = true;
            pbr_wanted = true;
            ++i;
        } else if (is("-envturn")) {
            float degrees = 0.0f;
            if (!need_value("an angle in degrees")) return false;
            if (!parse_float(value, -3600.0f, 3600.0f, &degrees)) {
                log_error(ANSI_BOLD "-envturn" ANSI_RESET " needs an angle in degrees, got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            state->settings.environment_turn = degrees / RADIANS_TO_DEGREES;
            pbr_wanted = true;
            ++i;
        } else if (is("-exposure")) {
            if (!need_value("a factor")) return false;
            if (!parse_float(value, MIN_EXPOSURE, MAX_EXPOSURE, &state->settings.exposure)) {
                log_error(ANSI_BOLD "-exposure" ANSI_RESET " needs a factor between " ANSI_BOLD "%g" ANSI_RESET " and " ANSI_BOLD "%g" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET,
                          MIN_EXPOSURE, MAX_EXPOSURE, value);
                return false;
            }
            pbr_wanted = true;
            ++i;
        } else if (is("-glow")) {
            if (!need_value("on, off or a number from 0 to 1")) return false;
            state->glow = strcmp(value, "on") == 0 ? GLOW : 0.0f;
            if (strcmp(value, "on") != 0 && strcmp(value, "off") != 0 && !parse_float(value, 0.0f, 1.0f, &state->glow)) {
                log_error(ANSI_BOLD "-glow" ANSI_RESET " needs " ANSI_BOLD "on" ANSI_RESET ", " ANSI_BOLD "off" ANSI_RESET " or a number from " ANSI_BOLD "0" ANSI_RESET " to "
                          ANSI_BOLD "1" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            pbr_wanted = true;
            ++i;
        } else if (is("-metallic") || is("-roughness")) {
            if (!need_value("a number from 0 to 1")) return false;
            if (!parse_float(value, 0.0f, 1.0f, arg[1] == 'm' ? &state->metallic : &state->roughness)) {
                log_error(ANSI_BOLD "%s" ANSI_RESET " needs a number from " ANSI_BOLD "0" ANSI_RESET " to " ANSI_BOLD "1" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, arg, value);
                return false;
            }
            pbr_wanted = true;
            ++i;
        } else if (is("-filter")) {
            if (!need_value("nearest, bilinear, trilinear or anisotropic")) return false;
            if (!texture_filter_parse(value, &state->settings.filter)) {
                log_error("unknown texture filter " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (nearest, bilinear, trilinear or anisotropic)" ANSI_RESET, value);
                return false;
            }
            ++i;
        } else if (is("-normalmaps")) {
            if (!need_value("on or off")) return false;
            if (strcmp(value, "on") != 0 && strcmp(value, "off") != 0) {
                log_error(ANSI_BOLD "-normalmaps" ANSI_RESET " needs " ANSI_BOLD "on" ANSI_RESET " or " ANSI_BOLD "off" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            state->settings.normal_maps = strcmp(value, "on") == 0;
            ++i;
        } else if (is("-msaa")) {
            unsigned long samples = 0;
            if (!need_value("1 or 4")) return false;
            if (!parse_uint(value, 1, 4, &samples) || (samples != 1 && samples != 4)) {
                log_error(ANSI_BOLD "-msaa" ANSI_RESET " needs " ANSI_BOLD "1" ANSI_RESET " or " ANSI_BOLD "4" ANSI_RESET " samples per pixel, got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            state->settings.msaa = static_cast<uint8_t>(samples);
            ++i;
        } else if (is("-lights")) {
            if (!need_value("camera, sun, studio or none")) return false;
            if (!lighting_preset_parse(value, &state->pbr_lights)) {
                log_error("unknown lights " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (camera, sun, studio or none)" ANSI_RESET, value);
                return false;
            }
            no_lights = state->pbr_lights == LIGHTING_NONE;
            // the keys 1 and 2 of the window still have to show something
            if (!no_lights) state->lights = state->pbr_lights;
            ++i;
        } else if (is("-shadows")) {
            state->shadows = true;
        } else if (is("-softshadows")) {
            unsigned long directions = SOFT_SHADOWS_DIRECTIONS;
            if (!need_value("on, off or a number of directions")) return false;
            state->soft = strcmp(value, "off") != 0;
            if (state->soft && strcmp(value, "on") != 0 && !parse_uint(value, SOFT_SHADOWS_MIN_DIRECTIONS, SOFT_SHADOWS_MAX_DIRECTIONS, &directions)) {
                log_error(ANSI_BOLD "-softshadows" ANSI_RESET " needs " ANSI_BOLD "on" ANSI_RESET ", " ANSI_BOLD "off" ANSI_RESET " or a number of directions between "
                          ANSI_BOLD "%u" ANSI_RESET " and " ANSI_BOLD "%u" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET,
                          SOFT_SHADOWS_MIN_DIRECTIONS, SOFT_SHADOWS_MAX_DIRECTIONS, value);
                return false;
            }
            state->soft_directions = static_cast<uint32_t>(directions);
            pbr_wanted = true;
            ++i;
        } else if (is("-bounces")) {
            unsigned long bounces = 0;
            if (!need_value("a number")) return false;
            if (!parse_uint(value, 0, SOFT_SHADOWS_MAX_BOUNCES, &bounces)) {
                log_error(ANSI_BOLD "-bounces" ANSI_RESET " needs a number between " ANSI_BOLD "0" ANSI_RESET " and " ANSI_BOLD "%u" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET,
                          SOFT_SHADOWS_MAX_BOUNCES, value);
                return false;
            }
            state->bounces = static_cast<uint32_t>(bounces);
            pbr_wanted = true;
            ++i;
        } else if (is("-animation")) {
            if (!need_value("the name or the number of an animation, or off")) return false;
            state->animation_name = value;
            ++i;
        } else if (is("-time")) {
            float seconds = 0.0f;
            if (!need_value("seconds")) return false;
            if (!parse_float(value, 0.0f, 1e6f, &seconds)) {
                log_error(ANSI_BOLD "-time" ANSI_RESET " needs seconds, " ANSI_BOLD "0" ANSI_RESET " or more, got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            state->animation_time = static_cast<double>(seconds);
            ++i;
        } else if (is("-floor")) {
            state->show_floor = true;
        } else if (is("-threads")) {
            unsigned long threads = 0;
            if (!need_value("a thread count")) return false;
            if (!parse_uint(value, 0, MAX_THREADS, &threads)) {
                log_error(ANSI_BOLD "-threads" ANSI_RESET " needs a count between " ANSI_BOLD "0" ANSI_RESET " and " ANSI_BOLD "%lu" ANSI_RESET, MAX_THREADS);
                return false;
            }
            state->threads = static_cast<unsigned>(threads);
            ++i;
        } else if (is("-bench")) {
            unsigned long frames = 0;
            if (!need_value("a frame count")) return false;
            if (!parse_uint(value, 1, 1000000, &frames)) {
                log_error(ANSI_BOLD "-bench" ANSI_RESET " needs a frame count between " ANSI_BOLD "1" ANSI_RESET " and " ANSI_BOLD "1000000" ANSI_RESET);
                return false;
            }
            state->bench_frames = static_cast<uint32_t>(frames);
            ++i;
        } else if (is("-yaw") || is("-pitch")) {
            float degrees = 0.0f;
            if (!need_value("an angle in degrees")) return false;
            const float limit = arg[1] == 'y' ? 3600.0f : CAMERA_MAX_PITCH * RADIANS_TO_DEGREES;
            if (!parse_float(value, -limit, limit, &degrees)) {
                log_error(ANSI_BOLD "%s" ANSI_RESET " needs an angle between " ANSI_BOLD "%.1f" ANSI_RESET " and " ANSI_BOLD "%.1f" ANSI_RESET
                          " degrees, got " ANSI_BOLD "%s" ANSI_RESET, arg, -limit, limit, value);
                return false;
            }
            if (arg[1] == 'y') state->camera.yaw = degrees / RADIANS_TO_DEGREES;
            else state->camera.pitch = degrees / RADIANS_TO_DEGREES;
            ++i;
        } else if (is("-zoom")) {
            if (!need_value("a factor")) return false;
            if (!parse_float(value, 0.01f, 100.0f, &state->zoom)) {
                log_error(ANSI_BOLD "-zoom" ANSI_RESET " needs a factor between " ANSI_BOLD "0.01" ANSI_RESET " and " ANSI_BOLD "100" ANSI_RESET ", got " ANSI_BOLD "%s" ANSI_RESET, value);
                return false;
            }
            ++i;
        } else if (arg[0] != '-' && arg[0] != '\0') {
            if (state->model_path) {
                log_error("one model at a time, got " ANSI_BOLD "%s" ANSI_RESET " and " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY
                          " (a path with spaces needs quotes)" ANSI_RESET, state->model_path, arg);
                return false;
            }
            state->model_path = arg;
            *show_window = true;
        } else {
            log_error("unknown option " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (see -help)" ANSI_RESET, arg);
            return false;
        }
    }
    const bool writes_image = state->png_file_path || state->webp_file_path;
    *show_window = *show_window && !writes_image && !state->write_ppm && !state->bench_frames;

    if (sun_given && env_given && state->environment_kind != ENVIRONMENT_SKY) {
        log_error(ANSI_BOLD "-sun" ANSI_RESET " needs " ANSI_BOLD "-env sky" ANSI_RESET ", only the sky has one");
        return false;
    }
    if (sun_given) state->environment_kind = ENVIRONMENT_SKY;
    if (!background_given && (env_given || sun_given)) state->background = BACKGROUND_SHARP;
    if (state->turntable.wanted && (!writes_image || state->write_ppm || state->use_gtk_ || state->bench_frames)) {
        log_error(ANSI_BOLD "-turntable" ANSI_RESET " needs a " ANSI_BOLD "-png" ANSI_RESET " or " ANSI_BOLD "-webp" ANSI_RESET " to write, and nothing else to do");
        return false;
    }
    if (state->turntable.wanted && !state->model_path) {
        log_error(ANSI_BOLD "-turntable" ANSI_RESET " needs a model");
        return false;
    }
    if (only_for_turntables && !state->turntable.wanted) {
        log_error(ANSI_BOLD "%s" ANSI_RESET " is only for a " ANSI_BOLD "-turntable" ANSI_RESET, only_for_turntables);
        return false;
    }
    if (quality_given && !state->webp_file_path) {
        log_error(ANSI_BOLD "-quality" ANSI_RESET " is only for a " ANSI_BOLD "-webp" ANSI_RESET);
        return false;
    }
    if (state->transparent && (!writes_image || state->write_ppm || state->use_gtk_)) {
        log_error(ANSI_BOLD "-background transparent" ANSI_RESET " is only for " ANSI_BOLD "-png" ANSI_RESET " and " ANSI_BOLD "-webp" ANSI_RESET ", a window or a ppm image can't be see-through");
        return false;
    }

    // who sets how metallic something is wants to see it
    if (pbr_wanted && !shade_given) state->settings.shade = SHADE_PBR;
    if (no_lights && (state->settings.shade == SHADE_FLAT || state->settings.shade == SHADE_SMOOTH)) {
        log_error(ANSI_BOLD "-lights none" ANSI_RESET " needs " ANSI_BOLD "-shade pbr" ANSI_RESET ", %s shading would be black without lights",
                  shade_mode_name(state->settings.shade));
        return false;
    }
    return true;
}

int run(application_t *state, const int argc, char **argv) {
    bool show_help = false, show_window = false;
    if (!parse_args(argc, argv, state, &show_help, &show_window)) return -1;

    if (show_help) {
        print_usage();
        return 0;
    }

#if OPENRAST_HAVE_GTK
    // before a big model gets loaded for nothing
    if ((state->use_gtk_ || show_window) && !window_possible()) {
        log_error("there is no display to open a window on " ANSI_GRAY "(-png <file> writes a picture instead)" ANSI_RESET);
        return -1;
    }
    state->use_gtk_ = state->use_gtk_ || show_window;
#else
    if (show_window) {
        log_error("this build has no window " ANSI_GRAY "(-png <file> writes a picture instead. for the window install "
                  "libgtk-4-dev and rebuild)" ANSI_RESET);
        return -1;
    }
#endif

    if (state->model_path) {
        state->renderer = std::make_unique<renderer_t>(state->threads);
        if (!load_model(state)) return -1;
    }
    if (state->environment_kind != ENVIRONMENT_STUDIO && !load_environment(state)) return -1;

    // -yaw and -pitch are already in the camera, the distance only exists now that the model is fitted
    camera_orbit(&state->camera, state->camera.yaw, state->camera.pitch);
    state->camera.distance = std::clamp(state->camera.distance * state->zoom, CAMERA_MIN_DISTANCE, CAMERA_MAX_DISTANCE);
    state->home_camera = state->camera;

    const size_t pixels = static_cast<size_t>(state->width) * state->height;
    state->frame_buffer_ = openrast::create_FB2(state->width, state->height);
    openrast::clear_buf_FB2(state->frame_buffer_, BLACK);
    log_info("framebuffer   " ANSI_BOLD "%zu × %zu" ANSI_RESET ANSI_GRAY "   %zu px · %.1f MiB" ANSI_RESET,
             state->width, state->height, pixels, pixels * sizeof(uint32_t) / (1024.0 * 1024.0));

    if (state->has_model || state->use_depth_buffer) {
        state->depth_buffer = openrast::create_DB(state->width, state->height);
        log_info("depth buffer  " ANSI_BOLD ANSI_GREEN "on" ANSI_RESET ANSI_GRAY "   %.1f MiB" ANSI_RESET,
                 pixels * sizeof(float) / (1024.0 * 1024.0));
    }

    if (state->has_model) {
        const bool names_background = state->settings.shade == SHADE_PBR || state->transparent || state->page != BLACK;
        log_info("shading       " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " · back face culling " ANSI_RESET "%s%s%s%s%s" ANSI_GRAY " · msaa " ANSI_RESET "%s"
                 ANSI_GRAY " · lights " ANSI_RESET "%s" ANSI_GRAY " · shadows " ANSI_RESET "%s%s%s%s%s%s%s%s",
                 shade_mode_name(state->settings.shade), culling_name(state->settings.culling),
                 state->mesh.textured() ? ANSI_GRAY " · texture filter " ANSI_RESET : "",
                 state->mesh.textured() ? texture_filter_name(state->settings.filter) : "",
                 state->mesh.normal_mapped() ? ANSI_GRAY " · normal maps " ANSI_RESET : "",
                 state->mesh.normal_mapped() ? (state->settings.normal_maps ? "on" : "off") : "",
                 state->settings.msaa == 4 ? "4x" : "off", current_lights_name(state).c_str(), state->shadows ? "on" : "off",
                 state->settings.shade == SHADE_PBR ? ANSI_GRAY " · soft shadows " ANSI_RESET : "",
                 state->settings.shade == SHADE_PBR ? (state->soft ? "on" : "off") : "",
                 state->show_floor ? ANSI_GRAY " · floor" ANSI_RESET : "",
                 names_background ? ANSI_GRAY " · background " ANSI_RESET : "",
                 names_background ? background_name(state).c_str() : "",
                 state->settings.shade == SHADE_PBR ? ANSI_GRAY " · glow " ANSI_RESET : "",
                 state->settings.shade == SHADE_PBR ? (state->glow > 0.0f ? "on" : "off") : "");
        log_info("threads       " ANSI_BOLD "%u" ANSI_RESET "%s", state->renderer->threads(),
                 state->renderer->threads() > 1 ? ANSI_GRAY " · screen split into 32 or 64 px tiles" ANSI_RESET : "");
    }

    if (state->turntable.wanted) {
        const uint32_t frames = turntable_frames(state);
        const auto progress = [frames](const uint32_t done) {
            // only for somebody who watches
            if (!isatty(STDOUT_FILENO)) return;
            printf(done < frames ? "\r  frame %u of %u" : "\r\033[K", done, frames);
            fflush(stdout);
        };
        std::string error;
        turntable_bytes_t bytes;
        if (!write_turntable(state, &bytes, &error, progress)) {
            log_error("%s", error.c_str());
            return -1;
        }
        const auto wrote = [&](const char *format, const char *path, const uint64_t size) {
            if (path == nullptr) return;
            log_ok("wrote animated %s " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%u × %u · %u frames, %u per second · %.1f MB)" ANSI_RESET, format, path,
                   state->frame_buffer_->width, state->frame_buffer_->height, frames, state->turntable.frames_per_second, static_cast<double>(size) / 1e6);
        };
        wrote("png", state->png_file_path, bytes.png);
        wrote("webp", state->webp_file_path, bytes.webp);
        return 0;
    }

    if (state->bench_frames) run_benchmark(state);
    const bool draws_picture = !state->bench_frames || state->png_file_path || state->webp_file_path || state->write_ppm; // after the benchmark only for a file

#if OPENRAST_HAVE_GTK
    if (state->use_gtk_) {
        log_gtk("opening window " ANSI_GRAY "(close it or press q / ctrl+c to quit, -help lists the controls)" ANSI_RESET);

        // every model gets a program and a window of its own. without this flag the second one would only wake up the first
        state->gtk_app_ = gtk_application_new("io.github.dogwalker_kryt.OpenRast", G_APPLICATION_NON_UNIQUE);
        g_signal_connect(state->gtk_app_, "activate", G_CALLBACK(activate), state);
        (void)g_application_run(G_APPLICATION(state->gtk_app_), 0, NULL);
        print_realtime_stats(state);

        g_object_unref(state->gtk_app_);
        state->gtk_app_ = nullptr;
    } else
#endif
    if (draws_picture) {
        if (state->transparent) rasterize_transparent(state);
        else rasterize_frame(state);
    }

    const openrast::image_alpha_t alpha = state->transparent ? openrast::IMAGE_WITH_ALPHA : openrast::IMAGE_WITHOUT_ALPHA;
    if (state->png_file_path != nullptr) {
        std::string error;
        if (!openrast::png_write(state->png_file_path, state->frame_buffer_->buffer, state->frame_buffer_->width, state->frame_buffer_->height, &error, alpha)) {
            log_error("%s", error.c_str());
            return -1;
        }
        log_ok("wrote png " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%u × %u)" ANSI_RESET,
               state->png_file_path, state->frame_buffer_->width, state->frame_buffer_->height);
    }

    if (state->webp_file_path != nullptr) {
        std::string error;
        if (!openrast::webp_write(state->webp_file_path, state->frame_buffer_->buffer, state->frame_buffer_->width, state->frame_buffer_->height, state->webp_quality, &error,
                                  alpha)) {
            log_error("%s", error.c_str());
            return -1;
        }
        log_ok("wrote webp " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%u × %u)" ANSI_RESET,
               state->webp_file_path, state->frame_buffer_->width, state->frame_buffer_->height);
    }

    if (state->write_ppm) {
        if (!openrast::write_ppm_FB2(state->frame_buffer_, state->ppm_file_name)) {
            log_error("could not write ppm " ANSI_BOLD "%s" ANSI_RESET, state->ppm_file_name);
            return -1;
        }
        log_ok("wrote ppm " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%u × %u)" ANSI_RESET,
               state->ppm_file_name, state->frame_buffer_->width, state->frame_buffer_->height);
    }

    if (!state->use_gtk_ && !state->png_file_path && !state->webp_file_path && !state->write_ppm && !state->bench_frames) {
        log_info("picture       nobody gets to see it " ANSI_GRAY "· -png <file> writes it, -gtk opens a window, -help says what else there is" ANSI_RESET);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    log_header(OPENRAST_VERSION);

    application_t state{};
    // the buffers of a big frame, a big model or its textures can be more than there is memory for
    try {
        state.exit_code = static_cast<int8_t>(run(&state, argc, argv));
    } catch (const std::bad_alloc &) {
        log_error("out of memory " ANSI_GRAY "(a smaller -w and -h or a smaller model need less)" ANSI_RESET);
        state.exit_code = -1;
    } catch (const std::exception &e) {
        log_error("%s", e.what());
        state.exit_code = -1;
    }

    free_state(&state);
    log_exit("exited with code " ANSI_RESET ANSI_BOLD "%s%d" ANSI_RESET, state.exit_code == 0 ? ANSI_GREEN : ANSI_RED, state.exit_code);
    return state.exit_code;
}
