/**
 * @file
 * @brief the gtk4 window: shows the framebuffer through cairo, handles mouse and keys, renders once per monitor refresh when something changed
 */

#include "ui.hpp"
#include "../image/image.hpp"
#include "../log.h"
#include <locale.h>
#include <glib-unix.h>
#include <signal.h>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>

namespace {

constexpr float SPIN_SPEED = 0.8f;        // rad/s
constexpr float ORBIT_SPEED = 0.008f;     // rad per dragged pixel
constexpr float ZOOM_PER_SCROLL = 0.1f;   // distance changes by e^0.1 per wheel notch
constexpr float EXPOSURE_STEP = 1.25992105f; // 2^(1/3), cameras have such steps too
constexpr float TURN_STEP = 0.0872665f;   // of the environment, in radians: 5 degrees
constexpr float SUN_STEP = 2.5f;          // degrees
constexpr int64_t TITLE_INTERVAL_US = 500000;
constexpr int64_t NOTICE_US = 5000000;    // how long the title says that a file can't be opened

application_t *app_state(gpointer data) {
    return static_cast<application_t *>(data);
}

/**
 * @brief ctrl+c / SIGTERM in the terminal closes the app normally so state gets freed and stats get printed
 */
gboolean quit_on_signal(gpointer data) {
    g_application_quit(G_APPLICATION(data));
    return G_SOURCE_REMOVE;
}

void set_title(application_t *state, const char *status) {
    char title[512];
    if (!state->notice.empty()) {
        snprintf(title, sizeof(title), "OpenRast  ·  %s", state->notice.c_str());
    } else if (state->has_model) {
        char filter[64] = "";
        if (state->mesh.textured()) {
            snprintf(filter, sizeof(filter), "  ·  %s%s", texture_filter_name(state->settings.filter),
                     state->mesh.normal_mapped() && !state->settings.normal_maps ? ", no normal maps" : "");
        }
        char environment[32] = "";
        if (state->settings.shade == SHADE_PBR) snprintf(environment, sizeof(environment), " (%s)", environment_name(state));
        const bool no_lights = current_lights(state) == LIGHTING_NONE && !sun_shines(state);
        snprintf(title, sizeof(title), "OpenRast  ·  %.80s  ·  %s%s%s  ·  culling %s  ·  msaa %s  ·  %s lights%s  ·  %s  ·  %zu tris",
                 file_name(state->model_path).c_str(), shade_mode_name(state->settings.shade), environment, filter, culling_name(state->settings.culling),
                 state->settings.msaa == 4 ? "4x" : "off", no_lights ? "no" : current_lights_name(state).c_str(), state->shadows ? ", shadows" : "",
                 status, state->mesh.triangle_count());
    } else {
        snprintf(title, sizeof(title), "OpenRast  ·  demo, drop a model here  ·  %s", status);
    }
    // the name of a file can be anything, and one that got cut can end in the middle of a letter
    char *text = g_utf8_make_valid(title, -1);
    gtk_window_set_title(GTK_WINDOW(state->window_), text);
    g_free(text);
}

void draw(GtkDrawingArea *, cairo_t *cr, int, int, gpointer data) {
    application_t *state = app_state(data);

    cairo_surface_t *surface = cairo_image_surface_create_for_data(
        reinterpret_cast<unsigned char *>(state->frame_buffer_->buffer),
        CAIRO_FORMAT_ARGB32,
        static_cast<int>(state->frame_buffer_->width),
        static_cast<int>(state->frame_buffer_->height),
        static_cast<int>(state->frame_buffer_->width * sizeof(uint32_t))
    );

    cairo_set_source_surface(cr, surface, 0, 0);
    cairo_paint(cr);
    cairo_surface_destroy(surface);
}

/**
 * @brief the framebuffer always matches the drawing area, so resizing the window renders more or less pixels
 */
void on_resize(GtkDrawingArea *area, const int width, const int height, gpointer data) {
    application_t *state = app_state(data);
    if (width <= 0 || height <= 0) return;

    // the requested size was only the starting size, from now on the window may get smaller than that too
    gtk_drawing_area_set_content_width(area, 0);
    gtk_drawing_area_set_content_height(area, 0);

    if (state->frame_buffer_->width == static_cast<uint32_t>(width) && state->frame_buffer_->height == static_cast<uint32_t>(height)) return;

    openrast::destroy_FB2(state->frame_buffer_);
    state->frame_buffer_ = openrast::create_FB2(static_cast<size_t>(width), static_cast<size_t>(height));

    if (state->depth_buffer) {
        openrast::destroy_DB(state->depth_buffer);
        state->depth_buffer = openrast::create_DB(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    }

    state->width = static_cast<uint64_t>(width);
    state->height = static_cast<uint64_t>(height);

    // render right away, the area gets drawn before the next tick
    rasterize_frame(state);
    state->needs_render = false;
}

void on_orbit_begin(GtkGestureDrag *, double, double, gpointer data) {
    application_t *state = app_state(data);
    state->drag_start_yaw = state->camera.yaw;
    state->drag_start_pitch = state->camera.pitch;
    state->spinning = false;
}

void on_orbit_update(GtkGestureDrag *, const double dx, const double dy, gpointer data) {
    application_t *state = app_state(data);
    camera_orbit(&state->camera,
                 state->drag_start_yaw + static_cast<float>(dx) * ORBIT_SPEED,
                 state->drag_start_pitch + static_cast<float>(dy) * ORBIT_SPEED);
    state->needs_render = true;
}

void on_pan_begin(GtkGestureDrag *, double, double, gpointer data) {
    application_t *state = app_state(data);
    state->drag_start_target = state->camera.target;
}

void on_pan_update(GtkGestureDrag *, const double dx, const double dy, gpointer data) {
    application_t *state = app_state(data);
    state->camera.target = state->drag_start_target;
    camera_pan(&state->camera, static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(state->height));
    state->needs_render = true;
}

gboolean on_scroll(GtkEventControllerScroll *, double, const double dy, gpointer data) {
    application_t *state = app_state(data);
    camera_zoom(&state->camera, std::exp(static_cast<float>(dy) * ZOOM_PER_SCROLL));
    state->needs_render = true;
    return TRUE;
}

void select_shading(application_t *state, const shade_mode_t mode) {
    state->settings.shade = mode;
    log_gtk("shading " ANSI_BOLD "%s" ANSI_RESET, shade_mode_name(mode));
}

/**
 * @brief l: every shading mode remembers its lights. without any only pbr shading has something to show
 */
void next_lights(application_t *state) {
    const bool pbr = state->settings.shade == SHADE_PBR;
    const int choices = pbr ? LIGHTING_PRESET_COUNT : LIGHTING_NONE;
    lighting_preset_t &lights = pbr ? state->pbr_lights : state->lights;
    lights = static_cast<lighting_preset_t>((lights + 1) % choices);
    log_gtk("lights " ANSI_BOLD "%s" ANSI_RESET, current_lights_name(state).c_str());
}

/**
 * @return what to say about keys that only change pbr shading
 */
const char *only_for_pbr(const application_t *state) {
    return state->settings.shade == SHADE_PBR ? "" : ANSI_GRAY " (only for pbr shading)" ANSI_RESET;
}

void change_exposure(application_t *state, const float factor) {
    state->settings.exposure = std::clamp(state->settings.exposure * factor, MIN_EXPOSURE, MAX_EXPOSURE);
    log_gtk("exposure " ANSI_BOLD "%.2f" ANSI_RESET "%s", state->settings.exposure, only_for_pbr(state));
}

/**
 * @brief e: the studio, the sky, and the file when -env named one. a file that can't be read anymore is skipped
 */
void next_environment(application_t *state) {
    do {
        state->environment_kind = static_cast<environment_kind_t>((state->environment_kind + 1) % ENVIRONMENT_KIND_COUNT);
    } while ((state->environment_kind == ENVIRONMENT_FILE && !state->environment_path) || !load_environment(state));
}

/**
 * @brief up and down: only the sun of the sky can move, whoever does that wants to see it
 */
void move_sun(application_t *state, const float degrees) {
    state->sun_height = std::clamp(state->sun_height + degrees, SUN_MIN_HEIGHT, SUN_MAX_HEIGHT);
    state->environment_kind = ENVIRONMENT_SKY;
    load_environment(state);
}

void turn_environment(application_t *state, const float radians) {
    float turn = state->settings.environment_turn + radians;
    if (turn > 3.14159265f) turn -= 6.28318531f;
    if (turn < -3.14159265f) turn += 6.28318531f;
    state->settings.environment_turn = turn;
    log_gtk("environment turned to " ANSI_BOLD "%.0f°" ANSI_RESET "%s", turn * RADIANS_TO_DEGREES, only_for_pbr(state));
}

/**
 * @brief p: the frame as the window shows it, into openrast-<date>-<time>.png in the working directory
 */
void save_screenshot(const application_t *state) {
    char stamp[32];
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    // another one in the same second gets a number
    std::string path = std::string("openrast-") + stamp + ".png";
    for (int n = 2; n < 100 && g_file_test(path.c_str(), G_FILE_TEST_EXISTS); ++n) {
        path = std::string("openrast-") + stamp + "-" + std::to_string(n) + ".png";
    }

    const openrast::FB2 *fb = state->frame_buffer_;
    std::string error;
    if (openrast::png_write(path.c_str(), fb->buffer, fb->width, fb->height, &error)) {
        log_gtk("screenshot " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%u × %u)" ANSI_RESET, path.c_str(), fb->width, fb->height);
    } else {
        log_error("screenshot failed: %s", error.c_str());
    }
}

/**
 * @brief what the keys for the animation do without one
 * @return whether there is one
 */
bool can_play(const application_t *state) {
    if (state->plays.empty()) log_gtk("animation " ANSI_GRAY "(the model has none)" ANSI_RESET);
    return !state->plays.empty();
}

/**
 * @brief , and . stop the animation, and look at it step by step
 */
void step_animation(application_t *state, const double seconds) {
    if (!can_play(state)) return;
    state->playing = false;
    state->animation_time += seconds;
    // before its start it is at its end
    const double length = play_length(state);
    if (state->animation_time < 0.0) state->animation_time += length;
    if (state->animation_time < 0.0) state->animation_time = 0.0;
    log_gtk("animation at " ANSI_BOLD "%.2f s" ANSI_RESET ANSI_GRAY " of %.2f s" ANSI_RESET, length > 0.0 ? std::fmod(state->animation_time, length) : 0.0, length);
}

/**
 * @brief x: the next one from its start
 */
void next_animation(application_t *state) {
    if (!can_play(state)) return;
    state->play = (state->play + 1) % state->plays.size();
    state->animation_time = 0.0;
    fit_model(state);
    forget_soft_shadows(state);
    log_gtk("animation " ANSI_BOLD "%s" ANSI_RESET ANSI_GRAY " (%.1f s)" ANSI_RESET, play_name(state).c_str(), play_length(state));
}

/**
 * @brief says something in the title until something else is to be said there, or for NOTICE_US
 */
void say(application_t *state, const std::string &text) {
    state->notice = text;
    state->notice_until_us = g_get_monotonic_time() + NOTICE_US;
    set_title(state, "");
}

/**
 * @brief opens the files that wait for it. that can take a second, so the title says what is going on before
 */
gboolean open_now(gpointer data) {
    application_t *state = app_state(data);
    const std::vector<std::string> paths = std::move(state->to_open);
    state->to_open.clear();
    if (paths.empty()) return G_SOURCE_REMOVE; // others came right after them and took them along

    const std::string failed = open_files(state, paths);
    state->needs_render = true;
    state->last_frame_time_us = 0; // the time it took is none of the animation's
    if (failed.empty()) state->notice.clear();
    else say(state, failed);
    return G_SOURCE_REMOVE;
}

void open_soon(application_t *state, const std::vector<std::string> &paths) {
    if (paths.empty()) return;
    state->to_open = paths;
    say(state, "opening " + file_name(paths[0]) + (paths.size() > 1 ? " ..." : ""));
    g_timeout_add(50, open_now, state);
}

/**
 * @brief a file manager gives all files that were picked up together
 */
gboolean on_drop(GtkDropTarget *, const GValue *value, double, double, gpointer data) {
    std::vector<std::string> paths;
    GSList *files = gdk_file_list_get_files(static_cast<GdkFileList *>(g_value_get_boxed(value)));
    for (const GSList *file = files; file; file = file->next) {
        char *path = g_file_get_path(G_FILE(file->data));
        if (path) paths.emplace_back(path); // else it isn't a file on this computer
        g_free(path);
    }
    g_slist_free(files);
    if (paths.empty()) say(app_state(data), "only files on this computer can be opened");
    open_soon(app_state(data), paths);
    return !paths.empty();
}

#if GTK_CHECK_VERSION(4, 10, 0)
void on_chosen(GObject *dialog, GAsyncResult *result, gpointer data) {
    GFile *file = gtk_file_dialog_open_finish(GTK_FILE_DIALOG(dialog), result, nullptr); // null when none was chosen after all
    if (!file) return;
    char *path = g_file_get_path(file);
    if (path) open_soon(app_state(data), {path});
    g_free(path);
    g_object_unref(file);
}

/**
 * @brief ctrl+o: lets someone choose a file, first of all in the folder of the model
 */
void choose_file(application_t *state) {
    GtkFileDialog *dialog = gtk_file_dialog_new();
    gtk_file_dialog_set_title(dialog, "Open a model or a panorama");
    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "Models and panoramas (.obj, .gltf, .glb, .hdr)");
    for (const char *ending : {"obj", "gltf", "glb", "hdr"}) gtk_file_filter_add_suffix(filter, ending);
    GListStore *filters = g_list_store_new(GTK_TYPE_FILE_FILTER);
    g_list_store_append(filters, filter);
    gtk_file_dialog_set_filters(dialog, G_LIST_MODEL(filters));
    if (state->model_path) {
        GFile *file = g_file_new_for_path(state->model_path), *folder = g_file_get_parent(file);
        if (folder) gtk_file_dialog_set_initial_folder(dialog, folder);
        g_clear_object(&folder);
        g_object_unref(file);
    }
    gtk_file_dialog_open(dialog, GTK_WINDOW(state->window_), nullptr, on_chosen, state);
    g_object_unref(filters);
    g_object_unref(filter);
    g_object_unref(dialog);
}
#else
void choose_file(application_t *state) {
    say(state, "drop a file onto the window to open it"); // choosing one needs GTK 4.10
}
#endif

/**
 * @brief f5: the same model, with what has been changed in its file in the meantime
 */
void open_again(application_t *state) {
    if (!state->model_path) return;
    bool opened = false;
    try {
        opened = open_model(state, state->model_path, true);
    } catch (const std::exception &e) {
        log_error("%s: %s", state->model_path, e.what());
    }
    state->last_frame_time_us = 0;
    if (opened) state->notice.clear();
    else say(state, "can't open " + file_name(state->model_path));
}

gboolean on_key(GtkEventControllerKey *, const guint keyval, guint, const GdkModifierType modifiers, gpointer data) {
    application_t *state = app_state(data);

    switch (keyval) {
        case GDK_KEY_q:
        case GDK_KEY_Escape:
            g_application_quit(G_APPLICATION(state->gtk_app_));
            return TRUE;

        case GDK_KEY_space:
            state->spinning = !state->spinning;
            break;

        case GDK_KEY_p:
            save_screenshot(state);
            return TRUE; // nothing changed, no new frame needed

        case GDK_KEY_1:
        case GDK_KEY_KP_1:
            select_shading(state, SHADE_FLAT);
            break;

        case GDK_KEY_2:
        case GDK_KEY_KP_2:
            select_shading(state, SHADE_SMOOTH);
            break;

        case GDK_KEY_3:
        case GDK_KEY_KP_3:
            select_shading(state, SHADE_NORMALS);
            break;

        case GDK_KEY_4:
        case GDK_KEY_KP_4:
            select_shading(state, SHADE_PBR);
            break;

        case GDK_KEY_plus:
        case GDK_KEY_equal: // the same key without shift on many keyboards
        case GDK_KEY_KP_Add:
            change_exposure(state, EXPOSURE_STEP);
            break;

        case GDK_KEY_minus:
        case GDK_KEY_KP_Subtract:
            change_exposure(state, 1.0f / EXPOSURE_STEP);
            break;

        case GDK_KEY_e:
            next_environment(state);
            break;

        case GDK_KEY_b:
            state->background = static_cast<background_t>((state->background + 1) % BACKGROUND_COUNT);
            log_gtk("background " ANSI_BOLD "%s" ANSI_RESET "%s", background_name(state->background), only_for_pbr(state));
            break;

        case GDK_KEY_Left:
        case GDK_KEY_KP_Left:
            turn_environment(state, -TURN_STEP);
            break;

        case GDK_KEY_Right:
        case GDK_KEY_KP_Right:
            turn_environment(state, TURN_STEP);
            break;

        case GDK_KEY_Up:
        case GDK_KEY_KP_Up:
            move_sun(state, SUN_STEP);
            break;

        case GDK_KEY_Down:
        case GDK_KEY_KP_Down:
            move_sun(state, -SUN_STEP);
            break;

        case GDK_KEY_m:
            select_shading(state, static_cast<shade_mode_t>((state->settings.shade + 1) % SHADE_MODE_COUNT));
            break;

        case GDK_KEY_c:
            state->settings.culling = static_cast<culling_t>((state->settings.culling + 1) % CULLING_COUNT);
            log_gtk("back face culling " ANSI_BOLD "%s" ANSI_RESET, culling_name(state->settings.culling));
            break;

        case GDK_KEY_r:
            state->camera = state->home_camera;
            break;

        case GDK_KEY_a:
            state->settings.msaa = state->settings.msaa == 4 ? 1 : 4;
            log_gtk("msaa " ANSI_BOLD "%s" ANSI_RESET, state->settings.msaa == 4 ? "4x" : "off");
            break;

        case GDK_KEY_l:
            next_lights(state);
            break;

        case GDK_KEY_s:
            state->shadows = !state->shadows;
            log_gtk("shadows " ANSI_BOLD "%s" ANSI_RESET, state->shadows ? "on" : "off");
            break;

        case GDK_KEY_F5:
            open_again(state);
            break;

        case GDK_KEY_o:
            if (modifiers & GDK_CONTROL_MASK) {
                choose_file(state);
                return TRUE;
            }
            state->soft = !state->soft;
            log_gtk("soft shadows " ANSI_BOLD "%s" ANSI_RESET "%s", state->soft ? "on" : "off", only_for_pbr(state));
            break;

        case GDK_KEY_i:
            state->bounces = state->bounces == 0 ? SOFT_SHADOWS_BOUNCES : 0;
            log_gtk("bounced light " ANSI_BOLD "%s" ANSI_RESET "%s", state->bounces > 0 ? "on" : "off", only_for_pbr(state));
            break;

        case GDK_KEY_g:
            state->glow = state->glow > 0.0f ? 0.0f : GLOW;
            log_gtk("glow " ANSI_BOLD "%s" ANSI_RESET "%s", state->glow > 0.0f ? "on" : "off", only_for_pbr(state));
            break;

        case GDK_KEY_n:
            state->settings.normal_maps = !state->settings.normal_maps;
            log_gtk("normal maps " ANSI_BOLD "%s" ANSI_RESET "%s", state->settings.normal_maps ? "on" : "off",
                    state->mesh.normal_mapped() ? "" : ANSI_GRAY " (the model has none)" ANSI_RESET);
            break;

        case GDK_KEY_k:
            if (!can_play(state)) return TRUE;
            state->playing = !state->playing;
            log_gtk("animation " ANSI_BOLD "%s" ANSI_RESET, state->playing ? "goes on" : "stopped");
            break;

        case GDK_KEY_comma:
            step_animation(state, -ANIMATION_STEP);
            break;

        case GDK_KEY_period:
            step_animation(state, ANIMATION_STEP);
            break;

        case GDK_KEY_x:
            next_animation(state);
            break;

        case GDK_KEY_f:
            state->show_floor = !state->show_floor;
            log_gtk("floor " ANSI_BOLD "%s" ANSI_RESET, state->show_floor ? "on" : "off");
            break;

        case GDK_KEY_t:
            state->settings.filter = static_cast<texture_filter_t>((state->settings.filter + 1) % FILTER_COUNT);
            log_gtk("texture filter " ANSI_BOLD "%s" ANSI_RESET "%s", texture_filter_name(state->settings.filter),
                    state->mesh.textured() ? "" : ANSI_GRAY " (the model has no textures)" ANSI_RESET);
            break;

        default:
            return FALSE;
    }

    state->needs_render = true;
    return TRUE;
}

/**
 * @brief runs once per monitor refresh, spins the camera, renders when something changed and keeps the title stats fresh
 */
gboolean realtime_tick(GtkWidget *widget, GdkFrameClock *clock, gpointer data) {
    application_t *state = app_state(data);
    const int64_t now_us = gdk_frame_clock_get_frame_time(clock);

    if (state->last_frame_time_us == 0) {
        state->last_frame_time_us = now_us;
        state->stats_window_start_us = now_us;
    }

    const int64_t tick_us = now_us - state->last_frame_time_us;
    const float dt = static_cast<float>(tick_us) / 1.0e6f;
    state->last_frame_time_us = now_us;

    if (state->has_model && state->spinning) {
        camera_orbit(&state->camera, state->camera.yaw + SPIN_SPEED * dt, state->camera.pitch);
        state->needs_render = true;
    }

    if (model_moves(state)) {
        state->animation_time += static_cast<double>(tick_us) / 1.0e6;
        state->needs_render = true;
    }

    const bool renders = state->needs_render;
    if (renders) {
        const double raster_ms = rasterize_frame_timed(state);
        // the next soft shadows want to be finished
        state->needs_render = soft_shadows_visible(state) && state->next_soft_scene.directions != 0;
        state->stats_raster_ms += raster_ms;
        state->stats_frames++;
        state->realtime_raster_ms += raster_ms;
        state->realtime_frames++;
        gtk_widget_queue_draw(widget);
        if (state->rendered_before) {
            state->stats_in_a_row_us += tick_us;
            state->stats_in_a_row++;
        }
    }
    state->rendered_before = renders;

    const int64_t window_us = now_us - state->stats_window_start_us;
    if (window_us >= TITLE_INTERVAL_US) {
        if (g_get_monotonic_time() >= state->notice_until_us) state->notice.clear();
        char status[96];
        if (state->stats_frames > 0) {
            // only frames right after another one say how fast they can come, the others waited for something to change
            char fps[32] = "";
            if (state->stats_in_a_row > 0) snprintf(fps, sizeof(fps), "%.0f fps  ·  ", state->stats_in_a_row / (static_cast<double>(state->stats_in_a_row_us) / 1.0e6));
            snprintf(status, sizeof(status), "%sraster %.2f ms", fps, state->stats_raster_ms / state->stats_frames);
        } else {
            snprintf(status, sizeof(status), "idle");
        }
        set_title(state, status);

        state->stats_window_start_us = now_us;
        state->stats_frames = 0;
        state->stats_raster_ms = 0.0;
        state->stats_in_a_row = 0;
        state->stats_in_a_row_us = 0;
    }

    return G_SOURCE_CONTINUE;
}

GtkGesture *add_drag(GtkWidget *widget, const guint button, GCallback begin, GCallback update, application_t *state) {
    GtkGesture *drag = gtk_gesture_drag_new();
    gtk_gesture_single_set_button(GTK_GESTURE_SINGLE(drag), button);
    g_signal_connect(drag, "drag-begin", begin, state);
    g_signal_connect(drag, "drag-update", update, state);
    gtk_widget_add_controller(widget, GTK_EVENT_CONTROLLER(drag));
    return drag;
}

} // namespace

void print_realtime_stats(const application_t *state) {
    if (state->realtime_frames == 0) return;

    const double avg_raster_ms = state->realtime_raster_ms / state->realtime_frames;
    log_gtk(ANSI_BOLD "%lu" ANSI_RESET " frames rendered" ANSI_GRAY " · avg raster " ANSI_RESET ANSI_BOLD "%.3f ms" ANSI_RESET
            ANSI_GRAY " (%.0f fps max) · " ANSI_RESET ANSI_BOLD "%zu" ANSI_RESET ANSI_GRAY " triangles" ANSI_RESET,
            state->realtime_frames, avg_raster_ms, 1000.0 / avg_raster_ms, frame_triangle_count(state));
}

bool window_possible() {
    const bool possible = gtk_init_check();
    // gtk switched to the system locale, keep numbers as "1.5" instead of "1,5" in the title and logs
    setlocale(LC_NUMERIC, "C");
    return possible;
}

void activate(GtkApplication *, gpointer data) {
    application_t *state = app_state(data);

    state->window_ = gtk_application_window_new(state->gtk_app_);
    set_title(state, "starting");

    state->area_ = gtk_drawing_area_new();
    gtk_drawing_area_set_content_width(GTK_DRAWING_AREA(state->area_), static_cast<int>(state->width));
    gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(state->area_), static_cast<int>(state->height));
    gtk_widget_set_size_request(state->area_, 64, 64);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(state->area_), draw, state, nullptr);
    g_signal_connect(state->area_, "resize", G_CALLBACK(on_resize), state);

    add_drag(state->area_, GDK_BUTTON_PRIMARY, G_CALLBACK(on_orbit_begin), G_CALLBACK(on_orbit_update), state);
    add_drag(state->area_, GDK_BUTTON_SECONDARY, G_CALLBACK(on_pan_begin), G_CALLBACK(on_pan_update), state);
    add_drag(state->area_, GDK_BUTTON_MIDDLE, G_CALLBACK(on_pan_begin), G_CALLBACK(on_pan_update), state);

    GtkEventController *scroll = gtk_event_controller_scroll_new(GTK_EVENT_CONTROLLER_SCROLL_VERTICAL);
    g_signal_connect(scroll, "scroll", G_CALLBACK(on_scroll), state);
    gtk_widget_add_controller(state->area_, scroll);

    GtkDropTarget *drop = gtk_drop_target_new(GDK_TYPE_FILE_LIST, GDK_ACTION_COPY);
    g_signal_connect(drop, "drop", G_CALLBACK(on_drop), state);
    gtk_widget_add_controller(state->area_, GTK_EVENT_CONTROLLER(drop));

    GtkEventController *keys = gtk_event_controller_key_new();
    g_signal_connect(keys, "key-pressed", G_CALLBACK(on_key), state);
    gtk_widget_add_controller(state->window_, keys);

    gtk_window_set_child(GTK_WINDOW(state->window_), state->area_);
    gtk_window_present(GTK_WINDOW(state->window_));

    state->playing = true;
    rasterize_frame(state);
    state->needs_render = false;
    // from now on a change of the light must not stop the picture
    if (state->renderer) state->soft_per_frame = 2 * state->renderer->threads();
    gtk_widget_add_tick_callback(state->area_, realtime_tick, state, nullptr);

    g_unix_signal_add(SIGINT, quit_on_signal, state->gtk_app_);
    g_unix_signal_add(SIGTERM, quit_on_signal, state->gtk_app_);
}
