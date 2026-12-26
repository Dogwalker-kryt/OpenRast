/**
 * Tests for what the program keeps track of between its frames: which soft shadows a model has while it moves, when it stops, when
 * the light changes, and when they take too long. For the files that get opened while it runs. For what is behind the model:
 * colors, and pictures with alpha that look on every page like the ones drawn for it. And for animated pictures.
 */

#include "../src/application.hpp"
#include "animated_png.hpp"
#include "animated_webp.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

/**
 * @brief a box that goes up and down above another one, drawn like in the window or like in the benchmark
 */
struct program_t {
    application_t state;

    explicit program_t(const bool in_window) {
        state.width = 96;
        state.height = 64;
        state.frame_buffer_ = openrast::create_FB2(96, 64);
        state.depth_buffer = openrast::create_DB(96, 64);
        state.renderer.reset(new renderer_t(2));
        state.settings.shade = SHADE_PBR;
        state.show_floor = true;
        state.has_model = true;
        state.camera.pitch = 0.4f;

        mesh_t &mesh = state.mesh;
        add_box(&mesh, {-0.6f, 0.0f, -0.6f}, {0.6f, 0.2f, 0.6f});
        add_box(&mesh, {-0.3f, 0.3f, -0.2f}, {0.2f, 0.7f, 0.3f});
        mesh.uniform_color = true;
        mesh.uniform_rgb = {0.8f, 0.3f, 0.2f};
        animation_t &animation = state.animation;
        animation.nodes.resize(2);
        animation.positions = mesh.positions;
        animation.normals = mesh.normals;
        animation.face_normals = mesh.face_normals;
        for (uint32_t i = 0; i < 2; ++i) {
            animation_part_t part;
            part.node = i;
            part.offset = mat4f_identity();
            part.first_vertex = i * 24;
            part.vertex_count = 24;
            part.first_triangle = i * 12;
            part.triangle_count = 12;
            animation.parts.push_back(part);
        }
        animation_clip_t clip;
        clip.duration = 1.0f;
        clip.samplers.resize(1);
        clip.samplers[0].times = {0.0f, 0.5f, 1.0f};
        clip.samplers[0].values = {0.0f, 0.0f, 0.0f, 0.1f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
        clip.channels = {{1, 0, PATH_TRANSLATION}};
        animation.clips = {clip};
        state.plays = {{0}};
        fit_model(&state);
        if (in_window) state.soft_per_frame = 8;
    }
    ~program_t() { free_state(&state); }
    program_t(const program_t &) = delete;
    program_t &operator=(const program_t &) = delete;

    static void add_box(mesh_t *mesh, const vec3f_t low, const vec3f_t high) {
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = 0; side < 2; ++side) {
                const auto first = static_cast<uint32_t>(mesh->positions.size());
                float n[3] = {};
                n[axis] = side == 0 ? -1.0f : 1.0f;
                for (int corner = 0; corner < 4; ++corner) {
                    int at[3];
                    at[axis] = side;
                    at[(axis + 1) % 3] = corner == 1 || corner == 2;
                    at[(axis + 2) % 3] = corner >= 2;
                    mesh->positions.push_back({at[0] ? high.x : low.x, at[1] ? high.y : low.y, at[2] ? high.z : low.z});
                    mesh->normals.push_back({n[0], n[1], n[2]});
                }
                for (const uint32_t i : {0, 1, 2, 0, 2, 3}) mesh->indexes.push_back(first + (side == 1 ? i : (4 - i) % 4));
                for (int i = 0; i < 2; ++i) mesh->face_normals.push_back({n[0], n[1], n[2]});
            }
        }
    }

    /**
     * @brief a frame like the next one in the window, or like the next one of the benchmark
     */
    void frame(const double seconds) {
        state.animation_time += seconds;
        rasterize_frame(&state);
    }

    /**
     * @return whether the window wants to draw another frame although nothing changes
     */
    bool goes_on() const { return soft_shadows_visible(&state) && state.next_soft_scene.directions != 0; }

    /**
     * @brief the soft shadows this pose should have in the light of the last frame
     */
    soft_shadows_t expected(const bool quick) const {
        render_settings_t settings = state.settings;
        settings.environment = state.environment.empty() ? nullptr : &state.environment;
        if (current_lights(&state) != LIGHTING_NONE) settings.environment_brightness = ENVIRONMENT_BESIDE_LIGHTS;
        settings.lighting = frame_lights(&state, settings.environment_brightness);
        settings.shadows = state.soft_scene.shadows ? &state.shadow_map : nullptr;
        const placed_mesh_t mesh = {&state.mesh, state.model_matrix};
        soft_shadows_t soft;
        soft_shadows_aim(&soft, &mesh, 1, state.ground_height, settings, quick ? 32 : 128, 4, quick ? SOFT_SHADOWS_QUICK : SOFT_SHADOWS_FINE);
        renderer_t renderer(1);
        CHECK(renderer.render_soft_shadows(&soft), "the program: no soft shadows for this pose");
        return soft;
    }

    bool has(const soft_shadows_t &soft) const {
        const soft_shadows_t &now = state.soft_shadows;
        return now.ready && now.points == soft.points && now.bounced == soft.bounced && now.ground_light == soft.ground_light && now.ground_bounced == soft.ground_bounced;
    }

    size_t brightness() const {
        size_t sum = 0;
        for (size_t i = 0; i < state.width * state.height; ++i) sum += state.frame_buffer_->buffer[i] >> 8 & 0xFF;
        return sum;
    }
};

/**
 * @brief a model that moves has quick soft shadows for its pose in every frame, in the benchmark and in the window
 */
void test_moving() {
    for (const bool in_window : {false, true}) {
        program_t program(in_window);
        application_t &state = program.state;
        state.playing = true;
        for (int i = 0; i < 4; ++i) {
            program.frame(0.07);
            CHECK(state.soft_scene.quick && state.soft_scene.pose == state.pose_number && program.has(program.expected(true)), "a model that moves: the soft shadows of frame %d are others", i);
            CHECK(!program.goes_on(), "a model that moves: something is left to do after frame %d", i);
            // when it is still where it was they don't get computed again
            state.soft_shadows.points[0] = 0.125f;
            program.frame(0.0);
            CHECK(state.soft_shadows.points[0] == 0.125f, "a model that moves: the same soft shadows once more in frame %d", i);
        }
        const size_t with = program.brightness();
        // they make the picture darker, and without them there are none
        state.soft = false;
        program.frame(0.0);
        const size_t without = program.brightness();
        CHECK(with < without, "a model that moves: %zu of brightness with soft shadows, %zu without", with, without);
        program.frame(0.07);
        CHECK(!state.soft_shadows.ready, "a model that moves: there are old soft shadows");
        state.soft = true;
        program.frame(0.07);
        CHECK(program.has(program.expected(true)), "a model that moves: other soft shadows after they were off");
    }
}

/**
 * @brief when it stops in the window the quick ones stay until the fine ones are done, over several frames, and when it is moved on
 *        by hand it has quick ones at once
 */
void test_stopping() {
    program_t program(true);
    application_t &state = program.state;
    state.playing = true;
    program.frame(0.3);
    program.frame(0.1);
    state.playing = false;
    for (int step = 0; step < 2; ++step) {
        const soft_shadows_t quick = program.expected(true);
        CHECK(program.has(quick), "a model that stopped: it has no quick soft shadows, step %d", step);
        int frames = 0;
        do {
            CHECK(program.has(quick), "a model that stopped: the quick soft shadows are gone after %d frames, step %d", frames, step);
            program.frame(0.0);
            ++frames;
        } while (program.goes_on() && frames < 10000);
        CHECK(frames > 3 && frames < 10000 && !state.soft_scene.quick && program.has(program.expected(false)), "a model that stopped: other soft shadows after %d frames, step %d", frames, step);
        program.frame(0.0);
        CHECK(!program.goes_on(), "a model that stopped: there is always something to do, step %d", step);
        if (step == 0) program.frame(ANIMATION_STEP);
    }

    // moved on while the fine ones for the pose before aren't done
    program.frame(ANIMATION_STEP);
    program.frame(0.0);
    CHECK(program.goes_on(), "a model that is moved by hand: nothing is left to do");
    program.frame(ANIMATION_STEP);
    CHECK(program.goes_on() && program.has(program.expected(true)), "a model that is moved by hand: it has other soft shadows");
    int frames = 0;
    for (; program.goes_on() && frames < 10000; ++frames) {
        CHECK(state.soft_scene.pose == state.pose_number, "a model that is moved by hand: the soft shadows after %d frames are for the pose before", frames);
        program.frame(0.0);
    }
    CHECK(program.has(program.expected(false)), "a model that is moved by hand: other soft shadows after %d frames", frames);
}

/**
 * @brief a single picture has fine ones, whatever pose the model is in
 */
void test_picture() {
    program_t program(false);
    for (int i = 0; i < 2; ++i) {
        program.frame(0.3);
        CHECK(!program.state.soft_scene.quick && !program.goes_on() && program.has(program.expected(false)), "a picture: it has other soft shadows");
    }
}

/**
 * @brief when the light changes the model keeps what it has until the next ones are done. only one that moves gets new ones at once
 */
void test_other_light() {
    program_t program(true);
    application_t &state = program.state;
    state.has_model = true;
    program.frame(0.0);
    for (int i = 0; program.goes_on() && i < 10000; ++i) program.frame(0.0);
    const soft_shadows_t before = program.expected(false);
    CHECK(program.has(before), "other light: there are no fine soft shadows to begin with");
    state.settings.environment_turn = 1.5f;
    program.frame(0.0);
    CHECK(program.goes_on() && program.has(before), "other light: the old soft shadows are gone");
    // while they are computed the light changes once more
    state.settings.environment_turn = 0.7f;
    int frames = 1;
    for (; program.goes_on() && frames < 10000; ++frames) {
        CHECK(!state.soft_scene.quick, "other light: there are quick soft shadows after %d frames", frames);
        program.frame(0.0);
    }
    CHECK(frames > 6 && program.has(program.expected(false)), "other light: the soft shadows after %d frames are for another one", frames);

    state.playing = true;
    program.frame(0.1);
    state.settings.environment_turn = -0.4f;
    program.frame(0.0);
    CHECK(program.has(program.expected(true)), "other light: a model that moves has soft shadows for the old one");

    // the sun of the sky goes down, and nothing else changes
    state.playing = false;
    state.environment_kind = ENVIRONMENT_SKY;
    for (const float height : {35.0f, 10.0f}) {
        state.sun_height = height;
        CHECK(load_environment(&state), "other light: there is no sky");
        program.frame(0.0);
        CHECK(program.goes_on(), "other light: the soft shadows stay as they are with the sun at %.0f degrees", static_cast<double>(height));
        for (int i = 0; program.goes_on() && i < 10000; ++i) program.frame(0.0);
    }
}

/**
 * @brief a model whose soft shadows take too long has none while it moves in the window, and gets them when it stops. the benchmark
 *        always has them
 */
void test_too_slow() {
    program_t program(true);
    application_t &state = program.state;
    state.playing = true;
    program.frame(0.1);
    CHECK(state.soft_shadows.ready && state.soft_slow_frames < SOFT_SLOW_FRAMES, "too slow: after a single frame");
    state.soft_slow_frames = SOFT_SLOW_FRAMES;
    for (int i = 0; i < 3; ++i) program.frame(0.1);
    CHECK(!soft_shadows_visible(&state) && !program.goes_on() && !state.soft_shadows.ready, "too slow: there are soft shadows, but nobody has time for them");
    state.playing = false;
    program.frame(0.0);
    CHECK(program.goes_on() && program.has(program.expected(true)), "too slow: no soft shadows after the model stopped");
    for (int i = 0; program.goes_on() && i < 10000; ++i) program.frame(0.0);
    CHECK(program.has(program.expected(false)), "too slow: no fine soft shadows after the model stopped");
    // the next time they get another chance
    state.playing = true;
    program.frame(0.1);
    CHECK(program.has(program.expected(true)), "too slow: no soft shadows when it moves again");
    state.soft_slow_frames = SOFT_SLOW_FRAMES; // it stops right after the last frame that was too slow
    state.playing = false;
    program.frame(0.0);
    CHECK(state.soft_slow_frames == 0, "too slow: no soft shadows the next time it moves");
    // only slow frames in a row count
    state.playing = true;
    state.soft_slow_frames = SOFT_SLOW_FRAMES - 1;
    const auto start = std::chrono::steady_clock::now();
    program.frame(0.1);
    CHECK(state.soft_slow_frames == 0 || elapsed_ms(start) > SOFT_MOST_MS, "too slow: quick frames count too");

    program_t benchmark(false);
    benchmark.state.playing = true;
    benchmark.state.soft_directions = SOFT_SHADOWS_MAX_DIRECTIONS;
    benchmark.frame(0.1);
    CHECK(benchmark.state.soft_shadows.ready && benchmark.state.soft_slow_frames == 0, "too slow: the benchmark counts slow frames");
}

/**
 * @brief a directory with files to open. it is gone afterwards
 */
struct files_t {
    char directory[32] = "/tmp/openrast_open_XXXXXX";
    std::vector<std::string> written;

    files_t() { CHECK(mkdtemp(directory) != nullptr, "opening: no temporary directory"); }
    ~files_t() {
        for (const std::string &path : written) std::remove(path.c_str());
        rmdir(directory);
    }
    files_t(const files_t &) = delete;
    files_t &operator=(const files_t &) = delete;

    std::string write(const std::string &name, const std::string &text) {
        const std::string path = std::string(directory) + "/" + name;
        FILE *file = std::fopen(path.c_str(), "wb");
        const bool ok = file && std::fwrite(text.data(), 1, text.size(), file) == text.size();
        if (file) std::fclose(file);
        CHECK(ok, "opening: can't write %s", path.c_str());
        written.push_back(path);
        return path;
    }
};

/**
 * @brief a pyramid, a bit larger or smaller
 */
std::string pyramid(const std::string &size) {
    return "v " + size + " 0 0\nv 0 0 -" + size + "\nv -" + size + " 0 0\nv 0 0 " + size + "\nv 0 1 0\nf 1 2 3 4\nf 1 5 2\nf 2 5 3\nf 3 5 4\nf 4 5 1\n";
}

/**
 * @brief a triangle that slides to and fro in a second, and turns in two of them. three floats per line and corner
 */
std::string sliding_triangle() {
    // 0 0 0, 1 0 0, 0 1 0; times 0, 1; places 0 0 0, 0 0 2; times 0, 2; turns 0 0 0 1, 0 1 0 0
    const char *data = "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAgD8AAAAAAACAPwAAAAAAAAAA";
    return std::string("{\"asset\":{\"version\":\"2.0\"},\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}],") +
           "\"buffers\":[{\"byteLength\":108,\"uri\":\"data:application/octet-stream;base64," + data + "\"}],\"bufferViews\":[{\"buffer\":0,\"byteLength\":108}]," +
           "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,0]}," +
           "{\"bufferView\":0,\"byteOffset\":36,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\",\"min\":[0],\"max\":[1]}," +
           "{\"bufferView\":0,\"byteOffset\":44,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}," +
           "{\"bufferView\":0,\"byteOffset\":68,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\",\"min\":[0],\"max\":[2]}," +
           "{\"bufferView\":0,\"byteOffset\":76,\"componentType\":5126,\"count\":2,\"type\":\"VEC4\"}]," +
           "\"animations\":[{\"name\":\"slide\",\"samplers\":[{\"input\":1,\"output\":2}],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"translation\"}}]}," +
           "{\"name\":\"turn\",\"samplers\":[{\"input\":3,\"output\":4}],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"rotation\"}}]}]}";
}

/**
 * @brief a panorama in one color, and with one pixel above the horizon in another one when there is a sun
 */
std::string even_panorama(const std::string &rgbe, const std::string &sun = "") {
    const size_t width = sun.empty() ? 8 : 256, height = width / 2, sun_at = height / 4 * width + width / 3;
    std::string text = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " + std::to_string(height) + " +X " + std::to_string(width) + "\n";
    for (size_t i = 0; i < width * height; ++i) text += !sun.empty() && i == sun_at ? sun : rgbe;
    return text;
}

/**
 * @brief what the program shows after it has finished everything it wants to
 */
std::vector<uint32_t> picture_of(program_t *program) {
    program->frame(0.0);
    for (int i = 0; program->goes_on() && i < 10000; ++i) program->frame(0.0);
    const uint32_t *pixels = program->state.frame_buffer_->buffer;
    return {pixels, pixels + program->state.width * program->state.height};
}

/**
 * @brief as long as it is there nothing gets printed: the program says a lot about the files it opens, and here many can't be read
 */
struct quiet_t {
    int out, errors;

    quiet_t() {
        std::fflush(stdout);
        out = dup(STDOUT_FILENO);
        errors = dup(STDERR_FILENO);
        const int nowhere = open("/dev/null", O_WRONLY);
        dup2(nowhere, STDOUT_FILENO);
        dup2(nowhere, STDERR_FILENO);
        close(nowhere);
    }
    ~quiet_t() {
        std::fflush(stdout);
        dup2(out, STDOUT_FILENO);
        dup2(errors, STDERR_FILENO);
        close(out);
        close(errors);
    }
    quiet_t(const quiet_t &) = delete;
    quiet_t &operator=(const quiet_t &) = delete;
};

std::string opened(application_t *state, const std::vector<std::string> &paths) {
    const quiet_t quiet;
    return open_files(state, paths);
}

bool opened_again(application_t *state, const std::string &path) {
    const quiet_t quiet;
    return open_model(state, path, true);
}

/**
 * @brief the program as if it had been started with this model
 */
struct started_t : program_t {
    explicit started_t(const std::string &path) : program_t(true) {
        const float pitch = state.camera.pitch;
        state.camera = camera_t{};
        state.camera.pitch = pitch;
        state.animation = animation_t{};
        state.plays.clear();
        state.mesh = mesh_t{};
        state.model_path = path.c_str();
        bool loaded = false;
        {
            const quiet_t quiet;
            loaded = load_model(&state);
        }
        CHECK(loaded, "opening: %s doesn't load", path.c_str());
        state.playing = false;
    }
};

/**
 * @brief a model that gets opened looks like the program had been started with it, and one that can't be read changes nothing
 */
void test_open_model() {
    files_t files;
    const std::string small = files.write("small.obj", pyramid("0.7")), moving = files.write("moving.GLTF", sliding_triangle());
    const std::string broken = files.write("broken.obj", "v 0 0\nf 1 2 3\n"), other = files.write("notes.txt", "a pyramid");
    const std::string bad_gltf = files.write("bad.gltf", "{\"asset\":{\"version\":\"2.0\"}");

    program_t program(true);
    application_t &state = program.state;
    state.home_camera.pitch = 0.4f;
    state.camera.yaw = 2.0f;
    state.camera.target = {0.3f, 0.2f, 0.1f};
    state.shadows = true;
    program.frame(0.3);
    const std::vector<uint32_t> before = picture_of(&program);
    const std::string missing = std::string(files.directory) + "/missing.obj";
    for (const std::string &path : {broken, missing, bad_gltf, other}) {
        const std::string failed = opened(&state, {path});
        CHECK(!failed.empty() && failed.find(file_name(path)) != std::string::npos, "opening: %s gives \"%s\"", path.c_str(), failed.c_str());
        CHECK(state.renderer && state.model_path == nullptr && !state.plays.empty() && state.mesh.triangle_count() == 24, "opening: %s leaves something else behind", path.c_str());
        CHECK(picture_of(&program) == before, "opening: %s changes the picture", path.c_str());
    }
    CHECK(!opened(&state, {}).empty() && !opened(&state, {other, other}).empty(), "opening: nothing can be opened");

    // one that moves after another one that does, and one that stands still after them
    const std::string moving_too = files.write("moving too.gltf", sliding_triangle());
    for (const std::string &path : {moving, moving_too, small, moving}) {
        CHECK(opened(&state, {other, path, small, broken}).empty(), "opening: %s doesn't open", path.c_str());
        CHECK(state.model_path == path && state.playing && state.animation_time == 0.0 && state.mesh.triangle_count() == (path == small ? 6u : 1u), "opening: another model than %s", path.c_str());
        CHECK(state.plays.size() == (path == small ? 0u : 3u) && state.play == 0, "opening: %s has %zu animations", path.c_str(), state.plays.size());
        CHECK(!state.soft_shadows.ready, "opening: %s has the soft shadows of the model before", path.c_str());
        state.playing = false;
        started_t started(path);
        started.state.shadows = true;
        CHECK(picture_of(&program) == picture_of(&started), "opening: %s looks different than at the start of the program", path.c_str());
        CHECK(state.camera.yaw == state.home_camera.yaw && state.camera.target.x == 0.0f && state.camera.distance == started.state.camera.distance, "opening: the camera looks somewhere else");
        state.camera.yaw += 1.0f;
        program.frame(0.4);
    }

    // without animations at the start there are none later either, and the name of one belongs to one model only
    state.animation_name = "off";
    CHECK(opened(&state, {moving}).empty() && state.plays.empty(), "opening: a model moves although animations are off");
    state.animation_name = "walk";
    CHECK(opened(&state, {moving}).empty() && state.plays.size() == 3, "opening: the name of an animation of the model before is still there");
    // metal stays metal
    state.metallic = 1.0f;
    CHECK(opened(&state, {small}).empty() && state.mesh.surfaces.size() == 1 && state.mesh.surfaces[0].metallic == 1.0f, "opening: -metallic is forgotten");
}

/**
 * @brief the same model once more, after it has changed: the camera and the animation stay where they are
 */
void test_open_again() {
    files_t files;
    const std::string path = files.write("model.obj", pyramid("0.7"));
    program_t program(true);
    application_t &state = program.state;
    CHECK(opened(&state, {path}).empty(), "opening again: no model to begin with");
    state.camera.yaw = 1.0f;
    state.camera.distance *= 0.5f;
    state.home_camera.distance *= 0.9f; // -zoom
    const camera_t camera = state.camera, home = state.home_camera;
    const std::vector<uint32_t> before = picture_of(&program);
    files.write("model.obj", pyramid("0.4"));
    CHECK(opened_again(&state, state.model_path), "opening again: it doesn't open");
    CHECK(state.model_path == path, "opening again: it has another path");
    CHECK(state.camera.yaw == camera.yaw && state.camera.distance == camera.distance && state.home_camera.distance == home.distance, "opening again: the camera has moved");
    CHECK(picture_of(&program) != before, "opening again: nothing has changed");
    files.write("model.obj", "v 0 0\n");
    const std::vector<uint32_t> after = picture_of(&program);
    CHECK(!opened_again(&state, state.model_path) && picture_of(&program) == after, "opening again: a file that is broken now changes the picture");

    const std::string moving = files.write("moving.gltf", sliding_triangle());
    CHECK(opened(&state, {moving}).empty(), "opening again: no moving model");
    state.play = 2;
    fit_model(&state);
    state.animation_time = 1.25;
    state.playing = false;
    const std::vector<uint32_t> turned = picture_of(&program);
    CHECK(opened_again(&state, state.model_path), "opening again: the moving model doesn't open");
    CHECK(state.play == 2 && state.animation_time == 1.25 && !state.playing, "opening again: the animation has started anew");
    CHECK(picture_of(&program) == turned, "opening again: the same file looks different");
    // it has other animations now
    CHECK(opened_again(&state, path + "/../model.obj") == false, "opening again: a file as a folder");
    files.write("moving.gltf", pyramid("0.5"));
    CHECK(!opened_again(&state, state.model_path), "opening again: an obj file in a gltf file");
    files.write("model.obj", pyramid("0.5"));
    state.play = 1;
    CHECK(opened_again(&state, path) && state.plays.empty() && state.play == 0 && state.animation_time == 0.0 && state.playing, "opening again: an animation the model doesn't have any more");
    program.frame(0.1);
}

/**
 * @brief a panorama lights the model and is behind it. one that can't be read leaves the light as it is
 */
void test_open_environment() {
    files_t files;
    const std::string red = files.write("red.hdr", even_panorama("\xF0\x20\x20\x81")), blue = files.write("blue.HDR", even_panorama("\x20\x20\xF0\x81"));
    const std::string sunny = files.write("sunny.hdr", even_panorama("\x40\x50\x80\x80", "\xF0\xE0\xD0\x90"));
    const std::string broken = files.write("broken.hdr", "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n");
    const std::string model = files.write("model.obj", pyramid("0.7"));
    program_t program(true);
    application_t &state = program.state;
    state.settings.shade = SHADE_SMOOTH;
    const std::vector<uint32_t> smooth = picture_of(&program);
    CHECK(!opened(&state, {broken}).empty() && state.settings.shade == SHADE_SMOOTH && state.environment_kind == ENVIRONMENT_STUDIO && !state.environment_path && picture_of(&program) == smooth,
          "a panorama: one that is broken changes something");

    const auto redder = [&] { // the pixel in the corner has so much more red than blue
        const uint32_t pixel = state.frame_buffer_->buffer[0];
        return static_cast<int>(pixel >> 16 & 0xFF) - static_cast<int>(pixel & 0xFF);
    };
    CHECK(opened(&state, {red}).empty(), "a panorama: it doesn't open");
    CHECK(state.settings.shade == SHADE_PBR && state.environment_kind == ENVIRONMENT_FILE && state.background == BACKGROUND_SHARP && state.environment_path == red, "a panorama: nobody can see it");
    const std::vector<uint32_t> in_red = picture_of(&program);
    CHECK(redder() > 80, "a panorama: the background has %d more red than blue", redder());
    CHECK(!opened(&state, {broken}).empty() && state.environment_path == red && picture_of(&program) == in_red, "a panorama: one that is broken takes the place of another one");
    // others in between have soft shadows of their own and leave nothing behind
    for (const std::string &between : {sunny, blue}) {
        CHECK(opened(&state, {between}).empty() && state.has_sun == (between == sunny) && picture_of(&program) != in_red, "a panorama: %s looks like the one before", between.c_str());
        CHECK(program.has(program.expected(false)), "a panorama: the soft shadows in %s are those of the light before", between.c_str());
        CHECK(opened(&state, {red}).empty() && !state.has_sun && picture_of(&program) == in_red, "a panorama: it looks different after %s", between.c_str());
    }
    bool loaded = false;
    {
        const quiet_t quiet;
        loaded = load_environment(&state);
    }
    CHECK(loaded && picture_of(&program) == in_red, "a panorama: it looks different when its file is read once more");

    // together with a model, and with a blurred background as before
    state.background = BACKGROUND_BLURRED;
    program.frame(0.0);
    CHECK(opened(&state, {blue, model}).empty() && state.model_path == model && state.environment_path == blue && state.background == BACKGROUND_BLURRED, "a panorama: not together with a model");
    (void)picture_of(&program);
    CHECK(redder() < -80, "a panorama: the background has %d more red than blue after a blue one came", redder());
    const std::string failed = opened(&state, {broken, files.write("broken.glb", "glTF")});
    CHECK(failed == "can't open broken.glb and broken.hdr", "a panorama: \"%s\"", failed.c_str());
}

/**
 * @brief the program without a model shows some triangles, until there is one
 */
void test_open_in_demo() {
    files_t files;
    const std::string path = files.write("model.obj", pyramid("0.7"));
    application_t state;
    state.width = 64; // so narrow that the sides decide how far away the camera is
    state.height = 96;
    state.frame_buffer_ = openrast::create_FB2(64, 96);
    rasterize_frame(&state);
    CHECK(!opened(&state, {std::string(files.directory) + "/missing.glb"}).empty() && !state.has_model, "the demo: there is a model that isn't there");
    rasterize_frame(&state);
    CHECK(opened(&state, {path}).empty() && state.has_model && state.depth_buffer && state.renderer, "the demo: no model");
    rasterize_frame(&state);
    size_t drawn = 0;
    for (size_t i = 0; i < 96 * 64; ++i) drawn += (state.frame_buffer_->buffer[i] & 0xFFFFFF) != 0;
    CHECK(drawn > 500 && drawn < 5000, "the demo: the model has %zu pixels", drawn);
    CHECK(state.camera.distance == fit_camera_distance(&state.camera, 64.0f / 96.0f), "the demo: the camera is %g away from the model", state.camera.distance);
    free_state(&state);

    CHECK(file_name("a/b c/d.obj") == "d.obj" && file_name("d.obj") == "d.obj" && file_name("/") .empty(), "the name of a file");
    CHECK(has_ending("a.Obj", ".obj") && !has_ending("obj", ".obj") && !has_ending("a.obj.txt", ".obj") && has_ending(".glb", ".glb"), "the ending of a file");
}

// ---- what is behind the model ----

void test_background_names() {
    const struct {
        const char *text;
        background_t background;
        color_t page;
        bool transparent;
        const char *name;
    } known[] = {{"sharp", BACKGROUND_SHARP, BLACK, false, "sharp"},       {"ff8800", BACKGROUND_OFF, 0xFFFF8800u, false, "#ff8800"},
                 {"blurred", BACKGROUND_BLURRED, BLACK, false, "blurred"}, {"transparent", BACKGROUND_OFF, BLACK, true, "transparent"},
                 {"white", BACKGROUND_OFF, WHITE, false, "white"},         {"off", BACKGROUND_OFF, BLACK, false, "off"},
                 {"#3B6ea5", BACKGROUND_OFF, 0xFF3B6EA5u, false, "#3b6ea5"}, {"black", BACKGROUND_OFF, BLACK, false, "off"},
                 {"#FFFFFF", BACKGROUND_OFF, WHITE, false, "white"},       {"000001", BACKGROUND_OFF, 0xFF000001u, false, "#000001"}};
    application_t state;
    // nothing is left of the one before
    for (const auto &k : known) {
        CHECK(background_parse(k.text, &state) && state.background == k.background && state.page == k.page && state.transparent == k.transparent && background_name(&state) == k.name,
              "-background %s: background %d, page %08x, transparent %d, named %s", k.text, state.background, state.page, state.transparent, background_name(&state).c_str());
    }
    for (const char *text : {"", "#", "fff", "#12345", "1234567", "#1234567", "12345g", "+12345", " 12345", "0x1234", "White", "none"}) {
        CHECK(!background_parse(text, &state) && state.background == BACKGROUND_OFF && state.page == 0xFF000001u && !state.transparent, "-background \"%s\": page %08x", text, state.page);
    }
}

/**
 * @brief a picture for a page nobody knows looks on every page like one that was drawn for it, with everything that a model can have
 */
void test_transparent() {
    constexpr int OTHER = 255; // that page can't look like the picture
    const struct {
        const char *name;
        shade_mode_t shade;
        uint8_t msaa;
        bool floor, glass, glow;
        int on_white, on_blue, on_black; // how much they can differ
    } kinds[] = {{"pbr", SHADE_PBR, 1, false, false, false, 1, 1, 1},
                 {"pbr with msaa", SHADE_PBR, 4, false, false, false, 2, 2, 2},
                 // a shadow on a color isn't quite the color times the shadow on white. black pages have a floor that isn't black
                 {"pbr with a floor", SHADE_PBR, 1, true, false, false, 1, 25, OTHER},
                 {"pbr with a floor and msaa", SHADE_PBR, 4, true, false, false, 2, 25, OTHER},
                 {"glass", SHADE_PBR, 4, true, true, false, 4, 25, OTHER},
                 // that can't be seen on a white page, but the picture doesn't know
                 {"glow", SHADE_PBR, 4, false, false, true, OTHER, OTHER, 2},
                 {"smooth", SHADE_SMOOTH, 4, false, false, false, 2, 2, 2},
                 {"smooth with a floor", SHADE_SMOOTH, 1, true, false, false, 1, 1, 1},
                 {"normals", SHADE_NORMALS, 1, false, false, false, 1, 1, 1}};
    for (const auto &kind : kinds) {
        program_t program(false);
        application_t &state = program.state;
        state.settings.shade = kind.shade;
        state.settings.msaa = kind.msaa;
        state.show_floor = kind.floor;
        state.shadows = true;
        state.pbr_lights = LIGHTING_SUN;
        state.soft_directions = SOFT_SHADOWS_MIN_DIRECTIONS;
        state.glow = kind.glow ? 0.5f : 0.0f;
        if (kind.glow) state.settings.exposure = 4.0f;
        if (kind.glass) {
            state.mesh.colors.assign(state.mesh.positions.size(), {0.5f, 0.5f, 0.5f});
            state.mesh.alphas.assign(state.mesh.positions.size(), 0.6f);
            state.mesh.blended_triangles = 12;
        }
        const uint32_t *pixels = state.frame_buffer_->buffer;
        const size_t count = state.width * state.height;
        state.transparent = true;
        rasterize_transparent(&state);
        const std::vector<uint32_t> picture(pixels, pixels + count);
        state.transparent = false;

        int empty = 0, solid = 0, between = 0;
        for (const uint32_t p : picture) ++(p >> 24 == 0 ? empty : p >> 24 == 255 ? solid : between);
        const bool shadows = kind.floor && kind.shade == SHADE_PBR, edges = kind.msaa == 4;
        CHECK(empty > 2000 && solid > 250, "transparent, %s: %d empty pixels, %d solid ones", kind.name, empty, solid);
        CHECK(shadows || kind.glow ? between > 1000 : edges ? between > 20 && between < 200 : between == 0, "transparent, %s: %d pixels let some light through", kind.name, between);
        // otherwise the page would show where the picture ends. the floor of the other shading modes isn't only a shadow
        uint32_t at_border = 0;
        for (size_t x = 0; x < state.width; ++x) at_border = std::max({at_border, picture[x] >> 24, picture[count - 1 - x] >> 24});
        CHECK(at_border <= 1 || (kind.floor && !shadows), "transparent, %s: the shadows are still %u of 255 dark at the borders", kind.name, at_border);

        const struct {
            color_t color;
            int most;
        } pages[] = {{WHITE, kind.on_white}, {0xFF3B6EA5u, kind.on_blue}, {BLACK, kind.on_black}};
        for (const auto &page : pages) {
            state.page = page.color;
            rasterize_frame(&state);
            int worst = 0;
            size_t has_color = 0;
            for (size_t i = 0; i < count; ++i) {
                const uint32_t alpha = picture[i] >> 24;
                for (const int shift : {0, 8, 16}) {
                    const uint32_t on_it = ((picture[i] >> shift & 0xFF) * alpha + (page.color >> shift & 0xFF) * (255 - alpha) + 127) / 255;
                    worst = std::max(worst, std::abs(static_cast<int>(on_it) - static_cast<int>(pixels[i] >> shift & 0xFF)));
                }
                has_color += pixels[i] == page.color;
            }
            CHECK(worst <= page.most && pixels[0] == page.color && has_color > 2000, "transparent, %s: up to %d of 255 off on the page %08x. drawn on it, %zu pixels have its color", kind.name, worst,
                  page.color, has_color);
            if (shadows && page.color == BLACK) CHECK(worst > 100, "transparent, %s: no floor on a black page", kind.name);
        }
    }

    // the triangles that are there without a model
    application_t state;
    state.width = 640;
    state.height = 300;
    state.frame_buffer_ = openrast::create_FB2(640, 300);
    rasterize_transparent(&state);
    const uint32_t *pixels = state.frame_buffer_->buffer;
    const auto is_empty = [](const uint32_t p) { return p == 0; };
    const auto is_solid = [](const uint32_t p) { return p >> 24 == 255; };
    const ptrdiff_t empty = std::count_if(pixels, pixels + size_t{640} * 300, is_empty), solid = std::count_if(pixels, pixels + size_t{640} * 300, is_solid);
    CHECK(solid > 5000 && empty + solid == ptrdiff_t{640} * 300, "transparent, the demo: %td empty pixels, %td solid ones", empty, solid);
    state.page = 0xFF3B6EA5u;
    rasterize_frame(&state);
    CHECK(pixels[0] == state.page && std::count(pixels, pixels + size_t{640} * 300, state.page) == empty, "the demo isn't on the page");
    free_state(&state);
}

/**
 * @brief how long animated pictures are, and that their frames are the ones the program draws for these moments
 */
void test_turntable() {
    const struct {
        double said, clip; // seconds of -turntable, and of the animation. 0 = none
        float turns;
        uint32_t per_second;
        double seconds;
        uint32_t frames;
    } lengths[] = {{0.0, 0.0, 1.0f, 25, 6.0, 150},  {2.0, 0.0, 1.0f, 25, 2.0, 50},  {0.0, 0.0, -0.5f, 10, 6.0, 60}, {0.1, 0.0, 1.0f, 1, 0.1, 1},
                   {0.0, 0.0, 0.0f, 25, 6.0, 1}, // nothing moves
                   // an animation plays a whole number of times, and only once when nothing else moves
                   {0.0, 1.0, 1.0f, 25, 6.0, 150},  {0.0, 3.5, 1.0f, 20, 7.0, 140}, {0.0, 5.0, 1.0f, 10, 5.0, 50}, {0.0, 20.0, 1.0f, 10, 20.0, 200},
                   {0.0, 1.25, 0.0f, 20, 1.25, 25}, {3.0, 1.25, 0.0f, 10, 3.0, 30}, {0.0, 0.01, 0.0f, 25, 0.01, 1}};
    for (const auto &length : lengths) {
        program_t program(false);
        application_t &state = program.state;
        if (length.clip > 0.0) state.animation.clips[0].duration = static_cast<float>(length.clip);
        else state.plays.clear();
        state.turntable.seconds = length.said;
        state.turntable.turns = length.turns;
        state.turntable.frames_per_second = length.per_second;
        CHECK(std::fabs(turntable_seconds(&state) - length.seconds) < 1e-6 && turntable_frames(&state) == length.frames,
              "turntable: %g s with an animation of %g s and %g turns: %g s, %u frames", length.said, length.clip, static_cast<double>(length.turns), turntable_seconds(&state), turntable_frames(&state));
    }

    char directory[] = "/tmp/openrast_turntable_XXXXXX";
    CHECK(mkdtemp(directory) != nullptr, "turntable: no temporary directory");
    const std::string path = std::string(directory) + "/turntable.png", webp_path = std::string(directory) + "/turntable.webp", nowhere = std::string(directory) + "/gone/turntable.png";
    const struct {
        const char *name;
        bool transparent;
        bool animated;
        float turns;
        double seconds;
        uint32_t per_second, frames;
        double played; // of the animation, which takes a second
    } kinds[] = {{"around it", false, false, 1.0f, 0.5, 10, 5, 0.0},
                 {"twice the other way", false, false, -2.0f, 0.7, 10, 7, 0.0},
                 {"transparent", true, false, 1.0f, 0.5, 10, 5, 0.0},
                 {"with an animation", false, true, 1.0f, 0.6, 5, 3, 1.0}, // that plays faster
                 {"only the animation", false, true, 0.0f, 1.7, 3, 5, 2.0}};
    for (const auto &kind : kinds) {
        program_t program(false);
        application_t &state = program.state;
        if (!kind.animated) state.plays.clear();
        state.settings.msaa = 4;
        state.soft_directions = SOFT_SHADOWS_MIN_DIRECTIONS;
        state.transparent = kind.transparent;
        state.png_file_path = path.c_str();
        state.webp_file_path = webp_path.c_str();
        state.webp_quality = 100.0f;
        state.turntable.seconds = kind.seconds;
        state.turntable.turns = kind.turns;
        state.turntable.frames_per_second = kind.per_second;
        state.camera.yaw = 0.3f;
        state.animation_time = 0.2;
        turntable_bytes_t bytes;
        uint32_t calls = 0;
        bool in_order = true;
        std::string error;
        const bool written = write_turntable(&state, &bytes, &error, [&](const uint32_t done) { in_order &= done == ++calls; });
        CHECK(written && in_order && calls == kind.frames, "turntable, %s: %u frames: %s", kind.name, calls, error.c_str());
        CHECK(state.camera.yaw == 0.3f && state.animation_time == 0.2, "turntable, %s: the camera or the animation is somewhere else afterwards", kind.name);
        const std::vector<uint8_t> file = bytes_of(path);
        animated_png_t png;
        CHECK(animated_png_read(file, &png, &error) && bytes.png == file.size() && png.width == state.width && png.height == state.height && png.frames_per_second == kind.per_second && png.plays == 0 &&
                  png.frames.size() == kind.frames,
              "turntable, %s: %zu frames in %zu bytes: %s", kind.name, png.frames.size(), file.size(), error.c_str());

        size_t wrong = 0, moved = 0;
        for (size_t i = 0; i < png.frames.size(); ++i) {
            const double share = static_cast<double>(i) / kind.frames;
            state.camera.yaw = 0.3f + static_cast<float>(6.283185307179586 * static_cast<double>(kind.turns) * share);
            state.animation_time = 0.2 + kind.played * share;
            if (kind.transparent) rasterize_transparent(&state);
            else rasterize_frame(&state);
            const uint32_t *pixels = state.frame_buffer_->buffer;
            for (size_t p = 0; p < state.width * state.height; ++p) wrong += png.frames[i].pixels[p] != (kind.transparent ? pixels[p] : pixels[p] | 0xFF000000u);
            moved += i > 0 && png.frames[i].pixels != png.frames[i - 1].pixels;
        }
        CHECK(wrong == 0 && moved + 1 == kind.frames, "turntable, %s: %zu pixels are different, only %zu frames show something new", kind.name, wrong, moved);

        // the webp has the same frames
        const std::vector<uint8_t> webp_file = bytes_of(webp_path);
        animated_webp_t webp;
        CHECK(animated_webp_read(webp_file, &webp, &error) && bytes.webp == webp_file.size() && webp.plays == 0 && webp.alpha == kind.transparent && webp.frames.size() == png.frames.size() &&
                  !webp.durations.empty() && webp.durations[0] == 1000 / kind.per_second,
              "turntable, %s: %zu frames in a webp with %zu bytes: %s", kind.name, webp.frames.size(), webp_file.size(), error.c_str());
        size_t different = 0;
        for (size_t i = 0; i < std::min(webp.frames.size(), png.frames.size()); ++i) different += webp.frames[i].pixels != png.frames[i].pixels;
        CHECK(different == 0, "turntable, %s: %zu frames of the webp are different", kind.name, different);

        // one of them is enough, and if one can't be written that's an error
        state.camera.yaw = 0.3f;
        state.png_file_path = nullptr;
        state.webp_quality = 50.0f;
        CHECK(write_turntable(&state, &bytes, &error, [](uint32_t) {}) && bytes.png == 0 && bytes.webp == bytes_of(webp_path).size() && bytes.webp < webp_file.size(),
              "turntable, %s: only a webp, %zu bytes after %zu: %s", kind.name, static_cast<size_t>(bytes.webp), webp_file.size(), error.c_str());
        for (const bool png_works : {false, true}) {
            state.png_file_path = png_works ? path.c_str() : nowhere.c_str();
            state.webp_file_path = png_works ? nowhere.c_str() : webp_path.c_str();
            CHECK(!write_turntable(&state, &bytes, &error, [](uint32_t) {}) && error.find("could not create") != std::string::npos && state.camera.yaw == 0.3f, "turntable, %s: nowhere to write: %s",
                  kind.name, error.c_str());
        }
    }
    unlink(path.c_str());
    unlink(webp_path.c_str());
    rmdir(directory);
}

} // namespace

void run_application_tests() {
    test_moving();
    test_stopping();
    test_picture();
    test_other_light();
    test_too_slow();
    test_open_model();
    test_open_again();
    test_open_environment();
    test_open_in_demo();
    test_background_names();
    test_transparent();
    test_turntable();
}
