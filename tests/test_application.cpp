/**
 * Tests for what the program keeps track of between its frames: which soft shadows a model has while it moves, when it stops, when
 * the light changes, and when they take too long.
 */

#include "../src/application.hpp"
#include "test_common.hpp"
#include <chrono>
#include <cmath>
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
     * @brief the soft shadows this pose should have
     */
    soft_shadows_t expected(const bool quick) const {
        render_settings_t settings = state.settings;
        settings.lighting = frame_lights(&state, settings.environment_brightness);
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

    uint64_t brightness() const {
        uint64_t sum = 0;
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
        const uint64_t with = program.brightness();
        // they make the picture darker, and without them there are none
        state.soft = false;
        program.frame(0.0);
        const uint64_t without = program.brightness();
        CHECK(with < without, "a model that moves: %lu of brightness with soft shadows, %lu without", with, without);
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

} // namespace

void run_application_tests() {
    test_moving();
    test_stopping();
    test_picture();
    test_other_light();
    test_too_slow();
}
