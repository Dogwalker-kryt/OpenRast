/**
 * @file
 * @brief which thread draws which tiles: every tile once, in shares that take equally long and stay as they are when the work does.
 *        and pictures that don't depend on what the renderer has drawn before
 */

#include "test_common.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/thread_pool.hpp"
#include "../src/render/tile_shares.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using render_detail::tile_run_t;
using render_detail::tile_shares_t;

/**
 * @brief every thread begins with its own share, and items of a thread that doesn't get on are taken by the others
 */
void test_pool_shares() {
    const auto too_long = std::chrono::seconds(20);
    for (const unsigned threads : {1u, 2u, 5u}) {
        thread_pool_t pool(threads);

        // all wait until everybody has begun, so nobody is there to help
        std::vector<unsigned> got(threads, 99);
        std::atomic<unsigned> begun{0};
        const auto start = std::chrono::steady_clock::now();
        const auto together = [&](const size_t item, const unsigned thread) {
            got[item] = thread;
            ++begun;
            while (begun < threads && std::chrono::steady_clock::now() - start < too_long) std::this_thread::yield();
        };
        if (threads > 1) {
            pool.parallel_for(threads, together);
            bool own = true;
            for (unsigned t = 0; t < threads; ++t) own = own && got[t] == t;
            CHECK(own, "pool: %u threads don't begin with their own items", threads);
        }

        // shares of any size, some of them empty
        std::mt19937 rng(threads);
        for (int round = 0; round < 200; ++round) {
            std::vector<size_t> first(threads + 1, 0);
            for (unsigned t = 0; t < threads; ++t) first[t + 1] = first[t] + (rng() % 3 ? rng() % 50 : 0);
            std::vector<std::atomic<int>> calls(first[threads]);
            pool.parallel_shares([&](const unsigned t) { return first[t]; }, [&](const size_t item, unsigned) { ++calls[item]; });
            const bool once = std::all_of(calls.begin(), calls.end(), [](const std::atomic<int> &c) { return c == 1; });
            if (!once) CHECK(false, "pool: %zu items in shares on %u threads weren't each called once", first[threads], threads);
        }

        // everything is in the last share, and its first item waits until somebody else has done the others
        if (threads > 1) {
            constexpr size_t ITEMS = 100;
            std::atomic<size_t> done{0};
            pool.parallel_shares([&](const unsigned t) { return t < threads ? size_t{0} : ITEMS; }, [&](const size_t item, unsigned) {
                while (item == 0 && done < ITEMS - 1 && std::chrono::steady_clock::now() - start < too_long) std::this_thread::yield();
                ++done;
            });
            CHECK(done == ITEMS && std::chrono::steady_clock::now() - start < too_long, "pool: nobody helps a thread that doesn't get on");
        }
    }
}

/**
 * @brief a picture of tiles that remembers what it is asked to draw
 */
struct tiles_t {
    size_t wide, count;
    unsigned threads;
    tile_shares_t shares;
    std::vector<uint32_t> triangles; // of the last call
    std::vector<int> thread_of;      // who drew them, -1 for nobody
    size_t wrong = 0;                // tiles and runs

    tiles_t(const size_t tiles_x, const size_t tiles_y, const unsigned threads) : wide(tiles_x), count(tiles_x * tiles_y), threads(threads) {}

    /**
     * @param time how long a tile takes, as time(tile). tiles without triangles all have to take the same
     */
    template <typename Time>
    void draw(const std::vector<uint32_t> &t, const bool clear, std::mt19937 &rng, const Time &time) {
        triangles = t;
        std::vector<uint32_t> used;
        for (uint32_t i = 0; i < count; ++i) {
            if (triangles[i]) used.push_back(i);
        }
        std::shuffle(used.begin(), used.end(), rng);
        shares.resize(count, wide, threads);
        shares.plan(&used, triangles, clear);

        thread_of.assign(count, -1);
        wrong += shares.first_run(0) != 0 || shares.first_run(threads) != shares.runs().size();
        for (unsigned thread = 0; thread < threads; ++thread) {
            for (size_t i = shares.first_run(thread); i < shares.first_run(thread + 1); ++i) {
                const tile_run_t &run = shares.runs()[i];
                const bool beyond = run.count == 0 || run.tile + run.count > count || run.tile / wide != (run.tile + run.count - 1) / wide;
                wrong += beyond || (run.triangles && run.count != 1);
                if (beyond) continue;
                for (uint32_t k = run.tile; k < run.tile + run.count; ++k) {
                    wrong += thread_of[k] >= 0 || (triangles[k] > 0) != run.triangles;
                    thread_of[k] = static_cast<int>(thread);
                }
                if (i > shares.first_run(thread)) {
                    const tile_run_t &last = shares.runs()[i - 1];
                    // in a frame's first call row by row, tiles without triangles in one go. later the heaviest first
                    wrong += clear ? run.tile != last.tile + last.count || (!run.triangles && !last.triangles && run.tile % wide != 0)
                                   : triangles[run.tile] > triangles[last.tile];
                }
                shares.took(run, run.count * static_cast<uint64_t>(time(run.tile)));
            }
        }
        for (size_t i = 0; i < count; ++i) wrong += (thread_of[i] >= 0) != (clear || triangles[i] > 0);
    }
};

std::vector<uint32_t> any_triangles(const size_t count, std::mt19937 &rng) {
    std::vector<uint32_t> triangles(count, 0);
    const uint32_t density = 1 + rng() % 5;
    for (uint32_t &t : triangles) {
        if (rng() % density == 0) t = 1 + rng() % 50;
    }
    return triangles;
}

/**
 * @return how many shares would be fairer if they began a tile earlier or later
 */
size_t unfair_shares(const std::vector<int> &thread_of, const std::vector<double> &time, const unsigned threads) {
    const double total = std::accumulate(time.begin(), time.end(), 0.0);
    size_t unfair = 0, begin = 0;
    double before = 0.0; // what the tiles before the share take
    for (unsigned t = 1; t < threads; ++t) {
        for (; begin < time.size() && thread_of[begin] < static_cast<int>(t); ++begin) before += time[begin];
        const double fair = total * t / threads, off = std::fabs(before - fair) - 1e-4 * total;
        unfair += (begin > 0 && std::fabs(before - time[begin - 1] - fair) < off) || (begin < time.size() && std::fabs(before + time[begin] - fair) < off);
    }
    return unfair;
}

/**
 * @brief frames of several calls in pictures of all sizes
 */
void test_shares() {
    std::mt19937 rng(20261224);
    size_t wrong = 0, moved = 0, elsewhere = 0, scattered = 0, unfair_first = 0, unfair = 0, unfair_uncleared = 0;
    for (int round = 0; round < 200; ++round) {
        const unsigned threads = 1 + rng() % (round % 10 == 0 ? 40 : 6);
        tiles_t tiles(1 + rng() % 24, 1 + rng() % 20, threads);
        const auto as_time = [&](const std::vector<uint32_t> &t, const double clear) {
            std::vector<double> time(t.size());
            for (size_t i = 0; i < t.size(); ++i) time[i] = t[i] + clear;
            return time;
        };

        // nobody clears: every call goes by its own triangles
        for (int call = 0; call < 2; ++call) {
            const std::vector<uint32_t> triangles = any_triangles(tiles.count, rng);
            tiles.draw(triangles, false, rng, [&](const size_t) { return rng() % 1000; });
            // tiles that nobody draws take no time, so they may as well be a part of the share before them
            std::vector<int> all = tiles.thread_of;
            for (size_t i = 0; i < tiles.count; ++i) all[i] = all[i] >= 0 ? all[i] : i > 0 ? all[i - 1] : 0;
            unfair_uncleared += unfair_shares(all, as_time(triangles, 0.0), threads);
        }

        // the first frame knows only the triangles too
        std::vector<uint32_t> triangles = any_triangles(tiles.count, rng);
        std::vector<double> frame(tiles.count, 0.0); // how long the tiles took in it
        std::vector<uint32_t> costs(tiles.count);
        for (uint32_t &c : costs) c = rng() % 8 ? rng() % 1000 : rng() % 50000;
        const auto time = [&](const size_t tile) { return tiles.triangles[tile] ? costs[tile] : 100u; };
        const auto draw = [&](const bool clear) {
            tiles.draw(triangles, clear, rng, time);
            for (size_t i = 0; i < tiles.count; ++i) frame[i] += tiles.thread_of[i] < 0 ? 0.0 : time(i);
        };
        draw(true);
        unfair_first += unfair_shares(tiles.thread_of, as_time(triangles, 32.0), threads);

        std::vector<int> owner = tiles.thread_of;
        const std::vector<uint32_t> first = triangles, second = any_triangles(tiles.count, rng), third = any_triangles(tiles.count, rng);
        for (int f = 0; f < 4; ++f) {
            // more calls without a clear: every tile stays with the thread that cleared it
            for (const std::vector<uint32_t> *more : {&second, &third}) {
                triangles = *more;
                draw(false);
                for (size_t i = 0; i < tiles.count; ++i) elsewhere += tiles.thread_of[i] >= 0 && tiles.thread_of[i] != owner[i];
            }
            // the next frame goes by how long all of that took
            const std::vector<double> last = frame;
            std::fill(frame.begin(), frame.end(), 0.0);
            triangles = first;
            draw(true);
            unfair += unfair_shares(tiles.thread_of, last, threads);
            for (size_t i = 1; i < tiles.count; ++i) scattered += tiles.thread_of[i] < tiles.thread_of[i - 1];
            // which is the same in all of them, so nothing moves any more
            if (f > 0) moved += tiles.thread_of != owner;
            owner = tiles.thread_of;
        }
        wrong += tiles.wrong;

        // another size or other threads: whatever was known is forgotten
        for (const bool size : {false, true}) {
            tiles.threads = threads + (size ? 0 : 1 + rng() % 3);
            tiles.wide = size ? 1 + rng() % 30 : tiles.wide;
            tiles.count = size ? tiles.wide * (1 + rng() % 9) : tiles.count;
            triangles = any_triangles(tiles.count, rng);
            tiles.wrong = 0;
            tiles.draw(triangles, true, rng, [](size_t) { return 1; });
            unfair_first += unfair_shares(tiles.thread_of, as_time(triangles, 32.0), tiles.threads);
            wrong += tiles.wrong;
        }
    }
    CHECK(wrong == 0, "tile shares: %zu tiles or runs are wrong", wrong);
    CHECK(scattered == 0, "tile shares: %zu tiles aren't with their neighbours", scattered);
    CHECK(elsewhere == 0, "tile shares: %zu tiles change their thread within a frame", elsewhere);
    CHECK(moved == 0, "tile shares: %zu times others for the same work", moved);
    CHECK(unfair_first == 0 && unfair_uncleared == 0, "tile shares: %zu and %zu unfair ones without a frame before", unfair_first, unfair_uncleared);
    CHECK(unfair == 0, "tile shares: %zu unfair ones", unfair);
}

mesh_t mesh_of(const std::string &text) {
    obj_model model{};
    mesh_t mesh;
    const bool ok = load_obj_text(text.c_str(), &model) && mesh_build(&model, nullptr, MESH_DEFAULT_CREASE_ANGLE, &mesh);
    CHECK(ok, "tile shares: no mesh");
    obj_free(&model);
    return mesh;
}

/**
 * @brief one renderer draws calls of all kinds into pictures of several sizes, and each has to look as if a new renderer with one
 *        thread had drawn it
 */
void test_calls_in_a_row() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> any(-1.0f, 1.0f);
    std::string many;
    for (int i = 0; i < 3000; ++i) {
        const float x = 2.0f * any(rng), y = 1.5f * any(rng), z = any(rng);
        for (int k = 0; k < 3; ++k) {
            many += "v " + std::to_string(x + 0.3f * any(rng)) + " " + std::to_string(y + 0.3f * any(rng)) + " " + std::to_string(z + 0.3f * any(rng)) + "\n";
        }
        many += "f -3 -2 -1\n";
    }
    const mesh_t soup = mesh_of(many), single = mesh_of("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n"), nothing;

    renderer_t renderer(3);
    constexpr uint32_t SIZES[][2] = {{640, 360}, {1100, 1000}, {37, 21}, {360, 640}};
    int different = 0, drawn = 0;
    for (int frame = 0; frame < 40; ++frame) {
        const uint32_t *size = SIZES[frame % 8 < 5 ? 0 : rng() % 4];
        const size_t pixels = static_cast<size_t>(size[0]) * size[1];
        buffers_t got(size[0], size[1]), expected(size[0], size[1]);
        got.clear();
        expected.clear();
        renderer_t alone(1);
        camera_t camera;
        camera.yaw = 3.0f * any(rng);
        render_settings_t settings;
        settings.msaa = rng() % 3 ? 1 : 4;

        shadow_map_t map, expected_map;
        const mat4f_t still = mat4f_identity();
        const uint32_t map_size = rng() % 2 ? 256 : 1024;
        if (rng() % 2 && shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 3.0f, map_size) &&
            shadow_map_aim(&expected_map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 3.0f, map_size)) {
            const mesh_t &caster = rng() % 4 ? soup : nothing;
            std::fill(map.depth.begin(), map.depth.end(), 0.5f); // the first mesh clears it, whatever is in there
            renderer.render_shadow_map(&map, &caster, &still);
            alone.render_shadow_map(&expected_map, &caster, &still);
            different += map.depth != expected_map.depth;
            if (&caster == &nothing) different += std::count(map.depth.begin(), map.depth.end(), INFINITY) != static_cast<ptrdiff_t>(map.depth.size());
            settings.shadows = &map;
        }

        const int calls = 1 + static_cast<int>(rng() % 4);
        for (int c = 0; c < calls; ++c) {
            const mesh_t &mesh = rng() % 5 == 0 ? nothing : rng() % 2 ? soup : single;
            mat4f_t place = mat4f_identity();
            const float scale = rng() % 2 ? 1.0f : 0.1f;
            for (int k = 0; k < 3; ++k) {
                place.m[k][k] = scale;
                place.m[k][3] = any(rng);
            }
            const color_t background = 0xFF000000u | rng();
            // most frames begin with a clear, some never get one and some in between
            const bool clear = c == 0 ? rng() % 5 != 0 : rng() % 8 == 0;
            for (const bool threaded : {false, true}) {
                buffers_t &to = threaded ? got : expected;
                (threaded ? renderer : alone).render_mesh(to.fb, to.db, &mesh, &place, &camera, &settings, clear ? &background : nullptr);
            }
            ++drawn;
            if (std::memcmp(got.fb->buffer, expected.fb->buffer, pixels * sizeof(uint32_t)) != 0 ||
                std::memcmp(got.db->buffer, expected.db->buffer, pixels * sizeof(float)) != 0) {
                ++different;
            }
        }
    }
    CHECK(different == 0, "tile shares: %d of %d calls in a row look different", different, drawn);
}

} // namespace

void run_tile_share_tests() {
    test_pool_shares();
    test_shares();
    test_calls_in_a_row();
}
