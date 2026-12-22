/**
 * @file
 * @brief the thread pool: every item once, exceptions of any thread, threads the system won't start. and models with
 *        many images, which get decoded side by side
 */

#include "test_common.hpp"
#include "../src/gltf/gltf.hpp"
#include "../src/image/image.hpp"
#include "../src/render/image_jobs.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/thread_pool.hpp"
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void test_every_item_once() {
    for (const unsigned threads : {1u, 2u, 5u}) {
        thread_pool_t pool(threads);
        CHECK(pool.size() == threads, "pool: %u threads instead of %u", pool.size(), threads);
        for (const size_t count : {size_t{0}, size_t{1}, size_t{2}, size_t{1000}}) {
            std::vector<std::atomic<int>> calls(count);
            std::atomic<int> bad_threads{0};
            pool.parallel_for(count, [&](const size_t item, const unsigned thread) {
                ++calls[item];
                if (thread >= threads) ++bad_threads;
            });
            CHECK(std::all_of(calls.begin(), calls.end(), [](const std::atomic<int> &c) { return c == 1; }) && bad_threads == 0,
                  "pool: %zu items on %u threads weren't each called once", count, threads);
        }
    }

    // the free function takes a pool only when it is worth it
    for (const unsigned threads : {0u, 1u, 3u, 100u}) {
        for (const size_t count : {size_t{0}, size_t{1}, size_t{2}, size_t{50}}) {
            std::vector<std::atomic<int>> calls(count);
            std::atomic<int> elsewhere{0};
            const std::thread::id here = std::this_thread::get_id();
            parallel_for(count, threads, [&](const size_t item) {
                ++calls[item];
                if (std::this_thread::get_id() != here) ++elsewhere;
            });
            CHECK(std::all_of(calls.begin(), calls.end(), [](const std::atomic<int> &c) { return c == 1; }), "parallel_for: %zu items, %u threads", count, threads);
            if (threads == 1 || count <= 1) CHECK(elsewhere == 0, "parallel_for: a thread for %zu items and at most %u threads", count, threads);
        }
    }
}

/**
 * @brief an exception reaches the caller whichever thread throws it, and the pool works on after it
 */
void test_pool_exceptions() {
    for (const unsigned threads : {1u, 4u}) {
        thread_pool_t pool(threads);
        for (unsigned thrower = 0; thrower < threads; ++thrower) {
            std::atomic<unsigned> calls{0};
            std::string caught;
            try {
                pool.run([&](const unsigned thread) {
                    ++calls;
                    if (thread == thrower) throw std::runtime_error("thread " + std::to_string(thread));
                });
            } catch (const std::runtime_error &e) {
                caught = e.what();
            }
            CHECK(caught == "thread " + std::to_string(thrower) && calls == threads, "pool: '%s' caught, %u of %u calls", caught.c_str(), calls.load(), threads);
        }

        // when all of them throw, one gets through
        int caught = 0;
        try {
            pool.run([](unsigned) { throw std::bad_alloc(); });
        } catch (const std::bad_alloc &) {
            ++caught;
        }
        CHECK(caught == 1, "pool: %d of many exceptions caught", caught);

        // the items after the one that throws are left out, but for those the other threads have started
        std::atomic<size_t> items{0};
        caught = 0;
        try {
            pool.parallel_for(1000000, [&](const size_t item, unsigned) {
                ++items;
                if (item == 100) throw std::length_error("item 100");
            });
        } catch (const std::length_error &) {
            ++caught;
        }
        CHECK(caught == 1 && items > 100 && items < 1000000, "pool: %zu items called", items.load());

        // and all is well again after it
        items = 0;
        pool.parallel_for(5000, [&](size_t, unsigned) { ++items; });
        CHECK(items == 5000, "pool: %zu of 5000 items after an exception", items.load());
    }

    int caught = 0;
    try {
        parallel_for(20, 4, [](const size_t item) {
            if (item == 19) throw std::bad_alloc();
        });
    } catch (const std::bad_alloc &) {
        ++caught;
    }
    CHECK(caught == 1, "parallel_for: the exception got lost");
}

/**
 * @brief the address space this process uses, in bytes
 */
size_t address_space() {
    size_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    return pages * static_cast<size_t>(sysconf(_SC_PAGESIZE));
}

/**
 * @brief a pool that can't start all of its threads works with those it has. in a process of its own, whose address
 *        space only has room for the stacks of a few
 */
void test_pool_without_threads() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return; // the sanitizers need more address space than any limit
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    return;
#endif
#endif
    fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        rlimit stack{};
        getrlimit(RLIMIT_STACK, &stack);
        const size_t each = stack.rlim_cur == RLIM_INFINITY ? size_t{8} << 20 : static_cast<size_t>(stack.rlim_cur);
        rlimit space{};
        getrlimit(RLIMIT_AS, &space);
        space.rlim_cur = address_space() + 3 * each + each / 2;
        if (setrlimit(RLIMIT_AS, &space) != 0) _exit(3);
        alarm(30); // a pool that waits for threads it doesn't have would wait forever

        thread_pool_t pool(64);
        std::atomic<int> items{0};
        std::atomic<unsigned> threads{0};
        pool.run([&](unsigned) { ++threads; });
        pool.parallel_for(1000, [&](size_t, unsigned) { ++items; });
        _exit(pool.size() >= 1 && pool.size() < 64 && threads == pool.size() && items == 1000 ? 0 : 1);
    }
    int status = -1;
    waitpid(pid, &status, 0);
    CHECK(pid > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0, "pool: threads that can't be started end it, status %d", status);
}

/**
 * @brief an image of noise that takes some time to decode
 */
image_t noise(const uint32_t size, const uint32_t seed) {
    std::mt19937 random(seed);
    image_t image;
    image.width = image.height = size;
    image.pixels.resize(static_cast<size_t>(size) * size);
    for (uint32_t &p : image.pixels) p = random() | 0xFF000000u;
    return image;
}

struct model_files_t {
    std::string directory;

    model_files_t() {
        char name[] = "/tmp/openrast_images_XXXXXX";
        directory = mkdtemp(name) ? std::string(name) + "/" : std::string();
    }
    ~model_files_t() {
        for (const std::string &file : files) std::remove((directory + file).c_str());
        rmdir(directory.c_str());
    }
    model_files_t(const model_files_t &) = delete;
    model_files_t &operator=(const model_files_t &) = delete;

    void write(const std::string &file, const std::string &text) {
        files.insert(file);
        std::ofstream(directory + file) << text;
    }
    void write(const std::string &file, const image_t &image) {
        files.insert(file);
        std::string error;
        png_write((directory + file).c_str(), image.pixels.data(), image.width, image.height, &error);
    }

    std::set<std::string> files;
};

constexpr int IMAGES = 24;
constexpr uint32_t SIZE = 128;

/**
 * @brief the materials of a model with an image each: the right one, in the order of the materials, and a warning for each
 *        that is broken, in that order as well
 */
void check_materials(const char *what, const material_library_t &library, const std::vector<std::string> &warnings, const mesh_t &mesh) {
    CHECK(library.materials.size() == IMAGES, "%s: %zu materials", what, library.materials.size());
    if (library.materials.size() != IMAGES) return;
    int wrong = 0, next = 0, broken = 0;
    for (int i = 0; i < IMAGES; ++i) {
        const material_t &material = library.materials[static_cast<size_t>(i)];
        if (i % 5 == 3) {
            // these are broken
            wrong += material.image != -1;
            wrong += static_cast<size_t>(broken) >= warnings.size() || warnings[static_cast<size_t>(broken)].find("image" + std::to_string(i) + ".png") == std::string::npos;
            ++broken;
            continue;
        }
        const image_t expected = i % 2 ? normal_map_from_normals(noise(SIZE, static_cast<uint32_t>(i)), 1.0f) : noise(SIZE, static_cast<uint32_t>(i));
        const int index = i % 2 ? material.normal_image : material.image;
        wrong += index != next++ || library.images[static_cast<size_t>(index)].pixels != expected.pixels;
        // the mesh has them one further, its first texture is white
        const std::vector<uint32_t> &texels = mesh.textures[static_cast<size_t>(index) + 1].texels;
        wrong += !std::equal(expected.pixels.begin(), expected.pixels.end(), texels.begin());
    }
    CHECK(wrong == 0, "%s: %d of the images are wrong", what, wrong);
    CHECK(warnings.size() == static_cast<size_t>(broken), "%s: %zu warnings, %d expected", what, warnings.size(), broken);
}

void test_many_images() {
    model_files_t files;
    std::string obj = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n", mtl;
    std::string images, textures, materials, primitives;
    for (int i = 0; i < IMAGES; ++i) {
        const std::string n = std::to_string(i), file = "image" + n + ".png", comma = i ? "," : "";
        if (i % 5 == 3) files.write(file, "not a png");
        else files.write(file, noise(SIZE, static_cast<uint32_t>(i)));
        const bool normals = i % 2 && i % 5 != 3;
        obj += "usemtl m" + n + "\nf 1/1 2/2 3/3\n";
        mtl += "newmtl m" + n + "\n" + (normals ? "norm " : "map_Kd ") + file + "\n";
        images += comma + "{\"uri\":\"" + file + "\"}";
        textures += comma + "{\"source\":" + n + "}";
        materials += comma + "{" + (normals ? "\"normalTexture\":{\"index\":" + n + "}" : "\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":" + n + "}}") + "}";
        primitives += comma + "{\"attributes\":{\"POSITION\":0},\"material\":" + n + "}";
    }
    files.write("m.obj", obj);
    files.write("m.mtl", mtl);
    files.write("m.gltf", "{\"asset\":{\"version\":\"2.0\"},\"images\":[" + images + "],\"textures\":[" + textures + "],\"materials\":[" + materials +
                              "],\"meshes\":[{\"primitives\":[" + primitives + "]}],\"accessors\":[{\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]}");

    for (const bool gltf : {false, true}) {
        obj_model model{};
        material_library_t library;
        std::vector<std::string> warnings;
        std::string error;
        const std::string path = files.directory + (gltf ? "m.gltf" : "m.obj");
        const bool ok = gltf ? gltf_load(path.c_str(), &model, &library, &warnings, &error)
                             : obj_load(path.c_str(), &model) && materials_load(path.c_str(), &model, &library, &warnings);
        mesh_t mesh;
        CHECK(ok && mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "many images: %s", error.c_str());
        if (ok) check_materials(gltf ? "glTF images" : "MTL images", library, warnings, mesh);
        obj_free(&model);
    }
}

} // namespace

void run_thread_pool_tests() {
    test_every_item_once();
    test_pool_exceptions();
    test_pool_without_threads();
    test_many_images();
}
