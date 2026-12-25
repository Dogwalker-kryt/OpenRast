#pragma once

#include "../src/obj_parser/obj_parser.h"
#include "../src/rasterizer/simd/triangle_shaded_avx2.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

// the tests use the whole library
using namespace openrast;

extern int g_checks;
extern int g_failures;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(cond)) {                                                        \
            ++g_failures;                                                     \
            printf("  FAIL %s:%d: %s\n        ", __FILE__, __LINE__, #cond);  \
            printf(__VA_ARGS__);                                              \
            printf("\n");                                                     \
        }                                                                     \
    } while (0)

// tests/data, set by cmake
#ifndef OPENRAST_TEST_DATA_DIR
#define OPENRAST_TEST_DATA_DIR "tests/data"
#endif

/**
 * @brief a color and a depth buffer of the same size
 */
struct buffers_t {
    openrast::FB2 *fb;
    openrast::DB *db;

    buffers_t(const uint32_t w, const uint32_t h) : fb(openrast::create_FB2(w, h)), db(openrast::create_DB(w, h)) {}
    ~buffers_t() {
        openrast::destroy_FB2(fb);
        openrast::destroy_DB(db);
    }
    buffers_t(const buffers_t &) = delete;
    buffers_t &operator=(const buffers_t &) = delete;

    void clear() {
        openrast::clear_buf_FB2(fb, 0);
        openrast::clear_DB(db, INFINITY);
    }

    openrast::simd::pixel_rect_t rect() const {
        return {0, 0, static_cast<int32_t>(fb->width) - 1, static_cast<int32_t>(fb->height) - 1};
    }
};

/**
 * @brief parses obj text as if it came from a file
 */
inline bool load_obj_text(const char *text, obj_model *model) {
    FILE *file = fmemopen(const_cast<char *>(text), std::strlen(text), "r");
    const bool ok = obj_parse_file(file, model);
    fclose(file);
    return ok;
}

void run_image_tests();
void run_texture_tests();
void run_sampler_tests();
void run_lighting_tests();
void run_shadow_filter_tests();
void run_normal_map_tests();
void run_obj_tests();
void run_gltf_tests();
void run_environment_tests();
void run_pbr_tests();
void run_background_tests();
void run_glow_tests();
void run_culling_tests();
void run_soft_shadow_tests();
void run_bounced_light_tests();
void run_sky_tests();
void run_blended_tests();
void run_unlit_tests();
void run_material_tests();
void run_thread_pool_tests();
void run_visible_first_tests();
void run_tile_share_tests();
