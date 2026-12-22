#pragma once

/**
 * @file
 * @brief renderer_t, which draws a mesh into a framebuffer, and its settings
 */

#include "../rasterizer/Framebuffer/Framebuffer.hpp"
#include "camera.hpp"
#include "environment.hpp"
#include "lighting.hpp"
#include "mesh.hpp"
#include "shadow_map.hpp"
#include "../rasterizer/colors.h"
#include <cstdint>
#include <memory>

namespace openrast {

enum shade_mode_t : uint8_t {
    SHADE_FLAT,    // one color per triangle
    SHADE_SMOOTH,  // per pixel lighting with interpolated normals
    SHADE_NORMALS, // view space normals as colors
    SHADE_PBR,     // physically based: metal, plastic, rough and polished surfaces (mesh_t::surfaces) in the light of
                   // an environment and of the lights
    SHADE_MODE_COUNT
};

const char *shade_mode_name(shade_mode_t mode);

/**
 * @return false if name isn't one of "flat", "smooth", "normals", "pbr"
 */
bool shade_mode_parse(const char *name, shade_mode_t *mode);

const char *texture_filter_name(texture_filter_t filter);

/**
 * @return false if name isn't one of "nearest", "bilinear", "trilinear"
 */
bool texture_filter_parse(const char *name, texture_filter_t *filter);

struct render_settings_t {
    shade_mode_t shade = SHADE_SMOOTH;
    bool cull_backfaces = false; // only correct for closed models, open ones get holes where you see their back
    texture_filter_t filter = FILTER_TRILINEAR;
    // smooth and pbr shading: the normal maps of the materials (mesh_t::tangents) bump the surface. false draws it as
    // if there were none
    bool normal_maps = true;
    // samples per pixel: 1, or 4 for 4x msaa (smooth edges, shaded once per pixel), anything else counts as 1
    uint8_t msaa = 1;
    // every shading but normals, the default is one light that moves with the camera. in pbr shading the lights come on
    // top of the environment, which often lights a model better alone: lighting_preset(LIGHTING_NONE) turns them off. the
    // diffuse color of a light is linear there, its specular color doesn't matter (the surfaces say how they mirror it),
    // and there is no ambient light
    lighting_t lighting;
    // every shading but normals: the light of lighting this map was aimed with gets blocked where the map says so.
    // null = no shadows. the map is read, not copied, it has to stay as it is during render_mesh()
    const shadow_map_t *shadows = nullptr;

    // pbr shading: the light from all around and what polished surfaces mirror. null = environment_studio(). it is
    // read, not copied, like shadows
    const environment_t *environment = nullptr;
    float environment_brightness = 1.0f;
    float exposure = 1.0f; // pbr shading: all light times this, like the exposure of a camera
};

/**
 * @brief draws meshes, owns the worker threads and the buffers it reuses from frame to frame
 * @note with more than one thread the screen gets split into tiles: every thread first sorts a range of the
 *       triangles into the tiles they touch, then draws whole tiles. the image is bit for bit the same as
 *       with one thread, every pixel still sees the triangles in mesh order
 */
class renderer_t {
public:
    /**
     * @param threads 0 = one per physical core, see thread_pool_t::physical_cores()
     */
    explicit renderer_t(unsigned threads = 1);
    ~renderer_t();

    renderer_t(const renderer_t &) = delete;
    renderer_t &operator=(const renderer_t &) = delete;

    unsigned threads() const;

    /**
     * @brief transforms, clips, lights and rasterizes every triangle of mesh
     * @param db same size as fb, gets depth tested against
     * @param clear_color when set fb gets cleared to it and db to infinity first, faster than clearing them
     *        yourself because every thread clears its own tiles. without it they keep what they have
     * @note with settings->msaa = 4 the triangles go into 4 color and depth samples per pixel that the renderer
     *       keeps (32 bytes per pixel), fb then gets the average color and db the closest depth of the samples,
     *       in the tiles this call drew into (or cleared). a call without clear_color draws on top of the samples the last
     *       msaa call into the same fb and db left, so the edges between several meshes stay smooth too (after a
     *       call without msaa or into other buffers the samples start from fb and db instead). the renderer can't
     *       see what you draw into fb yourself, do that after the last render_mesh() of a frame
     */
    void render_mesh(openrast::FB2 *fb, openrast::DB *db, const mesh_t *mesh, const mat4f_t *model_matrix,
                     const camera_t *camera, const render_settings_t *settings, const color_t *clear_color);

    /**
     * @brief draws the depth of mesh as the light of map sees it into map, so it casts shadows
     * @note aim the map with shadow_map_aim() first, the first call after that clears it. every mesh that casts
     *       shadows goes in with one call, then render_mesh() with render_settings_t::shadows set to map
     */
    void render_shadow_map(shadow_map_t *map, const mesh_t *mesh, const mat4f_t *model_matrix);

private:
    struct state_t;
    std::unique_ptr<state_t> state_;
};

} // namespace openrast
