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
#include "soft_shadows.hpp"
#include "../rasterizer/colors.h"
#include <cstdint>
#include <memory>

namespace openrast {

struct animation_t;
struct pose_t;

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
 * @return false if name isn't one of "nearest", "bilinear", "trilinear", "anisotropic"
 */
bool texture_filter_parse(const char *name, texture_filter_t *filter);

/**
 * @brief which triangles get left out because of the side they show
 */
enum culling_t : uint8_t {
    // those you can't see anyway: the backs of closed surfaces (mesh_t::closed), as long as the camera is outside of them,
    // and those you aren't meant to see: the backs of one-sided materials (material_t::one_sided)
    CULLING_AUTO,
    CULLING_OFF, // none
    CULLING_ON,  // all that show their back. a model that isn't closed gets holes
    CULLING_COUNT
};

const char *culling_name(culling_t culling);

/**
 * @return false if name isn't one of "auto", "off", "on"
 */
bool culling_parse(const char *name, culling_t *culling);

/**
 * @brief which triangles of a mesh get drawn
 */
enum mesh_parts_t : uint8_t {
    PARTS_ALL,     // first the solid ones, then those something can be seen through (mesh_t::blended_triangles)
    PARTS_SOLID,   // only the solid ones
    PARTS_BLENDED, // only the others. everything that can be seen through them has to be there already
    PARTS_COUNT
};

struct render_settings_t {
    shade_mode_t shade = SHADE_SMOOTH;
    culling_t culling = CULLING_AUTO;
    // glass, smoke and the like can only be mixed with what is behind it once that has been drawn. with a single mesh and no
    // background PARTS_ALL takes care of it. else draw PARTS_SOLID of all meshes, then the background, then PARTS_BLENDED of all
    // meshes, from the farthest to the nearest. the triangles of a mesh can come in any order, every pixel sorts them
    mesh_parts_t parts = PARTS_ALL;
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
    // pbr shading and the ground of render_background(): the light from all around gets blocked where these say so, once they
    // are ready. null = no soft shadows. read, not copied, like shadows
    const soft_shadows_t *soft_shadows = nullptr;

    // pbr shading: the light from all around and what polished surfaces mirror. null = environment_studio(). it is
    // read, not copied, like shadows
    const environment_t *environment = nullptr;
    float environment_brightness = 1.0f;
    float environment_turn = 0.0f; // turns the environment around the y axis, in radians, counterclockwise seen from above
    float exposure = 1.0f; // pbr shading: all light times this, like the exposure of a camera
    // pbr shading and render_background(): how much of the light that is too bright for the screen render_glow() spreads around
    // it, from 0 to 1. above 0 the pixels say how bright they are until then: the A of those that are too bright isn't 255
    float glow = 0.0f;
};

/**
 * @brief the level ground a panorama shows below the horizon, for renderer_t::render_background(). it goes on forever and
 *        can only be seen from above
 */
struct ground_t {
    float height = 0.0f; // its y in world space
    // how far above it the panorama was taken, in world units: then the ground stays under the origin of the world when the
    // camera moves. 0: everything in the panorama is too far away to get closer to
    float eye = 0.0f;
    // how much of its light is missing in a shadow, per channel. 0: there are no shadows on it, 1: they are black. below 0:
    // as much as render_settings_t says for SHADE_PBR, the share of the light with the shadow in all the light from
    // lighting and environment on level ground
    vec3f_t shadow = {-1.0f, -1.0f, -1.0f};
    // only for renderer_t::render_plain_background(): the shadows fade away toward the borders of the picture, on this share of its
    // shorter side. without that the page around the picture is a bit brighter than its borders where shadows reach them
    float fade = 0.0f;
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
     * @param model_matrix turns, moves and scales the mesh, by the same factor in every direction. it can mirror it too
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
     * @brief draws a panorama behind the meshes: into every pixel of fb no mesh covers, where db is still infinity
     * @param panorama what environment_from_panorama() makes the light of SHADE_PBR from, but it can be behind meshes with
     *        any shading
     * @param settings environment_turn, environment_brightness and exposure count for the panorama too, it gets the tone
     *        mapping of SHADE_PBR. the lights that have a disc can be seen
     * @param ground null = none. a model that stands on it throws the shadows of settings->shadows onto it, and those of
     *        settings->soft_shadows when they were made for ground at that height
     * @note call it after the last render_mesh() of a frame, then the pixels behind the meshes cost nothing. only what is
     *       see-through comes after it (PARTS_BLENDED). after draws with msaa it fills the samples no mesh covers and resolves
     *       them, so the edges stay smooth
     */
    void render_background(openrast::FB2 *fb, const openrast::DB *db, const hdr_image_t *panorama, const camera_t *camera,
                           const render_settings_t *settings, const ground_t *ground = nullptr);

    /**
     * @brief the same with a single color, for a picture on a page that has it: all that can be seen of the ground are the shadows on
     *        it and the light of the surfaces around there
     * @param color as the screen shows it, packed ARGB, its A doesn't count. everything without a shadow gets exactly that, whatever
     *        the lights are
     * @param ground null = none, but then it is quicker to clear with the color
     * @note picture_with_alpha() makes a picture that suits all pages out of two or three
     */
    void render_plain_background(openrast::FB2 *fb, const openrast::DB *db, color_t color, const camera_t *camera, const render_settings_t *settings,
                                 const ground_t *ground);

    /**
     * @brief makes everything that is too bright for the screen shine onto the pixels around it, like it does in a camera or an
     *        eye: things that glow, the sun and what mirrors it
     * @param settings the ones of the draws into fb. the glow of the last one counts, 0 = nothing happens
     * @note call it last, after render_background(). it costs little when nothing is that bright. a clear color needs an A
     *       of 255
     */
    void render_glow(openrast::FB2 *fb, const render_settings_t *settings);

    /**
     * @brief draws the depth of mesh as the light of map sees it into map, so it casts shadows
     * @note aim the map with shadow_map_aim() first, the first call after that clears it. every mesh that casts
     *       shadows goes in with one call, then render_mesh() with render_settings_t::shadows set to map
     */
    void render_shadow_map(shadow_map_t *map, const mesh_t *mesh, const mat4f_t *model_matrix);

    /**
     * @brief puts a mesh that can move into a pose, before it gets drawn
     * @param mesh the one that was built with animation. its positions, normals, tangents and face normals change, and the order of the
     *        corners of what gets mirrored. shadow maps and soft shadows have to be made again
     * @note the result is bit for bit the same for any number of threads
     */
    void pose_mesh(const animation_t &animation, const pose_t &pose, mesh_t *mesh);

    /**
     * @brief goes on with the soft shadows of some meshes
     * @param most how much to do at most, for a window that spreads the work over several pictures: looking at the meshes from
     *        one of the directions counts 1, and so does everything else that takes about as long. the result is bit for bit
     *        the same however the work is split up, and for any number of threads
     * @return true when there is nothing left to do: soft is ready then, if soft_shadows_aim() returned true for it
     */
    bool render_soft_shadows(soft_shadows_t *soft, uint32_t most = UINT32_MAX);

private:
    struct state_t;
    std::unique_ptr<state_t> state_;
};

} // namespace openrast
