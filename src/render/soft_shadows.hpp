#pragma once

/**
 * @file
 * @brief soft shadows: how much of the light from all around gets to the places on the meshes and to the ground under them,
 *        and the light that the surfaces there give each other instead
 */

#include "../rasterizer/math/mat4.h"
#include "../rasterizer/vector/vec.h"
#include "environment.hpp"
#include "lighting.hpp"
#include "mesh.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace openrast {

struct render_settings_t;

constexpr uint32_t SOFT_SHADOWS_DIRECTIONS = 128; // what soft_shadows_aim() takes when it isn't told otherwise
constexpr uint32_t SOFT_SHADOWS_QUICK_DIRECTIONS = 32; // and what is enough for SOFT_SHADOWS_QUICK
constexpr uint32_t SOFT_SHADOWS_MIN_DIRECTIONS = 16;
constexpr uint32_t SOFT_SHADOWS_MAX_DIRECTIONS = 4096;
constexpr uint32_t SOFT_SHADOWS_BOUNCES = 4;
constexpr uint32_t SOFT_SHADOWS_MAX_BOUNCES = 64;

/**
 * @brief how much time soft shadows are worth
 */
enum soft_shadows_quality_t : uint8_t {
    SOFT_SHADOWS_FINE,  // for what stands still for a while
    // for models that move: some milliseconds for every frame. the grid and the squares of the ground are coarser, and how much
    // light surfaces give each other is only a guess, see soft_shadows_aim()
    SOFT_SHADOWS_QUICK,
};

/**
 * @brief a mesh and where it stands
 */
struct placed_mesh_t {
    const mesh_t *mesh;
    mat4f_t model_matrix;
};

/**
 * @brief a square of the ground with the light that reaches it
 */
struct soft_square_t {
    float x = 0.0f, z = 0.0f; // world space, the first value
    float step = 0.0f;        // world units from value to value
    uint32_t size = 0;        // values per side
};

constexpr int SOFT_SQUARES = 2; // a fine one around the meshes and a wide one
constexpr uint32_t SOFT_GROUND_BOUNCED_SIZE = 128; // values per side of soft_shadows_t::ground_bounced

namespace render_detail {
struct soft_shadows_work_t; // what is only needed until they are done
}
struct soft_shadows_work_deleter_t {
    void operator()(render_detail::soft_shadows_work_t *work) const;
};

/**
 * @brief the soft shadows some meshes cast in the light of an environment: in their corners, below them, on the side the
 *        light doesn't come from, and on the ground they stand on
 * @note soft_shadows_aim() puts it around the meshes, renderer_t::render_soft_shadows() looks at them from all the
 *       directions light comes from, render_settings_t::soft_shadows hands it to render_mesh() (with SHADE_PBR) and
 *       render_background(). it only has to be done again when a mesh or the light around it moves, not for the camera
 * @note the light is known at the points of a grid, 64 along the longest side of the box around the meshes (40 for quick ones),
 *       and on two squares of the ground. so what is much smaller than that box has no soft shadows of its own
 */
struct soft_shadows_t {
    bool ready = false; // everything is done, before that it counts as if there were no soft shadows

    // what surfaces look up. a point has 8 numbers b: a surface with the normal n gets b[0] + dot((b[1], b[2], b[3]), n) of the
    // light it would get without shadows, weighted by how much light comes from where. the other 4 are the same as if it came
    // evenly from everywhere. it can be a bit below 0 or above 1
    vec3f_t low = {};       // world space, the first point
    float step = 0.0f;      // world units from point to point
    uint32_t size[3] = {};  // points along x, y and z, x goes first
    std::vector<float> points;
    // the light that surfaces get from other surfaces, with nothing taken from it: light from all around like
    // environment_t::irradiance. empty = none, else a point has 12 numbers b: a surface with the normal n gets
    // max(b[0] + dot((b[1], b[2], b[3]), n), 0) of the red light, the next 4 are for green, then those for blue
    std::vector<float> bounced;

    // what the ground looks up: one square after the other, row by row (x goes first), 65535 is all the light
    float ground = -INFINITY; // its y in world space, -INFINITY = there is none
    soft_square_t squares[SOFT_SQUARES];
    std::vector<uint16_t> ground_light;
    // the light it gets from the surfaces, like bounced: red, green, blue and an unused number for each of
    // SOFT_GROUND_BOUNCED_SIZE * SOFT_GROUND_BOUNCED_SIZE places, row by row. empty = none. below the grid they are a step
    // apart, further away they get farther and farther apart, and those at the border are infinitely far away
    std::vector<float> ground_bounced;

    std::unique_ptr<render_detail::soft_shadows_work_t, soft_shadows_work_deleter_t> work; // null = there is nothing to do
};

constexpr size_t SOFT_POINT_NUMBERS = 8, SOFT_BOUNCED_NUMBERS = 12;

/**
 * @brief puts soft around the meshes and picks the directions to look at them from: more where more light comes from
 * @param meshes everything that casts soft shadows. they are read until renderer_t::render_soft_shadows() is done, so they
 *        have to stay as they are until then
 * @param ground the height (y, world space) of level ground the meshes stand on. it gets their shadows and their light, and
 *        gives less or more light back there. -INFINITY = there is none. a floor at that height finds both there, whether it
 *        is one of the meshes, a part of them or only gets drawn
 * @param settings its environment and environment_turn say where the light comes from. where the light with the shadow map
 *        doesn't reach the ground, the ground gives less light back too: the map has to be drawn already for that. sides of
 *        triangles that its culling leaves out don't get any light of their own
 * @param directions from SOFT_SHADOWS_MIN_DIRECTIONS to SOFT_SHADOWS_MAX_DIRECTIONS. the time grows with them, half as many
 *        as usual still look good
 * @param bounces how often light goes on from one surface to the next, up to SOFT_SHADOWS_MAX_BOUNCES. 0 = never, what is in
 *        the way is black then
 * @param quality with SOFT_SHADOWS_QUICK surfaces that are in the way all give back the same light, as much as they do on
 *        average. so it gets as bright in a fold as it should, but a red wall doesn't make the white one next to it reddish
 * @return false when the meshes have no triangles or no place, there are no soft shadows then
 */
bool soft_shadows_aim(soft_shadows_t *soft, const placed_mesh_t *meshes, size_t mesh_count, float ground, const render_settings_t &settings,
                      uint32_t directions = SOFT_SHADOWS_DIRECTIONS, uint32_t bounces = SOFT_SHADOWS_BOUNCES, soft_shadows_quality_t quality = SOFT_SHADOWS_FINE);

} // namespace openrast
