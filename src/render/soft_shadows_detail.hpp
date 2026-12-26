#pragma once

/**
 * @file
 * @brief the steps from aimed to finished soft shadows, for renderer_t::render_soft_shadows(). not part of the library's
 *        interface
 */

#include "../rasterizer/math/mat4.h"
#include "environment.hpp"
#include "lighting.hpp"
#include "renderer_detail.hpp"
#include "soft_shadows.hpp"
#include "soft_shadows_sample.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace openrast::render_detail {

// besides their normal the places try 4 tilted by this angle, to know what light a bump there gets
constexpr float SOFT_TILT_COS = 0.76604444f, SOFT_TILT_SIN = 0.64278761f; // 40 degrees
constexpr size_t SOFT_NORMALS = 5;
constexpr size_t SOFT_PLACE_FLOATS = 9 * 8; // a group of soft_shadows_work_t::places
constexpr size_t SOFT_GROUPS = 3;           // so many places a point can have, see soft_shadows_work_t::places

constexpr size_t SOFT_PARTS = 3; // so many parts of the triangles take about as long as a direction, see soft_go_on()

constexpr uint32_t SOFT_NOTHING = UINT32_MAX;
constexpr uint8_t SOFT_OUTSIDE = UINT8_MAX; // see soft_shadows_work_t::marks

inline vec3f_t scaled(const vec3f_t v, const float s) {
    return {v.x * s, v.y * s, v.z * s};
}

inline vec3f_t place_of(const mat4f_t &m, const vec3f_t p) {
    const vec4f_t q = mat4f_mul_vec4f(&m, {p.x, p.y, p.z, 1.0f});
    return {q.x, q.y, q.z};
}

inline vec3f_t direction_of(const mat4f_t &m, const vec3f_t d) {
    const vec4f_t q = mat4f_mul_vec4f(&m, {d.x, d.y, d.z, 0.0f});
    return {q.x, q.y, q.z};
}

/**
 * @brief two directions along a surface, at right angles to each other and to its normal (Duff et al., "Building an
 *        Orthonormal Basis, Revisited")
 */
struct soft_along_t {
    vec3f_t first, second;
};
inline soft_along_t soft_along(const vec3f_t n) {
    const float sign = std::copysign(1.0f, n.z), a = -1.0f / (sign + n.z), b = n.x * n.y * a;
    return {{1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x}, {b, sign + n.y * n.y * a, -n.y}};
}

/**
 * @brief a number for every normal, start + dot(slope, normal), from what it is for the 5 normals of a place
 * @param v right for the normal of the place, and as good as it gets for the 4 tilted ones
 * @param least, most of what it changes from the normal of the place to its opposite
 */
struct soft_fit_t {
    float start;
    vec3f_t slope;
};
inline soft_fit_t soft_fit(const vec3f_t normal, const float *v, const float least, const float most) {
    const soft_along_t along = soft_along(normal);
    const float middle = v[0], around = 0.25f * (v[1] + v[2] + v[3] + v[4]);
    const float towards = std::clamp((middle - around) / (1.0f - SOFT_TILT_COS), least, most);
    const float s1 = (v[1] - v[2]) / (2.0f * SOFT_TILT_SIN), s2 = (v[3] - v[4]) / (2.0f * SOFT_TILT_SIN);
    const vec3f_t slope = vec3f_add(scaled(normal, towards), vec3f_add(scaled(along.first, s1), scaled(along.second, s2)));
    return {middle - vec3f_dot(slope, normal), slope};
}

/**
 * @brief a number for every normal from what it is for the normals of several places
 * @param fits those of the places, each of them right for its own normal
 * @param weights how much each of them counts for the other normals
 * @param count up to SOFT_GROUPS
 */
inline soft_fit_t soft_join(const soft_fit_t *fits, const vec3f_t *normals, const float *weights, const size_t count) {
    const auto value = [&](const size_t i) { return fits[i].start + vec3f_dot(fits[i].slope, normals[i]); };
    vec3f_t slope = {0.0f, 0.0f, 0.0f};
    float all = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        slope = vec3f_add(slope, scaled(fits[i].slope, weights[i]));
        all += weights[i];
    }
    slope = scaled(slope, 1.0f / all);
    // from normal to normal it changes by as much as it has to: along everything that is new in the way from the first one to the next
    vec3f_t ways[SOFT_GROUPS];
    for (size_t i = 1; i < count; ++i) {
        const vec3f_t way = vec3f_sub(normals[i], normals[0]);
        ways[i] = way;
        for (size_t k = 1; k < i; ++k) ways[i] = vec3f_sub(ways[i], scaled(ways[k], vec3f_dot(way, ways[k]) / vec3f_dot(ways[k], ways[k])));
        slope = vec3f_add(slope, scaled(ways[i], (value(i) - value(0) - vec3f_dot(slope, way)) / vec3f_dot(ways[i], ways[i])));
    }
    return {value(0) - vec3f_dot(slope, normals[0]), slope};
}

/**
 * @brief how the light from one direction sees the box around the meshes
 */
struct soft_view_t {
    int size;                // texels per side of the depth map
    mat4f_t view_projection; // world space -> clip space, orthographic
    mat4f_t world_to_texel;  // world space -> texel x and y, and depth from -1 (closest to the light) to 1
    float spread;            // how many texels the radius of the cone grows by per unit of depth
    float bias;              // depth, what is closer behind a surface counts as lit
    float texel, deep;       // how much a texel and a depth of 1 are in world space
    float reach_x, reach_y;  // the box goes this many texels to every side from the middle of the map
};

/**
 * @brief a direction light comes from. it stands for a part of the sphere
 */
struct soft_direction_t {
    vec3f_t direction; // world space, unit, towards the light
    float light;       // how much light comes from there
    float size;        // how much of the sphere it is, all of them together are 1
    float radius;      // of the cone in which things are in its way, in radians
};

/**
 * @brief what a thread needs to look at the meshes from one direction after the other
 */
struct soft_looker_t {
    std::vector<float> depth;  // what the light sees, soft_view_t::size squared, infinity where nothing is
    std::vector<float> shadow; // on the ground, see soft_shade_ground()
    render_scratch_t scratch;  // for meshes with cutouts
};

/**
 * @brief some of the triangles of a mesh, as many as a thread takes at a time
 */
struct soft_part_t {
    size_t mesh; // its number
    size_t first, last; // last is the first one that doesn't belong to it
};

/**
 * @brief which of the 6 directions along the axes a normal is closest to
 */
inline uint32_t soft_facing(const vec3f_t n) {
    const float x = std::fabs(n.x), y = std::fabs(n.y), z = std::fabs(n.z);
    if (x >= y && x >= z) return n.x < 0.0f;
    if (y >= z) return 2 + (n.y < 0.0f);
    return 4 + (n.z < 0.0f);
}

/**
 * @brief what was found for a point or a cell of the grid so far, of the surfaces that face to about the same side
 */
template <typename T>
struct soft_found_t {
    uint32_t number; // of the point or cell
    uint32_t facing; // see soft_facing()
    uint32_t next;   // the next one for the same point or cell, SOFT_NOTHING = none
    T sums;
};

/**
 * @return where in found the surfaces are that face to a side. their sums are 0 at first
 * @param first for every point or cell where the first of what was found for it is, SOFT_NOTHING = nowhere yet
 */
template <typename T>
uint32_t soft_find(std::vector<uint32_t> *first, std::vector<soft_found_t<T>> *found, const uint32_t number, const uint32_t facing) {
    uint32_t &begin = (*first)[number];
    for (uint32_t i = begin; i != SOFT_NOTHING; i = (*found)[i].next) {
        if ((*found)[i].facing == facing) return i;
    }
    found->push_back({number, facing, begin, {}});
    begin = static_cast<uint32_t>(found->size() - 1);
    return begin;
}

/**
 * @return the sums of soft_find()
 */
template <typename T>
T &soft_sums(std::vector<uint32_t> *first, std::vector<soft_found_t<T>> *found, const uint32_t number, const uint32_t facing) {
    return (*found)[soft_find(first, found, number, facing)].sums;
}

/**
 * @brief surfaces that look up a point of the grid: sums, weighted by their area and by how much the point counts for them
 */
struct soft_users_t {
    float weight = 0.0f;
    vec3f_t normal = {};
    vec3f_t flat = {};  // like normal, but of the triangles as they are, not as smooth as they look
    vec3f_t place = {}; // where they look it up, in points of the grid from the first one
    float backs = 0.0f; // how much of the weight is that of the backs of open surfaces

    void add(const soft_users_t &other) {
        weight += other.weight;
        normal = vec3f_add(normal, other.normal);
        flat = vec3f_add(flat, other.flat);
        place = vec3f_add(place, other.place);
        backs += other.backs;
    }

    void scale(const float factor) { *this = {weight * factor, scaled(normal, factor), scaled(flat, factor), scaled(place, factor), backs * factor}; }
};

/**
 * @brief the surfaces in a cell of the grid that face to about the same side, as sums weighted by the area
 */
struct soft_surfaces_t {
    float area = 0.0f;     // in squares of the grid
    vec3f_t place = {};    // points of the grid from the first one
    vec3f_t normal = {};   // world space, of the front
    vec3f_t flat = {};     // the same of the triangles as they are, not as smooth as they look
    vec3f_t color = {};    // linear, how much of the light they give back
    vec3f_t light[2] = {}; // what the front and the back give off by themselves, and what they give back of the directional lights
    // the box around them, in points of the grid from the first one: this isn't a sum
    vec3f_t low = {INFINITY, INFINITY, INFINITY}, high = {-INFINITY, -INFINITY, -INFINITY};

    void add(const soft_surfaces_t &other) {
        area += other.area;
        place = vec3f_add(place, other.place);
        normal = vec3f_add(normal, other.normal);
        flat = vec3f_add(flat, other.flat);
        color = vec3f_add(color, other.color);
        for (size_t i = 0; i < 2; ++i) light[i] = vec3f_add(light[i], other.light[i]);
        low = {std::min(low.x, other.low.x), std::min(low.y, other.low.y), std::min(low.z, other.low.z)};
        high = {std::max(high.x, other.high.x), std::max(high.y, other.high.y), std::max(high.z, other.high.z)};
    }
};

/**
 * @brief one side of the surfaces in a cell that face to about the same side
 */
struct soft_side_t {
    float area;     // in squares of the grid
    vec3f_t place;  // their middle, in points of the grid from the first one
    vec3f_t normal; // world space, unit
    vec3f_t color;  // linear, how much of the light they give back
    vec3f_t light;  // what they give off by themselves and what they give back of the directional lights
    float counts;   // how much a ray counts that sees them, 1 for fronts. who sees the backs of surfaces mostly lies in something
};

/**
 * @brief where on their plane the surfaces in a cell are. thin things end in the middle of a cell
 */
struct alignas(16) soft_extent_t {
    // x, y and z in points of the grid from the first one. then 0 and how much of the plane they cover in there, up to 1
    float low[4], high[4];
};

/**
 * @brief a directional light, for the surfaces
 */
struct soft_light_t {
    vec3f_t direction; // world space, unit, towards it
    vec3f_t color;
    bool shadowed;     // see soft_shadows_work_t::sun_view
};

/**
 * @brief a direction rays from the places go in, with the cells they come through, one after the other. they start at a point
 *        of the grid, so that is the same for all of them
 */
struct soft_ray_t {
    static constexpr size_t STEPS = 3 * 65 + 1; // after so many every ray has left the grid
    vec3f_t direction;
    int32_t cells[STEPS]; // the number of the cell, from that of the one that begins at the point
    float enter[STEPS + 1]; // how far the ray has come there, in steps of the grid
};

/**
 * @brief a piece of a triangle, smaller than a step of the grid
 */
struct soft_piece_t {
    size_t mesh;      // its number
    size_t triangle;
    float share;      // how much of the triangle it is
    float weights[3]; // of the corners in its middle
    vec3f_t place;    // the middle, in points of the grid from the first one
    vec3f_t normal;   // world space, unit
    vec3f_t flat;     // that of the triangle itself, unit
    float area;       // in squares of the grid
};

/**
 * @brief what there is to do, one after the other
 */
enum soft_stage_t : uint8_t {
    SOFT_PLACES,     // finding the points of the grid that surfaces look up
    SOFT_DIRECTIONS, // looking at the meshes from where the light comes from
    SOFT_SIDES,      // adding up the surfaces in the cells
    SOFT_HITS,       // finding out what the places see of them
    SOFT_BOUNCES,    // light that goes on from there
    SOFT_DONE,
};

/**
 * @brief what is only needed until everything is done
 */
struct soft_shadows_work_t {
    soft_stage_t stage = SOFT_PLACES;
    size_t done = 0; // how many of the parts, directions or places of the stage
    soft_shadows_quality_t quality = SOFT_SHADOWS_FINE;
    int map_size = 0; // texels per side of the depth map that every direction draws, a power of 2 up to 256

    std::vector<placed_mesh_t> meshes;
    // per mesh its indexes, without the triangles that are a part of the ground: their corners are all the same. empty = every
    // triangle counts
    std::vector<std::vector<uint32_t>> indexes;
    culling_t culling = CULLING_AUTO;         // nobody looks up what the sides of triangles that aren't drawn would get
    std::vector<soft_part_t> parts;           // all triangles of the meshes. it doesn't depend on the number of threads how they are cut
    vec3f_t center = {}, half = {};           // the box around the meshes
    std::vector<soft_direction_t> directions; // with a ground those from above come first
    size_t from_above = 0;                    // how many

    // a place for every point of the grid that surfaces look up, or up to SOFT_GROUPS one after the other when they face to
    // different sides. in groups of 8: x, y, z (world space), the normal of the surfaces and soft_users_t::flat, 8 of each
    std::vector<float> places;
    std::vector<float> place_weights;           // how much each of them gets looked up
    std::vector<float> place_backs;             // how much of that is by backs of open surfaces, 0 to 1
    std::vector<uint32_t> place_points;         // which points they are, SOFT_NOTHING = that place doesn't count
    std::vector<std::vector<uint32_t>> numbers; // every thread has a list of the points or cells it found: where they are in it
    std::vector<uint32_t> first_users;          // see soft_find(), of all points
    std::vector<std::vector<soft_found_t<soft_users_t>>> users; // those of a layer of points after the other, along z

    std::vector<soft_looker_t> lookers; // of the threads
    // the light that doesn't get there so far: kinds times 5 (SOFT_NORMALS) times 8 numbers per group, then those of
    // soft_shade_ground(). every thread has its own, all of them together are what counts
    std::vector<std::vector<int32_t>> blocked;
    // weighted by the light, then as if it came evenly from everywhere. for soft_guess_bounces() a third time: evenly, but without
    // what is missing because the ground gives back less
    size_t kinds = 2;
    std::vector<uint16_t> sun; // like soft_shadows_t::ground_light, for the light with the shadow map. empty = no such light
    float sun_share = 0.0f;    // of the light on level ground
    float around_share = 1.0f;

    // for the light that bounces between the surfaces. the settings can be gone by the time it is needed, so these are copies
    uint32_t bounces = 0;           // still to do
    environment_t environment;      // only its irradiance
    float brightness = 1.0f, turn = 0.0f;
    std::vector<soft_light_t> lights; // without those that follow the camera
    soft_view_t sun_view = {};      // from the light with the shadow map
    std::vector<float> sun_depth;   // and what it sees, like soft_looker_t::depth
    std::vector<float> shares;      // how much of the light from everywhere is blocked, 5 times 8 numbers per group of places
    vec3f_t ground_color = {};      // how much of its light the ground gives back
    bool guess = false;             // it isn't followed, see soft_guess_bounces()
    size_t sample_step = 1;         // for that one of so many pieces of the surfaces is a sample
    std::vector<soft_piece_t> samples; // their normals are on the side that gets drawn
    std::vector<uint16_t> ground_open; // like soft_shadows_t::ground_light, but as if the light came evenly from everywhere

    // the cells between the points, and one more on every side of the grid: x goes first
    std::vector<uint32_t> first_found; // see soft_find()
    std::vector<soft_found_t<soft_surfaces_t>> found;
    std::vector<uint8_t> marks;     // how many planes stand for the surfaces in it, SOFT_OUTSIDE = it is outside of the grid
    std::vector<uint8_t> free_ways; // how far rays from the ground can go without meeting any, see soft_free_ways()
    std::vector<uint32_t> cells;    // the first of them
    std::vector<float> planes;      // one cell after the other. 4 numbers for each: its normal, and how far along it the plane lies
    std::vector<soft_extent_t> extents;
    std::vector<uint32_t> plane_sides; // twice the number of the side in front of it, and 1 more when the next one is behind it
    std::vector<soft_side_t> sides;

    std::vector<soft_ray_t> rays;      // one set after the other
    std::vector<float> ray_directions; // all x, all y and all z for each set of them
    std::vector<float> ray_lots;       // see soft_lot()
    std::vector<float> counts;         // soft_side_t::counts of all sides, and more for what else rays hit
    std::unique_ptr<uint32_t[]> hits;  // per place what its rays hit, an index into sides, or their number and more for nothing
    std::vector<float> weights;        // and 8 numbers per place: how much they hit, seen from each of the 5 normals, and 1 / distance of it
    // the same for the places of soft_shadows_t::ground_bounced. they have 4 numbers each: what the sum of the light that its
    // rays bring gets multiplied with, how much it counts for its neighbors, the sum of 1 / distance of what the rays hit, and
    // how many of them hit something
    std::vector<float> ground_rays[2]; // see make_ground_rays(): of the places below the grid, and of those around it
    std::unique_ptr<uint32_t[]> ground_hits;  // only the sides, after the last one comes the number of nothing
    std::unique_ptr<float[]> ground_nearness; // 1 / distance of each of them
    std::vector<float> ground_weights;
    std::vector<float> given; // the light the sides gave back in the last bounce, 4 numbers for each
    vec3f_t change = {};      // how much more than in the one before that
};

/**
 * @brief how many cells soft_shadows_work_t::cells has, with those around the grid
 */
struct soft_cells_t {
    uint32_t row, layer, count; // how much further the next one along y and z is, and all of them

    explicit soft_cells_t(const soft_shadows_t &soft) : row(soft.size[0] + 1), layer(row * (soft.size[1] + 1)), count(layer * (soft.size[2] + 1)) {}

    /**
     * @return the number of the cell that begins at a point
     */
    uint32_t at(const uint32_t x, const uint32_t y, const uint32_t z) const { return (x + 1) + (y + 1) * row + (z + 1) * layer; }
};

/**
 * @brief how far a ray can go from every cell without meeting a surface: the side of the biggest cube without any that begins there,
 *        in cells, 0 when there are some in the cell itself. it needs soft_shadows_work_t::marks
 * @return soft_cells_t::count numbers for rays along x and z, then those for back along x, back along z, and back along both. all
 *         of them go up. 3 more bytes come after the last one, so that 4 of them can be loaded at once
 */
std::vector<uint8_t> soft_free_ways(const soft_shadows_t &soft, thread_pool_t *pool);

soft_view_t soft_view(const soft_shadows_work_t &work, vec3f_t direction, float radius);

/**
 * @brief the directions to look at the meshes from, closer together where more light comes from
 * @param turn of the environment
 * @param count so many, at least 2. there can be fewer when they would get closer together than the light is known
 */
std::vector<soft_direction_t> soft_pick_directions(const environment_t &environment, float turn, size_t count);

// all directions together add up to this in soft_shadows_work_t::blocked, no sum gets bigger
constexpr float SOFT_WHOLE = static_cast<float>(1 << 30);

/**
 * @brief what soft_direction_t::light and size get multiplied with for soft_shadows_work_t::blocked
 */
struct soft_whole_t {
    float light, size;
};
inline soft_whole_t soft_whole(const soft_shadows_work_t &work) {
    float light = 0.0f, size = 0.0f;
    for (const soft_direction_t &d : work.directions) {
        light += d.light;
        size += d.size;
    }
    return {SOFT_WHOLE / light, SOFT_WHOLE / size};
}

/**
 * @brief adds 8 numbers to sums. they get whole numbers, so it doesn't matter who adds what first
 */
__always_inline void soft_add(int32_t *sums, const __m256 v) {
    __m256i *at = reinterpret_cast<__m256i *>(sums);
    _mm256_storeu_si256(at, _mm256_add_epi32(_mm256_loadu_si256(at), _mm256_cvtps_epi32(v)));
}

/**
 * @brief 8 of the sums of all threads together
 * @param blocked soft_shadows_work_t::blocked
 */
inline __m256i soft_sum(const std::vector<std::vector<int32_t>> &blocked, const size_t first) {
    __m256i sum = _mm256_setzero_si256();
    for (const std::vector<int32_t> &part : blocked) {
        if (!part.empty()) sum = _mm256_add_epi32(sum, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&part[first])));
    }
    return sum;
}

/**
 * @return how many values the squares of the ground have together, 0 = there is none
 */
inline size_t soft_ground_values(const soft_shadows_t &soft) {
    size_t all = 0;
    for (const soft_square_t &square : soft.squares) all += size_t{square.size} * square.size;
    return all;
}

/**
 * @return how many numbers the places have in soft_shadows_work_t::blocked, those of the ground come after them
 */
inline size_t soft_place_sums(const soft_shadows_work_t &work) {
    return work.places.size() / SOFT_PLACE_FLOATS * work.kinds * SOFT_NORMALS * 8;
}

/**
 * @brief adds the light from a direction that doesn't get to the ground. there is none when it comes from below, or without a ground
 * @param looker after soft_look()
 * @param values soft_ground_values() of them. with soft_shadows_work_t::guess there are as many again behind them, for the same as if
 *        the light came evenly from everywhere
 */
void soft_shade_ground(const soft_shadows_t &soft, const soft_view_t &view, const soft_direction_t &direction, soft_looker_t *looker, int32_t *values);

/**
 * @brief the light on the ground when there is one, once all directions from above are added
 */
void soft_finish_ground(soft_shadows_t *soft);

/**
 * @brief the normal of the surfaces that look up a place
 */
inline vec3f_t soft_normal(const soft_shadows_work_t &work, const size_t place) {
    const float *group = &work.places[place / 8 * SOFT_PLACE_FLOATS + place % 8];
    return {group[24], group[32], group[40]};
}

/**
 * @brief calls visit(first, count) with the places of every point that is looked up
 */
template <typename Visit>
void soft_for_points(const soft_shadows_work_t &work, thread_pool_t *pool, const Visit &visit) {
    const std::vector<uint32_t> &points = work.place_points;
    constexpr size_t BLOCK = 512;
    pool->parallel_for((points.size() + BLOCK - 1) / BLOCK, [&](const size_t block, unsigned) {
        for (size_t p = block * BLOCK; p < std::min((block + 1) * BLOCK, points.size()); ++p) {
            if (points[p] == SOFT_NOTHING || (p > 0 && points[p - 1] == points[p])) continue;
            size_t count = 1;
            while (p + count < points.size() && points[p + count] == points[p]) ++count;
            visit(p, count);
        }
    });
}

/**
 * @brief the indexes of the triangles of one of the meshes that cast shadows, 3 for every triangle of the mesh
 */
inline const uint32_t *soft_indexes(const soft_shadows_work_t &work, const size_t mesh) {
    return work.indexes[mesh].empty() ? work.meshes[mesh].mesh->indexes.data() : work.indexes[mesh].data();
}

/**
 * @brief the corners of a triangle in points of the grid, and how it gets cut into pieces
 */
struct soft_triangle_t {
    vec3f_t corners[3];
    vec3f_t first, second; // the sides from the first corner to the others
    float area;            // in squares of the grid
    int cuts;              // along every side, 0 = it has no area

    soft_triangle_t(const soft_shadows_t &soft, const placed_mesh_t &m, const uint32_t *indexes) {
        const float to_points = 1.0f / soft.step;
        for (size_t i = 0; i < 3; ++i) corners[i] = scaled(vec3f_sub(place_of(m.model_matrix, m.mesh->positions[indexes[i]]), soft.low), to_points);
        first = vec3f_sub(corners[1], corners[0]);
        second = vec3f_sub(corners[2], corners[0]);
        const vec3f_t third = vec3f_sub(corners[2], corners[1]), c = vec3f_cross(first, second);
        area = 0.5f * std::sqrt(vec3f_dot(c, c));
        const float side = std::sqrt(std::max({vec3f_dot(first, first), vec3f_dot(second, second), vec3f_dot(third, third)}));
        cuts = area > 0.0f && std::isfinite(area) ? static_cast<int>(std::clamp(std::ceil(side * 1.4f), 1.0f, 1000.0f)) : 0;
    }

    size_t pieces() const { return static_cast<size_t>(cuts) * (static_cast<size_t>(cuts) + 1) / 2; }
};

/**
 * @brief cuts the triangles of a part into pieces and calls visit(const soft_piece_t &) for each of them
 */
template <typename Visit>
void soft_walk_surfaces(const soft_shadows_t &soft, const soft_part_t &part, const Visit &visit) {
    const placed_mesh_t &m = soft.work->meshes[part.mesh];
    const uint32_t *indexes = soft_indexes(*soft.work, part.mesh);
    const float front = is_mirrored(m.model_matrix) ? -1.0f : 1.0f; // in a mirror image the corners go around the other way
    soft_piece_t piece;
    piece.mesh = part.mesh;
    for (size_t t = part.first; t < part.last; ++t) {
        const soft_triangle_t triangle(soft, m, indexes + t * 3);
        if (triangle.cuts == 0) continue;
        vec3f_t n[3];
        for (size_t i = 0; i < 3; ++i) n[i] = direction_of(m.model_matrix, m.mesh->normals[indexes[t * 3 + i]]);
        const float per_cut = 1.0f / static_cast<float>(triangle.cuts);
        piece.triangle = t;
        piece.flat = scaled(vec3f_normalize(vec3f_cross(triangle.first, triangle.second)), front);
        piece.share = 1.0f / static_cast<float>(triangle.pieces());
        piece.area = triangle.area * piece.share;
        for (int a = 0; a < triangle.cuts; ++a) {
            for (int b = 0; a + b < triangle.cuts; ++b) {
                const float w1 = (static_cast<float>(a) + 1.0f / 3.0f) * per_cut, w2 = (static_cast<float>(b) + 1.0f / 3.0f) * per_cut;
                const float w0 = 1.0f - w1 - w2;
                piece.weights[0] = w0;
                piece.weights[1] = w1;
                piece.weights[2] = w2;
                piece.place = vec3f_add3(triangle.corners[0], scaled(triangle.first, w1), scaled(triangle.second, w2));
                const vec3f_t normal = vec3f_add3(scaled(n[0], w0), scaled(n[1], w1), scaled(n[2], w2));
                const float length = std::sqrt(vec3f_dot(normal, normal));
                if (!(length > 0.0f) || !std::isfinite(length)) continue;
                piece.normal = scaled(normal, 1.0f / length);
                visit(piece);
            }
        }
    }
}

/**
 * @return whether the back of its surfaces can be seen too
 */
inline bool soft_both_sides(const mesh_t &mesh) {
    return !mesh.closed || mesh.has_cutouts();
}

/**
 * @brief draws the meshes as the light from one direction sees them into looker->depth
 */
void soft_look(const soft_shadows_work_t &work, const soft_view_t &view, soft_looker_t *looker);

/**
 * @brief the points that were not found to be looked up take the average of the known ones next to them: a pixel can look a
 *        bit beyond
 * @tparam COUNT how many numbers a point has
 * @param numbers soft_shadows_t::points or bounced
 */
template <size_t COUNT, typename T>
void soft_fill_points(const soft_shadows_t &soft, std::vector<T> *numbers, thread_pool_t *pool) {
    const size_t row = soft.size[0], layer = row * soft.size[1];
    std::vector<uint8_t> known(layer * soft.size[2], 0);
    for (const uint32_t point : soft.work->place_points) {
        if (point != SOFT_NOTHING) known[point] = 1;
    }
    pool->parallel_for(soft.size[2], [&](const size_t z, unsigned) {
        for (size_t y = 0; y < soft.size[1]; ++y) {
            for (size_t x = 0; x < row; ++x) {
                const size_t i = z * layer + y * row + x;
                if (known[i]) continue;
                float sums[COUNT] = {}, neighbors = 0.0f;
                const auto add = [&](const bool there, const size_t j) {
                    if (!there || !known[j]) return;
                    for (size_t n = 0; n < COUNT; ++n) sums[n] += static_cast<float>((*numbers)[j * COUNT + n]);
                    neighbors += 1.0f;
                };
                add(x > 0, i - 1);
                add(x + 1 < row, i + 1);
                add(y > 0, i - row);
                add(y + 1 < soft.size[1], i + row);
                add(z > 0, i - layer);
                add(z + 1 < soft.size[2], i + layer);
                if (neighbors == 0.0f) continue;
                for (size_t n = 0; n < COUNT; ++n) (*numbers)[i * COUNT + n] = static_cast<T>(sums[n] / neighbors);
            }
        }
    });
}

// the stages of soft_shadows_work_t, which can be spread over several calls. each of them does some of what is left of it, sets
// the next one when it is done, and returns how much it did. that and most are counted in directions: what takes about as long
// as looking at a mesh with 100000 triangles from one of them. what comes out doesn't depend on the number of threads and calls

/**
 * @brief finds out which points of the grid the surfaces of the meshes are going to look up, and with which normals
 */
size_t soft_find_places(soft_shadows_t *soft, thread_pool_t *pool, size_t most);

/**
 * @brief looks at the meshes from the next directions and adds up the light that doesn't get to the places and to the ground
 */
size_t soft_add_directions(soft_shadows_t *soft, thread_pool_t *pool, size_t most);

/**
 * @brief finds the sides of the cells of the grid with their colors and the light they get from the directional lights
 */
size_t soft_find_sides(soft_shadows_t *soft, thread_pool_t *pool, size_t most);

/**
 * @brief finds out what the places see of the sides
 */
size_t soft_find_hits(soft_shadows_t *soft, thread_pool_t *pool, size_t most);

/**
 * @brief lets the light bounce once more: from the sides, with all the light they have so far, to the places
 */
size_t soft_bounce(soft_shadows_t *soft, thread_pool_t *pool);

/**
 * @brief guesses the light that surfaces give each other: where some are in the way of the light from all around there is what all
 *        of them give back on average instead. it needs the points of the grid and the light on the ground
 */
void soft_guess_bounces(soft_shadows_t *soft, thread_pool_t *pool);

/**
 * @brief goes on with soft, whatever stage it is in
 * @param most how much to do at most, in directions. at least one step gets done
 */
void soft_go_on(soft_shadows_t *soft, thread_pool_t *pool, size_t most);

/**
 * @brief the light on level ground from the environment, and from every light of lighting
 * @param rotation world space -> view space, for the lights that follow the camera
 */
struct level_light_t {
    vec3f_t around;
    vec3f_t lights[MAX_LIGHTS]; // black for those from below and the ones that aren't there
    vec3f_t all;                // the sum
};
level_light_t light_on_level(const environment_t &environment, float brightness, const lighting_t &lighting, const mat4f_t &rotation);

/**
 * @return whether something can be looked up in soft
 */
bool soft_shadows_ready(const soft_shadows_t &soft);

/**
 * @brief sets up looking up soft, all but the camera
 * @param turn of the environment
 */
soft_lookup_t soft_lookup(const soft_shadows_t &soft, float turn);

} // namespace openrast::render_detail
