/**
 * @file
 * @brief the light that surfaces give each other, for soft_shadows_t::bounced: the surfaces in every cell of the grid with
 *        their color and the light they get, rays from the places to what they see of them, and one bounce after the other
 */

#include "../rasterizer/simd/loads.hpp"
#include "environment_sample.hpp"
#include "soft_shadows_detail.hpp"
#include "srgb.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace openrast {

using namespace render_detail;

namespace {

constexpr float PI = 3.14159265f;

// every place sends out this many rays, and the points of a cube with SET_SIDE points along every side all have other ones
constexpr size_t RAYS = 64;
constexpr uint32_t SET_SIDE = 3;
constexpr size_t SETS = size_t{SET_SIDE} * SET_SIDE * SET_SIDE;
// the places on the ground lie in a plane, so there are fewer sets, and twice as many rays: on level ground every bit of light
// that is missing can be seen. those around the grid send out half as many, they see less of what is on it
constexpr size_t GROUND_RAYS = RAYS * 2, GROUND_SETS = size_t{SET_SIDE} * SET_SIDE;
constexpr size_t GROUND_SIZE = SOFT_GROUND_BOUNCED_SIZE, GROUND_PLACES = GROUND_SIZE * GROUND_SIZE;

// the surfaces in a cell count as a piece of a plane. it goes this far beyond the cell, in steps of the grid, so that there are
// no gaps to the next ones
constexpr float SLACK = 0.25f;
// surfaces count as this far behind where they are, in steps, when it comes to the cell they are in
constexpr float BEHIND = 0.01f;
// and the plane only goes this far beyond the surfaces to the sides, seen along the axis they face, else thin things would be as
// thick as the cells are
constexpr float EDGE = 0.02f;
// surfaces that a ray meets from behind are in its way from this distance on, in steps: points right behind a surface belong
// to what is in front of it
constexpr float BACK = 1.0f;
// see soft_side_t::counts
constexpr float BACK_COUNTS = 0.1f;
// what is added to soft_facing() for surfaces of open meshes, they stay apart from those that only have a front
constexpr uint32_t OPEN = 6;

// the places take the average of what their neighbors see: first of those next to them, then of those 2 steps away. the sets
// of rays repeat every 3 steps, so all of them are in it
constexpr uint32_t AVERAGES = 2;
// neighbors count until they are so many times as far away as the things that the place sees: close to those the light is
// another one a step further, far from them it isn't
constexpr float REACH = 2.0f;

// what is closer to the ground than this, in steps, lies on it: it doesn't see that
constexpr float ON_GROUND = 0.1f;
// a place on the ground counts less for its neighbors when more of its rays end in the dark behind a surface, and hardly at
// all from this share of them on: then it lies in something, but its neighbors don't have to
constexpr float MOST_BACKS = 0.25f;
constexpr float HARDLY = 1e-3f;
// the places on the ground take the average of those next to them: they count until they are as far away as what gives the place
// its light, else the light right next to a lamp would become too even. and at least a little, for a place that hardly counts
// itself. few rays meet a lamp far away, so there all of them have to count, even if something dark is close
constexpr float LIGHT_REACH = 1.0f, LEAST = 0.02f;
// then they take that of those 2 steps away, which count until they are half as far away as everything that the place sees: the
// shadows of things that stand on the ground stay there
constexpr size_t GROUND_STRIDE = 2;
constexpr float GROUND_REACH = 0.5f;
// in the first average the middle counts twice along both axes. so a row of places counts 1 2 2 2 2 2 1 in both together. if all
// counted once it would be 1 1 2 1 2 1 1, and what is different in every other row stays: that can be seen as stripes
constexpr float MIDDLE = 2.0f;

// brighter surfaces count as this bright, so that no sum of them gets too big for a float
constexpr float BRIGHTEST = 1e12f;

/**
 * @brief the bytes of images to linear light
 */
const std::array<float, 256> &linear_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t;
        for (size_t i = 0; i < t.size(); ++i) t[i] = _mm256_cvtss_f32(srgb_to_linear(_mm256_set1_ps(static_cast<float>(i) / 255.0f)));
        return t;
    }();
    return table;
}

vec3f_t to_linear(const vec3f_t c) {
    const auto one = [](const float v) { return _mm256_cvtss_f32(base_color_to_linear(_mm256_set1_ps(v))); };
    return {one(c.x), one(c.y), one(c.z)};
}

/**
 * @brief the mip level of which a texel is about as big as a piece of a triangle
 * @param a, b, c its corners
 * @param share how much of the triangle the piece is
 */
int level_for(const texture_t &t, const vec2f_t a, const vec2f_t b, const vec2f_t c, const float share) {
    const float area = 0.5f * std::fabs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) * static_cast<float>(t.width) * static_cast<float>(t.height) * share;
    if (!(area > 1.0f)) return 0;
    return std::min(static_cast<int>(std::lround(std::min(0.5f * std::log2(area), 30.0f))), t.levels - 1);
}

uint32_t texel_at(const texture_t &t, const int level, const vec2f_t uv) {
    const auto at = [](const float c, const texture_wrap_t wrap, const int32_t size) {
        return static_cast<size_t>(std::min(static_cast<int32_t>(texture_coordinate(c, wrap) * static_cast<float>(size)), size - 1));
    };
    const int32_t width = t.level_width[level], height = t.level_height[level];
    return t.texels[static_cast<size_t>(t.level_offset[level]) + at(uv.y, t.sampler.wrap_v, height) * static_cast<size_t>(width) + at(uv.x, t.sampler.wrap_u, width)];
}

/**
 * @brief finds the colors of the pieces of a mesh and the light they give off
 */
struct look_t {
    const mesh_t &mesh;
    const std::array<float, 256> &linear = linear_table();
    // what all pieces of a triangle have in common
    size_t triangle = SIZE_MAX;
    vec3f_t base = {}, emissive = {};
    const texture_t *texture = nullptr, *emissive_map = nullptr; // null = none
    int level = 0, emissive_level = 0;

    explicit look_t(const mesh_t &m) : mesh(m) {}

    void begin(const soft_piece_t &piece) {
        triangle = piece.triangle;
        base = to_linear(mesh.uniform_color ? mesh.uniform_rgb : mesh.face_colors[triangle]);
        emissive = {0.0f, 0.0f, 0.0f};
        texture = emissive_map = nullptr;
        const auto level_of = [&](const texture_t &t) {
            const uint32_t *corners = &mesh.indexes[triangle * 3];
            return level_for(t, mesh.uvs[corners[0]], mesh.uvs[corners[1]], mesh.uvs[corners[2]], piece.share);
        };
        if (mesh.textured()) {
            texture = &mesh.textures[mesh.triangle_textures[triangle]];
            level = level_of(*texture);
        }
        const size_t number = mesh.triangle_surfaces.empty() ? 0 : mesh.triangle_surfaces[triangle];
        if (number >= mesh.surfaces.size()) return;
        const surface_t &surface = mesh.surfaces[number];
        // an unlit one gives back light like all others, but gives off none: it is no lamp, however bright it looks
        if (surface.unlit) return;
        emissive = surface.emissive;
        if (surface.emissive_map >= 0 && !mesh.uvs.empty()) {
            emissive_map = &mesh.textures[static_cast<size_t>(surface.emissive_map)];
            emissive_level = level_of(*emissive_map);
        }
    }

    /**
     * @return false when there is a hole
     */
    bool at(const soft_piece_t &piece, vec3f_t *color, vec3f_t *glow) {
        if (piece.triangle != triangle) begin(piece);
        *color = base;
        *glow = emissive;
        if (!texture && !emissive_map) return true;

        const uint32_t *corners = &mesh.indexes[triangle * 3];
        vec2f_t uv = {0.0f, 0.0f};
        for (size_t i = 0; i < 3; ++i) uv = {uv.x + mesh.uvs[corners[i]].x * piece.weights[i], uv.y + mesh.uvs[corners[i]].y * piece.weights[i]};
        const auto times = [&](const vec3f_t c, const uint32_t t) -> vec3f_t {
            return {c.x * linear[(t >> 16) & 0xFF], c.y * linear[(t >> 8) & 0xFF], c.z * linear[t & 0xFF]};
        };
        if (texture) {
            const uint32_t t = texel_at(*texture, level, uv);
            if (static_cast<float>(t >> 24) < texture->alpha_cutoff * 255.0f) return false;
            *color = times(*color, t);
        }
        if (emissive_map) *glow = times(*glow, texel_at(*emissive_map, emissive_level, uv));
        return true;
    }
};

/**
 * @brief a flat part of a surface. a triangle has 3 corners, and every side of the cell it is in can add one
 */
struct polygon_t {
    static constexpr size_t MOST = 12; // some more than that, rounding can make a corner of a line
    __m128 corners[MOST];
    size_t count = 0;

    void add(const __m128 corner) {
        if (count < MOST) corners[count++] = corner;
    }
};

/**
 * @brief a part of a triangle that lies in one cell of the grid
 */
struct cut_piece_t {
    soft_piece_t piece;
    uint32_t cell;
    vec3f_t low, high; // the box around it, in points of the grid from the first one
};

/**
 * @brief cuts a polygon along every border between two cells across an axis, then its parts along the axes before it
 * @param visit gets every part that has an area
 */
template <int AXIS, typename Visit>
void cut_along(polygon_t rest, const Visit &visit) {
    const auto height = [](const __m128 corner) { return _mm_cvtss_f32(_mm_permute_ps(corner, _MM_SHUFFLE(AXIS, AXIS, AXIS, AXIS))); };
    const auto next = [&](const polygon_t &part) {
        if (part.count < 3) return;
        if constexpr (AXIS > 0) cut_along<AXIS - 1>(part, visit);
        else visit(part);
    };
    float low = INFINITY, high = -INFINITY;
    for (size_t i = 0; i < rest.count; ++i) {
        low = std::min(low, height(rest.corners[i]));
        high = std::max(high, height(rest.corners[i]));
    }
    for (float border = std::floor(low) + 1.0f; border < high; border += 1.0f) {
        polygon_t below, above;
        for (size_t i = 0; i < rest.count; ++i) {
            const __m128 a = rest.corners[i], b = rest.corners[i + 1 < rest.count ? i + 1 : 0];
            const float to_a = height(a) - border, to_b = height(b) - border;
            if (to_a <= 0.0f) below.add(a);
            if (to_a >= 0.0f) above.add(a);
            if ((to_a < 0.0f && to_b > 0.0f) || (to_a > 0.0f && to_b < 0.0f)) {
                const __m128 there = _mm_fmadd_ps(_mm_sub_ps(b, a), _mm_set1_ps(to_a / (to_a - to_b)), a);
                below.add(there);
                above.add(there);
            }
        }
        next(below);
        rest = above;
    }
    next(rest);
}

/**
 * @brief cuts the triangles of a part along the borders of the cells and calls visit(const cut_piece_t &) for each piece. big
 *        triangles and those with holes get cut into halves of cells, to see more of their colors and of the shadows on them
 */
template <typename Visit>
void walk_cells(const soft_shadows_t &soft, const soft_part_t &part, const Visit &visit) {
    const placed_mesh_t &m = soft.work->meshes[part.mesh];
    const uint32_t *indexes = soft_indexes(*soft.work, part.mesh);
    const soft_cells_t cells(soft);
    const float front = is_mirrored(m.model_matrix) ? -1.0f : 1.0f;
    const bool holes = m.mesh->has_cutouts();
    const uint8_t *known = m.mesh->triangle_sides.empty() ? nullptr : m.mesh->triangle_sides.data();
    cut_piece_t out;
    soft_piece_t &piece = out.piece;
    piece.mesh = part.mesh;
    for (size_t t = part.first; t < part.last; ++t) {
        if (known && known[t] & SIDE_NO_SHADOW) continue; // light goes through
        const soft_triangle_t triangle(soft, m, indexes + t * 3);
        if (triangle.cuts == 0) continue;
        vec3f_t n[3];
        for (size_t i = 0; i < 3; ++i) n[i] = direction_of(m.model_matrix, m.mesh->normals[indexes[t * 3 + i]]);
        const vec3f_t across = vec3f_cross(triangle.first, triangle.second); // as long as twice the area
        const float per_across = 1.0f / vec3f_dot(across, across);
        if (!std::isfinite(per_across)) continue;
        // the products of these with the way from the first corner to a place are the weights of the other two there
        const vec3f_t to_second = scaled(vec3f_cross(triangle.second, across), per_across), to_third = scaled(vec3f_cross(across, triangle.first), per_across);
        const float finer = holes || triangle.cuts > 1 ? 2.0f : 1.0f, per_finer = 1.0f / finer;
        piece.triangle = t;
        piece.flat = scaled(across, front * 0.5f / triangle.area);
        piece.share = 1.0f / std::max(triangle.area * finer * finer, 1.0f);

        // the sides of the box around the meshes lie right between two cells. a bit behind that all of a side is in the same ones
        const vec3f_t behind = scaled(piece.flat, -BEHIND);
        polygon_t whole;
        for (const vec3f_t corner : triangle.corners) {
            const vec3f_t c = scaled(vec3f_add(corner, behind), finer);
            whole.add(_mm_setr_ps(c.x, c.y, c.z, 0.0f));
        }
        const __m128 flat = _mm_setr_ps(piece.flat.x * front, piece.flat.y * front, piece.flat.z * front, 0.0f);
        cut_along<2>(whole, [&](const polygon_t &p) {
            __m128 low = p.corners[0], high = low, sum = _mm_setzero_ps();
            float area = 0.0f;
            for (size_t i = 1; i < p.count; ++i) {
                low = _mm_min_ps(low, p.corners[i]);
                high = _mm_max_ps(high, p.corners[i]);
                if (i + 1 == p.count) break;
                const __m128 a = _mm_sub_ps(p.corners[i], p.corners[0]), b = _mm_sub_ps(p.corners[i + 1], p.corners[0]);
                const __m128 cross = _mm_fmsub_ps(a, _mm_permute_ps(b, _MM_SHUFFLE(3, 0, 2, 1)), _mm_mul_ps(b, _mm_permute_ps(a, _MM_SHUFFLE(3, 0, 2, 1))));
                const __m128 twice = _mm_dp_ps(_mm_permute_ps(cross, _MM_SHUFFLE(3, 0, 2, 1)), flat, 0x7F);
                sum = _mm_fmadd_ps(_mm_add_ps(a, b), twice, sum); // 3 times the way to the middle
                area += _mm_cvtss_f32(twice);
            }
            if (!(area > 0.0f)) return;
            const __m128 middle = _mm_mul_ps(_mm_fmadd_ps(sum, _mm_set1_ps(1.0f / (3.0f * area)), p.corners[0]), _mm_set1_ps(per_finer));
            alignas(16) float at[4], box[2][4];
            _mm_store_ps(at, middle);
            _mm_store_ps(box[0], _mm_mul_ps(low, _mm_set1_ps(per_finer)));
            _mm_store_ps(box[1], _mm_mul_ps(high, _mm_set1_ps(per_finer)));
            out.cell = cells.at(static_cast<uint32_t>(at[0]), static_cast<uint32_t>(at[1]), static_cast<uint32_t>(at[2]));
            out.low = {box[0][0], box[0][1], box[0][2]};
            out.high = {box[1][0], box[1][1], box[1][2]};
            piece.area = 0.5f * area * per_finer * per_finer;
            piece.place = vec3f_sub({at[0], at[1], at[2]}, behind);

            const vec3f_t way = vec3f_sub(piece.place, triangle.corners[0]);
            piece.weights[1] = std::clamp(vec3f_dot(way, to_second), 0.0f, 1.0f);
            piece.weights[2] = std::clamp(vec3f_dot(way, to_third), 0.0f, 1.0f - piece.weights[1]);
            piece.weights[0] = 1.0f - piece.weights[1] - piece.weights[2];
            const vec3f_t normal = vec3f_add3(scaled(n[0], piece.weights[0]), scaled(n[1], piece.weights[1]), scaled(n[2], piece.weights[2]));
            const float length = std::sqrt(vec3f_dot(normal, normal));
            if (!(length > 0.0f) || !std::isfinite(length)) return;
            piece.normal = scaled(normal, 1.0f / length);
            visit(out);
        });
    }
}

/**
 * @brief what the light with the shadow map sees. the map itself can be gone or show something else by now
 */
void draw_sun(soft_shadows_work_t *work) {
    for (const soft_light_t &light : work->lights) {
        if (!light.shadowed) continue;
        soft_looker_t looker;
        work->sun_view = soft_view(*work, light.direction, 0.0f);
        soft_look(*work, work->sun_view, &looker);
        work->sun_depth.swap(looker.depth);
    }
}

/**
 * @param place points of the grid from the first one
 * @return the light a surface gets from the directional lights, if it is white
 */
vec3f_t direct_light(const soft_shadows_t &soft, const vec3f_t place, const vec3f_t normal) {
    const soft_shadows_work_t &work = *soft.work;
    vec3f_t sum = {0.0f, 0.0f, 0.0f};
    for (const soft_light_t &light : work.lights) {
        const float along = vec3f_dot(normal, light.direction);
        if (!(along > 0.0f)) continue;
        if (light.shadowed) {
            // a bit off the surface, else it would be in its own way
            const float *x = work.sun_view.world_to_texel.m[0];
            const float off = 1.5f / std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]); // texels in world units
            const vec3f_t at = place_of(work.sun_view.world_to_texel, vec3f_add3(soft.low, scaled(place, soft.step), scaled(normal, off)));
            const int size = work.sun_view.size;
            const auto texel = [size](const float v) { return static_cast<size_t>(std::clamp(v, 0.0f, static_cast<float>(size - 1))); };
            if (work.sun_depth[texel(at.y) * static_cast<size_t>(size) + texel(at.x)] < at.z - 2.0f * work.sun_view.bias) continue;
        }
        sum = vec3f_add(sum, scaled(light.color, along));
    }
    return sum;
}

/**
 * @brief the directions of all rays, those of the first set first. each set is spread evenly over the sphere
 */
std::vector<soft_ray_t> make_rays(const soft_cells_t &cells) {
    std::vector<soft_ray_t> out(SETS * RAYS);
    for (size_t set = 0; set < SETS; ++set) {
        // a spiral from pole to pole, turned by a quaternion that is another one for every set
        const auto part = [&](const double step) { return static_cast<float>(std::fmod(0.5 + static_cast<double>(set + 1) * step, 1.0)); };
        const float u = part(0.8191725134), v = part(0.6710436067), w = part(0.5497004779); // the R3 sequence
        const float a = std::sqrt(1.0f - u), b = std::sqrt(u);
        const vec3f_t q = {a * std::sin(2.0f * PI * v), a * std::cos(2.0f * PI * v), b * std::sin(2.0f * PI * w)};
        const float qw = b * std::cos(2.0f * PI * w);
        for (size_t i = 0; i < RAYS; ++i) {
            const float z = 1.0f - (2.0f * static_cast<float>(i) + 1.0f) / static_cast<float>(RAYS), r = std::sqrt(1.0f - z * z);
            const float angle = 2.3999632f * static_cast<float>(i);
            const vec3f_t d = {r * std::cos(angle), r * std::sin(angle), z};
            const vec3f_t t = scaled(vec3f_cross(q, d), 2.0f);
            soft_ray_t &ray = out[set * RAYS + i];
            ray.direction = vec3f_normalize(vec3f_add3(d, scaled(t, qw), vec3f_cross(q, t)));

            // from cell to cell: always along the axis on which the next one begins first
            const float along[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
            const int32_t next[3] = {1, static_cast<int32_t>(cells.row), static_cast<int32_t>(cells.layer)};
            float slow[3];
            int moved[3] = {0, 0, 0};
            int32_t cell = 0;
            for (size_t axis = 0; axis < 3; ++axis) {
                slow[axis] = 1.0f / std::max(std::fabs(along[axis]), 1e-6f);
                if (!(along[axis] > 0.0f)) cell -= next[axis];
            }
            ray.enter[0] = 0.0f;
            for (size_t s = 0; s < soft_ray_t::STEPS; ++s) {
                ray.cells[s] = cell;
                const auto begins = [&](const size_t axis) { return static_cast<float>(moved[axis] + 1) * slow[axis]; };
                size_t axis = begins(1) < begins(0) ? 1 : 0;
                if (begins(2) < begins(axis)) axis = 2;
                ray.enter[s + 1] = begins(axis);
                ++moved[axis];
                cell += along[axis] > 0.0f ? next[axis] : -next[axis];
            }
        }
    }
    return out;
}

/**
 * @brief the point of the grid that a place belongs to. its rays start there
 */
struct point_t {
    uint32_t x, y, z;
};
point_t point_of(const soft_shadows_t &soft, const size_t place) {
    const uint32_t point = soft.work->place_points[place], row = soft.size[0], column = soft.size[1];
    return {point % row, point / row % column, point / row / column};
}

/**
 * @return which rays a point sends out
 */
size_t set_of(const point_t p) {
    return p.x % SET_SIDE + (p.y % SET_SIDE) * SET_SIDE + (p.z % SET_SIDE) * SET_SIDE * SET_SIDE;
}

/**
 * @param angle from -PI to PI
 */
__always_inline void sine_and_cosine(const __m256 angle, __m256 *sine, __m256 *cosine) {
    // the series of half the angle get by with a few numbers
    const __m256 half = _mm256_mul_ps(angle, _mm256_set1_ps(0.5f)), h2 = _mm256_mul_ps(half, half), one = _mm256_set1_ps(1.0f);
    __m256 s = _mm256_set1_ps(1.0f / 362880.0f), c = _mm256_set1_ps(-1.0f / 3628800.0f);
    for (const float n : {-1.0f / 5040.0f, 1.0f / 120.0f, -1.0f / 6.0f, 1.0f}) s = _mm256_fmadd_ps(s, h2, _mm256_set1_ps(n));
    for (const float n : {1.0f / 40320.0f, -1.0f / 720.0f, 1.0f / 24.0f, -0.5f, 1.0f}) c = _mm256_fmadd_ps(c, h2, _mm256_set1_ps(n));
    s = _mm256_mul_ps(s, half);
    const __m256 twice = _mm256_add_ps(s, s);
    *sine = _mm256_mul_ps(twice, c);
    *cosine = _mm256_fnmadd_ps(twice, s, one);
}

float sum_of(const __m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

/**
 * @brief the cosines between 8 rays and the 5 normals of a place, 0 for those from behind
 * @param rays the first of the 8 in a set of soft_shadows_work_t::ray_directions
 */
__always_inline void ray_cosines(const float *rays, const vec3f_t normal, const soft_along_t &along, __m256 *cosines) {
    const __m256 x = _mm256_loadu_ps(rays), y = _mm256_loadu_ps(rays + RAYS), z = _mm256_loadu_ps(rays + 2 * RAYS);
    const auto dot = [&](const vec3f_t v) { return _mm256_fmadd_ps(x, _mm256_set1_ps(v.x), _mm256_fmadd_ps(y, _mm256_set1_ps(v.y), _mm256_mul_ps(z, _mm256_set1_ps(v.z)))); };
    const __m256 up = dot(normal), first = dot(scaled(along.first, SOFT_TILT_SIN)), second = dot(scaled(along.second, SOFT_TILT_SIN));
    const __m256 zero = _mm256_setzero_ps(), middle = _mm256_mul_ps(up, _mm256_set1_ps(SOFT_TILT_COS));
    cosines[0] = _mm256_max_ps(up, zero);
    cosines[1] = _mm256_max_ps(_mm256_add_ps(middle, first), zero);
    cosines[2] = _mm256_max_ps(_mm256_sub_ps(middle, first), zero);
    cosines[3] = _mm256_max_ps(_mm256_add_ps(middle, second), zero);
    cosines[4] = _mm256_max_ps(_mm256_sub_ps(middle, second), zero);
}

// what a ray can hit besides a side, these come after the last one. after them come the places on the ground
enum other_hit_t : uint32_t {
    HIT_NOTHING,
    HIT_BACK,   // of a closed mesh: then the place lies in it
    HIT_GROUND, // until it is known where
    OTHER_HITS,
};

/**
 * @brief how much of a plane lies in a box, as the area of the shadow it casts along an axis
 * @param normal of the plane, unit. no other number of it is bigger than the one along the axis
 * @param place on the plane, from the lowest corner of the box
 */
float plane_in_box(const vec3f_t normal, const vec3f_t place, const vec3f_t size, const uint32_t axis) {
    // in a box of 1 x 1 x 1 the plane is where a sum of 3 products is as big as on it. the area is a sum over the corners below it
    const float n[3] = {normal.x, normal.y, normal.z}, p[3] = {place.x, place.y, place.z}, sizes[3] = {size.x, size.y, size.z};
    double along[3], sum = 0.0, shadow = 0.5;
    for (uint32_t i = 0; i < 3; ++i) {
        along[i] = std::max(static_cast<double>(std::fabs(n[i]) * sizes[i]), 1e-3);
        const float share = sizes[i] > 1e-4f ? std::clamp(p[i] / sizes[i], 0.0f, 1.0f) : 0.5f;
        sum += along[i] * static_cast<double>(n[i] > 0.0f ? share : 1.0f - share);
        if (i != axis) shadow *= static_cast<double>(sizes[i]) / along[i];
    }
    double squares = 0.0;
    for (uint32_t corner = 0; corner < 8; ++corner) {
        double above = sum;
        for (uint32_t i = 0; i < 3; ++i) above -= corner >> i & 1 ? along[i] : 0.0;
        if (above > 0.0) squares += __builtin_parity(corner) ? -above * above : above * above;
    }
    return static_cast<float>(std::max(squares * shadow, 0.0));
}

/**
 * @brief how much of a plane in the box around some surfaces is covered by them
 * @param all everything in the cell
 * @param number which of them
 * @param corner of the cell with the lowest coordinates
 */
float covered_by(const std::vector<soft_surfaces_t> &all, const size_t number, const vec3f_t corner) {
    const auto numbers = [](const vec3f_t v) { return std::array<float, 3>{v.x, v.y, v.z}; };
    const soft_surfaces_t &s = all[number];
    const uint32_t axis = soft_facing(s.normal) / 2;
    std::array<float, 3> low = numbers(s.low), high = numbers(s.high);
    // others that face to about the same side are a part of it where they are in its box: a round thing has more than one
    const float towards = numbers(s.normal)[axis] < 0.0f ? -1.0f : 1.0f;
    float shadow = 0.0f;
    for (const soft_surfaces_t &other : all) {
        const std::array<float, 3> other_low = numbers(other.low), other_high = numbers(other.high);
        float there = numbers(other.flat)[axis] * towards;
        for (uint32_t a = 0; a < 3 && there > 0.0f; ++a) {
            if (a == axis || &other == &s) continue;
            const float size = other_high[a] - other_low[a];
            there *= std::clamp((std::min(high[a], other_high[a]) - std::max(low[a], other_low[a]) + 1e-4f) / (size + 1e-4f), 0.0f, 1.0f);
        }
        shadow += std::max(there, 0.0f);
    }
    low[axis] = numbers(corner)[axis];
    high[axis] = low[axis] + 1.0f;
    // the plane can lie right between two cells too, where nearly nothing of it would be in this one
    const vec3f_t lowest = {low[0], low[1], low[2]}, behind = vec3f_sub(s.place, scaled(s.normal, BEHIND));
    const float plane = plane_in_box(s.normal, vec3f_sub(behind, lowest), vec3f_sub({high[0], high[1], high[2]}, lowest), axis);
    return shadow < plane ? shadow / plane : 1.0f;
}

/**
 * @return a number from 0 to 1 for every ray of a set. a side that covers only a part of its plane gets hit when that part is
 *         more than this
 */
float soft_lot(const size_t set, const size_t ray) {
    const double v = 0.7320508076 * static_cast<double>(ray) + 0.5698402910 * static_cast<double>(set) + 0.5;
    return static_cast<float>(v - std::floor(v));
}

/**
 * @brief finds out what a ray meets first in a cell
 * @param first, count the planes in it
 * @param from where the ray starts, in points of the grid from the first one. its 4th number is that of soft_lot()
 * @param d its direction, with a 0 after it
 * @param enter, leave how far away a surface can be
 * @param closest, hit how far away it is, and the number of its side or that of HIT_BACK. nothing happens to them when it isn't closer
 */
__always_inline void meet_planes(const soft_shadows_work_t &work, const uint32_t first, const uint32_t count, const __m128 from, const __m128 d, const float enter, const float leave,
                                 float *closest, uint32_t *hit) {
    const auto dot = [](const __m128 *v, const __m128 w) {
        return _mm_fmadd_ps(v[0], _mm_permute_ps(w, 0x00), _mm_fmadd_ps(v[1], _mm_permute_ps(w, 0x55), _mm_mul_ps(v[2], _mm_permute_ps(w, 0xAA))));
    };
    for (uint32_t i = 0; i < count; i += 4) {
        // the normals and distances of 4 planes, from one after the other to all x, all y ...
        const auto plane = [&](const size_t k) { return _mm_loadu_ps(&work.planes[(first + i + k) * 4]); };
        __m128 v[4] = {plane(0), plane(1), plane(2), plane(3)};
        _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
        const __m128 towards = dot(v, d);
        const __m128 far = _mm_div_ps(_mm_sub_ps(v[3], dot(v, from)), towards);
        int inside = _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(far, _mm_set1_ps(enter)), _mm_cmple_ps(far, _mm_set1_ps(leave)))) & ((1 << std::min(count - i, 4u)) - 1);
        if (inside == 0) continue;
        const int behind = _mm_movemask_ps(_mm_cmpgt_ps(towards, _mm_setzero_ps()));
        alignas(16) float distances[4];
        _mm_store_ps(distances, far);
        for (; inside != 0; inside &= inside - 1) {
            const auto lane = static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned>(inside)));
            if (!(distances[lane] < *closest)) continue;
            // the 4th numbers: the lot of the ray must not be more than what is covered
            const soft_extent_t &extent = work.extents[first + i + lane];
            const __m128 at = _mm_fmadd_ps(d, _mm_set1_ps(distances[lane]), from);
            if (_mm_movemask_ps(_mm_or_ps(_mm_cmplt_ps(at, _mm_load_ps(extent.low)), _mm_cmpgt_ps(at, _mm_load_ps(extent.high)))) != 0) continue;
            const uint32_t sides = work.plane_sides[first + i + lane], back = (behind >> lane) & 1;
            const bool only_front = (sides & 1) == 0;
            if (back && only_front && distances[lane] < BACK) continue;
            *closest = distances[lane];
            *hit = back && only_front ? static_cast<uint32_t>(work.sides.size()) + HIT_BACK : (sides >> 1) + back;
        }
    }
}

/**
 * @brief how much the sides count that rays from a place hit. the inside of something with holes sees backs, so it is the other
 *        way around for a place that backs look up: they count all, and fronts a little
 * @param counts soft_side_t::counts, 0 for what isn't a side
 * @param backs see soft_shadows_work_t::place_backs
 */
__always_inline __m256 counts_for(const __m256 counts, const float backs) {
    const __m256 turned = _mm256_and_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f + BACK_COUNTS), counts), _mm256_cmp_ps(counts, _mm256_setzero_ps(), _CMP_GT_OQ));
    return _mm256_fmadd_ps(_mm256_sub_ps(turned, counts), _mm256_set1_ps(backs), counts);
}

/**
 * @brief sends out the rays of some places
 */
void send_rays(soft_shadows_t *soft, const size_t first_place, const size_t last_place) {
    soft_shadows_work_t &work = *soft->work;
    const soft_cells_t cells(*soft);
    const auto sides = static_cast<uint32_t>(work.sides.size());
    const bool has_ground = std::isfinite(soft->ground);
    const float ground = has_ground ? (soft->ground - soft->low.y) / soft->step : 0.0f;
    const soft_lookup_t lookup = soft_lookup(*soft, 0.0f);

    struct sender_t {
        uint32_t cell;         // the one that begins there
        vec3f_t place, normal; // points of the grid from the first one
        size_t number;
        float nearness; // sum of 1 / distance of what its rays hit
        float found;    // how many of them hit something
    };
    std::array<std::vector<sender_t>, SETS> senders;
    for (size_t p = first_place; p < last_place; ++p) {
        if (work.place_points[p] == SOFT_NOTHING) continue;
        const point_t at = point_of(*soft, p);
        senders[set_of(at)].push_back({cells.at(at.x, at.y, at.z), {static_cast<float>(at.x), static_cast<float>(at.y), static_cast<float>(at.z)}, soft_normal(work, p), p, 0.0f, 0.0f});
    }

    for (size_t set = 0; set < SETS; ++set) {
        // one ray after the other from all places, they go through cells next to each other
        for (size_t r = 0; r < RAYS; ++r) {
            const soft_ray_t &ray = work.rays[set * RAYS + r];
            const vec3f_t d = ray.direction;
            const __m128 four = _mm_setr_ps(d.x, d.y, d.z, 0.0f);
            const float lot = work.ray_lots[set * RAYS + r];
            for (sender_t &from : senders[set]) {
                uint32_t &hit = work.hits[from.number * RAYS + r];
                hit = sides + HIT_NOTHING;
                if (vec3f_dot(d, from.normal) < -SOFT_TILT_SIN) continue; // none of the 5 normals sees that

                float closest = INFINITY;
                const uint8_t *marks = &work.marks[from.cell];
                for (size_t s = 0; closest == INFINITY; ++s) {
                    while (marks[ray.cells[s]] == 0) ++s;
                    const uint32_t count = marks[ray.cells[s]];
                    if (count == SOFT_OUTSIDE) break;
                    const uint32_t first = work.cells[from.cell + static_cast<uint32_t>(ray.cells[s])];
                    meet_planes(work, first, count, _mm_setr_ps(from.place.x, from.place.y, from.place.z, lot), four, std::max(ray.enter[s] - SLACK, 0.0f), ray.enter[s + 1] + SLACK, &closest, &hit);
                }
                if (has_ground && d.y < -1e-3f) {
                    const float down = std::max(from.place.y - ground, 0.0f) / -d.y;
                    if (down < closest) {
                        closest = down;
                        hit = sides + HIT_GROUND;
                    }
                }
                if (closest == INFINITY) continue;
                from.nearness += 1.0f / std::max(closest, 0.5f);
                from.found += 1.0f;
            }
        }

        // how much the places see of what the rays hit
        const float *directions = &work.ray_directions[set * RAYS * 3];
        for (const sender_t &from : senders[set]) {
            const soft_along_t along = soft_along(from.normal);
            uint32_t *hits = &work.hits[from.number * RAYS];
            __m256 sums[SOFT_NORMALS];
            std::fill(std::begin(sums), std::end(sums), _mm256_setzero_ps());
            for (size_t r = 0; r < RAYS; r += 8) {
                const __m256i hit = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hits + r));
                __m256 count = counts_for(_mm256_castsi256_ps(simd::load8(work.counts.data(), hit)), work.place_backs[from.number]);
                const __m256 there = _mm256_castsi256_ps(_mm256_cmpeq_epi32(hit, _mm256_set1_epi32(static_cast<int>(sides + HIT_GROUND))));
                if (_mm256_movemask_ps(there) != 0) {
                    // the ground gives less back where it gets less: what is missing there counts as black
                    const auto axis = [&](const size_t a) { return _mm256_and_ps(_mm256_loadu_ps(directions + a * RAYS + r), there); };
                    const __m256 down = _mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), axis(1)), _mm256_set1_ps(1e-3f));
                    const __m256 far = _mm256_div_ps(_mm256_set1_ps(std::max(from.place.y - ground, 0.0f)), down);
                    const __m256 x = _mm256_fmadd_ps(axis(0), far, _mm256_set1_ps(from.place.x)), z = _mm256_fmadd_ps(axis(2), far, _mm256_set1_ps(from.place.z));
                    const __m256 given = soft_shadows_on_ground(lookup, lookup.ground, x, z);
                    count = _mm256_blendv_ps(count, _mm256_sub_ps(_mm256_set1_ps(1.0f), given), there);
                    // and what it gives back besides comes from the closest of its places
                    const auto closest = [](const __m256 v) { return _mm256_cvtps_epi32(v); };
                    const __m256i place = _mm256_add_epi32(_mm256_mullo_epi32(closest(soft_spread_at(lookup.spread[1], z)), _mm256_set1_epi32(static_cast<int>(GROUND_SIZE))), closest(soft_spread_at(lookup.spread[0], x)));
                    const __m256i ground_place = _mm256_add_epi32(place, _mm256_set1_epi32(static_cast<int>(sides + OTHER_HITS)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(hits + r), _mm256_blendv_epi8(hit, ground_place, _mm256_castps_si256(there)));
                }
                __m256 cosines[SOFT_NORMALS];
                ray_cosines(directions + r, from.normal, along, cosines);
                for (size_t n = 0; n < SOFT_NORMALS; ++n) sums[n] = _mm256_fmadd_ps(cosines[n], count, sums[n]);
            }
            for (size_t n = 0; n < SOFT_NORMALS; ++n) work.weights[from.number * 8 + n] = sum_of(sums[n]);
            work.weights[from.number * 8 + SOFT_NORMALS] = from.nearness / std::max(from.found, 1.0f);
        }
    }
}

/**
 * @brief where the rays from a place on the ground go. a set has x of all its rays, from side to side of what the place looks at,
 *        and then y, from the top of it to its bottom, both from 0 to 1. they are spread evenly, and so are those of all sets
 *        together: the area of discs comes out half as much off as with other steps from set to set
 * @param count how many rays a set has
 */
std::vector<float> make_ground_rays(const size_t count) {
    std::vector<float> out(GROUND_SETS * count * 2);
    for (size_t set = 0; set < GROUND_SETS; ++set) {
        for (size_t i = 0; i < count; ++i) {
            const double x = 0.4142135624 * static_cast<double>(i) + 0.2708 * static_cast<double>(set);
            const double y = (static_cast<double>(i) + (static_cast<double>(set) + 0.5) / static_cast<double>(GROUND_SETS)) / static_cast<double>(count);
            out[set * count * 2 + i] = static_cast<float>(x - std::floor(x));
            out[set * count * 2 + count + i] = static_cast<float>(y);
        }
    }
    return out;
}

/**
 * @brief the part of the half sphere above a place on the ground in which it sees a box
 */
struct ground_view_t {
    float middle, turns; // where its middle is, and how far it goes around the y axis, 2 * PI is all around
    // the same from top to bottom, as the squared distance to that axis: 0 is straight up, 1 is the horizon. everything counts
    // as much as it covers of the disc that the half sphere is from above
    float area, areas;

    ground_view_t(const vec3f_t from, const vec3f_t low, const vec3f_t high) : middle(0.0f), turns(0.0f), area(0.0f), areas(0.0f) {
        const float x[2] = {low.x - from.x, high.x - from.x}, z[2] = {low.z - from.z, high.z - from.z};
        const float top = high.y - from.y, bottom = std::max(low.y - from.y, 0.0f);
        if (!(top > 0.0f) || !std::isfinite(x[0]) || !std::isfinite(z[0])) return;
        const float near_x = std::max({x[0], -x[1], 0.0f}), near_z = std::max({z[0], -z[1], 0.0f}), near = near_x * near_x + near_z * near_z;
        const float far_x = std::max(-x[0], x[1]), far_z = std::max(-z[0], z[1]), far = far_x * far_x + far_z * far_z;
        area = near / (near + top * top);
        areas = (bottom > 0.0f ? far / (far + bottom * bottom) : 1.0f) - area;
        if (near == 0.0f) {
            turns = 2.0f * PI;
            return;
        }
        // from outside it is less than half of the way around, and the middle of the box is in it
        const float middle_x = x[0] + x[1], middle_z = z[0] + z[1];
        float first = 0.0f, last = 0.0f;
        for (int corner = 0; corner < 4; ++corner) {
            const float corner_x = x[corner & 1], corner_z = z[corner >> 1];
            const float angle = std::atan2(middle_x * corner_z - middle_z * corner_x, middle_x * corner_x + middle_z * corner_z);
            first = std::min(first, angle);
            last = std::max(last, angle);
        }
        middle = std::atan2(middle_z, middle_x) + 0.5f * (first + last);
        turns = last - first;
    }

    /**
     * @brief how much of the light on the ground comes from there when everything is equally bright
     */
    float share() const { return turns * areas * (0.5f / PI); }
};

/**
 * @brief finds out what 8 rays from a place on the ground hit. they jump over the cells in which there is nothing
 * @param from anywhere, in points of the grid from the first one
 * @param d their directions: x, y and z
 * @param lots the number of soft_lot() for each of them
 * @param hits for each of them the number of a side, or that of HIT_BACK or HIT_NOTHING
 * @param distances how far away that is, INFINITY for nothing
 */
void look_up(const soft_shadows_t &soft, const soft_cells_t &cells, const vec3f_t from, const __m256 (&d)[3], const float *lots, uint32_t *hits, float *distances) {
    const soft_shadows_work_t &work = *soft.work;
    const uint32_t nothing = static_cast<uint32_t>(work.sides.size()) + HIT_NOTHING;
    const __m256 sign = _mm256_set1_ps(-0.0f), zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const float start[3] = {from.x, from.y, from.z};
    const uint32_t cell_steps[3] = {1, cells.row, cells.layer};
    __m256 per[3], sizes[3]; // how far a ray goes from one point of the grid to the next one along an axis, below 0 when it goes back
    __m256i steps[3];        // to the next cell along the axis
    __m256 enter = zero, leave = _mm256_set1_ps(INFINITY); // the box
    for (size_t a = 0; a < 3; ++a) {
        sizes[a] = _mm256_div_ps(one, _mm256_max_ps(_mm256_andnot_ps(sign, d[a]), _mm256_set1_ps(1e-6f)));
        per[a] = _mm256_or_ps(sizes[a], _mm256_and_ps(sign, d[a]));
        const __m256i back = _mm256_srai_epi32(_mm256_castps_si256(d[a]), 31);
        steps[a] = _mm256_sub_epi32(_mm256_xor_si256(_mm256_set1_epi32(static_cast<int>(cell_steps[a])), back), back);
        const __m256 first = _mm256_mul_ps(_mm256_set1_ps(-start[a]), per[a]), last = _mm256_mul_ps(_mm256_set1_ps(static_cast<float>(soft.size[a] - 1) - start[a]), per[a]);
        enter = _mm256_max_ps(enter, _mm256_min_ps(first, last));
        leave = _mm256_min_ps(leave, _mm256_max_ps(first, last));
    }
    const __m256 step = _mm256_min_ps(_mm256_min_ps(sizes[0], sizes[1]), sizes[2]); // to another cell along any of them
    const auto count_when = [&](const __m256 v, const uint32_t count) { return _mm256_and_si256(_mm256_srai_epi32(_mm256_castps_si256(v), 31), _mm256_set1_epi32(static_cast<int>(count))); };
    const __m256i way = _mm256_add_epi32(count_when(d[0], cells.count), count_when(d[2], 2 * cells.count)); // see soft_free_ways()

    __m256i cell = _mm256_setzero_si256();
    __m256 next[3] = {zero, zero, zero}; // how far away the next cell along an axis begins
    const auto go_to = [&](const __m256 far, const __m256 lanes) {
        __m256 number = _mm256_set1_ps(static_cast<float>(cells.at(0, 0, 0)));
        for (size_t a = 0; a < 3; ++a) {
            const __m256 place = _mm256_fmadd_ps(d[a], far, _mm256_set1_ps(start[a]));
            const __m256 at = _mm256_floor_ps(_mm256_min_ps(_mm256_max_ps(place, zero), _mm256_set1_ps(static_cast<float>(soft.size[a] - 2))));
            number = _mm256_fmadd_ps(at, _mm256_set1_ps(static_cast<float>(cell_steps[a])), number);
            const __m256 ends = _mm256_blendv_ps(_mm256_add_ps(at, one), at, d[a]);
            next[a] = _mm256_blendv_ps(next[a], _mm256_mul_ps(_mm256_sub_ps(ends, _mm256_set1_ps(start[a])), per[a]), lanes);
        }
        cell = _mm256_blendv_epi8(cell, _mm256_cvttps_epi32(number), _mm256_castps_si256(lanes));
        enter = _mm256_blendv_ps(enter, far, lanes);
    };
    go_to(enter, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));

    alignas(32) float directions[3][8];
    for (size_t a = 0; a < 3; ++a) _mm256_store_ps(directions[a], d[a]);
    std::fill(hits, hits + 8, nothing);
    std::fill(distances, distances + 8, INFINITY);
    __m256 on_way = _mm256_cmp_ps(enter, leave, _CMP_LT_OQ);
    while (_mm256_movemask_ps(on_way) != 0) {
        const __m256i free = _mm256_and_si256(simd::load8<1>(work.free_ways.data(), _mm256_add_epi32(cell, way)), _mm256_set1_epi32(0xFF));
        // where the cell ends, and along which axis
        const __m256 second = _mm256_cmp_ps(next[1], next[0], _CMP_LT_OQ), two = _mm256_min_ps(next[1], next[0]);
        const __m256 third = _mm256_cmp_ps(next[2], two, _CMP_LT_OQ), end = _mm256_min_ps(next[2], two);
        const __m256 axes[3] = {_mm256_andnot_ps(_mm256_or_ps(second, third), on_way), _mm256_andnot_ps(third, _mm256_and_ps(second, on_way)), _mm256_and_ps(third, on_way)};

        int surfaces = _mm256_movemask_ps(_mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(free, _mm256_setzero_si256())), on_way));
        if (surfaces != 0) {
            alignas(32) uint32_t numbers[8];
            alignas(32) float enters[8], ends[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(numbers), cell);
            _mm256_store_ps(enters, enter);
            _mm256_store_ps(ends, end);
            alignas(32) int32_t goes_on[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            for (; surfaces != 0; surfaces &= surfaces - 1) {
                const auto lane = static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(surfaces)));
                const __m128 start = _mm_setr_ps(from.x, from.y, from.z, lots[lane]), direction = _mm_setr_ps(directions[0][lane], directions[1][lane], directions[2][lane], 0.0f);
                meet_planes(work, work.cells[numbers[lane]], work.marks[numbers[lane]], start, direction, std::max(enters[lane] - SLACK, ON_GROUND), ends[lane] + SLACK, &distances[lane], &hits[lane]);
                if (hits[lane] != nothing) goes_on[lane] = 0;
            }
            on_way = _mm256_and_ps(on_way, _mm256_load_ps(reinterpret_cast<const float *>(goes_on)));
        }

        const __m256 jumps = _mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(free, _mm256_set1_epi32(2))), on_way);
        const __m256 to = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(free, _mm256_set1_epi32(1))), step, enter);
        for (size_t a = 0; a < 3; ++a) {
            next[a] = _mm256_add_ps(next[a], _mm256_and_ps(axes[a], sizes[a]));
            cell = _mm256_add_epi32(cell, _mm256_and_si256(_mm256_castps_si256(axes[a]), steps[a]));
        }
        enter = _mm256_blendv_ps(enter, end, on_way);
        if (_mm256_movemask_ps(jumps) != 0) go_to(to, jumps);
        on_way = _mm256_and_ps(on_way, _mm256_cmp_ps(enter, leave, _CMP_LT_OQ));
    }
}

/**
 * @brief where the place with a number lies along an axis, in points of the grid from the first one: the way back from
 *        soft_spread_at()
 */
float ground_place(const soft_spread_t &spread, const size_t number) {
    const float off = static_cast<float>(number) - 0.5f * static_cast<float>(GROUND_SIZE - 1), far = std::max(std::fabs(off) - spread.near, 0.0f);
    return spread.middle + std::copysign(std::min(std::fabs(off), spread.near) + far * spread.room / (spread.room - far), off);
}

/**
 * @brief sends out the rays of some places on the ground
 */
void send_ground_rays(soft_shadows_t *soft, const size_t first_place, const size_t last_place) {
    soft_shadows_work_t &work = *soft->work;
    const soft_cells_t cells(*soft);
    const auto sides = static_cast<uint32_t>(work.sides.size()), nothing = sides + HIT_NOTHING;
    const soft_lookup_t lookup = soft_lookup(*soft, 0.0f);
    const vec3f_t middle = scaled(vec3f_sub(work.center, soft->low), 1.0f / soft->step), half = scaled(work.half, 1.0f / soft->step);
    for (size_t place = first_place; place < last_place; ++place) {
        const size_t x = place % GROUND_SIZE, z = place / GROUND_SIZE;
        const vec3f_t from = {ground_place(lookup.spread[0], x), lookup.height, ground_place(lookup.spread[1], z)};
        const ground_view_t view(from, vec3f_sub(middle, half), vec3f_add(middle, half));
        const auto near = [](const soft_spread_t &spread, const float v) { return std::fabs(v - spread.middle) < spread.near; };
        const bool around = !(near(lookup.spread[0], from.x) && near(lookup.spread[1], from.z));
        const size_t count = around ? GROUND_RAYS / 2 : GROUND_RAYS;
        const float *rays = &work.ground_rays[around][(z % SET_SIDE * SET_SIDE + x % SET_SIDE) * count * 2];
        uint32_t *hits = &work.ground_hits[place * GROUND_RAYS];
        float *nearness = &work.ground_nearness[place * GROUND_RAYS];
        size_t kept = 0;
        float found = 0.0f, counts = 0.0f, nears = 0.0f; // how many rays hit something, how much of that is known, and the sum of 1 / distance
        if (view.share() > 0.0f) {
            const __m256 turns = _mm256_set1_ps(view.turns), middle_cos = _mm256_set1_ps(std::cos(view.middle)), middle_sin = _mm256_set1_ps(std::sin(view.middle));
            for (size_t r = 0; r < count; r += 8) {
                __m256 sine, cosine;
                sine_and_cosine(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(rays + r), _mm256_set1_ps(0.5f)), turns), &sine, &cosine);
                const __m256 one = _mm256_set1_ps(1.0f), a = _mm256_min_ps(_mm256_fmadd_ps(_mm256_loadu_ps(rays + count + r), _mm256_set1_ps(view.areas), _mm256_set1_ps(view.area)), one);
                const __m256 level = _mm256_sqrt_ps(a);
                const __m256 d[3] = {_mm256_mul_ps(level, _mm256_fmsub_ps(middle_cos, cosine, _mm256_mul_ps(middle_sin, sine))), _mm256_sqrt_ps(_mm256_sub_ps(one, a)),
                                     _mm256_mul_ps(level, _mm256_fmadd_ps(middle_sin, cosine, _mm256_mul_ps(middle_cos, sine)))};
                uint32_t met[8];
                float distances[8];
                // the second half of the rays takes the lots of the next set
                look_up(*soft, cells, from, d, &work.ray_lots[(z % SET_SIDE * SET_SIDE + x % SET_SIDE) * RAYS + r], met, distances);
                for (size_t i = 0; i < 8; ++i) {
                    found += met[i] == nothing ? 0.0f : 1.0f;
                    counts += work.counts[met[i]];
                    hits[kept] = met[i];
                    nearness[kept] = 1.0f / std::max(distances[i], 0.5f);
                    nears += 1.0f / std::max(distances[i], 0.5f);
                    kept += met[i] < sides;
                }
            }
        }
        if (kept < GROUND_RAYS) hits[kept] = nothing;
        // the light of what they hit stands for that of the backs too
        const auto all = static_cast<float>(count);
        const bool known = kept > 0 || found < all;
        float *weights = &work.ground_weights[place * 4];
        weights[0] = kept > 0 ? view.share() * found / (static_cast<float>(kept) * all) : 0.0f;
        weights[1] = known ? std::max(1.0f - (found - counts) / (MOST_BACKS * all), HARDLY) : 0.0f;
        weights[2] = nears;
        weights[3] = found;
    }
}

/**
 * @brief the light that the ground gets from the sides
 * @param given what they give back, 4 numbers for each
 * @return like soft_shadows_t::ground_bounced
 */
std::vector<float> light_on_ground(const soft_shadows_t &soft, const std::vector<float> &given, thread_pool_t *pool) {
    const soft_shadows_work_t &work = *soft.work;
    const uint32_t nothing = static_cast<uint32_t>(work.sides.size()) + HIT_NOTHING;
    const soft_lookup_t lookup = soft_lookup(soft, 0.0f);
    const vec3f_t middle = scaled(vec3f_sub(work.center, soft.low), 1.0f / soft.step);
    const float size2 = vec3f_dot(work.half, work.half) / (soft.step * soft.step);
    std::array<float, GROUND_SIZE> places[2];
    for (size_t i = 0; i < GROUND_SIZE; ++i) places[0][i] = ground_place(lookup.spread[0], i), places[1][i] = ground_place(lookup.spread[1], i);
    // the light gets weaker with the 4th power of the distance from the meshes. where the places are far apart, an average of it
    // would be too much, so the averages are those of what it would be without that
    const auto falloff = [&](const size_t x, const size_t z) {
        const float off_x = places[0][x] - middle.x, off_z = places[1][z] - middle.z, distance2 = 1.0f + (off_x * off_x + off_z * off_z) / size2;
        return distance2 * distance2;
    };

    // the last of the 4 numbers is how much the others count. infinitely far away, at the border, there is no light, and it
    // doesn't count
    std::vector<float> seen(GROUND_PLACES * 4), smooth(GROUND_PLACES * 4), out(GROUND_PLACES * 4), near_light(GROUND_PLACES);
    const auto for_places = [&](const auto &what) {
        pool->parallel_for(GROUND_SIZE - 2, [&](const size_t row, unsigned) {
            for (size_t x = 1; x + 1 < GROUND_SIZE; ++x) what(x, row + 1);
        });
    };
    for_places([&](const size_t x, const size_t z) {
        const size_t place = z * GROUND_SIZE + x;
        const uint32_t *hits = &work.ground_hits[place * GROUND_RAYS];
        const float *nearness = &work.ground_nearness[place * GROUND_RAYS];
        __m128 sum = _mm_setzero_ps(), near = _mm_setzero_ps();
        for (size_t r = 0; r < GROUND_RAYS && hits[r] != nothing; ++r) {
            const __m128 light = _mm_loadu_ps(&given[size_t{hits[r]} * 4]);
            sum = _mm_add_ps(sum, light);
            near = _mm_fmadd_ps(light, _mm_set1_ps(nearness[r]), near);
        }
        const auto all_colors = [](const __m128 v) { return _mm_cvtss_f32(_mm_dp_ps(v, _mm_set1_ps(1.0f), 0x71)); };
        if (const float light = all_colors(sum); light > 0.0f) near_light[place] = all_colors(near) / light;
        const float *weights = &work.ground_weights[place * 4];
        _mm_storeu_ps(&seen[place * 4], _mm_mul_ps(sum, _mm_set1_ps(weights[0] * weights[1] * falloff(x, z))));
        seen[place * 4 + 3] = weights[1];
    });
    const auto average = [&](const std::vector<float> &from, std::vector<float> *to, const size_t stride, const float middle_counts, const float least, const auto &fade_of) {
        for_places([&](const size_t x, const size_t z) {
            const float fade = fade_of(x, z);
            __m128 sum = _mm_setzero_ps();
            for (size_t i = 0; i < 9; ++i) {
                // below 0 it wraps around to a big number
                const size_t there_x = x + (i % 3) * stride - stride, there_z = z + (i / 3) * stride - stride;
                if (there_x >= GROUND_SIZE || there_z >= GROUND_SIZE) continue;
                const float off_x = places[0][there_x] - places[0][x], off_z = places[1][there_z] - places[1][z];
                const float more = (i % 3 == 1 ? middle_counts : 1.0f) * (i / 3 == 1 ? middle_counts : 1.0f);
                const float counts = more * std::max(1.0f - std::sqrt(off_x * off_x + off_z * off_z) * fade, least);
                sum = _mm_fmadd_ps(_mm_loadu_ps(&from[(there_z * GROUND_SIZE + there_x) * 4]), _mm_set1_ps(counts), sum);
            }
            _mm_storeu_ps(&(*to)[(z * GROUND_SIZE + x) * 4], sum);
        });
    };
    // the rays of 3 x 3 places next to each other all go in other directions
    average(seen, &smooth, 1, MIDDLE, LEAST, [&](const size_t x, const size_t z) { return near_light[z * GROUND_SIZE + x] * (1.0f / LIGHT_REACH); });
    average(smooth, &seen, GROUND_STRIDE, 1.0f, 0.0f, [&](const size_t x, const size_t z) {
        float nearness = 0.0f, found = 0.0f;
        for (size_t i = 0; i < 9; ++i) {
            const float *weights = &work.ground_weights[((z - 1 + i / 3) * GROUND_SIZE + x - 1 + i % 3) * 4];
            nearness += weights[2];
            found += weights[3];
        }
        return nearness / (std::max(found, 1.0f) * GROUND_REACH);
    });
    for_places([&](const size_t x, const size_t z) {
        const size_t place = z * GROUND_SIZE + x;
        const float counts = seen[place * 4 + 3];
        if (!(counts > 0.0f)) return;
        for (size_t c = 0; c < 3; ++c) out[place * 4 + c] = seen[place * 4 + c] / (counts * falloff(x, z));
    });
    return out;
}

/**
 * @brief numbers for the 5 normals of a place: the red, green and blue light of the sides, how much of what is around them
 *        gives it, and the light that the ground gives back of what it gets from the sides
 */
struct seen_t {
    float numbers[SOFT_NORMALS][8];
};
constexpr size_t SEEN = 7; // the last one isn't used

/**
 * @brief the same for all normals: start and slope of each of the numbers, see soft_fit()
 */
struct seen_form_t {
    alignas(32) float numbers[8][4];
};

/**
 * @brief the red, green and blue light that gets to a place, for every normal
 */
struct bounced_light_t {
    soft_fit_t colors[3] = {};
};

/**
 * @brief the light every side gives back: what it has of its own, and its color times what it gets from the environment and
 *        from other sides so far
 * @return 4 numbers per side, the last one is how much it counts. there are some more for what else rays hit, they are black
 */
std::vector<float> light_of_sides(const soft_shadows_t &soft, thread_pool_t *pool) {
    const soft_shadows_work_t &work = *soft.work;
    const size_t sides = work.sides.size();
    const soft_lookup_t lookup = soft_lookup(soft, 0.0f);
    const __m256 turn_cos = _mm256_set1_ps(std::cos(work.turn)), turn_sin = _mm256_set1_ps(std::sin(work.turn));
    std::vector<float> given((sides + OTHER_HITS + (work.ground_hits ? GROUND_PLACES : 0)) * 4, 0.0f);
    constexpr size_t BLOCK = 512;
    pool->parallel_for((sides + BLOCK - 1) / BLOCK, [&](const size_t block, unsigned) {
        for (size_t first = block * BLOCK; first < std::min((block + 1) * BLOCK, sides); first += 8) {
            constexpr size_t NUMBERS = 12;
            alignas(32) float in[NUMBERS][8] = {};
            const size_t lanes = std::min<size_t>(sides - first, 8);
            for (size_t i = 0; i < lanes; ++i) {
                const soft_side_t &s = work.sides[first + i];
                const float numbers[NUMBERS] = {s.place.x, s.place.y, s.place.z, s.normal.x, s.normal.y, s.normal.z, s.color.x, s.color.y, s.color.z, s.light.x, s.light.y, s.light.z};
                for (size_t k = 0; k < NUMBERS; ++k) in[k][i] = numbers[k];
            }
            __m256 v[NUMBERS];
            for (size_t k = 0; k < NUMBERS; ++k) v[k] = _mm256_load_ps(in[k]);
            const __m256 *n = v + 3, *color = v + 6, *light = v + 9;

            // it is looked up like pbr_shade() does that
            const __m256 sign = _mm256_set1_ps(-0.0f), zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
            const __m256 off = _mm256_add_ps(_mm256_andnot_ps(sign, n[0]), _mm256_add_ps(_mm256_andnot_ps(sign, n[1]), _mm256_andnot_ps(sign, n[2])));
            const soft_places8_t at = soft_places(lookup, _mm256_fmadd_ps(n[0], off, v[0]), _mm256_fmadd_ps(n[1], off, v[1]), _mm256_fmadd_ps(n[2], off, v[2]));
            const auto towards = [&](const __m256 *l) {
                return _mm256_fmadd_ps(l[1], n[0], _mm256_fmadd_ps(l[2], n[1], _mm256_fmadd_ps(l[3], n[2], l[0])));
            };
            const __m256 share = towards(soft_shadows_at(lookup, at).shares[0]);
            const __m256 open = _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(share, zero), one), _mm256_set1_ps(work.brightness));
            const rgb8_t around = environment_irradiance(work.environment, _mm256_fmsub_ps(turn_cos, n[0], _mm256_mul_ps(turn_sin, n[2])), n[1], _mm256_fmadd_ps(turn_cos, n[2], _mm256_mul_ps(turn_sin, n[0])));
            __m256 gets[3] = {_mm256_mul_ps(around.r, open), _mm256_mul_ps(around.g, open), _mm256_mul_ps(around.b, open)};
            if (lookup.bounced) {
                const soft_bounced8_t bounced = soft_bounced_at(lookup, at);
                for (size_t c = 0; c < 3; ++c) gets[c] = _mm256_add_ps(gets[c], _mm256_max_ps(towards(bounced.colors[c]), zero));
            }
            alignas(32) float out[3][8];
            for (size_t c = 0; c < 3; ++c) _mm256_store_ps(out[c], _mm256_fmadd_ps(gets[c], color[c], light[c]));
            for (size_t i = 0; i < lanes; ++i) {
                for (size_t c = 0; c < 3; ++c) given[(first + i) * 4 + c] = std::isfinite(out[c][i]) ? std::clamp(out[c][i], 0.0f, BRIGHTEST) : 0.0f;
                given[(first + i) * 4 + 3] = work.sides[first + i].counts;
            }
        }
    });
    return given;
}

/**
 * @brief makes the last bounce stand for all that would still come after it: each of them brings about the same share of what
 *        the one before it brought
 * @param given the light the sides give back this time, soft_shadows_work_t::given has the one before
 */
void add_rest(soft_shadows_work_t *work, std::vector<float> *given) {
    double change[3] = {};
    for (size_t i = 0; i < work->sides.size(); ++i) {
        for (size_t c = 0; c < 3; ++c) change[c] += static_cast<double>(std::fabs((*given)[i * 4 + c] - work->given[i * 4 + c]) * work->sides[i].area * work->sides[i].counts);
    }
    if (work->bounces == 1) {
        const float before[3] = {work->change.x, work->change.y, work->change.z};
        for (size_t c = 0; c < 3; ++c) {
            const float ratio = before[c] > 0.0f ? std::min(static_cast<float>(change[c]) / before[c], 0.9f) : 0.0f, more = ratio / (1.0f - ratio);
            for (size_t i = c; i < work->sides.size() * 4; i += 4) (*given)[i] = std::max((*given)[i] + ((*given)[i] - work->given[i]) * more, 0.0f);
        }
    }
    work->change = {static_cast<float>(change[0]), static_cast<float>(change[1]), static_cast<float>(change[2])};
}

/**
 * @brief adds up the light that all rays of a place bring
 */
seen_t gather(const soft_shadows_t &soft, const std::vector<float> &given, const size_t place) {
    const soft_shadows_work_t &work = *soft.work;
    const vec3f_t normal = soft_normal(work, place);
    const soft_along_t along = soft_along(normal);
    const float *directions = &work.ray_directions[set_of(point_of(soft, place)) * RAYS * 3];
    const uint32_t *hits = &work.hits[place * RAYS];
    const __m256i sides = _mm256_set1_epi32(static_cast<int>(work.sides.size())), others = _mm256_set1_epi32(static_cast<int>(work.sides.size() + OTHER_HITS - 1));
    __m256 sums[2][SOFT_NORMALS][3]; // of the sides and of the ground
    std::fill(&sums[0][0][0], &sums[0][0][0] + 2 * SOFT_NORMALS * 3, _mm256_setzero_ps());
    for (size_t r = 0; r < RAYS; r += 8) {
        const __m256i hit = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hits + r));
        const __m256 there[2] = {_mm256_castsi256_ps(_mm256_cmpgt_epi32(sides, hit)), _mm256_castsi256_ps(_mm256_cmpgt_epi32(hit, others))};
        const int any[2] = {_mm256_movemask_ps(there[0]), _mm256_movemask_ps(there[1])};
        if ((any[0] | any[1]) == 0) continue;
        __m256 two[4], colors[4];
        for (size_t i = 0; i < 4; ++i) two[i] = _mm256_set_m128(_mm_loadu_ps(&given[size_t{hits[r + i + 4]} * 4]), _mm_loadu_ps(&given[size_t{hits[r + i]} * 4]));
        soft_turn_fours(two, colors);
        const __m256 counted = _mm256_blendv_ps(counts_for(colors[3], work.place_backs[place]), colors[3], there[1]);
        for (size_t c = 0; c < 3; ++c) colors[c] = _mm256_mul_ps(colors[c], counted);
        __m256 cosines[SOFT_NORMALS];
        ray_cosines(directions + r, normal, along, cosines);
        for (size_t k = 0; k < 2; ++k) {
            if (any[k] == 0) continue;
            for (size_t n = 0; n < SOFT_NORMALS; ++n) {
                const __m256 counts = _mm256_and_ps(cosines[n], there[k]);
                for (size_t c = 0; c < 3; ++c) sums[k][n][c] = _mm256_fmadd_ps(counts, colors[c], sums[k][n][c]);
            }
        }
    }
    // a quarter of the rays would be the sum of the cosines of all of them
    constexpr float PER_RAY = 4.0f / static_cast<float>(RAYS);
    seen_t out;
    for (size_t n = 0; n < SOFT_NORMALS; ++n) {
        for (size_t c = 0; c < 3; ++c) {
            out.numbers[n][c] = sum_of(sums[0][n][c]);
            out.numbers[n][4 + c] = sum_of(sums[1][n][c]) * PER_RAY;
        }
        out.numbers[n][3] = work.weights[place * 8 + n];
    }
    return out;
}

seen_form_t to_form(const vec3f_t normal, const seen_t &seen) {
    seen_form_t out{};
    for (size_t c = 0; c < SEEN; ++c) {
        float v[SOFT_NORMALS];
        for (size_t n = 0; n < SOFT_NORMALS; ++n) v[n] = seen.numbers[n][c];
        const float most = 1.5f * *std::max_element(v, v + SOFT_NORMALS);
        const soft_fit_t fit = soft_fit(normal, v, -most, most);
        const float numbers[4] = {fit.start, fit.slope.x, fit.slope.y, fit.slope.z};
        std::copy(numbers, numbers + 4, out.numbers[c]);
    }
    return out;
}

seen_t from_form(const vec3f_t normal, const seen_form_t &form) {
    const soft_along_t along = soft_along(normal);
    const vec3f_t middle = scaled(normal, SOFT_TILT_COS), first = scaled(along.first, SOFT_TILT_SIN), second = scaled(along.second, SOFT_TILT_SIN);
    const vec3f_t normals[SOFT_NORMALS] = {normal, vec3f_add(middle, first), vec3f_sub(middle, first), vec3f_add(middle, second), vec3f_sub(middle, second)};
    seen_t out;
    for (size_t n = 0; n < SOFT_NORMALS; ++n) {
        for (size_t c = 0; c < SEEN; ++c) {
            const float *f = form.numbers[c];
            out.numbers[n][c] = std::max(f[0] + f[1] * normals[n].x + f[2] * normals[n].y + f[3] * normals[n].z, 0.0f);
        }
    }
    // the forms aren't exact. where a normal hardly sees anything it must not look as if the light came from almost nothing
    float most = 0.0f;
    for (const float *n : {out.numbers[0], out.numbers[1], out.numbers[2], out.numbers[3], out.numbers[4]}) most = std::max(most, n[3]);
    for (float *n : {out.numbers[0], out.numbers[1], out.numbers[2], out.numbers[3], out.numbers[4]}) n[3] = std::max(n[3], 0.2f * most);
    return out;
}

/**
 * @brief the light for all normals of a place: what is in the way of the light from around them gives the average of what the
 *        rays hit instead. so with nothing in the way there is only what the ground gives back
 * @param shares the first of its 5 numbers in soft_shadows_work_t::shares
 */
bounced_light_t to_light(const vec3f_t normal, const seen_t &seen, const float *shares) {
    float scales[SOFT_NORMALS];
    for (size_t n = 0; n < SOFT_NORMALS; ++n) scales[n] = seen.numbers[n][3] > 0.0f ? shares[n * 8] / seen.numbers[n][3] : 0.0f;
    bounced_light_t out;
    for (size_t c = 0; c < 3; ++c) {
        float v[SOFT_NORMALS];
        for (size_t n = 0; n < SOFT_NORMALS; ++n) v[n] = seen.numbers[n][c] * scales[n] + seen.numbers[n][4 + c];
        const float most = 1.5f * *std::max_element(v, v + SOFT_NORMALS);
        out.colors[c] = soft_fit(normal, v, -most, most);
    }
    return out;
}

/**
 * @brief the average of what a place and its neighbors see
 * @param numbers per point which of the places its first one is, SOFT_NOTHING = none
 * @param stride how many steps the neighbors are away along every axis
 */
seen_form_t average_around(const soft_shadows_t &soft, const std::vector<seen_form_t> &forms, const std::vector<uint32_t> &numbers, const size_t place, const uint32_t stride) {
    const soft_shadows_work_t &work = *soft.work;
    const vec3f_t normal = soft_normal(work, place);
    const float fade = work.weights[place * 8 + SOFT_NORMALS] * static_cast<float>(stride) * (1.0f / REACH);
    const point_t at = point_of(soft, place);
    __m256 sums[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    float weights = 0.0f;
    for (uint32_t i = 0; i < 27; ++i) {
        // -1, 0 or 1 strides along every axis. below 0 it wraps around to a big number
        const uint32_t to[3] = {i % 3, i / 3 % 3, i / 9};
        const uint32_t x = at.x + (to[0] - 1) * stride, y = at.y + (to[1] - 1) * stride, z = at.z + (to[2] - 1) * stride;
        if (x >= soft.size[0] || y >= soft.size[1] || z >= soft.size[2]) continue;
        const uint32_t there = (z * soft.size[1] + y) * soft.size[0] + x;
        const int axes = (to[0] != 1) + (to[1] != 1) + (to[2] != 1); // on which it is elsewhere
        const float near = 1.0f - std::sqrt(static_cast<float>(axes)) * fade;
        if (numbers[there] == SOFT_NOTHING || !(near > 0.0f)) continue;
        for (size_t other = numbers[there]; other < work.place_points.size() && work.place_points[other] == there; ++other) {
            const float along = vec3f_dot(normal, soft_normal(work, other));
            if (!(along > 0.0f)) continue;
            // the inside of a thin wall can face the same way
            const float alike = 1.0f - std::fabs(work.place_backs[place] - work.place_backs[other]);
            const float counts = along * near * alike * static_cast<float>(8 >> axes);
            const __m256 weight = _mm256_set1_ps(counts);
            for (size_t k = 0; k < 4; ++k) sums[k] = _mm256_fmadd_ps(_mm256_load_ps(forms[other].numbers[k * 2]), weight, sums[k]);
            weights += counts;
        }
    }
    seen_form_t out;
    // the light of the sides gets divided by how much of them there is, which has the same weights in it
    for (size_t k = 2; k < 4; ++k) sums[k] = _mm256_mul_ps(sums[k], _mm256_set1_ps(1.0f / weights));
    for (size_t k = 0; k < 4; ++k) _mm256_store_ps(out.numbers[k * 2], sums[k]);
    return out;
}

} // namespace

namespace render_detail {

size_t soft_find_sides(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    soft_shadows_work_t &work = *soft->work;
    const soft_cells_t cells(*soft);
    if (work.done == 0) {
        draw_sun(&work);
        work.first_found.assign(cells.count, SOFT_NOTHING);
    }

    // like soft_find_places(): every part has its own list, and they are added up in their order
    const size_t parts = std::min(most * SOFT_PARTS, work.parts.size() - work.done);
    std::vector<std::vector<soft_found_t<soft_surfaces_t>>> found(parts);
    if (work.numbers.size() < pool->size()) work.numbers.resize(pool->size());
    pool->parallel_for(parts, [&](const size_t number, const unsigned thread) {
        const soft_part_t &part = work.parts[work.done + number];
        const mesh_t &mesh = *work.meshes[part.mesh].mesh;
        const bool both = soft_both_sides(mesh);
        std::vector<soft_found_t<soft_surfaces_t>> &out = found[number];
        std::vector<uint32_t> &numbers = work.numbers[thread];
        if (numbers.empty()) numbers.assign(cells.count, SOFT_NOTHING);
        look_t look(mesh);
        walk_cells(*soft, part, [&](const cut_piece_t &cut) {
            const soft_piece_t &piece = cut.piece;
            vec3f_t color, glow;
            if (!look.at(piece, &color, &glow)) return;
            const auto light = [&](const vec3f_t normal) { return scaled(vec3f_add(glow, vec3f_mul(color, direct_light(*soft, piece.place, normal))), piece.area); };
            soft_surfaces_t surface = {piece.area, scaled(piece.place, piece.area), scaled(piece.normal, piece.area), scaled(piece.flat, piece.area), scaled(color, piece.area), {light(piece.normal)}, cut.low, cut.high};
            if (vec3f_dot(piece.flat, piece.normal) < 0.0f) surface.flat = scaled(surface.flat, -1.0f);
            if (both) surface.light[1] = light(scaled(piece.normal, -1.0f));
            // those with two sides stay apart
            soft_sums(&numbers, &out, cut.cell, soft_facing(piece.normal) + (both ? OPEN : 0)).add(surface);
        });
        for (const soft_found_t<soft_surfaces_t> &f : out) numbers[f.number] = SOFT_NOTHING;
    });
    for (const std::vector<soft_found_t<soft_surfaces_t>> &part : found) {
        for (const soft_found_t<soft_surfaces_t> &f : part) soft_sums(&work.first_found, &work.found, f.number, f.facing).add(f.sums);
    }
    work.done += parts;
    if (work.done < work.parts.size()) return most;

    // one cell after the other. the last ones along every axis begin at the last points, they are outside like those around them
    work.marks.assign(cells.count, SOFT_OUTSIDE);
    work.cells.assign(cells.count, 0);
    std::vector<soft_surfaces_t> surfaces;
    std::vector<bool> open;
    for (uint32_t z = 0; z + 1 < soft->size[2]; ++z) {
        for (uint32_t y = 0; y + 1 < soft->size[1]; ++y) {
            for (uint32_t x = 0; x + 1 < soft->size[0]; ++x) {
                const uint32_t cell = cells.at(x, y, z);
                surfaces.clear();
                open.clear();
                for (uint32_t i = work.first_found[cell]; i != SOFT_NOTHING; i = work.found[i].next) {
                    soft_surfaces_t s = work.found[i].sums;
                    const float length = std::sqrt(vec3f_dot(s.normal, s.normal)), per_area = 1.0f / s.area;
                    if (!(length > 0.0f) || !std::isfinite(per_area)) continue;
                    s.place = scaled(s.place, per_area);
                    s.normal = scaled(s.normal, 1.0f / length);
                    s.color = scaled(s.color, per_area);
                    for (vec3f_t &light : s.light) light = scaled(light, per_area);
                    surfaces.push_back(s);
                    open.push_back(work.found[i].facing >= OPEN);
                }
                work.cells[cell] = static_cast<uint32_t>(work.plane_sides.size());
                work.marks[cell] = static_cast<uint8_t>(surfaces.size());
                for (size_t i = 0; i < surfaces.size(); ++i) {
                    const soft_surfaces_t &s = surfaces[i];
                    work.planes.insert(work.planes.end(), {s.normal.x, s.normal.y, s.normal.z, vec3f_dot(s.normal, s.place)});
                    const float covered = covered_by(surfaces, i, {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
                    soft_extent_t extent = {{s.low.x - EDGE, s.low.y - EDGE, s.low.z - EDGE, 0.0f}, {s.high.x + EDGE, s.high.y + EDGE, s.high.z + EDGE, covered}};
                    const uint32_t axis = soft_facing(s.normal) / 2;
                    extent.low[axis] = -INFINITY;
                    extent.high[axis] = INFINITY;
                    work.extents.push_back(extent);
                    work.plane_sides.push_back(static_cast<uint32_t>(work.sides.size() * 2 + open[i]));
                    work.sides.push_back({s.area, s.place, s.normal, s.color, s.light[0], 1.0f});
                    if (open[i]) work.sides.push_back({s.area, s.place, scaled(s.normal, -1.0f), s.color, s.light[1], BACK_COUNTS});
                }
            }
        }
    }
    work.planes.resize(work.planes.size() + 12, 0.0f); // rays get tested against 4 of them at a time
    work.first_found = {};
    work.found = {};
    work.numbers = {};
    work.sun_depth = {};
    work.stage = SOFT_HITS;
    work.done = 0;
    return parts / SOFT_PARTS + 1;
}

std::vector<uint8_t> soft_free_ways(const soft_shadows_t &soft, thread_pool_t *pool) {
    const soft_cells_t cells(soft);
    constexpr uint8_t FAR = 254;
    std::vector<uint8_t> out(size_t{cells.count} * 4 + 3, FAR); // look_up() reads 4 of them at a time
    const ptrdiff_t row = cells.row, layer = cells.layer, last = row - 2;
    const uint32_t rows = soft.size[1] - 1, layers = soft.size[2] - 1;
    pool->parallel_for(4, [&](const size_t way, unsigned) {
        uint8_t *free = &out[way * cells.count];
        for (size_t i = 0; i < cells.count; ++i) {
            if (const uint8_t mark = soft.work->marks[i]; mark != 0 && mark != SOFT_OUTSIDE) free[i] = 0;
        }
        // a cube is as big as the smallest of those that begin at the 7 cells ahead, and one more
        const ptrdiff_t along_x = way & 1 ? -1 : 1, along_z = way & 2 ? -layer : layer;
        for (uint32_t i = 0; i < rows * layers; ++i) {
            const uint32_t z = i / rows;
            uint8_t *cell = &free[cells.at(0, rows - 1 - i % rows, way & 2 ? z : layers - 1 - z)];
            for (const ptrdiff_t ahead : {row, along_z, row + along_z}) {
                const uint8_t *there = cell + ahead;
                for (ptrdiff_t x = 0; x < last; ++x) cell[x] = std::min<uint8_t>(cell[x], static_cast<uint8_t>(std::min(there[x], there[x + along_x]) + 1));
            }
            for (ptrdiff_t n = 0; n < last; ++n) {
                const ptrdiff_t x = way & 1 ? n : last - 1 - n;
                cell[x] = std::min<uint8_t>(cell[x], static_cast<uint8_t>(cell[x + along_x] + 1));
            }
        }
    });
    return out;
}

size_t soft_find_hits(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    soft_shadows_work_t &work = *soft->work;
    // those of the grid, then those on the ground, which count as often as they have more rays
    constexpr size_t MORE = GROUND_RAYS / RAYS;
    const size_t places = work.place_points.size(), ground_places = std::isfinite(soft->ground) ? GROUND_PLACES : 0, all = places + ground_places * MORE;
    if (work.done == 0) {
        work.rays = make_rays(soft_cells_t(*soft));
        work.ray_directions.resize(work.rays.size() * 3);
        for (size_t i = 0; i < work.rays.size(); ++i) {
            const vec3f_t d = work.rays[i].direction;
            float *at = &work.ray_directions[i / RAYS * RAYS * 3 + i % RAYS];
            at[0] = d.x;
            at[RAYS] = d.y;
            at[RAYS * 2] = d.z;
            work.ray_lots.push_back(soft_lot(i / RAYS, i % RAYS));
        }
        for (const soft_side_t &s : work.sides) work.counts.push_back(s.counts);
        work.counts.resize(work.sides.size() + OTHER_HITS, 0.0f);
        work.hits.reset(new uint32_t[places * RAYS]);
        work.weights.assign(places * 8, 0.0f);
        if (ground_places > 0) {
            for (size_t i = 0; i < 2; ++i) work.ground_rays[i] = make_ground_rays(GROUND_RAYS >> i);
            work.ground_hits.reset(new uint32_t[ground_places * GROUND_RAYS]);
            work.ground_nearness.reset(new float[ground_places * GROUND_RAYS]);
            work.ground_weights.resize(ground_places * 4);
            work.free_ways = soft_free_ways(*soft, pool);
        }
    }
    constexpr size_t BLOCK = 512; // about as much as a direction
    const size_t blocks = std::min(most, (all - work.done + BLOCK - 1) / BLOCK);
    pool->parallel_for(blocks, [&](const size_t block, unsigned) {
        const size_t first = work.done + block * BLOCK, last = std::min(first + BLOCK, all);
        const auto on_ground = [&](const size_t number) { return (std::max(number, places) - places + MORE - 1) / MORE; };
        if (first < places) send_rays(soft, first, std::min(last, places));
        if (last > places) send_ground_rays(soft, on_ground(first), on_ground(last));
    });
    work.done = std::min(work.done + blocks * BLOCK, all);
    if (work.done < all) return blocks;

    work.rays = {};
    for (std::vector<float> &rays : work.ground_rays) rays = {};
    work.ray_lots = {};
    work.planes = {};
    work.extents = {};
    work.plane_sides = {};
    work.counts = {};
    work.marks = {};
    work.cells = {};
    work.free_ways = {};
    work.stage = SOFT_BOUNCES;
    work.done = 0;
    return blocks;
}

size_t soft_bounce(soft_shadows_t *soft, thread_pool_t *pool) {
    soft_shadows_work_t &work = *soft->work;
    const size_t places = work.place_points.size();
    std::vector<float> given = light_of_sides(*soft, pool);
    if (work.given.empty()) work.given.assign(given.size(), 0.0f);
    add_rest(&work, &given);
    if (work.ground_hits) {
        std::vector<float> light = light_on_ground(*soft, given, pool);
        const float colors[3] = {work.ground_color.x, work.ground_color.y, work.ground_color.z};
        float *back = &given[(work.sides.size() + OTHER_HITS) * 4];
        for (size_t i = 0; i < light.size(); ++i) back[i] = i % 4 < 3 ? light[i] * colors[i % 4] : 1.0f;
        if (work.bounces == 1) soft->ground_bounced.swap(light);
    }

    constexpr size_t BLOCK = 256;
    const size_t blocks = (places + BLOCK - 1) / BLOCK;
    const auto for_places = [&](const auto &what) {
        pool->parallel_for(blocks, [&](const size_t block, unsigned) {
            for (size_t p = block * BLOCK; p < std::min((block + 1) * BLOCK, places); ++p) {
                if (work.place_points[p] != SOFT_NOTHING) what(p);
            }
        });
    };
    std::vector<bounced_light_t> lights(places);
    const auto finish = [&](const size_t p, const seen_t &seen) { lights[p] = to_light(soft_normal(work, p), seen, &work.shares[p / 8 * SOFT_NORMALS * 8 + p % 8]); };
    if (work.bounces > 1) {
        for_places([&](const size_t p) { finish(p, gather(*soft, given, p)); });
    } else {
        // the last one is what can be seen, so it gets smoother
        std::vector<seen_form_t> forms(places);
        for_places([&](const size_t p) { forms[p] = to_form(soft_normal(work, p), gather(*soft, given, p)); });
        std::vector<uint32_t> numbers(soft->points.size() / SOFT_POINT_NUMBERS, SOFT_NOTHING);
        soft_for_points(work, pool, [&](const size_t first, size_t) { numbers[work.place_points[first]] = static_cast<uint32_t>(first); });
        std::vector<seen_form_t> averages(places);
        for (uint32_t i = 0; i < AVERAGES; ++i) {
            for_places([&](const size_t p) { averages[p] = average_around(*soft, forms, numbers, p, 1u << i); });
            forms.swap(averages);
        }
        for_places([&](const size_t p) { finish(p, from_form(soft_normal(work, p), forms[p])); });
    }

    soft->bounced.assign(soft->points.size() / SOFT_POINT_NUMBERS * SOFT_BOUNCED_NUMBERS, 0.0f);
    soft_for_points(work, pool, [&](const size_t first, const size_t count) {
        vec3f_t normals[SOFT_GROUPS];
        for (size_t i = 0; i < count; ++i) normals[i] = soft_normal(work, first + i);
        float *out = &soft->bounced[work.place_points[first] * SOFT_BOUNCED_NUMBERS];
        for (size_t c = 0; c < 3; ++c, out += 4) {
            soft_fit_t fits[SOFT_GROUPS];
            for (size_t i = 0; i < count; ++i) fits[i] = lights[first + i].colors[c];
            const soft_fit_t fit = soft_join(fits, normals, &work.place_weights[first], count);
            const float numbers[4] = {fit.start, fit.slope.x, fit.slope.y, fit.slope.z};
            std::copy(numbers, numbers + 4, out);
        }
    });
    soft_fill_points<SOFT_BOUNCED_NUMBERS>(*soft, &soft->bounced, pool);
    work.given.swap(given);
    if (--work.bounces == 0) work.stage = SOFT_DONE;
    return 1 + places / 4096;
}

void soft_guess_bounces(soft_shadows_t *soft, thread_pool_t *pool) {
    soft_shadows_work_t &work = *soft->work;
    constexpr size_t BLOCK = 64;
    draw_sun(&work);
    work.sides.assign(work.samples.size(), {});
    const size_t blocks = (work.sides.size() + BLOCK - 1) / BLOCK;
    pool->parallel_for(blocks, [&](const size_t block, unsigned) {
        std::unique_ptr<look_t> look;
        for (size_t i = block * BLOCK; i < std::min((block + 1) * BLOCK, work.sides.size()); ++i) {
            const soft_piece_t &piece = work.samples[i];
            const mesh_t &mesh = *work.meshes[piece.mesh].mesh;
            if (!look || &look->mesh != &mesh) look.reset(new look_t(mesh));
            vec3f_t color, glow;
            if (!look->at(piece, &color, &glow)) continue;
            work.sides[i] = {piece.area, piece.place, piece.normal, color, vec3f_add(glow, vec3f_mul(color, direct_light(*soft, piece.place, piece.normal))), 1.0f};
        }
    });
    // what soft->bounced has so far isn't light, it says how much surfaces are in the way
    std::vector<float> in_way;
    in_way.swap(soft->bounced);
    const std::vector<float> given = light_of_sides(*soft, pool);
    in_way.swap(soft->bounced);

    // a surface is seen by all others as much as it sees them. so what is in the way of the light is on average what all of them
    // give back, each as much as others are in its own way, and of that light the same part goes on to the next ones every time.
    // the ground sees the rest of them, if they face down
    struct sums_t {
        float seen = 0.0f, from_ground = 0.0f;
        vec3f_t light = {}, goes_on = {}, light_down = {};
    };
    std::vector<sums_t> sums(blocks + 1); // and all of them
    const soft_lookup_t lookup = soft_lookup(*soft, 0.0f);
    pool->parallel_for(blocks, [&](const size_t block, unsigned) {
        sums_t &sum = sums[block];
        for (size_t first = block * BLOCK; first < std::min((block + 1) * BLOCK, work.sides.size()); first += 8) {
            const size_t lanes = std::min<size_t>(work.sides.size() - first, 8);
            alignas(32) float in[6][8] = {}, out[8];
            for (size_t i = 0; i < lanes; ++i) {
                const vec3f_t p = work.sides[first + i].place, n = work.sides[first + i].normal;
                const float off = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z); // like pbr_shade()
                const float numbers[6] = {p.x + n.x * off, p.y + n.y * off, p.z + n.z * off, n.x, n.y, n.z};
                for (size_t k = 0; k < 6; ++k) in[k][i] = numbers[k];
            }
            const soft_bounced8_t at = soft_bounced_at(lookup, soft_places(lookup, _mm256_load_ps(in[0]), _mm256_load_ps(in[1]), _mm256_load_ps(in[2])));
            const __m256 *b = at.colors[0]; // all three are the same
            const __m256 share = _mm256_fmadd_ps(b[1], _mm256_load_ps(in[3]), _mm256_fmadd_ps(b[2], _mm256_load_ps(in[4]), _mm256_fmadd_ps(b[3], _mm256_load_ps(in[5]), b[0])));
            _mm256_store_ps(out, _mm256_min_ps(_mm256_max_ps(share, _mm256_setzero_ps()), _mm256_set1_ps(1.0f)));
            for (size_t i = 0; i < lanes; ++i) {
                const soft_side_t &side = work.sides[first + i];
                const float *g = &given[(first + i) * 4];
                const vec3f_t light = {g[0], g[1], g[2]};
                const float seen = side.area * out[i], from_ground = side.area * (1.0f - out[i]) * 0.5f * (1.0f - side.normal.y);
                sum.seen += seen;
                sum.light = vec3f_add(sum.light, scaled(light, seen));
                sum.goes_on = vec3f_add(sum.goes_on, scaled(side.color, seen * out[i]));
                sum.from_ground += from_ground;
                sum.light_down = vec3f_add(sum.light_down, scaled(light, from_ground));
            }
        }
    });
    sums_t &all = sums[blocks];
    for (size_t i = 0; i < blocks; ++i) {
        all.seen += sums[i].seen;
        all.light = vec3f_add(all.light, sums[i].light);
        all.goes_on = vec3f_add(all.goes_on, sums[i].goes_on);
        all.from_ground += sums[i].from_ground;
        all.light_down = vec3f_add(all.light_down, sums[i].light_down);
    }
    // the light of all bounces together, if the first one brings 1
    const auto bounces = [&](const float goes_on) {
        const float share = all.seen > 0.0f ? goes_on / all.seen : 0.0f;
        float sum = 0.0f, light = 1.0f;
        for (uint32_t i = 0; i < work.bounces; ++i, light *= share) sum += light;
        return sum;
    };
    const vec3f_t factor = {bounces(all.goes_on.x), bounces(all.goes_on.y), bounces(all.goes_on.z)};

    const vec3f_t mean = all.seen > 0.0f ? vec3f_mul(scaled(all.light, 1.0f / all.seen), factor) : vec3f_t{};
    const __m256 red_green = _mm256_setr_ps(mean.x, mean.x, mean.x, mean.x, mean.y, mean.y, mean.y, mean.y);
    pool->parallel_for(soft->size[2], [&](const size_t z, unsigned) {
        const size_t layer = soft->bounced.size() / soft->size[2];
        for (float *point = &soft->bounced[z * layer], *end = point + layer; point < end; point += SOFT_BOUNCED_NUMBERS) {
            _mm256_storeu_ps(point, _mm256_mul_ps(_mm256_loadu_ps(point), red_green));
            _mm_storeu_ps(point + 8, _mm_mul_ps(_mm_loadu_ps(point + 8), _mm_set1_ps(mean.z)));
        }
    });

    if (!lookup.ground) return;
    const vec3f_t below = all.from_ground > 0.0f ? vec3f_mul(scaled(all.light_down, 1.0f / all.from_ground), factor) : vec3f_t{};
    soft->ground_bounced.resize(GROUND_PLACES * 4);
    pool->parallel_for(GROUND_SIZE, [&](const size_t row, unsigned) {
        const __m256 z = _mm256_set1_ps(ground_place(lookup.spread[1], row)), one = _mm256_set1_ps(1.0f);
        float *out = &soft->ground_bounced[row * GROUND_SIZE * 4];
        for (size_t first = 0; first < GROUND_SIZE; first += 8) {
            alignas(32) float x[8], share[8];
            for (size_t i = 0; i < 8; ++i) x[i] = ground_place(lookup.spread[0], first + i);
            // where hardly any light gets to there is hardly any for the surfaces above it either
            const __m256 open = soft_shadows_on_ground(lookup, work.ground_open.data(), _mm256_load_ps(x), z);
            _mm256_store_ps(share, _mm256_mul_ps(_mm256_sub_ps(one, open), open));
            for (size_t i = 0; i < 8; ++i, out += 4) _mm_storeu_ps(out, _mm_mul_ps(_mm_setr_ps(below.x, below.y, below.z, 0.0f), _mm_set1_ps(share[i])));
        }
    });
}

} // namespace render_detail

} // namespace openrast
