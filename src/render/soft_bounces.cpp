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

// the surfaces in a cell count as a piece of a plane. it goes this far beyond the cell, in steps of the grid, so that there are
// no gaps to the next ones
constexpr float SLACK = 0.25f;
// surfaces that a ray meets from behind are in its way from this distance on, in steps: points right behind a surface belong
// to what is in front of it
constexpr float BACK = 1.0f;
// the two sides of an open surface are equally far away, but what a ray sees is the one that faces it
constexpr float SAME = 0.01f;
// see soft_side_t::counts
constexpr float BACK_COUNTS = 0.1f;

// the places take the average of what their neighbors see: first of those next to them, then of those 2 steps away. the sets
// of rays repeat every 3 steps, so all of them are in it
constexpr uint32_t AVERAGES = 2;
// neighbors count until they are so many times as far away as the things that the place sees: close to those the light is
// another one a step further, far from them it isn't
constexpr float REACH = 2.0f;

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
    const auto wrap = [](const float c, const int32_t size) {
        const float inside = c - std::floor(c); // nan for what isn't a finite number
        return inside >= 0.0f ? std::min(static_cast<int32_t>(inside * static_cast<float>(size)), size - 1) : 0;
    };
    const int32_t width = t.level_width[level], height = t.level_height[level];
    return t.texels[static_cast<size_t>(t.level_offset[level]) + static_cast<size_t>(wrap(uv.y, height)) * static_cast<size_t>(width) + static_cast<size_t>(wrap(uv.x, width))];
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
            const auto texel = [](const float v) { return static_cast<size_t>(std::clamp(v, 0.0f, static_cast<float>(SOFT_MAP_SIZE - 1))); };
            if (work.sun_depth[texel(at.y) * SOFT_MAP_SIZE + texel(at.x)] < at.z - 2.0f * work.sun_view.bias) continue;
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

// what a ray can hit besides a side, these come after the last one
enum other_hit_t : uint32_t {
    HIT_NOTHING, // or the back of a closed mesh: then the place lies in it
    HIT_GROUND,
    OTHER_HITS,
};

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

    const auto dot = [](const __m128 *v, const vec3f_t w) {
        return _mm_fmadd_ps(v[0], _mm_set1_ps(w.x), _mm_fmadd_ps(v[1], _mm_set1_ps(w.y), _mm_mul_ps(v[2], _mm_set1_ps(w.z))));
    };
    for (size_t set = 0; set < SETS; ++set) {
        // one ray after the other from all places, they go through cells next to each other
        for (size_t r = 0; r < RAYS; ++r) {
            const soft_ray_t &ray = work.rays[set * RAYS + r];
            const vec3f_t d = ray.direction;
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
                    const __m128 enter = _mm_set1_ps(ray.enter[s] - SLACK), leave = _mm_set1_ps(ray.enter[s + 1] + SLACK);
                    for (uint32_t i = 0; i < count; i += 4) {
                        // the normals and distances of 4 planes, from one after the other to all x, all y ...
                        const auto plane = [&](const size_t k) { return _mm_loadu_ps(&work.planes[(first + i + k) * 4]); };
                        __m128 v[4] = {plane(0), plane(1), plane(2), plane(3)};
                        _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
                        const __m128 towards = dot(v, d);
                        const __m128 far = _mm_div_ps(_mm_sub_ps(v[3], dot(v, from.place)), towards);
                        const __m128 is_back = _mm_cmpgt_ps(towards, _mm_setzero_ps());
                        const __m128 least = _mm_max_ps(enter, _mm_and_ps(is_back, _mm_set1_ps(BACK)));
                        int inside = _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(far, least), _mm_cmple_ps(far, leave))) & ((1 << std::min(count - i, 4u)) - 1);
                        if (inside == 0) continue;
                        const int backs = _mm_movemask_ps(is_back);
                        alignas(16) float distances[4];
                        _mm_store_ps(distances, _mm_add_ps(far, _mm_and_ps(is_back, _mm_set1_ps(SAME))));
                        for (; inside != 0; inside &= inside - 1) {
                            const auto lane = static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned>(inside)));
                            if (!(distances[lane] < closest)) continue;
                            closest = distances[lane];
                            hit = (backs >> lane) & 1 ? sides + HIT_NOTHING : first + i + lane;
                        }
                    }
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
            const uint32_t *hits = &work.hits[from.number * RAYS];
            __m256 sums[SOFT_NORMALS];
            std::fill(std::begin(sums), std::end(sums), _mm256_setzero_ps());
            for (size_t r = 0; r < RAYS; r += 8) {
                const __m256i hit = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hits + r));
                __m256 count = _mm256_castsi256_ps(simd::load8(work.counts.data(), hit));
                const __m256 there = _mm256_castsi256_ps(_mm256_cmpeq_epi32(hit, _mm256_set1_epi32(static_cast<int>(sides + HIT_GROUND))));
                if (_mm256_movemask_ps(there) != 0) {
                    // the ground gives less back where it gets less: what is missing there counts as black
                    const auto axis = [&](const size_t a) { return _mm256_and_ps(_mm256_loadu_ps(directions + a * RAYS + r), there); };
                    const __m256 down = _mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), axis(1)), _mm256_set1_ps(1e-3f));
                    const __m256 far = _mm256_div_ps(_mm256_set1_ps(std::max(from.place.y - ground, 0.0f)), down);
                    const __m256 given = soft_shadows_on_ground(lookup, lookup.ground, _mm256_fmadd_ps(axis(0), far, _mm256_set1_ps(from.place.x)), _mm256_fmadd_ps(axis(2), far, _mm256_set1_ps(from.place.z)));
                    count = _mm256_blendv_ps(count, _mm256_sub_ps(_mm256_set1_ps(1.0f), given), there);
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
 * @brief numbers for the 5 normals of a place: red, green and blue light, and how much of what is around them gives it
 */
struct seen_t {
    alignas(16) float numbers[SOFT_NORMALS][4];
};

/**
 * @brief the same for all normals: start and slope of each of the 4, see soft_fit()
 */
struct seen_form_t {
    alignas(32) float numbers[4][4];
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
 * @return 4 numbers per side, multiplied with how much it counts. there are some more for the other hits, they are black
 */
std::vector<float> light_of_sides(const soft_shadows_t &soft, thread_pool_t *pool) {
    const soft_shadows_work_t &work = *soft.work;
    const size_t sides = work.sides.size();
    const soft_lookup_t lookup = soft_lookup(soft, 0.0f);
    const __m256 turn_cos = _mm256_set1_ps(std::cos(work.turn)), turn_sin = _mm256_set1_ps(std::sin(work.turn));
    std::vector<float> given((sides + OTHER_HITS) * 4, 0.0f);
    constexpr size_t BLOCK = 512;
    pool->parallel_for((sides + BLOCK - 1) / BLOCK, [&](const size_t block, unsigned) {
        for (size_t first = block * BLOCK; first < std::min((block + 1) * BLOCK, sides); first += 8) {
            constexpr size_t NUMBERS = 13;
            alignas(32) float in[NUMBERS][8] = {};
            const size_t lanes = std::min<size_t>(sides - first, 8);
            for (size_t i = 0; i < lanes; ++i) {
                const soft_side_t &s = work.sides[first + i];
                const float numbers[NUMBERS] = {s.place.x, s.place.y, s.place.z, s.normal.x, s.normal.y, s.normal.z, s.color.x, s.color.y, s.color.z, s.light.x, s.light.y, s.light.z, s.counts};
                for (size_t k = 0; k < NUMBERS; ++k) in[k][i] = numbers[k];
            }
            __m256 v[NUMBERS];
            for (size_t k = 0; k < NUMBERS; ++k) v[k] = _mm256_load_ps(in[k]);
            const __m256 *n = v + 3, *color = v + 6, *light = v + 9, counts = v[12];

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
            for (size_t c = 0; c < 3; ++c) _mm256_store_ps(out[c], _mm256_mul_ps(_mm256_fmadd_ps(gets[c], color[c], light[c]), counts));
            for (size_t i = 0; i < lanes; ++i) {
                for (size_t c = 0; c < 3; ++c) given[(first + i) * 4 + c] = std::isfinite(out[c][i]) ? std::clamp(out[c][i], 0.0f, BRIGHTEST) : 0.0f;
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
        for (size_t c = 0; c < 3; ++c) change[c] += static_cast<double>(std::fabs((*given)[i * 4 + c] - work->given[i * 4 + c]) * work->sides[i].area);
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
    const __m256i sides = _mm256_set1_epi32(static_cast<int>(work.sides.size()));
    __m256 sums[SOFT_NORMALS][3];
    for (auto &colors : sums) std::fill(std::begin(colors), std::end(colors), _mm256_setzero_ps());
    for (size_t r = 0; r < RAYS; r += 8) {
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(sides, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hits + r)))) == 0) continue;
        // red, green and blue of two at a time, then all of each
        const auto two = [&](const size_t i) {
            return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(&given[size_t{hits[r + i]} * 4])), _mm_loadu_ps(&given[size_t{hits[r + i + 4]} * 4]), 1);
        };
        const __m256 c0 = two(0), c1 = two(1), c2 = two(2), c3 = two(3);
        const __m256 low01 = _mm256_unpacklo_ps(c0, c1), low23 = _mm256_unpacklo_ps(c2, c3);
        const __m256 colors[3] = {_mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(3, 2, 3, 2)),
                                  _mm256_shuffle_ps(_mm256_unpackhi_ps(c0, c1), _mm256_unpackhi_ps(c2, c3), _MM_SHUFFLE(1, 0, 1, 0))};
        __m256 cosines[SOFT_NORMALS];
        ray_cosines(directions + r, normal, along, cosines);
        for (size_t n = 0; n < SOFT_NORMALS; ++n) {
            for (size_t c = 0; c < 3; ++c) sums[n][c] = _mm256_fmadd_ps(cosines[n], colors[c], sums[n][c]);
        }
    }
    seen_t out;
    for (size_t n = 0; n < SOFT_NORMALS; ++n) {
        for (size_t c = 0; c < 3; ++c) out.numbers[n][c] = sum_of(sums[n][c]);
        out.numbers[n][3] = work.weights[place * 8 + n];
    }
    return out;
}

seen_form_t to_form(const vec3f_t normal, const seen_t &seen) {
    seen_form_t out;
    for (size_t c = 0; c < 4; ++c) {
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
        for (size_t c = 0; c < 4; ++c) {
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
 *        rays hit instead. so with nothing in the way it is 0
 * @param shares the first of its 5 numbers in soft_shadows_work_t::shares
 */
bounced_light_t to_light(const vec3f_t normal, const seen_t &seen, const float *shares) {
    float scales[SOFT_NORMALS];
    for (size_t n = 0; n < SOFT_NORMALS; ++n) scales[n] = seen.numbers[n][3] > 0.0f ? shares[n * 8] / seen.numbers[n][3] : 0.0f;
    bounced_light_t out;
    for (size_t c = 0; c < 3; ++c) {
        float v[SOFT_NORMALS];
        for (size_t n = 0; n < SOFT_NORMALS; ++n) v[n] = seen.numbers[n][c] * scales[n];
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
    __m256 sums[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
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
            const __m256 weight = _mm256_set1_ps(along * near * static_cast<float>(8 >> axes));
            for (size_t k = 0; k < 2; ++k) sums[k] = _mm256_fmadd_ps(_mm256_load_ps(forms[other].numbers[k * 2]), weight, sums[k]);
        }
    }
    seen_form_t out;
    for (size_t k = 0; k < 2; ++k) _mm256_store_ps(out.numbers[k * 2], sums[k]);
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
    std::vector<std::vector<soft_found_t<soft_side_t>>> found(parts);
    if (work.numbers.size() < pool->size()) work.numbers.resize(pool->size());
    pool->parallel_for(parts, [&](const size_t number, const unsigned thread) {
        const soft_part_t &part = work.parts[work.done + number];
        const mesh_t &mesh = *work.meshes[part.mesh].mesh;
        const bool both = soft_both_sides(mesh);
        std::vector<soft_found_t<soft_side_t>> &out = found[number];
        std::vector<uint32_t> &numbers = work.numbers[thread];
        if (numbers.empty()) numbers.assign(cells.count, SOFT_NOTHING);
        look_t look(mesh);
        soft_walk_surfaces(*soft, part, [&](const soft_piece_t &piece) {
            vec3f_t color, glow;
            if (!look.at(piece, &color, &glow)) return;
            const uint32_t cell = cells.at(static_cast<uint32_t>(piece.place.x), static_cast<uint32_t>(piece.place.y), static_cast<uint32_t>(piece.place.z));
            const auto add = [&](const vec3f_t normal, const float counts) {
                const vec3f_t light = vec3f_add(glow, vec3f_mul(color, direct_light(*soft, piece.place, normal)));
                const float a = piece.area;
                soft_sums(&numbers, &out, cell, soft_facing(normal)).add({a, scaled(piece.place, a), scaled(normal, a), scaled(color, a), scaled(light, a), counts * a});
            };
            add(piece.normal, 1.0f);
            if (both) add(scaled(piece.normal, -1.0f), BACK_COUNTS);
        });
        for (const soft_found_t<soft_side_t> &f : out) numbers[f.number] = SOFT_NOTHING;
    });
    for (const std::vector<soft_found_t<soft_side_t>> &part : found) {
        for (const soft_found_t<soft_side_t> &f : part) soft_sums(&work.first_found, &work.found, f.number, f.facing).add(f.sums);
    }
    work.done += parts;
    if (work.done < work.parts.size()) return most;

    // one cell after the other. the last ones along every axis begin at the last points, they are outside like those around them
    work.marks.assign(cells.count, SOFT_OUTSIDE);
    work.cells.assign(cells.count, 0);
    work.sides.reserve(work.found.size());
    for (uint32_t z = 0; z + 1 < soft->size[2]; ++z) {
        for (uint32_t y = 0; y + 1 < soft->size[1]; ++y) {
            for (uint32_t x = 0; x + 1 < soft->size[0]; ++x) {
                const uint32_t cell = cells.at(x, y, z);
                work.cells[cell] = static_cast<uint32_t>(work.sides.size());
                for (uint32_t i = work.first_found[cell]; i != SOFT_NOTHING; i = work.found[i].next) {
                    soft_side_t s = work.found[i].sums;
                    const float length = std::sqrt(vec3f_dot(s.normal, s.normal)), per_area = 1.0f / s.area;
                    if (!(length > 0.0f) || !std::isfinite(per_area)) continue;
                    s.place = scaled(s.place, per_area);
                    s.normal = scaled(s.normal, 1.0f / length);
                    s.color = scaled(s.color, per_area);
                    s.light = scaled(s.light, per_area);
                    s.counts *= per_area;
                    work.sides.push_back(s);
                }
                work.marks[cell] = static_cast<uint8_t>(work.sides.size() - work.cells[cell]);
            }
        }
    }
    work.first_found = {};
    work.found = {};
    work.numbers = {};
    work.sun_depth = {};
    work.stage = SOFT_HITS;
    work.done = 0;
    return parts / SOFT_PARTS + 1;
}

size_t soft_find_hits(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    soft_shadows_work_t &work = *soft->work;
    const size_t places = work.place_points.size();
    if (work.done == 0) {
        work.rays = make_rays(soft_cells_t(*soft));
        work.ray_directions.resize(work.rays.size() * 3);
        for (size_t i = 0; i < work.rays.size(); ++i) {
            const vec3f_t d = work.rays[i].direction;
            float *at = &work.ray_directions[i / RAYS * RAYS * 3 + i % RAYS];
            at[0] = d.x;
            at[RAYS] = d.y;
            at[RAYS * 2] = d.z;
        }
        // 4 of them get tested at a time
        work.planes.reserve((work.sides.size() + 3) * 4);
        for (const soft_side_t &s : work.sides) work.planes.insert(work.planes.end(), {s.normal.x, s.normal.y, s.normal.z, vec3f_dot(s.normal, s.place)});
        work.planes.resize((work.sides.size() + 3) * 4, 0.0f);
        for (const soft_side_t &s : work.sides) work.counts.push_back(s.counts);
        work.counts.resize(work.sides.size() + OTHER_HITS, 0.0f);
        work.hits.reset(new uint32_t[places * RAYS]);
        work.weights.assign(places * 8, 0.0f);
    }
    constexpr size_t BLOCK = 512; // about as much as a direction
    const size_t blocks = std::min(most, (places - work.done + BLOCK - 1) / BLOCK);
    pool->parallel_for(blocks, [&](const size_t block, unsigned) {
        const size_t first = work.done + block * BLOCK;
        send_rays(soft, first, std::min(first + BLOCK, places));
    });
    work.done = std::min(work.done + blocks * BLOCK, places);
    if (work.done < places) return blocks;

    work.rays = {};
    work.planes = {};
    work.counts = {};
    work.marks = {};
    work.cells = {};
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

} // namespace render_detail

} // namespace openrast
