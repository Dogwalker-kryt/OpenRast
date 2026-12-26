/**
 * Tests for soft shadows and the light that surfaces give each other: the lookups against ones written in double, where the light
 * comes from, shadows and light that can be computed on paper (a sphere or a square above the ground, a glowing square, a closed
 * room that glows), small scenes against rays sent out in double, whole pictures, and that threads and calls don't change a bit.
 * Fine and quick ones, whose bounced light is a guess that has to be about as bright as the light of the fine ones.
 */

#include "../src/render/environment.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/panorama.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/soft_shadows.hpp"
#include "../src/render/soft_shadows_detail.hpp"
#include "../src/render/soft_shadows_sample.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr float NOT_A_NUMBER = std::numeric_limits<float>::quiet_NaN();
constexpr color_t BACKGROUND = 0xFF123456u;

// ---- scenes ----

/**
 * @brief adds a flat piece to a mesh, its corners go counterclockwise around it seen from its front side
 */
void add_quad(mesh_t *mesh, const vec3d_t (&corners)[4], const vec3f_t color) {
    const auto first = static_cast<uint32_t>(mesh->positions.size());
    const vec3f_t normal = to_float(unit(cross(corners[1] - corners[0], corners[2] - corners[0])));
    for (const vec3d_t &p : corners) {
        mesh->positions.push_back(to_float(p));
        mesh->normals.push_back(normal);
        mesh->colors.push_back(color);
    }
    for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) mesh->indexes.push_back(first + i);
    for (int i = 0; i < 2; ++i) {
        mesh->face_normals.push_back(normal);
        mesh->face_colors.push_back(color);
    }
    mesh->uniform_color = false;
}

/**
 * @brief a level square with its middle at the place, the front side up
 */
void add_level(mesh_t *mesh, const vec3d_t p, const double half, const bool up, const vec3f_t color) {
    const vec3d_t a = {p.x - half, p.y, p.z + half}, b = {p.x + half, p.y, p.z + half}, c = {p.x + half, p.y, p.z - half}, d = {p.x - half, p.y, p.z - half};
    if (up) {
        add_quad(mesh, {a, b, c, d}, color);
    } else {
        add_quad(mesh, {a, d, c, b}, color);
    }
}

/**
 * @param inside the front sides face into the box, it is a room
 */
void add_box(mesh_t *mesh, const vec3d_t low, const vec3d_t high, const bool inside, const vec3f_t color) {
    for (int axis = 0; axis < 3; ++axis) {
        for (int side = 0; side < 2; ++side) {
            const auto at = [&](const double u, const double v) -> vec3d_t {
                const double w = side;
                const double t[3] = {axis == 0 ? w : axis == 1 ? v : u, axis == 1 ? w : axis == 2 ? v : u, axis == 2 ? w : axis == 0 ? v : u};
                return {low.x + (high.x - low.x) * t[0], low.y + (high.y - low.y) * t[1], low.z + (high.z - low.z) * t[2]};
            };
            const vec3d_t a = at(0, 0), b = at(1, 0), c = at(1, 1), d = at(0, 1);
            if ((side == 1) != inside) {
                add_quad(mesh, {a, b, c, d}, color);
            } else {
                add_quad(mesh, {a, d, c, b}, color);
            }
        }
    }
}

void add_sphere(mesh_t *mesh, const vec3d_t middle, const double radius, const vec3f_t color) {
    constexpr int RINGS = 48, SEGMENTS = 96;
    const auto first = static_cast<uint32_t>(mesh->positions.size());
    for (int r = 0; r <= RINGS; ++r) {
        for (int s = 0; s < SEGMENTS; ++s) {
            const double theta = PI * r / RINGS, phi = 2.0 * PI * s / SEGMENTS;
            const vec3d_t n = {std::sin(theta) * std::cos(phi), std::cos(theta), -std::sin(theta) * std::sin(phi)};
            mesh->positions.push_back(to_float(middle + n * radius));
            mesh->normals.push_back(to_float(n));
            mesh->colors.push_back(color);
        }
    }
    const auto add = [&](const uint32_t a, const uint32_t b, const uint32_t c) {
        for (const uint32_t i : {a, b, c}) mesh->indexes.push_back(first + i);
        mesh->face_normals.push_back(mesh->normals[first + a]);
        mesh->face_colors.push_back(color);
    };
    for (uint32_t r = 0; r < RINGS; ++r) {
        for (uint32_t s = 0; s < SEGMENTS; ++s) {
            const uint32_t a = r * SEGMENTS + s, b = a + SEGMENTS, next = s + 1 < SEGMENTS ? 1 : 1 - SEGMENTS;
            if (r + 1 < RINGS) add(a, b, b + next);
            if (r > 0) add(a, b + next, a + next);
        }
    }
    mesh->uniform_color = false;
}

/**
 * @param color of the texel (x, y), ARGB
 */
texture_t make_texture(const uint32_t width, const uint32_t height, const std::function<uint32_t(uint32_t, uint32_t)> &color) {
    image_t image;
    image.width = width;
    image.height = height;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) image.pixels.push_back(color(x, y));
    }
    return texture_build(image);
}

texture_t plain_texture(const uint32_t color) {
    return make_texture(1, 1, [color](uint32_t, uint32_t) { return color; });
}

float linear(const float c) {
    return static_cast<float>(srgb_decode(static_cast<double>(c)));
}

render_settings_t pbr_settings(const environment_t *environment) {
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    settings.lighting.count = 0;
    settings.environment = environment;
    return settings;
}

const environment_t &even_light() {
    static const environment_t environment = environment_build([](vec3f_t) -> vec3f_t { return {0.6f, 0.6f, 0.6f}; }, 16);
    return environment;
}

const environment_t &no_light() {
    static const environment_t environment = environment_build([](vec3f_t) -> vec3f_t { return {0.0f, 0.0f, 0.0f}; }, 16);
    return environment;
}

/**
 * @return most of the light comes from right above
 */
const environment_t &light_from_above() {
    static const environment_t environment = environment_build([](const vec3f_t d) -> vec3f_t { return d.y > 0.8f ? vec3f_t{4.0f, 4.0f, 4.0f} : vec3f_t{0.2f, 0.2f, 0.2f}; }, 64);
    return environment;
}

/**
 * @brief the finished soft shadows of a mesh
 */
soft_shadows_t compute(const mesh_t &mesh, const float ground, const render_settings_t &settings, const uint32_t directions, const uint32_t bounces,
                       const soft_shadows_quality_t quality = SOFT_SHADOWS_FINE) {
    renderer_t renderer(2);
    soft_shadows_t soft;
    const placed_mesh_t placed = {&mesh, mat4f_identity()};
    CHECK(soft_shadows_aim(&soft, &placed, 1, ground, settings, directions, bounces, quality), "soft shadows: no place for them");
    CHECK(renderer.render_soft_shadows(&soft) && soft.ready, "soft shadows: they aren't done");
    return soft;
}

// ---- looking things up ----

/**
 * @brief the numbers of the points around a place, blended, as the comments of soft_shadows_t say
 * @tparam COUNT how many a point has
 * @param at in points from the first one
 */
template <size_t COUNT, typename T>
void blend(const soft_shadows_t &soft, const std::vector<T> &points, const vec3d_t at, double *out) {
    const double place[3] = {at.x, at.y, at.z};
    size_t first[3];
    double f[3];
    for (int i = 0; i < 3; ++i) {
        const double inside = std::clamp(place[i], 0.0, static_cast<double>(soft.size[i] - 1));
        first[i] = std::min(static_cast<size_t>(inside), static_cast<size_t>(soft.size[i] - 2));
        f[i] = inside - static_cast<double>(first[i]);
    }
    std::fill(out, out + COUNT, 0.0);
    for (size_t corner = 0; corner < 8; ++corner) {
        const double w = ((corner & 1) ? f[0] : 1.0 - f[0]) * ((corner & 2) ? f[1] : 1.0 - f[1]) * ((corner & 4) ? f[2] : 1.0 - f[2]);
        const size_t point = ((first[2] + (corner >> 2)) * soft.size[1] + first[1] + ((corner >> 1) & 1)) * soft.size[0] + first[0] + (corner & 1);
        for (size_t n = 0; n < COUNT; ++n) out[n] += w * static_cast<double>(points[point * COUNT + n]);
    }
}

/**
 * @brief what soft shadows say about a place on a surface
 */
struct found_t {
    double from_light, from_all; // how much light gets there
    vec3d_t bounced;             // what comes from other surfaces
};

found_t look_up(const soft_shadows_t &soft, const vec3d_t place, const vec3d_t n) {
    const double off = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z);
    const vec3d_t at = (place - to_double(soft.low)) * (1.0 / static_cast<double>(soft.step)) + n * off;
    double b[SOFT_BOUNCED_NUMBERS];
    blend<SOFT_POINT_NUMBERS>(soft, soft.points, at, b);
    const auto share = [&](const double *p) { return std::clamp(p[0] + p[1] * n.x + p[2] * n.y + p[3] * n.z, 0.0, 1.0); };
    found_t out = {share(b), share(b + 4), {0.0, 0.0, 0.0}};
    if (soft.bounced.empty()) return out;
    blend<SOFT_BOUNCED_NUMBERS>(soft, soft.bounced, at, b);
    const auto light = [&](const double *p) { return std::max(p[0] + p[1] * n.x + p[2] * n.y + p[3] * n.z, 0.0); };
    out.bounced = {light(b), light(b + 4), light(b + 8)};
    return out;
}

/**
 * @brief how much of its light a place on the ground gets, from the squares of soft_shadows_t
 */
double on_ground(const soft_shadows_t &soft, const std::vector<uint16_t> &values, const double x, const double z) {
    size_t start = 0;
    for (const soft_square_t &square : soft.squares) {
        const size_t size = square.size;
        const double u = (x - static_cast<double>(square.x)) / static_cast<double>(square.step), v = (z - static_cast<double>(square.z)) / static_cast<double>(square.step);
        if (u >= 0.0 && v >= 0.0 && u <= static_cast<double>(size - 1) && v <= static_cast<double>(size - 1)) {
            const size_t c = std::min(static_cast<size_t>(u), size - 2), r = std::min(static_cast<size_t>(v), size - 2);
            const double fu = u - static_cast<double>(c), fv = v - static_cast<double>(r);
            const uint16_t *p = &values[start + r * size + c];
            return ((p[0] * (1.0 - fu) + p[1] * fu) * (1.0 - fv) + (p[size] * (1.0 - fu) + p[size + 1] * fu) * fv) / 65535.0;
        }
        start += size * size;
    }
    return 1.0;
}

/**
 * @brief the light a place on the ground gets from surfaces
 */
vec3d_t bounced_on_ground(const soft_shadows_t &soft, const double x, const double z) {
    constexpr size_t SIZE = SOFT_GROUND_BOUNCED_SIZE;
    size_t first[2];
    double f[2];
    for (int i = 0; i < 2; ++i) {
        // below the grid and 2 steps around it a value per step, in the rest of them everything up to infinity
        const double points = soft.size[i * 2], from = i == 0 ? x - static_cast<double>(soft.low.x) : z - static_cast<double>(soft.low.z);
        const double off = from / static_cast<double>(soft.step) - std::floor(points / 2.0), near = (points - 1.0) / 2.0 + 2.0, middle = (static_cast<double>(SIZE) - 1.0) / 2.0;
        const double beyond = std::max(std::fabs(off) - near, 0.0), room = middle - near;
        const double at = middle + std::copysign(std::min(std::fabs(off), near) + room * beyond / (beyond + room), off);
        first[i] = std::min(static_cast<size_t>(at), SIZE - 2);
        f[i] = at - static_cast<double>(first[i]);
    }
    double out[3];
    for (size_t c = 0; c < 3; ++c) {
        const float *p = &soft.ground_bounced[(first[1] * SIZE + first[0]) * 4 + c];
        const auto row = [&](const float *v) { return static_cast<double>(v[0]) * (1.0 - f[0]) + static_cast<double>(v[4]) * f[0]; };
        out[c] = row(p) * (1.0 - f[1]) + row(p + SIZE * 4) * f[1];
    }
    return {out[0], out[1], out[2]};
}

/**
 * @brief 8 lookups at a time against the ones above, inside, outside, and at places that aren't numbers
 */
void test_lookup() {
    std::mt19937 rng(11);
    soft_shadows_t soft;
    soft.step = 0.25f;
    soft.low = {-1.0f, 2.0f, 0.5f};
    soft.size[0] = 9, soft.size[1] = 2, soft.size[2] = 5;
    std::uniform_int_distribution<int> light(0, 65535);
    std::uniform_real_distribution<float> number(-1.0f, 1.0f);
    for (size_t i = 0; i < size_t{9} * 2 * 5; ++i) {
        for (size_t n = 0; n < SOFT_POINT_NUMBERS; ++n) soft.points.push_back(number(rng));
        for (size_t n = 0; n < SOFT_BOUNCED_NUMBERS; ++n) soft.bounced.push_back(number(rng));
    }
    soft.ground = 2.5f;
    soft.squares[0] = {-2.0f, -1.0f, 0.02f, 200};
    soft.squares[1] = {-10.0f, -9.0f, 0.15f, 136};
    const size_t start = 200 * 200, size = 136;
    for (size_t i = 0; i < start + size * size; ++i) soft.ground_light.push_back(static_cast<uint16_t>(light(rng)));
    // beyond the wide square everything has all the light, so its border has it too
    for (size_t i = 0; i < size; ++i) {
        for (const size_t at : {i, (size - 1) * size + i, i * size, i * size + size - 1}) soft.ground_light[start + at] = 65535;
    }
    for (size_t i = 0; i < size_t{SOFT_GROUND_BOUNCED_SIZE} * SOFT_GROUND_BOUNCED_SIZE * 4; ++i) soft.ground_bounced.push_back(number(rng));
    soft.ready = true;
    CHECK(render_detail::soft_shadows_ready(soft), "soft lookup: not ready");
    const soft_lookup_t lookup = render_detail::soft_lookup(soft, 0.0f);

    std::uniform_real_distribution<float> along(-3.0f, 11.0f), far(-60.0f, 60.0f);
    double worst = 0.0, worst_ground = 0.0, worst_bounced = 0.0;
    for (int round = 0; round < 500; ++round) {
        alignas(32) float x[8], y[8], z[8];
        for (int i = 0; i < 8; ++i) {
            x[i] = along(rng);
            y[i] = along(rng) * 0.2f;
            z[i] = along(rng) * 0.5f;
        }
        const soft_places8_t places = soft_places(lookup, _mm256_load_ps(x), _mm256_load_ps(y), _mm256_load_ps(z));
        const soft_light8_t found = soft_shadows_at(lookup, places);
        const soft_bounced8_t bounced = soft_bounced_at(lookup, places);
        for (int i = 0; i < 8; ++i) {
            const vec3d_t at = {static_cast<double>(x[i]), static_cast<double>(y[i]), static_cast<double>(z[i])};
            const auto lane_of = [&](const __m256 v) { return static_cast<double>(reinterpret_cast<const float *>(&v)[i]); };
            double b[SOFT_BOUNCED_NUMBERS];
            blend<SOFT_POINT_NUMBERS>(soft, soft.points, at, b);
            for (int k = 0; k < 8; ++k) worst = std::max(worst, std::fabs(lane_of(found.shares[k / 4][k % 4]) - b[k]));
            blend<SOFT_BOUNCED_NUMBERS>(soft, soft.bounced, at, b);
            for (int k = 0; k < 12; ++k) worst = std::max(worst, std::fabs(lane_of(bounced.colors[k / 4][k % 4]) - b[k]));
        }
        // the ground: half of the places near the fine square, the others anywhere
        for (int i = 0; i < 8; ++i) {
            x[i] = round % 2 ? far(rng) : along(rng);
            z[i] = round % 2 ? far(rng) : along(rng);
        }
        const __m256 open = soft_shadows_on_ground(lookup, lookup.ground, _mm256_load_ps(x), _mm256_load_ps(z));
        const rgb8_t from_surfaces = soft_bounced_on_ground(lookup, _mm256_load_ps(x), _mm256_load_ps(z));
        for (int i = 0; i < 8; ++i) {
            const double wx = static_cast<double>(soft.low.x + soft.step * x[i]), wz = static_cast<double>(soft.low.z + soft.step * z[i]);
            worst_ground = std::max(worst_ground, std::fabs(static_cast<double>(reinterpret_cast<const float *>(&open)[i]) - on_ground(soft, soft.ground_light, wx, wz)));
            worst_bounced = std::max(worst_bounced, difference(lane(from_surfaces, i), bounced_on_ground(soft, wx, wz)));
        }
    }
    CHECK(worst < 1e-5, "soft lookup: up to %.7f off", worst);
    CHECK(worst_bounced < 1e-4, "soft lookup: the light from surfaces on the ground is up to %.7f off", worst_bounced);
    // right at the border of the fine square the two disagree which of them a place is in, random values differ a lot then
    CHECK(worst_ground < 2e-3, "soft lookup: the ground is up to %.5f off", worst_ground);

    // places that aren't numbers or infinitely far away
    const __m256 broken = _mm256_setr_ps(NOT_A_NUMBER, INFINITY, -INFINITY, 1e30f, -1e30f, 0.0f, 1.0f, NOT_A_NUMBER);
    const soft_light8_t found = soft_shadows_at(lookup, soft_places(lookup, broken, broken, broken));
    const __m256 open = soft_shadows_on_ground(lookup, lookup.ground, broken, broken);
    CHECK(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_add_ps(found.shares[0][0], open), _mm256_set1_ps(4.0f), _CMP_LT_OQ)) == 0xFF, "soft lookup: broken places find something broken");
    const rgb8_t from_surfaces = soft_bounced_on_ground(lookup, broken, broken);
    const __m256 sum = _mm256_add_ps(from_surfaces.r, _mm256_add_ps(from_surfaces.g, from_surfaces.b));
    CHECK(_mm256_movemask_ps(_mm256_cmp_ps(sum, _mm256_set1_ps(4.0f), _CMP_LT_OQ)) == 0xFF, "soft lookup: broken places on the ground find something broken");
}

// ---- directions ----

/**
 * @brief the directions of an environment stand for all of its light and for the whole sphere, also for the part of it that is dark
 * @param radiance of the environment, the same for red, green and blue
 */
void test_directions(const char *name, const std::function<double(vec3d_t)> &radiance) {
    const environment_t environment = environment_build([&](const vec3f_t d) -> vec3f_t {
        const auto l = static_cast<float>(radiance(to_double(d)));
        return {l, l, l};
    }, 64);
    std::mt19937 rng(17);
    std::vector<vec3d_t> normals = {{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}};
    for (int i = 0; i < 20; ++i) normals.push_back(random_direction(rng));

    vec3d_t all_light = {0.0, 0.0, 0.0};
    for (const size_t count : {4096, 1000, 128, 17, 16}) {
        for (const double turn : {0.0, 2.2}) {
            const std::vector<render_detail::soft_direction_t> directions = render_detail::soft_pick_directions(environment, static_cast<float>(turn), count);
            double size = 0.0, worst_length = 0.0;
            vec3d_t light = {0.0, 0.0, 0.0};
            bool fine = directions.size() == count;
            for (const render_detail::soft_direction_t &d : directions) {
                const vec3d_t direction = to_double(d.direction);
                fine = fine && d.size > 0.0f && d.light >= 0.0f && d.radius > 0.0f && d.radius < 1.0f;
                worst_length = std::max(worst_length, std::fabs(dot(direction, direction) - 1.0));
                size += static_cast<double>(d.size);
                light = light + direction * static_cast<double>(d.light);
            }
            CHECK(fine && worst_length < 1e-5 && std::fabs(size - 1.0) < 1e-5, "directions of %s: %zu instead of %zu, together %.6f of the sphere, lengths up to %.6f off", name, directions.size(),
                  count, size, worst_length);
            // however few there are, they pull to the same side with the same strength
            light = turned(light, -turn);
            if (count == 4096 && turn == 0.0) all_light = light;
            CHECK(difference(light, all_light) < 1e-5 && std::isfinite(dot(light, light)), "directions of %s: %zu of them pull to another side, %.6f off", name, count, difference(light, all_light));

            double worst = 0.0, worst_evenly = 0.0, brightest = 0.0;
            for (const vec3d_t n : normals) {
                double gets = 0.0, evenly = 0.0;
                for (const render_detail::soft_direction_t &d : directions) {
                    const double along = 4.0 * std::max(dot(to_double(d.direction), n), 0.0);
                    gets += static_cast<double>(d.light) * along;
                    evenly += static_cast<double>(d.size) * along;
                }
                const vec3f_t f = to_float(turned(n, -turn));
                const double expected = lane(environment_irradiance(environment, _mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z)), 0).x;
                worst = std::max(worst, std::fabs(gets - expected));
                worst_evenly = std::max(worst_evenly, std::fabs(evenly - 1.0));
                brightest = std::max(brightest, expected);
            }
            CHECK(worst < (count < 100 ? 0.3 : 0.03) * brightest && worst_evenly < (count < 100 ? 0.6 : count < 1000 ? 0.15 : 0.03),
                  "directions of %s: with %zu of them a surface gets up to %.4f more or less light than it should, at most %.4f, and sees up to %.4f more or less of the sphere", name, count, worst,
                  brightest, worst_evenly);
        }
    }
}

/**
 * @brief light from everywhere comes from directions that are as far apart everywhere, light from a window mostly from there
 */
void test_where_directions_are() {
    constexpr size_t COUNT = 128;
    const std::vector<render_detail::soft_direction_t> even = render_detail::soft_pick_directions(even_light(), 0.0f, COUNT);
    double least = 1.0, most = 0.0, closest = 2.0, narrow = 1.0, wide = 0.0;
    for (const render_detail::soft_direction_t &d : even) {
        least = std::min(least, static_cast<double>(d.size) * COUNT);
        most = std::max(most, static_cast<double>(d.size) * COUNT);
        // the radius of a circle that is this big, which is what a direction would have if there were nothing better
        const double radius = static_cast<double>(d.radius) / std::sqrt(4.0 * static_cast<double>(d.size));
        narrow = std::min(narrow, radius);
        wide = std::max(wide, radius);
        CHECK(std::fabs(static_cast<double>(d.light / d.size) / 0.6 - 1.0) < 0.02, "even light: a direction has %.4f of the light it should have", static_cast<double>(d.light / d.size) / 0.6);
        for (const render_detail::soft_direction_t &other : even) {
            if (&other != &d) closest = std::min(closest, std::sqrt(dot(to_double(d.direction) - to_double(other.direction), to_double(d.direction) - to_double(other.direction))));
        }
    }
    // the middles of 128 squares of the same size on a sphere are 0.31 apart
    CHECK(least > 0.45 && most < 1.3 && closest > 0.15, "even light: the parts of the sphere are %.2f to %.2f times as big as on average, and the closest directions %.3f apart", least, most, closest);
    CHECK(narrow > 0.6 && wide < 0.75, "even light: the cones are %.3f to %.3f times as wide as circles as big as the parts", narrow, wide);

    // a cell isn't a point either, so even where a part has only one or two of them there is a cone
    double thin = 1.0;
    for (const render_detail::soft_direction_t &d : render_detail::soft_pick_directions(even_light(), 0.0f, SOFT_SHADOWS_MAX_DIRECTIONS)) {
        thin = std::min(thin, static_cast<double>(d.radius) / std::sqrt(4.0 * static_cast<double>(d.size)));
    }
    CHECK(thin > 0.35, "even light: with as many directions as there can be the cones are at least %.3f times as wide as circles as big as the parts", thin);

    // no light at all counts as if some came from everywhere
    const std::vector<render_detail::soft_direction_t> dark = render_detail::soft_pick_directions(no_light(), 0.0f, COUNT);
    double off = dark.size() == COUNT ? 0.0 : 1.0;
    for (size_t i = 0; i < std::min(dark.size(), COUNT); ++i) {
        off = std::max({off, difference(to_double(dark[i].direction), to_double(even[i].direction)), std::fabs(static_cast<double>(dark[i].radius - even[i].radius)),
                        std::fabs(static_cast<double>(dark[i].light - even[i].light) / 0.6)});
    }
    CHECK(off > 0.0 && off < 0.01, "no light: %zu directions, up to %.6f different from those for even light", dark.size(), off);

    // a window that reaches 10 degrees to every side gives half of the light. without it there would be one direction in there
    const vec3d_t window = unit({-0.5, 0.6, 0.4});
    const double edge = std::cos(10.0 * PI / 180.0), size = 0.5 * (1.0 - edge);
    const environment_t room = environment_build([&](const vec3f_t d) -> vec3f_t {
        const float l = dot(to_double(d), window) > edge ? static_cast<float>(1.0 / size) : 1.0f;
        return {l, l, l};
    }, 128);
    size_t inside = 0;
    double from_there = 0.0, all = 0.0;
    for (const render_detail::soft_direction_t &d : render_detail::soft_pick_directions(room, 0.0f, COUNT)) {
        const bool in_window = dot(to_double(d.direction), window) > std::cos(13.0 * PI / 180.0);
        inside += in_window;
        all += static_cast<double>(d.light);
        if (in_window) from_there += static_cast<double>(d.light);
    }
    CHECK(inside > 5 && inside < 32 && std::fabs(from_there / all - 0.5) < 0.1, "a window with half of the light, %.4f of the sphere: %zu of %zu directions with %.3f of the light", size, inside, COUNT, from_there / all);
}

// ---- shadows ----

/**
 * @brief how much of what a place on the ground sees is a sphere above it, weighted by the cosine: cos * (r / d)^2
 */
double sphere_share(const double x, const double z, const vec3d_t middle, const double radius, const double ground) {
    const vec3d_t to = {middle.x - x, middle.y - ground, middle.z - z};
    const double d2 = dot(to, to);
    return to.y / std::sqrt(d2) * radius * radius / d2;
}

/**
 * @brief how much of what a surface sees is a polygon, weighted by the cosine (Lambert's formula)
 */
double polygon_share(const vec3d_t place, const vec3d_t normal, const vec3d_t (&corners)[4]) {
    // only what lies in front of the surface
    std::vector<vec3d_t> seen;
    for (int i = 0; i < 4; ++i) {
        const vec3d_t a = corners[i] - place, b = corners[(i + 1) % 4] - place;
        const double above_a = dot(a, normal), above_b = dot(b, normal);
        if (above_a > 0.0) seen.push_back(unit(a));
        if ((above_a > 0.0) != (above_b > 0.0)) seen.push_back(unit(a + (b - a) * (above_a / (above_a - above_b))));
    }
    double sum = 0.0;
    for (size_t i = 0; i < seen.size(); ++i) {
        const vec3d_t a = seen[i], b = seen[(i + 1) % seen.size()], c = cross(a, b);
        const double length = std::sqrt(dot(c, c));
        if (length > 0.0) sum += std::atan2(length, dot(a, b)) * dot(c, normal) / length;
    }
    return std::fabs(sum) / (2.0 * PI);
}

/**
 * @brief a sphere above the ground in even light: what the squares say, and the picture of render_background()
 */
void test_sphere_above_ground() {
    constexpr double GROUND = -0.7, RADIUS = 0.5;
    const vec3d_t middle = {0.3, 0.2, -0.4};
    mesh_t sphere;
    add_sphere(&sphere, middle, RADIUS, {0.5f, 0.5f, 0.5f});
    sphere.closed = true;
    const render_settings_t settings = pbr_settings(&even_light());
    const soft_shadows_t soft = compute(sphere, static_cast<float>(GROUND), settings, 1024, 0);
    CHECK(soft.ground_light.size() == size_t{256} * 256 + size_t{128} * 128 && soft.bounced.empty(), "sphere above the ground: %zu values", soft.ground_light.size());

    double sum = 0.0, squares = 0.0, worst = 0.0;
    int count = 0;
    for (double x = -1.0; x <= 1.0; x += 0.04) {
        for (double z = -1.0; z <= 1.0; z += 0.04) {
            const double off = on_ground(soft, soft.ground_light, middle.x + x, middle.z + z) - (1.0 - sphere_share(middle.x + x, middle.z + z, middle, RADIUS, GROUND));
            sum += off;
            squares += off * off;
            worst = std::max(worst, std::fabs(off));
            ++count;
        }
    }
    const double average = sum / count, rms = std::sqrt(squares / count);
    CHECK(std::fabs(average) < 0.003 && rms < 0.005 && worst < 0.02, "sphere above the ground: %.4f off on average, rms %.4f, up to %.4f", average, rms, worst);
    CHECK(on_ground(soft, soft.ground_light, middle.x + 4.0, middle.z) == 1.0, "sphere above the ground: there is a shadow far away");

    // the picture: of the light on the ground some comes from a light that has no shadow, that stays
    constexpr uint32_t W = 160, H = 120;
    render_settings_t lit = settings;
    lit.soft_shadows = &soft;
    lit.lighting.count = 1;
    lit.lighting.lights[0] = {{0.0f, 1.0f, 0.0f}, {0.2f, 0.6f, 0.0f}, {0.0f, 0.0f, 0.0f}, false};
    const vec3d_t color = {0.6, 0.3, 0.45}, around = {0.6 / 0.8, 0.6 / 1.2, 1.0};
    const hdr_image_t panorama = panorama_build([&](vec3f_t) { return to_float(color); }, 8);
    camera_t camera;
    camera.distance = 3.0f;
    camera.pitch = 0.7f;
    camera.yaw = 0.4f;
    ground_t ground;
    ground.height = static_cast<float>(GROUND);
    renderer_t renderer(2);
    buffers_t buf(W, H), plain(W, H);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &panorama, &camera, &lit, &ground);
    const view_t view(camera, W, H);
    int off = 0, dark = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const vec3d_t ray = view.ray(x, y), eye = view.eye();
            double open = 1.0;
            if (ray.y < 0.0) {
                const vec3d_t at = eye + ray * ((GROUND - eye.y) / ray.y);
                open = on_ground(soft, soft.ground_light, at.x, at.z);
            }
            dark += open < 0.8;
            const vec3d_t expected = {color.x * (1.0 - (1.0 - open) * around.x), color.y * (1.0 - (1.0 - open) * around.y), color.z * (1.0 - (1.0 - open) * around.z)};
            off = std::max(off, color_difference(buf.fb->buffer[y * W + x], to_argb(expected)));
        }
    }
    CHECK(off <= 1 && dark > 300, "sphere above the ground: the picture is up to %d of 255 off, %d dark pixels", off, dark);

    // ground at another height, and no ground: no soft shadows
    ground.height += 0.1f;
    const auto same_as_without = [&](const ground_t *g) {
        buf.clear();
        plain.clear();
        renderer.render_background(buf.fb, buf.db, &panorama, &camera, &lit, g);
        render_settings_t without = lit;
        without.soft_shadows = nullptr;
        renderer.render_background(plain.fb, plain.db, &panorama, &camera, &without, g);
        return std::equal(buf.fb->buffer, buf.fb->buffer + size_t{W} * H, plain.fb->buffer);
    };
    CHECK(same_as_without(&ground) && same_as_without(nullptr), "soft shadows on ground they weren't made for");
}

/**
 * @brief like std::max(), but what isn't a number counts as infinitely far off
 */
void raise(double *worst, const double off) {
    if (!(off <= *worst)) *worst = std::isnan(off) ? INFINITY : off;
}

/**
 * @brief finds the places again where surfaces look up the soft shadows, one point at a time: scattered plates and a box, some of
 *        them close to each other, and what is known about their sides is up to chance
 */
void test_places() {
    using namespace render_detail;
    struct users_t {
        double weight = 0.0;
        vec3d_t place = {0.0, 0.0, 0.0}, normal = {0.0, 0.0, 0.0}, flat = {0.0, 0.0, 0.0};
        bool back = false;
    };
    constexpr double LITTLE = 1e-4; // of a square: who counts for less than that is up to rounding
    std::mt19937 rng(83);
    std::uniform_real_distribution<double> random(-1.0, 1.0);
    const auto anywhere = [&] { return vec3d_t{random(rng), random(rng), random(rng)}; };
    const auto far = [](const vec3d_t a, const vec3d_t b) { return std::sqrt(dot(a - b, a - b)); };
    double worst = 0.0;
    size_t compared = 0, backs = 0, pairs = 0, wrong = 0, lost = 0;
    for (int trial = 0; trial < 18; ++trial) {
        mesh_t plates, box;
        for (int i = 0; i < 24; ++i) {
            const vec3d_t middle = anywhere(), u = anywhere() * 0.2, v = anywhere() * (i % 3 == 0 ? 0.01 : 0.2);
            add_quad(&plates, {middle - u - v, middle + u - v, middle + u + v, middle - u + v}, {0.5f, 0.5f, 0.5f});
        }
        // most of them nearly as smooth ones have them, others not at all
        for (size_t i = 0; i < plates.normals.size(); ++i) plates.normals[i] = to_float(unit(to_double(plates.normals[i]) + anywhere() * (i / 4 % 4 == 0 ? 3.0 : 0.3)));
        const double size = trial % 6 == 4 ? 10.0 : 1.0;
        add_box(&box, {-0.2 * size, -0.2 * size, -0.2 * size}, {0.2 * size, 0.1 * size, 0.3 * size}, false, {0.5f, 0.5f, 0.5f});
        if (size > 1.0) { // around everything, and at its edges the grid is looked up as far outside as it gets
            for (size_t i = 0; i < box.normals.size(); ++i) box.normals[i] = to_float(unit(to_double(box.positions[i])));
        }
        box.closed = true;
        if (trial % 3 != 0) {
            for (size_t t = 0; t < plates.triangle_count(); ++t) plates.triangle_sides.push_back(static_cast<uint8_t>(rng() % 16));
        }
        mat4f_t mirror = mat4f_identity();
        mirror.m[0][0] = -0.7f;
        mirror.m[1][3] = 0.4f;
        const placed_mesh_t meshes[2] = {{&plates, mat4f_identity()}, {trial % 2 == 0 ? &box : &plates, mirror}};
        render_settings_t settings = pbr_settings(&even_light());
        settings.culling = static_cast<culling_t>(trial / 3 % CULLING_COUNT);
        soft_shadows_t soft;
        CHECK(soft_shadows_aim(&soft, meshes, 2, -INFINITY, settings, 16, 0) && soft.work, "places: no place for them");
        thread_pool_t pool(static_cast<unsigned>(1 + trial % 4));
        while (soft.work->stage == SOFT_PLACES) soft_find_places(&soft, &pool, trial % 5 == 0 ? 1 : 100);

        std::unordered_map<uint32_t, std::map<uint32_t, users_t>> points; // for each of them by the side they face to
        for (size_t m = 0; m < 2; ++m) {
            const mesh_t &mesh = *meshes[m].mesh;
            soft_walk_surfaces(soft, {m, 0, mesh.triangle_count()}, [&](const soft_piece_t &piece) {
                const int known = !mesh.triangle_sides.empty() ? mesh.triangle_sides[piece.triangle] : mesh.closed ? SIDE_BACK_HIDDEN : 0;
                const bool front = settings.culling != CULLING_AUTO || (known & SIDE_NO_FRONT) == 0;
                const bool back = settings.culling == CULLING_OFF || (settings.culling == CULLING_AUTO && (known & (SIDE_NO_BACK | SIDE_BACK_HIDDEN)) == 0);
                for (int side = 0; side < 2; ++side) {
                    if (!(side == 0 ? front : back)) continue;
                    const double sign = side == 0 ? 1.0 : -1.0;
                    const vec3d_t n = to_double(piece.normal) * sign;
                    const vec3d_t at = to_double(piece.place) + n * (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z));
                    const double v[3] = {at.x, at.y, at.z};
                    for (uint32_t corner = 0; corner < 8; ++corner) {
                        double weight = static_cast<double>(piece.area);
                        uint32_t point[3];
                        for (uint32_t i = 0; i < 3; ++i) {
                            wrong += !(v[i] >= 0.0 && v[i] <= soft.size[i] - 1.0);
                            const double before = std::min(std::floor(v[i]), soft.size[i] - 2.0);
                            weight *= corner >> i & 1 ? v[i] - before : 1.0 - (v[i] - before);
                            point[i] = static_cast<uint32_t>(before) + (corner >> i & 1);
                        }
                        users_t &sums = points[(point[2] * soft.size[1] + point[1]) * soft.size[0] + point[0]][soft_facing(to_float(n)) + (side == 0 ? 0 : 6)];
                        sums.weight += weight;
                        sums.place = sums.place + at * weight;
                        sums.normal = sums.normal + n * weight;
                        sums.flat = sums.flat + to_double(piece.flat) * (sign * weight);
                        sums.back = side == 1;
                    }
                }
            });
        }

        const soft_shadows_work_t &work = *soft.work;
        for (const float number : work.places) wrong += !std::isfinite(number);
        const auto compare = [&](const size_t i, const users_t &u) {
            const float *lane = &work.places[i / 8 * 72 + i % 8];
            const auto read = [&](const size_t first) { return vec3d_t{static_cast<double>(lane[first * 8]), static_cast<double>(lane[first * 8 + 8]), static_cast<double>(lane[first * 8 + 16])}; };
            const vec3d_t place = to_double(soft.low) + u.place * (static_cast<double>(soft.step) / u.weight), normal = unit(u.normal);
            const vec3d_t flat = dot(u.flat, u.normal) > 0.0 ? unit(u.flat) : normal;
            for (const double off : {far(read(0), place) / static_cast<double>(soft.step), far(read(3), normal), far(read(6), flat),
                                     static_cast<double>(work.place_weights[i]) / u.weight - 1.0, static_cast<double>(work.place_backs[i]) - (u.back ? 1.0 : 0.0)}) {
                raise(&worst, std::fabs(off));
            }
            ++compared;
            backs += u.back;
        };
        size_t known = 0;
        for (size_t i = 0, end = 0; i < work.place_points.size() && work.place_points[i] != SOFT_NOTHING; i = end) {
            const uint32_t point = work.place_points[i];
            for (end = i + 1; end < work.place_points.size() && work.place_points[end] == point;) ++end;
            const auto it = points.find(point);
            if (it == points.end() || (i > 0 && point < work.place_points[i - 1])) {
                ++wrong;
                continue;
            }
            // with more than two sides, or when they are hard to tell apart, it is up to join_users() what they become
            const users_t &one = it->second.begin()->second, &other = it->second.rbegin()->second;
            double weight = 0.0;
            for (const auto &side : it->second) weight += side.second.weight;
            known += weight > LITTLE;
            if (it->second.size() == 1) {
                wrong += end != i + 1;
                if (weight > 0.01) compare(i, one);
            } else if (it->second.size() == 2 && one.back == other.back && std::min(one.weight, other.weight) > std::max(0.2 * weight, 0.01) &&
                       dot(one.normal, other.normal) < 0.5 * std::sqrt(dot(one.normal, one.normal) * dot(other.normal, other.normal))) {
                wrong += end != i + 2;
                const float *lane = &work.places[i / 8 * 72 + i % 8];
                const vec3d_t normal = {static_cast<double>(lane[24]), static_cast<double>(lane[32]), static_cast<double>(lane[40])};
                const bool turned = far(normal, unit(one.normal)) > far(normal, unit(other.normal));
                compare(i, turned ? other : one);
                compare(i + 1, turned ? one : other);
                ++pairs;
            }
        }
        lost += static_cast<size_t>(std::count_if(points.begin(), points.end(), [](const auto &p) {
                    double weight = 0.0;
                    for (const auto &side : p.second) weight += side.second.weight;
                    return weight > LITTLE;
                })) - known;
    }
    CHECK(worst < 1e-3 && wrong == 0 && lost == 0 && compared > 20000 && backs > 2000 && pairs > 200, "places: up to %.6f off at %zu points, %zu of them for backs, %zu for two sides, %zu are wrong and %zu missing",
          worst, compared, backs, pairs, wrong, lost);
}

/**
 * @brief soft_shade_ground() again, one number at a time, in pictures that are empty at first and have no borders
 * @param depth what the light sees
 */
std::vector<double> shade_ground(const soft_shadows_t &soft, const render_detail::soft_view_t &view, const render_detail::soft_direction_t &direction, const std::vector<float> &depth) {
    constexpr int MOST = 6;
    const int MAP = view.size, SIZE = 2 * MAP, LAST = MAP == 256 ? MOST : MOST - 1; // it has 8 x 8 cells
    const float (&m)[4][4] = view.world_to_texel.m;
    const auto row = [&m](const int r, const double x, const double y, const double z) {
        return static_cast<double>(m[r][0]) * x + static_cast<double>(m[r][1]) * y + static_cast<double>(m[r][2]) * z + static_cast<double>(m[r][3]);
    };
    // the depth of the ground at a place of the map
    const double ground = static_cast<double>(soft.ground), ux = static_cast<double>(m[0][0]), uz = static_cast<double>(m[0][2]), vx = static_cast<double>(m[1][0]), vz = static_cast<double>(m[1][2]);
    const auto ground_depth = [&](const double u, const double v) {
        const double du = u - row(0, 0.0, ground, 0.0), dv = v - row(1, 0.0, ground, 0.0), area = ux * vz - uz * vx;
        return row(2, (du * vz - uz * dv) / area, ground, (ux * dv - du * vx) / area);
    };
    const double here = ground_depth(0.0, 0.0), slopes = std::fabs(ground_depth(1.0, 0.0) - here) + std::fabs(ground_depth(0.0, 1.0) - here);

    std::vector<double> pictures[MOST + 1];
    for (int i = 0; i <= LAST; ++i) pictures[i].assign(static_cast<size_t>(SIZE >> i) * static_cast<size_t>(SIZE >> i), 0.0);
    const auto cell = [&](const int i, const int x, const int y) -> double & { return pictures[i][static_cast<size_t>(y) * static_cast<size_t>(SIZE >> i) + static_cast<size_t>(x)]; };
    for (int y = 0; y < MAP; ++y) {
        for (int x = 0; x < MAP; ++x) {
            const double above = ground_depth(x + 0.5, y + 0.5) - static_cast<double>(depth[static_cast<size_t>(y * MAP + x)]);
            if (!(above > static_cast<double>(view.bias) + 0.1 * slopes)) continue;
            // a texel in the picture i is as soft as a circle with this square of the radius in the end: 4 / 3 * (4^i - 1)
            const double wide = static_cast<double>(view.spread) * above, square = wide * wide;
            const int px = x + MAP / 2, py = y + MAP / 2;
            int i = 0;
            while (i < LAST && 4.0 / 3.0 * (std::pow(4.0, i + 1) - 1.0) <= square) ++i;
            const double least = 4.0 / 3.0 * (std::pow(4.0, i) - 1.0), most = 4.0 / 3.0 * (std::pow(4.0, i + 1) - 1.0), next = i < LAST ? (square - least) / (most - least) : 0.0;
            cell(i, px >> i, py >> i) += (1.0 - next) / std::pow(4.0, i);
            if (i < LAST) cell(i + 1, px >> (i + 1), py >> (i + 1)) += next / std::pow(4.0, i + 1);
        }
    }
    for (int i = LAST; i > 0; --i) {
        const int size = SIZE >> i;
        const auto at = [&](const int x, const int y) { return x < 0 || y < 0 || x >= size || y >= size ? 0.0 : cell(i, x, y); };
        for (int y = 0; y < 2 * size; ++y) {
            for (int x = 0; x < 2 * size; ++x) {
                const int near_x = x / 2, near_y = y / 2, next_x = near_x + (x % 2 ? 1 : -1), next_y = near_y + (y % 2 ? 1 : -1);
                cell(i - 1, x, y) += (9.0 * at(near_x, near_y) + 3.0 * at(next_x, near_y) + 3.0 * at(near_x, next_y) + at(next_x, next_y)) / 16.0;
            }
        }
    }

    std::vector<double> missing;
    const auto at = [&](const double x, const double y) { return x < 0.0 || y < 0.0 || x >= SIZE || y >= SIZE ? 0.0 : cell(0, static_cast<int>(x), static_cast<int>(y)); };
    for (const soft_square_t &square : soft.squares) {
        for (uint32_t z = 0; z < square.size; ++z) {
            for (uint32_t x = 0; x < square.size; ++x) {
                const double wx = static_cast<double>(square.x) + static_cast<double>(square.step) * x, wz = static_cast<double>(square.z) + static_cast<double>(square.step) * z;
                const double u = row(0, wx, ground, wz) + MAP / 2 - 0.5, v = row(1, wx, ground, wz) + MAP / 2 - 0.5, fu = u - std::floor(u), fv = v - std::floor(v);
                const double blended = (at(std::floor(u), std::floor(v)) * (1.0 - fu) + at(std::floor(u) + 1.0, std::floor(v)) * fu) * (1.0 - fv) +
                                       (at(std::floor(u), std::floor(v) + 1.0) * (1.0 - fu) + at(std::floor(u) + 1.0, std::floor(v) + 1.0) * fu) * fv;
                missing.push_back(std::min(blended, 1.0) * static_cast<double>(direction.light) * static_cast<double>(direction.direction.y));
            }
        }
    }
    return missing;
}

/**
 * @brief the shadows that single directions throw on the ground against the ones above: straight down, grazing, sharp and very soft, of
 *        a table, a pole, a pile of things, and of something that goes through the ground. one direction doesn't leave anything behind
 *        for the next one, and light from below or things below the ground don't change anything
 */
void test_ground_against_simple(const soft_shadows_quality_t quality) {
    const vec3f_t gray = {0.5f, 0.5f, 0.5f};
    mesh_t scenes[4];
    add_level(&scenes[0], {0.2, 0.4, -0.1}, 0.5, true, gray);
    add_box(&scenes[1], {-0.05, 0.01, 0.0}, {0.05, 2.0, 0.08}, false, gray);
    add_level(&scenes[2], {-0.4, 1.5, 0.0}, 0.5, true, gray);
    add_level(&scenes[2], {0.3, 0.01, 0.1}, 0.4, true, gray);
    add_box(&scenes[2], {0.0, 0.3, -0.3}, {0.2, 0.5, 0.4}, false, gray);
    add_sphere(&scenes[3], {0.0, 0.1, 0.0}, 0.6, gray);
    add_box(&scenes[3], {0.7, -1.0, -0.2}, {1.0, -0.3, 0.2}, false, gray);
    const struct {
        vec3d_t direction;
        double radius;
    } lights[] = {{{0.0, 1.0, 0.0}, 0.0},     {{0.05, 1.0, 0.12}, 0.15}, {{0.6, 0.8, 0.1}, 0.1},   {{-0.3, 0.15, 1.0}, 0.3}, {{0.0, 1.0, 0.0}, 1.4}, {{1.0, 0.5, 0.2}, 0.04},
                  {{0.4, -0.6, 0.5}, 0.1},    {{-1.0, 0.03, 0.3}, 0.2},  {{0.7, 0.4, -0.5}, 0.8},  {{0.1, 0.9, -0.4}, 0.02}, {{-0.5, 0.3, 0.5}, 0.4}};
    double worst = 0.0, most = 0.0;
    int dark = 0;
    for (const mesh_t &scene : scenes) {
        soft_shadows_t soft;
        const placed_mesh_t placed = {&scene, mat4f_identity()};
        CHECK(soft_shadows_aim(&soft, &placed, 1, 0.0f, pbr_settings(&even_light()), 16, 0, quality) && soft.work, "shadows on the ground: no place for them");
        thread_pool_t pool(1);
        while (soft.work->stage == render_detail::SOFT_PLACES) render_detail::soft_find_places(&soft, &pool, 100);
        render_detail::soft_looker_t looker;
        for (const auto &light : lights) {
            const render_detail::soft_direction_t direction = {to_float(unit(light.direction)), 0.7f, 1.0f, static_cast<float>(light.radius)};
            soft.work->directions = {direction};
            const render_detail::soft_view_t view = render_detail::soft_view(*soft.work, direction.direction, direction.radius);
            render_detail::soft_look(*soft.work, view, &looker);
            std::vector<int32_t> values(render_detail::soft_ground_values(soft), 1000);
            render_detail::soft_shade_ground(soft, view, direction, &looker, values.data());
            if (light.direction.y < 0.0) {
                CHECK(std::all_of(values.begin(), values.end(), [](const int32_t v) { return v == 1000; }), "shadows on the ground: there are some in the light from below");
                continue;
            }
            const std::vector<double> expected = shade_ground(soft, view, direction, looker.depth);
            const double whole = static_cast<double>(render_detail::SOFT_WHOLE) / static_cast<double>(direction.light) * static_cast<double>(direction.light * direction.direction.y);
            for (size_t i = 0; i < values.size(); ++i) {
                const double found = (values[i] - 1000) / whole, share = expected[i] / static_cast<double>(direction.light * direction.direction.y);
                worst = std::max(worst, std::fabs(found - share));
                most = std::max(most, found);
                dark += share > 0.5;
            }
        }
    }
    CHECK(worst < 1e-3 && most < 1.00001 && dark > (quality == SOFT_SHADOWS_FINE ? 500000 : 125000), "shadows on the ground: up to %.5f off, up to %.5f of the light is missing, %d dark values",
          worst, most, dark);
}

/**
 * @brief light from a single direction: the shadow of a level square on the ground has its size and lies where it should, and the
 *        cone of the light makes its edges softer by as much as a circle would
 */
void test_blurred_shadow(const vec3d_t direction, const double height, const double radius) {
    constexpr double GROUND = -0.3, HALF = 0.5;
    constexpr int ROUNDS = 8, SIDE = 500;
    double all_area = 0.0, spread[2] = {}, off = 0.0, darkest = 0.0;
    for (int round = 0; round < ROUNDS; ++round) {
        // how soft an edge gets depends on where it is in the cells of the pictures, only the average is right. corners without a
        // triangle make the box around the mesh bigger, so it is always somewhere else
        mesh_t scene;
        add_level(&scene, {0.2, GROUND + height, -0.1}, HALF, true, {0.5f, 0.5f, 0.5f});
        const double before = 0.3 * round / ROUNDS, behind = 0.3 * (round * 3 % ROUNDS) / ROUNDS;
        for (const vec3d_t p : {vec3d_t{0.2 - HALF - before, GROUND + height, -0.1 - HALF - behind}, vec3d_t{0.2 + HALF + 0.3 - before, GROUND + height, -0.1 + HALF + 0.3 - behind}}) {
            scene.positions.push_back(to_float(p));
            scene.normals.push_back({0.0f, 1.0f, 0.0f});
            scene.colors.push_back({0.5f, 0.5f, 0.5f});
        }
        soft_shadows_t soft;
        const placed_mesh_t placed = {&scene, mat4f_identity()};
        CHECK(soft_shadows_aim(&soft, &placed, 1, static_cast<float>(GROUND), pbr_settings(&even_light()), 16, 0) && soft.work, "blurred shadow: no place for it");
        soft.work->directions = {{to_float(direction), 1.0f, 1.0f, static_cast<float>(radius)}};
        soft.work->from_above = 1;
        renderer_t renderer(2);
        CHECK(renderer.render_soft_shadows(&soft) && soft.ready, "blurred shadow: it isn't done");

        // sums over the ground: how much light is missing, where, and how far that is spread out
        const double step = static_cast<double>(soft.squares[1].step) * (soft.squares[1].size - 1) / SIDE;
        double all = 0.0, sums[2] = {}, squares[2] = {};
        for (int row = 0; row < SIDE; ++row) {
            for (int column = 0; column < SIDE; ++column) {
                const double at[2] = {static_cast<double>(soft.squares[1].x) + (column + 0.5) * step, static_cast<double>(soft.squares[1].z) + (row + 0.5) * step};
                const double missing = 1.0 - on_ground(soft, soft.ground_light, at[0], at[1]);
                all += missing;
                darkest = std::max(darkest, missing);
                for (int i = 0; i < 2; ++i) {
                    sums[i] += missing * at[i];
                    squares[i] += missing * at[i] * at[i];
                }
            }
        }
        all_area += all * step * step / ROUNDS;
        for (int i = 0; i < 2; ++i) spread[i] += (squares[i] / all - sums[i] / all * (sums[i] / all)) / ROUNDS;
        const double way = height / direction.y;
        off = std::max({off, std::fabs(sums[0] / all - (0.2 - direction.x * way)), std::fabs(sums[1] / all - (-0.1 - direction.z * way))});
    }
    CHECK(std::fabs(all_area - 1.0) < 0.01 && off < 0.012 && darkest > 0.9, "shadow of a square, height %.1f, radius %.2f: its area is %.4f, it lies up to %.4f off, and %.4f of the light is missing in it",
          height, radius, all_area, off, darkest);

    // the mean of the squares of the distances to the middle along an axis: a third of the square of half the side, and a quarter of
    // the square of the radius. slanted light has a longer way, and draws the circle out along the ground
    const double flat = std::sqrt(direction.x * direction.x + direction.z * direction.z), wide = radius * height / direction.y;
    const double along[2] = {flat > 0.0 ? direction.x / flat : 1.0, flat > 0.0 ? direction.z / flat : 0.0};
    double worst = 0.0;
    for (int i = 0; i < 2; ++i) {
        const double drawn_out = along[i] * along[i] / (direction.y * direction.y) + 1.0 - along[i] * along[i];
        worst = std::max(worst, std::fabs(spread[i] - HALF * HALF / 3.0 - 0.25 * wide * wide * drawn_out) / (0.25 * wide * wide + 1e-3));
    }
    CHECK(worst < 0.1, "shadow of a square, height %.1f, radius %.2f: its edges are %.4f times softer or harder than they should be, the squares are spread by %.4f and %.4f", height, radius, worst, spread[0],
          spread[1]);
}

/**
 * @brief the shadow of a level square on the ground, at different heights, against what the ground really sees of the light
 * @param slope how much more light comes from one side, 0 = the same from everywhere
 */
void test_square_shadow(const double height, const double slope) {
    constexpr double GROUND = 0.25, HALF = 0.5;
    const auto radiance = [slope](const vec3d_t d) { return 0.5 + slope * (0.35 * d.x + 0.14 * d.y); };
    const environment_t environment = environment_build([&](const vec3f_t d) -> vec3f_t {
        const auto l = static_cast<float>(radiance(to_double(d)));
        return {l, l, l};
    }, 64);
    mesh_t scene;
    add_level(&scene, {0.0, GROUND + height, 0.0}, HALF, true, {0.5f, 0.5f, 0.5f});
    const soft_shadows_t soft = compute(scene, static_cast<float>(GROUND), pbr_settings(&environment), 256, 0);

    const vec3d_t corners[4] = {{-HALF, height, -HALF}, {-HALF, height, HALF}, {HALF, height, HALF}, {HALF, height, -HALF}};
    const double all = 0.5 + slope * 0.14 * 2.0 / 3.0; // of the light on the ground, over pi
    double sum = 0.0, squares = 0.0, worst = 0.0, darkest = 0.0;
    int count = 0;
    for (double x = -1.45; x < 1.5; x += 0.1) {
        for (double z = -1.45; z < 1.5; z += 0.1) {
            const vec3d_t place = {x, 0.0, z};
            double missing = 0.0;
            if (slope == 0.0) {
                missing = polygon_share(place, {0.0, 1.0, 0.0}, corners);
            } else {
                constexpr int SIDE = 32;
                for (int k = 0; k < SIDE * SIDE; ++k) {
                    const vec3d_t to = vec3d_t{(k % SIDE + 0.5) / SIDE * 2.0 * HALF - HALF, height, (k / SIDE + 0.5) / SIDE * 2.0 * HALF - HALF} - place;
                    const double d2 = dot(to, to);
                    missing += radiance(unit(to)) * height * height / (d2 * d2) * (4.0 * HALF * HALF / (SIDE * SIDE)) / (PI * all);
                }
            }
            const double off = on_ground(soft, soft.ground_light, x, z) - (1.0 - missing);
            sum += off;
            squares += off * off;
            worst = std::max(worst, std::fabs(off));
            darkest = std::max(darkest, missing);
            ++count;
        }
    }
    const double average = sum / count, rms = std::sqrt(squares / count);
    CHECK(std::fabs(average) < 0.003 && rms < 0.01 && worst < 0.05, "square %.2f above the ground, light from one side %.1f: %.4f off on average, rms %.4f, up to %.4f where at most %.4f is missing", height,
          slope, average, rms, worst, darkest);
}

/**
 * @brief the first triangle a ray meets, SIZE_MAX = none
 */
struct tracer_t {
    struct triangle_t {
        vec3d_t corner, first, second;
    };
    std::vector<triangle_t> triangles;

    explicit tracer_t(const mesh_t &mesh) {
        for (size_t t = 0; t < mesh.triangle_count(); ++t) {
            const vec3d_t a = to_double(mesh.positions[mesh.indexes[t * 3]]);
            triangles.push_back({a, to_double(mesh.positions[mesh.indexes[t * 3 + 1]]) - a, to_double(mesh.positions[mesh.indexes[t * 3 + 2]]) - a});
        }
    }

    size_t hit(const vec3d_t from, const vec3d_t d) const {
        double closest = INFINITY;
        size_t which = SIZE_MAX;
        for (size_t t = 0; t < triangles.size(); ++t) {
            const triangle_t &tri = triangles[t];
            const vec3d_t p = cross(d, tri.second);
            const double det = dot(tri.first, p);
            if (std::fabs(det) < 1e-12) continue;
            const vec3d_t s = from - tri.corner, q = cross(s, tri.first);
            const double u = dot(s, p) / det, v = dot(d, q) / det, far = dot(tri.second, q) / det;
            if (u < 0.0 || v < 0.0 || u + v > 1.0 || far < 1e-6 || far >= closest) continue;
            closest = far;
            which = t;
        }
        return which;
    }
};

/**
 * @brief two directions along a surface
 */
void along_surface(const vec3d_t n, vec3d_t *first, vec3d_t *second) {
    *first = unit(cross(std::fabs(n.y) < 0.9 ? vec3d_t{0.0, 1.0, 0.0} : vec3d_t{1.0, 0.0, 0.0}, n));
    *second = cross(n, *first);
}

/**
 * @brief a sphere that almost touches a plate: surfaces that face each other look up the same points of the grid there
 */
void test_close_surfaces() {
    const environment_t even = environment_build([](vec3f_t) -> vec3f_t { return {1.0f, 1.0f, 1.0f}; }, 16);
    constexpr double HALF = 1.0, RADIUS = 0.35, GAP = 0.02;
    const vec3d_t middle = {0.1, RADIUS + GAP, -0.05};
    mesh_t scene;
    add_box(&scene, {-HALF, -0.2, -HALF}, {HALF, 0.0, HALF}, false, {0.5f, 0.5f, 0.5f});
    add_sphere(&scene, middle, RADIUS, {0.5f, 0.5f, 0.5f});
    scene.closed = true;
    const soft_shadows_t soft = compute(scene, -INFINITY, pbr_settings(&even), 256, 0);

    std::mt19937 rng(3);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    constexpr int PLACES = 2000;
    double squares[2] = {}, worst[2] = {};
    for (int i = 0; i < PLACES; ++i) {
        const double far = 1.5 * RADIUS * std::sqrt(uniform(rng)), angle = 2.0 * PI * uniform(rng);
        const vec3d_t place = {middle.x + far * std::cos(angle), 0.0, middle.z + far * std::sin(angle)};
        const double off = look_up(soft, place, {0.0, 1.0, 0.0}).from_all - (1.0 - sphere_share(place.x, place.z, middle, RADIUS, 0.0));
        squares[0] += off * off;
        worst[0] = std::max(worst[0], std::fabs(off));
    }
    // the lower half of the sphere sees the plate and nothing else
    constexpr double H = HALF;
    const vec3d_t corners[4] = {{-H, 0.0, -H}, {-H, 0.0, H}, {H, 0.0, H}, {H, 0.0, -H}};
    for (int i = 0; i < PLACES; ++i) {
        const double y = -uniform(rng), r = std::sqrt(1.0 - y * y), angle = 2.0 * PI * uniform(rng);
        const vec3d_t n = {r * std::cos(angle), y, r * std::sin(angle)};
        const double off = look_up(soft, middle + n * RADIUS, n).from_all - (1.0 - polygon_share(middle + n * RADIUS, n, corners));
        squares[1] += off * off;
        worst[1] = std::max(worst[1], std::fabs(off));
    }
    const double plate = std::sqrt(squares[0] / PLACES), sphere = std::sqrt(squares[1] / PLACES);
    CHECK(plate < 0.016 && worst[0] < 0.05 && sphere < 0.012 && worst[1] < 0.05, "close surfaces: rms %.4f, up to %.4f off on the plate, rms %.4f, up to %.4f on the sphere",
          plate, worst[0], sphere, worst[1]);
}

/**
 * @brief boxes that stand on a plate in light that comes mostly from one side, at random places against rays
 */
void test_against_rays(const double turn, const soft_shadows_quality_t quality) {
    const auto radiance = [](const vec3d_t d) { return 0.5 + 0.35 * d.x + 0.14 * d.y; };
    const environment_t environment = environment_build([&](const vec3f_t d) -> vec3f_t {
        const auto l = static_cast<float>(radiance(to_double(d)));
        return {l, l, l};
    }, 64);
    mesh_t scene;
    const vec3f_t gray = {0.5f, 0.5f, 0.5f};
    add_box(&scene, {-1.0, -0.2, -1.0}, {1.0, 0.0, 1.0}, false, gray);
    add_box(&scene, {-0.7, 0.0, -0.6}, {-0.1, 0.5, 0.1}, false, gray);
    add_box(&scene, {0.3, 0.0, -0.2}, {0.5, 1.1, 0.0}, false, gray);
    add_box(&scene, {0.1, 0.7, 0.2}, {0.9, 0.8, 0.8}, false, gray);
    scene.closed = true;
    render_settings_t settings = pbr_settings(&environment);
    settings.environment_turn = static_cast<float>(turn);
    const soft_shadows_t soft = compute(scene, -INFINITY, settings, 256, 0, quality);

    const tracer_t tracer(scene);
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    double sums[2] = {}, squares[2] = {}, dark = 0.0;
    int count = 0;
    for (int i = 0; i < 400; ++i) {
        const size_t t = static_cast<size_t>(uniform(rng) * static_cast<double>(scene.triangle_count()));
        double a = uniform(rng), b = uniform(rng);
        if (a + b > 1.0) a = 1.0 - a, b = 1.0 - b;
        const tracer_t::triangle_t &tri = tracer.triangles[t];
        const vec3d_t place = tri.corner + tri.first * a + tri.second * b, n = unit(cross(tri.first, tri.second));
        vec3d_t first, second;
        along_surface(n, &first, &second);
        // places where one box stands on another aren't surfaces
        if (tracer.hit(place - n * 1e-4, n) != t || tracer.hit(place + n * 1e-4, n) < SIZE_MAX) {
            if (tracer.hit(place + n * 1e-4, n) < SIZE_MAX && tracer.hit(place + n * 1e-4, n * -1.0) != t) continue;
        }
        constexpr int SIDE = 24;
        double all = 0.0, seen = 0.0, free = 0.0;
        for (int k = 0; k < SIDE * SIDE; ++k) {
            const double r = std::sqrt((k % SIDE + uniform(rng)) / SIDE), phi = 2.0 * PI * (k / SIDE + uniform(rng)) / SIDE;
            const vec3d_t d = first * (r * std::cos(phi)) + second * (r * std::sin(phi)) + n * std::sqrt(1.0 - r * r);
            const double light = radiance(turned(d, -turn));
            const bool open = tracer.hit(place + n * 1e-5, d) == SIZE_MAX;
            all += light;
            if (open) seen += light, free += 1.0;
        }
        if (free == 0.0) continue; // it lies under a box
        const found_t found = look_up(soft, place, n);
        const double off[2] = {found.from_light - seen / all, found.from_all - free / (SIDE * SIDE)};
        for (int k = 0; k < 2; ++k) {
            sums[k] += off[k];
            squares[k] += off[k] * off[k];
        }
        dark += 1.0 - seen / all;
        ++count;
    }
    const double average[2] = {sums[0] / count, sums[1] / count}, rms[2] = {std::sqrt(squares[0] / count), std::sqrt(squares[1] / count)};
    CHECK(count > 300 && dark / count > 0.1, "soft shadows against rays: %d places, %.3f dark", count, dark / count);
    CHECK(std::fabs(average[0]) < 0.004 && rms[0] < 0.02, "soft shadows against rays, turned by %.1f: %.4f off on average, rms %.4f", turn, average[0], rms[0]);
    CHECK(std::fabs(average[1]) < 0.004 && rms[1] < 0.02, "soft shadows against rays, turned by %.1f, evenly: %.4f off on average, rms %.4f", turn, average[1], rms[1]);
}

/**
 * @brief boxes on the ground, above it and through it, in light that comes mostly from one side: the ground at random places against
 *        rays. what lies below the ground doesn't matter
 */
void test_ground_against_rays(const double turn, const soft_shadows_quality_t quality) {
    constexpr double GROUND = -0.4;
    const auto radiance = [](const vec3d_t d) { return 0.5 + 0.35 * d.x + 0.14 * d.y; };
    const environment_t environment = environment_build([&](const vec3f_t d) -> vec3f_t {
        const auto l = static_cast<float>(radiance(to_double(d)));
        return {l, l, l};
    }, 64);
    mesh_t scene;
    const vec3f_t gray = {0.5f, 0.5f, 0.5f};
    add_box(&scene, {-0.7, GROUND, -0.6}, {-0.1, GROUND + 0.5, 0.1}, false, gray);
    add_box(&scene, {0.3, GROUND, -0.2}, {0.5, GROUND + 1.1, 0.0}, false, gray);
    add_box(&scene, {0.1, GROUND + 0.7, 0.2}, {0.9, GROUND + 0.8, 0.8}, false, gray);
    add_box(&scene, {-0.9, GROUND - 0.4, 0.4}, {-0.5, GROUND + 0.2, 0.8}, false, gray);
    add_box(&scene, {-0.2, GROUND - 0.8, -0.9}, {0.6, GROUND - 0.1, -0.4}, false, gray);
    scene.closed = true;
    render_settings_t settings = pbr_settings(&environment);
    settings.environment_turn = static_cast<float>(turn);
    const soft_shadows_t soft = compute(scene, static_cast<float>(GROUND), settings, 256, 0, quality);

    const tracer_t tracer(scene);
    std::mt19937 rng(23);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    double sum = 0.0, squares = 0.0, worst = 0.0, dark = 0.0;
    int count = 0;
    while (count < 400) {
        const vec3d_t place = {2.6 * uniform(rng) - 1.3, GROUND, 2.6 * uniform(rng) - 1.3};
        const auto in_box = [&](const double x0, const double x1, const double z0, const double z1) { return place.x > x0 && place.x < x1 && place.z > z0 && place.z < z1; };
        if (in_box(-0.7, -0.1, -0.6, 0.1) || in_box(0.3, 0.5, -0.2, 0.0) || in_box(-0.9, -0.5, 0.4, 0.8)) continue;
        constexpr int SIDE = 24;
        double all = 0.0, seen = 0.0;
        for (int k = 0; k < SIDE * SIDE; ++k) {
            const double r = std::sqrt((k % SIDE + uniform(rng)) / SIDE), phi = 2.0 * PI * (k / SIDE + uniform(rng)) / SIDE;
            const vec3d_t d = {r * std::cos(phi), std::sqrt(1.0 - r * r), r * std::sin(phi)};
            const double light = radiance(turned(d, -turn));
            all += light;
            if (tracer.hit(place, d) == SIZE_MAX) seen += light;
        }
        const double off = on_ground(soft, soft.ground_light, place.x, place.z) - seen / all;
        sum += off;
        squares += off * off;
        worst = std::max(worst, std::fabs(off));
        dark += 1.0 - seen / all;
        ++count;
    }
    const double average = sum / count, rms = std::sqrt(squares / count);
    // right behind a box that stands on the ground its shadow is a bit too soft: only its lit sides are known
    CHECK(dark / count > 0.1 && std::fabs(average) < 0.004 && rms < 0.02 && worst < 0.25, "ground against rays, turned by %.1f: %.4f off on average, rms %.4f, up to %.4f, %.3f dark", turn, average, rms,
          worst, dark / count);

    // the box below the ground alone has no shadow at all
    mesh_t below;
    add_box(&below, {-0.2, GROUND - 0.8, -0.9}, {0.6, GROUND - 0.1, -0.4}, false, gray);
    const soft_shadows_t nothing = compute(below, static_cast<float>(GROUND), settings, 32, 0, quality);
    CHECK(std::all_of(nothing.ground_light.begin(), nothing.ground_light.end(), [](const uint16_t v) { return v == 65535; }), "a box below the ground throws a shadow on it");
}

/**
 * @brief pictures with a small framebuffer
 */
struct picture_t {
    static constexpr uint32_t W = 120, H = 90;
    std::vector<uint32_t> color;
    std::vector<float> depth;
};

picture_t render(const std::vector<const mesh_t *> &meshes, const camera_t &camera, const render_settings_t &settings) {
    renderer_t renderer(2);
    buffers_t buf(picture_t::W, picture_t::H);
    const mat4f_t model = mat4f_identity();
    for (size_t i = 0; i < meshes.size(); ++i) renderer.render_mesh(buf.fb, buf.db, meshes[i], &model, &camera, &settings, i == 0 ? &BACKGROUND : nullptr);
    constexpr size_t PIXELS = size_t{picture_t::W} * picture_t::H;
    return {std::vector<uint32_t>(buf.fb->buffer, buf.fb->buffer + PIXELS), std::vector<float>(buf.db->buffer, buf.db->buffer + PIXELS)};
}

int picture_difference(const picture_t &a, const picture_t &b) {
    int worst = 0;
    for (size_t p = 0; p < a.color.size(); ++p) worst = std::max(worst, color_difference(a.color[p], b.color[p]));
    return worst;
}

camera_t test_camera() {
    camera_t camera;
    camera.distance = 3.2f;
    camera.yaw = 0.7f;
    camera.pitch = 0.4f;
    return camera;
}

/**
 * @brief a mesh on which nothing is in the way of anything looks as if there were no soft shadows. so does everything else as
 *        long as they aren't ready, and with every other shading
 */
void test_nothing_in_the_way() {
    mesh_t sphere, box;
    add_sphere(&sphere, {0.1, 0.0, 0.0}, 1.0, {0.6f, 0.7f, 0.4f});
    add_box(&box, {-0.8, -0.4, -0.6}, {0.7, 0.5, 0.9}, false, {0.6f, 0.7f, 0.4f});
    for (mesh_t *mesh : {&sphere, &box}) {
        mesh->closed = true;
        mesh->surfaces.resize(1);
        mesh->surfaces[0].metallic = 0.3f;
        mesh->surfaces[0].roughness = 0.3f;
        render_settings_t settings = pbr_settings(nullptr);
        const picture_t without = render({mesh}, test_camera(), settings);
        for (const uint32_t bounces : {0u, 2u}) {
            const soft_shadows_t soft = compute(*mesh, -INFINITY, settings, SOFT_SHADOWS_DIRECTIONS, bounces);
            double least = 1.0, most = 0.0;
            for (size_t i = 0; i < mesh->vertex_count(); ++i) {
                const found_t found = look_up(soft, to_double(mesh->positions[i]), to_double(mesh->normals[i]));
                least = std::min({least, found.from_light, found.from_all});
                most = std::max({most, found.bounced.x, found.bounced.y, found.bounced.z});
            }
            CHECK(least > (mesh == &sphere ? 0.9995 : 0.985) && most < 0.0005, "nothing in the way: a place gets %.4f of its light, another one %.4f from other surfaces", least, most);
            settings.soft_shadows = &soft;
            const int off = picture_difference(render({mesh}, test_camera(), settings), without);
            CHECK(off <= 1, "nothing in the way of the %s, %u bounces: up to %d of 255 off", mesh == &sphere ? "sphere" : "box", bounces, off);
            settings.soft_shadows = nullptr;
        }
    }

    // something in the way, but nobody may see it
    mesh_t plates;
    add_level(&plates, {0.0, -0.3, 0.0}, 1.0, true, {0.5f, 0.5f, 0.5f});
    add_level(&plates, {0.0, 0.2, 0.0}, 0.5, true, {0.5f, 0.5f, 0.5f});
    render_settings_t settings = pbr_settings(nullptr);
    soft_shadows_t soft = compute(plates, -INFINITY, settings, 64, 1);
    const picture_t without = render({&plates}, test_camera(), settings);
    settings.soft_shadows = &soft;
    CHECK(picture_difference(render({&plates}, test_camera(), settings), without) > 20, "two plates: there are no soft shadows");
    for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
        if (shade == SHADE_PBR) continue;
        render_settings_t other = settings;
        other.shade = static_cast<shade_mode_t>(shade);
        const picture_t with = render({&plates}, test_camera(), other);
        other.soft_shadows = nullptr;
        CHECK(with.color == render({&plates}, test_camera(), other).color, "soft shadows change %s shading", shade_mode_name(other.shade));
    }
    soft.ready = false;
    CHECK(render({&plates}, test_camera(), settings).color == without.color, "soft shadows are used before they are ready");
    soft.ready = true;
    soft.points.pop_back();
    CHECK(render({&plates}, test_camera(), settings).color == without.color, "soft shadows are used with a missing point");
}

/**
 * @brief a floor looks the same whether it only gets drawn, is another mesh or a part of the model, also when it lies a hair
 *        below the ground. with an occlusion map the darker one of both counts
 */
void test_floor() {
    constexpr float GROUND = -0.6f;
    const vec3f_t gray = {0.5f, 0.5f, 0.5f};
    mesh_t body, floor, both;
    add_sphere(&body, {0.0, 0.1, 0.0}, 0.6, gray);
    body.surfaces.resize(2);
    body.surfaces[1].emissive = {0.1f, 0.5f, 0.0f};
    body.triangle_surfaces.assign(body.triangle_count(), 1);
    add_box(&body, {-0.9, -0.5, -0.2}, {-0.4, -0.3, 0.8}, false, gray);
    body.triangle_surfaces.resize(body.triangle_count(), 0);
    add_level(&floor, {0.0, static_cast<double>(GROUND), 0.0}, 0.9, true, gray);
    both = body;
    add_level(&both, {0.0, static_cast<double>(GROUND), 0.0}, 0.9, true, gray);
    both.triangle_surfaces.resize(both.triangle_count(), 0);
    body.closed = true;

    render_settings_t settings = pbr_settings(nullptr);
    const mat4f_t here = mat4f_identity();
    renderer_t renderer(2);
    soft_shadows_t soft[3];
    const placed_mesh_t separate[2] = {{&body, here}, {&floor, here}}, one = {&both, here};
    camera_t near = test_camera();
    near.distance = 2.4f;
    const auto far_off = [](const picture_t &a, const picture_t &b, const int most) {
        int count = 0;
        for (size_t p = 0; p < a.color.size(); ++p) count += color_difference(a.color[p], b.color[p]) > most;
        return count;
    };
    const auto most_difference = [&soft](const auto &between) {
        double worst = 0.0;
        for (double x = -0.9; x <= 0.9; x += 0.05)
            for (double z = -0.9; z <= 0.9; z += 0.05)
                for (int i = 1; i < 3; ++i) worst = std::max(worst, between(soft[i], soft[0], x, z));
        return worst;
    };
    picture_t before = render({&body, &floor}, near, settings);
    for (const uint32_t bounces : {2u, 0u}) {
        CHECK(soft_shadows_aim(&soft[0], separate, 1, GROUND, settings, 256, bounces) && soft_shadows_aim(&soft[1], separate, 2, GROUND, settings, 256, bounces) &&
              soft_shadows_aim(&soft[2], &one, 1, GROUND, settings, 256, bounces), "floor: no place for soft shadows");
        picture_t pictures[3];
        for (int i = 0; i < 3; ++i) {
            CHECK(renderer.render_soft_shadows(&soft[i]), "floor: not done");
            settings.soft_shadows = &soft[i];
            pictures[i] = i < 2 ? render({&body, &floor}, near, settings) : render({&both}, near, settings);
        }
        settings.soft_shadows = nullptr;
        CHECK(far_off(pictures[0], before, 4) > 1000, "floor, %u bounces: there are no soft shadows, or no light from the surfaces", bounces);
        // the grid gets a bit coarser when the floor is in it, which shows where the box goes into the sphere
        CHECK(far_off(pictures[0], pictures[1], 8) < 50, "floor, %u bounces: %d pixels look different when it is another mesh", bounces, far_off(pictures[0], pictures[1], 8));
        CHECK(far_off(pictures[1], pictures[2], 4) < 10, "floor, %u bounces: %d pixels look different when it is a part of the model", bounces, far_off(pictures[1], pictures[2], 4));
        const double shadow = most_difference([](const soft_shadows_t &a, const soft_shadows_t &b, const double x, const double z) {
            return std::fabs(on_ground(a, a.ground_light, x, z) - on_ground(b, b.ground_light, x, z));
        });
        CHECK(shadow < 0.03, "floor, %u bounces: the shadow on the ground is up to %.4f different when there is a floor", bounces, shadow);
        if (bounces > 0) {
            const double light = most_difference([](const soft_shadows_t &a, const soft_shadows_t &b, const double x, const double z) {
                return difference(bounced_on_ground(a, x, z), bounced_on_ground(b, x, z));
            });
            const double most = bounced_on_ground(soft[0], 0.0, 0.0).y;
            CHECK(most > 0.2 && light < 0.1 * most, "floor: the light from the surfaces is up to %.4f different when there is a floor, the brightest place has %.4f", light, most);
        }
        // the program draws it a bit lower, all of its pixels have to get the light of the ground there
        picture_t lower[2];
        for (int i = 0; i < 2; ++i) {
            mesh_t below;
            add_level(&below, {0.0, static_cast<double>(GROUND - (i == 0 ? 0.03f : 0.06f) * soft[0].step), 0.0}, 0.9, true, gray);
            settings.soft_shadows = &soft[0];
            lower[i] = render({&body, &below}, near, settings);
            settings.soft_shadows = nullptr;
        }
        // some of those that lie right on it can be too high from rounding
        CHECK(far_off(lower[0], lower[1], 4) < 10 && far_off(lower[0], pictures[0], 4) < 60, "floor, %u bounces: %d and %d pixels look different when it is a bit lower", bounces,
              far_off(lower[0], lower[1], 4), far_off(lower[0], pictures[0], 4));
        before = pictures[0];
    }

    // a map that says 0.8 everywhere
    mesh_t mapped = floor;
    mapped.uvs.assign(4, {0.5f, 0.5f});
    mapped.textures = {plain_texture(0xFFFFFFFFu), plain_texture(0xFFCCFFFFu)};
    mapped.triangle_textures.assign(2, 0);
    mapped.surfaces.resize(1);
    mapped.surfaces[0].surface_map = 1;
    const picture_t only_map = render({&mapped}, near, settings);
    settings.soft_shadows = &soft[0];
    const picture_t only_soft = render({&floor}, near, settings), together = render({&mapped}, near, settings);
    int counts[2] = {}, wrong = 0;
    for (size_t p = 0; p < together.color.size(); ++p) {
        if (together.depth[p] == INFINITY) continue;
        const bool map_wins = channel(only_map.color[p], 8) < channel(only_soft.color[p], 8);
        ++counts[map_wins];
        wrong += color_difference(together.color[p], map_wins ? only_map.color[p] : only_soft.color[p]) > 3; // scattered and mirrored light choose for themselves
    }
    CHECK(wrong == 0 && counts[0] > 300 && counts[1] > 300, "occlusion map: %d of %d and %d pixels aren't the darker one of both", wrong, counts[0], counts[1]);
}

/**
 * @brief holes in a texture let the light through: half a plate throws the shadow of a plate that is half as big
 */
void test_cutouts() {
    const auto plate = [](const double right) {
        mesh_t mesh;
        add_quad(&mesh, {{-0.8, 0.0, 0.8}, {right, 0.0, 0.8}, {right, 0.0, -0.8}, {-0.8, 0.0, -0.8}}, {0.5f, 0.5f, 0.5f});
        return mesh;
    };
    const auto cut = [&](const uint32_t left, const uint32_t right) {
        mesh_t mesh = plate(0.8);
        mesh.uvs = {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
        mesh.textures = {make_texture(64, 2, [&](const uint32_t x, uint32_t) { return x < 32 ? left : right; })};
        mesh.textures[0].alpha_cutoff = 0.5f;
        mesh.triangle_textures.assign(2, 0);
        return mesh;
    };
    render_settings_t settings = pbr_settings(&even_light());
    const mesh_t half = plate(0.0), half_cut = cut(0xFFFFFFFFu, 0x00FFFFFFu), gone = cut(0x00FFFFFFu, 0x00FFFFFFu);
    const soft_shadows_t expected = compute(half, -0.5f, settings, 128, 0), actual = compute(half_cut, -0.5f, settings, 128, 1), none = compute(gone, -0.5f, settings, 64, 1);
    double worst = 0.0, darkest = 1.0;
    for (double x = -1.0; x <= 1.0; x += 0.1) {
        for (double z = -1.0; z <= 1.0; z += 0.1) {
            const double e = on_ground(expected, expected.ground_light, x, z);
            worst = std::max(worst, std::fabs(e - on_ground(actual, actual.ground_light, x, z)));
            darkest = std::min(darkest, e);
        }
    }
    CHECK(worst < 0.01 && darkest < 0.5, "cutouts: up to %.4f off, the darkest place has %.4f", worst, darkest);
    CHECK(std::count(none.ground_light.begin(), none.ground_light.end(), 65535) == static_cast<ptrdiff_t>(none.ground_light.size()), "cutouts: a plate that isn't there has a shadow");
}

// ---- light from other surfaces ----

// a square above y = 0 that glows downwards, half red and half blue
constexpr double SQUARE_HEIGHT = 0.9, SQUARE_HALF = 0.6;

void add_glowing_square(mesh_t *scene) {
    const size_t vertices = scene->vertex_count(), triangles = scene->triangle_count();
    add_level(scene, {0.0, SQUARE_HEIGHT, 0.0}, SQUARE_HALF, false, {0.0f, 0.0f, 0.0f});
    // u grows along x, v along z
    scene->uvs.assign(vertices, {0.0f, 0.0f});
    for (size_t i = vertices; i < scene->vertex_count(); ++i) scene->uvs.push_back({scene->positions[i].x > 0.0f ? 1.0f : 0.0f, scene->positions[i].z > 0.0f ? 1.0f : 0.0f});
    scene->textures = {plain_texture(0xFFFFFFFFu), make_texture(64, 64, [](const uint32_t x, uint32_t) { return x < 32 ? 0xFFFF0000u : 0xFF0000FFu; })};
    scene->triangle_textures.assign(scene->triangle_count(), 0);
    scene->surfaces.resize(2);
    scene->surfaces[1].emissive = {3.0f, 3.0f, 2.0f};
    scene->surfaces[1].emissive_map = 1;
    scene->triangle_surfaces.assign(triangles, 0);
    scene->triangle_surfaces.resize(scene->triangle_count(), 1);
}

/**
 * @brief the light of the glowing square on a surface that faces up
 */
vec3d_t from_glowing_square(const vec3d_t place) {
    constexpr double H = SQUARE_HALF, Y = SQUARE_HEIGHT;
    const vec3d_t red[4] = {{-H, Y, -H}, {0.0, Y, -H}, {0.0, Y, H}, {-H, Y, H}}, blue[4] = {{0.0, Y, -H}, {H, Y, -H}, {H, Y, H}, {0.0, Y, H}}, up = {0.0, 1.0, 0.0};
    return {3.0 * polygon_share(place, up, red), 0.0, 2.0 * polygon_share(place, up, blue)};
}

/**
 * @brief the glowing square above a white floor in the dark
 */
void test_glowing_square() {
    mesh_t scene;
    add_level(&scene, {0.0, 0.0, 0.0}, 1.0, true, {1.0f, 1.0f, 1.0f});
    add_glowing_square(&scene);
    const soft_shadows_t soft = compute(scene, -INFINITY, pbr_settings(&no_light()), 512, 1);
    CHECK(soft.bounced.size() == soft.points.size() / SOFT_POINT_NUMBERS * SOFT_BOUNCED_NUMBERS && soft.ground_bounced.empty(), "glowing square: there is no light, or some on ground that isn't there");
    vec3d_t sum = {0.0, 0.0, 0.0};
    double squares = 0.0, all = 0.0, worst = 0.0;
    int count = 0;
    for (double x = -0.9; x <= 0.9; x += 0.1) {
        for (double z = -0.9; z <= 0.9; z += 0.1) {
            const vec3d_t place = {x, 0.0, z}, up = {0.0, 1.0, 0.0}, expected = from_glowing_square(place);
            const vec3d_t off = look_up(soft, place, up).bounced - expected;
            sum = sum + off;
            squares += dot(off, off);
            all += expected.x + expected.z;
            worst = std::max(worst, difference(off, {0.0, 0.0, 0.0}));
            ++count;
        }
    }
    const double most = from_glowing_square({-SQUARE_HALF / 2, 0.0, 0.0}).x, rms = std::sqrt(squares / count);
    CHECK(all / count > 0.4 && std::fabs(sum.x) / count < 0.02 * most && std::fabs(sum.z) / count < 0.02 * most && std::fabs(sum.y) / count < 0.001 && rms < 0.06 * most && worst < 0.15 * most,
          "glowing square: red %.4f, green %.4f and blue %.4f off on average, rms %.4f, up to %.4f, the brightest place has %.4f", sum.x / count, sum.y / count, sum.z / count, rms, worst, most);
    // behind it, and with no bounces
    CHECK(difference(look_up(soft, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0}).bounced, {0.0, 0.0, 0.0}) < 0.03, "glowing square: the floor gets light from below");
    CHECK(compute(scene, -INFINITY, pbr_settings(&no_light()), 16, 0).bounced.empty(), "glowing square: there is light without a bounce");
}

/**
 * @brief the glowing square above the ground: what gets there, close to it and far away, and the picture of render_background()
 */
void test_square_above_ground() {
    mesh_t scene;
    add_glowing_square(&scene);
    const soft_shadows_t soft = compute(scene, 0.0f, pbr_settings(&no_light()), 64, 1);
    CHECK(soft.ground_bounced.size() == size_t{SOFT_GROUND_BOUNCED_SIZE} * SOFT_GROUND_BOUNCED_SIZE * 4, "square above the ground: %zu values", soft.ground_bounced.size());
    if (soft.ground_bounced.empty()) return;
    CHECK(compute(scene, 0.0f, pbr_settings(&no_light()), 16, 0).ground_bounced.empty(), "square above the ground: there is light without a bounce");

    vec3d_t sum = {0.0, 0.0, 0.0};
    double squares = 0.0, worst = 0.0;
    int count = 0;
    for (double x = -1.5; x <= 1.5; x += 0.06) {
        for (double z = -1.5; z <= 1.5; z += 0.06) {
            const vec3d_t off = bounced_on_ground(soft, x, z) - from_glowing_square({x, 0.0, z});
            sum = sum + off;
            squares += dot(off, off);
            worst = std::max(worst, difference(off, {0.0, 0.0, 0.0}));
            ++count;
        }
    }
    const double most = from_glowing_square({-SQUARE_HALF / 2, 0.0, 0.0}).x, average = difference(sum * (1.0 / count), {0.0, 0.0, 0.0}), rms = std::sqrt(squares / count);
    CHECK(average < 0.002 * most && rms < 0.02 * most && worst < 0.08 * most, "square above the ground: %.4f off on average, rms %.4f, up to %.4f, the brightest place has %.4f", average, rms, worst, most);
    // on circles around it, where the values are far apart
    for (const double far : {2.0, 3.0, 5.0, 10.0, 50.0}) {
        double expected = 0.0, found = 0.0, off = 0.0;
        constexpr int PLACES = 64;
        for (int i = 0; i < PLACES; ++i) {
            const double x = far * std::cos(2.0 * PI * i / PLACES), z = far * std::sin(2.0 * PI * i / PLACES);
            const vec3d_t e = from_glowing_square({x, 0.0, z}), f = bounced_on_ground(soft, x, z);
            expected += e.x / PLACES;
            found += f.x / PLACES;
            off += difference(e, f) / PLACES;
        }
        CHECK(std::fabs(found - expected) < 0.05 * expected + 0.00001 && off < 0.07 * expected + 0.00001, "square above the ground: %.7f instead of %.7f at a distance of %.0f, each place %.7f off", found, expected,
              far, off);
    }
    CHECK(difference(bounced_on_ground(soft, 1e9, -1e9), {0.0, 0.0, 0.0}) < 1e-6, "square above the ground: there is light at the end of the world");

    // the picture: the ground looks as much brighter as it gets more light. it is seen from below the square too
    constexpr uint32_t W = 160, H = 120;
    render_settings_t lit = pbr_settings(&even_light());
    lit.lighting.count = 1;
    lit.lighting.lights[0] = {{0.0f, 1.0f, 0.0f}, {0.2f, 0.6f, 0.0f}, {0.0f, 0.0f, 0.0f}, false};
    const vec3d_t color = {0.2, 0.3, 0.1}, all = {0.8, 1.2, 0.6}, around = {0.6 / 0.8, 0.6 / 1.2, 1.0};
    const hdr_image_t panorama = panorama_build([&](vec3f_t) { return to_float(color); }, 8);
    const soft_shadows_t with_light = compute(scene, 0.0f, lit, 256, 2);
    lit.soft_shadows = &with_light;
    camera_t camera;
    camera.target = {0.2f, 0.3f, 0.0f};
    camera.distance = 1.8f;
    camera.pitch = 0.25f;
    camera.yaw = 0.4f;
    ground_t ground;
    ground.height = 0.0f;
    renderer_t renderer(2);
    buffers_t buf(W, H), plain(W, H);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &panorama, &camera, &lit, &ground);
    const view_t view(camera, W, H);
    int off = 0, bright = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const vec3d_t ray = view.ray(x, y), eye = view.eye();
            vec3d_t share = {1.0, 1.0, 1.0};
            if (ray.y < 0.0) {
                const vec3d_t at = eye + ray * (-eye.y / ray.y), more = bounced_on_ground(with_light, at.x, at.z);
                const double shadow = 1.0 - on_ground(with_light, with_light.ground_light, at.x, at.z);
                share = {1.0 - shadow * around.x + more.x / all.x, 1.0 - shadow * around.y + more.y / all.y, 1.0 - shadow * around.z + more.z / all.z};
            }
            bright += share.x > 1.2 || share.z > 1.2;
            off = std::max(off, color_difference(buf.fb->buffer[y * W + x], to_argb(color * share)));
        }
    }
    CHECK(off <= 1 && bright > 1000, "square above the ground: the picture is up to %d of 255 off, %d bright pixels", off, bright);

    // ground at another height gets none of it, and neither does the sky, even if the camera is so close to the ground that all
    // of it seems to be right in front of it
    const auto same = [&](const uint32_t rows) {
        for (buffers_t *b : {&buf, &plain}) {
            b->clear();
            lit.soft_shadows = b == &buf ? &with_light : nullptr;
            renderer.render_background(b->fb, b->db, &panorama, &camera, &lit, &ground);
        }
        return std::equal(buf.fb->buffer, buf.fb->buffer + size_t{W} * rows, plain.fb->buffer);
    };
    ground.height -= 0.1f;
    CHECK(same(H), "square above the ground: light on ground it wasn't made for");
    ground.height = 0.0f;
    CHECK(!same(H), "square above the ground: no light on it");
    camera.target.y = 1e-6f;
    camera.pitch = 0.0f;
    CHECK(same(H / 2), "square above the ground: light in the sky");
}

/**
 * @brief an unlit square is no lamp, whatever it says about its glow, but it gives back the light it gets like a dull one
 */
void test_unlit_square() {
    mesh_t scene;
    add_glowing_square(&scene);
    scene.face_colors.assign(scene.triangle_count(), {0.9f, 0.6f, 0.3f});
    scene.surfaces[1].unlit = true;
    mesh_t dull = scene;
    dull.surfaces[1] = surface_t{};
    const auto most = [](const std::vector<float> &numbers) { return numbers.empty() ? 0.0f : *std::max_element(numbers.begin(), numbers.end()); };
    const soft_shadows_t dark = compute(scene, 0.0f, pbr_settings(&no_light()), 16, 2);
    CHECK(most(dark.bounced) == 0.0f && most(dark.ground_bounced) == 0.0f, "unlit square: it gives off light, up to %.4f", static_cast<double>(most(dark.ground_bounced)));
    const soft_shadows_t lit = compute(scene, 0.0f, pbr_settings(&even_light()), 32, 2), expected = compute(dull, 0.0f, pbr_settings(&even_light()), 32, 2);
    CHECK(lit.bounced == expected.bounced && lit.ground_bounced == expected.ground_bounced && lit.points == expected.points && lit.ground_light == expected.ground_light,
          "unlit square: it isn't the same as a dull one for the light around it");
    CHECK(most(lit.ground_bounced) > 0.05f, "unlit square: it gives back at most %.4f of the light", static_cast<double>(most(lit.ground_bounced)));
}

/**
 * @brief glowing strips and tubes about as wide as a step of the grid, in a scene that is much larger: few rays from the ground meet
 *        them, but it has to get as much light as they give, and evenly
 */
void test_narrow_lamps() {
    constexpr double GLOW = 2.0, HEIGHT = 0.5, HALF_LENGTH = 0.8, STEP = 2.0 / 59.0;
    struct lamp_t {
        int sides;         // 1 is a strip
        double width;      // in steps
        double turn, tilt; // around the y axis, and then up at its end
        double off, noise; // how much of its light can be too much or missing on average, and from place to place
        double stripes;    // how much a place can differ from those right beside it
    };
    // the round ones have 4 sides in every cell, so thin ones aren't as round any more
    constexpr lamp_t LAMPS[] = {{1, 1.0, 0.0, 0.0, 0.03, 0.12, 0.03},   {1, 1.0, 0.5, 0.2, 0.04, 0.12, 0.03},    {1, 2.0, 0.0, 0.0, 0.03, 0.04, 0.015},
                                {1, 3.0, 0.5, 0.2, 0.03, 0.04, 0.012},  {24, 1.0, 0.0, 0.0, 0.14, 0.07, 0.018},  {24, 2.0, 0.5, 0.2, 0.12, 0.045, 0.011},
                                {24, 4.0, 0.0, 0.0, 0.03, 0.03, 0.007}, {24, 6.0, 0.5, 0.2, 0.04, 0.045, 0.0055}};
    for (const lamp_t &lamp : LAMPS) {
        const vec3d_t along = {std::cos(lamp.tilt) * std::cos(lamp.turn), std::sin(lamp.tilt), std::cos(lamp.tilt) * std::sin(lamp.turn)};
        const vec3d_t across = {-std::sin(lamp.turn), 0.0, std::cos(lamp.turn)}, up = cross(across, along), half = along * HALF_LENGTH;
        const auto edge = [&](const int number) {
            const double radius = 0.5 * lamp.width * STEP, angle = lamp.sides == 1 ? PI * number : 2.0 * PI * number / lamp.sides;
            return vec3d_t{0.0, HEIGHT, 0.0} + across * (std::cos(angle) * radius) + up * (std::sin(angle) * radius);
        };
        mesh_t scene;
        for (int i = 0; i < lamp.sides; ++i) add_quad(&scene, {edge(i) - half, edge(i) + half, edge(i + 1) + half, edge(i + 1) - half}, {0.0f, 0.0f, 0.0f});
        const std::vector<vec3f_t> corners = scene.positions, normals = scene.normals;
        scene.triangle_surfaces.assign(scene.triangle_count(), 0);
        for (const double side : {-1.0, 1.0}) add_level(&scene, {0.9 * side, 1.5, 0.9 * side}, 0.1, false, {0.0f, 0.0f, 0.0f});
        scene.triangle_surfaces.resize(scene.triangle_count(), 1);
        scene.surfaces.resize(2);
        scene.surfaces[0].emissive = {static_cast<float>(GLOW), 0.0f, 0.0f};
        const soft_shadows_t soft = compute(scene, 0.0f, pbr_settings(&no_light()), 16, 1);

        // how much too bright a place is
        const auto off = [&](const double x, const double z) {
            const vec3d_t place = {x, 0.0, z};
            double expected = 0.0;
            for (size_t v = 0; v < corners.size(); v += 4) {
                const vec3d_t quad[4] = {to_double(corners[v]), to_double(corners[v + 1]), to_double(corners[v + 2]), to_double(corners[v + 3])};
                if (lamp.sides == 1 || dot(place - quad[0], to_double(normals[v])) > 0.0) expected += GLOW * polygon_share(place, {0.0, 1.0, 0.0}, quad);
            }
            return bounced_on_ground(soft, x, z).x / expected - 1.0;
        };
        // even light is the same as some steps away, on average
        double squares = 0.0, sum = 0.0;
        int count = 0;
        constexpr double AROUND = 5.0 * STEP;
        for (double x = -0.8; x <= 0.8; x += 0.08) {
            for (double z = -0.6; z <= 0.6; z += 0.08) {
                const double here = off(x, z), noise = here - 0.25 * (off(x - AROUND, z) + off(x + AROUND, z) + off(x, z - AROUND) + off(x, z + AROUND));
                squares += noise * noise;
                sum += here;
                ++count;
            }
        }
        const double average = sum / count, noise = std::sqrt(squares / count);
        CHECK(std::fabs(average) < lamp.off && noise < lamp.noise, "narrow lamps: with %d sides and %.0f steps wide %.3f of the light is too much on average, and it varies by %.3f of it from place to place", lamp.sides,
              lamp.width, average, noise);

        // the light of a row of places is about the average of that of the rows beside it, or there are stripes
        const auto value = [&](const size_t x, const size_t z) { return static_cast<double>(soft.ground_bounced[(z * SOFT_GROUND_BOUNCED_SIZE + x) * 4]); };
        constexpr size_t FIRST = SOFT_GROUND_BOUNCED_SIZE / 2 - 20, LAST = FIRST + 40;
        double differences = 0.0;
        for (size_t z = FIRST; z < LAST; ++z) {
            for (size_t x = FIRST; x < LAST; ++x) {
                const double here = value(x, z), along_x = 0.5 * (value(x - 1, z) + value(x + 1, z)) / here - 1.0, along_z = 0.5 * (value(x, z - 1) + value(x, z + 1)) / here - 1.0;
                differences += 0.5 * (along_x * along_x + along_z * along_z);
            }
        }
        const double stripes = std::sqrt(differences / ((LAST - FIRST) * (LAST - FIRST)));
        CHECK(stripes < lamp.stripes, "narrow lamps: with %d sides and %.0f steps wide the light of a place differs from that beside it by %.4f of it", lamp.sides, lamp.width, stripes);
    }
}

/**
 * @brief a narrow lamp and a dark ball that stands on the ground below it: its shadow has to stay at its foot, and what still gets
 *        there from the lamp has to be even, although few of the rays that aren't stopped by the ball meet the lamp
 */
void test_ball_below_lamp() {
    constexpr double GLOW = 2.0, HEIGHT = 0.9, HALF_LENGTH = 0.9, HALF_WIDTH = 0.04, RADIUS = 0.15;
    const vec3d_t middle = {0.1, RADIUS, 0.35};
    mesh_t scene;
    add_quad(&scene, {{-HALF_LENGTH, HEIGHT, -HALF_WIDTH}, {HALF_LENGTH, HEIGHT, -HALF_WIDTH}, {HALF_LENGTH, HEIGHT, HALF_WIDTH}, {-HALF_LENGTH, HEIGHT, HALF_WIDTH}}, {0.0f, 0.0f, 0.0f});
    scene.triangle_surfaces.assign(scene.triangle_count(), 0);
    add_sphere(&scene, middle, RADIUS, {0.0f, 0.0f, 0.0f});
    scene.triangle_surfaces.resize(scene.triangle_count(), 1);
    scene.surfaces.resize(2);
    scene.surfaces[0].emissive = {static_cast<float>(GLOW), 0.0f, 0.0f};
    const soft_shadows_t soft = compute(scene, 0.0f, pbr_settings(&no_light()), 16, 1);

    // the lamp in pieces, each of them can be seen or not
    const auto light = [&](const vec3d_t place) {
        constexpr int PIECES = 180;
        double sum = 0.0;
        for (int i = 0; i < PIECES; ++i) {
            const double x = HALF_LENGTH * ((2.0 * i + 1.0) / PIECES - 1.0);
            const vec3d_t to = vec3d_t{x, HEIGHT, 0.0} - place, d = unit(to), off = middle - place;
            const double along = dot(off, d), beside2 = dot(off, off) - along * along;
            if (along > 0.0 && beside2 < RADIUS * RADIUS) continue;
            sum += d.y * d.y / dot(to, to);
        }
        return GLOW * sum * (2.0 * HALF_LENGTH / PIECES) * (2.0 * HALF_WIDTH) / PI;
    };
    double most = 0.0, squares = 0.0, worst = 0.0, darkest = 1.0, sum = 0.0;
    int count = 0;
    for (double x = -0.3; x <= 0.3; x += 0.02) {
        for (double z = -0.3; z <= 0.3; z += 0.02) {
            const vec3d_t place = {middle.x + x, 0.0, middle.z + z};
            if (x * x + z * z < 0.0016) continue; // the ball covers it
            const double expected = light(place), off = bounced_on_ground(soft, place.x, place.z).x - expected;
            most = std::max(most, expected);
            darkest = std::min(darkest, expected);
            squares += off * off;
            sum += off;
            worst = std::max(worst, std::fabs(off));
            ++count;
        }
    }
    const double average = sum / count, rms = std::sqrt(squares / count);
    CHECK(most > 0.05 && darkest < 0.01 * most && std::fabs(average) < 0.04 * most && rms < 0.073 * most && worst < 0.42 * most,
          "ball below a lamp: %.4f off on average, rms %.4f, up to %.4f, the brightest place has %.4f and the darkest %.4f", average, rms, worst, most, darkest);
}

/**
 * @brief the part of a polygon in a box, cut out along one side of it after the other
 */
std::vector<vec3d_t> cut_out(std::vector<vec3d_t> polygon, const std::array<double, 3> low, const std::array<double, 3> high) {
    for (size_t side = 0; side < 6; ++side) {
        const auto inside = [&](const vec3d_t p) {
            const std::array<double, 3> v = {p.x, p.y, p.z};
            return side < 3 ? v[side] - low[side] : high[side - 3] - v[side - 3];
        };
        std::vector<vec3d_t> rest;
        for (size_t i = 0; i < polygon.size(); ++i) {
            const vec3d_t a = polygon[i], b = polygon[(i + 1) % polygon.size()];
            const double in_a = inside(a), in_b = inside(b);
            if (in_a >= 0.0) rest.push_back(a);
            if ((in_a >= 0.0) != (in_b >= 0.0)) rest.push_back(a + (b - a) * (in_a / (in_a - in_b)));
        }
        polygon.swap(rest);
    }
    return polygon;
}

/**
 * @return the normal of a polygon, as long as its area
 */
vec3d_t area_of(const std::vector<vec3d_t> &polygon) {
    vec3d_t sum = {0.0, 0.0, 0.0};
    for (size_t i = 2; i < polygon.size(); ++i) sum = sum + cross(polygon[i - 1] - polygon[0], polygon[i] - polygon[0]) * 0.5;
    return sum;
}

/**
 * @brief what the cells of the grid know about the surfaces in them, against triangles cut in double
 * @param closed then only the fronts count
 * @param mirrored the mesh is a mirror image, and its matrix makes the same scene of it
 */
void test_cells(const bool closed, const bool mirrored) {
    using namespace render_detail;
    constexpr double BEHIND = 0.01; // surfaces belong to the cells this far behind them
    constexpr double BEYOND = 0.02; // and count this far beyond where they are
    std::mt19937 rng(47);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    const auto any = [&](const double size) -> vec3d_t {
        const double x = uniform(rng) * size, y = uniform(rng) * size;
        return {x, y, uniform(rng) * size};
    };
    // the first two make the scene as large as the grid has steps, so every whole number is exactly between two cells
    constexpr double SIZE = 59.0;
    struct triangle_t {
        std::array<vec3d_t, 3> corners;
        vec3d_t flat, normal; // the normal of its front that the corners say, and the one it is shaded with
    };
    std::vector<triangle_t> triangles;
    const auto add = [&](const std::array<vec3d_t, 3> &t) {
        const vec3d_t across = cross(t[1] - t[0], t[2] - t[0]);
        if (dot(across, across) < 0.01) return;
        // in a broken mesh that can even be the other side
        const vec3d_t flat = unit(across), normal = unit(flat + any(0.4));
        triangles.push_back({t, flat, triangles.size() % 6 == 4 ? normal * -1.0 : normal});
    };
    add({{{0.0, 0.0, 0.0}, {0.0, SIZE, 0.0}, {0.0, 20.0, SIZE}}});
    add({{{SIZE, SIZE, SIZE}, {SIZE, 0.0, 30.0}, {SIZE, 13.0, 0.0}}});
    while (triangles.size() < 100) {
        const size_t i = triangles.size();
        const double size = i < 60 ? 0.9 : 0.5 * SIZE;
        const vec3d_t middle = vec3d_t{SIZE, SIZE, SIZE} * 0.5 + any(0.5 * SIZE - size);
        const auto corner = [&]() -> vec3d_t {
            const vec3d_t p = middle + any(size);
            if (i % 3 != 0) return to_double(to_float(p));
            // some lie flat between cells and have their corners there too
            const vec3d_t whole = {std::floor(p.x), std::floor(p.y), std::floor(p.z)};
            if (i % 9 == 0) return {std::floor(middle.x), whole.y, whole.z};
            if (i % 9 == 3) return {whole.x, std::floor(middle.y), whole.z};
            return {whole.x, whole.y, std::floor(middle.z)};
        };
        const vec3d_t a = corner(), b = corner();
        add({a, b, corner()});
    }

    const std::array<vec3f_t, 3> colors = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}};
    mesh_t mesh;
    placed_mesh_t placed = {&mesh, mat4f_identity()};
    if (mirrored) placed.model_matrix.m[0][0] = -1.0f;
    const auto to_mesh = [mirrored](const vec3d_t v) { return to_float({mirrored ? -v.x : v.x, v.y, v.z}); };
    for (size_t i = 0; i < triangles.size(); ++i) {
        const triangle_t &t = triangles[i];
        for (const size_t corner : {0, mirrored ? 2 : 1, mirrored ? 1 : 2}) {
            mesh.indexes.push_back(static_cast<uint32_t>(mesh.positions.size()));
            mesh.positions.push_back(to_mesh(t.corners[corner]));
            mesh.normals.push_back(to_mesh(t.normal));
            mesh.colors.push_back(colors[i % 3]);
        }
        mesh.face_normals.push_back(to_mesh(t.normal));
        mesh.face_colors.push_back(colors[i % 3]);
        mesh.triangle_surfaces.push_back(i % 2);
    }
    mesh.uniform_color = false;
    mesh.closed = closed;
    mesh.surfaces.resize(2);
    mesh.surfaces[1].emissive = {3.0f, 2.0f, 1.0f};

    render_settings_t settings = pbr_settings(&no_light());
    const vec3d_t to_light = {1.0, 2.0, -2.0}, lamp = {0.5, 0.25, 1.0};
    settings.lighting.count = 1;
    settings.lighting.lights[0] = {to_float(to_light), to_float(lamp), {0.0f, 0.0f, 0.0f}, false};
    renderer_t renderer(3);
    soft_shadows_t soft;
    CHECK(soft_shadows_aim(&soft, &placed, 1, -INFINITY, settings, 16, 1), "cells: no place for soft shadows");
    while (soft.work && soft.work->stage < SOFT_HITS) renderer.render_soft_shadows(&soft, 1);
    CHECK(soft.work && soft.work->stage == SOFT_HITS, "cells: there are none");
    CHECK(soft.step == 1.0f && soft.low.x == -2.0f && soft.low.y == -2.0f && soft.low.z == -2.0f, "cells: the grid isn't where the test wants it");
    if (!soft.work) return;

    // the same from the triangles: 6 sides of fronts per cell, then 6 of backs, all as sums weighted by the area
    struct expected_t {
        double area = 0.0;
        vec3d_t place = {}, normal = {}, flat = {}, color = {}, light = {};
        std::array<double, 3> low = {1e9, 1e9, 1e9}, high = {-1e9, -1e9, -1e9};
    };
    const soft_cells_t cells(soft);
    std::unordered_map<uint32_t, std::array<expected_t, 12>> expected; // of the cells that have something
    for (size_t t = 0; t < triangles.size(); ++t) {
        const triangle_t &triangle = triangles[t];
        const vec3d_t flat = triangle.flat;
        std::vector<vec3d_t> corners;
        std::array<double, 3> first = {1e9, 1e9, 1e9}, last = {-1e9, -1e9, -1e9};
        for (const vec3d_t &p : triangle.corners) {
            const vec3d_t c = p + vec3d_t{2.0, 2.0, 2.0} - flat * BEHIND;
            corners.push_back(c);
            first = {std::min(first[0], c.x), std::min(first[1], c.y), std::min(first[2], c.z)};
            last = {std::max(last[0], c.x), std::max(last[1], c.y), std::max(last[2], c.z)};
        }
        for (int z = static_cast<int>(first[2]); z < last[2]; ++z) {
            for (int y = static_cast<int>(first[1]); y < last[1]; ++y) {
                for (int x = static_cast<int>(first[0]); x < last[0]; ++x) {
                    const std::vector<vec3d_t> part = cut_out(corners, {1.0 * x, 1.0 * y, 1.0 * z}, {x + 1.0, y + 1.0, z + 1.0});
                    const double area = dot(area_of(part), flat);
                    if (!(area > 0.0)) continue;
                    vec3d_t middle = flat * BEHIND;
                    for (size_t i = 2; i < part.size(); ++i) middle = middle + (part[0] + part[i - 1] + part[i]) * (dot(area_of({part[0], part[i - 1], part[i]}), flat) / (3.0 * area));
                    for (const bool back : {false, true}) {
                        if (back && closed) continue;
                        const vec3d_t towards = triangle.normal * (back ? -1.0 : 1.0), color = to_double(colors[t % 3]);
                        expected_t &e = expected[cells.at(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z))][soft_facing(to_float(towards)) + (back ? 6 : 0)];
                        e.area += area;
                        e.place = e.place + middle * area;
                        e.normal = e.normal + towards * area;
                        e.flat = e.flat + flat * (dot(flat, towards) > 0.0 ? area : -area);
                        e.color = e.color + color * area;
                        e.light = e.light + (to_double(mesh.surfaces[t % 2].emissive) + color * lamp * std::max(dot(towards, unit(to_light)), 0.0)) * area;
                        for (const vec3d_t &p : part) {
                            e.low = {std::min(e.low[0], p.x), std::min(e.low[1], p.y), std::min(e.low[2], p.z)};
                            e.high = {std::max(e.high[0], p.x), std::max(e.high[1], p.y), std::max(e.high[2], p.z)};
                        }
                    }
                }
            }
        }
    }

    // how much of the plane of a side is covered in its box, seen along the axis it faces: by itself and by the others that face
    // that way too, as far as they are in the box
    const auto covered_by = [&](const uint32_t cell, const std::array<expected_t, 12> &there, const uint32_t f) {
        const auto numbers = [](const vec3d_t v) { return std::array<double, 3>{v.x, v.y, v.z}; };
        const expected_t &e = there[f];
        const uint32_t axis = f / 2;
        double shadow = 0.0;
        for (uint32_t other = 0; other < 6; ++other) {
            const expected_t &o = there[other];
            double share = numbers(o.flat)[axis] * (f % 2 == 0 ? 1.0 : -1.0);
            if (!(o.area > 0.0) || !(share > 0.0)) continue;
            for (uint32_t a = 0; a < 3; ++a) {
                if (a != axis && other != f) share *= std::clamp((std::min(e.high[a], o.high[a]) - std::max(e.low[a], o.low[a]) + 1e-4) / (o.high[a] - o.low[a] + 1e-4), 0.0, 1.0);
            }
            shadow += share;
        }
        std::array<double, 3> low = e.low, high = e.high;
        const uint32_t steps[3] = {1, cells.row, cells.layer}, begins = cell / steps[axis] % (axis == 0 ? cells.row : axis == 1 ? cells.layer / cells.row : cells.count) - 1;
        low[axis] = begins;
        high[axis] = begins + 1.0;
        // when the normals of a surface disagree about its front, the place behind it can be outside of the box
        const vec3d_t n = unit(e.normal), behind = e.place * (1.0 / e.area) - n * BEHIND;
        const vec3d_t p = {std::clamp(behind.x, low[0], high[0]), std::clamp(behind.y, low[1], high[1]), std::clamp(behind.z, low[2], high[2])};
        const vec3d_t across = unit(cross(n, std::fabs(n.x) < 0.5 ? vec3d_t{1.0, 0.0, 0.0} : vec3d_t{0.0, 1.0, 0.0})) * 9.0, along = cross(n, across);
        const double plane = std::fabs(numbers(area_of(cut_out({p + across, p + along, p - across, p - along}, low, high)))[axis]);
        return shadow < plane ? shadow / plane : 1.0;
    };

    // tiny pieces count as little as they are big
    const soft_shadows_work_t &work = *soft.work;
    double area = 0.0, place = 0.0, normal = 0.0, color = 0.0, box = 0.0, covered = 0.0;
    size_t sides = 0, missing = 0, more = 0, wrong = 0, together = 0, partly = 0;
    for (const auto &[cell, there] : expected) {
        std::array<std::pair<const soft_side_t *, const soft_extent_t *>, 12> found = {};
        for (uint32_t plane = work.cells[cell]; plane < work.cells[cell] + work.marks[cell]; ++plane) {
            const uint32_t both = work.plane_sides[plane] & 1;
            const soft_side_t *s = &work.sides[work.plane_sides[plane] >> 1];
            const float *numbers = &work.planes[size_t{plane} * 4];
            wrong += both == (closed ? 1u : 0u) || s->counts != 1.0f || (both && s[1].counts != 0.1f);
            wrong += numbers[0] != s->normal.x || numbers[1] != s->normal.y || numbers[2] != s->normal.z || std::fabs(numbers[3] - vec3f_dot(s->normal, s->place)) > 1e-4f;
            for (uint32_t back = 0; back <= both; ++back) found[soft_facing(s[back].normal) + back * 6] = {&s[back], &work.extents[plane]};
        }
        const auto surfaces = std::count_if(there.begin(), there.begin() + 6, [](const expected_t &e) { return e.area > 1e-3; });
        for (uint32_t f = 0; f < 12; ++f) {
            const expected_t &e = there[f];
            const auto [side, extent] = found[f];
            if (!side || e.area < 1e-3) {
                missing += !side && e.area > 1e-3;
                more += side && side->area > 2e-3f;
                continue;
            }
            ++sides;
            area = std::max(area, std::fabs(static_cast<double>(side->area) - e.area));
            place = std::max(place, e.area * difference(to_double(side->place), e.place * (1.0 / e.area)));
            normal = std::max(normal, difference(to_double(side->normal), unit(e.normal)));
            color = std::max({color, e.area * difference(to_double(side->color), e.color * (1.0 / e.area)), e.area * difference(to_double(side->light), e.light * (1.0 / e.area))});
            // the plane goes a little further than the surfaces, and as far as it likes along the axis that it faces
            for (uint32_t a = 0; a < 3; ++a) {
                if (a == f % 6 / 2) {
                    wrong += extent->low[a] != -INFINITY || extent->high[a] != INFINITY;
                } else {
                    box = std::max({box, std::fabs(static_cast<double>(extent->low[a]) + BEYOND - e.low[a]), std::fabs(static_cast<double>(extent->high[a]) - BEYOND - e.high[a])});
                }
            }
            wrong += extent->low[3] != 0.0f;
            if (f >= 6) continue; // both sides of a surface have the same plane
            covered = std::max(covered, e.area * std::fabs(static_cast<double>(extent->high[3]) - covered_by(cell, there, f)));
            partly += extent->high[3] < 0.7f;
            together += surfaces > 1 && extent->high[3] < 0.99f;
        }
    }
    for (uint32_t cell = 0; cell < cells.count; ++cell) {
        if (work.marks[cell] == SOFT_OUTSIDE || expected.count(cell) > 0) continue;
        for (uint32_t i = 0; i < work.marks[cell]; ++i) more += work.sides[work.plane_sides[work.cells[cell] + i] >> 1].area > 1e-3f;
    }
    CHECK(sides > 5000 && missing == 0 && more == 0 && wrong == 0, "cells: %zu of %zu sides are missing, there are %zu more, and %zu count or cover something else", missing, sides, more, wrong);
    CHECK(area < 0.001 && place < 0.001 && normal < 0.001 && color < 0.003 && box < 0.003, "cells: areas are up to %.5f, places %.5f, normals %.5f, colors %.5f and boxes %.5f off", area, place, normal, color, box);
    CHECK(partly > 1500 && together > 300 && covered < 0.003, "cells: up to %.5f off in how much of a plane is covered, %zu cover a small part, %zu a part of one next to others", covered, partly, together);
}

/**
 * @brief a plate that glows a little close above the ground. most of the light between them has gone back and forth, so it takes
 *        all of the bounces
 */
void test_plate_above_ground() {
    constexpr double HEIGHT = 0.4, HALF = 1.0, SIDE = 0.1;
    mesh_t plate;
    add_level(&plate, {0.0, HEIGHT, 0.0}, HALF, false, {0.9f, 0.5f, 0.9f});
    plate.surfaces.resize(1);
    plate.surfaces[0].emissive = {0.5f, 0.5f, 0.0f};
    // the ground gives back 0.8 of the red and the green light
    const environment_t dim = environment_build([](const vec3f_t d) { return d.y > 0.0f ? vec3f_t{1e-4f, 1e-4f, 1e-4f} : vec3f_t{0.8e-4f, 0.8e-4f, 0.8e-4f}; }, 64);
    const soft_shadows_t soft = compute(plate, 0.0f, pbr_settings(&dim), 64, 4);

    // both of them in squares, which give each other light until it doesn't get any more
    constexpr int ON_PLATE = 20, AROUND = 10, ON_GROUND = ON_PLATE + 2 * AROUND;
    const auto share = [&](const int plate_x, const int plate_z, const int x, const int z) {
        const double u = (plate_x + AROUND - x) * SIDE, v = (plate_z + AROUND - z) * SIDE, r2 = u * u + v * v + HEIGHT * HEIGHT;
        return HEIGHT * HEIGHT * SIDE * SIDE / (PI * r2 * r2);
    };
    const auto for_all = [&](const auto &what) {
        for (int a = 0; a < ON_PLATE * ON_PLATE; ++a) {
            for (int b = 0; b < ON_GROUND * ON_GROUND; ++b) what(static_cast<size_t>(a), static_cast<size_t>(b), share(a % ON_PLATE, a / ON_PLATE, b % ON_GROUND, b / ON_GROUND));
        }
    };
    const double glow = 0.5;
    const float colors[2] = {linear(0.9f), linear(0.5f)};
    double squares = 0.0, most = 0.0, alone = 0.0, back = 0.0;
    int count = 0;
    for (int c = 0; c < 2; ++c) {
        std::vector<double> on_plate(ON_PLATE * ON_PLATE, 0.0), on_ground(ON_GROUND * ON_GROUND, 0.0);
        for (int bounce = 0; bounce < 25; ++bounce) {
            std::fill(on_ground.begin(), on_ground.end(), 0.0);
            for_all([&](const size_t a, const size_t b, const double part) { on_ground[b] += (glow + static_cast<double>(colors[c]) * on_plate[a]) * part; });
            if (bounce == 0 && c == 0) alone = *std::max_element(on_ground.begin(), on_ground.end());
            std::fill(on_plate.begin(), on_plate.end(), 0.0);
            for_all([&](const size_t a, const size_t b, const double part) { on_plate[a] += 0.8 * on_ground[b] * part; });
        }
        const auto light = [c](const vec3d_t v) { return c == 0 ? v.x : v.y; };
        const auto middle = [](const int i, const int all) { return (i + 0.5 - 0.5 * all) * SIDE; };
        for (int b = 0; b < ON_GROUND * ON_GROUND; ++b) {
            const double off = light(bounced_on_ground(soft, middle(b % ON_GROUND, ON_GROUND), middle(b / ON_GROUND, ON_GROUND))) - on_ground[static_cast<size_t>(b)];
            squares += off * off;
            ++count;
        }
        most = std::max(most, *std::max_element(on_ground.begin(), on_ground.end()));
        for (int a = 0; a < ON_PLATE * ON_PLATE; ++a) {
            const vec3d_t place = {middle(a % ON_PLATE, ON_PLATE), HEIGHT, middle(a / ON_PLATE, ON_PLATE)};
            back = std::max(back, std::fabs(light(look_up(soft, place, {0.0, -1.0, 0.0}).bounced) - on_plate[static_cast<size_t>(a)]));
        }
    }
    const double rms = std::sqrt(squares / count);
    CHECK(most > 1.4 * alone && rms < 0.03 * most && back < 0.06 * most,
          "plate above the ground: rms %.4f off on the ground and up to %.4f on the plate, the brightest place on the ground has %.4f, %.4f of it from the first bounce", rms, back, most, alone);
}

/**
 * @brief what comes back to the glowing square from the ground: as much of the light that gets there as the ground seems to give
 *        back of the light around it
 */
void test_light_from_ground() {
    mesh_t scene;
    add_glowing_square(&scene);
    const auto light_of = [](const vec3f_t below) {
        return environment_build([below](const vec3f_t d) { return d.y > 0.0f ? vec3f_t{1e-4f, 1e-4f, 1e-4f} : below; }, 64);
    };
    // there is almost no light but that of the square. level ground gets 2 of it from around and 1 from the lamp, and seems to
    // give back a fifth of the red light and 0.8 of the blue. more than all of it is too much
    const environment_t dim = light_of({0.3e-4f, 0.7e-4f, 1.2e-4f}), odd = light_of({5e-4f, 1e-4f, 0.0f});
    render_settings_t settings[2] = {pbr_settings(&dim), pbr_settings(&odd)};
    settings[0].environment_brightness = 2.0f;
    settings[0].lighting.count = 1;
    settings[0].lighting.lights[0] = {{0.0f, 2.0f, 0.0f}, {1e-4f, 1e-4f, 1e-4f}, {0.0f, 0.0f, 0.0f}, false};
    const vec3d_t gives_back[2] = {{0.2, 0.0, 0.8}, {1.0, 0.0, 0.0}};
    soft_shadows_t soft[2];
    for (int i = 0; i < 2; ++i) soft[i] = compute(scene, 0.0f, settings[i], 64, 1);

    double worst[2] = {}, most = 0.0;
    for (double x = -0.5; x <= 0.5; x += 0.25) {
        for (double z = -0.5; z <= 0.5; z += 0.25) {
            vec3d_t all = {0.0, 0.0, 0.0};
            constexpr double SIDE = 0.1;
            for (double u = -5.95; u < 6.0; u += SIDE) {
                for (double v = -5.95; v < 6.0; v += SIDE) {
                    const double r2 = (u - x) * (u - x) + (v - z) * (v - z) + SQUARE_HEIGHT * SQUARE_HEIGHT;
                    all = all + from_glowing_square({u, 0.0, v}) * (SQUARE_HEIGHT * SQUARE_HEIGHT * SIDE * SIDE / (PI * r2 * r2));
                }
            }
            most = std::max(most, all.x);
            for (int i = 0; i < 2; ++i) worst[i] = std::max(worst[i], difference(look_up(soft[i], {x, SQUARE_HEIGHT, z}, {0.0, -1.0, 0.0}).bounced, all * gives_back[i]));
        }
    }
    CHECK(most > 0.2 && worst[0] < 0.04 * most && worst[1] < 0.04 * most, "light from the ground: up to %.4f and %.4f off, the brightest place would get %.4f from white ground", worst[0], worst[1], most);
}

/**
 * @brief how far rays can go without meeting a surface, against the distance to each of them
 */
void test_free_ways() {
    using namespace render_detail;
    soft_shadows_t soft;
    const uint32_t size[3] = {14, 11, 9};
    std::copy(size, size + 3, soft.size);
    soft.work.reset(new soft_shadows_work_t);
    const soft_cells_t cells(soft);
    const int row = 13, column = 10, layer = 8;
    thread_pool_t pool(3);
    std::mt19937 rng(41);
    for (const size_t surfaces : {0u, 1u, 4u, 30u, 300u}) {
        std::vector<uint8_t> &marks = soft.work->marks;
        marks.assign(cells.count, SOFT_OUTSIDE);
        const auto number = [&](const int x, const int y, const int z) { return cells.at(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z)); };
        const auto for_cells = [&](const auto &what) {
            for (int i = 0; i < row * column * layer; ++i) what(i % row, i / row % column, i / row / column);
        };
        for_cells([&](const int x, const int y, const int z) { marks[number(x, y, z)] = 0; });
        std::vector<std::array<int, 3>> places(surfaces);
        for (std::array<int, 3> &p : places) {
            p = {static_cast<int>(rng() % 13), static_cast<int>(rng() % 10), static_cast<int>(rng() % 8)};
            marks[number(p[0], p[1], p[2])] = static_cast<uint8_t>(1 + rng() % 3);
        }
        const std::vector<uint8_t> ways = soft_free_ways(soft, &pool);
        int wrong = 0;
        for_cells([&](const int x, const int y, const int z) {
            for (int way = 0; way < 4; ++way) {
                int expected = 254;
                for (const std::array<int, 3> &p : places) {
                    const int off[3] = {(way & 1 ? -1 : 1) * (p[0] - x), p[1] - y, (way & 2 ? -1 : 1) * (p[2] - z)};
                    if (std::min({off[0], off[1], off[2]}) >= 0) expected = std::min(expected, std::max({off[0], off[1], off[2]}));
                }
                wrong += ways[static_cast<size_t>(way) * cells.count + number(x, y, z)] != expected;
            }
        });
        CHECK(wrong == 0 && ways.size() == size_t{cells.count} * 4 + 3, "free ways between %zu surfaces: %d of %zu are wrong", surfaces, wrong, ways.size());
    }
}

/**
 * @brief a wall that glows and stands on the ground: right next to it half of what the ground sees is the wall
 */
void test_wall_on_ground() {
    constexpr double GLOW = 2.0, THICK = 0.13, LONG = 0.8, HIGH = 0.4;
    mesh_t wall;
    add_box(&wall, {-THICK, 0.0, -LONG}, {THICK, HIGH, LONG}, false, {0.0f, 0.0f, 0.0f});
    wall.closed = true;
    wall.surfaces.resize(1);
    wall.surfaces[0].emissive = {static_cast<float>(GLOW), static_cast<float>(GLOW), static_cast<float>(GLOW)};
    const soft_shadows_t soft = compute(wall, 0.0f, pbr_settings(&no_light()), 64, 1);
    std::mt19937 rng(23);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    constexpr int PLACES = 2000;
    double squares = 0.0, worst = 0.0, most = 0.0;
    for (int i = 0; i < PLACES; ++i) {
        // more places close to the wall, but none where it ends: the light changes there from one step of the grid to the next
        const double u = uniform(rng), away = 0.001 + 0.8 * u * u, along = (LONG - 0.1) * (2.0 * uniform(rng) - 1.0);
        const vec3d_t place = i % 2 ? vec3d_t{THICK + away, 0.0, along} : vec3d_t{-THICK - away, 0.0, along};
        double expected = 0.0;
        for (size_t v = 0; v < wall.vertex_count(); v += 4) {
            const vec3d_t corners[4] = {to_double(wall.positions[v]), to_double(wall.positions[v + 1]), to_double(wall.positions[v + 2]), to_double(wall.positions[v + 3])};
            if (dot(place - corners[0], to_double(wall.normals[v])) > 1e-6) expected += GLOW * polygon_share(place, {0.0, 1.0, 0.0}, corners);
        }
        const double off = bounced_on_ground(soft, place.x, place.z).y - expected;
        squares += off * off;
        worst = std::max(worst, std::fabs(off));
        most = std::max(most, expected);
    }
    CHECK(most > 0.99 && std::sqrt(squares / PLACES) < 0.03 && worst < 0.12, "wall on the ground: rms %.4f, up to %.4f off, the brightest place has %.4f", std::sqrt(squares / PLACES), worst, most);
}

/**
 * @brief a square that glows above a block: its top is bright, and right next to that there are sides that hardly get any light
 */
void test_lit_edge() {
    constexpr double HEIGHT = 0.25, HALF = 0.55, LIGHT = 4.0;
    mesh_t scene;
    add_box(&scene, {-0.5, -1.0, -0.5}, {0.5, 0.0, 0.5}, false, {0.0f, 0.0f, 0.0f});
    const size_t black = scene.triangle_count();
    add_level(&scene, {0.0, HEIGHT, 0.0}, HALF, false, {0.0f, 0.0f, 0.0f});
    scene.surfaces.resize(2);
    scene.surfaces[1].emissive = {static_cast<float>(LIGHT), static_cast<float>(LIGHT), static_cast<float>(LIGHT)};
    scene.triangle_surfaces.assign(black, 0);
    scene.triangle_surfaces.resize(scene.triangle_count(), 1);
    const soft_shadows_t soft = compute(scene, -INFINITY, pbr_settings(&no_light()), 256, 1);

    const vec3d_t corners[4] = {{-HALF, HEIGHT, -HALF}, {HALF, HEIGHT, -HALF}, {HALF, HEIGHT, HALF}, {-HALF, HEIGHT, HALF}};
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    constexpr int PLACES = 1500;
    double squares[2] = {}, worst[2] = {}, most = 0.0;
    for (int i = 0; i < PLACES; ++i) {
        for (const int side : {0, 1}) {
            // on top up to the edge, and on the sides close to it
            const double u = uniform(rng) - 0.5, v = uniform(rng);
            const vec3d_t place = side ? vec3d_t{0.5, -0.4 * v * v, u} : vec3d_t{v - 0.5, 0.0, u}, normal = side ? vec3d_t{1.0, 0.0, 0.0} : vec3d_t{0.0, 1.0, 0.0};
            const double expected = LIGHT * polygon_share(place, normal, corners), off = look_up(soft, place, normal).bounced.y - expected;
            squares[side] += off * off;
            worst[side] = std::max(worst[side], std::fabs(off));
            most = std::max(most, expected);
        }
    }
    const double top = std::sqrt(squares[0] / PLACES), side = std::sqrt(squares[1] / PLACES);
    CHECK(most > 3.0 && top < 0.06 && worst[0] < 0.2 && side < 0.02 && worst[1] < 0.04,
          "lit edge: rms %.4f, up to %.4f off on the top, rms %.4f, up to %.4f on the sides, the brightest place has %.4f", top, worst[0], side, worst[1], most);
}

/**
 * @brief the sun shines on a red floor, and from there onto the lower side of a plate above it, but not from where the plate
 *        has its shadow
 */
void test_sunlight() {
    constexpr double HEIGHT = 0.8, HALF = 0.5, FLOOR = 2.0;
    mesh_t scene;
    add_level(&scene, {0.0, 0.0, 0.0}, FLOOR, true, {0.8f, 0.4f, 0.0f});
    add_level(&scene, {0.0, HEIGHT, 0.0}, HALF, true, {1.0f, 1.0f, 1.0f});
    render_settings_t settings = pbr_settings(&no_light());
    settings.lighting.count = 3;
    settings.lighting.lights[0] = {{0.0f, 1.0f, 0.0f}, {9.0f, 9.0f, 9.0f}, {0.0f, 0.0f, 0.0f}, true}; // moves with the camera, so it doesn't count
    settings.lighting.lights[1] = {{0.0f, 0.0f, 0.0f}, {9.0f, 9.0f, 9.0f}, {0.0f, 0.0f, 0.0f}, false}; // comes from nowhere
    settings.lighting.lights[2] = {{2.0f, 2.0f, 0.0f}, {2.0f, 2.0f, 2.0f}, {0.0f, 0.0f, 0.0f}, false};
    renderer_t renderer(2);
    shadow_map_t map;
    const mat4f_t here = mat4f_identity();
    CHECK(shadow_map_aim(&map, settings.lighting, 2, camera_t{}, {0.0f, 0.0f, 0.0f}, 3.0f, 512), "sunlight: no shadow map");
    renderer.render_shadow_map(&map, &scene, &here);

    const double sun = 2.0 * std::sqrt(0.5);
    const vec3d_t gives = {sun * static_cast<double>(linear(0.8f)), sun * static_cast<double>(linear(0.4f)), 0.0};
    const vec3d_t floor[4] = {{-FLOOR, 0.0, -FLOOR}, {FLOOR, 0.0, -FLOOR}, {FLOOR, 0.0, FLOOR}, {-FLOOR, 0.0, FLOOR}};
    const vec3d_t shadow[4] = {{-HEIGHT - HALF, 0.0, -HALF}, {-HEIGHT + HALF, 0.0, -HALF}, {-HEIGHT + HALF, 0.0, HALF}, {-HEIGHT - HALF, 0.0, HALF}};
    for (const bool with_map : {true, false}) {
        settings.shadows = with_map ? &map : nullptr;
        const soft_shadows_t soft = compute(scene, -INFINITY, settings, 256, 1);
        vec3d_t sum = {0.0, 0.0, 0.0};
        double squares = 0.0, all = 0.0;
        int count = 0;
        for (double x = -0.45; x <= 0.45; x += 0.1) {
            for (double z = -0.45; z <= 0.45; z += 0.1) {
                const vec3d_t place = {x, HEIGHT, z}, down = {0.0, -1.0, 0.0};
                const double share = polygon_share(place, down, floor) - (with_map ? polygon_share(place, down, shadow) : 0.0);
                const vec3d_t off = look_up(soft, place, down).bounced - gives * share;
                sum = sum + off;
                squares += dot(off, off);
                all += share;
                ++count;
            }
        }
        const double rms = std::sqrt(squares / count) / gives.x;
        CHECK(std::fabs(sum.x) / count < 0.02 * gives.x && std::fabs(sum.y) / count < 0.02 * gives.x && std::fabs(sum.z) / count < 0.001 && rms < 0.025,
              "sunlight %s a shadow map: red %.4f, green %.4f and blue %.4f of %.4f off on average, rms %.4f, %.3f of what the plate sees is lit", with_map ? "with" : "without", sum.x / count,
              sum.y / count, sum.z / count, gives.x, rms, all / count);
    }
}

/**
 * @brief a frame of glowing walls without thickness that show their fronts to the outside. inside there are only their backs, which
 *        are light and in the way there like any other surface
 * @param bright the ground below it gives back 0.8 of the light, otherwise nothing
 */
void test_inside_of_frame(const bool bright) {
    constexpr double GLOW = 2.0, HALF = 0.5, LOW = 0.3, HIGH = 1.1;
    const std::array<std::array<vec3d_t, 4>, 4> walls = {{
        {{{HALF, LOW, -HALF}, {HALF, HIGH, -HALF}, {HALF, HIGH, HALF}, {HALF, LOW, HALF}}},
        {{{-HALF, LOW, HALF}, {-HALF, HIGH, HALF}, {-HALF, HIGH, -HALF}, {-HALF, LOW, -HALF}}},
        {{{-HALF, LOW, HALF}, {HALF, LOW, HALF}, {HALF, HIGH, HALF}, {-HALF, HIGH, HALF}}},
        {{{HALF, LOW, -HALF}, {-HALF, LOW, -HALF}, {-HALF, HIGH, -HALF}, {HALF, HIGH, -HALF}}},
    }};
    mesh_t frame;
    for (const std::array<vec3d_t, 4> &w : walls) add_quad(&frame, {w[0], w[1], w[2], w[3]}, {0.0f, 0.0f, 0.0f});
    frame.surfaces.resize(1);
    frame.surfaces[0].emissive = {0.0f, static_cast<float>(GLOW), 0.0f};
    const environment_t dim = environment_build([](const vec3f_t d) { return d.y > 0.0f ? vec3f_t{1e-4f, 1e-4f, 1e-4f} : vec3f_t{0.8e-4f, 0.8e-4f, 0.8e-4f}; }, 64);
    const soft_shadows_t soft = compute(frame, 0.0f, pbr_settings(bright ? &dim : &no_light()), 256, 1);

    // calls what(direction) for rays that together are all the light a place gets
    constexpr int RAYS = 24;
    const auto for_rays = [](const vec3d_t n, const auto &what) {
        const vec3d_t across = unit(cross(n, std::fabs(n.x) < 0.5 ? vec3d_t{1.0, 0.0, 0.0} : vec3d_t{0.0, 1.0, 0.0})), along = cross(n, across);
        for (int i = 0; i < RAYS * RAYS; ++i) {
            const double r2 = (i / RAYS + 0.5) / RAYS, turn = 2.0 * PI * (i % RAYS + 0.5) / RAYS;
            what(across * (std::sqrt(r2) * std::cos(turn)) + along * (std::sqrt(r2) * std::sin(turn)) + n * std::sqrt(1.0 - r2));
        }
    };
    const auto meets_wall = [](const vec3d_t p, const vec3d_t d) {
        for (const double side : {-HALF, HALF}) {
            const double x = (side - p.x) / d.x, z = (side - p.z) / d.z;
            if (x > 1e-9 && std::fabs(p.z + d.z * x) < HALF && p.y + d.y * x > LOW && p.y + d.y * x < HIGH) return true;
            if (z > 1e-9 && std::fabs(p.x + d.x * z) < HALF && p.y + d.y * z > LOW && p.y + d.y * z < HIGH) return true;
        }
        return false;
    };
    constexpr int SIZE = 100;
    constexpr double STEP = 0.06, FIRST = -0.5 * STEP * (SIZE - 1);
    std::vector<double> on_ground(SIZE * SIZE, 0.0);
    for (int i = 0; i < SIZE * SIZE && bright; ++i) {
        const vec3d_t place = {FIRST + STEP * (i % SIZE), 0.0, FIRST + STEP * (i / SIZE)};
        for_rays({0.0, 1.0, 0.0}, [&](const vec3d_t d) { on_ground[static_cast<size_t>(i)] += meets_wall(place, d) ? GLOW / (RAYS * RAYS) : 0.0; });
    }
    const auto from_ground = [&](const vec3d_t place, const vec3d_t n) {
        double sum = 0.0;
        for_rays(n, [&](const vec3d_t d) {
            if (!bright || d.y > -1e-6 || meets_wall(place, d)) return;
            const double x = (place.x - d.x * place.y / d.y - FIRST) / STEP + 0.5, z = (place.z - d.z * place.y / d.y - FIRST) / STEP + 0.5;
            if (x >= 0.0 && z >= 0.0 && x < SIZE && z < SIZE) sum += 0.8 * on_ground[static_cast<size_t>(z) * SIZE + static_cast<size_t>(x)] / (RAYS * RAYS);
        });
        return sum;
    };

    double sum = 0.0, squares = 0.0, worst = 0.0, most = 0.0, outside = 0.0;
    int count = 0;
    for (size_t wall = 0; wall < walls.size(); ++wall) {
        const std::array<vec3d_t, 4> &w = walls[wall];
        const vec3d_t out = unit(cross(w[1] - w[0], w[2] - w[0]));
        for (double a = 0.05; a < 1.0; a += 0.05) {
            for (double b = 0.05; b < 1.0; b += 0.05) {
                const vec3d_t place = w[0] + (w[1] - w[0]) * a + (w[3] - w[0]) * b;
                double expected = from_ground(place, out * -1.0);
                for (size_t other = 0; other < walls.size(); ++other) {
                    if (other != wall) expected += GLOW * std::fabs(polygon_share(place, out * -1.0, {walls[other][0], walls[other][1], walls[other][2], walls[other][3]}));
                }
                const double off = look_up(soft, place, out * -1.0).bounced.y - expected;
                sum += off;
                squares += off * off;
                worst = std::max(worst, std::fabs(off));
                most = std::max(most, expected);
                outside = std::max(outside, std::fabs(look_up(soft, place, out).bounced.y - from_ground(place, out)));
                ++count;
            }
        }
    }
    const double average = sum / count, rms = std::sqrt(squares / count);
    CHECK(most > 1.0 && std::fabs(average) < 0.012 * most && rms < 0.025 * most && worst < 0.1 * most && outside < 0.004 * most,
          "inside of a frame: %.4f off on average, rms %.4f, up to %.4f, the brightest place has %.4f and the outside is %.4f off", average, rms, worst, most, outside);
}

/**
 * @brief a solid thing gets the same light whether its mesh is closed or not, however thin it is: nobody sees the backs in it
 */
void test_thin_slabs() {
    constexpr double STEP = 2.0 / 59.0; // of the grid
    const environment_t even = environment_build([](vec3f_t) { return vec3f_t{0.3f, 0.3f, 0.3f}; }, 16);
    double worst[2] = {}, most[2] = {}; // of the light from around and of that from other surfaces
    for (const double low : {-20.0, -20.35, -20.7}) {
        for (const double steps : {0.3, 0.7, 1.0, 1.3, 1.8, 2.5}) {
            // a bar below it says where the grid is, and the box above it glows
            mesh_t scene;
            add_box(&scene, {-0.25, -steps * STEP, -0.25}, {0.25, 0.0, 0.25}, false, {0.5f, 0.5f, 0.5f});
            add_box(&scene, {-1.0, low * STEP, -0.05}, {1.0, (low + 2.6) * STEP, 0.05}, false, {0.5f, 0.5f, 0.5f});
            const size_t dark = scene.triangle_count();
            add_box(&scene, {-0.2, 0.3, -0.2}, {0.2, 0.4, 0.2}, false, {0.5f, 0.5f, 0.5f});
            scene.surfaces.resize(2);
            scene.surfaces[1].emissive = {1.0f, 0.0f, 0.0f};
            scene.triangle_surfaces.assign(dark, 0);
            scene.triangle_surfaces.resize(scene.triangle_count(), 1);
            soft_shadows_t soft[2];
            for (const bool closed : {false, true}) {
                scene.closed = closed;
                soft[closed] = compute(scene, -INFINITY, pbr_settings(&even), 64, 2);
            }
            for (double x = -0.2; x < 0.21; x += 0.05) {
                for (double z = -0.2; z < 0.21; z += 0.05) {
                    for (const bool top : {false, true}) {
                        const vec3d_t place = {x, top ? 0.0 : -steps * STEP, z}, n = {0.0, top ? 1.0 : -1.0, 0.0};
                        const found_t a = look_up(soft[0], place, n), b = look_up(soft[1], place, n);
                        const double off[2] = {std::fabs(a.from_all - b.from_all), difference(a.bounced, b.bounced)}, light[2] = {b.from_all, b.bounced.x};
                        for (int i = 0; i < 2; ++i) {
                            worst[i] = std::max(worst[i], off[i]);
                            most[i] = std::max(most[i], light[i]);
                        }
                    }
                }
            }
        }
    }
    CHECK(most[0] > 0.6 && most[1] > 0.2 && worst[0] < 0.01 && worst[1] < 0.01 * most[1],
          "thin slabs: an open one gets up to %.4f of the light from around more or less than a closed one, and up to %.4f of %.4f from surfaces", worst[0], worst[1], most[1]);
}

/**
 * @brief of two surfaces in the same cells of the grid only the one in front is light for others, from either side
 */
void test_one_behind_another() {
    constexpr double STEP = 2.0 / 59.0, AWAY = 15.0 * STEP; // the steps are those of the grid
    const vec3f_t black = {0.0f, 0.0f, 0.0f};
    mesh_t scene;
    add_level(&scene, {0.0, 0.4 * STEP, 0.0}, 1.0, true, black);
    add_level(&scene, {0.0, 0.0, 0.0}, 1.0, false, black);
    for (const double y : {AWAY, -AWAY}) add_level(&scene, {0.0, y, 0.0}, 1.0, y < 0.0, black); // to look from
    scene.surfaces.resize(3);
    scene.surfaces[0].emissive = {1.0f, 0.0f, 0.0f};
    scene.surfaces[1].emissive = {0.0f, 1.0f, 0.0f};
    scene.triangle_surfaces = {0, 0, 1, 1, 2, 2, 2, 2};
    const soft_shadows_t soft = compute(scene, -INFINITY, pbr_settings(&no_light()), 64, 1);

    double worst = 0.0, behind = 0.0;
    for (double x = -0.8; x < 0.9; x += 0.2) {
        for (double z = -0.8; z < 0.9; z += 0.2) {
            for (const double side : {1.0, -1.0}) {
                const double y = side > 0.0 ? 0.4 * STEP : 0.0;
                const vec3d_t place = {x, side * AWAY, z}, n = {0.0, -side, 0.0}, light = look_up(soft, place, n).bounced;
                const double expected = std::fabs(polygon_share(place, n, {{-1.0, y, -1.0}, {1.0, y, -1.0}, {1.0, y, 1.0}, {-1.0, y, 1.0}}));
                worst = std::max(worst, std::fabs((side > 0.0 ? light.x : light.y) - expected));
                behind = std::max(behind, side > 0.0 ? light.y : light.x);
            }
        }
    }
    CHECK(worst < 0.06 && behind < 0.01, "one behind another: the light of the one in front is up to %.4f off, and up to %.4f comes from the one behind it", worst, behind);
}

/**
 * @brief in a closed room with walls that glow and give back a part of the light, all of it is equally bright: glow / (1 - part).
 *        so a picture from inside looks like one in light that comes evenly from everywhere, with nothing in its way
 */
void test_glowing_room(const bool thick_walls) {
    mesh_t room;
    const vec3f_t color = {0.8f, 0.6f, 0.3f}, glow = {0.1f, 0.2f, 0.3f};
    add_box(&room, {-1.0, -0.8, -1.2}, {1.0, 0.8, 1.2}, true, color);
    add_box(&room, {-0.5, -0.8, -0.6}, {0.0, 0.1, 0.0}, false, color);
    const size_t inside = room.triangle_count();
    if (thick_walls) add_box(&room, {-1.2, -1.0, -1.4}, {1.2, 1.0, 1.4}, false, color);
    room.closed = thick_walls;
    room.surfaces.resize(1);
    room.surfaces[0].emissive = glow;
    const auto brightness = [](const float e, const float c) { return e / (1.0f - linear(c)); };
    const vec3f_t expected = {brightness(glow.x, color.x), brightness(glow.y, color.y), brightness(glow.z, color.z)};

    render_settings_t settings = pbr_settings(&no_light());
    const soft_shadows_t soft = compute(room, -INFINITY, settings, 256, 3);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    double worst = 0.0, sum = 0.0;
    constexpr int COUNT = 300;
    for (int i = 0; i < COUNT; ++i) {
        const size_t t = static_cast<size_t>(uniform(rng) * static_cast<double>(inside));
        double a = uniform(rng), b = uniform(rng);
        if (a + b > 1.0) a = 1.0 - a, b = 1.0 - b;
        const vec3d_t p = to_double(room.positions[room.indexes[t * 3]]), q = to_double(room.positions[room.indexes[t * 3 + 1]]), r = to_double(room.positions[room.indexes[t * 3 + 2]]);
        const vec3d_t place = p + (q - p) * a + (r - p) * b;
        // the box stands on the floor, there is nothing to see below it
        if (place.y < -0.79 && place.x > -0.55 && place.x < 0.05 && place.z > -0.65 && place.z < 0.05) continue;
        const vec3d_t found = look_up(soft, place, to_double(room.face_normals[t])).bounced;
        const double off = std::max({std::fabs(found.x / static_cast<double>(expected.x) - 1.0), std::fabs(found.y / static_cast<double>(expected.y) - 1.0),
                                     std::fabs(found.z / static_cast<double>(expected.z) - 1.0)});
        worst = std::max(worst, off);
        sum += off;
    }
    // where walls without any thickness meet, some of the dark outside gets in
    CHECK(sum / COUNT < (thick_walls ? 0.01 : 0.04) && worst < (thick_walls ? 0.05 : 0.2), "glowing room, %s walls: %.4f of the light off on average, up to %.4f", thick_walls ? "thick" : "thin",
          sum / COUNT, worst);
    if (!thick_walls) return;

    camera_t camera;
    camera.target = {0.3f, 0.1f, -0.2f};
    camera.distance = 0.9f;
    camera.yaw = 0.8f;
    camera.pitch = 0.2f;
    settings.soft_shadows = &soft;
    settings.exposure = 0.5f;
    const environment_t even = environment_build([&](vec3f_t) { return expected; }, 16);
    render_settings_t without = pbr_settings(&even);
    without.exposure = 0.5f;
    for (const float roughness : {1.0f, 0.4f}) {
        for (const float metallic : {0.0f, 1.0f}) {
            // the light was computed for other surfaces, but it is the same for all of them
            room.surfaces[0].roughness = roughness;
            room.surfaces[0].metallic = metallic;
            const picture_t a = render({&room}, camera, settings), b = render({&room}, camera, without);
            double off = 0.0;
            for (size_t p = 0; p < a.color.size(); ++p) off += color_difference(a.color[p], b.color[p]);
            CHECK(off / static_cast<double>(a.color.size()) < 0.6 && picture_difference(a, b) <= 3, "glowing room, roughness %.1f, metallic %.1f: %.2f of 255 off on average, up to %d",
                  static_cast<double>(roughness), static_cast<double>(metallic), off / static_cast<double>(a.color.size()), picture_difference(a, b));
        }
    }
}

// ---- quick ones ----

/**
 * @brief the guess of the quick ones is right in a closed room whose walls all have the same color and give off the same light: every
 *        bounce brings what is left of the one before, glow * (1 + color + color^2 + ...). nothing of it gets outside
 */
void test_guess_in_room() {
    mesh_t room;
    const vec3f_t color = {0.8f, 0.6f, 0.3f}, glow = {0.1f, 0.2f, 0.3f};
    add_box(&room, {-0.97, -0.77, -1.17}, {0.97, 0.77, 1.17}, true, color); // what the walls look up is just short of the next points
    const size_t inside = room.triangle_count();
    add_box(&room, {-1.2, -1.0, -1.4}, {1.2, 1.0, 1.4}, false, color);
    room.closed = true;
    room.surfaces.resize(1);
    room.surfaces[0].emissive = glow;
    for (const uint32_t bounces : {0u, 1u, 2u, 5u}) {
        const soft_shadows_t soft = compute(room, -1.5f, pbr_settings(&even_light()), 64, bounces, SOFT_SHADOWS_QUICK);
        CHECK(soft.bounced.empty() == (bounces == 0) && soft.ground_bounced.empty() == (bounces == 0), "guess in a room, %u bounces: %zu numbers, and %zu for the ground", bounces, soft.bounced.size(),
              soft.ground_bounced.size());
        if (bounces == 0) continue;
        const auto expected = [&](const float g, const float c) {
            double light = static_cast<double>(g), sum = 0.0;
            for (uint32_t i = 0; i < bounces; ++i, light *= static_cast<double>(linear(c))) sum += light;
            return sum;
        };
        const vec3d_t walls = {expected(glow.x, color.x), expected(glow.y, color.y), expected(glow.z, color.z)};
        std::mt19937 rng(31);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        double worst = 0.0, outside = 0.0, sum = 0.0;
        for (int i = 0; i < 400; ++i) {
            const size_t t = rng() % room.triangle_count();
            double a = uniform(rng), b = uniform(rng);
            if (a + b > 1.0) a = 1.0 - a, b = 1.0 - b;
            const vec3d_t p = to_double(room.positions[room.indexes[t * 3]]), q = to_double(room.positions[room.indexes[t * 3 + 1]]), r = to_double(room.positions[room.indexes[t * 3 + 2]]);
            // normals that are not the ones of the triangle look up points next to those that surfaces do
            const vec3d_t tilt = {uniform(rng) - 0.5, uniform(rng) - 0.5, uniform(rng) - 0.5};
            const vec3d_t found = look_up(soft, p + (q - p) * a + (r - p) * b, unit(to_double(room.face_normals[t]) + tilt * (t < inside ? 1.0 : 0.0))).bounced;
            const double off = difference(found, t < inside ? walls : vec3d_t{0.0, 0.0, 0.0});
            raise(t < inside ? &worst : &outside, off);
            sum += off;
        }
        // what is right at the edges doesn't count as in the way
        CHECK(sum / 400.0 < 0.005 && worst < 0.03 && outside < 0.001, "guess in a room, %u bounces: %.4f off on average, up to %.4f, and up to %.4f gets outside", bounces, sum / 400.0, worst,
              outside);
    }
}

/**
 * @brief what the pieces look like of which the guess takes the average: they are spread over all surfaces, and face to the side that
 *        gets drawn
 */
void test_samples() {
    using namespace render_detail;
    constexpr double RADIUS = 0.7;
    mesh_t sphere, small;
    add_sphere(&sphere, {0.1, 0.2, 0.3}, RADIUS, {0.5f, 0.5f, 0.5f});
    add_box(&small, {-0.05, 0.05, 0.1}, {0.05, 0.1, 0.2}, false, {0.5f, 0.5f, 0.5f});
    for (const float far : {-1.0f, 1.0f}) { // corners without a triangle, so that the grid gets big
        small.positions.push_back({far, far, far});
        small.normals.push_back({0.0f, 1.0f, 0.0f});
        small.colors.push_back({0.5f, 0.5f, 0.5f});
    }
    const struct {
        const mesh_t *mesh;
        double area;
        size_t least, most;
        double off;
    } scenes[] = {{&sphere, 4.0 * PI * RADIUS * RADIUS, 1024, 2100, 0.05}, {&small, 2.0 * 0.1 * 0.1 + 4.0 * 0.1 * 0.05, 50, 1023, 0.0001}};
    for (const auto &scene : scenes) {
        for (const uint8_t sides : {SIDE_NO_BACK, SIDE_NO_FRONT}) {
            mesh_t mesh = *scene.mesh;
            mesh.triangle_sides.assign(mesh.triangle_count(), sides);
            std::vector<soft_piece_t> first;
            for (const unsigned threads : {1u, 3u}) {
                soft_shadows_t soft;
                const placed_mesh_t placed = {&mesh, mat4f_identity()};
                CHECK(soft_shadows_aim(&soft, &placed, 1, -INFINITY, pbr_settings(&even_light()), 16, 1, SOFT_SHADOWS_QUICK) && soft.work, "samples: no place for them");
                thread_pool_t pool(threads);
                while (soft.work->stage == SOFT_PLACES) soft_find_places(&soft, &pool, threads);
                const std::vector<soft_piece_t> &samples = soft.work->samples;
                double area = 0.0;
                size_t wrong = 0;
                for (const soft_piece_t &s : samples) {
                    area += static_cast<double>(s.area);
                    wrong += (dot(to_double(s.normal), to_double(mesh.face_normals[s.triangle])) > 0.0) != (sides == SIDE_NO_BACK);
                }
                const double off = std::fabs(area * static_cast<double>(soft.work->sample_step) * std::pow(static_cast<double>(soft.step), 2.0) / scene.area - 1.0);
                CHECK(samples.size() >= scene.least && samples.size() <= scene.most && off <= scene.off && wrong == 0,
                      "samples: %zu, %zu of them face to the wrong side, and all together they are %.4f of the area off", samples.size(), wrong, off);
                const auto same = [](const soft_piece_t &a, const soft_piece_t &b) { return a.triangle == b.triangle && difference(to_double(a.place), to_double(b.place)) == 0.0; };
                if (first.empty()) first = samples;
                CHECK(first.size() == samples.size() && std::equal(first.begin(), first.end(), samples.begin(), same), "samples: %u threads find others", threads);
            }
        }
    }
}

/**
 * @brief the light the quick ones guess is about as much as what comes out when it is followed, on surfaces and on the ground
 */
void test_guess_against_fine() {
    const vec3f_t gray = {0.6f, 0.6f, 0.6f}, red = {0.9f, 0.2f, 0.1f};
    mesh_t scenes[4];
    // a table with something on it, a lamp in a corner, a pile in the light from above, and a lampshade that glows inside
    add_level(&scenes[0], {0.0, 0.2, 0.0}, 0.6, true, gray);
    add_level(&scenes[0], {0.0, 0.15, 0.0}, 0.6, false, red);
    add_box(&scenes[0], {-0.3, 0.2, -0.2}, {0.1, 0.6, 0.2}, false, red);
    add_box(&scenes[1], {-0.8, 0.0, -0.8}, {0.8, 0.9, 0.8}, false, gray);
    add_quad(&scenes[1], {vec3d_t{0.8, 0.0, 1.6}, {1.6, 0.0, 1.6}, {1.6, 0.0, 0.8}, {0.8, 0.0, 0.8}}, red);
    for (int i = 0; i < 4; ++i) add_box(&scenes[2], {0.1 * i - 0.5, 0.3 * i, -0.4}, {0.1 * i + 0.3, 0.3 * i + 0.2, 0.4}, false, i % 2 == 0 ? gray : red);
    add_level(&scenes[3], {0.0, 1.0, 0.0}, 0.5, false, {0.9f, 0.9f, 0.9f});
    for (const vec3d_t wall : {vec3d_t{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}}) {
        const vec3d_t up = {0.0, 1.0, 0.0}, middle = wall * 0.5 + up * 0.6, along = cross(up, wall) * 0.5;
        add_quad(&scenes[3], {middle + along - up * 0.4, middle - along - up * 0.4, middle - along + up * 0.4, middle + along + up * 0.4}, {0.9f, 0.9f, 0.9f});
    }
    scenes[3].surfaces.resize(1);
    scenes[3].surfaces[0].emissive = {0.5f, 0.5f, 0.5f};
    for (mesh_t &scene : scenes) scene.triangle_sides.assign(scene.triangle_count(), SIDE_NO_BACK);
    int number = 0;
    for (const mesh_t &scene : scenes) {
        ++number;
        const render_settings_t settings = pbr_settings(&light_from_above());
        const soft_shadows_t fine = compute(scene, -0.05f, settings, 256, 4), quick = compute(scene, -0.05f, settings, 64, 4, SOFT_SHADOWS_QUICK);
        CHECK(quick.points.size() * 3 < fine.points.size() && quick.ground_light.size() * 4 == fine.ground_light.size(), "guess against followed light: as many points as fine ones");
        std::mt19937 rng(17);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        vec3d_t followed = {0.0, 0.0, 0.0}, guessed = {0.0, 0.0, 0.0}, ground_followed = {0.0, 0.0, 0.0}, ground_guessed = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3000; ++i) {
            const size_t t = rng() % scene.triangle_count();
            double a = uniform(rng), b = uniform(rng);
            if (a + b > 1.0) a = 1.0 - a, b = 1.0 - b;
            const vec3d_t p = to_double(scene.positions[scene.indexes[t * 3]]), q = to_double(scene.positions[scene.indexes[t * 3 + 1]]), r = to_double(scene.positions[scene.indexes[t * 3 + 2]]);
            const vec3d_t place = p + (q - p) * a + (r - p) * b, n = to_double(scene.face_normals[t]);
            followed = followed + look_up(fine, place, n).bounced;
            guessed = guessed + look_up(quick, place, n).bounced;
            const double x = 3.0 * uniform(rng) - 1.5, z = 3.0 * uniform(rng) - 1.5;
            ground_followed = ground_followed + bounced_on_ground(fine, x, z);
            ground_guessed = ground_guessed + bounced_on_ground(quick, x, z);
        }
        // of the red light. there isn't much of the others
        const double surfaces = guessed.x / followed.x, ground = ground_guessed.x / ground_followed.x;
        CHECK(surfaces > 0.7 && surfaces < 1.35 && ground > 0.3 && ground < 1.35, "guess against followed light, scene %d: %.3f as much on surfaces, %.3f on the ground", number, surfaces, ground);
    }
}

/**
 * @brief the light the quick ones guess on the ground below a glowing square: what the square covers of the view there times what it
 *        leaves open, wherever the light around it comes from. there is hardly any when a black plate hides it
 */
void test_guess_on_ground() {
    constexpr double HALF = 0.5;
    const vec3f_t glow = {0.2f, 0.5f, 0.9f};
    for (const double height : {0.1, 0.5, 1.5}) {
        mesh_t square;
        add_level(&square, {0.0, height, 0.0}, HALF, false, {0.0f, 0.0f, 0.0f});
        square.surfaces.resize(1);
        square.surfaces[0].emissive = glow;
        const soft_shadows_t soft = compute(square, 0.0f, pbr_settings(&light_from_above()), 256, 2, SOFT_SHADOWS_QUICK);
        const vec3d_t corners[4] = {{-HALF, height, -HALF}, {-HALF, height, HALF}, {HALF, height, HALF}, {HALF, height, -HALF}};
        double sum = 0.0, worst = 0.0;
        int count = 0;
        for (double x = -1.45; x < 1.5; x += 0.1) {
            for (double z = -1.45; z < 1.5; z += 0.1) {
                const double covered = polygon_share({x, 0.0, z}, {0.0, 1.0, 0.0}, corners);
                const double off = difference(bounced_on_ground(soft, x, z), to_double(glow) * (covered * (1.0 - covered)));
                sum += off;
                raise(&worst, off);
                ++count;
            }
        }
        CHECK(sum / count < 0.005 && worst < 0.02, "guess on the ground, %.1f below a square: %.4f off on average, up to %.4f", height, sum / count, worst);
    }

    mesh_t hidden;
    add_level(&hidden, {0.0, 0.6, 0.0}, HALF, false, {0.0f, 0.0f, 0.0f});
    add_level(&hidden, {0.0, 0.5, 0.0}, 0.7, false, {0.0f, 0.0f, 0.0f});
    hidden.surfaces.resize(2);
    hidden.surfaces[1].emissive = glow;
    hidden.triangle_surfaces = {1, 1, 0, 0};
    const soft_shadows_t soft = compute(hidden, 0.0f, pbr_settings(&light_from_above()), 256, 2, SOFT_SHADOWS_QUICK);
    double most = 0.0;
    for (double x = -1.45; x < 1.5; x += 0.1) raise(&most, bounced_on_ground(soft, x, 0.05).z);
    CHECK(most < 0.015, "guess on the ground below a square that is hidden: up to %.4f", most);

    // two squares side by side in two meshes, which only have a few pieces: corners without a triangle make the grid coarse
    constexpr double HEIGHT = 0.8;
    mesh_t squares[2];
    for (int i = 0; i < 2; ++i) {
        add_level(&squares[i], {i - 0.5, HEIGHT, 0.0}, HALF, false, {0.0f, 0.0f, 0.0f});
        for (const float far : {-8.0f, 8.0f}) {
            squares[i].positions.push_back({far, 0.5f, far});
            squares[i].normals.push_back({0.0f, 1.0f, 0.0f});
            squares[i].colors.push_back({0.0f, 0.0f, 0.0f});
        }
        squares[i].surfaces.resize(1);
    }
    squares[0].surfaces[0].emissive = {0.2f, 0.5f, 0.9f};
    squares[1].surfaces[0].emissive = {0.8f, 0.1f, 0.3f};
    const placed_mesh_t placed[] = {{&squares[0], mat4f_identity()}, {&squares[1], mat4f_identity()}};
    soft_shadows_t few;
    renderer_t renderer(2);
    CHECK(soft_shadows_aim(&few, placed, 2, 0.0f, pbr_settings(&light_from_above()), 256, 2, SOFT_SHADOWS_QUICK) && renderer.render_soft_shadows(&few) && few.ready, "guess on the ground: no place for two squares");
    const vec3d_t corners[4] = {{-1.0, HEIGHT, -HALF}, {-1.0, HEIGHT, HALF}, {1.0, HEIGHT, HALF}, {1.0, HEIGHT, -HALF}};
    double worst = 0.0;
    for (double x = -1.95; x < 2.0; x += 0.1) {
        const double covered = polygon_share({x, 0.0, 0.1}, {0.0, 1.0, 0.0}, corners);
        raise(&worst, difference(bounced_on_ground(few, x, 0.1), vec3d_t{0.5, 0.3, 0.6} * (covered * (1.0 - covered))));
    }
    CHECK(worst < 0.02, "guess on the ground below two squares: up to %.4f off", worst);
}

// ---- threads, and what nobody should do ----

/**
 * @brief a scene with everything that matters: two meshes, one of them turned, ground, a sun with a shadow map, glowing and
 *        textured surfaces, holes
 */
struct everything_t {
    mesh_t body, leaf;
    placed_mesh_t meshes[2];
    render_settings_t settings;
    shadow_map_t map;

    everything_t() {
        add_sphere(&body, {0.0, 0.2, 0.0}, 0.5, {0.9f, 0.2f, 0.1f});
        add_box(&body, {-0.9, -0.6, -0.9}, {0.9, -0.4, 0.9}, false, {0.7f, 0.7f, 0.7f});
        body.closed = true;
        body.surfaces.resize(2);
        body.surfaces[1].emissive = {0.0f, 0.4f, 0.8f};
        body.triangle_surfaces.assign(body.triangle_count(), 0);
        for (size_t t = 0; t < 500; ++t) body.triangle_surfaces[t] = 1;
        add_level(&leaf, {0.0, 0.0, 0.0}, 0.7, true, {1.0f, 1.0f, 1.0f});
        leaf.uvs = {{0.0f, 1.0f}, {2.0f, 1.0f}, {2.0f, 0.0f}, {0.0f, 0.0f}};
        leaf.textures = {make_texture(16, 16, [](const uint32_t x, const uint32_t y) { return (x + y) % 4 < 2 ? 0xFF30C040u : 0x20FFFFFFu; })};
        leaf.textures[0].alpha_cutoff = 0.4f;
        leaf.triangle_textures.assign(2, 0);
        const mat4f_t turn = mat4f_rotate_x(0.7f);
        meshes[0] = {&body, mat4f_identity()};
        meshes[1] = {&leaf, turn};
        meshes[1].model_matrix.m[1][3] = 0.7f;
        settings = pbr_settings(nullptr);
        settings.environment_turn = 0.4f;
        settings.lighting.count = 1;
        settings.lighting.lights[0] = {{0.5f, 1.0f, 0.3f}, {1.0f, 0.9f, 0.8f}, {0.0f, 0.0f, 0.0f}, false};
        renderer_t renderer(1);
        CHECK(shadow_map_aim(&map, settings.lighting, 0, camera_t{}, {0.0f, 0.0f, 0.0f}, 1.6f, 256), "same bits: no shadow map");
        for (const placed_mesh_t &m : meshes) renderer.render_shadow_map(&map, m.mesh, &m.model_matrix);
        settings.shadows = &map;
    }
    everything_t(const everything_t &) = delete;
    everything_t &operator=(const everything_t &) = delete;
};

/**
 * @brief every number of threads, and every way to split up the work, gives the same bits
 */
void test_same_bits(const soft_shadows_quality_t quality) {
    const everything_t scene;
    soft_shadows_t expected;
    constexpr uint32_t ALL = UINT32_MAX;
    const struct {
        unsigned threads;
        uint32_t most;
    } runs[] = {{1, ALL}, {2, ALL}, {3, 7}, {2, 1}, {5, 33}};
    for (const auto &run : runs) {
        renderer_t renderer(run.threads);
        soft_shadows_t soft;
        CHECK(soft_shadows_aim(&soft, scene.meshes, 2, -0.6f, scene.settings, 48, 3, quality), "same bits: no place");
        int calls = 1;
        while (!renderer.render_soft_shadows(&soft, run.most) && calls < 100000) {
            CHECK(!soft.ready, "same bits: ready after %d calls, but there is more to do", calls);
            ++calls;
        }
        CHECK(soft.ready && (run.most == ALL ? calls == 1 : calls > 1), "same bits: %d calls", calls);
        if (!expected.ready) {
            expected = std::move(soft);
            const auto any = [](const auto &v, const auto nothing) { return std::any_of(v.begin(), v.end(), [&](const auto n) { return n != nothing; }); };
            CHECK(any(expected.points, 1.0f) && any(expected.bounced, 0.0f) && any(expected.ground_light, uint16_t{65535}) && any(expected.ground_bounced, 0.0f), "same bits: something is missing");
            continue;
        }
        CHECK(soft.points == expected.points && soft.bounced == expected.bounced && soft.ground_light == expected.ground_light && soft.ground_bounced == expected.ground_bounced,
              "same bits: %u threads, %u at a time: points %d, bounced %d, ground %d and %d", run.threads, run.most, soft.points == expected.points, soft.bounced == expected.bounced,
              soft.ground_light == expected.ground_light, soft.ground_bounced == expected.ground_bounced);
        // there is nothing left to do
        CHECK(renderer.render_soft_shadows(&soft) && soft.ready && soft.points == expected.points, "same bits: finished soft shadows change");
    }
}

/**
 * @brief nobody knows what these should look like, but they must not crash
 */
void test_broken_input() {
    renderer_t renderer(2);
    const mat4f_t here = mat4f_identity();
    const auto run_one = [&](const soft_shadows_quality_t quality, const mesh_t &mesh, const mat4f_t &matrix, const float ground, const render_settings_t &settings,
                             const uint32_t directions, const uint32_t bounces) {
        soft_shadows_t soft;
        const placed_mesh_t placed = {&mesh, matrix};
        const bool aimed = soft_shadows_aim(&soft, &placed, 1, ground, settings, directions, bounces, quality);
        CHECK(renderer.render_soft_shadows(&soft) && soft.ready == aimed, "broken soft shadows: aimed %d, ready %d", aimed, soft.ready);
        const auto all_numbers = [](const std::vector<float> &v) { return std::all_of(v.begin(), v.end(), [](const float n) { return std::isfinite(n); }); };
        CHECK(all_numbers(soft.points) && all_numbers(soft.bounced) && all_numbers(soft.ground_bounced), "broken soft shadows: something isn't a number");
        CHECK(std::all_of(soft.ground_bounced.begin(), soft.ground_bounced.end(), [](const float light) { return light >= 0.0f; }), "broken soft shadows: less light than none");
        render_settings_t with = settings;
        with.soft_shadows = &soft;
        buffers_t buf(40, 30);
        const camera_t camera = test_camera();
        renderer.render_mesh(buf.fb, buf.db, &mesh, &matrix, &camera, &with, &BACKGROUND);
        ground_t level;
        level.height = ground;
        const hdr_image_t panorama = panorama_build([](vec3f_t) -> vec3f_t { return {0.5f, 0.5f, 0.5f}; }, 8);
        renderer.render_background(buf.fb, buf.db, &panorama, &camera, &with, &level);
        return aimed;
    };
    const auto run = [&](const auto &...scene) {
        const bool fine = run_one(SOFT_SHADOWS_FINE, scene...), quick = run_one(SOFT_SHADOWS_QUICK, scene...);
        CHECK(fine == quick, "broken soft shadows: fine ones %d, quick ones %d", fine, quick);
        return fine;
    };

    // no triangles, no size, no numbers
    const render_settings_t settings = pbr_settings(&even_light());
    mesh_t empty, point;
    add_quad(&point, {{0.1, 0.2, 0.3}, {0.1, 0.2, 0.3}, {0.1, 0.2, 0.3}, {0.1, 0.2, 0.3}}, {1.0f, 1.0f, 1.0f});
    for (vec3f_t &n : point.normals) n = {0.0f, 1.0f, 0.0f};
    soft_shadows_t none;
    CHECK(!soft_shadows_aim(&none, nullptr, 0, 0.0f, settings) && renderer.render_soft_shadows(&none) && !none.ready, "soft shadows of nothing");
    CHECK(!run(empty, here, -1.0f, settings, 16, 1) && !run(point, here, -1.0f, settings, 16, 1), "soft shadows of a mesh without any size");
    mesh_t nowhere;
    add_level(&nowhere, {0.0, 0.0, 0.0}, 1.0, true, {1.0f, 1.0f, 1.0f});
    for (vec3f_t &p : nowhere.positions) p = {NOT_A_NUMBER, INFINITY, 0.0f};
    CHECK(!run(nowhere, here, -1.0f, settings, 16, 1), "soft shadows of a mesh that is nowhere");

    // numbers of everything out of range. a bar with a plate above it, which has a small grid: that makes it quick
    mesh_t scene;
    add_box(&scene, {-0.5, -0.5, -0.05}, {0.5, -0.4, 0.05}, false, {0.5f, 0.5f, 0.5f});
    add_quad(&scene, {{-0.4, -0.3, 0.05}, {0.4, -0.3, 0.05}, {0.4, -0.3, -0.05}, {-0.4, -0.3, -0.05}}, {0.5f, 0.5f, 0.5f});
    soft_shadows_t soft;
    const placed_mesh_t placed = {&scene, here};
    CHECK(soft_shadows_aim(&soft, &placed, 1, -INFINITY, settings, 0, 1000) && soft.work && soft.work->directions.size() == SOFT_SHADOWS_MIN_DIRECTIONS && soft.work->bounces == SOFT_SHADOWS_MAX_BOUNCES,
          "soft shadows: 0 directions and 1000 bounces");
    CHECK(soft_shadows_aim(&soft, &placed, 1, -INFINITY, settings, UINT32_MAX, 0) && soft.work->directions.size() == SOFT_SHADOWS_MAX_DIRECTIONS, "soft shadows: too many directions");
    for (const float ground : {NOT_A_NUMBER, INFINITY, -0.5f, -0.45f, -0.3f, 5.0f, -1e30f}) CHECK(run(scene, here, ground, settings, 16, 1), "soft shadows with ground at %f", static_cast<double>(ground));

    // a flat mesh, tiny and huge ones
    mesh_t flat;
    add_level(&flat, {0.0, 0.0, 0.0}, 1.0, true, {0.5f, 0.5f, 0.5f});
    CHECK(run(flat, here, -0.1f, settings, 16, 1), "soft shadows of a flat mesh");
    for (const float size : {1e-18f, 1e-6f, 1e9f, 1e18f}) {
        mat4f_t scale = here;
        for (int i = 0; i < 3; ++i) scale.m[i][i] = size;
        run(scene, scale, -size, settings, 16, 1);
    }

    // broken vertices, colors, texture coordinates and surfaces
    mesh_t broken = scene;
    broken.positions[3] = {NOT_A_NUMBER, 0.0f, 0.0f};
    broken.positions[9] = {0.0f, INFINITY, 0.0f};
    broken.normals[1] = {NOT_A_NUMBER, 0.0f, 0.0f};
    broken.normals[5] = {0.0f, 0.0f, 0.0f};
    broken.normals[6] = {1e30f, 1e30f, 0.0f};
    CHECK(run(broken, here, -0.5f, settings, 16, 2), "soft shadows with some broken vertices");
    for (const float value : {NOT_A_NUMBER, INFINITY, -INFINITY, 3e38f, -5.0f, 1e20f}) {
        broken = scene;
        for (size_t t = 0; t < broken.face_colors.size(); t += 2) broken.face_colors[t] = {value, 0.5f, 0.5f};
        broken.surfaces.resize(1);
        broken.surfaces[0].emissive = {1.0f, value, 1.0f};
        CHECK(run(broken, here, -0.5f, settings, 16, 2), "soft shadows of surfaces with %g", static_cast<double>(value));

        const environment_t environment = environment_build([value](const vec3f_t d) -> vec3f_t { return {d.x > 0.5f ? value : 0.5f, 0.5f, 0.5f}; }, 16);
        render_settings_t odd = pbr_settings(&environment);
        CHECK(run(scene, here, -0.5f, odd, 16, 2), "soft shadows with %g in the environment", static_cast<double>(value));
        odd = settings;
        odd.environment_brightness = value;
        odd.environment_turn = value;
        odd.lighting.count = 2;
        odd.lighting.lights[0] = {{value, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, false};
        odd.lighting.lights[1] = {{0.0f, 1.0f, 0.0f}, {value, 1.0f, value}, {0.0f, 0.0f, 0.0f}, false};
        CHECK(run(scene, here, -0.5f, odd, 16, 2), "soft shadows with %g in the settings", static_cast<double>(value));
    }
    broken = scene;
    broken.uvs.assign(broken.vertex_count(), {NOT_A_NUMBER, 1e30f});
    broken.uvs[1] = {INFINITY, -1e30f};
    broken.textures = {plain_texture(0xFF808080u)};
    broken.triangle_textures.assign(broken.triangle_count(), 0);
    CHECK(run(broken, here, -0.5f, settings, 16, 2), "soft shadows with broken texture coordinates");

    // stopped in the middle, aimed again, thrown away
    CHECK(soft_shadows_aim(&soft, &placed, 1, -0.5f, settings, 32, 1) && !renderer.render_soft_shadows(&soft, 5) && !soft.ready, "soft shadows: done after 5 steps");
    CHECK(soft_shadows_aim(&soft, &placed, 1, -0.5f, settings, 16, 1) && renderer.render_soft_shadows(&soft) && soft.ready, "soft shadows: aimed twice");
    CHECK(soft_shadows_aim(&soft, &placed, 1, -0.5f, settings, 32, 1) && !soft.ready, "soft shadows: ready after they were aimed again");
}

} // namespace

void run_soft_shadow_tests() {
    test_lookup();
    test_directions("even light", [](vec3d_t) { return 0.7; });
    test_directions("light from one side", [](const vec3d_t d) { return 0.5 + 0.35 * d.x + 0.14 * d.y; });
    test_directions("a room with a window", [](const vec3d_t d) { return dot(d, unit({0.3, 0.5, -0.7})) > 0.97 ? 20.0 : 0.3; });
    test_directions("a window in the dark", [](const vec3d_t d) { return dot(d, unit({0.3, 0.5, -0.7})) > 0.97 ? 20.0 : 0.0; });
    test_where_directions_are();
    test_places();
    test_sphere_above_ground();
    for (const double radius : {0.0, 0.01, 0.02, 0.05, 0.1, 0.15}) test_blurred_shadow({0.0, 1.0, 0.0}, 1.0, radius);
    test_ground_against_simple(SOFT_SHADOWS_FINE);
    test_ground_against_simple(SOFT_SHADOWS_QUICK);
    test_blurred_shadow({0.6, 0.8, 0.0}, 0.8, 0.15);
    test_blurred_shadow({0.0, 0.6, -0.8}, 0.5, 0.2);
    for (const double height : {0.05, 0.3, 1.0, 3.0}) test_square_shadow(height, 0.0);
    for (const double height : {0.3, 1.0, 3.0}) test_square_shadow(height, 1.0);
    for (const double turn : {0.0, 0.9}) {
        for (const soft_shadows_quality_t quality : {SOFT_SHADOWS_FINE, SOFT_SHADOWS_QUICK}) {
            test_against_rays(turn, quality);
            test_ground_against_rays(turn, quality);
        }
    }
    test_close_surfaces();
    test_nothing_in_the_way();
    test_floor();
    test_cutouts();
}

void run_bounced_light_tests() {
    test_glowing_square();
    test_square_above_ground();
    test_unlit_square();
    test_light_from_ground();
    for (const bool closed : {true, false}) {
        for (const bool mirrored : {true, false}) test_cells(closed, mirrored);
    }
    test_narrow_lamps();
    test_ball_below_lamp();
    test_plate_above_ground();
    test_free_ways();
    test_wall_on_ground();
    test_lit_edge();
    for (const bool bright : {false, true}) test_inside_of_frame(bright);
    test_one_behind_another();
    test_thin_slabs();
    test_sunlight();
    test_glowing_room(true);
    test_glowing_room(false);
    test_guess_in_room();
    test_samples();
    test_guess_against_fine();
    test_guess_on_ground();
    test_same_bits(SOFT_SHADOWS_FINE);
    test_same_bits(SOFT_SHADOWS_QUICK);
    test_broken_input();
}
