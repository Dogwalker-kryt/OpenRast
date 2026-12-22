/**
 * Tests for soft shadows and the light that surfaces give each other: the lookups against ones written in double, shadows and
 * light that can be computed on paper (a sphere above the ground, a glowing square, a closed room that glows), a small scene
 * against rays sent out in double, whole pictures, and that threads and calls don't change a bit.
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
#include <cmath>
#include <functional>
#include <limits>
#include <random>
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
 * @brief the finished soft shadows of a mesh
 */
soft_shadows_t compute(const mesh_t &mesh, const float ground, const render_settings_t &settings, const uint32_t directions, const uint32_t bounces, const unsigned threads = 2) {
    renderer_t renderer(threads);
    soft_shadows_t soft;
    const placed_mesh_t placed = {&mesh, mat4f_identity()};
    CHECK(soft_shadows_aim(&soft, &placed, 1, ground, settings, directions, bounces), "soft shadows: no place for them");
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
    for (int i = 0; i < SOFT_SQUARES; ++i) {
        const soft_square_t &square = soft.squares[i];
        const size_t size = SOFT_SQUARE_SIZES[i];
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
    soft.squares[0] = {-2.0f, -1.0f, 0.02f};
    soft.squares[1] = {-10.0f, -9.0f, 0.15f};
    for (size_t i = 0; i < SOFT_GROUND_VALUES; ++i) soft.ground_light.push_back(static_cast<uint16_t>(light(rng)));
    // beyond the wide square everything has all the light, so its border has it too
    for (size_t i = 0; i < SOFT_SQUARE_SIZES[1]; ++i) {
        const size_t start = size_t{SOFT_SQUARE_SIZES[0]} * SOFT_SQUARE_SIZES[0], size = SOFT_SQUARE_SIZES[1];
        for (const size_t at : {i, (size - 1) * size + i, i * size, i * size + size - 1}) soft.ground_light[start + at] = 65535;
    }
    soft.ready = true;
    CHECK(render_detail::soft_shadows_ready(soft), "soft lookup: not ready");
    const soft_lookup_t lookup = render_detail::soft_lookup(soft, 0.0f);

    std::uniform_real_distribution<float> along(-3.0f, 11.0f), far(-60.0f, 60.0f);
    double worst = 0.0, worst_ground = 0.0;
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
        for (int i = 0; i < 8; ++i) {
            const double wx = static_cast<double>(soft.low.x + soft.step * x[i]), wz = static_cast<double>(soft.low.z + soft.step * z[i]);
            worst_ground = std::max(worst_ground, std::fabs(static_cast<double>(reinterpret_cast<const float *>(&open)[i]) - on_ground(soft, soft.ground_light, wx, wz)));
        }
    }
    CHECK(worst < 1e-5, "soft lookup: up to %.7f off", worst);
    // right at the border of the fine square the two disagree which of them a place is in, random values differ a lot then
    CHECK(worst_ground < 2e-3, "soft lookup: the ground is up to %.5f off", worst_ground);

    // places that aren't numbers or infinitely far away
    const __m256 broken = _mm256_setr_ps(NOT_A_NUMBER, INFINITY, -INFINITY, 1e30f, -1e30f, 0.0f, 1.0f, NOT_A_NUMBER);
    const soft_light8_t found = soft_shadows_at(lookup, soft_places(lookup, broken, broken, broken));
    const __m256 open = soft_shadows_on_ground(lookup, lookup.ground, broken, broken);
    CHECK(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_add_ps(found.shares[0][0], open), _mm256_set1_ps(4.0f), _CMP_LT_OQ)) == 0xFF, "soft lookup: broken places find something broken");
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
    CHECK(soft.ground_light.size() == SOFT_GROUND_VALUES && soft.bounced.empty(), "sphere above the ground: %zu values", soft.ground_light.size());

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
void test_against_rays(const double turn) {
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
    const soft_shadows_t soft = compute(scene, -INFINITY, settings, 256, 0);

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
 * @brief a floor looks the same whether it only gets drawn, is another mesh or a part of the model. with an occlusion map the
 *        darker one of both counts
 */
void test_floor() {
    constexpr float GROUND = -0.6f;
    const vec3f_t gray = {0.5f, 0.5f, 0.5f};
    mesh_t body, floor, both;
    add_sphere(&body, {0.0, 0.1, 0.0}, 0.6, gray);
    add_box(&body, {-0.9, -0.5, -0.2}, {-0.4, -0.3, 0.8}, false, gray);
    add_level(&floor, {0.0, static_cast<double>(GROUND), 0.0}, 0.9, true, gray);
    both = body;
    add_level(&both, {0.0, static_cast<double>(GROUND), 0.0}, 0.9, true, gray);
    body.closed = true;

    render_settings_t settings = pbr_settings(nullptr);
    const mat4f_t here = mat4f_identity();
    renderer_t renderer(2);
    soft_shadows_t soft[3];
    const placed_mesh_t separate[2] = {{&body, here}, {&floor, here}}, one = {&both, here};
    camera_t near = test_camera();
    near.distance = 2.4f;
    CHECK(soft_shadows_aim(&soft[0], separate, 1, GROUND, settings, 256, 0) && soft_shadows_aim(&soft[1], separate, 2, GROUND, settings, 256, 0) &&
          soft_shadows_aim(&soft[2], &one, 1, GROUND, settings, 256, 0), "floor: no place for soft shadows");
    picture_t pictures[3];
    for (int i = 0; i < 3; ++i) {
        CHECK(renderer.render_soft_shadows(&soft[i]), "floor: not done");
        settings.soft_shadows = &soft[i];
        pictures[i] = i < 2 ? render({&body, &floor}, near, settings) : render({&both}, near, settings);
    }
    settings.soft_shadows = nullptr;
    const picture_t without = render({&body, &floor}, near, settings);
    const auto far_off = [](const picture_t &a, const picture_t &b, const int most) {
        int count = 0;
        for (size_t p = 0; p < a.color.size(); ++p) count += color_difference(a.color[p], b.color[p]) > most;
        return count;
    };
    CHECK(far_off(pictures[0], without, 8) > 1000, "floor: there are no soft shadows");
    // the grid gets a bit coarser when the floor is in it, which shows where the box goes into the sphere
    CHECK(far_off(pictures[0], pictures[1], 8) < 50, "floor: %d pixels look different when it is another mesh", far_off(pictures[0], pictures[1], 8));
    CHECK(far_off(pictures[1], pictures[2], 4) < 10, "floor: %d pixels look different when it is a part of the model", far_off(pictures[1], pictures[2], 4));
    double worst = 0.0;
    for (double x = -0.9; x <= 0.9; x += 0.05)
        for (double z = -0.9; z <= 0.9; z += 0.05)
            for (int i = 1; i < 3; ++i) worst = std::max(worst, std::fabs(on_ground(soft[i], soft[i].ground_light, x, z) - on_ground(soft[0], soft[0].ground_light, x, z)));
    CHECK(worst < 0.03, "floor: the shadow on the ground is up to %.4f different when there is a floor", worst);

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

/**
 * @brief a square that glows, half red and half blue, above a white floor in the dark
 */
void test_glowing_square() {
    constexpr double HEIGHT = 0.9, HALF = 0.6;
    mesh_t scene;
    add_level(&scene, {0.0, 0.0, 0.0}, 1.0, true, {1.0f, 1.0f, 1.0f});
    // facing down: u grows along x, v along z
    add_level(&scene, {0.0, HEIGHT, 0.0}, HALF, false, {0.0f, 0.0f, 0.0f});
    scene.uvs.assign(8, {0.0f, 0.0f});
    for (size_t i = 4; i < 8; ++i) scene.uvs[i] = {scene.positions[i].x > 0.0f ? 1.0f : 0.0f, scene.positions[i].z > 0.0f ? 1.0f : 0.0f};
    scene.textures = {plain_texture(0xFFFFFFFFu), make_texture(64, 64, [](const uint32_t x, uint32_t) { return x < 32 ? 0xFFFF0000u : 0xFF0000FFu; })};
    scene.triangle_textures.assign(4, 0);
    scene.surfaces.resize(2);
    scene.surfaces[1].emissive = {3.0f, 3.0f, 2.0f};
    scene.surfaces[1].emissive_map = 1;
    scene.triangle_surfaces = {0, 0, 1, 1};

    const soft_shadows_t soft = compute(scene, -INFINITY, pbr_settings(&no_light()), 512, 1);
    CHECK(soft.bounced.size() == soft.points.size() / SOFT_POINT_NUMBERS * SOFT_BOUNCED_NUMBERS, "glowing square: there is no light");
    const vec3d_t red[4] = {{-HALF, HEIGHT, -HALF}, {0.0, HEIGHT, -HALF}, {0.0, HEIGHT, HALF}, {-HALF, HEIGHT, HALF}};
    const vec3d_t blue[4] = {{0.0, HEIGHT, -HALF}, {HALF, HEIGHT, -HALF}, {HALF, HEIGHT, HALF}, {0.0, HEIGHT, HALF}};
    vec3d_t sum = {0.0, 0.0, 0.0};
    double squares = 0.0, all = 0.0, worst = 0.0;
    int count = 0;
    for (double x = -0.9; x <= 0.9; x += 0.1) {
        for (double z = -0.9; z <= 0.9; z += 0.1) {
            const vec3d_t place = {x, 0.0, z}, up = {0.0, 1.0, 0.0};
            const vec3d_t expected = {3.0 * polygon_share(place, up, red), 0.0, 2.0 * polygon_share(place, up, blue)};
            const vec3d_t off = look_up(soft, place, up).bounced - expected;
            sum = sum + off;
            squares += dot(off, off);
            all += expected.x + expected.z;
            worst = std::max(worst, difference(off, {0.0, 0.0, 0.0}));
            ++count;
        }
    }
    const double most = 3.0 * polygon_share({-HALF / 2, 0.0, 0.0}, {0.0, 1.0, 0.0}, red), rms = std::sqrt(squares / count);
    CHECK(all / count > 0.4 && std::fabs(sum.x) / count < 0.02 * most && std::fabs(sum.z) / count < 0.02 * most && std::fabs(sum.y) / count < 0.001 && rms < 0.06 * most && worst < 0.15 * most,
          "glowing square: red %.4f, green %.4f and blue %.4f off on average, rms %.4f, up to %.4f, the brightest place has %.4f", sum.x / count, sum.y / count, sum.z / count, rms, worst, most);
    // behind it, and with no bounces
    CHECK(difference(look_up(soft, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0}).bounced, {0.0, 0.0, 0.0}) < 0.03, "glowing square: the floor gets light from below");
    CHECK(compute(scene, -INFINITY, pbr_settings(&no_light()), 16, 0).bounced.empty(), "glowing square: there is light without a bounce");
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
void test_same_bits() {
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
        CHECK(soft_shadows_aim(&soft, scene.meshes, 2, -0.6f, scene.settings, 48, 3), "same bits: no place");
        int calls = 1;
        while (!renderer.render_soft_shadows(&soft, run.most) && calls < 100000) {
            CHECK(!soft.ready, "same bits: ready after %d calls, but there is more to do", calls);
            ++calls;
        }
        CHECK(soft.ready && (run.most == ALL ? calls == 1 : calls > 3), "same bits: %d calls", calls);
        if (!expected.ready) {
            expected = std::move(soft);
            const auto any = [](const auto &v, const auto nothing) { return std::any_of(v.begin(), v.end(), [&](const auto n) { return n != nothing; }); };
            CHECK(any(expected.points, 1.0f) && any(expected.bounced, 0.0f) && any(expected.ground_light, uint16_t{65535}), "same bits: something is missing");
            continue;
        }
        CHECK(soft.points == expected.points && soft.bounced == expected.bounced && soft.ground_light == expected.ground_light,
              "same bits: %u threads, %u at a time: points %d, bounced %d, ground %d", run.threads, run.most, soft.points == expected.points, soft.bounced == expected.bounced,
              soft.ground_light == expected.ground_light);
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
    const auto run = [&](const mesh_t &mesh, const mat4f_t &matrix, const float ground, const render_settings_t &settings, const uint32_t directions, const uint32_t bounces) {
        soft_shadows_t soft;
        const placed_mesh_t placed = {&mesh, matrix};
        const bool aimed = soft_shadows_aim(&soft, &placed, 1, ground, settings, directions, bounces);
        CHECK(renderer.render_soft_shadows(&soft) && soft.ready == aimed, "broken soft shadows: aimed %d, ready %d", aimed, soft.ready);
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
    test_sphere_above_ground();
    test_against_rays(0.0);
    test_against_rays(0.9);
    test_close_surfaces();
    test_nothing_in_the_way();
    test_floor();
    test_cutouts();
}

void run_bounced_light_tests() {
    test_glowing_square();
    test_lit_edge();
    test_sunlight();
    test_glowing_room(true);
    test_glowing_room(false);
    test_same_bits();
    test_broken_input();
}
