/**
 * Tests for the soft edges of shadows (shadow_filter.hpp): a second implementation of the lookup that is slow and simple, the
 * edges a light with a size makes, surfaces that mustn't shadow themselves, and whole pictures.
 */

#include "../src/render/camera.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/panorama.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/renderer_detail.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr double LEAST = 1.5; // the radius of the smallest circle in texels, SHADOW_LEAST_RADIUS
constexpr double MOST = 192.0; // and of the biggest, SHADOW_MOST_RADIUS

// ------------------------------------------------------------------ maps made by hand

/**
 * @brief a map for a light from towards, with nothing in it
 * @param disc the radius of the light's disc
 */
shadow_map_t empty_map(const int size, const double disc, const vec3d_t towards = {0.36, 0.8, 0.48}, const float radius = 1.0f) {
    lighting_t lighting;
    lighting.lights[0].direction = to_float(towards);
    lighting.lights[0].follow_camera = false;
    lighting.lights[0].disc = static_cast<float>(disc);
    shadow_map_t map;
    CHECK(shadow_map_aim(&map, lighting, 0, camera_t{}, {0.0f, 0.0f, 0.0f}, radius, static_cast<uint32_t>(size)), "shadow filter: aim failed");
    std::fill(map.depth.begin(), map.depth.end(), INFINITY);
    map.empty = false;
    return map;
}

/**
 * @brief what lit() gets for one lane
 */
struct place_t {
    double u, v, z;
    double right = 0.0, down = 0.0; // how much deeper the surface gets per texel to the right and down, in texels of depth
    double length = 1.0;            // of its normal, below 0 when it is turned away from the light. it is never longer than 1
    bool wanted = true;
};

/**
 * @brief a map with everything lookups in it need
 */
struct looked_up_t {
    const shadow_map_t &map;
    mat4f_t to_normals; // the normals can be in any space
    vec3d_t right, down, towards;
    shadow8_t shadow;

    looked_up_t(const shadow_map_t &m, shadow_search_t *search, thread_pool_t *pool) : map(m) {
        to_normals = mat4f_mul(mat4f_rotate_x(0.7f), mat4f_rotate_y(-1.9f));
        const auto along = [&](const int row) { return unit({m.world_to_texel.m[row][0], m.world_to_texel.m[row][1], m.world_to_texel.m[row][2]}); };
        right = along(0);
        down = along(1);
        towards = along(2) * -1.0; // the depth grows away from the light
        shadow = openrast::render_detail::shadow_lookup(m, to_normals, search, pool);
    }

    /**
     * @brief 8 places at once. without tables they all have the same normal, so that takes a lookup for each of them
     */
    std::array<float, 8> operator()(const std::array<place_t, 8> &places) const {
        alignas(32) float in[6][8], out[8];
        alignas(32) int32_t wanted[8];
        for (size_t i = 0; i < 8; ++i) {
            const place_t &p = places[i];
            // walking along a surface goes away from the light where its normal leans to
            const vec3f_t n = to_float(unit(right * p.right + down * p.down + towards) * p.length);
            const vec4f_t t = mat4f_mul_vec4f(&to_normals, {n.x, n.y, n.z, 0.0f});
            const double values[6] = {p.u, p.v, p.z, t.x, t.y, t.z};
            for (int k = 0; k < 6; ++k) in[k][i] = static_cast<float>(values[k]);
            wanted[i] = p.wanted ? -1 : 0;
        }
        std::array<float, 8> result = {};
        const __m256 u = _mm256_load_ps(in[0]), v = _mm256_load_ps(in[1]), z = _mm256_load_ps(in[2]);
        if (!shadow.search) {
            for (size_t i = 0; i < 8; ++i) {
                _mm256_store_ps(out, shadow.lit_unprepared(u, v, z, {in[3][i], in[4][i], in[5][i]}));
                if (places[i].wanted) result[i] = out[i];
            }
            return result;
        }
        const __m256 every = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(wanted)));
        _mm256_store_ps(out, shadow.lit(u, v, z, _mm256_load_ps(in[3]), _mm256_load_ps(in[4]), _mm256_load_ps(in[5]), every));
        std::copy_n(out, 8, result.begin());
        return result;
    }

    /**
     * @brief a single place
     */
    double operator()(const place_t &p) const {
        std::array<place_t, 8> places;
        places.fill(p);
        return (*this)(places)[3];
    }
};

// ------------------------------------------------------------------ the second implementation

/**
 * @brief how much of a texel a circle covers whose middle is sqrt(squared) away from that of the texel
 */
double cover(const double squared, const double radius) {
    return std::clamp(0.5 + 0.5 * (radius - squared / radius), 0.0, 1.0);
}

/**
 * @brief shadow8_t::lit() a second time: in double, one texel after the other and without anything that only saves work
 */
class reference_t {
public:
    /**
     * @param with_size false: every edge is as sharp as without a size of the light, what the lookup does without tables
     */
    explicit reference_t(const shadow_map_t &map, const bool with_size = true)
        : depth_(map.depth), size_(static_cast<int>(map.size)), bias_(2.0 / size_), spread_(with_size ? static_cast<double>(map.disc) * size_ / 2.0 : 0.0), wide_(LEAST / spread_) {}

    // which copies the last lookup looked at, -1 = it only needed the smallest circle
    mutable int first = -1, second = -1;
    // how often the first of them had nothing of a thing that is right in front of the place, and how often the second one had neither
    // the gap that the light comes through nor something far away
    mutable int missed = 0, gaps = 0;

    /**
     * @param nudge the radius of a circle times this decides which copy of the map it takes
     */
    double lit(const place_t &p, const double nudge = 1.0) const {
        first = second = -1;
        if (std::isnan(p.u) || std::isnan(p.v) || std::isnan(p.z)) return 0.0;
        if (std::max(std::fabs(p.u), std::fabs(p.v)) > 1e6) return 1.0;
        // the smallest circle: how much gets past the things in the way that aren't far away?
        double all = 0.0, past = 0.0, nearest_there = INFINITY;
        for_texels(0, p.u, p.v, LEAST, [&](const double dx, const double dy, const double depth) {
            const double share = cover(dx * dx + dy * dy, LEAST);
            all += share;
            if (!(depth < p.z - bias_) || p.z - depth > wide_) past += share;
            if (dx > -2.0 && dx <= 2.0 && dy > -2.0 && dy <= 2.0) nearest_there = std::min(nearest_there, depth); // 4 x 4 texels
        });
        past /= all;
        const double nearest = nearest_around(p);
        if (!(p.z - nearest > wide_) || past == 0.0) return past;

        // how far away are the far things that the light's cone meets, on average?
        const double biggest = std::clamp((p.z - nearest) * spread_, LEAST, MOST);
        first = copy_for(biggest * nudge, 3.0);
        const double per_texel = 1.0 / (1 << first);
        double parts = 0.0, sum = 0.0;
        for_texels(first, p.u, p.v, biggest * per_texel, [&](const double dx, const double dy, const double depth) {
            const double away = p.z - depth;
            if (!(away > wide_)) return;
            const double own = std::max(std::min(away * spread_, biggest) * per_texel, 1.0);
            const double part = cover(dx * dx + dy * dy, own) / (own * own);
            parts += part;
            sum += part * away;
        });
        // a copy that has none of them says nothing about the texels right in front of the place
        const double average = parts > 0.0 ? sum / parts : p.z - nearest_there;
        missed += parts == 0.0 && average > wide_;
        if (!(average > wide_)) return past;

        // the share of the circle for that which they leave open
        const double radius = std::clamp(spread_ * average, LEAST, biggest);
        second = copy_for(radius * nudge, 7.0);
        const double cell = 1 << second, r = radius / cell, at_least = std::min(2.0 * parts / PI / past, 1.0);
        double open = 0.0, blocked = 0.0;
        for_texels(second, p.u, p.v, r, [&](const double dx, const double dy, const double depth) {
            const double squared = dx * dx + dy * dy, share = cover(squared, r), away = p.z - depth;
            const double surface = -(dx * p.right + dy * p.down) * cell * 2.0 / size_; // so much nearer to the light is it there
            if (!(away - bias_ > std::max(surface, 0.0))) {
                open += share;
            } else if (away > wide_) {
                const double own = away * spread_ / cell + 1.0;
                blocked += share * std::clamp((own * own - squared) / (2.0 * r), at_least, 1.0);
            }
        });
        // all of them can be near things, the place is at a gap between them then. something far away can be behind that
        const bool covered = p.z - nearest_there > wide_;
        gaps += blocked == 0.0 && open == 0.0 && !covered;
        if (blocked == 0.0) return open > 0.0 || !covered ? past : 0.0;
        return past * open / (open + blocked);
    }

private:
    std::vector<float> depth_;
    int size_;
    double bias_, spread_, wide_;
    mutable std::array<std::vector<double>, 7> cells_; // see nearest_around()

    static int copy_for(const double radius, const double most) {
        int copy = 0;
        while (copy < shadow_search_t::COPIES - 1 && radius > most * (1 << copy)) ++copy;
        return copy;
    }

    double at(const int x, const int y) const {
        const bool inside = x >= 0 && y >= 0 && x < size_ && y < size_;
        return inside ? depth_[static_cast<size_t>(y) * static_cast<size_t>(size_) + static_cast<size_t>(x)] : INFINITY;
    }

    /**
     * @brief the bits of n the other way round
     */
    static int turned_around(const int n, const int bits) {
        int out = 0;
        for (int b = 0; b < bits; ++b) out = out * 2 + (n >> b & 1);
        return out;
    }

    /**
     * @brief calls look(dx, dy, depth) for all texels of a copy that a circle can cover, and some more
     * @param radius in texels of the copy, and so are dx and dy, from the place to the middle of the texel
     */
    template <typename Look>
    void for_texels(const int copy, const double u, const double v, const double radius, const Look &look) const {
        const int count = 1 << copy;
        const double x = u / count, y = v / count, reach = radius + 1.5;
        for (int j = static_cast<int>(std::floor(y - reach)); j < y + reach; ++j) {
            for (int i = static_cast<int>(std::floor(x - reach)); i < x + reach; ++i) {
                const int column = i * count + turned_around(j & (count - 1), copy), row = j * count + turned_around(i & (count - 1), copy);
                look((column + 0.5) / count - x, (row + 0.5) / count - y, at(column, row));
            }
        }
    }

    /**
     * @brief the nearest depth in the 3 x 3 cells around a place. a cell is as big as the biggest circle that could be needed
     */
    double nearest_around(const place_t &p) const {
        // the texels of a copy are up to 2 / 7 of the radius wide, and a circle covers a bit of those half of that beside it
        const double reach = std::clamp((p.z + 1.0) * spread_, LEAST, MOST) * 8.0 / 7.0 + 0.5;
        int cell = 4, number = 0;
        while (cell < reach) cell *= 2, ++number;
        const int per_row = size_ / cell + 1;
        std::vector<double> &cells = cells_[static_cast<size_t>(number)];
        if (cells.empty()) {
            cells.assign(static_cast<size_t>(per_row) * static_cast<size_t>(per_row), INFINITY);
            for (int y = 0; y < size_; ++y) {
                for (int x = 0; x < size_; ++x) {
                    double &nearest = cells[static_cast<size_t>(y / cell * per_row + x / cell)];
                    nearest = std::min(nearest, at(x, y));
                }
            }
        }
        const int cx = static_cast<int>(std::floor(p.u / cell)), cy = static_cast<int>(std::floor(p.v / cell));
        double nearest = INFINITY;
        for (int y = std::max(cy - 1, 0); y <= std::min(cy + 1, per_row - 1); ++y) {
            for (int x = std::max(cx - 1, 0); x <= std::min(cx + 1, per_row - 1); ++x) nearest = std::min(nearest, cells[static_cast<size_t>(y * per_row + x)]);
        }
        return nearest;
    }
};

int between(std::mt19937 &rng, const int least, const int most) {
    return std::uniform_int_distribution<int>(least, most)(rng);
}

/**
 * @brief a map with random things on it and a floor, and random places in it
 * @note every depth is a multiple of 1 / 128 of the bias, and that of every place is halfway between two of them. the places are
 *       in 16ths of a texel, and slopes in 8ths. so whatever the lookup compares is never so close to being equal that rounding
 *       could decide it: float and double have to decide alike, and all that is left is the rounding of sums
 */
struct scene_t {
    enum kind_t { NOISE, BOXES, DISCS, LINES, DOTS, HOLES, TILES, RAMPS, KINDS };

    std::mt19937 &rng;
    int size;
    shadow_map_t map;
    int right, down, middle; // the floor: how much deeper it gets per texel, and its depth in the middle of the map

    /**
     * @param wide from how many units on a thing is far away, that gives the size of the light. 0 = it has none. it is odd, a
     *        circle never just reaches the end of a cell then
     */
    scene_t(std::mt19937 &random, const kind_t kind, const int texels, const int wide)
        : rng(random), size(texels), map(empty_map(texels, wide == 0 ? 0.0 : 192.0 / (wide | 1), random_direction(random), std::exp2(static_cast<float>(between(random, -2, 2))))) {
        right = between(rng, -12, 12);
        down = between(rng, -12, 12);
        middle = between(rng, 0, 48 * size);
        // half of the maps have it, all of them have places on it
        if (rng() % 2 == 0 && kind != NOISE) each([&](const int x, const int y) { put(x, y, floor_at(16 * x + 8, 16 * y + 8)); });
        add(kind);
    }

    /**
     * @param u, v in 16ths of a texel
     */
    int floor_at(const int u, const int v) const { return middle + right * (u - 8 * size) + down * (v - 8 * size); }

    template <typename Do>
    void each(const Do &what) {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) what(x, y);
        }
    }

    /**
     * @brief the light sees the nearest thing, and nothing outside of -1 to 1
     */
    void put(const int x, const int y, const int depth) {
        if (x < 0 || y < 0 || x >= size || y >= size || std::abs(depth) > 64 * size) return;
        float &texel = map.depth[static_cast<size_t>(y) * static_cast<size_t>(size) + static_cast<size_t>(x)];
        texel = std::min(texel, static_cast<float>(depth / (64.0 * size)));
    }

    int some_depth() { return between(rng, -64 * size, 20 * size); }

    void add(const kind_t kind) {
        const auto box = [&](const int x0, const int y0, const int w, const int h, const auto &what) {
            for (int y = std::max(y0, 0); y < std::min(y0 + h, size); ++y) {
                for (int x = std::max(x0, 0); x < std::min(x0 + w, size); ++x) what(x, y);
            }
        };
        const int half = std::max(size / 2, 1);
        if (kind == NOISE) each([&](const int x, const int y) { if (rng() % 4 != 0) put(x, y, between(rng, -64 * size, 64 * size)); });
        if (kind == HOLES) { const int depth = some_depth(); each([&](const int x, const int y) { put(x, y, depth); }); }
        if (kind == TILES) {
            // all of it is covered, by near and by far things
            const int side = between(rng, 1, 9);
            std::vector<int> depths(64);
            for (int &d : depths) d = some_depth();
            each([&](const int x, const int y) { put(x, y, depths[static_cast<size_t>((x / side * 7 + y / side * 13) % 64)]); });
        }
        for (int n = 0; n < 8; ++n) {
            const int depth = some_depth(), x = between(rng, -half / 2, size), y = between(rng, -half / 2, size), w = between(rng, 1, half), h = between(rng, 1, half);
            if (kind == BOXES) box(x, y, w, h, [&](const int i, const int j) { put(i, j, depth); });
            if (kind == DISCS) box(x, y, w, w, [&](const int i, const int j) { if (std::hypot(2 * (i - x) + 1 - w, 2 * (j - y) + 1 - w) < w) put(i, j, depth); });
            if (kind == HOLES) box(x, y, between(rng, 1, 7), between(rng, 1, 7), [&](const int i, const int j) { map.depth[static_cast<size_t>(j * size + i)] = INFINITY; });
            if (kind == LINES) {
                const int along = between(rng, -1, 1), across = along == 0 ? 1 : between(rng, -1, 1);
                for (int i = 0; i < size; ++i) put(x + along * i, y + across * i, depth);
            }
            if (kind == DOTS) for (int i = 0; i < std::max(size / 4, 1); ++i) put(between(rng, 0, size - 1), between(rng, 0, size - 1), some_depth());
            if (kind == RAMPS) {
                const int a = between(rng, -40, 40), b = between(rng, -40, 40);
                box(x, y, w, h, [&](const int i, const int j) { put(i, j, depth + a * 16 * (i - x) + b * 16 * (j - y)); });
            }
        }
    }

    place_t random_place() {
        int u = between(rng, 0, 16 * size), v = between(rng, 0, 16 * size);
        const unsigned where = rng() % 8;
        if (where == 0) { // outside too
            u = between(rng, -16 * 240, 16 * (size + 240));
            v = between(rng, -16 * 240, 16 * (size + 240));
        } else if (where == 1) { // at the borders of the cells that the tables have
            u = u / 128 * 128 + between(rng, -1, 1);
            v = v / 128 * 128 + between(rng, -1, 1);
        } else if (where == 2) { // on the middles and the corners of texels
            u = u / 8 * 8;
            v = v / 8 * 8;
        }
        place_t p;
        int depth;
        if (rng() % 2 == 0) {
            // on the floor, off it by 2 texels like the renderer
            p.right = right / 8.0;
            p.down = down / 8.0;
            depth = floor_at(u, v) - static_cast<int>(256.0 * std::sqrt(1.0 + p.right * p.right + p.down * p.down));
        } else {
            const int most = rng() % 2 == 0 ? 16 : 200;
            p.right = between(rng, -most, most) / 8.0;
            p.down = between(rng, -most, most) / 8.0;
            // some are far behind everything that the map can have, like a floor that goes on behind the scene
            depth = between(rng, -64 * size, (rng() % 4 == 0 ? 400 : 80) * size);
        }
        p.u = u / 16.0;
        p.v = v / 16.0;
        p.z = (depth + 0.5) / (64.0 * size);
        p.length = std::exp2(between(rng, -6, 0)) * (rng() % 16 == 0 ? -1.0 : 1.0);
        p.wanted = rng() % 16 != 0;
        return p;
    }
};

/**
 * @brief what is left when float and double decide alike: circles with a radius of 7 texels, and sums of some hundred texels
 */
constexpr double ROUNDING = 2e-6;

/**
 * @brief the library against the second implementation: random maps of all sizes, with all kinds of things on them, and lights from
 *        the size of the sun to ones so big that everything in the way of them is far away
 */
void test_against_reference() {
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(7);
    int wrong = 0, count = 0, missed = 0, looked_at[2][shadow_search_t::COPIES] = {};
    double worst = 0.0;
    const int sizes[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 33, 60, 64, 65, 100, 127, 128, 130, 200, 255, 256, 257, 300, 384, 500, 512};
    for (const int size : sizes) {
        for (int kind = 0; kind < scene_t::KINDS; ++kind) {
            const int wide = kind == 3 && size % 2 == 1 ? 0 : static_cast<int>(60.0 * std::pow(1000.0, between(rng, 0, 1000) / 1000.0));
            scene_t scene(rng, static_cast<scene_t::kind_t>(kind), size, wide);
            const looked_up_t look_up(scene.map, &search, &pool);
            const reference_t reference(scene.map);
            for (int group = 0; group < 40; ++group) {
                std::array<place_t, 8> places;
                for (place_t &p : places) p = scene.random_place();
                const std::array<float, 8> got = look_up(places);
                for (size_t i = 0; i < 8; ++i) {
                    const place_t &p = places[i];
                    const auto off = [&](const double nudge) { return std::fabs(got[i] - (p.wanted && p.length > 0.0 ? reference.lit(p, nudge) : 0.0)); };
                    double difference = off(1.0);
                    if (reference.second >= 0) ++looked_at[0][reference.first], ++looked_at[1][reference.second];
                    // an average distance can be anything, also one that is just between two copies
                    if (difference > ROUNDING) difference = std::min({difference, off(1.0 - 1e-6), off(1.0 + 1e-6)});
                    ++count;
                    worst = std::max(worst, difference);
                    if (difference <= ROUNDING) continue;
                    if (wrong++ < 5) {
                        printf("    map of %d texels, kind %d, disc %g: at (%g, %g), depth %.6f, slope (%g, %g), length %g: %.6f, expected %.6f\n", size, kind,
                               scene.map.disc, p.u, p.v, p.z, p.right, p.down, p.length, got[i], reference.lit(p));
                    }
                }
            }
            missed += reference.missed;
        }
    }
    CHECK(wrong == 0, "shadow filter: %d of %d lookups differ from the second implementation, the worst by %g", wrong, count, worst);
    // the last copy is only for the first look at a circle
    const int least_first = *std::min_element(looked_at[0], looked_at[0] + shadow_search_t::COPIES);
    const int least_second = *std::min_element(looked_at[1], looked_at[1] + shadow_search_t::COPIES - 1);
    CHECK(least_first > 500 && least_second > 500 && missed > 100, "shadow filter: too few lookups look at some of the copies (%d and %d), or find nothing in them (%d)", least_first,
          least_second, missed);
}

// ------------------------------------------------------------------ what a light with a size does

/**
 * @brief how much of a round light can be seen past a straight edge
 * @param t how far beside the edge its middle is, in radii of the light
 */
double past_edge(const double t) {
    const double c = std::clamp(t, -1.0, 1.0);
    return 0.5 + (c * std::sqrt(1.0 - c * c) + std::asin(c)) / PI;
}

/**
 * @brief makes everything nearer to the light where inside(x, y) says so, x and y are the middles of texels
 */
template <typename Inside>
void fill(shadow_map_t &map, const double depth, const Inside &inside) {
    for (uint32_t y = 0; y < map.size; ++y) {
        for (uint32_t x = 0; x < map.size; ++x) {
            float &texel = map.depth[static_cast<size_t>(y) * map.size + x];
            if (inside(x + 0.5, y + 0.5)) texel = std::min(texel, static_cast<float>(depth));
        }
    }
}

/**
 * @brief the edge of a big thing above a floor: the light fades like that of a disc that a line cuts, and over a width that is
 *        proportional to the distance of the thing and to the size of the light
 */
void test_straight_edges() {
    constexpr int SIZE = 640, PLACES = 2048, STEPS = 32;
    constexpr double MIDDLE = SIZE / 2.0, Z = 0.45, RANGE = 1.25;
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(11);
    // light times shadow, summed up across an edge with a radius of 1: a width that doesn't care where the edge is
    double width_of_one = 0.0;
    for (int i = 0; i < 1000; ++i) {
        const double l = past_edge((i + 0.5) / 500.0 - 1.0);
        width_of_one += l * (1.0 - l) / 500.0;
    }
    for (const double disc : {0.02, 0.08, 0.3}) {
        for (const double away : {0.3, 0.7, 1.4}) {
            const double radius = disc * away * SIZE / 2.0; // 1 NDC depth is as long as half of the map
            double worst = 0.0, worst_width = 0.0;
            for (const double angle : {0.0, 0.3, PI / 4.0, 2.0}) {
                const double c = std::cos(angle), s = std::sin(angle);
                shadow_map_t map = empty_map(SIZE, disc);
                fill(map, Z - away, [&](const double x, const double y) { return (x - MIDDLE) * c + (y - MIDDLE) * s < 0.0; });
                const looked_up_t look_up(map, &search, &pool);
                double sums[STEPS] = {}, expected[STEPS] = {}, width = 0.0;
                for (int i = 0; i < PLACES; i += 8) {
                    std::array<place_t, 8> places;
                    std::array<double, 8> t;
                    for (size_t k = 0; k < 8; ++k) {
                        t[k] = ((i + static_cast<double>(k) + 0.5) / PLACES * 2.0 - 1.0) * RANGE;
                        const double along = between(rng, -1000, 1000) / 1000.0 * std::max(0.4 * radius, 6.0);
                        places[k] = {MIDDLE + c * t[k] * radius - s * along, MIDDLE + s * t[k] * radius + c * along, Z};
                    }
                    const std::array<float, 8> got = look_up(places);
                    for (size_t k = 0; k < 8; ++k) {
                        sums[i * STEPS / PLACES] += got[k] * STEPS / PLACES;
                        expected[i * STEPS / PLACES] += past_edge(t[k]) * STEPS / PLACES;
                        width += got[k] * (1.0 - got[k]) * 2.0 * RANGE / PLACES;
                    }
                }
                for (int i = 0; i < STEPS; ++i) worst = std::max(worst, std::fabs(sums[i] - expected[i]));
                worst_width = std::max(worst_width, std::fabs(width / width_of_one - 1.0));
            }
            CHECK(worst < 0.06 && worst_width < 0.04, "shadow filter: an edge %.1f in front of a floor, light of %g: the light is up to %.3f off, and the width of the edge %.1f %%", away, disc,
                  worst, worst_width * 100.0);
        }
    }
}

/**
 * @brief small things far in front of a big light hide the share of it that they cover, wherever the thinned-out copies have
 *        their texels
 */
void test_small_things() {
    constexpr double Z = 0.3, AWAY = 0.9;
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(12);
    for (const double radius : {4.0, 7.0, 12.0, 30.0, 60.0, 120.0}) {
        for (const double share : {0.1, 0.3, 0.6}) { // of the radius of the light's cone
            const double thing = share * radius;
            if (thing < 1.0) continue;
            const int size = static_cast<int>(2.6 * radius + 20.0);
            double worst = 0.0, sum = 0.0;
            constexpr int ROUNDS = 6;
            for (int round = 0; round < ROUNDS; ++round) {
                shadow_map_t map = empty_map(size, radius / AWAY * 2.0 / size);
                const double x = size / 2.0 + between(rng, -160, 160) / 16.0, y = size / 2.0 + between(rng, -160, 160) / 16.0;
                int texels = 0;
                fill(map, Z - AWAY, [&](const double i, const double j) {
                    const bool inside = std::hypot(i - x, j - y) < thing;
                    texels += inside;
                    return inside;
                });
                const looked_up_t look_up(map, &search, &pool);
                const double got = look_up(place_t{x, y, Z}), expected = 1.0 - texels / (PI * radius * radius);
                worst = std::max(worst, std::fabs(got - expected));
                sum += (got - expected) / ROUNDS;
            }
            CHECK(worst < 0.09 && std::fabs(sum) < 0.06, "shadow filter: a disc of %.1f texels in front of a light with a cone of %.0f: the light is up to %.3f off, on average %.3f",
                  thing, radius, worst, sum);
        }
    }
}

/**
 * @brief a bigger light makes edges softer, but the light that is missing in the whole shadow stays the same: as much as the thing
 *        that casts it covers
 */
void test_missing_light() {
    constexpr int SIZE = 256, SIDE = 60, STEP = 2;
    constexpr double Z = 0.4, AWAY = 0.8;
    thread_pool_t pool(1);
    shadow_search_t search;
    for (const double radius : {1.0, 4.0, 10.0, 25.0, 50.0}) {
        shadow_map_t map = empty_map(SIZE, radius / AWAY * 2.0 / SIZE);
        fill(map, Z - AWAY, [&](const double x, const double y) { return std::max(std::fabs(x - 130.0), std::fabs(y - 123.0)) < SIDE / 2.0; });
        const looked_up_t look_up(map, &search, &pool);
        double missing = 0.0;
        for (int y = 0; y < SIZE; y += STEP) {
            for (int x = 0; x < SIZE; x += 8 * STEP) {
                std::array<place_t, 8> places;
                for (int k = 0; k < 8; ++k) places[static_cast<size_t>(k)] = {x + k * STEP + 0.7, y + 0.3, Z};
                for (const float lit : look_up(places)) missing += (1.0 - lit) * STEP * STEP;
            }
        }
        CHECK(std::fabs(missing / (SIDE * SIDE) - 1.0) < 0.03, "shadow filter: a light with a cone of %.0f texels is missing on %.0f texels, the thing in front of it has %d", radius,
              missing, SIDE * SIDE);
    }
}

/**
 * @brief no light comes through where everything is covered, by near and by far things side by side
 */
void test_closed_things() {
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(13);
    int bright = 0, count = 0;
    for (const double most : {2.0, 6.0, 20.0, 90.0}) { // the radius of the circle for something 2 NDC depth away
        const int size = most > 50.0 ? 512 : 200;
        for (int round = 0; round < 6; ++round) {
            shadow_map_t map = empty_map(size, most / size);
            const double wide = LEAST * 2.0 / most;
            const int side = between(rng, 1, 40);
            std::vector<double> depths(97);
            // some just nearer than what is far away, some just farther, some anywhere
            for (size_t i = 0; i < depths.size(); ++i) depths[i] = i % 3 == 0 ? 0.1 * i / 97.0 - 1.0 : std::max(0.6 - wide * (1.0 + 0.1 * between(rng, -9, 9)), -1.0);
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const double depth = depths[static_cast<size_t>((x / side * 7 + y / side * 31) % 97)];
                    map.depth[static_cast<size_t>(y * size + x)] = static_cast<float>(std::min(depth, 0.55));
                }
            }
            const looked_up_t look_up(map, &search, &pool);
            const int border = static_cast<int>(most * 8.0 / 7.0) + 4;
            const auto away_from_border = [&] { return between(rng, 16 * border, 16 * (size - border)) / 16.0; };
            for (int i = 0; i < 100; ++i) {
                std::array<place_t, 8> places;
                for (place_t &p : places) p = {away_from_border(), away_from_border(), between(rng, 600, 1000) / 1000.0};
                for (const float lit : look_up(places)) ++count, bright += lit != 0.0f;
            }
        }
    }
    CHECK(bright == 0, "shadow filter: light gets to %d of %d places through things without holes", bright, count);
}

/**
 * @brief a near thing with rare gaps, and behind it a far one without any: no light comes through the gaps, also where a
 *        thinned-out copy of the map has none of them. and when the far one is only behind the gaps beside it, some does
 */
void test_gaps() {
    constexpr int SIZE = 256;
    constexpr double Z = 0.5;
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(14);
    int bright = 0, count = 0, wrong = 0, open = 0, gaps = 0;
    for (const double radius : {9.0, 20.0, 45.0}) { // of the circle for the far one
        for (const int gap : {1, 2, 3, 5}) {
            shadow_map_t map = empty_map(SIZE, radius / 1.45 * 2.0 / SIZE);
            std::fill(map.depth.begin(), map.depth.end(), static_cast<float>(Z - 4.0 / SIZE)); // 2 texels in front of the places
            std::vector<place_t> places;
            for (int y = 60; y < SIZE - 60; y += 20) {
                for (int x = 60; x < SIZE - 60; x += 20) {
                    const int left = x + between(rng, 0, 8), top = y + between(rng, 0, 8);
                    fill(map, -0.95, [&](const double i, const double j) { return i > left && i < left + gap && j > top && j < top + gap; });
                    places.push_back({left + gap / 2.0 + between(rng, -12, 12) / 16.0, top + gap / 2.0 + between(rng, -12, 12) / 16.0, Z});
                }
            }
            const looked_up_t look_up(map, &search, &pool);
            for (const place_t &p : places) ++count, bright += look_up(p) != 0.0;

            // nothing is behind these gaps now, but behind some single texels around them
            for (float &depth : map.depth) depth = depth < -0.9f ? INFINITY : depth;
            for (const place_t &p : places) {
                for (int i = 0; i < 4; ++i) {
                    const int x = static_cast<int>(p.u) + between(rng, -8, 8), y = static_cast<int>(p.v) + between(rng, -8, 8);
                    if (std::max(std::abs(x + 0.5 - p.u), std::abs(y + 0.5 - p.v)) > 5.0) map.depth[static_cast<size_t>(y * SIZE + x)] = -0.95f;
                }
            }
            const looked_up_t past_it(map, &search, &pool);
            const reference_t reference(map);
            for (const place_t &p : places) {
                const double light = past_it(p);
                open += light > 0.0;
                wrong += std::min(std::fabs(light - reference.lit(p)), std::fabs(light - reference.lit(p, 1.0 - 1e-6))) > ROUNDING;
            }
            gaps += reference.gaps;
        }
    }
    CHECK(bright == 0, "shadow filter: light gets to %d of %d places through a gap in front of something without any", bright, count);
    CHECK(wrong == 0 && open > count / 2 && gaps > 5, "shadow filter: at %d of %d gaps with nothing behind them the light is wrong (%d get some, %d are in no copy)", wrong, count, open, gaps);
}

/**
 * @brief places whose circles just reach an edge, or just don't: the tables have to know that, and on_map() where the edge is that
 *        of the map. a circle in a thinned-out copy reaches a bit further than its radius
 */
void test_reach() {
    constexpr int SIZE = 512;
    constexpr double AWAY = 1.5, Z = 0.5;
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(15);
    int wrong = 0, count = 0, reached = 0, cut_off = 0;
    double worst = 0.0;
    for (const double radius : {1.5, 3.4, 6.9, 7.2, 13.7, 15.4, 27.0, 31.4, 55.0, 63.4, 111.0, 127.4, 180.0}) {
        // the places are at the beginning of a cell, and the edge is just before the cell to the left of it. if cells were only as
        // big as the radius the tables would miss it
        int cell = 4;
        while (cell < radius + 0.5) cell *= 2;
        const int before = 2 * cell - static_cast<int>(1.07 * radius + 0.5);
        for (int side = 0; side < 6; ++side) {
            shadow_map_t map = empty_map(SIZE, radius / AWAY * 2.0 / SIZE);
            // covered to one side of a line, or everywhere else. the last two are covered up to the edge of the map
            const bool opening = side % 2 == 1;
            const int line = side < 4 ? before : opening ? SIZE : 0;
            const auto beyond = [&](const double x, const double y) { return (side < 2 || side == 4 ? x : y) < line; };
            fill(map, Z - AWAY, [&](const double x, const double y) { return side >= 4 || beyond(x, y) != opening; });
            const looked_up_t look_up(map, &search, &pool);
            const reference_t reference(map);
            for (int group = 0; group < 12; ++group) {
                std::array<place_t, 8> places;
                for (place_t &p : places) {
                    // so many texels from the line. what is on the other side of it is dark only if the circle doesn't get there
                    const double beside = radius * between(rng, 850, 1200) / 1000.0 + 0.5, along = between(rng, 200 * 16, 300 * 16) / 16.0;
                    const double across = side == 4 ? -beside : side == 5 ? SIZE + beside : line + beside;
                    p = {across, along, Z};
                    if (side >= 2 && side != 4) std::swap(p.u, p.v);
                }
                const std::array<float, 8> got = look_up(places);
                for (size_t i = 0; i < 8; ++i) {
                    const place_t &p = places[i];
                    const double expected = reference.lit(p), off = std::min(std::fabs(got[i] - expected), std::fabs(got[i] - reference.lit(p, 1.0 - 1e-6)));
                    ++count;
                    reached += expected > 0.0 && expected < 1.0;
                    wrong += off > ROUNDING;
                    worst = std::max(worst, off);
                    const auto all = [](const double value) { return _mm256_set1_ps(static_cast<float>(value)); };
                    cut_off += expected < 1.0 && _mm256_movemask_ps(look_up.shadow.on_map(all(p.u), all(p.v), all(p.z))) == 0;
                }
            }
        }
    }
    CHECK(wrong == 0 && reached > 1000, "shadow filter: %d of %d places whose circles just reach an edge are wrong, by up to %g (%d reach it)", wrong, count, worst, reached);
    CHECK(cut_off == 0, "shadow filter: on_map() leaves out %d places beside the map that something on it is in the way of", cut_off);
}

// ------------------------------------------------------------------ groups of 8, and places that are none

/**
 * @brief whether these are the same bits
 */
bool same_bits(const float a, const float b) {
    const auto bits = [](const float &f) {
        uint32_t out;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    };
    return bits(a) == bits(b);
}

/**
 * @brief a lane doesn't care about the others: alone, with places that nobody wants beside it, it gets the same light
 */
void test_lanes() {
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(21);
    int wrong = 0, not_zero = 0, count = 0;
    for (int kind = 0; kind < scene_t::KINDS; ++kind) {
        scene_t scene(rng, static_cast<scene_t::kind_t>(kind), 100, between(rng, 0, 3000));
        for (shadow_search_t *with : {&search, static_cast<shadow_search_t *>(nullptr)}) {
            const looked_up_t look_up(scene.map, with, &pool);
            for (int group = 0; group < 100; ++group) {
                std::array<place_t, 8> places;
                for (place_t &p : places) p = scene.random_place();
                const std::array<float, 8> together = look_up(places);
                for (size_t i = 0; i < 8; ++i) {
                    ++count;
                    std::array<place_t, 8> others;
                    for (place_t &p : others) {
                        p = scene.random_place();
                        p.wanted = false;
                    }
                    others[(i + 3) % 8].u = NAN;
                    others[(i + 5) % 8].z = INFINITY;
                    others[i] = places[i];
                    const std::array<float, 8> alone = look_up(others);
                    wrong += !same_bits(alone[i], together[i]);
                    for (size_t k = 0; k < 8; ++k) not_zero += k != i && !same_bits(alone[k], 0.0f);
                }
            }
        }
    }
    CHECK(wrong == 0 && not_zero == 0, "shadow filter: %d of %d lanes get another light alone, %d that nobody wants get some", wrong, count, not_zero);
}

/**
 * @brief places that are nan, infinite or far out of the map: nan is in shadow, outside of the map everything is lit, the light is
 *        never nan and the other lanes don't notice
 */
void test_broken_places() {
    constexpr int SIZE = 65;
    const double huge[] = {INFINITY, -INFINITY, 1e30, -1e30, 3e9, -3e9, 2147483648.0, -2147483648.0, 16777216.0, std::numeric_limits<float>::max()};
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(22);
    const auto in_16ths = [&] { return between(rng, 0, 16 * SIZE) / 16.0; };
    const auto some_slope = [&] { return between(rng, -9, 9) / 4.0; };
    int disturbed = 0, wrong = 0, count = 0;
    for (const double disc : {0.0, 0.01, 0.4}) {
        for (const bool closed : {false, true}) {
            shadow_map_t map = empty_map(SIZE, disc);
            // everything is covered, or only a part of it
            fill(map, -0.7, [&](const double x, const double y) { return closed || (x < 30.0 && y > 20.0); });
            for (shadow_search_t *with : {&search, static_cast<shadow_search_t *>(nullptr)}) {
                const looked_up_t look_up(map, with, &pool);
                const reference_t reference(map, with != nullptr);
                for (int what = 0; what < 6; ++what) {
                    for (size_t value = 0; value <= std::size(huge); ++value) {
                        std::array<place_t, 8> places;
                        for (place_t &p : places) p = {in_16ths(), in_16ths(), between(rng, -900, 900) / 1000.0, some_slope(), some_slope()};
                        const std::array<float, 8> before = look_up(places);
                        const double broken = value < std::size(huge) ? huge[value] : static_cast<double>(NAN);
                        const size_t lane = rng() % 8;
                        place_t &p = places[lane];
                        p = {32.0, 32.0, 0.5};
                        (what == 0 ? p.u : what == 1 ? p.v : what == 2 ? p.z : what == 3 ? p.right : what == 4 ? p.down : p.length) = broken;
                        const std::array<float, 8> after = look_up(places);
                        for (size_t i = 0; i < 8; ++i) disturbed += i != lane && !same_bits(before[i], after[i]);
                        const float light = after[lane];
                        ++count;
                        // a normal that isn't one can give any light, but nothing else
                        if (std::isnan(broken) ? same_bits(light, 0.0f) : what < 3 ? std::fabs(light - reference.lit(p)) <= ROUNDING : light >= 0.0f && light <= 1.0f) continue;
                        if (wrong++ < 5) printf("    disc %g, %s map, %s tables: with %g for %s the light is %g\n", disc, closed ? "closed" : "open", with ? "with" : "without", broken,
                                                std::array<const char *, 6>{"u", "v", "z", "the slope to the right", "the slope down", "the normal"}[static_cast<size_t>(what)], light);
                    }
                }
            }
        }
    }
    CHECK(wrong == 0 && disturbed == 0, "shadow filter: %d of %d broken places get a wrong light, %d lanes beside them another one", wrong, count, disturbed);

    // where nothing is in the way it doesn't matter how far away the place is
    const shadow_map_t empty = empty_map(SIZE, 0.1);
    for (shadow_search_t *with : {&search, static_cast<shadow_search_t *>(nullptr)}) {
        const looked_up_t look_up(empty, with, &pool);
        for (const double z : huge) {
            const double light = look_up(place_t{32.0, 32.0, z});
            CHECK(light == 1.0, "shadow filter: %g of the light gets to depth %g on an empty map %s tables", light, z, with ? "with" : "without");
        }
    }
}

/**
 * @brief a light whose size makes no sense counts as one without a size
 */
void test_odd_lights() {
    thread_pool_t pool(1);
    std::mt19937 rng(27);
    scene_t scene(rng, scene_t::BOXES, 90, 0);
    shadow_search_t searches[2];
    std::vector<std::array<place_t, 8>> places(200);
    for (auto &group : places) {
        for (place_t &p : group) p = scene.random_place();
    }
    scene.map.disc = 0.0f;
    const looked_up_t none(scene.map, &searches[0], &pool);
    for (const float disc : {-0.1f, -INFINITY, INFINITY, NAN}) {
        scene.map.disc = disc;
        const looked_up_t odd(scene.map, &searches[1], &pool);
        int different = 0;
        for (const auto &group : places) different += none(group) != odd(group);
        CHECK(different == 0, "shadow filter: with a light that is %g big %d of %zu lookups are different", disc, different, places.size());
    }
}

// ------------------------------------------------------------------ the tables

/**
 * @brief a map of random depths
 * @param holes some are infinitely deep. then the farthest one around every place nearly always is
 */
shadow_map_t noise_map(std::mt19937 &rng, const int size, const bool holes) {
    shadow_map_t map = empty_map(size, 0.1);
    for (float &d : map.depth) d = holes && rng() % 8 == 0 ? INFINITY : static_cast<float>(between(rng, -1000, 1000)) / 1000.0f;
    return map;
}

double depth_at(const shadow_map_t &map, const int x, const int y) {
    const int size = static_cast<int>(map.size);
    return x >= 0 && y >= 0 && x < size && y < size ? map.depth[static_cast<size_t>(y * size + x)] : INFINITY;
}

/**
 * @brief the tables have the nearest and the farthest depth in the 3 x 3 cells around every one, also around those beside the map
 */
void test_tables() {
    thread_pool_t pool(2);
    shadow_search_t search;
    std::mt19937 rng(23);
    for (const int size : {1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 34, 35, 64, 100, 127, 129, 200}) {
        const shadow_map_t map = noise_map(rng, size, rng() % 4 == 0);
        search.build(map.depth.data(), map.size, 12.0f, map.drawing, &pool);
        int wrong = 0;
        for (int bits = shadow_search_t::FIRST_CELL_BITS; bits < shadow_search_t::FIRST_CELL_BITS + shadow_search_t::TABLES; ++bits) {
            const int cell = 1 << bits, count = (size + cell - 1) / cell, t = bits % 8;
            wrong += search.table_last[t] != count + 3 || search.table_stride[t] != count + 4;
            for (int cy = -2; cy < count + 2; ++cy) {
                for (int cx = -2; cx < count + 2; ++cx) {
                    float nearest = INFINITY, farthest = -INFINITY;
                    for (int y = std::max((cy - 1) * cell, -1); y < std::min((cy + 2) * cell, size + 1); ++y) {
                        for (int x = std::max((cx - 1) * cell, -1); x < std::min((cx + 2) * cell, size + 1); ++x) {
                            nearest = std::min(nearest, static_cast<float>(depth_at(map, x, y)));
                            farthest = std::max(farthest, static_cast<float>(depth_at(map, x, y)));
                        }
                    }
                    if (farthest == -INFINITY) farthest = INFINITY; // far beside the map
                    const float *entry = &search.table[static_cast<size_t>((search.table_begin[t] + (cy + 2) * search.table_stride[t] + cx + 2) * 2)];
                    wrong += entry[0] != nearest || entry[1] != farthest;
                }
            }
        }
        CHECK(wrong == 0, "shadow tables: %d cells of a map with %d texels don't have the nearest and farthest depth around them", wrong, size);
    }
}

/**
 * @brief every texel of a copy comes from its own cell of the map, and together they take all rows and columns equally often: a
 *        thin line can't fall between them
 */
void test_copies() {
    thread_pool_t pool(2);
    shadow_search_t search;
    for (const int size : {1, 3, 8, 50, 64, 129, 256, 1024}) {
        // every texel has its number for a depth
        shadow_map_t map = empty_map(size, 0.1);
        for (size_t i = 0; i < map.depth.size(); ++i) map.depth[i] = static_cast<float>(i);
        search.build(map.depth.data(), map.size, 1.5f, map.drawing, &pool);
        for (int copy = 1; copy < shadow_search_t::COPIES; ++copy) {
            const int cell = 1 << copy, count = (size + cell - 1) / cell;
            CHECK(search.copy_size[copy] == count, "shadow copies: number %d of a map with %d texels has %d, expected %d", copy, size, search.copy_size[copy], count);
            std::vector<int> of_column(static_cast<size_t>(size)), of_row(static_cast<size_t>(size));
            int elsewhere = 0, missing = 0;
            for (int j = 0; j < count; ++j) {
                for (int i = 0; i < count; ++i) {
                    const float depth = search.copies[search.copy_begin[copy] + static_cast<size_t>(j * count + i)];
                    if (depth == INFINITY) {
                        // only for a cell that isn't all on the map
                        missing += (i + 1) * cell <= size && (j + 1) * cell <= size;
                        continue;
                    }
                    const int number = static_cast<int>(depth), x = number % size, y = number / size;
                    elsewhere += x / cell != i || y / cell != j;
                    ++of_column[static_cast<size_t>(x)], ++of_row[static_cast<size_t>(y)];
                }
            }
            CHECK(elsewhere == 0 && missing == 0, "shadow copies: %d texels of number %d of a map with %d come from another cell, %d are missing", elsewhere, copy, size, missing);
            if (size % cell != 0) continue;
            const auto [least_x, most_x] = std::minmax_element(of_column.begin(), of_column.end());
            const auto [least_y, most_y] = std::minmax_element(of_row.begin(), of_row.end());
            CHECK(std::min(*least_x, *least_y) >= count / cell && std::max(*most_x, *most_y) <= (count + cell - 1) / cell,
                  "shadow copies: number %d of a map with %d texels takes a column %d to %d times and a row %d to %d times", copy, size, *least_x, *most_x, *least_y, *most_y);
        }
    }
}

const shadow_search_t::cell_t &cell_at(const shadow_search_t &search, const int column, const int row) {
    return search.cells[static_cast<size_t>((row + 1) * search.cells_per_row + column + 1)]; // there is one more around the map
}

/**
 * @brief the cells of 8 x 8 texels have the nearest and the farthest depth in as many cells around them as the biggest circle can
 *        reach across, also those beside the map. most says how big a circle can be before it needs one more
 */
void test_cells() {
    constexpr int CELL = 1 << shadow_search_t::CELL_BITS;
    thread_pool_t pool(2);
    shadow_search_t search;
    std::mt19937 rng(26);
    for (const int size : {1, 3, 7, 8, 9, 16, 50, 127, 200}) {
        for (const float radius : {1.5f, 6.5f, 6.6f, 13.0f, 30.0f, 110.0f, 192.0f}) {
            const shadow_map_t map = noise_map(rng, size, rng() % 4 == 0);
            search.build(map.depth.data(), map.size, radius, map.drawing, &pool);
            // the texels of a copy are up to 2 / 7 of the radius wide, and a circle covers a bit of those half of that beside it
            const auto reach_of = [](const double r) { return r * 8.0 / 7.0 + 0.5; };
            const int around = static_cast<int>(std::ceil(reach_of(radius) / CELL)), count = (size + CELL - 1) / CELL;
            CHECK(search.cells_per_row == count + 2 && search.cells.size() == static_cast<size_t>(count + 2) * static_cast<size_t>(count + 2),
                  "shadow cells: a map of %d texels has %d per row, %zu in all", size, search.cells_per_row, search.cells.size());
            CHECK(search.most >= radius && reach_of(search.most) < around * CELL && reach_of(search.most) > around * CELL - 0.1,
                  "shadow cells: with %d around every one they are enough for a circle of %g texels, they say %g", around, (around * CELL - 0.5) * 7.0 / 8.0, search.most);
            int wrong = 0;
            for (int cy = -1; cy <= count; ++cy) {
                for (int cx = -1; cx <= count; ++cx) {
                    float nearest = INFINITY, farthest = -INFINITY;
                    for (int y = std::max((cy - around) * CELL, -1); y < std::min((cy + around + 1) * CELL, size + 1); ++y) {
                        for (int x = std::max((cx - around) * CELL, -1); x < std::min((cx + around + 1) * CELL, size + 1); ++x) {
                            nearest = std::min(nearest, static_cast<float>(depth_at(map, x, y)));
                            farthest = std::max(farthest, static_cast<float>(depth_at(map, x, y)));
                        }
                    }
                    const shadow_search_t::cell_t &c = cell_at(search, cx, cy);
                    wrong += c.nearest != nearest || c.farthest != farthest || !(c.low <= c.high);
                }
            }
            CHECK(wrong == 0, "shadow cells: %d of a map with %d texels don't have the nearest and farthest depth in %d around them", wrong, size, around);
        }
    }
}

/**
 * @brief what the smallest circles around the places in a cell can see is between its two planes, and on a flat surface that is
 *        tilted against the light they are so close to each other that nothing else has to be looked at
 */
void test_planes() {
    constexpr int CELL = 1 << shadow_search_t::CELL_BITS;
    thread_pool_t pool(2);
    shadow_search_t search;
    std::mt19937 rng(24);
    int outside = 0, count = 0, unknown = 0, flat = 0;
    for (const int size : {1, 3, 8, 9, 40, 100, 301}) {
        for (int kind = 0; kind < 4; ++kind) {
            shadow_map_t map = noise_map(rng, size, rng() % 2 == 0);
            // nothing but noise, a tilted surface, and one with a hole in it
            const double right = between(rng, -180, 180) / 10.0 * 2.0 / size, down = between(rng, -180, 180) / 10.0 * 2.0 / size;
            const auto surface = [&](const double u, const double v) { return 0.1 + right * (u - size / 2.0) + down * (v - size / 2.0); };
            for (int y = 0; y < size && kind > 0; ++y) {
                for (int x = 0; x < size; ++x) {
                    if (kind < 3 || std::hypot(x - size / 2, y - size / 2) > size / 5.0) map.depth[static_cast<size_t>(y * size + x)] = static_cast<float>(surface(x + 0.5, y + 0.5));
                }
            }
            search.build(map.depth.data(), map.size, 1.5f, map.drawing, &pool);
            for (int i = 0; i < 2000; ++i) {
                double u = between(rng, 0, 16 * size) / 16.0, v = between(rng, 0, 16 * size) / 16.0;
                if (i % 4 == 0) u = std::floor(u / CELL) * CELL + (i % 8 == 0 ? 0.0 : 7.999), v = std::floor(v / CELL) * CELL + (i % 16 < 8 ? 0.0 : 7.999); // in a corner of a cell
                if (std::max(u, v) >= size) continue;
                const shadow_search_t::cell_t &p = cell_at(search, static_cast<int>(u) / CELL, static_cast<int>(v) / CELL);
                const double here = static_cast<double>(p.to_right) * u + static_cast<double>(p.down) * v, low = here + p.low, high = here + p.high;
                double nearest = INFINITY, farthest = -INFINITY;
                for (int y = static_cast<int>(v) - 3; y <= v + 3; ++y) {
                    for (int x = static_cast<int>(u) - 3; x <= u + 3; ++x) {
                        if (cover((x + 0.5 - u) * (x + 0.5 - u) + (y + 0.5 - v) * (y + 0.5 - v), LEAST) == 0.0) continue;
                        nearest = std::min(nearest, depth_at(map, x, y));
                        farthest = std::max(farthest, depth_at(map, x, y));
                    }
                }
                ++count;
                outside += !(low <= nearest) || !(high >= farthest);
                // 2 texels off the surface nothing is in the way
                if ((kind != 1 && kind != 2) || u < 10.0 || v < 10.0 || u >= size - 10.0 || v >= size - 10.0) continue;
                const double texel = 2.0 / size, lifted = surface(u, v) - 2.0 * std::sqrt(texel * texel + right * right + down * down);
                ++flat;
                unknown += !(low >= lifted - texel);
            }
        }
    }
    CHECK(outside == 0, "shadow planes: around %d of %d places something isn't between the planes", outside, count);
    CHECK(unknown == 0 && flat > 5000, "shadow planes: on a flat surface they don't know at %d of %d places that nothing is in the way", unknown, flat);
}

/**
 * @brief the cells know what is in circles up to a radius. so they can only be asked about places that aren't deeper than those
 *        for which something as near to the light as possible gets a circle like that
 */
void test_deepest_places() {
    thread_pool_t pool(1);
    shadow_search_t search;
    int known = 0, all_of_them = 0;
    for (const int size : {64, 100, 512}) {
        for (const double disc : {0.0, 0.0001, 0.0047, 0.02, 0.1, 0.4, 1.0, 5.0, 100.0}) {
            const looked_up_t look_up(empty_map(size, disc), &search, &pool);
            const shadow8_t &shadow = look_up.shadow;
            const float deepest = _mm256_cvtss_f32(shadow.lanes.deepest), biggest = _mm256_cvtss_f32(shadow.biggest_circle(shadow.lanes.deepest));
            (deepest < INFINITY ? known : all_of_them) += 1;
            CHECK(biggest <= search.most * 1.00001f, "shadow filter: down to depth %g a circle can have a radius of %g texels, the cells know %g (%d texels, disc %g)", deepest,
                  biggest, search.most, size, disc);
            CHECK(deepest > 0.99f, "shadow filter: the cells know nothing about depths from %g on (%d texels, disc %g)", deepest, size, disc);
        }
    }
    CHECK(known > 5 && all_of_them > 5, "shadow filter: the test proves nothing");
}

/**
 * @brief a surface that rises towards the light comes closer to what hides the light. all of its surroundings are behind something
 *        near to the light, but where it rises to that is deeper: when the surface comes out in front of it there, some light gets
 *        to the place, and nothing may say before that everything is dark
 */
void test_rising_surfaces() {
    constexpr int SIZE = 128;
    constexpr double UNIT = 1.0 / (64.0 * SIZE), TEXEL = 2.0 / SIZE; // see scene_t
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(28);
    int wrong = 0, count = 0, dark = 0, some_light = 0;
    double worst = 0.0;
    for (int n = 0; n < 60; ++n) {
        shadow_map_t map = empty_map(SIZE, 192.0 / (between(rng, 500, 2500) | 1)); // see scene_t
        const int edge = between(rng, 50, 78), top = between(rng, -64 * SIZE, -60 * SIZE), deeper = between(rng, -40 * SIZE, 20 * SIZE);
        fill(map, top * UNIT, [](double, double) { return true; });
        for (int i = 0; i < SIZE * SIZE; ++i) {
            if (i % SIZE >= edge) map.depth[static_cast<size_t>(i)] = static_cast<float>(deeper * UNIT);
        }
        const looked_up_t look_up(map, &search, &pool);
        const reference_t reference(map);
        for (int group = 0; group < 20; ++group) {
            std::array<place_t, 8> places;
            for (place_t &p : places) {
                p.z = (between(rng, 30 * SIZE, 64 * SIZE) + 0.5) * UNIT;
                // the deeper part begins at the end of the circle, and the surface gets there at about the same depth
                const double circle = std::min((p.z - top * UNIT) * static_cast<double>(map.disc) / TEXEL, MOST);
                p.u = std::round((edge - circle * between(rng, 70, 110) / 100.0) * 16.0) / 16.0;
                p.v = between(rng, 16 * 40, 16 * 88) / 16.0;
                p.right = std::round(-(p.z - deeper * UNIT) / TEXEL / circle * between(rng, 80, 160) / 100.0 * 8.0) / 8.0;
            }
            const std::array<float, 8> got = look_up(places);
            for (size_t i = 0; i < 8; ++i) {
                const double expected = reference.lit(places[i]), off = std::min(std::fabs(got[i] - expected), std::fabs(got[i] - reference.lit(places[i], 1.0 - 1e-6)));
                ++count;
                (expected > 0.0 ? some_light : dark) += 1;
                wrong += off > ROUNDING;
                worst = std::max(worst, off);
            }
        }
    }
    CHECK(wrong == 0, "shadow filter: %d of %d places on surfaces that rise towards the light are wrong, by up to %g", wrong, count, worst);
    CHECK(dark > 1000 && some_light > 1000, "shadow filter: %d of them are dark, %d not", dark, some_light);
}

/**
 * @brief the quick answers only save work: with cells and farthest depths that say nothing the light has the same bits
 */
void test_quick_answers() {
    thread_pool_t pool(1);
    shadow_search_t search;
    std::mt19937 rng(25);
    int wrong = 0, count = 0, between_them = 0;
    double worst = 0.0;
    for (const int size : {33, 128, 260}) {
        for (int kind = 0; kind < scene_t::KINDS; ++kind) {
            for (const int wide : {0, 150, 700, 3000}) {
                scene_t scene(rng, static_cast<scene_t::kind_t>(kind), size, wide);
                const looked_up_t look_up(scene.map, &search, &pool);
                looked_up_t slow = look_up;
                shadow_search_t knows_nothing = search;
                for (shadow_search_t::cell_t &c : knows_nothing.cells) c = {0.0f, 0.0f, -INFINITY, INFINITY, -INFINITY, INFINITY};
                for (size_t i = 1; i < knows_nothing.table.size(); i += 2) knows_nothing.table[i] = INFINITY;
                slow.shadow.set_search(&knows_nothing);
                for (int group = 0; group < 50; ++group) {
                    std::array<place_t, 8> places;
                    for (place_t &p : places) p = scene.random_place();
                    const std::array<float, 8> quick = look_up(places), all = slow(places);
                    for (size_t i = 0; i < 8; ++i) {
                        ++count;
                        between_them += quick[i] > 0.0f && quick[i] < 1.0f;
                        wrong += !same_bits(quick[i], all[i]);
                        worst = std::max<double>(worst, std::fabs(quick[i] - all[i]));
                    }
                }
            }
        }
    }
    CHECK(wrong == 0 && between_them > 5000, "shadow filter: the quick answers change %d of %d lookups (%d are partly lit), the worst by %g", wrong, count, between_them, worst);
}

// ------------------------------------------------------------------ when the tables get made again

/**
 * @brief the tables get made again when the map has another drawing, and only then. 0 says that nobody knows which one it has
 */
void test_drawing_numbers() {
    constexpr int SIZE = 128;
    thread_pool_t pool(2);
    shadow_search_t search;
    const place_t place = {64.0, 64.0, 0.5};
    shadow_map_t map = empty_map(SIZE, 0.1);
    const auto look_up = [&](const shadow_map_t &m) { return looked_up_t(m, &search, &pool)(place); };
    const auto cover = [](shadow_map_t &m, const double depth) { std::fill(m.depth.begin(), m.depth.end(), static_cast<float>(depth)); };

    map.drawing = 7;
    CHECK(look_up(map) == 1.0, "shadow drawing: an empty map makes shadows");
    cover(map, -0.8);
    CHECK(look_up(map) == 1.0, "shadow drawing: the tables were made again for the same drawing, that takes time for nothing");
    map.drawing = 8;
    CHECK(look_up(map) == 0.0, "shadow drawing: the tables are still those of the drawing before");

    // two maps in turn, and one that changes without a number
    shadow_map_t other = empty_map(SIZE, 0.1);
    other.drawing = 9;
    for (int i = 0; i < 3; ++i) CHECK(look_up(map) == 0.0 && look_up(other) == 1.0, "shadow drawing: two maps in turn get each other's tables");
    other.drawing = 0;
    for (int i = 0; i < 2; ++i) {
        cover(other, -0.8);
        CHECK(look_up(other) == 0.0, "shadow drawing: without a number the tables weren't made again");
        cover(other, INFINITY);
        CHECK(look_up(other) == 1.0, "shadow drawing: without a number the tables weren't made again");
    }

    // another size, and another light for the same drawing
    std::mt19937 rng(31);
    scene_t scene(rng, scene_t::BOXES, SIZE, 700);
    scene.map.drawing = 10;
    scene_t small(rng, scene_t::BOXES, 50, 700);
    small.map.drawing = 10;
    int different = 0;
    for (const double disc : {0.3, 0.05, 1.2, 0.0, 0.3}) {
        for (scene_t *s : {&scene, &small}) {
            s->map.disc = static_cast<float>(disc);
            shadow_search_t fresh;
            const looked_up_t again(s->map, &search, &pool), first(s->map, &fresh, &pool);
            for (int i = 0; i < 100; ++i) {
                std::array<place_t, 8> places;
                for (place_t &p : places) p = s->random_place();
                different += again(places) != first(places);
            }
        }
    }
    CHECK(different == 0, "shadow drawing: after another size or light for the same drawing %d of 1000 lookups are different", different);
}

/**
 * @brief the same bits for any number of threads that make the tables
 */
void test_table_threads() {
    std::mt19937 rng(41);
    for (const int size : {7, 64, 130, 500}) {
        scene_t scene(rng, scene_t::HOLES, size, 400);
        std::vector<std::array<place_t, 8>> places(300);
        for (auto &group : places) {
            for (place_t &p : group) p = scene.random_place();
        }
        std::vector<std::array<float, 8>> expected;
        shadow_search_t by_one;
        for (const unsigned threads : {1u, 2u, 3u, 8u}) {
            thread_pool_t pool(threads);
            shadow_search_t search;
            const looked_up_t look_up(scene.map, &search, &pool);
            std::vector<std::array<float, 8>> got;
            for (const auto &group : places) got.push_back(look_up(group));
            if (expected.empty()) expected = got, by_one = search;
            const auto alike = [](const auto &a, const auto &b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0; };
            bool same_cells = search.cells.size() == by_one.cells.size() && search.most == by_one.most;
            for (size_t i = 0; same_cells && i < search.cells.size(); ++i) {
                const shadow_search_t::cell_t &a = search.cells[i], &b = by_one.cells[i];
                same_cells = same_bits(a.to_right, b.to_right) && same_bits(a.down, b.down) && same_bits(a.low, b.low) && same_bits(a.high, b.high) &&
                             same_bits(a.nearest, b.nearest) && same_bits(a.farthest, b.farthest);
            }
            CHECK(alike(search.table, by_one.table) && alike(search.copies, by_one.copies) && same_cells, "shadow filter: %u threads make other tables for %d texels than one", threads,
                  size);
            CHECK(alike(got, expected), "shadow filter: with the tables of %u threads the light is another one (%d texels)", threads, size);
        }
    }
}

// ------------------------------------------------------------------ whole pictures

constexpr uint32_t W = 128, H = 96;
constexpr color_t BLACK = 0xFF000000u;

/**
 * @brief a square around center, n is the normal of its front
 */
mesh_t square(const vec3d_t center, const vec3d_t n, const double half) {
    const vec3d_t a = unit(cross(std::fabs(n.y) < 0.9 ? vec3d_t{0.0, 1.0, 0.0} : vec3d_t{1.0, 0.0, 0.0}, n)), b = cross(n, a);
    mesh_t mesh;
    for (const auto &[x, y] : {std::pair{-half, -half}, {half, -half}, {half, half}, {-half, half}}) mesh.positions.push_back(to_float(center + a * x + b * y));
    mesh.normals.assign(4, to_float(n));
    mesh.colors.assign(4, {1.0f, 1.0f, 1.0f});
    mesh.indexes = {0, 1, 2, 0, 2, 3};
    mesh.face_normals.assign(2, to_float(n));
    mesh.face_colors.assign(2, {1.0f, 1.0f, 1.0f});
    return mesh;
}

/**
 * @brief everything that shades a pixel in another way
 */
struct style_t {
    const char *name;
    shade_mode_t shade;
    bool colors = false, texture = false, normal_map = false, glass = false;
    uint8_t msaa = 1;
    bool hidden = false; // with some more squares behind the floor: a tile gets drawn in another way then
};

constexpr style_t STYLES[] = {
    {"flat", SHADE_FLAT},
    {"flat, with a texture", SHADE_FLAT, false, true},
    {"flat glass", SHADE_FLAT, false, false, false, true},
    {"flat glass with a texture", SHADE_FLAT, false, true, false, true},
    {"smooth", SHADE_SMOOTH},
    {"smooth, msaa", SHADE_SMOOTH, false, false, false, false, 4},
    {"smooth, with colors", SHADE_SMOOTH, true},
    {"smooth, with a texture", SHADE_SMOOTH, false, true},
    {"smooth, with a texture and colors", SHADE_SMOOTH, true, true},
    {"smooth, with a normal map", SHADE_SMOOTH, false, true, true},
    {"smooth glass", SHADE_SMOOTH, false, false, false, true},
    {"smooth glass with a texture", SHADE_SMOOTH, false, true, false, true},
    {"pbr", SHADE_PBR},
    {"pbr, msaa", SHADE_PBR, false, false, false, false, 4},
    {"pbr, with colors", SHADE_PBR, true},
    {"pbr, with a texture", SHADE_PBR, false, true},
    {"pbr, with a normal map", SHADE_PBR, false, true, true},
    {"pbr, with things behind it", SHADE_PBR, false, false, false, false, 1, true},
    {"pbr, with a normal map and things behind it", SHADE_PBR, false, true, true, false, 1, true},
    {"pbr glass", SHADE_PBR, false, false, false, true},
};

std::vector<uint32_t> draw(renderer_t &renderer, const mesh_t &mesh, const mat4f_t &model, const camera_t &camera, const render_settings_t &settings) {
    buffers_t buffers(W, H);
    renderer.render_mesh(buffers.fb, buffers.db, &mesh, &model, &camera, &settings, &BLACK);
    return std::vector<uint32_t>(buffers.fb->buffer, buffers.fb->buffer + static_cast<size_t>(W) * H);
}

/**
 * @brief the light that a pixel of a picture with SHADE_PBR shows when it isn't too bright, and the way back: the tone mapper
 *        takes 0.04 away from every channel, or less where the darkest has less than 0.08
 * @param alpha of glass with nothing behind it, that comes after the tone mapper
 */
vec3d_t light_of(const uint32_t color, const double alpha) {
    const auto linear = [&](const int shift) { return srgb_decode(channel(color, shift) / 255.0) / alpha; };
    const vec3d_t shown = {linear(16), linear(8), linear(0)};
    const double least = std::min({shown.x, shown.y, shown.z}), taken = least < 0.04 ? std::sqrt(least / 6.25) - least : 0.04;
    return shown + vec3d_t{taken, taken, taken};
}
vec3d_t shown_of(const vec3d_t light, const double alpha) {
    const double least = std::min({light.x, light.y, light.z}), taken = least < 0.08 ? least - 6.25 * least * least : 0.04;
    const auto shown = [&](const double v) { return srgb_encode((v - taken) * alpha) * 255.0; };
    return {shown(light.x), shown(light.y), shown(light.z)};
}

/**
 * @brief a floor with some things in front of it that throw shadows, seen by a camera. its vertex normals lean to its corners like
 *        those of a dome, so that smooth shading makes it round
 */
struct stage_t {
    const vec3d_t center = {0.1, -0.05, 0.08}, normal = unit({0.3, 1.0, 0.4}), light = unit({-0.9, 0.55, 0.3});
    const vec3d_t across = unit(cross({0.0, 1.0, 0.0}, normal)), along = cross(normal, across); // two directions on the floor
    const double half; // how far it reaches to every side
    camera_t camera;
    mat4f_t model; // turns, moves and scales the mesh of the floor
    mesh_t floor, things;
    lighting_t lighting;

    /**
     * @param back the camera sees the back of the floor
     * @param mirrored the model matrix makes a mirror image
     * @param reach half the length of a side. a big one goes on behind the camera, its triangles have to be clipped
     * @param pitch of the camera
     */
    stage_t(const bool back, const bool mirrored, const double reach, const float pitch) : half(reach) {
        camera.distance = 1.9f;
        camera.yaw = 0.5f;
        camera.pitch = pitch;
        model = mat4f_mul(mat4f_translate(0.3f, 0.2f, -0.1f), mat4f_mul(mat4f_rotate_y(0.8f), mat4f_mul(mat4f_rotate_x(-0.6f), mat4f_scale(1.7f))));
        if (mirrored) {
            for (int row = 0; row < 3; ++row) model.m[row][0] = -model.m[row][0];
        }
        const auto to_model = [&](const vec3d_t v, const double w) {
            const vec3d_t p = v - vec3d_t{model.m[0][3], model.m[1][3], model.m[2][3]} * w;
            const auto column = [&](const int c) { return (model.m[0][c] * p.x + model.m[1][c] * p.y + model.m[2][c] * p.z) / (1.7 * 1.7); };
            return vec3d_t{column(0), column(1), column(2)};
        };
        const double side = back ? -1.0 : 1.0;
        const auto add_floor = [&](const double behind, const double size) {
            const auto first = static_cast<uint32_t>(floor.positions.size());
            for (const auto &[x, y] : {std::pair{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}}) {
                floor.positions.push_back(to_float(to_model(center + across * (x * size) + along * (y * size) - normal * behind, 1.0)));
                floor.normals.push_back(to_float(unit(to_model(seen_normal(x, y) * side, 0.0))));
            }
            for (const uint32_t i : back != mirrored ? std::array<uint32_t, 6>{0, 2, 1, 0, 3, 2} : std::array<uint32_t, 6>{0, 1, 2, 0, 2, 3}) floor.indexes.push_back(first + i);
            floor.face_normals.resize(floor.indexes.size() / 3, to_float(unit(to_model(normal * side, 0.0))));
        };
        add_floor(0.0, half);
        for (int i = 1; i < 4; ++i) add_floor(0.1 * i, 0.4); // see without_hidden()
        floor.colors.assign(floor.positions.size(), {1.0f, 1.0f, 1.0f});
        floor.face_colors.assign(floor.face_normals.size(), {1.0f, 1.0f, 1.0f});

        // squares that float at several heights, one that stands on the floor and one that nearly lies on it
        const vec3d_t beside = unit(cross(normal, light)), further = cross(normal, beside);
        const auto add = [&](const vec3d_t from_center, const vec3d_t n, const double size) {
            const auto first = static_cast<uint32_t>(things.positions.size());
            const vec3d_t a = unit(cross(std::fabs(n.y) < 0.9 ? vec3d_t{0.0, 1.0, 0.0} : vec3d_t{1.0, 0.0, 0.0}, n)), b = cross(unit(n), a);
            for (const auto &[x, y] : {std::pair{-size, -size}, {size, -size}, {size, size}, {-size, size}}) things.positions.push_back(to_float(center + from_center + a * x + b * y));
            for (const uint32_t i : {0, 1, 2, 0, 2, 3}) things.indexes.push_back(first + i);
        };
        add(light * 0.9 + beside * 0.3, light, 0.16);
        add(light * 0.5 - beside * 0.35 + further * 0.2, {0.2, 0.5, 0.7}, 0.12);
        add(light * 0.12 - beside * 0.05 - further * 0.45, normal, 0.1);
        add(beside * 0.55 - further * 0.2, further, 0.2);
        for (int i = 0; i < 3; ++i) add(light * 0.7 + beside * (0.05 - 0.1 * i) - further * 0.3, light, 0.015);

        lighting.ambient = {0.1f, 0.1f, 0.1f};
        lighting.lights[0].direction = to_float(light);
        lighting.lights[0].follow_camera = false;
        lighting.lights[0].diffuse = {1.1f, 1.1f, 1.1f};
        lighting.lights[0].specular = {0.0f, 0.0f, 0.0f};
    }

    /**
     * @brief the normal that smooth shading has on the side that is seen, x and y are -1 and 1 at the ends of the floor
     */
    vec3d_t seen_normal(const double x, const double y) const { return normal * 0.9 + (across * x + along * y) * std::sqrt((1.0 - 0.9 * 0.9) / 2.0); }

    static mesh_t without_hidden(mesh_t mesh) {
        mesh.positions.resize(4);
        mesh.normals.resize(4);
        mesh.colors.resize(4);
        mesh.indexes.resize(6);
        mesh.face_normals.resize(2);
        mesh.face_colors.resize(2);
        return mesh;
    }

    /**
     * @brief where on the floor a pixel is: across and along it, from -1 to 1. nan beside it
     * @note the corners of triangles snap to 16ths of a pixel, that moves everything between them by some hundredths of a texel
     */
    std::pair<double, double> seen_at(const uint32_t x, const uint32_t y) const {
        const view_t view(camera, W, H);
        if (half > 2.0) { // some corners are behind the camera, and where the triangles get cut off is far from what it sees
            const vec3d_t ray = view.ray(x, y), place = view.eye() + ray * (dot(center - view.eye(), normal) / dot(ray, normal)) - center;
            return {dot(place, across) / half, dot(place, along) / half};
        }
        struct corner_t {
            double a, b, x, y, per_w;
        };
        std::array<corner_t, 4> corners = {{{-1.0, -1.0, 0.0, 0.0, 0.0}, {1.0, -1.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 0.0, 0.0, 0.0}, {-1.0, 1.0, 0.0, 0.0, 0.0}}};
        for (corner_t &c : corners) {
            const vec3d_t p = center + across * (c.a * half) + along * (c.b * half) - view.eye();
            const auto in_view = [&](const int row) { return view.view.m[row][0] * p.x + view.view.m[row][1] * p.y + view.view.m[row][2] * p.z; };
            c.per_w = -1.0 / in_view(2);
            c.x = std::nearbyint((in_view(0) * view.projection.m[0][0] * c.per_w + 1.0) * W / 2.0 * 16.0) / 16.0;
            c.y = std::nearbyint((1.0 - in_view(1) * view.projection.m[1][1] * c.per_w) * H / 2.0 * 16.0) / 16.0;
        }
        for (const size_t second : {1u, 2u}) {
            const corner_t &p = corners[0], &q = corners[second], &r = corners[second + 1];
            const auto area = [&](const corner_t &from, const corner_t &to) { return (to.x - from.x) * (y + 0.5 - from.y) - (to.y - from.y) * (x + 0.5 - from.x); };
            const double of_p = area(q, r) * p.per_w, of_q = area(r, p) * q.per_w, of_r = area(p, q) * r.per_w, all = of_p + of_q + of_r;
            if (std::min({of_p, of_q, of_r}) * all < 0.0) continue;
            return {(of_p * p.a + of_q * q.a + of_r * r.a) / all, (of_p * p.b + of_q * q.b + of_r * r.b) / all};
        }
        return {NAN, NAN};
    }

    /**
     * @brief the floor as a style wants it
     */
    mesh_t dressed(const style_t &style) const {
        mesh_t mesh = style.hidden ? floor : without_hidden(floor);
        const size_t vertices = mesh.positions.size(), triangles = mesh.face_normals.size();
        if (style.colors) {
            mesh.uniform_color = false;
            const vec3f_t colors[] = {{1.0f, 0.9f, 0.8f}, {0.9f, 1.0f, 1.0f}, {1.0f, 1.0f, 0.9f}, {0.8f, 0.9f, 1.0f}};
            for (size_t i = 0; i < vertices; ++i) mesh.colors[i] = colors[i % 4];
        }
        if (style.texture) {
            const auto one_color = [](const uint32_t argb) {
                image_t image;
                image.width = image.height = 4;
                image.pixels.assign(16, argb);
                return texture_build(image);
            };
            for (size_t i = 0; i < vertices; ++i) mesh.uvs.push_back({i % 4 == 1 || i % 4 == 2 ? 1.0f : 0.0f, i % 4 >= 2 ? 1.0f : 0.0f});
            mesh.textures = {one_color(0xFFFFFFFFu), one_color(0xFFF0F8FFu)};
            mesh.triangle_textures.assign(triangles, 1);
            if (style.normal_map) {
                mesh.textures.push_back(one_color(0xFF9669FBu)); // leans 15 degrees to one side
                mesh.triangle_normal_maps.assign(triangles, 2);
                for (size_t i = 0; i < vertices; ++i) {
                    const vec3d_t n = to_double(mesh.normals[i]), to_the_right = to_double(mesh.positions[1]) - to_double(mesh.positions[0]);
                    const vec3f_t t = to_float(unit(to_the_right - n * dot(n, to_the_right)));
                    mesh.tangents.push_back({t.x, t.y, t.z, 1.0f});
                }
            }
        }
        if (style.glass) {
            mesh.blended_triangles = triangles;
            mesh.alphas.assign(vertices, 0.75f);
        }
        return mesh;
    }
};

/**
 * @brief pictures of a floor in the shadows of some things: with every kind of shading, from the front and from the back, a pixel
 *        gets as much of the light as the second implementation says for the place it shows, 2 texels off the floor
 */
void test_pictures() {
    renderer_t renderer(2);
    const mat4f_t identity = mat4f_identity();
    struct view_of_t {
        bool back, mirrored;
        double half, disc;
        uint32_t texels = 300;
        float pitch = 0.9f;
        double rounding = 2.0; // steps of a channel
        int most_wrong = 3;    // now and then a texel is just as far away as it has to be, then rounding decides
    };
    const view_of_t views[] = {
        {false, false, 1.1, 0.15},
        {true, false, 30.0, 0.05},
        {false, true, 30.0, 0.0},
        {true, true, 1.1, 0.3},
        // along a floor whose normals change a lot between what is behind the camera and the other end. nobody knows exactly where
        // the corners at that end snap to, that is a small part of the big texels
        {true, false, 3.0, 0.1, 90, 0.35f, 4.0, 15},
    };
    for (const view_of_t &c : views) {
        stage_t stage(c.back, c.mirrored, c.half, c.pitch);
        stage.lighting.lights[0].disc = static_cast<float>(c.disc);
        shadow_map_t map;
        CHECK(shadow_map_aim(&map, stage.lighting, 0, stage.camera, to_float(stage.center), 1.6f, c.texels), "shadow pictures: aim failed");
        const mesh_t floor = stage_t::without_hidden(stage.floor);
        renderer.render_shadow_map(&map, &floor, &stage.model);
        renderer.render_shadow_map(&map, &stage.things, &identity);

        // how much light the place gets that a pixel shows, with the normal of the floor and with those of smooth shading
        const reference_t reference(map);
        const auto row = [&](const int i) { return vec3d_t{map.world_to_texel.m[i][0], map.world_to_texel.m[i][1], map.world_to_texel.m[i][2]}; };
        const auto light_at = [&](const vec3d_t place, const vec3d_t normal) {
            const double facing = -dot(unit(row(2)), normal);
            if (facing <= 0.0) return 0.0;
            const vec3d_t off = place + normal * (2.0 * map.texel);
            const auto at = [&](const int i) { return dot(row(i), off) + map.world_to_texel.m[i][3]; };
            return reference.lit({at(0), at(1), at(2), dot(unit(row(0)), normal) / facing, dot(unit(row(1)), normal) / facing});
        };
        std::vector<double> lit[2];
        std::vector<bool> at_edge; // where two triangles meet msaa takes the light of other places too
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const auto [a, b] = stage.seen_at(x, y);
                const vec3d_t place = stage.center + stage.across * (a * c.half) + stage.along * (b * c.half);
                const bool on_floor = std::max(std::fabs(a), std::fabs(b)) < 0.97;
                lit[0].push_back(on_floor ? light_at(place, stage.normal) : NAN);
                lit[1].push_back(on_floor ? light_at(place, stage.seen_normal(a, b)) : NAN);
                const auto beside = stage.seen_at(x + 1, y), below = stage.seen_at(x, y + 1);
                at_edge.push_back(std::fabs(a - b) < std::fabs(beside.first - beside.second - a + b) + std::fabs(below.first - below.second - a + b));
            }
        }

        for (const style_t &style : STYLES) {
            const bool pbr = style.shade == SHADE_PBR;
            const mesh_t mesh = stage.dressed(style);
            render_settings_t settings;
            settings.shade = style.shade;
            settings.msaa = style.msaa;
            settings.lighting = stage.lighting;
            settings.environment_brightness = 0.0f;
            settings.environment_turn = 0.9f;
            const std::vector<uint32_t> plain = draw(renderer, mesh, stage.model, stage.camera, settings);
            settings.shadows = &map;
            const std::vector<uint32_t> shadowed = draw(renderer, mesh, stage.model, stage.camera, settings);
            settings.shadows = nullptr;
            settings.lighting.lights[0].diffuse = {0.0f, 0.0f, 0.0f};
            const std::vector<uint32_t> dark = draw(renderer, mesh, stage.model, stage.camera, settings);

            const std::vector<double> &expected = lit[style.shade == SHADE_FLAT ? 0 : 1];
            int count = 0, bright = 0, half_lit = 0, wrong = 0;
            double worst = 0.0;
            for (size_t i = 0; i < plain.size(); ++i) {
                if (std::isnan(expected[i]) || (style.msaa > 1 && at_edge[i])) continue; // beside the floor
                ++count;
                bright += channel(plain[i], 8) > channel(dark[i], 8) + 40;
                half_lit += channel(plain[i], 8) > channel(dark[i], 8) + 40 && expected[i] > 0.1 && expected[i] < 0.9;
                const double alpha = style.glass ? 0.75 : 1.0;
                const vec3d_t shown = shown_of(light_of(plain[i], alpha) * expected[i], alpha);
                double off = 0.0;
                for (const int shift : {0, 8, 16}) {
                    const int most = channel(plain[i], shift), least = channel(dark[i], shift), got = channel(shadowed[i], shift);
                    off = std::max(off, std::fabs(got - (pbr ? (shift == 0 ? shown.z : shift == 8 ? shown.y : shown.x) : least + (most - least) * expected[i])));
                }
                worst = std::max(worst, off);
                wrong += off > c.rounding;
            }
            // where a big triangle got cut into pieces msaa takes the light of other places again
            const int most_wrong = style.msaa > 1 && c.half > 2.0 ? 15 : c.most_wrong;
            CHECK(count > 6000 && bright > 4000 && half_lit > 300 && wrong <= most_wrong,
                  "shadow pictures: %s, seen from the %s%s, light of %g: %d of %d pixels (%d are bright, %d partly lit) are more than %.0f off, the worst by %.1f", style.name,
                  c.back ? "back" : "front", c.mirrored ? ", mirrored" : "", c.disc, wrong, count, bright, half_lit, c.rounding, worst);
        }
    }
}

/**
 * @brief the ground of a panorama loses its share of the light where the second implementation says so, also beside the map. it
 *        isn't on the map itself, so the places on it aren't lifted off
 */
void test_ground() {
    renderer_t renderer(2);
    const mat4f_t identity = mat4f_identity();
    const hdr_image_t panorama = panorama_build([](vec3f_t) { return vec3f_t{0.6f, 0.5f, 0.4f}; }, 8);
    ground_t ground;
    ground.height = -0.4f;
    ground.shadow = {0.9f, 0.7f, 0.5f};
    for (const double disc : {0.0, 0.04, 0.25}) {
        render_settings_t settings;
        settings.environment_turn = 1.1f;
        settings.lighting.lights[0].follow_camera = false;
        settings.lighting.lights[0].direction = {0.5f, 0.8f, -0.3f};
        settings.lighting.lights[0].disc = static_cast<float>(disc);
        camera_t camera;
        camera.distance = 2.6f;
        camera.yaw = 0.8f;
        camera.pitch = 0.7f;
        shadow_map_t map;
        CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.2f, 250), "shadow on the ground: aim failed");
        const auto row = [&](const int i) { return vec3d_t{map.world_to_texel.m[i][0], map.world_to_texel.m[i][1], map.world_to_texel.m[i][2]}; };
        // the last one is cut off by the edge of the map
        const vec3d_t at_edge = unit(row(0)) * -1.1 - unit(row(2)) * 0.2;
        const mesh_t things[] = {square({0.1, 0.4, 0.0}, unit({0.2, 1.0, 0.3}), 0.3), square({-0.4, -0.25, 0.3}, {0.0, 1.0, 0.0}, 0.15), square({0.3, -0.2, 0.4}, {1.0, 0.0, 0.0}, 0.2),
                                 square(at_edge, {0.0, 1.0, 0.0}, 0.25)};
        for (const mesh_t &thing : things) renderer.render_shadow_map(&map, &thing, &identity);
        settings.shadows = &map;
        buffers_t buffers(W, H);
        buffers.clear();
        renderer.render_background(buffers.fb, buffers.db, &panorama, &camera, &settings, &ground);

        const reference_t reference(map);
        const view_t view(camera, W, H);
        int half_lit = 0, beside = 0, wrong = 0;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const vec3d_t ray = view.ray(x, y), eye = view.eye();
                double lit = 1.0;
                if (ray.y < 0.0) {
                    const vec3d_t place = eye + ray * ((ground.height - eye.y) / ray.y);
                    const auto at = [&](const int i) { return dot(row(i), place) + map.world_to_texel.m[i][3]; };
                    const double facing = -unit(row(2)).y;
                    lit = reference.lit({at(0), at(1), at(2), unit(row(0)).y / facing, unit(row(1)).y / facing});
                    beside += at(0) < -3.0 && lit < 0.95;
                }
                half_lit += lit > 0.1 && lit < 0.9;
                const uint32_t color = buffers.fb->buffer[static_cast<size_t>(y) * W + x];
                double off = 0.0;
                for (const auto &[shift, light, share] : {std::tuple{16, 0.6, 0.9}, {8, 0.5, 0.7}, {0, 0.4, 0.5}}) {
                    off = std::max(off, std::fabs(channel(color, shift) - srgb_encode(light * (1.0 - share * (1.0 - lit))) * 255.0));
                }
                wrong += off > 2.0;
            }
        }
        CHECK(half_lit > 60 && wrong <= 3, "shadow on the ground, light of %g: %d of %u pixels are more than 2 off (%d are partly lit)", disc, wrong, W * H, half_lit);
        CHECK(disc < 0.1 || beside > 20, "shadow on the ground, light of %g: only %d pixels beside the map are in shadow", disc, beside);

        // a light from below doesn't get to the ground, so nothing on it is darker than elsewhere
        settings.lighting.lights[0].direction = {0.5f, -0.1f, -0.3f};
        CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.2f, 250), "shadow on the ground: aim failed");
        renderer.render_shadow_map(&map, &things[0], &identity);
        buffers_t from_below(W, H), without(W, H);
        from_below.clear();
        renderer.render_background(from_below.fb, from_below.db, &panorama, &camera, &settings, &ground);
        settings.shadows = nullptr;
        without.clear();
        renderer.render_background(without.fb, without.db, &panorama, &camera, &settings, &ground);
        const bool same = std::equal(without.fb->buffer, without.fb->buffer + size_t{W} * H, from_below.fb->buffer);
        CHECK(same, "shadow on the ground: a light from below, %g big, makes some of it darker", disc);
    }
}

/**
 * @brief every drawing has another number, whoever made it: a renderer notices that it gets a map that another one drew
 */
void test_drawings_of_renderers() {
    const mat4f_t identity = mat4f_identity();
    renderer_t one(1), other(1);
    stage_t stage(false, false, 1.1, 0.9f);
    render_settings_t settings;
    settings.lighting = stage.lighting;
    settings.lighting.lights[0].disc = 0.05f;
    shadow_map_t maps[2];
    for (int i = 0; i < 2; ++i) {
        CHECK(shadow_map_aim(&maps[i], settings.lighting, 0, stage.camera, to_float(stage.center), 1.6f, 200), "shadow drawing: aim failed");
        const mesh_t thing = square(stage.center + stage.light * 0.5 + stage.across * (i * 0.6 - 0.3), stage.light, 0.25);
        (i == 0 ? one : other).render_shadow_map(&maps[i], &thing, &identity);
    }
    std::vector<uint32_t> pictures[2];
    for (int i = 0; i < 2; ++i) {
        settings.shadows = &maps[i];
        renderer_t fresh(1);
        pictures[i] = draw(fresh, stage.floor, stage.model, stage.camera, settings);
    }
    CHECK(pictures[0] != pictures[1], "shadow drawing: two maps make the same shadows");
    for (int i = 0; i < 4; ++i) {
        settings.shadows = &maps[i % 2];
        CHECK(draw(one, stage.floor, stage.model, stage.camera, settings) == pictures[i % 2], "shadow drawing: a renderer uses the tables of another drawing");
    }
    // some more in the same map
    const uint64_t before = maps[0].drawing;
    one.render_shadow_map(&maps[0], &stage.things, &identity);
    settings.shadows = &maps[0];
    renderer_t fresh(1);
    CHECK(maps[0].drawing != before && draw(one, stage.floor, stage.model, stage.camera, settings) == draw(fresh, stage.floor, stage.model, stage.camera, settings),
          "shadow drawing: what was drawn into the map later has no shadow");

    // aimed again, and nothing is there any more. the size of the light comes with it
    settings.lighting.count = 2;
    settings.lighting.lights[1] = settings.lighting.lights[0];
    settings.lighting.lights[1].disc = 0.2f;
    CHECK(shadow_map_aim(&maps[0], settings.lighting, 1, stage.camera, to_float(stage.center), 1.6f, 200) && maps[0].disc == 0.2f, "shadow drawing: aimed at light 1 the map has a disc of %g",
          maps[0].disc);
    maps[0].disc = settings.lighting.lights[0].disc; // else the tables get made again for the other size
    const mesh_t nothing;
    one.render_shadow_map(&maps[0], &nothing, &identity);
    const std::vector<uint32_t> empty = draw(one, stage.floor, stage.model, stage.camera, settings);
    settings.shadows = nullptr;
    CHECK(empty == draw(one, stage.floor, stage.model, stage.camera, settings), "shadow drawing: what was in the map before it was aimed again still has a shadow");
}

/**
 * @brief a light with a size makes the same picture with any number of threads
 */
void test_picture_threads() {
    const mat4f_t identity = mat4f_identity();
    stage_t stage(true, false, 1.1, 0.9f);
    stage.lighting.lights[0].disc = 0.1f;
    std::vector<std::vector<uint32_t>> expected;
    int different = 0;
    for (const unsigned threads : {1u, 2u, 3u, 8u}) {
        renderer_t renderer(threads);
        shadow_map_t map;
        CHECK(shadow_map_aim(&map, stage.lighting, 0, stage.camera, to_float(stage.center), 1.6f, 500), "shadow pictures: aim failed");
        renderer.render_shadow_map(&map, &stage.floor, &stage.model);
        renderer.render_shadow_map(&map, &stage.things, &identity);
        std::vector<std::vector<uint32_t>> pictures;
        for (const style_t &style : STYLES) {
            render_settings_t settings;
            settings.shade = style.shade;
            settings.msaa = style.msaa;
            settings.lighting = stage.lighting;
            settings.shadows = &map;
            pictures.push_back(draw(renderer, stage.dressed(style), stage.model, stage.camera, settings));
        }
        if (expected.empty()) expected = pictures;
        for (size_t i = 0; i < pictures.size(); ++i) different += pictures[i] != expected[i];
    }
    CHECK(different == 0, "shadow pictures: %d are different with another number of threads", different);
}

// ------------------------------------------------------------------ nothing shadows itself

/**
 * @brief flat surfaces at all angles to the light, up to 89.9 degrees, that are in the map themselves: all of the light gets to
 *        every place on them. also when something far away is on the map too, then the lookup looks at how they are tilted
 */
void test_flat_surfaces() {
    renderer_t renderer(1);
    thread_pool_t pool(1);
    shadow_search_t search;
    const mat4f_t identity = mat4f_identity();
    std::mt19937 rng(51);
    for (const double degrees : {0.0, 30.0, 60.0, 75.0, 85.0, 88.0, 89.0, 89.9}) {
        int dark = 0, count = 0;
        double worst = 1.0;
        for (const double disc : {0.0, static_cast<double>(SUN_DISC), 0.03, 0.2}) {
            for (const int size : {64, 300, 1024}) {
                const vec3d_t light = random_direction(rng), beside = unit(cross(light, random_direction(rng)));
                const vec3d_t normal = unit(light * std::cos(degrees * PI / 180.0) + beside * std::sin(degrees * PI / 180.0));
                shadow_map_t map = empty_map(size, disc, light);
                const mesh_t surface = square({0.0, 0.0, 0.0}, normal, 0.7), lamp = square(light * 0.95, light, 0.05);
                renderer.render_shadow_map(&map, &surface, &identity);
                if (rng() % 2 == 0) renderer.render_shadow_map(&map, &lamp, &identity);
                const looked_up_t look_up(map, &search, &pool);
                const auto row = [&](const int i) { return vec3d_t{map.world_to_texel.m[i][0], map.world_to_texel.m[i][1], map.world_to_texel.m[i][2]}; };
                const double facing = dot(look_up.towards, normal);
                const vec3d_t a = unit(cross(normal, beside)), b = cross(normal, a);
                for (int group = 0; group < 60; ++group) {
                    std::array<place_t, 8> places;
                    for (place_t &p : places) {
                        // a is at right angles to the light. there is a shadow of the lamp in the middle
                        const double least = 0.1 + disc * 1.8 + 5.0 * map.texel, beside_it = least + (0.65 - least) * between(rng, 0, 1000) / 1000.0;
                        const vec3d_t on = a * (rng() % 2 == 0 ? beside_it : -beside_it) + b * (between(rng, -600, 600) / 1000.0);
                        const vec3d_t off = on + normal * (2.0 * map.texel);
                        const auto at = [&](const int i) { return dot(row(i), off) + map.world_to_texel.m[i][3]; };
                        p = {at(0), at(1), at(2), dot(look_up.right, normal) / facing, dot(look_up.down, normal) / facing};
                    }
                    for (const float lit : look_up(places)) ++count, dark += lit != 1.0f, worst = std::min<double>(worst, lit);
                }
            }
        }
        CHECK(dark == 0, "shadow filter: a flat surface %.1f degrees away from the light shadows itself at %d of %d places, the worst gets %.3f of it", degrees, dark, count, worst);
    }
}

/**
 * @brief a part of a sphere around the origin with a radius of 1, from its north pole to an angle from there
 * @param inside_out the front is on the inside
 */
mesh_t round_thing(const double angle, const bool inside_out) {
    constexpr uint32_t RINGS = 32, PARTS = 64;
    mesh_t mesh;
    const double side = inside_out ? -1.0 : 1.0;
    for (uint32_t ring = 0; ring <= RINGS; ++ring) {
        for (uint32_t part = 0; part <= PARTS; ++part) {
            const double down = angle * ring / RINGS, around = 2.0 * PI * (part % PARTS) / PARTS;
            const vec3d_t p = {std::sin(down) * std::cos(around), std::cos(down), std::sin(down) * std::sin(around)};
            mesh.positions.push_back(to_float(p));
            mesh.normals.push_back(to_float(p * side));
        }
    }
    const auto add = [&](const uint32_t a, const uint32_t b, const uint32_t c) {
        const vec3d_t p = to_double(mesh.positions[a]), n = cross(to_double(mesh.positions[b]) - p, to_double(mesh.positions[c]) - p);
        if (dot(n, n) < 1e-12) return; // at a pole
        for (const uint32_t i : {a, inside_out ? c : b, inside_out ? b : c}) mesh.indexes.push_back(i);
        mesh.face_normals.push_back(to_float(unit(n) * side));
    };
    for (uint32_t ring = 0; ring < RINGS; ++ring) {
        for (uint32_t part = 0; part < PARTS; ++part) {
            const uint32_t i = ring * (PARTS + 1) + part, below = i + PARTS + 1;
            add(i, i + 1, below + 1);
            add(i, below + 1, below);
        }
    }
    mesh.colors.assign(mesh.positions.size(), {1.0f, 1.0f, 1.0f});
    mesh.face_colors.assign(mesh.face_normals.size(), {1.0f, 1.0f, 1.0f});
    return mesh;
}

/**
 * @brief a sphere has no shadows on its lit side, up to where the light just touches it, and a bowl that the light shines into has
 *        none at all. seen from the front of their triangles, and turned inside out from the back
 */
void test_round_surfaces() {
    renderer_t renderer(2);
    const mat4f_t identity = mat4f_identity();
    for (const bool bowl : {false, true}) {
        for (const bool inside_out : {false, true}) {
            const mesh_t mesh = round_thing(bowl ? 0.8 : PI, inside_out);
            for (const uint32_t size : {128u, 1024u}) {
                for (const double disc : {0.0, 0.1}) {
                    render_settings_t settings;
                    settings.environment_brightness = 0.0f;
                    settings.lighting.ambient = {0.1f, 0.1f, 0.1f};
                    settings.lighting.lights[0].follow_camera = false;
                    settings.lighting.lights[0].disc = static_cast<float>(disc);
                    settings.lighting.lights[0].diffuse = {0.9f, 0.9f, 0.9f};
                    settings.lighting.lights[0].specular = {0.0f, 0.0f, 0.0f};
                    // from the side onto the sphere, and from below into the bowl
                    settings.lighting.lights[0].direction = to_float(unit(bowl ? vec3d_t{0.3, -1.0, 0.2} : vec3d_t{-0.8, 0.5, 0.2}));
                    camera_t camera;
                    camera.distance = bowl ? 2.2f : 3.2f;
                    camera.yaw = 0.4f;
                    camera.pitch = bowl ? -1.1f : 0.3f;
                    camera.target = {0.0f, bowl ? 0.8f : 0.0f, 0.0f};
                    shadow_map_t map;
                    CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.1f, size), "round surfaces: aim failed");
                    renderer.render_shadow_map(&map, &mesh, &identity);
                    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_PBR}) {
                        settings.shade = shade;
                        settings.shadows = nullptr;
                        const std::vector<uint32_t> plain = draw(renderer, mesh, identity, camera, settings);
                        settings.shadows = &map;
                        const std::vector<uint32_t> shadowed = draw(renderer, mesh, identity, camera, settings);
                        int count = 0, darker = 0, worst = 0;
                        for (size_t i = 0; i < plain.size(); ++i) {
                            const int off = color_difference(plain[i], shadowed[i]);
                            count += plain[i] != BLACK;
                            darker += off > 0;
                            worst = std::max(worst, off);
                        }
                        CHECK(count > 2000 && worst <= 1, "round surfaces: a %s%s shadows itself at %d of %d pixels (shading %d, %u texels, light of %g), the worst is %d darker",
                              bowl ? "bowl" : "sphere", inside_out ? " that is turned inside out" : "", darker, count, shade, size, disc, worst);
                    }
                }
            }
        }
    }
}

} // namespace

void run_shadow_filter_tests() {
    test_against_reference();
    test_straight_edges();
    test_small_things();
    test_missing_light();
    test_closed_things();
    test_gaps();
    test_reach();
    test_lanes();
    test_broken_places();
    test_odd_lights();
    test_tables();
    test_copies();
    test_cells();
    test_planes();
    test_deepest_places();
    test_rising_surfaces();
    test_quick_answers();
    test_drawing_numbers();
    test_table_threads();
    test_pictures();
    test_ground();
    test_drawings_of_renderers();
    test_picture_threads();
    test_flat_surfaces();
    test_round_surfaces();
}
