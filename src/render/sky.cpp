/**
 * @file
 * @brief computes the sky: light that the air scatters once on its way to the eye, plus what it scatters more often
 */

#include "sky.hpp"
#include "panorama.hpp"
#include "thread_pool.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace openrast {

namespace {

constexpr float PI = 3.14159265358979f;

// all lengths are in kilometers
constexpr float EARTH_RADIUS = 6360.0f;
constexpr float AIR_TOP = 80.0f;      // what is above scatters next to nothing
constexpr float EYE_HEIGHT = 0.2f;    // as if on a hill: the ground fades into the haze before the horizon
constexpr float AIR_SCALE = 8.0f;     // the air gets thinner by a factor of e every 8 km, haze every 1.2 km
constexpr float HAZE_SCALE = 1.2f;
constexpr float OZONE_HEIGHT = 25.0f; // ozone is in a layer around this height, thinning out within 15 km
constexpr float OZONE_WIDTH = 15.0f;
// how much of red, green and blue light gets lost per km, at sea level and in the middle of the ozone layer
constexpr vec3f_t AIR_SCATTERING = {5.802e-3f, 13.558e-3f, 33.1e-3f};
constexpr vec3f_t OZONE_ABSORPTION = {0.650e-3f, 1.881e-3f, 0.085e-3f};
constexpr float HAZE_SCATTERING = 80.0e-3f;               // on a clear day. haze scatters all colors alike
constexpr float HAZE_EXTINCTION = HAZE_SCATTERING / 0.9f; // and absorbs a bit
constexpr float HAZE_FORWARD = 0.78f; // how much further ahead than sideways (g of Henyey and Greenstein)
// haze turns most light only a little. this share of it passes: it counts as not scattered at all where only the way it goes
// on matters, the rest is less forward then (delta scaling: Joseph, Wiscombe and Weinman, "The Delta-Eddington Approximation
// for Radiative Flux Transfer"). close to level a small turn already leads into the ground or out of the haze, so less of it
// passes: up to these sines of the angle, found by comparing with light that was followed on random ways through the same air
constexpr float HAZE_PASSING = HAZE_FORWARD * HAZE_FORWARD;
constexpr float HAZE_REST_FORWARD = HAZE_FORWARD / (1.0f + HAZE_FORWARD);
constexpr float VIEW_PASSES = 0.1f, SUN_PASSES = 1.0f / 3.0f;

// the way to the eye gets cut into this many pieces, a short one into fewer
constexpr int STEPS = 32, SHORT_STEPS = 8;
constexpr float SHORT_WAY = 10.0f;

// directions all around are this many radians apart, like the seeds of a sunflower
constexpr float GOLDEN_ANGLE = 2.39996323f;

vec3f_t scaled(const vec3f_t v, const float s) { return {v.x * s, v.y * s, v.z * s}; }

/**
 * @return a * b + c
 */
vec3f_t multiply_add(const vec3f_t a, const float b, const vec3f_t c) { return {a.x * b + c.x, a.y * b + c.y, a.z * b + c.z}; }

/**
 * @brief how much light is left when it had to get through this much
 */
vec3f_t remaining(const vec3f_t depth) { return {std::exp(-depth.x), std::exp(-depth.y), std::exp(-depth.z)}; }

/**
 * @brief how many times more air there is on a way out at an angle than straight up, on a globe (the Chapman function in the
 *        approximation of Smith and Smith)
 * @param radius from the middle of the globe, in units of the height in which the air gets thinner by a factor of e
 * @param cosine of the angle to straight up, 0 to 1
 */
float air_mass(const float radius, const float cosine) {
    const float y = std::sqrt(radius * 0.5f) * cosine;
    const float share = y < 8.0f ? (1.0606963f + 0.55643831f * y) / (1.0619896f + (1.7245609f + y) * y) : 0.56498823f / (0.06651874f + y);
    return std::sqrt(radius * PI * 0.5f) * share;
}

/**
 * @brief air_mass() for angles below level too, times how thin the air is at the start
 * @param sine of the angle to straight up, the way must not hit the ground
 */
float way_out(const float height, const float cosine, const float sine, const float scale) {
    const float radius = EARTH_RADIUS + height;
    const float here = std::exp(-height / scale) * air_mass(radius / scale, std::fabs(cosine));
    if (cosine >= 0.0f) return here;
    // it goes down first: twice the way out from its lowest point, without the part behind the start
    const float lowest = radius * sine;
    return 2.0f * std::exp((EARTH_RADIUS - lowest) / scale) * air_mass(lowest / scale, 0.0f) - here;
}

/**
 * @brief how many km of ozone as thick as in the middle of its layer are on a way out
 * @param height, cosine, sine like for way_out()
 */
float ozone_way(const float height, const float cosine, const float sine) {
    // 8 thin layers. the way crosses all that are above its lowest point at the same angle on both sides of that
    constexpr float THICKNESS = 2.0f * OZONE_WIDTH / 8.0f;
    const __m256 middle = _mm256_add_ps(_mm256_set1_ps(OZONE_HEIGHT), _mm256_mul_ps(_mm256_setr_ps(-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f), _mm256_set1_ps(THICKNESS)));
    const __m256 ozone = _mm256_setr_ps(0.125f, 0.375f, 0.625f, 0.875f, 0.875f, 0.625f, 0.375f, 0.125f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const auto above = [&](const float h) {
        const __m256 part = _mm256_fmadd_ps(_mm256_sub_ps(middle, _mm256_set1_ps(h)), _mm256_set1_ps(1.0f / THICKNESS), _mm256_set1_ps(0.5f));
        return _mm256_min_ps(_mm256_max_ps(part, _mm256_setzero_ps()), one);
    };
    const float lowest = (EARTH_RADIUS + height) * sine;
    __m256 crossed = above(height);
    if (cosine < 0.0f) crossed = _mm256_fmsub_ps(_mm256_set1_ps(2.0f), above(lowest - EARTH_RADIUS), crossed);

    // 1 / cosine of the angle in every layer. at its lowest point the way is level, but the layers are bent
    const __m256 radius = _mm256_add_ps(middle, _mm256_set1_ps(EARTH_RADIUS));
    const __m256 up = _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(radius, _mm256_set1_ps(lowest)), _mm256_add_ps(radius, _mm256_set1_ps(lowest))),
                                    _mm256_set1_ps(EARTH_RADIUS * THICKNESS * 0.25f));
    const __m256 parts = _mm256_mul_ps(_mm256_mul_ps(crossed, ozone), _mm256_div_ps(radius, _mm256_sqrt_ps(up)));
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(parts), _mm256_extractf128_ps(parts, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return THICKNESS * _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

/**
 * @brief a value between those of a table
 */
struct between_t {
    size_t i;    // the entry before it
    float share; // how close it is to the one after that, from 0 to 1

    /**
     * @param x from 0 for the first of count entries to count - 1 for the last one, what is outside counts as those
     */
    static between_t of(const float x, const int count) {
        const float inside = std::clamp(x, 0.0f, static_cast<float>(count - 1));
        const size_t i = std::min(static_cast<size_t>(inside), static_cast<size_t>(count - 2));
        return {i, inside - static_cast<float>(i)};
    }
};

/**
 * @brief light that was scattered before, by air, haze or the ground. it comes from everywhere, as if it was the same from all
 *        directions and everywhere at the same height
 */
struct scattered_t {
    static constexpr int HEIGHTS = 16;
    std::array<vec3f_t, HEIGHTS> light; // at height AIR_TOP * (i / 15)^2

    static between_t find(const float height) { return between_t::of(std::sqrt(height / AIR_TOP) * (HEIGHTS - 1), HEIGHTS); }

    vec3f_t at(const float height) const {
        const between_t h = find(height);
        return multiply_add(light[h.i], 1.0f - h.share, scaled(light[h.i + 1], h.share));
    }
};

struct air_t {
    float haze; // times that of a clear day
    float sun_passing; // HAZE_PASSING, or less with a low sun
    scattered_t scattered;
};

/**
 * @brief the share of light that air scatters per solid angle in a direction (Rayleigh)
 * @param ahead cosine of the angle between that and where the light goes
 */
float air_phase(const float ahead) { return 3.0f / (16.0f * PI) * (1.0f + ahead * ahead); }

/**
 * @brief the same for haze (Henyey and Greenstein)
 * @param g how much further ahead than sideways it scatters
 */
float haze_phase(const float g, const float ahead) {
    const float t = 1.0f + g * g - 2.0f * g * ahead;
    return (1.0f - g * g) / (4.0f * PI) / (t * std::sqrt(t));
}

/**
 * @brief how much light of the sun gets to a place
 * @param cosine of the angle between straight up there and the sun
 * @param passing how much of what haze scatters counts as still there
 * @param haze_way when not null, how many km of haze as thick as at the ground are on the way
 */
vec3f_t sunlight(const air_t &air, const float height, const float cosine, const float passing, float *haze_way = nullptr) {
    if (haze_way) *haze_way = 0.0f;
    const float sine = std::sqrt(std::max(1.0f - cosine * cosine, 0.0f));
    const float radius = EARTH_RADIUS + height;
    // the earth is in the way
    if (cosine < 0.0f && radius * sine < EARTH_RADIUS) return {0.0f, 0.0f, 0.0f};
    const float through_air = AIR_SCALE * way_out(height, cosine, sine, AIR_SCALE);
    const float haze = HAZE_SCALE * way_out(height, cosine, sine, HAZE_SCALE) * air.haze;
    const float through_haze = haze * (HAZE_EXTINCTION - passing * HAZE_SCATTERING);
    if (haze_way) *haze_way = haze;
    const vec3f_t others = multiply_add(OZONE_ABSORPTION, ozone_way(height, cosine, sine), {through_haze, through_haze, through_haze});
    return remaining(multiply_add(AIR_SCATTERING, through_air, others));
}

/**
 * @brief a piece of the way to the eye
 */
struct step_t {
    float distance, height;
    float haze_way;          // to the eye, see sunlight()
    vec3f_t by_air, by_haze; // how much of the light that gets there is scattered and arrives at the eye
};

struct way_t {
    float start; // height of the eye
    float up;    // sine of the angle to level
    float length;
    float passing; // HAZE_PASSING, or less close to level
    bool hits_ground;
    vec3f_t left; // how much light from its end arrives at the eye
    size_t count;
    std::array<step_t, STEPS> steps; // the first count ones

    const step_t *begin() const { return steps.data(); }
    const step_t *end() const { return steps.data() + count; }
};

/**
 * @brief goes through the air until the ground or space, in steps that grow
 * @param start height above the ground
 * @param up sine of the angle to level
 */
way_t go(const air_t &air, const float start, const float up) {
    const float radius = EARTH_RADIUS + start;
    // where the way crosses a sphere around the middle of the earth: root is the squared half of what is inside
    const auto root = [&](const float sphere) { return sphere * sphere - radius * radius * (1.0f - up * up); };
    way_t way;
    way.start = start;
    way.up = up;
    way.hits_ground = up < 0.0f && root(EARTH_RADIUS) > 0.0f;
    way.length = way.hits_ground ? -radius * up - std::sqrt(root(EARTH_RADIUS)) : -radius * up + std::sqrt(root(EARTH_RADIUS + AIR_TOP));

    way.passing = HAZE_PASSING * std::min(std::fabs(up) / VIEW_PASSES, 1.0f);
    way.count = way.length < SHORT_WAY ? SHORT_STEPS : STEPS;

    way.left = {1.0f, 1.0f, 1.0f};
    float before = 0.0f, haze_way = 0.0f;
    for (size_t i = 0; i < way.count; ++i) {
        const float t = static_cast<float>(i + 1) / static_cast<float>(way.count);
        const float after = way.length * t * t, size = after - before;
        step_t &step = way.steps[i];
        step.distance = 0.5f * (before + after);
        step.height = std::max(std::sqrt(radius * radius + step.distance * (step.distance + 2.0f * radius * up)) - EARTH_RADIUS, 0.0f);
        const float dust = std::exp(-step.height / HAZE_SCALE) * air.haze;
        const float gray = (HAZE_EXTINCTION - way.passing * HAZE_SCATTERING) * dust;
        const float ozone = std::max(1.0f - std::fabs(step.height - OZONE_HEIGHT) / OZONE_WIDTH, 0.0f);
        step.haze_way = haze_way + 0.5f * dust * size;
        haze_way += dust * size;
        const vec3f_t scattering = scaled(AIR_SCATTERING, std::exp(-step.height / AIR_SCALE));
        const vec3f_t lost = multiply_add(OZONE_ABSORPTION, ozone, {scattering.x + gray, scattering.y + gray, scattering.z + gray});

        // the light from the far end of a step has to get through all of it, that from the near end through nothing
        const vec3f_t through = remaining(scaled(lost, size));
        const auto arrives = [size](const float left, const float c, const float l) { return left * (l * size > 1e-4f ? (1.0f - c) / l : size); };
        const vec3f_t all = {arrives(way.left.x, through.x, lost.x), arrives(way.left.y, through.y, lost.y), arrives(way.left.z, through.z, lost.z)};
        step.by_air = vec3f_mul(scattering, all);
        step.by_haze = scaled(all, HAZE_SCATTERING * dust);
        way.left = vec3f_mul(way.left, through);
        before = after;
    }
    return way;
}

/**
 * @brief the earth is round: sine of the height of the sun at a place on the way
 * @param to_sun_up the same at its start
 * @param ahead cosine of the angle between the way and the sun
 */
float sun_height_on(const way_t &way, const step_t &step, const float to_sun_up, const float ahead) {
    return std::clamp(((EARTH_RADIUS + way.start) * to_sun_up + step.distance * ahead) / (EARTH_RADIUS + step.height), -1.0f, 1.0f);
}

/**
 * @brief how much of the light from all around a step sends to the eye
 */
vec3f_t from_all_around(const way_t &way, const step_t &step) { return multiply_add(step.by_haze, 1.0f - way.passing, step.by_air); }

/**
 * @brief fills air->scattered: how much light gets from every height, and from the ground, to every other one is a matrix. the
 *        light that is there is what the sun brings plus what gets there from all the others
 */
void fill_scattered(air_t *air, const float to_sun_up, const vec3f_t ground) {
    constexpr int DIRECTIONS = 64, HEIGHTS = scattered_t::HEIGHTS, GROUND = HEIGHTS;
    const float to_sun_level = std::sqrt(std::max(1.0f - to_sun_up * to_sun_up, 0.0f));
    std::array<std::array<vec3f_t, HEIGHTS + 1>, HEIGHTS + 1> arrives{};
    std::array<vec3f_t, HEIGHTS + 1> from_sun{};
    parallel_for(HEIGHTS + 1, 0, [&](const size_t k) {
        const float x = static_cast<float>(k) / (HEIGHTS - 1);
        const float height = k == GROUND ? 0.0f : std::clamp(x * x * AIR_TOP, 0.001f, AIR_TOP * 0.999f);
        for (int i = 0; i < DIRECTIONS; ++i) {
            // all around, or for the ground above it, more of them the more they count for a level surface
            const float t = (static_cast<float>(i) + 0.5f) / DIRECTIONS;
            const float up = k == GROUND ? std::sqrt(t) : 1.0f - 2.0f * t;
            const float ahead = up * to_sun_up + std::sqrt(1.0f - up * up) * to_sun_level * std::cos(GOLDEN_ANGLE * static_cast<float>(i));
            const float by_air = air_phase(ahead), by_haze = haze_phase(HAZE_REST_FORWARD, ahead) * (1.0f - air->sun_passing);
            const way_t way = go(*air, height, up);
            for (const step_t &step : way) {
                const vec3f_t sun = sunlight(*air, step.height, sun_height_on(way, step, to_sun_up, ahead), air->sun_passing);
                from_sun[k] = vec3f_add(from_sun[k], vec3f_mul(sun, multiply_add(step.by_air, by_air, scaled(step.by_haze, by_haze))));
                const vec3f_t part = from_all_around(way, step);
                const between_t h = scattered_t::find(step.height);
                arrives[k][h.i] = multiply_add(part, 1.0f - h.share, arrives[k][h.i]);
                arrives[k][h.i + 1] = multiply_add(part, h.share, arrives[k][h.i + 1]);
            }
            if (way.hits_ground) arrives[k][GROUND] = vec3f_add(arrives[k][GROUND], way.left);
        }
        vec3f_t share = {1.0f / DIRECTIONS, 1.0f / DIRECTIONS, 1.0f / DIRECTIONS};
        if (k == GROUND) {
            from_sun[k] = multiply_add(sunlight(*air, 0.0f, to_sun_up, air->sun_passing), std::max(to_sun_up, 0.0f) * DIRECTIONS / PI, from_sun[k]);
            share = vec3f_mul(share, ground);
        }
        from_sun[k] = vec3f_mul(from_sun[k], share);
        for (vec3f_t &a : arrives[k]) a = vec3f_mul(a, share);
    });

    // scattered once more, and again and again, until next to nothing is left of it
    std::array<vec3f_t, HEIGHTS + 1> light = from_sun;
    for (int round = 0; round < 60; ++round) {
        for (size_t k = 0; k < light.size(); ++k) {
            vec3f_t sum = from_sun[k];
            for (size_t from = 0; from < light.size(); ++from) sum = vec3f_add(sum, vec3f_mul(arrives[k][from], light[from]));
            light[k] = sum;
        }
    }
    std::copy_n(light.begin(), HEIGHTS, air->scattered.light.begin());
}

/**
 * @brief the light from one height above the horizon, all around
 */
struct ring_t {
    static constexpr int NODES = 33;
    // in even steps from the side of the sun to the other one: the light of the sun that air and haze scatter once, without
    // the share that goes in this direction. that of the haze is glow as far as it was scattered only a little, some of it
    // more than once
    std::array<vec3f_t, NODES> by_air, glow, by_haze;
    vec3f_t more; // what gets scattered more often, all around the same
    way_t way;
};

ring_t make_ring(const air_t &air, const float up, const float to_sun_up) {
    ring_t ring;
    ring.way = go(air, EYE_HEIGHT, up);
    ring.more = {0.0f, 0.0f, 0.0f};
    for (const step_t &step : ring.way) ring.more = vec3f_add(ring.more, vec3f_mul(from_all_around(ring.way, step), air.scattered.at(step.height)));

    const float level = std::sqrt(std::max((1.0f - up * up) * (1.0f - to_sun_up * to_sun_up), 0.0f));
    for (size_t i = 0; i < ring.by_air.size(); ++i) {
        const float ahead = up * to_sun_up + level * std::cos(PI * static_cast<float>(i) / (ring_t::NODES - 1));
        ring.by_air[i] = ring.glow[i] = ring.by_haze[i] = {0.0f, 0.0f, 0.0f};
        for (const step_t &step : ring.way) {
            float haze_way;
            const vec3f_t sun = sunlight(air, step.height, sun_height_on(ring.way, step, to_sun_up, ahead), air.sun_passing, &haze_way);
            ring.by_air[i] = vec3f_add(ring.by_air[i], vec3f_mul(step.by_air, sun));

            // sun has the light in it that passed the haze after it was scattered a little: on average passed times, in
            // truth 0, 1, 2, ... times (Poisson). what was scattered here only is exactly as wide as the glow, what passed
            // before or after that about as wide, and what was scattered further to the side the broad rest
            const float passed = (haze_way * air.sun_passing + step.haze_way * ring.way.passing) * HAZE_SCATTERING;
            const float never = std::exp(-passed), glows = passed > 1e-3f ? (1.0f - never) / passed : 1.0f - 0.5f * passed;
            const vec3f_t light = vec3f_mul(step.by_haze, sun);
            ring.glow[i] = multiply_add(light, (1.0f - HAZE_PASSING) * never + HAZE_PASSING * glows, ring.glow[i]);
            ring.by_haze[i] = multiply_add(light, (1.0f - HAZE_PASSING) * (1.0f - never), ring.by_haze[i]);
        }
    }
    return ring;
}

/**
 * @param side the angle to the side of the sun, from 0 to pi
 * @param ahead cosine of the angle to the sun
 */
vec3f_t ring_light(const ring_t &ring, const float side, const float ahead) {
    const float by_air = air_phase(ahead), glow = haze_phase(HAZE_FORWARD, ahead), by_haze = haze_phase(HAZE_REST_FORWARD, ahead);

    const between_t x = between_t::of(side / PI * (ring_t::NODES - 1), ring_t::NODES);
    const auto node = [&](const size_t k) { return multiply_add(ring.by_air[k], by_air, multiply_add(ring.glow[k], glow, scaled(ring.by_haze[k], by_haze))); };
    return multiply_add(node(x.i), 1.0f - x.share, multiply_add(node(x.i + 1), x.share, ring.more));
}

float luminance(const vec3f_t c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

} // namespace

sky_t sky_build(const vec3f_t to_sun, const float haze, const vec3f_t ground_color, const uint32_t width) {
    const float length_squared = vec3f_dot(to_sun, to_sun);
    const vec3f_t s = length_squared > 0.0f && std::isfinite(length_squared) ? vec3f_normalize(to_sun) : vec3f_t{0.0f, 1.0f, 0.0f};
    const float to_sun_level = std::sqrt(s.x * s.x + s.z * s.z);
    // max(nan, 0) is nan, but max(0, nan) is 0
    const auto color = [](const float c) { return std::min(std::max(0.0f, c), 1.0f); };
    const vec3f_t ground = {color(ground_color.x), color(ground_color.y), color(ground_color.z)};
    air_t air;
    air.haze = haze > 0.0f ? std::min(haze, 100.0f) : 0.0f;
    air.sun_passing = HAZE_PASSING * std::clamp(s.y / SUN_PASSES, 0.0f, 1.0f);
    fill_scattered(&air, s.y, ground);

    // a small panorama first, for the light on level ground and on a surface that faces the sun. that of the sun is 1 above
    // the air
    constexpr int ROWS = 64, SIDES = ring_t::NODES - 1;
    struct row_t {
        vec3f_t on_level, on_facing;
        vec3f_t ground; // how much of the light from the ground arrives at the surface that faces the sun
    };
    std::array<row_t, ROWS> rows{};
    parallel_for(ROWS, 0, [&](const size_t i) {
        const float down = PI * (static_cast<float>(i) + 0.5f) / ROWS, up = std::cos(down), level = std::sin(down);
        const float part = level * (PI / ROWS) * (2.0f * PI / SIDES); // the solid angle of a side, there is one on the left too
        const ring_t ring = make_ring(air, up, s.y);
        row_t &row = rows[i];
        for (int k = 0; k < SIDES; ++k) {
            const float side = PI * (static_cast<float>(k) + 0.5f) / SIDES, ahead = up * s.y + level * to_sun_level * std::cos(side);
            const vec3f_t light = scaled(ring_light(ring, side, ahead), part);
            row.on_level = multiply_add(light, std::max(up, 0.0f), row.on_level);
            row.on_facing = multiply_add(light, std::max(ahead, 0.0f), row.on_facing);
            if (ring.way.hits_ground) row.ground = multiply_add(ring.way.left, part * std::max(ahead, 0.0f), row.ground);
        }
    });
    row_t all{};
    for (const row_t &row : rows) all = {vec3f_add(all.on_level, row.on_level), vec3f_add(all.on_facing, row.on_facing), vec3f_add(all.ground, row.ground)};
    const vec3f_t sun = sunlight(air, EYE_HEIGHT, s.y, 0.0f);
    const float slant = std::max(s.y, 0.0f);
    const vec3f_t on_ground = multiply_add(sun, slant, all.on_level);
    const vec3f_t ground_light = scaled(vec3f_mul(ground, on_ground), 1.0f / PI);

    // a white surface that faces the sun gets as bright as 1, but level ground not brighter than 0.3 from the sky when there
    // is no sun. the darker the night, the less it gets brightened
    const float facing = luminance(vec3f_add(sun, vec3f_add(all.on_facing, vec3f_mul(all.ground, ground_light))));
    const float brightness = PI / (std::max(facing, luminance(all.on_level) / 0.3f) + 3e-4f);

    sky_t out;
    out.sun.direction = s;
    out.sun.diffuse = s.y > 0.0f ? scaled(sun, brightness / PI) : vec3f_t{0.0f, 0.0f, 0.0f};
    out.sun.specular = out.sun.diffuse;
    out.sun.follow_camera = false;
    out.sun.disc = SUN_DISC;

    hdr_image_t &panorama = out.panorama;
    panorama.width = std::clamp(width, 2u, IMAGE_MAX_SIDE);
    panorama.height = panorama.width / 2;
    panorama.pixels.resize(static_cast<size_t>(panorama.width) * panorama.height);
    // a column of the picture is this much further around than the sun
    const float sun_turn = to_sun_level > 0.0f ? std::atan2(s.x, -s.z) : 0.0f;
    std::vector<float> sides(panorama.width), cosines(panorama.width);
    for (uint32_t x = 0; x < panorama.width; ++x) {
        const float turn = ((static_cast<float>(x) + 0.5f) / static_cast<float>(panorama.width) - 0.5f) * 2.0f * PI;
        cosines[x] = std::cos(turn - sun_turn);
        sides[x] = std::acos(std::clamp(cosines[x], -1.0f, 1.0f));
    }
    parallel_for(panorama.height, 0, [&](const size_t row) {
        const float down = (static_cast<float>(row) + 0.5f) / static_cast<float>(panorama.height) * PI;
        const float up = std::cos(down), level = std::sin(down);
        const ring_t ring = make_ring(air, up, s.y);
        const vec3f_t below = ring.way.hits_ground ? vec3f_mul(ground_light, ring.way.left) : vec3f_t{0.0f, 0.0f, 0.0f};
        for (uint32_t x = 0; x < panorama.width; ++x) {
            const vec3f_t light = vec3f_add(ring_light(ring, sides[x], up * s.y + level * to_sun_level * cosines[x]), below);
            panorama.pixels[row * panorama.width + x] = rgbe_pack(scaled(light, brightness));
        }
    });
    return out;
}

} // namespace openrast
