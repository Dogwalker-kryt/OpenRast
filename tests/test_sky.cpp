/**
 * Tests for the computed sky: its light against that of random light paths through the same air, the light of the sun
 * against small steps, that sky, sun and ground belong together, that it turns with the sun, dusk and night, and input that
 * makes no sense.
 */

#include "../src/render/environment.hpp"
#include "../src/render/environment_sample.hpp"
#include "../src/render/sky.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

namespace {

vec3d_t direction(const double height_degrees, const double side_degrees) {
    const double up = height_degrees * PI / 180.0, side = side_degrees * PI / 180.0;
    return {std::cos(up) * std::sin(side), std::sin(up), -std::cos(up) * std::cos(side)};
}

vec3d_t pixel(const hdr_image_t &panorama, const uint32_t x, const uint32_t y) {
    const uint32_t p = panorama.pixels[static_cast<size_t>(y) * panorama.width + x];
    const double scale = (p & 0xFF) == 0 ? 0.0 : std::ldexp(1.0, static_cast<int>(p & 0xFF) - 136);
    return vec3d_t{static_cast<double>(p >> 24), static_cast<double>((p >> 16) & 0xFF), static_cast<double>((p >> 8) & 0xFF)} * scale;
}

/**
 * @brief the pixel a direction is in
 */
vec3d_t light_from(const hdr_image_t &panorama, const double height_degrees, const double side_degrees) {
    const double column = (0.5 + side_degrees / 360.0) * panorama.width, row = (0.5 - height_degrees / 180.0) * panorama.height;
    return pixel(panorama, static_cast<uint32_t>(column) % panorama.width, std::min(static_cast<uint32_t>(row), panorama.height - 1));
}

double luminance(const vec3d_t c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

/**
 * @brief how much of its light is left when the sun gets to somebody 200 m above the sea, in small steps through the air
 */
vec3d_t sunlight(const double height_degrees, const double haze) {
    constexpr double EARTH = 6360.0, EYE = 0.2;
    const double up = std::sin(height_degrees * PI / 180.0), start = EARTH + EYE;
    // until it is 100 km high, shorter steps where the air is thicker
    const double end = -start * up + std::sqrt(start * start * (up * up - 1.0) + (EARTH + 100.0) * (EARTH + 100.0));
    vec3d_t lost = {0.0, 0.0, 0.0};
    constexpr int STEPS = 20000;
    for (int i = 0; i < STEPS; ++i) {
        const double t = (i + 0.5) / STEPS, way = end * t * t, size = end * 2.0 * t / STEPS;
        const double height = std::sqrt(start * start + way * way + 2.0 * start * way * up) - EARTH;
        const double air = std::exp(-height / 8.0), dust = haze * 80e-3 / 0.9 * std::exp(-height / 1.2);
        const double ozone = std::max(1.0 - std::fabs(height - 25.0) / 15.0, 0.0);
        lost = lost + vec3d_t{5.802e-3 * air + 0.650e-3 * ozone + dust, 13.558e-3 * air + 1.881e-3 * ozone + dust, 33.1e-3 * air + 0.085e-3 * ozone + dust} * size;
    }
    return {std::exp(-lost.x), std::exp(-lost.y), std::exp(-lost.z)};
}

/**
 * @brief light of the sky in one direction, as part of what the sun would give without air
 */
struct reference_t {
    double height, side; // degrees, the side to that of the sun
    vec3d_t light;
};

// by following 400000 light paths per value backwards from the eye, which get scattered as often as it happens: less than
// 1 % off. nothing in common with sky_build() but the numbers that say what the air is like
constexpr reference_t HIGH_SUN[] = {
    {90, 0, {0.01219, 0.01835, 0.03445}},    {60, 0, {0.08496, 0.08643, 0.09746}},   {30, 0, {0.14369, 0.14394, 0.15702}},   {10, 0, {0.09255, 0.10770, 0.13585}},
    {3, 0, {0.12816, 0.13297, 0.13859}},     {-30, 0, {0.06435, 0.06095, 0.05929}},  {60, 90, {0.01146, 0.01834, 0.03601}},  {30, 90, {0.01451, 0.02457, 0.04933}},
    {10, 90, {0.03241, 0.04910, 0.08050}},   {3, 90, {0.05372, 0.06654, 0.08529}},   {-2, 90, {0.06222, 0.06229, 0.06745}},  {60, 180, {0.00760, 0.01381, 0.03009}},
    {30, 180, {0.01166, 0.02175, 0.04656}},  {10, 180, {0.03105, 0.05105, 0.08675}}, {3, 180, {0.05069, 0.06784, 0.09129}},  {-30, 180, {0.06385, 0.06064, 0.05931}},
};
constexpr reference_t NO_HAZE[] = {
    {90, 0, {0.00549, 0.01230, 0.02958}},    {60, 0, {0.00757, 0.01677, 0.03940}},   {30, 0, {0.01291, 0.02792, 0.06239}},   {10, 0, {0.02978, 0.05930, 0.10805}},
    {3, 0, {0.06232, 0.10058, 0.13008}},     {-30, 0, {0.06529, 0.06202, 0.06059}},  {30, 90, {0.00890, 0.01962, 0.04589}},  {10, 90, {0.02140, 0.04351, 0.08314}},
    {3, 90, {0.04678, 0.07719, 0.10470}},    {30, 180, {0.00862, 0.01910, 0.04485}}, {10, 180, {0.02537, 0.05099, 0.09506}}, {-2, 180, {0.06717, 0.06645, 0.07135}},
};
constexpr reference_t LOW_SUN[] = {
    {90, 0, {0.00289, 0.00367, 0.00657}},    {60, 0, {0.00517, 0.00571, 0.00899}},   {30, 0, {0.02724, 0.01915, 0.01883}},   {10, 0, {0.30265, 0.14497, 0.05386}},
    {3, 0, {0.62508, 0.25959, 0.06107}},     {-30, 0, {0.00472, 0.00344, 0.00366}},  {60, 90, {0.00329, 0.00424, 0.00743}},  {30, 90, {0.00556, 0.00698, 0.01126}},
    {10, 90, {0.01255, 0.01336, 0.01578}},   {3, 90, {0.01619, 0.01348, 0.01144}},   {-2, 90, {0.00640, 0.00515, 0.00571}},  {30, 180, {0.00719, 0.00958, 0.01509}},
    {10, 180, {0.01650, 0.01890, 0.02090}},  {3, 180, {0.01823, 0.01630, 0.01302}},  {-30, 180, {0.00376, 0.00305, 0.00358}},
};

template <size_t Count>
void test_against_light_paths(const double sun_height, const double haze, const reference_t (&references)[Count], const double average_limit) {
    const sky_t sky = sky_build(to_float(direction(sun_height, 0.0)), static_cast<float>(haze));
    // the sky is as bright as it suits a camera. the light of the sun tells how much brighter than in the table
    const vec3d_t sun = sunlight(sun_height, haze), given = to_double(sky.sun.diffuse);
    const double brightness = given.y / sun.y * PI;
    const double color_error = std::max(std::fabs(given.x * sun.y / (given.y * sun.x) - 1.0), std::fabs(given.z * sun.y / (given.y * sun.z) - 1.0));
    CHECK(color_error < 0.01, "sky: the color of the sun %.0f degrees high is %.1f %% off", sun_height, 100.0 * color_error);

    double sum = 0.0, worst = 0.0;
    const reference_t *at = references;
    for (const reference_t &r : references) {
        const vec3d_t got = light_from(sky.panorama, r.height, r.side) * (1.0 / brightness);
        const vec3d_t error = {got.x / r.light.x - 1.0, got.y / r.light.y - 1.0, got.z / r.light.z - 1.0};
        sum += (std::fabs(error.x) + std::fabs(error.y) + std::fabs(error.z)) / 3.0;
        const double biggest = difference(error, {0.0, 0.0, 0.0});
        if (biggest > worst) {
            worst = biggest;
            at = &r;
        }
    }
    const double average = sum / static_cast<double>(Count);
    CHECK(average < average_limit && worst < 0.16, "sky, sun %.0f degrees high, haze %.0f: %.1f %% off on average, %.1f %% at %.0f degrees, %.0f to the side", sun_height, haze,
          100.0 * average, 100.0 * worst, at->height, at->side);
}

/**
 * @brief the environment made from the panorama, the light of the sun and the ground in the picture are the same scene: a
 *        surface like the ground looks like the ground
 */
void test_belongs_together() {
    for (const double height : {60.0, 25.0, 6.0}) {
        const vec3f_t ground = {0.4f, 0.3f, 0.2f};
        const vec3d_t to_sun = direction(height, 70.0);
        const sky_t sky = sky_build(to_float(to_sun), 1.0f, ground);
        const environment_t environment = environment_from_panorama(sky.panorama);
        const auto from_all_around = [&environment](const vec3d_t n) {
            const vec3f_t f = to_float(n);
            return lane(environment_irradiance(environment, _mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z)), 0);
        };
        const vec3d_t sun = to_double(sky.sun.diffuse), level = from_all_around({0.0, 1.0, 0.0}) + sun * to_sun.y;
        const vec3d_t looks = level * to_double(ground), picture = light_from(sky.panorama, -89.0, 0.0);
        const vec3d_t off = {picture.x / looks.x - 1.0, picture.y / looks.y - 1.0, picture.z / looks.z - 1.0};
        // 200 m of air are in between
        CHECK(difference(off, {0.0, 0.0, 0.0}) < 0.05, "sky, sun %.0f degrees high: the ground is %.3f %.3f %.3f brighter than a surface like it", height, off.x, off.y, off.z);
        const double white = luminance(from_all_around(to_sun) + sun);
        CHECK(white > 0.97 && white < 1.03, "sky, sun %.0f degrees high: a white surface that faces it is %.3f bright", height, white);
        CHECK(!sky.sun.follow_camera && sky.sun.disc > 0.0f && difference(to_double(sky.sun.direction), to_sun) < 1e-6, "sky: the sun isn't where it should be");
    }
}

/**
 * @brief both sides of the sun look the same, and it turns with the sun
 */
void test_symmetry() {
    constexpr uint32_t W = 256;
    const vec3f_t ground = {0.2f, 0.3f, 0.1f};
    const sky_t ahead = sky_build(to_float(direction(20.0, 0.0) * 5.0), 1.0f, ground, W);
    CHECK(ahead.panorama.width == W && ahead.panorama.height == W / 2 && ahead.panorama.pixels.size() == size_t{W} * W / 2, "sky: %ux%u pixels", ahead.panorama.width,
          ahead.panorama.height);
    const auto worst_against = [&ahead](const sky_t &other, const auto &column) {
        double worst = 0.0;
        for (uint32_t y = 0; y < W / 2; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const vec3d_t a = pixel(ahead.panorama, x, y);
                worst = std::max(worst, difference(a, pixel(other.panorama, column(x), y)) / std::max({a.x, a.y, a.z}));
            }
        }
        return worst;
    };
    const double sides = worst_against(ahead, [](const uint32_t x) { return W - 1 - x; });
    const double turned = worst_against(sky_build(to_float(direction(20.0, 90.0)), 1.0f, ground, W), [](const uint32_t x) { return (x + W / 4) % W; });
    // the mantissas have 8 bits
    CHECK(sides < 0.009 && turned < 0.009, "sky: left and right of the sun differ by %.4f, turned by 90 degrees by %.4f", sides, turned);
    CHECK(sky_build(to_float(direction(20.0, 0.0) * 5.0), 1.0f, ground, W).panorama.pixels == ahead.panorama.pixels, "sky: it isn't the same twice");
}

/**
 * @brief blue at noon, red when the sun goes down, darker and darker after that
 */
void test_times_of_day() {
    const sky_t noon = sky_build(to_float(direction(60.0, 0.0))), evening = sky_build(to_float(direction(1.5, 0.0)));
    const vec3d_t blue = light_from(noon.panorama, 60.0, 180.0), red = light_from(evening.panorama, 2.0, 5.0);
    CHECK(blue.z > 2.0 * blue.x && blue.z > blue.y && blue.y > blue.x, "sky: at noon it is %.3f %.3f %.3f", blue.x, blue.y, blue.z);
    CHECK(red.x > 4.0 * red.z && red.x > red.y && red.y > red.z, "sky: in the evening it is %.3f %.3f %.3f", red.x, red.y, red.z);
    CHECK(evening.sun.diffuse.x > 5.0f * evening.sun.diffuse.z, "sky: the evening sun is %.3f %.3f %.3f", static_cast<double>(evening.sun.diffuse.x),
          static_cast<double>(evening.sun.diffuse.y), static_cast<double>(evening.sun.diffuse.z));

    // more haze takes light from the sun, and gives some of it to the sky
    const sky_t dull = sky_build(to_float(direction(60.0, 0.0)), 8.0f);
    const double dull_sun = static_cast<double>(dull.sun.diffuse.y), dull_sky = light_from(dull.panorama, 45.0, 90.0).y;
    const double noon_sun = static_cast<double>(noon.sun.diffuse.y), noon_sky = light_from(noon.panorama, 45.0, 90.0).y;
    CHECK(dull_sun < 0.7 * noon_sun && dull_sky > 1.2 * noon_sky, "sky: in thick haze the sun has %.3f and the sky %.3f, on a clear day %.3f and %.3f", dull_sun, dull_sky, noon_sun, noon_sky);

    double before = 1e9;
    for (const double height : {-2.0, -6.0, -8.0, -10.0, -14.0, -30.0, -90.0}) {
        const sky_t sky = sky_build(to_float(direction(height, 0.0)), 1.0f, {0.3f, 0.3f, 0.3f}, 64);
        double sum = 0.0;
        for (uint32_t y = 0; y < sky.panorama.height; ++y) {
            for (uint32_t x = 0; x < sky.panorama.width; ++x) sum += luminance(pixel(sky.panorama, x, y));
        }
        sum /= static_cast<double>(sky.panorama.pixels.size());
        const vec3f_t sun = sky.sun.diffuse;
        CHECK(sun.x == 0.0f && sun.y == 0.0f && sun.z == 0.0f, "sky: the sun shines from %.0f degrees below the horizon", -height);
        CHECK(sum <= before && (height > -14.0 || sum < 0.001), "sky: with the sun %.0f degrees below the horizon it is %.6f bright, higher it was %.6f", -height, sum, before);
        before = sum;
    }
}

void test_bad_input() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const auto check = [](const sky_t &sky, const char *what, const uint32_t width) {
        const vec3f_t sun = sky.sun.diffuse;
        bool fine = sky.panorama.width == width && sky.panorama.height == width / 2 && sky.panorama.pixels.size() == static_cast<size_t>(width) * (width / 2);
        for (const float v : {sun.x, sun.y, sun.z}) fine = fine && v >= 0.0f && v < 10.0f;
        double brightest = 0.0;
        for (uint32_t y = 0; y < sky.panorama.height; ++y) {
            for (uint32_t x = 0; x < sky.panorama.width; ++x) brightest = std::max(brightest, luminance(pixel(sky.panorama, x, y)));
        }
        CHECK(fine && brightest > 0.01 && brightest < 1000.0, "sky: %s gives %ux%u pixels up to %.3f and a sun of %g %g %g", what, sky.panorama.width, sky.panorama.height, brightest,
              static_cast<double>(sun.x), static_cast<double>(sun.y), static_cast<double>(sun.z));
    };
    const vec3f_t up = {0.0f, 1.0f, 0.0f}, gray = {0.3f, 0.3f, 0.3f};
    check(sky_build(up, 1.0f, gray, 32), "a sun straight above", 32);
    check(sky_build({0.0f, 0.0f, 0.0f}, 1.0f, gray, 32), "no direction", 32);
    check(sky_build({nan, 1.0f, 0.0f}, 1.0f, gray, 32), "a direction that is nan", 32);
    check(sky_build({inf, 1.0f, 0.0f}, 1.0f, gray, 32), "an infinite direction", 32);
    for (const float haze : {nan, -1.0f, 1e9f, inf}) check(sky_build(up, haze, gray, 32), "a strange haze", 32);
    check(sky_build(up, 1.0f, {nan, -1.0f, 100.0f}, 32), "a ground of no color", 32);
    check(sky_build(up, 1.0f, {1.0f, 1.0f, 1.0f}, 32), "a white ground", 32);
    check(sky_build({1.0f, 0.0f, 0.0f}, 1.0f, gray, 32), "a sun on the horizon", 32);
    check(sky_build(up, 1.0f, gray, 0), "a width of 0", 2);
    check(sky_build(up, 1.0f, gray, 7), "an odd width", 7);
}

} // namespace

void run_sky_tests() {
    test_against_light_paths(45.0, 1.0, HIGH_SUN, 0.03);
    test_against_light_paths(45.0, 0.0, NO_HAZE, 0.015);
    test_against_light_paths(4.0, 1.0, LOW_SUN, 0.045);
    test_belongs_together();
    test_symmetry();
    test_times_of_day();
    test_bad_input();
}
