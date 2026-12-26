/**
 * Tests for what is behind the meshes: building, blurring and looking up panoramas, and renderer_t::render_background()
 * against pictures computed in double: where every pixel looks, the ground with the shadows on it, the discs of lights,
 * msaa, that the meshes stay in front of it, and that blocks of pixels look like every pixel computed for itself. Then the same
 * with a single color, renderer_t::render_plain_background().
 */

#include "../src/render/environment.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/panorama.hpp"
#include "../src/render/panorama_sample.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

constexpr float NOT_A_NUMBER = std::numeric_limits<float>::quiet_NaN();

/**
 * @brief light that changes quickly with the direction, so half a pixel makes a difference
 */
vec3d_t stripes(const vec3d_t d) {
    return {0.4 + 0.25 * std::sin(6.0 * d.x + 1.0), 0.4 + 0.25 * std::sin(6.0 * d.y + 2.0), 0.4 + 0.25 * std::sin(6.0 * d.z)};
}

const hdr_image_t &striped_panorama() {
    static const hdr_image_t panorama = panorama_build([](const vec3f_t d) { return to_float(stripes(to_double(d))); }, 2048);
    return panorama;
}

hdr_image_t constant_panorama(const vec3f_t color) {
    return panorama_build([color](vec3f_t) { return color; }, 8);
}

/**
 * @brief a horizontal square around the y axis, its front side up
 */
mesh_t make_square(const float size, const float y, const vec3f_t color) {
    mesh_t mesh;
    mesh.positions = {{-size, y, size}, {size, y, size}, {size, y, -size}, {-size, y, -size}};
    mesh.normals.assign(4, {0.0f, 1.0f, 0.0f});
    mesh.colors.assign(4, color);
    mesh.indexes = {0, 1, 2, 0, 2, 3};
    mesh.face_normals.assign(2, {0.0f, 1.0f, 0.0f});
    mesh.face_colors.assign(2, color);
    mesh.uniform_rgb = color;
    return mesh;
}

camera_t test_camera() {
    camera_t camera;
    camera.distance = 3.4f;
    camera.yaw = 0.8f;
    camera.pitch = 0.45f;
    camera.target = {0.1f, 0.2f, -0.1f};
    return camera;
}

render_settings_t dark_settings() {
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    settings.lighting.count = 0;
    return settings;
}

/**
 * @brief compares every pixel with the light it should show
 * @param expected the light for a pixel (x, y), a negative x leaves it out
 * @return the biggest difference of a channel, 256 when the depth isn't infinity
 */
int worst_pixel(const buffers_t &buf, const std::function<vec3d_t(uint32_t, uint32_t)> &expected) {
    int worst = 0;
    for (uint32_t y = 0; y < buf.fb->height; ++y) {
        for (uint32_t x = 0; x < buf.fb->width; ++x) {
            const size_t p = static_cast<size_t>(y) * buf.fb->width + x;
            const vec3d_t light = expected(x, y);
            if (light.x < 0.0) continue;
            if (buf.db->buffer[p] != INFINITY) return 256;
            worst = std::max(worst, color_difference(buf.fb->buffer[p], to_argb(compress_bright(light))));
        }
    }
    return worst;
}

// ---- panoramas ----

void test_angles() {
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> any(-1.0f, 1.0f);
    double worst = 0.0;
    const auto compare = [&worst](const float y, const float x) {
        const double got = static_cast<double>(_mm256_cvtss_f32(angle_of(_mm256_set1_ps(y), _mm256_set1_ps(x))));
        worst = std::max(worst, std::fabs(got - std::atan2(static_cast<double>(y), static_cast<double>(x))));
    };
    for (int i = 0; i < 100000; ++i) {
        const float x = any(rng), y = any(rng);
        compare(y, x);
        compare(y * 1e-6f, x);
        compare(y, x * 1e-6f);
        compare(y, y);
    }
    for (const float x : {-1.0f, 0.0f, 1.0f}) {
        for (const float y : {-1.0f, 0.0f, 1.0f}) compare(y, x);
    }
    CHECK(worst < 2e-5, "angle_of: up to %.7f off", worst);
}

void test_rgbe_pack() {
    std::mt19937 rng(22);
    std::uniform_real_distribution<float> exponent(-60.0f, 60.0f), share(0.0f, 1.0f);
    const auto unpack = [](const uint32_t p) -> vec3d_t {
        const double scale = (p & 0xFF) == 0 ? 0.0 : std::ldexp(1.0, static_cast<int>(p & 0xFF) - 136);
        return vec3d_t{static_cast<double>(p >> 24), static_cast<double>((p >> 16) & 0xFF), static_cast<double>((p >> 8) & 0xFF)} * scale;
    };
    double worst = 0.0;
    int not_the_same = 0;
    for (int i = 0; i < 20000; ++i) {
        const float biggest = std::exp2(exponent(rng));
        const vec3d_t c = to_double({biggest * share(rng), biggest, biggest * share(rng)});
        const uint32_t packed = rgbe_pack(to_float(c));
        not_the_same += difference(unpack(packed), to_double(rgbe_unpack(packed))) != 0.0;
        // the biggest channel has a mantissa from 128 to 255, half a step is at most 1/256 of it
        worst = std::max(worst, difference(unpack(packed), c) / static_cast<double>(biggest) * 256.0);
        not_the_same += rgbe_pack(to_float(unpack(packed))) != packed;
    }
    CHECK(worst <= 1.0 && not_the_same == 0, "rgbe_pack: up to %.3f of half a step off, %d colors change when they are packed again", worst, not_the_same);
    CHECK(rgbe_pack({1.0f, 0.5f, 0.0f}) == 0x80400081u, "rgbe_pack: 1 0.5 0 became %08x", rgbe_pack({1.0f, 0.5f, 0.0f}));
    // 0.9999 rounds up to the next power of 2
    CHECK(rgbe_pack({0.9999f, 0.0f, 0.0f}) == 0x80000081u, "rgbe_pack: 0.9999 became %08x", rgbe_pack({0.9999f, 0.0f, 0.0f}));
    CHECK(rgbe_pack({0.0f, 0.0f, 0.0f}) == 0 && rgbe_pack({-1.0f, NOT_A_NUMBER, 1e-37f}) == 0, "rgbe_pack: black isn't 0");
    CHECK((rgbe_pack({INFINITY, 1.0f, 0.0f}) >> 24) >= 128 && (rgbe_pack({INFINITY, 1.0f, 0.0f}) & 0xFF) > 250, "rgbe_pack: infinity isn't bright");
}

/**
 * @brief every direction finds the color it was built with
 */
void test_panorama_lookup() {
    const hdr_image_t &panorama = striped_panorama();
    CHECK(panorama.width == 2048 && panorama.height == 1024 && panorama.pixels.size() == size_t{2048} * 1024, "panorama_build: %ux%u", panorama.width, panorama.height);
    std::mt19937 rng(23);
    double worst = 0.0;
    for (int i = 0; i < 20000; ++i) {
        vec3d_t d = random_direction(rng);
        if (i % 4 == 1) d = unit({d.x * 0.002, d.y, std::fabs(d.z)});            // its left and right edge
        if (i % 4 == 2) d = unit({d.x * 0.002, d.y > 0 ? 1.0 : -1.0, d.z * 0.002}); // the top and the bottom
        const vec3f_t f = to_float(d * 3.0);
        const vec3d_t got = lane(panorama_sample(panorama, _mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z)), i & 7);
        worst = std::max(worst, difference(got, stripes(d)));
    }
    // a pixel has 8 bits and is 0.003 radians wide, at the top and the bottom up to half a pixel is missing
    CHECK(worst < 0.004, "panorama_sample: a color is %.5f off", worst);

    // no direction at all still gives a color of the panorama
    const hdr_image_t gray = constant_panorama({0.5f, 0.5f, 0.5f});
    for (const float v : {0.0f, NOT_A_NUMBER, INFINITY}) {
        const vec3d_t got = lane(panorama_sample(gray, _mm256_set1_ps(v), _mm256_set1_ps(v), _mm256_set1_ps(v)), 0);
        CHECK(difference(got, {0.5, 0.5, 0.5}) < 1e-6, "panorama_sample: the direction %g gives %g %g %g", static_cast<double>(v), got.x, got.y, got.z);
    }

    const hdr_image_t smallest = panorama_build([](vec3f_t) -> vec3f_t { return {1.0f, 1.0f, 1.0f}; }, 0);
    CHECK(smallest.width == 2 && smallest.height == 1 && smallest.pixels.size() == 2, "panorama_build: %ux%u for a width of 0", smallest.width, smallest.height);
}

/**
 * @brief the direction the middle of a pixel of a panorama shows
 */
vec3d_t pixel_direction(const hdr_image_t &panorama, const uint32_t x, const uint32_t y) {
    const double turn = ((x + 0.5) / panorama.width - 0.5) * 2.0 * PI, down = (y + 0.5) / panorama.height * PI;
    return {std::sin(down) * std::sin(turn), std::cos(down), -std::sin(down) * std::cos(turn)};
}

/**
 * @brief the light of all pixels of a panorama: color times solid angle
 */
vec3d_t whole_light(const hdr_image_t &panorama) {
    vec3d_t sum = {0.0, 0.0, 0.0};
    for (uint32_t y = 0; y < panorama.height; ++y) {
        const double row = (std::cos(PI * y / panorama.height) - std::cos(PI * (y + 1) / panorama.height)) * 2.0 * PI / panorama.width;
        for (uint32_t x = 0; x < panorama.width; ++x) {
            const uint32_t p = panorama.pixels[static_cast<size_t>(y) * panorama.width + x];
            const double scale = (p & 0xFF) == 0 ? 0.0 : std::ldexp(row, static_cast<int>(p & 0xFF) - 136);
            sum = sum + vec3d_t{static_cast<double>(p >> 24), static_cast<double>((p >> 16) & 0xFF), static_cast<double>((p >> 8) & 0xFF)} * scale;
        }
    }
    return sum;
}

void test_panorama_blur() {
    // one color stays that color
    const hdr_image_t gray = constant_panorama({0.5f, 0.25f, 1.0f});
    for (const float radius : {0.02f, 0.2f, 1.0f, 5.0f}) {
        const hdr_image_t blurred = panorama_blur(gray, radius);
        int different = 0;
        for (const uint32_t p : blurred.pixels) different += p != rgbe_pack({0.5f, 0.25f, 1.0f});
        CHECK(!blurred.pixels.empty() && blurred.height == blurred.width / 2 && different == 0, "panorama_blur: %d of %zu pixels changed with a radius of %.2f", different,
              blurred.pixels.size(), static_cast<double>(radius));
    }

    // a small sun becomes a disc: none of its light gets lost, and next to nothing gets further away than the radius. it
    // looks up texels a third as wide as that, so its edge isn't sharp. a sun that would still be more than 64 times as
    // bright as the average gets about that bright, in its color
    const vec3d_t to_sun = unit({0.3, 0.5, -0.7});
    const auto with_sun = [&](const vec3f_t sun) {
        return panorama_build([&](const vec3f_t d) { return dot(to_double(d), to_sun) > std::cos(0.02) ? sun : vec3f_t{1.0f, 1.0f, 1.0f}; }, 2048);
    };
    const hdr_image_t sunny = with_sun({100.0f, 50.0f, 25.0f}), glaring = with_sun({100000.0f, 50000.0f, 25000.0f});
    const vec3d_t around = whole_light(with_sun({1.0f, 1.0f, 1.0f}));
    for (const double radius : {0.05, 0.15, 0.4}) {
        for (const hdr_image_t *panorama : {&sunny, &glaring}) {
            const hdr_image_t blurred = panorama_blur(*panorama, static_cast<float>(radius));
            const vec3d_t before = whole_light(*panorama) - around, after = whole_light(blurred) - around;
            double outside = 0.0, brightest = 0.0;
            for (uint32_t y = 0; y < blurred.height; ++y) {
                for (uint32_t x = 0; x < blurred.width; ++x) {
                    const double light = static_cast<double>(rgbe_unpack(blurred.pixels[static_cast<size_t>(y) * blurred.width + x]).x) - 1.0;
                    brightest = std::max(brightest, light);
                    if (std::acos(std::clamp(dot(pixel_direction(blurred, x, y), to_sun), -1.0, 1.0)) > radius * 1.4 + 0.03) outside = std::max(outside, light);
                }
            }
            // the weights of the circle are (1 - squared radius)^2: a sun without a size would be 3 times as bright in the
            // middle as spread evenly. this one has a size, and the texels blur it a bit more
            const double expected = before.x / PI * 3.0 / (radius * radius), limit = 64.0 * whole_light(*panorama).x / (4.0 * PI);
            const char *what = panorama == &sunny ? "small" : "glaring";
            CHECK(brightest > 0.65 * std::min(expected, limit) && brightest < 1.1 * std::min(expected, limit) && outside < 0.01 * brightest,
                  "panorama_blur: a %s sun is %.1f bright with a radius of %.2f, not %.1f, and %.4f of it is outside of the circle", what, brightest, radius, std::min(expected, limit), outside / brightest);
            CHECK(std::fabs(after.x / after.y - 2.0) < 0.05 && (panorama == &glaring || std::fabs(after.x / before.x - 1.0) < 0.05),
                  "panorama_blur: %.4f and %.4f of a %s sun's light is left with a radius of %.2f", after.x / before.x, after.y / before.y, what, radius);
        }
    }

    for (const float radius : {0.0f, -1.0f, NOT_A_NUMBER}) {
        const hdr_image_t same = panorama_blur(sunny, radius);
        CHECK(same.width == sunny.width && same.pixels == sunny.pixels, "panorama_blur: a radius of %g changes something", static_cast<double>(radius));
    }
    CHECK(panorama_blur(hdr_image_t{}, 0.1f).pixels.empty(), "panorama_blur: something from nothing");
}

/**
 * @brief the disc of a light in a panorama gives a surface that faces it as much light as the light does, wherever and
 *        however small it is
 */
void test_panorama_add_disc() {
    const vec3d_t color = {2.0, 1.5, 1.0};
    std::mt19937 rng(24);
    for (const uint32_t width : {8u, 64u, 1024u}) {
        const double pixel = 2.0 * PI / width;
        double worst_light = 0.0, worst_place = 0.0, worst_inside = 0.0, outside = 0.0;
        for (int i = 0; i < 24; ++i) {
            vec3d_t to_light = random_direction(rng);
            if (i < 3) to_light = {0.0, i == 1 ? -1.0 : 1.0, i == 2 ? 1e-4 : 0.0}; // up and down
            if (i == 3) to_light = unit({1e-4, 0.2, 1.0});                          // at its left and right edge
            const double radius = std::vector<double>{0.0047, 0.03, 0.3}[static_cast<size_t>(i % 3)];
            hdr_image_t panorama = panorama_build([](vec3f_t) -> vec3f_t { return {0.0f, 0.0f, 0.0f}; }, width);
            directional_light_t light;
            light.direction = to_float(to_light * 5.0);
            light.diffuse = to_float(color);
            light.follow_camera = false;
            light.disc = static_cast<float>(radius);
            panorama_add_disc(&panorama, light);

            const vec3d_t all = whole_light(panorama) * (1.0 / PI);
            worst_light = std::max({worst_light, std::fabs(all.x / color.x - 1.0), std::fabs(all.y / color.y - 1.0), std::fabs(all.z / color.z - 1.0)});
            vec3d_t place = {0.0, 0.0, 0.0};
            const double bright = color.x / (2.0 * (1.0 - std::cos(radius)));
            for (uint32_t y = 0; y < panorama.height; ++y) {
                for (uint32_t x = 0; x < width; ++x) {
                    const vec3d_t d = pixel_direction(panorama, x, y);
                    const double here = static_cast<double>(rgbe_unpack(panorama.pixels[static_cast<size_t>(y) * width + x]).x);
                    const double angle = std::acos(std::clamp(dot(d, to_light), -1.0, 1.0));
                    place = place + d * (here * std::hypot(d.x, d.z));
                    if (angle > radius + pixel) outside = std::max(outside, here);
                    if (angle < radius - pixel) worst_inside = std::max(worst_inside, std::fabs(here / bright - 1.0));
                }
            }
            worst_place = std::max(worst_place, std::acos(std::clamp(dot(unit(place), to_light), -1.0, 1.0)) / pixel);
        }
        // the brightest channel has 8 bits, blue is half of it and has 7
        CHECK(worst_light < 0.008 && worst_place < 0.75 && outside == 0.0 && worst_inside < 0.02,
              "panorama_add_disc: %u pixels wide: the light is %.4f off, its place %.2f pixels, the middle %.4f, and %g is outside", width, worst_light, worst_place, worst_inside, outside);
    }

    // what is there stays there
    hdr_image_t striped = striped_panorama();
    directional_light_t light;
    light.direction = {0.0f, 0.0f, -1.0f};
    light.diffuse = {0.01f, 0.0f, 0.0f};
    light.disc = 0.1f;
    panorama_add_disc(&striped, light);
    const size_t middle = striped.pixels.size() / 2 + striped.width / 2;
    const vec3d_t before = to_double(rgbe_unpack(striped_panorama().pixels[middle])), after = to_double(rgbe_unpack(striped.pixels[middle]));
    CHECK(difference(after - before, {1.0, 0.0, 0.0}) < 0.05 && striped.pixels[0] == striped_panorama().pixels[0], "panorama_add_disc: adds %.3f %.3f %.3f in the middle",
          (after - before).x, (after - before).y, (after - before).z);

    // no disc, no direction, no panorama
    striped = striped_panorama();
    for (const float bad : {0.0f, -1.0f, NOT_A_NUMBER}) {
        light.disc = bad;
        panorama_add_disc(&striped, light);
    }
    light.disc = 0.1f;
    for (const float bad : {0.0f, NOT_A_NUMBER, INFINITY}) {
        light.direction = {bad, 0.0f, 0.0f};
        panorama_add_disc(&striped, light);
    }
    light.direction = {0.0f, 1.0f, 0.0f};
    hdr_image_t nothing;
    panorama_add_disc(&nothing, light);
    CHECK(striped.pixels == striped_panorama().pixels && nothing.pixels.empty(), "panorama_add_disc: a light without a disc or a direction changes something");
}

/**
 * @brief a sky that gets brighter towards the sun, over a ground that is darker
 */
vec3d_t glowing(const vec3d_t d, const vec3d_t to_sun) {
    if (d.y < 0.0) return {0.2, 0.15, 0.1};
    const double angle = std::acos(std::clamp(dot(d, to_sun), -1.0, 1.0)), glow = 2.0 * std::exp(-angle / 0.2);
    return {0.5 + glow, 0.7 + glow, 1.0 + glow};
}

/**
 * @brief a sun that gets put into a panorama comes out of it again, and leaves it as it was
 */
void test_panorama_take_sun() {
    const vec3d_t color = {4.0, 3.0, 2.0};
    std::mt19937 rng(25);
    for (const uint32_t width : {256u, 1024u}) {
        const double pixel = 2.0 * PI / width;
        double worst_light = 0.0, worst_place = 0.0, worst_disc = 0.0, worst_left = 0.0;
        int found = 0;
        for (int i = 0; i < 18; ++i) {
            vec3d_t to_sun = random_direction(rng);
            to_sun = unit({to_sun.x, std::fabs(to_sun.y) + 0.12, to_sun.z}); // not at the horizon, the ground is dark there
            if (i == 0) to_sun = {0.0, 1.0, 0.0};
            if (i == 1) to_sun = unit({1e-4, 0.3, 1.0}); // at the left and the right edge
            const double radius = i % 3 == 0 ? 0.0047 : 0.02;
            const hdr_image_t before = panorama_build([&](const vec3f_t d) { return to_float(glowing(to_double(d), to_sun)); }, width);
            directional_light_t light;
            light.direction = to_float(to_sun);
            light.diffuse = to_float(color);
            light.disc = static_cast<float>(radius);
            hdr_image_t panorama = before;
            panorama_add_disc(&panorama, light);

            directional_light_t sun;
            if (!panorama_take_sun(&panorama, &sun)) continue;
            ++found;
            const vec3d_t got = to_double(sun.diffuse);
            worst_light = std::max({worst_light, std::fabs(got.x / color.x - 1.0), std::fabs(got.y / color.y - 1.0), std::fabs(got.z / color.z - 1.0)});
            worst_place = std::max(worst_place, std::sqrt(dot(to_double(sun.direction) - to_sun, to_double(sun.direction) - to_sun)) / pixel);
            // the light of a disc smaller than a pixel is spread over some of them
            if (radius > pixel) worst_disc = std::max(worst_disc, std::fabs(static_cast<double>(sun.disc) / radius - 1.0));
            else worst_disc = std::max(worst_disc, sun.disc >= 0.0047f && static_cast<double>(sun.disc) < 0.0048 + pixel ? 0.0 : 1.0);
            found -= sun.follow_camera || sun.specular.y != sun.diffuse.y;
            for (size_t p = 0; p < panorama.pixels.size(); ++p) {
                worst_left = std::max(worst_left, difference(to_double(rgbe_unpack(panorama.pixels[p])), to_double(rgbe_unpack(before.pixels[p]))));
            }
        }
        // the glow can't be told from the sun exactly: it is taken as even within 3 degrees
        CHECK(found == 18 && worst_light < 0.03 && worst_place < 0.5 && worst_disc < 0.1 && worst_left < 0.55,
              "panorama_take_sun: %u pixels wide: %d of 18 found, the light is %.4f off, its place %.2f pixels, its size %.3f, and what is left of it %.3f", width, found, worst_light,
              worst_place, worst_disc, worst_left);
    }

    // what faces the sun gets the same light from both together as from the panorama before
    const vec3d_t to_sun = unit({0.4, 0.6, -0.5});
    hdr_image_t panorama = panorama_build([&](const vec3f_t d) { return to_float(glowing(to_double(d), to_sun)); }, 512);
    directional_light_t sun;
    sun.direction = to_float(to_sun);
    sun.diffuse = to_float(color);
    sun.disc = 0.01f;
    panorama_add_disc(&panorama, sun);
    // the light of every pixel on a surface that faces the sun
    const auto light_on = [&](const hdr_image_t &from) {
        vec3d_t sum = {0.0, 0.0, 0.0};
        for (uint32_t y = 0; y < from.height; ++y) {
            const double angle = (std::cos(PI * y / from.height) - std::cos(PI * (y + 1) / from.height)) * 2.0 * PI / from.width;
            for (uint32_t x = 0; x < from.width; ++x) {
                sum = sum + to_double(rgbe_unpack(from.pixels[static_cast<size_t>(y) * from.width + x])) * (angle / PI * std::max(dot(pixel_direction(from, x, y), to_sun), 0.0));
            }
        }
        return sum;
    };
    const vec3d_t before = light_on(panorama);
    CHECK(panorama_take_sun(&panorama, &sun), "panorama_take_sun: no sun in a panorama with one");
    const vec3d_t after = light_on(panorama) + to_double(sun.diffuse);
    CHECK(difference(before, after) < 0.005 * before.x, "panorama_take_sun: %.4f %.4f %.4f before, %.4f %.4f %.4f after", before.x, before.y, before.z, after.x, after.y, after.z);

    // there is no second one
    const hdr_image_t without = panorama;
    const directional_light_t same = sun;
    CHECK(!panorama_take_sun(&panorama, &sun) && panorama.pixels == without.pixels && sun.diffuse.x == same.diffuse.x, "panorama_take_sun: takes a sun twice");

    // lights that are too weak or too big, and no light at all
    const auto with_light = [&](const double radius, const double brightness) {
        hdr_image_t p = panorama_build([&](const vec3f_t d) { return to_float(glowing(to_double(d), to_sun)); }, 512);
        directional_light_t light;
        light.direction = to_float(to_sun);
        light.diffuse = to_float(color * brightness);
        light.disc = static_cast<float>(radius);
        panorama_add_disc(&p, light);
        return p;
    };
    const uint32_t brightest = 0xFFFFFFFFu; // more light than a float can add up
    hdr_image_t too_bright = without;
    std::fill(too_bright.pixels.begin(), too_bright.pixels.end(), brightest);
    hdr_image_t one_too_bright = without;
    one_too_bright.pixels[one_too_bright.width * 100 + 50] = brightest;
    hdr_image_t cut_off = with_light(0.01, 1.0);
    cut_off.pixels.pop_back();
    const struct {
        const char *name;
        hdr_image_t panorama;
    } sunless[] = {
        {"a weak light", with_light(0.01, 0.05)},    {"a light 23 degrees wide", with_light(0.2, 1.0)},
        {"one color", constant_panorama({1, 1, 1})}, {"darkness", constant_panorama({0, 0, 0})},
        {"stripes", striped_panorama()},             {"the studio", panorama_build(environment_studio_radiance, 512)},
        {"too much light", too_bright},              {"a pixel with too much light", one_too_bright},
        {"nothing", hdr_image_t{}},                  {"missing pixels", cut_off},
    };
    for (const auto &c : sunless) {
        hdr_image_t p = c.panorama;
        directional_light_t light = same;
        light.disc = 0.123f;
        CHECK(!panorama_take_sun(&p, &light) && p.pixels == c.panorama.pixels && light.disc == 0.123f, "panorama_take_sun: finds a sun in %s", c.name);
    }
}

// ---- the background ----

/**
 * @brief every pixel shows the light from where it looks, also in a small picture, where half a pixel is much
 */
void test_directions(const uint32_t width, const uint32_t height, const unsigned threads, const double turn, const int samples) {
    camera_t camera = test_camera();
    render_settings_t settings = dark_settings();
    settings.environment_turn = static_cast<float>(turn);
    settings.msaa = static_cast<uint8_t>(samples);
    renderer_t renderer(threads);
    buffers_t buf(width, height);
    for (const float pitch : {0.45f, -1.2f}) {
        camera.pitch = pitch;
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &striped_panorama(), &camera, &settings);
        const view_t view(camera, width, height);
        const int worst = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) { return stripes(turned(view.ray(x, y), -turn)); });
        CHECK(worst <= 1, "background %ux%u, %u threads, turned by %.1f, pitch %.1f: up to %d of 255 off", width, height, threads, turn, static_cast<double>(pitch), worst);
    }
}

/**
 * @brief behind meshes one color looks exactly like clearing with it, with msaa too: every sample no mesh covers gets it.
 *        meshes drawn after it don't notice a difference either
 */
void test_behind_meshes(const uint32_t width, const uint32_t height, const unsigned threads, const uint8_t samples) {
    const camera_t camera = test_camera();
    render_settings_t settings;
    settings.shade = SHADE_FLAT;
    settings.msaa = samples;
    const hdr_image_t panorama = constant_panorama({0.5f, 0.25f, 0.125f});
    const color_t color = to_argb({0.5, 0.25, 0.125});
    const mesh_t near = make_square(0.6f, 0.4f, {0.9f, 0.2f, 0.1f}), far = make_square(0.9f, -0.5f, {0.1f, 0.8f, 0.3f});
    const mat4f_t model = mat4f_identity();
    constexpr color_t black = 0xFF000000u;

    renderer_t renderer(threads), other(1);
    buffers_t got(width, height), expected(width, height);
    const auto same = [&] {
        const size_t pixels = static_cast<size_t>(width) * height;
        return std::equal(got.fb->buffer, got.fb->buffer + pixels, expected.fb->buffer) && std::equal(got.db->buffer, got.db->buffer + pixels, expected.db->buffer);
    };
    renderer.render_mesh(got.fb, got.db, &near, &model, &camera, &settings, &black);
    renderer.render_background(got.fb, got.db, &panorama, &camera, &settings);
    other.render_mesh(expected.fb, expected.db, &near, &model, &camera, &settings, &color);
    CHECK(same(), "background %ux%u, %u threads, %d samples: not like clearing with its color", width, height, threads, samples);

    renderer.render_mesh(got.fb, got.db, &far, &model, &camera, &settings, nullptr);
    other.render_mesh(expected.fb, expected.db, &far, &model, &camera, &settings, nullptr);
    CHECK(same(), "background %ux%u, %u threads, %d samples: a mesh drawn after it looks different", width, height, threads, samples);

    // and once more, now both are in front of it
    renderer.render_background(got.fb, got.db, &panorama, &camera, &settings);
    CHECK(same(), "background %ux%u, %u threads, %d samples: drawing it twice changes something", width, height, threads, samples);
}

/**
 * @brief a square above the ground throws a shadow, computed on paper. the ground loses exactly its share there
 */
void test_ground_shadow(const double turn, const uint8_t samples) {
    constexpr uint32_t W = 211, H = 160;
    constexpr double GROUND = -0.3, SQUARE = 0.8, SIZE = 0.5;
    camera_t camera = test_camera();
    camera.pitch = 0.6f;
    const mesh_t square = make_square(static_cast<float>(SIZE), static_cast<float>(SQUARE), {0.5f, 0.5f, 0.5f});
    render_settings_t settings = dark_settings();
    settings.environment_turn = static_cast<float>(turn);
    settings.msaa = samples;
    settings.lighting.count = 2;
    settings.lighting.lights[1] = {{0.4f, 1.0f, 0.2f}, {0.5f, 0.5f, 0.5f}, {0.0f, 0.0f, 0.0f}, false};
    const vec3d_t to_light = unit({0.4, 1.0, 0.2}), light = {0.5, 0.25, 0.125};
    vec3d_t share = {0.75, 0.5, 0.25};
    const hdr_image_t panorama = constant_panorama(to_float(light));
    ground_t ground;
    ground.height = static_cast<float>(GROUND);
    ground.shadow = to_float(share);

    renderer_t renderer(3);
    const mat4f_t model = mat4f_identity();
    shadow_map_t map;
    CHECK(shadow_map_aim(&map, settings.lighting, 1, camera, {0.0f, static_cast<float>(SQUARE), 0.0f}, 0.8f, 1024), "ground: no shadow map");
    buffers_t buf(W, H), plain(W, H);
    plain.clear();
    renderer.render_background(plain.fb, plain.db, &panorama, &camera, &settings, &ground);

    // nothing was drawn into the map yet, so there is no shadow. then there is one
    settings.shadows = &map;
    const view_t view(camera, W, H);
    int in_shadow = 0, in_light = 0;
    const auto expected = [&](const uint32_t x, const uint32_t y) -> vec3d_t {
        const vec3d_t ray = view.ray(x, y), eye = view.eye();
        if (ray.y >= 0.0) return light;
        const vec3d_t at = eye + ray * ((GROUND - eye.y) / ray.y);
        const vec3d_t above = at + to_light * ((SQUARE - GROUND) / to_light.y);
        const double outside = std::max(std::fabs(above.x), std::fabs(above.z)) - SIZE;
        // the shadow has soft edges, some texels wide
        if (std::fabs(outside) < 0.012) return {-1.0, 0.0, 0.0};
        ++(outside < 0.0 ? in_shadow : in_light);
        return outside < 0.0 ? light * (vec3d_t{1.0, 1.0, 1.0} - share) : light;
    };
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &panorama, &camera, &settings, &ground);
    CHECK(std::equal(buf.fb->buffer, buf.fb->buffer + size_t{W} * H, plain.fb->buffer), "ground: an empty shadow map makes shadows");
    renderer.render_shadow_map(&map, &square, &model);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &panorama, &camera, &settings, &ground);
    const int worst = worst_pixel(buf, expected);
    CHECK(worst <= 1 && in_shadow > 800 && in_light > 10000, "ground turned by %.1f, %d samples: up to %d of 255 off, %d pixels in the shadow, %d in the light", turn, samples, worst,
          in_shadow, in_light);

    // how much is missing can also come from the settings: a gray environment gives level ground 0.6 of its light, the other
    // light and the one with the shadow what gets there from their side
    const environment_t gray = environment_build([](vec3f_t) -> vec3f_t { return {0.6f, 0.6f, 0.6f}; }, 16);
    render_settings_t lit = settings;
    lit.environment = &gray;
    lit.environment_brightness = 0.5f;
    lit.lighting.lights[0] = {{0.0f, 1.0f, 1.0f}, {0.2f, 0.4f, 0.0f}, {0.0f, 0.0f, 0.0f}, false};
    lit.lighting.lights[1].diffuse = {1.0f, 0.5f, 0.0f};
    const vec3d_t with_shadow = vec3d_t{1.0, 0.5, 0.0} * to_light.y, all = vec3d_t{0.3, 0.3, 0.3} + vec3d_t{0.2, 0.4, 0.0} * std::sqrt(0.5) + with_shadow;
    share = {with_shadow.x / all.x, with_shadow.y / all.y, with_shadow.z / all.z};
    ground_t computed = ground;
    computed.shadow = ground_t{}.shadow;
    const hdr_image_t twice = constant_panorama(to_float(light * 2.0));
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &twice, &camera, &lit, &computed);
    const int worst_computed = worst_pixel(buf, expected);
    CHECK(worst_computed <= 1, "ground turned by %.1f, %d samples: with a computed shadow up to %d of 255 off", turn, samples, worst_computed);

    // no shadows: when none of the light is missing, without a ground, and when the camera is below it
    ground_t bright = ground, above = ground;
    bright.shadow = {0.0f, 0.0f, 0.0f};
    above.height = 10.0f;
    for (const ground_t *g : {static_cast<const ground_t *>(nullptr), static_cast<const ground_t *>(&bright), static_cast<const ground_t *>(&above)}) {
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &panorama, &camera, &settings, g);
        CHECK(std::equal(buf.fb->buffer, buf.fb->buffer + size_t{W} * H, plain.fb->buffer), "ground: shadows on %s", !g ? "no ground" : g == &bright ? "a bright one" : "one above the camera");
    }
}

/**
 * @brief a panorama taken from a point above the ground: what is on the ground stays there when the camera moves
 */
void test_ground_eye(const double turn) {
    constexpr uint32_t W = 97, H = 70;
    render_settings_t settings = dark_settings();
    settings.environment_turn = static_cast<float>(turn);
    ground_t ground;
    ground.height = -0.6f;
    ground.eye = 1.7f;
    renderer_t renderer(2);
    buffers_t buf(W, H);
    camera_t camera = test_camera();
    for (const float distance : {0.7f, 2.0f, 9.0f}) {
        camera.distance = distance;
        const view_t view(camera, W, H);
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &striped_panorama(), &camera, &settings, &ground);
        int on_ground = 0;
        const int worst = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) {
            const vec3d_t ray = view.ray(x, y), eye = view.eye();
            if (ray.y >= 0.0) return stripes(turned(ray, -turn));
            ++on_ground;
            const vec3d_t at = eye + ray * ((static_cast<double>(ground.height) - eye.y) / ray.y);
            return stripes(turned(unit(at - vec3d_t{0.0, static_cast<double>(ground.height + ground.eye), 0.0}), -turn));
        });
        CHECK(worst <= 1 && on_ground > 1000, "ground seen from %.1f away, turned by %.1f: up to %d of 255 off, %d pixels", static_cast<double>(distance), turn, worst, on_ground);
    }
}

/**
 * @brief a light with a disc is a circle of the right size in its direction, as bright as the light it gives. it is in the
 *        world and doesn't turn with the environment
 */
void test_discs() {
    constexpr uint32_t W = 240, H = 180;
    const camera_t camera = test_camera();
    const view_t view(camera, W, H);
    const hdr_image_t night = constant_panorama({0.0f, 0.0f, 0.0f});
    render_settings_t settings = dark_settings();
    settings.environment_turn = 0.9f;
    settings.lighting.count = 4;
    const vec3d_t in_world = view.ray(60, 50), with_camera = {0.2, 0.1, -1.0};
    settings.lighting.lights[0] = {to_float(in_world * 2.0), {0.02f, 0.01f, 0.005f}, {0.0f, 0.0f, 0.0f}, false, 0.2f};
    settings.lighting.lights[1] = {to_float(with_camera), {0.001f, 0.003f, 0.002f}, {0.0f, 0.0f, 0.0f}, true, 0.1f};
    settings.lighting.lights[2] = {to_float(view.ray(120, 150)), {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, false};         // has none
    settings.lighting.lights[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, false, 0.3f};             // no direction
    const vec3d_t middles[2] = {in_world, unit(view.to_world(with_camera))};
    // a surface that faces a disc gets its brightness times its solid angle over pi
    const vec3d_t colors[2] = {vec3d_t{0.02, 0.01, 0.005} * (1.0 / 0.04), vec3d_t{0.001, 0.003, 0.002} * (1.0 / 0.01)};
    const double radii[2] = {0.2, 0.1};

    renderer_t renderer(2);
    buffers_t buf(W, H);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &night, &camera, &settings);
    int inside[2] = {}, outside = 0;
    const int worst = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) -> vec3d_t {
        const vec3d_t ray = view.ray(x, y);
        vec3d_t light = {0.0, 0.0, 0.0};
        for (int i = 0; i < 2; ++i) {
            const double angle = std::acos(std::clamp(dot(ray, middles[i]), -1.0, 1.0));
            // a pixel is 0.0064 radians wide in the middle of the picture, the edge fades within that
            if (std::fabs(angle - radii[i]) < 0.0045) return {-1.0, 0.0, 0.0};
            if (angle < radii[i]) {
                light = light + colors[i];
                ++inside[i];
            }
        }
        outside += light.x == 0.0;
        return light;
    });
    CHECK(worst <= 1 && inside[0] > 2000 && inside[1] > 600 && outside > 30000, "discs: up to %d of 255 off, %d and %d pixels inside, %d outside", worst, inside[0], inside[1], outside);

    // the ground hides what is below the horizon
    settings.lighting.count = 1;
    settings.lighting.lights[0].direction = to_float(view.ray(120, 170));
    const ground_t ground;
    for (const bool hidden : {false, true}) {
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &night, &camera, &settings, hidden ? &ground : nullptr);
        const uint32_t middle = buf.fb->buffer[size_t{170} * W + 120];
        CHECK((middle == 0xFF000000u) == hidden, "discs: %08x below the horizon, ground %d", middle, hidden);
    }
    // half of one that stands on it can be seen
    const vec3d_t ahead = view.ray(120, 90), at_horizon = unit({ahead.x, 0.0, ahead.z});
    settings.lighting.lights[0].direction = to_float(at_horizon);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &night, &camera, &settings, &ground);
    int above = 0, below = 0;
    const int cut_off = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) -> vec3d_t {
        const vec3d_t ray = view.ray(x, y);
        const double angle = std::acos(std::clamp(dot(ray, at_horizon), -1.0, 1.0));
        if (std::fabs(angle - radii[0]) < 0.0045) return {-1.0, 0.0, 0.0};
        if (angle > radii[0]) return {0.0, 0.0, 0.0};
        ++(ray.y > 0.0 ? above : below);
        return ray.y > 0.0 ? colors[0] : vec3d_t{0.0, 0.0, 0.0};
    });
    CHECK(cut_off <= 1 && above > 1000 && below > 1000, "discs: one at the horizon is up to %d of 255 off, %d pixels above it, %d below", cut_off, above, below);

    // the sun is far too bright for the screen: white, but not whiter than its color
    settings.lighting.lights[0] = {to_float(view.ray(120, 90)), {1.0f, 0.5f, 0.1f}, {0.0f, 0.0f, 0.0f}, false, 0.0047f};
    for (const float exposure : {0.1f, 1.0f, 8.0f}) {
        settings.exposure = exposure;
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &night, &camera, &settings);
        const uint32_t sun = buf.fb->buffer[size_t{90} * W + 120];
        CHECK(channel(sun, 16) > 250 && channel(sun, 8) > 180 && channel(sun, 16) >= channel(sun, 8) && channel(sun, 8) > channel(sun, 0), "discs: the sun is %08x with an exposure of %.1f", sun,
              static_cast<double>(exposure));
    }
    for (const float bad : {-1.0f, 0.0f, NOT_A_NUMBER}) {
        settings.exposure = 1.0f;
        settings.lighting.lights[0].disc = bad;
        buf.clear();
        renderer.render_background(buf.fb, buf.db, &night, &camera, &settings);
        CHECK(std::all_of(buf.fb->buffer, buf.fb->buffer + size_t{W} * H, [](const uint32_t c) { return c == 0xFF000000u; }), "discs: one with a radius of %g is visible",
              static_cast<double>(bad));
    }
}

/**
 * @brief exposure and brightness make it brighter like the meshes, broken settings and panoramas don't break anything
 */
void test_settings() {
    constexpr uint32_t W = 40, H = 30;
    const camera_t camera = test_camera();
    render_settings_t settings = dark_settings();
    settings.exposure = 1.5f;
    settings.environment_brightness = 0.5f;
    renderer_t renderer(1);
    buffers_t buf(W, H);
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &striped_panorama(), &camera, &settings);
    const view_t view(camera, W, H);
    int worst = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) { return stripes(view.ray(x, y)) * 0.75; });
    CHECK(worst <= 1, "background with an exposure of 1.5 and half the brightness: up to %d of 255 off", worst);
    // brighter than the screen: like the tone mapping says
    settings.exposure = 6.0f;
    buf.clear();
    renderer.render_background(buf.fb, buf.db, &striped_panorama(), &camera, &settings);
    worst = worst_pixel(buf, [&](const uint32_t x, const uint32_t y) { return stripes(view.ray(x, y)) * 3.0; });
    CHECK(worst <= 1, "background with an exposure of 6: up to %d of 255 off", worst);

    // nothing to show: the picture stays as it is
    hdr_image_t broken = constant_panorama({1.0f, 1.0f, 1.0f});
    broken.pixels.pop_back();
    const hdr_image_t empty;
    for (const hdr_image_t *panorama : {&empty, static_cast<const hdr_image_t *>(&broken)}) {
        openrast::clear_buf_FB2(buf.fb, 0x12345678u);
        renderer.render_background(buf.fb, buf.db, panorama, &camera, &settings);
        CHECK(std::all_of(buf.fb->buffer, buf.fb->buffer + size_t{W} * H, [](const uint32_t c) { return c == 0x12345678u; }), "background: an empty panorama draws something");
    }

    // nobody knows what these should look like, but they must not crash
    ground_t ground;
    ground.shadow = {NOT_A_NUMBER, 2.0f, -1.0f};
    for (const float bad : {NOT_A_NUMBER, INFINITY, -INFINITY, 1e30f}) {
        camera_t strange = camera;
        for (float *value : {&settings.environment_turn, &settings.exposure, &settings.environment_brightness, &ground.height, &ground.eye, &strange.yaw, &strange.distance, &strange.target.x}) {
            const float kept = *value;
            *value = bad;
            renderer.render_background(buf.fb, buf.db, &striped_panorama(), &strange, &settings, &ground);
            *value = kept;
        }
    }
    CHECK(std::all_of(buf.db->buffer, buf.db->buffer + size_t{W} * H, [](const float d) { return d == INFINITY; }), "background: it writes depth");
}

// ---- blocks of pixels, where the background computes only some points when these are enough ----

/**
 * @brief what render_background() gets
 */
struct scene_t {
    const hdr_image_t *panorama; // null: a page
    camera_t camera = test_camera();
    render_settings_t settings = dark_settings();
    const ground_t *ground = nullptr;
    color_t page = WHITE;

    void draw(renderer_t *renderer, const buffers_t &buf) const {
        if (panorama) renderer->render_background(buf.fb, buf.db, panorama, &camera, &settings, ground);
        else renderer->render_plain_background(buf.fb, buf.db, page, &camera, &settings, ground);
    }

    /**
     * @brief draws the same with every pixel computed for itself: a few open pixels in a block aren't worth its points
     * @param rows of every 16 a bit for each one that has to be there
     */
    void draw_row_by_row(renderer_t *renderer, const buffers_t &buf, const uint32_t rows = 0xFFFF) const {
        const size_t width = buf.fb->width;
        for (uint32_t row = 0; row < 16; ++row) {
            if (((rows >> row) & 1u) == 0) continue;
            for (uint32_t y = 0; y < buf.fb->height; ++y) std::fill_n(buf.db->buffer + y * width, width, y % 16 == row ? INFINITY : 0.0f);
            draw(renderer, buf);
        }
    }
};

/**
 * @brief how much pictures differ from those with every pixel computed for itself
 */
struct differences_t {
    int pixels = 0;
    int worst = 0;     // of a channel, or of the brightness in A
    int more = 0;      // pixels that are more than 1 off
    int strange = 0;   // and show something that can't be seen up to an eighth of a pixel away from them either
    int strangest = 0; // the worst of these
    int64_t sum[4] = {};

    void add(renderer_t *renderer, const scene_t &scene, const uint32_t width, const uint32_t height) {
        buffers_t got(width, height), exact(width, height);
        got.clear();
        scene.draw(renderer, got);
        scene.draw_row_by_row(renderer, exact);
        std::unique_ptr<buffers_t> fine; // 4 x 4 pixels for every one
        for (size_t p = 0; p < size_t{width} * height; ++p) {
            const uint32_t color = got.fb->buffer[p], own = exact.fb->buffer[p];
            const int off = color_difference(color, own);
            ++pixels;
            worst = std::max(worst, off);
            for (int c = 0; c < 4; ++c) sum[c] += channel(color, c * 8) - channel(own, c * 8);
            if (off <= 1) continue;
            ++more;
            if (!fine) {
                fine = std::make_unique<buffers_t>(width * 4, height * 4);
                scene.draw_row_by_row(renderer, *fine, 0x6666); // the 2 in the middle of 4
            }
            const color_t *middle = fine->fb->buffer + (p / width * 4 + 1) * width * 4 + p % width * 4 + 1;
            bool there = true;
            for (const int shift : {0, 8, 16, 24}) {
                int low = channel(own, shift), high = low;
                for (const size_t near : {size_t{0}, size_t{1}, size_t{width} * 4, size_t{width} * 4 + 1}) {
                    low = std::min(low, channel(middle[near], shift));
                    high = std::max(high, channel(middle[near], shift));
                }
                there = there && channel(color, shift) >= low - 2 && channel(color, shift) <= high + 2;
            }
            if (there) continue;
            ++strange;
            strangest = std::max(strangest, off);
        }
    }

    /**
     * @return how much brighter or darker they are on average, the most of a channel
     */
    double leaning() const {
        int64_t most = 0;
        for (const int64_t of_channel : sum) most = std::max(most, std::abs(of_channel));
        return static_cast<double>(most) / pixels;
    }
};

/**
 * @brief from low to high, the same ones with every standard library
 */
double random_number(std::mt19937 *rng, const double low = 0.0, const double high = 1.0) { return low + (high - low) * static_cast<double>((*rng)()) / 4294967296.0; }

/**
 * @brief a panorama whose pixels have nothing to do with each other
 * @param color gets the random numbers
 */
hdr_image_t random_panorama(const uint32_t width, const uint32_t seed, const std::function<vec3d_t(std::mt19937 *)> &color) {
    std::mt19937 rng(seed);
    hdr_image_t panorama;
    panorama.width = width;
    panorama.height = width / 2;
    for (size_t p = 0; p < size_t{width} * panorama.height; ++p) panorama.pixels.push_back(rgbe_pack(to_float(color(&rng))));
    return panorama;
}
vec3d_t any_color(std::mt19937 *rng) {
    const double r = random_number(rng, 0.1), g = random_number(rng, 0.1), b = random_number(rng, 0.1);
    return {r, g, b};
}

struct look_t {
    float yaw, pitch, distance;
};

/**
 * @brief blocks look like pixels computed one by one, whatever is in the panorama and wherever the camera looks
 */
void test_blocks_of_panoramas() {
    const auto dots = [](const double light, const double dot, const uint32_t one_in) {
        return [=](std::mt19937 *rng) { return vec3d_t{1.0, 0.5, 0.25} * ((*rng)() % one_in == 0 ? dot : light); };
    };
    const vec3d_t to_sun = unit({0.3, 0.4, 0.8});
    const struct {
        const char *name;
        hdr_image_t panorama;
        bool smooth; // no neighbours that are very different
    } cases[] = {
        {"stripes", striped_panorama(), true},
        {"the studio", panorama_build(environment_studio_radiance, 512), true},
        {"a sky", panorama_build([&](const vec3f_t d) { return to_float(glowing(to_double(d), to_sun)); }, 1024), true},
        {"faint dots, 64 pixels", random_panorama(64, 31, dots(0.3, 0.303, 7)), true},
        {"faint dots, 256 pixels", random_panorama(256, 32, dots(0.3, 0.303, 7)), true},
        {"faint dots, 1024 pixels", random_panorama(1024, 33, dots(0.3, 0.31, 7)), true},
        {"blurred noise", panorama_blur(random_panorama(256, 34, any_color), 0.2f), true},
        {"noise, 16 pixels", random_panorama(16, 35, any_color), false},
        {"noise, 64 pixels", random_panorama(64, 36, any_color), false},
        {"noise, 256 pixels", random_panorama(256, 37, any_color), false},
        {"noise, 1024 pixels", random_panorama(1024, 38, any_color), false},
        {"noise, 4096 pixels", random_panorama(4096, 39, any_color), false},
        {"bright dots, 256 pixels", random_panorama(256, 40, dots(0.2, 9.0, 40)), false},
        {"bright dots, 2048 pixels", random_panorama(2048, 41, dots(0.2, 9.0, 40)), false},
        {"day and night", panorama_build([](const vec3f_t d) { return d.y > 0.0f ? vec3f_t{3.0f, 1.0f, 0.2f} : vec3f_t{0.02f, 0.1f, 0.3f}; }, 512), false},
    };
    // also where its left and right edge meet, and straight up and down
    const look_t looks[] = {{0.8f, 0.45f, 3.0f}, {3.1415927f, 0.0f, 3.0f}, {0.3f, 1.55f, 3.0f}, {2.0f, -1.55f, 3.0f}, {-2.9f, 1.1f, 1.0f}, {0.0f, -0.2f, 1.0f}};
    renderer_t renderer(1);
    ground_t level;
    level.height = -0.5f;
    level.eye = 1.3f;
    for (const auto &c : cases) {
        for (const ground_t *ground : {static_cast<const ground_t *>(nullptr), static_cast<const ground_t *>(&level)}) {
            differences_t all;
            for (const look_t &look : looks) {
                scene_t scene{&c.panorama};
                scene.camera.yaw = look.yaw;
                scene.camera.pitch = look.pitch;
                scene.camera.distance = look.distance;
                scene.settings.glow = look.pitch < 0.0f ? 0.0f : 0.5f;
                scene.ground = ground;
                all.add(&renderer, scene, 203, 141);
                all.add(&renderer, scene, 37, 40);
            }
            CHECK(c.smooth ? all.worst <= 1 : all.strange == 0 && all.more < 300, "blocks of %s%s: up to %d of 255 off, %d pixels more than 1, %d show something from elsewhere", c.name,
                  ground ? " with a ground" : "", all.worst, all.more, all.strange);
            CHECK(all.leaning() < 0.02, "blocks of %s%s: %.3f of 255 off on average", c.name, ground ? " with a ground" : "", all.leaning());
        }
    }
}

/**
 * @brief soft shadows on the ground whose values have nothing to do with each other
 * @param least of the light, from 0 to 1
 * @param bounced the most light from surfaces, 0 = there is none
 */
soft_shadows_t random_soft_shadows(const float height, const double least, const double bounced, const uint32_t seed) {
    constexpr uint32_t POINTS = 21;
    std::mt19937 rng(seed);
    soft_shadows_t soft;
    soft.ready = true;
    soft.low = {-1.0f, height, -1.0f};
    soft.step = 0.1f;
    std::fill(std::begin(soft.size), std::end(soft.size), POINTS);
    soft.points.assign(size_t{POINTS} * POINTS * POINTS * SOFT_POINT_NUMBERS, 0.0f);
    soft.ground = height;
    soft.squares[0] = {-1.3f, -1.2f, 0.04f, 64};
    soft.squares[1] = {-5.0f, -5.0f, 0.3125f, 33};
    for (const soft_square_t &square : soft.squares) {
        for (uint32_t i = 0; i < square.size * square.size; ++i) {
            const uint32_t x = i % square.size, z = i / square.size, last = square.size - 1;
            const bool border = square.size == 33 && (x == 0 || z == 0 || x == last || z == last);
            soft.ground_light.push_back(border ? uint16_t{65535} : static_cast<uint16_t>(65535.0 * random_number(&rng, least)));
        }
    }
    if (bounced > 0.0) {
        soft.bounced.assign(size_t{POINTS} * POINTS * POINTS * SOFT_BOUNCED_NUMBERS, 0.0f);
        for (size_t i = 0; i < size_t{SOFT_GROUND_BOUNCED_SIZE} * SOFT_GROUND_BOUNCED_SIZE * 4; ++i) soft.ground_bounced.push_back(static_cast<float>(random_number(&rng, 0.0, bounced)));
    }
    return soft;
}

/**
 * @brief the same with all kinds of shadows on the ground, seen from close by, from far away and along it
 */
void test_blocks_of_ground() {
    constexpr uint32_t MAP = 256;
    const hdr_image_t gray = constant_panorama({0.6f, 0.4f, 0.5f});
    ground_t ground;
    ground.height = -0.5f;
    const look_t looks[] = {{0.8f, 0.45f, 3.4f}, {3.0f, 0.1f, 2.0f}, {0.3f, 1.55f, 3.0f}, {2.0f, 1.0f, 1.0f}, {2.1f, 0.3f, 12.0f}, {-2.9f, -0.1f, 2.0f}, {-1.5f, 0.2f, 0.3f}, {-1.5f, 0.2f, 40.0f}};
    renderer_t renderer(1);
    const auto compare = [&](const render_settings_t &settings) {
        differences_t all;
        for (const look_t &look : looks) {
            scene_t scene{&gray};
            scene.settings = settings;
            scene.camera.yaw = look.yaw;
            scene.camera.pitch = look.pitch;
            scene.camera.distance = look.distance;
            scene.ground = &ground;
            all.add(&renderer, scene, 203, 141);
            all.add(&renderer, scene, 640, 360);
        }
        return all;
    };
    const struct {
        const char *name;
        double least, bounced;
    } kinds[] = {{"faint", 0.99, 0.0}, {"weak", 0.9, 0.0}, {"strong", 0.0, 0.0}, {"no", 1.0, 0.01}, {"no", 1.0, 1.0}, {"strong", 0.0, 1.0}};
    for (const auto &kind : kinds) {
        const soft_shadows_t soft = random_soft_shadows(ground.height, kind.least, kind.bounced, 42);
        render_settings_t settings = dark_settings();
        settings.soft_shadows = &soft;
        const differences_t all = compare(settings);
        CHECK(all.worst <= 1, "blocks of ground with %s soft shadows, light from surfaces up to %.2f: %d of 255 off, %d pixels more than 1", kind.name, kind.bounced, all.worst, all.more);
    }

    for (const float disc : {0.0f, 0.04f, 0.25f}) {
        render_settings_t settings = dark_settings();
        settings.lighting.count = 1;
        settings.lighting.lights[0] = {{0.5f, 0.8f, -0.3f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, false, disc};
        shadow_map_t map;
        CHECK(shadow_map_aim(&map, settings.lighting, 0, test_camera(), {0.0f, 0.0f, 0.0f}, 1.2f, MAP), "blocks of ground: no shadow map");
        // things of all sizes and heights
        std::mt19937 rng(43);
        map.depth.assign(size_t{MAP} * MAP, INFINITY);
        map.empty = false;
        for (int i = 0; i < 60; ++i) {
            const uint32_t width = 1 + rng() % (i % 3 == 0 ? 60 : 4), height = 1 + rng() % (i % 5 == 0 ? 60 : 4), left = rng() % (MAP - width), top = rng() % (MAP - height);
            const float depth = static_cast<float>(random_number(&rng, -0.9, 0.3));
            for (uint32_t p = 0; p < width * height; ++p) {
                float &texel = map.depth[size_t{top + p / width} * MAP + left + p % width];
                texel = std::min(texel, depth);
            }
        }
        settings.shadows = &map;
        ground.shadow = {1.0f, 0.5f, 0.7f};
        const differences_t all = compare(settings);
        CHECK(all.worst <= 1, "blocks of ground, light of %.2f: %d of 255 off, %d pixels more than 1", static_cast<double>(disc), all.worst, all.more);
    }
}

/**
 * @brief single pixels of a panorama and single values on the ground that are unlike all others around them. the points of a
 *        block can miss most of one, but the lines between them hardly show less of it
 */
void test_blocks_with_dots() {
    renderer_t renderer(1);
    ground_t ground;
    ground.height = -0.5f;
    const auto compare = [&](const char *name, const hdr_image_t &panorama, const soft_shadows_t *soft, const double from_yaw, const double to_yaw) {
        std::mt19937 rng(47);
        differences_t all;
        for (int i = 0; i < 12; ++i) {
            scene_t scene{&panorama};
            scene.camera.yaw = static_cast<float>(random_number(&rng, from_yaw, to_yaw));
            scene.camera.pitch = static_cast<float>(soft ? random_number(&rng, 0.05, 1.55) : random_number(&rng, -1.55, 1.55));
            scene.camera.distance = static_cast<float>(random_number(&rng, 0.3, 4.0));
            scene.settings.soft_shadows = soft;
            if (soft) scene.ground = &ground;
            all.add(&renderer, scene, 640, 360);
        }
        CHECK(all.strangest <= 12 && all.strange < 60, "blocks with %s: %d pixels more than 1 of 255 off, %d show something from elsewhere, up to %d off", name, all.more, all.strange,
              all.strangest);
    };
    const auto dots = [](const vec3d_t dot, const uint32_t one_in) {
        return [=](std::mt19937 *rng) { return (*rng)() % one_in == 0 ? dot : vec3d_t{0.2, 0.2, 0.2}; };
    };
    compare("dark dots", random_panorama(512, 48, dots({0.0, 0.0, 0.0}, 40)), nullptr, 0.0, 6.28);
    compare("blue dots", random_panorama(512, 49, dots({0.1, 0.2, 0.7}, 40)), nullptr, 0.0, 6.28);
    // where the left and right edge of the panorama meet
    compare("green dots", random_panorama(256, 50, dots({0.2, 9.0, 0.1}, 10)), nullptr, 3.1, 3.2);

    const hdr_image_t gray = constant_panorama({0.6f, 0.4f, 0.5f});
    soft_shadows_t soft = random_soft_shadows(ground.height, 1.0, 0.0, 51);
    std::mt19937 rng(52);
    for (uint32_t i = 0; i < soft.ground_light.size(); ++i) {
        // the border of the wide square stays as it is
        const uint32_t first = soft.squares[0].size * soft.squares[0].size, size = soft.squares[1].size, x = (i - first) % size, z = (i - first) / size;
        const bool border = i >= first && (x == 0 || z == 0 || x == size - 1 || z == size - 1);
        if (rng() % 40 == 0 && !border) soft.ground_light[i] = 0;
    }
    compare("dark dots on the ground", gray, &soft, 0.0, 6.28);
    soft = random_soft_shadows(ground.height, 1.0, 1.0, 53);
    for (size_t i = 0; i < soft.ground_bounced.size(); i += 4) std::fill_n(soft.ground_bounced.begin() + static_cast<ptrdiff_t>(i), 4, rng() % 40 == 0 ? 1.0f : 0.0f);
    compare("bright dots on the ground", gray, &soft, 0.0, 6.28);
}

/**
 * @brief the discs of lights can be anywhere between the points of a block, and smaller than a pixel
 */
void test_blocks_with_discs() {
    renderer_t renderer(1);
    std::mt19937 rng(44);
    differences_t all;
    int bright = 0;
    for (int i = 0; i < 200; ++i) {
        const uint32_t width = 32 + rng() % 40, height = 32 + rng() % 40;
        scene_t scene{&striped_panorama()};
        const view_t view(scene.camera, width, height);
        scene.settings.lighting.count = 1;
        directional_light_t &light = scene.settings.lighting.lights[0];
        light.direction = to_float(view.ray(rng() % width, rng() % height) + view.ray(rng() % width, rng() % height) * random_number(&rng, 0.0, 0.05));
        light.follow_camera = false;
        light.disc = i % 4 == 0 ? 0.0005f : static_cast<float>(random_number(&rng, 0.001, 0.1));
        light.diffuse = {light.disc * light.disc, 0.0f, 0.0f};
        all.add(&renderer, scene, width, height);
        buffers_t with(width, height), without(width, height);
        with.clear();
        scene.draw(&renderer, with);
        scene.settings.lighting.count = 0;
        without.clear();
        scene.draw(&renderer, without);
        bright += !std::equal(with.fb->buffer, with.fb->buffer + size_t{width} * height, without.fb->buffer);
    }
    CHECK(all.worst <= 1 && bright > 170, "blocks with discs: up to %d of 255 off, %d pixels more than 1, %d of 200 pictures have a disc", all.worst, all.more, bright);
}

/**
 * @brief meshes can leave any pixels open. these look as always, the others stay as they are, whatever the size of the picture
 *        and with any number of threads
 */
void test_open_pixels() {
    constexpr color_t KEPT = 0x12345678u;
    const hdr_image_t noise = random_panorama(256, 45, any_color);
    renderer_t one(1), other(3);
    std::mt19937 rng(46);
    int changed = 0, wrong = 0, different = 0;
    for (int i = 0; i < 300; ++i) {
        const bool big = i % 50 == 0;
        const uint32_t width = 1 + rng() % (big ? 300 : 50), height = 1 + rng() % (big ? 300 : 50);
        scene_t scene{&noise};
        buffers_t exact(width, height), got(width, height), again(width, height);
        scene.draw_row_by_row(&one, exact);
        // how many are open changes from place to place
        openrast::clear_buf_FB2(got.fb, KEPT);
        uint32_t part = 0;
        for (size_t p = 0; p < size_t{width} * height; ++p) {
            if (p % 5 == 0) part = rng() % 4;
            got.db->buffer[p] = part == 0 || (part == 1 && rng() % 8 != 0) ? 0.5f : INFINITY;
        }
        std::copy_n(got.fb->buffer, size_t{width} * height, again.fb->buffer);
        std::copy_n(got.db->buffer, size_t{width} * height, again.db->buffer);
        scene.draw(&one, got);
        scene.draw(&other, again);
        for (size_t p = 0; p < size_t{width} * height; ++p) {
            if (got.db->buffer[p] == INFINITY) wrong += color_difference(got.fb->buffer[p], exact.fb->buffer[p]) > 3;
            else changed += got.fb->buffer[p] != KEPT;
            different += got.fb->buffer[p] != again.fb->buffer[p];
        }
    }
    CHECK(changed == 0 && wrong == 0 && different == 0, "open pixels: %d behind a mesh changed, %d others are wrong, %d not the same with 3 threads", changed, wrong, different);
}

// ---- a page: one color behind the meshes ----

/**
 * @brief without shadows it is like clearing with its color, whatever the light is
 */
void test_plain_page() {
    constexpr uint32_t W = 203, H = 141;
    const mesh_t square = make_square(0.6f, 0.4f, {0.9f, 0.2f, 0.1f});
    const mat4f_t model = mat4f_identity();
    constexpr color_t black = 0xFF000000u;
    ground_t ground;
    ground.height = -0.5f;
    renderer_t renderer(3), other(1);
    std::mt19937 rng(54);
    int different = 0;
    for (int i = 0; i < 24; ++i) {
        const camera_t camera = test_camera();
        const color_t page = black | static_cast<uint32_t>(rng() & 0xFFFFFF);
        render_settings_t settings = dark_settings();
        settings.msaa = i % 2 == 0 ? 1 : 4;
        settings.glow = i % 3 == 0 ? 0.5f : 0.0f;
        settings.exposure = static_cast<float>(random_number(&rng, 0.1, 5.0));
        settings.environment_brightness = static_cast<float>(random_number(&rng, 0.0, 2.0));
        settings.environment_turn = static_cast<float>(i);
        // a sun in the middle of the picture
        settings.lighting.count = 1;
        settings.lighting.lights[0] = {to_float(view_t(camera, W, H).ray(W / 2, H / 5)), {3.0f, 3.0f, 3.0f}, {0.0f, 0.0f, 0.0f}, false, 0.2f};
        buffers_t got(W, H), expected(W, H);
        renderer.render_mesh(got.fb, got.db, &square, &model, &camera, &settings, &black);
        renderer.render_plain_background(got.fb, got.db, page, &camera, &settings, i % 4 < 2 ? nullptr : &ground);
        other.render_mesh(expected.fb, expected.db, &square, &model, &camera, &settings, &page);
        different += !std::equal(got.fb->buffer, got.fb->buffer + size_t{W} * H, expected.fb->buffer);
    }
    CHECK(different == 0, "a page: %d of 24 pictures aren't like cleared with its color", different);

    // it goes through linear light, all 256 values have to come back
    const camera_t camera = test_camera();
    const render_settings_t settings = dark_settings();
    int wrong = 0;
    for (uint32_t v = 0; v < 256; ++v) {
        const color_t page = black | v << 16 | (v * 7 & 0xFF) << 8 | (255 - v);
        buffers_t buf(24, 19);
        buf.clear();
        renderer.render_plain_background(buf.fb, buf.db, page, &camera, &settings, &ground);
        wrong += std::count(buf.fb->buffer, buf.fb->buffer + size_t{24} * 19, page) != ptrdiff_t{24} * 19;
    }
    CHECK(wrong == 0, "a page: %d of 256 colors look like another one", wrong);

    // broken settings don't break anything
    buffers_t buf(24, 19);
    buf.clear();
    render_settings_t strange = settings;
    for (const float bad : {NOT_A_NUMBER, INFINITY, -INFINITY, 0.0f, -1.0f, 1e30f}) {
        for (float *value : {&strange.environment_turn, &strange.exposure, &strange.environment_brightness, &ground.height, &ground.eye}) {
            const float kept = *value;
            *value = bad;
            renderer.render_plain_background(buf.fb, buf.db, WHITE, &camera, &strange, &ground);
            *value = kept;
        }
    }
    CHECK(std::all_of(buf.db->buffer, buf.db->buffer + size_t{24} * 19, [](const float d) { return d == INFINITY; }), "a page: it writes depth");
}

/**
 * @brief the shadows on it are those on the ground of a panorama that has this color, and so is the light of the surfaces around
 *        there. that is too bright at night, because nobody sees that a page is dark: it can only be as many times as bright as under
 *        light that makes white things look white
 */
void test_page_with_shadows() {
    constexpr uint32_t W = 320, H = 200;
    const vec3d_t light = {0.5, 0.25, 0.125};
    const hdr_image_t panorama = constant_panorama(to_float(light));
    ground_t ground;
    ground.height = -0.5f;
    renderer_t renderer(1), other(4);
    const soft_shadows_t soft = random_soft_shadows(ground.height, 0.0, 0.8, 55);
    const auto environment = [](const float v) { return environment_build([v](vec3f_t) -> vec3f_t { return {v, v, v}; }, 16); };
    const environment_t day = environment(1.5f), dusk = environment(0.5f), night = environment(0.01f);

    scene_t scene{nullptr};
    scene.ground = &ground;
    scene.page = to_argb(light);
    scene.settings.soft_shadows = &soft;
    scene.settings.environment = &day;
    scene.settings.lighting.count = 1;
    scene.settings.lighting.lights[0] = {{0.5f, 0.8f, -0.3f}, {1.0f, 0.5f, 0.2f}, {0.0f, 0.0f, 0.0f}, false, 0.1f};
    shadow_map_t map;
    CHECK(shadow_map_aim(&map, scene.settings.lighting, 0, scene.camera, {0.0f, 0.0f, 0.0f}, 1.2f, 256), "a page: no shadow map");
    const mesh_t square = make_square(0.5f, 0.3f, {0.5f, 0.5f, 0.5f});
    const mat4f_t model = mat4f_identity();
    renderer.render_shadow_map(&map, &square, &model);
    scene.settings.shadows = &map;

    const auto draw = [&](const scene_t &s, renderer_t *with, buffers_t *out) {
        out->clear();
        s.draw(with, *out);
    };
    const auto compare = [&](const buffers_t &a, const buffers_t &b, const int brightest = 255) {
        int worst = 0;
        for (size_t p = 0; p < size_t{W} * H; ++p) {
            const uint32_t color = a.fb->buffer[p];
            if (std::max({channel(color, 16), channel(color, 8), channel(color, 0)}) <= brightest) worst = std::max(worst, color_difference(color, b.fb->buffer[p]));
        }
        return worst;
    };
    buffers_t got(W, H), expected(W, H), again(W, H);
    draw(scene, &renderer, &got);
    draw(scene, &other, &again);
    CHECK(std::equal(got.fb->buffer, got.fb->buffer + size_t{W} * H, again.fb->buffer), "a page with shadows: not the same with 4 threads");
    int changed = 0;
    for (size_t p = 0; p < size_t{W} * H; ++p) changed += got.fb->buffer[p] != scene.page;
    scene_t on_panorama = scene;
    on_panorama.panorama = &panorama;
    // the sun is on the panorama, not on a page. the shadow map stays its own
    on_panorama.settings.lighting.lights[0].disc = 0.0f;
    draw(on_panorama, &renderer, &expected);
    const int by_day = compare(got, expected);
    CHECK(by_day <= 1 && changed > 20000, "a page with shadows: %d of 255 off from a panorama of its color, %d pixels show some", by_day, changed);
    differences_t all;
    all.add(&renderer, scene, W, H);
    CHECK(all.worst <= 1, "a page with shadows: blocks are %d of 255 off", all.worst);

    // without the sun, and twice the exposure: then a light of 0.5 makes things white. down to that it is like on a panorama
    scene.settings.shadows = nullptr;
    scene.settings.lighting.count = 0;
    scene.settings.exposure = 2.0f;
    scene.settings.environment = &dusk;
    draw(scene, &renderer, &expected);
    on_panorama = scene;
    const hdr_image_t half_as_bright = constant_panorama(to_float(light * 0.5));
    on_panorama.panorama = &half_as_bright;
    draw(on_panorama, &renderer, &got);
    // only the panorama has a tone mapping, for what is brighter
    CHECK(compare(expected, got, 220) <= 1 && compare(expected, got) > 10, "a page at dusk: %d of 255 off from a panorama of its color, %d where it is bright", compare(expected, got, 220), compare(expected, got));
    scene.settings.environment = on_panorama.settings.environment = &night;
    draw(on_panorama, &renderer, &got);
    CHECK(compare(got, expected) > 100, "a panorama at night: the light of surfaces only makes %d of 255 more than at dusk", compare(got, expected));
    draw(scene, &renderer, &got);
    CHECK(compare(got, expected) == 0, "a page at night: up to %d of 255 off from dusk", compare(got, expected));
    scene.settings.environment = &day;
    draw(scene, &renderer, &got);
    CHECK(compare(got, expected) > 20, "a page: the light of surfaces only makes %d of 255 more at dusk than by day", compare(got, expected));
}

/**
 * @brief the ground of a page goes over into its color toward the borders of the picture, and stays as it is further inside
 */
void test_page_fades(const uint32_t w, const uint32_t h, const float fade) {
    ground_t ground;
    ground.height = -0.5f;
    renderer_t renderer(1), other(3);
    const soft_shadows_t soft = random_soft_shadows(ground.height, 0.0, 0.8, 55);
    scene_t scene{nullptr};
    scene.ground = &ground;
    scene.page = 0xFFE0C0A0u;
    scene.settings.soft_shadows = &soft;
    scene.camera.pitch = 1.2f; // there is ground everywhere
    const auto draw = [&](renderer_t *with, buffers_t *out) {
        out->clear();
        scene.draw(with, *out);
    };
    buffers_t whole(w, h), faded(w, h), again(w, h);
    draw(&renderer, &whole);
    ground.fade = fade;
    draw(&renderer, &faded);
    draw(&other, &again);
    CHECK(std::equal(faded.fb->buffer, faded.fb->buffer + size_t{w} * h, again.fb->buffer), "a page that fades, %u x %u: not the same with 3 threads", w, h);

    const double wide = std::min(static_cast<double>(fade), 0.5) * std::min(w, h);
    const auto left = [wide](const uint32_t at, const uint32_t size) {
        const double t = std::min((std::min(at, size - 1 - at) + 0.5) / wide, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };
    double worst = 0.0;
    int inside = 0, changed_inside = 0, shown = 0, at_border = 0;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t before = whole.fb->buffer[size_t{y} * w + x], after = faded.fb->buffer[size_t{y} * w + x];
            const double share = left(x, w) * left(y, h);
            for (const int shift : {0, 8, 16}) {
                const double page = channel(scene.page, shift);
                worst = std::max(worst, std::fabs(page + (channel(before, shift) - page) * share - channel(after, shift)));
            }
            shown += before != scene.page;
            inside += share == 1.0;
            changed_inside += share == 1.0 && before != after;
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1) at_border = std::max(at_border, color_difference(after, scene.page));
        }
    }
    CHECK(worst <= 0.51 && changed_inside == 0 && shown > static_cast<int>(w * h / 2), "a page that fades, %u x %u: %.2f of 255 off, %d of %d pixels inside changed, %d show something", w, h, worst,
          changed_inside, inside, shown);
    CHECK(at_border <= (wide > 10.0 ? 1 : 40), "a page that fades, %u x %u: the border is %d of 255 off from the page", w, h, at_border);

    // a panorama doesn't, there is nothing it could fade into
    const hdr_image_t panorama = constant_panorama({0.5f, 0.5f, 0.5f});
    scene.panorama = &panorama;
    draw(&renderer, &faded);
    ground.fade = 0.0f;
    draw(&renderer, &whole);
    CHECK(std::equal(faded.fb->buffer, faded.fb->buffer + size_t{w} * h, whole.fb->buffer), "a panorama fades, %u x %u", w, h);
}

} // namespace

void run_background_tests() {
    test_angles();
    test_rgbe_pack();
    test_panorama_lookup();
    test_panorama_blur();
    test_panorama_add_disc();
    test_panorama_take_sun();
    test_directions(320, 200, 4, 0.0, 1);
    test_directions(133, 70, 2, 2.4, 1);
    test_directions(23, 17, 1, -0.7, 1);
    test_directions(7, 5, 1, 0.3, 4);
    for (const uint8_t samples : {uint8_t{1}, uint8_t{4}}) {
        test_behind_meshes(203, 141, 1, samples);
        test_behind_meshes(203, 141, 4, samples);
        test_behind_meshes(16, 9, 2, samples);
    }
    test_ground_shadow(0.0, 1);
    test_ground_shadow(-1.3, 4);
    test_ground_eye(0.0);
    test_ground_eye(2.0);
    test_discs();
    test_settings();
    test_blocks_of_panoramas();
    test_blocks_of_ground();
    test_blocks_with_dots();
    test_blocks_with_discs();
    test_open_pixels();
    test_plain_page();
    test_page_with_shadows();
    test_page_fades(320, 200, 0.25f);
    test_page_fades(133, 171, 0.1f);
    test_page_fades(61, 35, 9.0f); // only half of it can
}
