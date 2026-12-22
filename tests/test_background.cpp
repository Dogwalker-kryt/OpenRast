/**
 * Tests for what is behind the meshes: building, blurring and looking up panoramas, and renderer_t::render_background()
 * against pictures computed in double: where every pixel looks, the ground with the shadows on it, the discs of lights,
 * msaa, and that the meshes stay in front of it.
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
        CHECK(found == 18 && worst_light < 0.03 && worst_place < 0.3 && worst_disc < 0.1 && worst_left < 0.55,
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
}
