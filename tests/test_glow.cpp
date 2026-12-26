/**
 * Tests for the glow around what is too bright for the screen: how bright a pixel is has to survive in it, the way back
 * through the tone mapping, the shape of the glow against bell curves computed in double, that it has no direction and leaves
 * everything else as it is, and renderer_t::render_glow() with and without msaa, on one thread and on several.
 */

#include "../src/render/glow.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/panorama.hpp"
#include "../src/render/pbr.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/renderer_detail.hpp"
#include "../src/render/thread_pool.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {

float first(const __m256 v) { return _mm256_cvtss_f32(v); }

/**
 * @brief how bright a pixel says it is
 */
double brightness(const color_t pixel) { return static_cast<double>(first(brightness_of(_mm256_set1_epi32(static_cast<int>(pixel))))); }

/**
 * @brief a channel of a pixel as linear light
 */
double linear(const color_t pixel, const int shift) { return static_cast<double>(first(srgb_to_linear(_mm256_set1_ps(static_cast<float>(pixel >> shift & 0xFF) / 255.0f)))); }

int biggest_change(const color_t a, const color_t b) {
    int biggest = 0;
    for (const int shift : {0, 8, 16}) biggest = std::max(biggest, std::abs(static_cast<int>(a >> shift & 0xFF) - static_cast<int>(b >> shift & 0xFF)));
    return biggest;
}

/**
 * @brief a picture of colors that aren't too bright
 */
std::vector<color_t> random_picture(const uint32_t width, const uint32_t height, std::mt19937 &rng) {
    std::vector<color_t> picture(static_cast<size_t>(width) * height);
    for (color_t &p : picture) p = 0xFF000000u | (rng() & 0x00FFFFFFu);
    return picture;
}

// ---- how bright a pixel is ----

void test_brightness() {
    double worst = 0.0;
    int wrong = 0;
    for (int i = 0; i < 13333; ++i) {
        const float peak = 0.003f * static_cast<float>(i);
        const color_t pixel = static_cast<color_t>(_mm256_cvtsi256_si32(keep_brightness(_mm256_set1_epi32(static_cast<int>(0xFF123456u)), _mm256_set1_ps(peak), _mm256_set1_epi32(-1))));
        wrong += (pixel & 0x00FFFFFFu) != 0x00123456u || (peak <= 1.0f) != ((pixel >> 24) == 255 && peak < 1.02f);
        const double expected = std::clamp(static_cast<double>(peak), 1.0, 15.9);
        worst = std::max(worst, std::fabs(brightness(pixel) - expected) / expected);
    }
    // straight lines between the powers of 2: a step is at most 1 / 64 of the smaller one
    CHECK(worst < 0.017, "how bright a pixel is: up to %.4f of it off", worst);
    CHECK(wrong < 8, "how bright a pixel is: %d pixels have another color or the wrong ones count as too bright", wrong);

    const __m256i pixels = _mm256_set1_epi32(static_cast<int>(0xFF123456u));
    const auto kept = [&](const float peak, const int on) { return static_cast<color_t>(_mm256_cvtsi256_si32(keep_brightness(pixels, _mm256_set1_ps(peak), _mm256_set1_epi32(on)))); };
    CHECK(kept(1.0f, -1) == 0xFF123456u && kept(INFINITY, -1) == 0x00123456u && kept(9.0f, 0) == 0xFF123456u, "1, infinity, and 9 when nobody asked: %08x %08x %08x",
          kept(1.0f, -1), kept(INFINITY, -1), kept(9.0f, 0));

    for (int lane = 0; lane < 8; ++lane) {
        alignas(32) color_t eight[8];
        std::fill_n(eight, 8, 0xFFFFFFFFu);
        const bool none = any_too_bright(_mm256_load_si256(reinterpret_cast<const __m256i *>(eight)));
        eight[lane] = 0xFE000000u;
        CHECK(!none && any_too_bright(_mm256_load_si256(reinterpret_cast<const __m256i *>(eight))), "one of 8 pixels is too bright, lane %d: not found", lane);
    }
}

// ---- the way back through the tone mapping ----

void test_tone_map_back() {
    std::mt19937 rng(65);
    std::uniform_real_distribution<float> share(0.0f, 1.0f), exponent(std::log2(TONE_START), 7.0f);
    double worst = 0.0, worst_peak = 0.0;
    for (int i = 0; i < 20000; ++i) {
        float c[3] = {share(rng), share(rng), share(rng)};
        const float peak = std::exp2(exponent(rng)), scale = peak / std::max({c[0], c[1], c[2]});
        for (float &v : c) v *= scale;
        const rgb8_t shown = tone_map<false>({_mm256_set1_ps(c[0]), _mm256_set1_ps(c[1]), _mm256_set1_ps(c[2])});
        const rgb8_t back = tone_map_back(shown, _mm256_set1_ps(peak));
        const float got[3] = {first(back.r), first(back.g), first(back.b)};
        for (int k = 0; k < 3; ++k) worst = std::max(worst, static_cast<double>(std::fabs(got[k] - c[k]) / peak));
        const float brightest = first(_mm256_max_ps(shown.r, _mm256_max_ps(shown.g, shown.b)));
        worst_peak = std::max(worst_peak, static_cast<double>(std::fabs(first(tone_peak_back(_mm256_set1_ps(brightest))) - peak) / peak));
    }
    CHECK(worst < 2e-4 && worst_peak < 2e-3, "the way back through the tone mapping: up to %.6f off, and %.6f for the brightest channel", worst, worst_peak);
}

// ---- the picture ----

/**
 * @brief what the glow of a single pixel should look like: bell curves, each twice as wide as the one before
 */
struct bells_t {
    std::vector<double> widths, shares;

    explicit bells_t(const double height) {
        constexpr double LOW = 0.003, HIGH = 0.12, FALL = 0.6;
        double all = 0.0;
        for (int i = 0;; ++i) {
            const double width = 4.0 * std::sqrt(0.5) * std::exp2(i);
            const double from = i == 0 ? LOW : std::max(width / height * std::sqrt(0.5), LOW), to = std::min(width / height * std::sqrt(2.0), HIGH);
            if (i > 0 && from >= to) break;
            widths.push_back(width);
            shares.push_back(to > from ? std::pow(from, -FALL) - std::pow(to, -FALL) : 0.0);
            all += shares.back();
        }
        for (double &s : shares) s /= all;
    }

    double at(const double squared) const {
        double sum = 0.0;
        for (size_t i = 0; i < widths.size(); ++i) {
            const double v = widths[i] * widths[i];
            sum += shares[i] * std::exp(-0.5 * squared / v) / (2.0 * 3.14159265358979323846 * v);
        }
        return sum;
    }
};

void test_shape() {
    thread_pool_t pool(2);
    glow_buffers_t buffers;
    for (const uint32_t height : {240u, 1000u}) {
        const uint32_t width = height * 5 / 4;
        const bells_t bells(height);
        const int last_x = static_cast<int>(width) - 1, last_y = static_cast<int>(height) - 1, middle_x = last_x / 2, middle_y = last_y / 2;
        double worst = 0.0, worst_sum = 0.0, worst_middle = 0.0;
        // in the middle the texels of the smaller pictures lie differently around every one of these
        const int places[][2] = {{middle_x, middle_y}, {middle_x + 1, middle_y + 3}, {middle_x + 2, middle_y + 6}, {middle_x + 3, middle_y + 9}, {middle_x + 5, middle_y + 15},
                                 {middle_x + 11, middle_y + 1}, {middle_x + 22, middle_y + 2}, {middle_x + 37, middle_y + 15}, {0, middle_y}, {last_x, middle_y}, {middle_x, 0}, {middle_x, last_y}, {0, 0}};
        for (size_t place = 0; place < std::size(places); ++place) {
            const int at_x = places[place][0], at_y = places[place][1], channel = static_cast<int>(place % 3) * 8;
            const size_t at = static_cast<size_t>(at_y) * width + static_cast<size_t>(at_x);
            std::vector<color_t> picture(static_cast<size_t>(width) * height, BLACK);
            picture[at] = 0x00FFFFFF;
            add_glow(picture.data(), width, height, 1.0f, &pool, &buffers);
            double sum = 0.0, sum_x = 0.0, sum_y = 0.0, expected_sum = 0.0, expected_x = 0.0, expected_y = 0.0, distances = 0.0;
            for (int y = 0; y <= last_y; ++y) {
                for (int x = 0; x <= last_x; ++x) {
                    const size_t i = static_cast<size_t>(y) * width + static_cast<size_t>(x);
                    if (i == at) continue;
                    const double got = linear(picture[i], channel);
                    const double expected = (brightness(0) - 1.0) * bells.at((x - at_x) * (x - at_x) + (y - at_y) * (y - at_y));
                    worst = std::max(worst, std::fabs(got - expected) / ((brightness(0) - 1.0) * bells.at(0.0)));
                    // a lot of the light far away is less than the darkest color
                    const double shown = linear(to_argb({expected, expected, expected}), channel);
                    sum += got;
                    sum_x += got * (x - at_x);
                    sum_y += got * (y - at_y);
                    expected_sum += shown;
                    expected_x += shown * (x - at_x);
                    expected_y += shown * (y - at_y);
                    distances += shown * std::hypot(x - at_x, y - at_y);
                }
            }
            worst_sum = std::max(worst_sum, std::fabs(sum / expected_sum - 1.0));
            worst_middle = std::max(worst_middle, std::hypot(sum_x / sum - expected_x / expected_sum, sum_y / sum - expected_y / expected_sum) / (distances / expected_sum));
        }
        CHECK(worst < 0.22 && worst_sum < 0.05 && worst_middle < 0.05,
              "glow of a pixel, %u high: up to %.3f of its brightest value off, %.3f of the light is missing or too much, its middle is off by %.3f of how far the light gets",
              height, worst, worst_sum, worst_middle);
    }
}

void test_sizes() {
    thread_pool_t pool(1);
    glow_buffers_t buffers;
    std::mt19937 rng(66);
    int not_opaque = 0, darker = 0, not_brighter = 0;
    const auto run = [&](const uint32_t width, const uint32_t height) {
        std::vector<color_t> picture = random_picture(width, height, rng);
        const size_t bright = rng() % picture.size();
        picture[bright] = 0x20FFFFFFu;
        const std::vector<color_t> before = picture;
        // right behind the picture is what it must not touch
        picture.resize(picture.size() + 16, 0x12345678u);
        add_glow(picture.data(), width, height, 0.5f, &pool, &buffers);
        for (size_t i = 0; i < before.size(); ++i) {
            not_opaque += (picture[i] >> 24) != 255;
            // more red can take a bit of the other channels away, but nothing gets darker
            const auto peak = [](const color_t p) { return std::max({p >> 16 & 0xFF, p >> 8 & 0xFF, p & 0xFF}); };
            darker += peak(picture[i]) + 1 < peak(before[i]);
        }
        for (size_t i = before.size(); i < picture.size(); ++i) not_opaque += picture[i] != 0x12345678u;
        if (before.size() > 1) {
            const size_t beside = bright % width + 1 < width ? bright + 1 : bright % width > 0 ? bright - 1 : bright >= width ? bright - width : bright + width;
            const auto sum = [](const color_t p) { return (p >> 16 & 0xFF) + (p >> 8 & 0xFF) + (p & 0xFF); };
            not_brighter += std::max({before[beside] >> 16 & 0xFF, before[beside] >> 8 & 0xFF, before[beside] & 0xFF}) < 180 && sum(picture[beside]) <= sum(before[beside]);
        }
    };
    for (uint32_t width = 1; width <= 35; ++width) {
        for (uint32_t height = 1; height <= 35; ++height) run(width, height);
    }
    for (const uint32_t size : {63u, 64u, 65u, 127u, 129u, 255u, 257u}) {
        run(size, 3);
        run(3, size);
        run(size, 65);
    }
    CHECK(not_opaque == 0 && darker == 0 && not_brighter == 0, "glow in small pictures: %d pixels aren't opaque or behind the picture, %d got darker, %d next to a bright one not brighter",
          not_opaque, darker, not_brighter);
}

/**
 * @brief the glow has no direction: a picture that is mirrored or turned glows as before, also at its edges
 */
void test_mirrored() {
    thread_pool_t pool(2);
    glow_buffers_t buffers;
    std::mt19937 rng(69);
    constexpr uint32_t SIZE = 256; // every level of the glow has a whole number of texels
    std::vector<color_t> picture(static_cast<size_t>(SIZE) * SIZE, BLACK);
    // in the middle, and close to the edges
    for (int i = 0; i < 24; ++i) {
        const uint32_t x = i % 3 == 0 ? rng() % 6 : rng() % SIZE, y = i % 3 == 1 ? SIZE - 1 - rng() % 6 : rng() % SIZE;
        picture[static_cast<size_t>(y) * SIZE + x] = (rng() & 0x00FFFFFFu) | 0x000000FFu << (i % 3 * 8);
    }
    const auto turned = [](const std::vector<color_t> &from, const int how) {
        std::vector<color_t> out(from.size());
        for (uint32_t y = 0; y < SIZE; ++y) {
            for (uint32_t x = 0; x < SIZE; ++x) {
                const uint32_t to_x = how == 0 ? SIZE - 1 - x : how == 1 ? x : y, to_y = how == 0 ? y : how == 1 ? SIZE - 1 - y : x;
                out[static_cast<size_t>(to_y) * SIZE + to_x] = from[static_cast<size_t>(y) * SIZE + x];
            }
        }
        return out;
    };
    std::vector<color_t> expected = picture;
    add_glow(expected.data(), SIZE, SIZE, 1.0f, &pool, &buffers);
    for (int how = 0; how < 3; ++how) {
        std::vector<color_t> other = turned(picture, how);
        add_glow(other.data(), SIZE, SIZE, 1.0f, &pool, &buffers);
        other = turned(other, how);
        int worst = 0, different = 0;
        for (size_t i = 0; i < other.size(); ++i) {
            const int change = biggest_change(other[i], expected[i]);
            worst = std::max(worst, change);
            different += change > 0;
        }
        CHECK(worst <= 1 && different < 300, "glow of a picture %s: up to %d off, %d pixels", how == 0 ? "with left and right swapped" : how == 1 ? "upside down" : "with rows for columns", worst, different);
    }
}

/**
 * @brief what isn't too bright stays as it is, and where hardly any light gets to nearly so. any color, also those that the tone
 *        mapping never makes
 */
void test_nothing_else() {
    thread_pool_t pool(2);
    glow_buffers_t buffers;
    std::mt19937 rng(67);
    std::vector<color_t> picture = random_picture(301, 199, rng);
    for (size_t i = 0; i < picture.size(); i += 3) picture[i] = 0xFF000000u | (i % 2 == 0 ? 0xFF00FFu : 0x0000FFu) << (i % 5);
    const std::vector<color_t> before = picture;
    add_glow(picture.data(), 301, 199, 1.0f, &pool, &buffers);
    CHECK(picture == before, "a picture without anything too bright isn't the same anymore");

    // light that is about as much as the least one that counts
    int worst = 0;
    picture = before;
    picture[301 * 99 + 150] &= 0x00FFFFFFu;
    add_glow(picture.data(), 301, 199, 0.002f, &pool, &buffers);
    for (size_t i = 0; i < picture.size(); ++i) worst = std::max(worst, biggest_change(picture[i], before[i]));
    CHECK(worst <= 2, "very little light changes a color by %d", worst);

    // even less: only the byte that says how bright a pixel is changes
    picture = before;
    for (size_t i = 0; i < picture.size(); i += 7) picture[i] -= 1u << 24;
    add_glow(picture.data(), 301, 199, 1e-4f, &pool, &buffers);
    CHECK(picture == before, "hardly any light changes a picture, or its pixels aren't opaque afterwards");
}

/**
 * @brief the buffers are used again and again, what the last picture left there must not show up in the next one
 */
void test_old_buffers() {
    thread_pool_t pool(2);
    std::mt19937 rng(70);
    int different = 0;
    for (int run = 0; run < 30; ++run) {
        const uint32_t width = 1 + rng() % 200, height = 1 + rng() % 200;
        std::vector<color_t> picture = random_picture(width, height, rng);
        for (int i = 0; i < 5; ++i) picture[rng() % picture.size()] = 0x00FFFFFFu;
        std::vector<color_t> again = picture;
        glow_buffers_t buffers;
        add_glow(picture.data(), width, height, 0.5f, &pool, &buffers);
        for (std::vector<float> *numbers : {&buffers.texels, &buffers.between, &buffers.lines}) std::fill(numbers->begin(), numbers->end(), 1e6f);
        for (std::vector<uint8_t> *bytes : {&buffers.found, &buffers.lit}) std::fill(bytes->begin(), bytes->end(), uint8_t{255});
        add_glow(again.data(), width, height, 0.5f, &pool, &buffers);
        different += again != picture;
    }
    CHECK(different == 0, "%d of 30 pictures are other ones when something is left in the buffers", different);
}

void test_threads() {
    std::mt19937 rng(68);
    thread_pool_t one(1), three(3), eight(8);
    glow_buffers_t buffers[3];
    for (int run = 0; run < 12; ++run) {
        const uint32_t width = 20 + rng() % 400, height = 20 + rng() % 400;
        std::vector<color_t> expected = random_picture(width, height, rng);
        for (int i = 0; i < 40; ++i) {
            const uint32_t from = static_cast<uint32_t>(rng() % expected.size()), count = 1 + rng() % 40;
            for (uint32_t k = from; k < std::min<size_t>(from + count, expected.size()); ++k) expected[k] = (expected[k] & 0x00FFFFFFu) | (rng() & 0xFF000000u);
        }
        std::vector<color_t> second = expected, third = expected;
        add_glow(expected.data(), width, height, 0.3f, &one, &buffers[0]);
        add_glow(second.data(), width, height, 0.3f, &three, &buffers[1]);
        add_glow(third.data(), width, height, 0.3f, &eight, &buffers[2]);
        CHECK(second == expected && third == expected, "glow in %u x %u: 3 or 8 threads make another picture than one", width, height);
    }
}

// ---- the renderer ----

/**
 * @brief a lamp: a rectangle in front of the camera of facing_camera() that glows
 * @param light how much light it gives off, 1 = as bright as the screen gets
 */
mesh_t make_lamp(const float x0, const float x1, const float y0, const float y1, const vec3f_t light) {
    mesh_t mesh;
    mesh.positions = {{x0, y0, 0.0f}, {x1, y0, 0.0f}, {x1, y1, 0.0f}, {x0, y1, 0.0f}};
    mesh.normals.assign(4, {0.0f, 0.0f, 1.0f});
    mesh.indexes = {0, 1, 2, 0, 2, 3};
    mesh.face_normals.assign(2, {0.0f, 0.0f, 1.0f});
    mesh.uniform_rgb = {0.0f, 0.0f, 0.0f};
    surface_t surface;
    surface.roughness = 1.0f;
    surface.emissive = light;
    mesh.surfaces = {surface};
    return mesh;
}

camera_t facing_camera() {
    camera_t camera;
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;
    camera.distance = 1.0f / std::tan(camera.fov_y * 0.5f); // y from -1 to 1 is the height of the picture
    return camera;
}

render_settings_t dark_settings(const float glow, const uint8_t msaa) {
    static const environment_t black = [] { return environment_build([](vec3f_t) -> vec3f_t { return {0.0f, 0.0f, 0.0f}; }); }();
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    settings.lighting.count = 0;
    settings.environment = &black;
    settings.glow = glow;
    settings.msaa = msaa;
    return settings;
}

void test_lamp() {
    const camera_t camera = facing_camera();
    const mat4f_t identity = mat4f_identity();
    const color_t clear = BLACK;
    renderer_t renderer(2);
    for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
        buffers_t plain(240, 160), glowing(240, 160);
        const mesh_t lamp = make_lamp(-0.25f, 0.25f, -0.25f, 0.25f, {4.0f, 0.4f, 0.0f});
        render_settings_t settings = dark_settings(0.0f, msaa);
        renderer.render_mesh(plain.fb, plain.db, &lamp, &identity, &camera, &settings, &clear);
        renderer.render_glow(plain.fb, &settings);
        settings.glow = 0.3f;
        renderer.render_mesh(glowing.fb, glowing.db, &lamp, &identity, &camera, &settings, &clear);

        int other_colors = 0, not_opaque = 0, wrong_brightness = 0;
        const size_t pixels = static_cast<size_t>(240) * 160, middle = 240 * 80 + 120;
        for (size_t i = 0; i < pixels; ++i) {
            other_colors += (plain.fb->buffer[i] & 0x00FFFFFFu) != (glowing.fb->buffer[i] & 0x00FFFFFFu);
            not_opaque += (plain.fb->buffer[i] >> 24) != 255;
            const bool lit = (plain.fb->buffer[i] & 0x00FFFFFFu) != 0;
            wrong_brightness += lit ? std::fabs(brightness(glowing.fb->buffer[i]) - 4.0) > 0.07 : (glowing.fb->buffer[i] >> 24) != 255;
        }
        CHECK(other_colors == 0 && not_opaque == 0 && wrong_brightness == 0,
              "a lamp, msaa %d: before render_glow() %d pixels have another color with glow than without, %d aren't opaque without, %d don't know how bright they are", msaa, other_colors,
              not_opaque, wrong_brightness);

        renderer.render_glow(glowing.fb, &settings);
        // beside the lamp there is light in its color, less and less of it further away
        const color_t near = glowing.fb->buffer[middle + 24], far = glowing.fb->buffer[middle + 60];
        CHECK((plain.fb->buffer[middle + 24] & 0x00FFFFFFu) == 0 && linear(near, 16) > 0.05 && linear(far, 16) > 0.0 && linear(near, 16) > 5.0 * linear(far, 16),
              "a lamp, msaa %d: light beside it %08x and %08x", msaa, near, far);
        CHECK(std::fabs(linear(near, 8) / linear(near, 16) - 0.1) < 0.03 && (near & 0xFF) <= 4, "a lamp, msaa %d: the light beside it has the color %08x", msaa, near);
        CHECK(linear(glowing.fb->buffer[middle], 8) > linear(plain.fb->buffer[middle], 8), "a lamp, msaa %d: it doesn't get brighter itself", msaa);
    }
}

/**
 * @brief how bright something is in the picture counts, twice the exposure does as much as twice the light. light that isn't
 *        a number is none, and more than all of the light can't get anywhere
 */
void test_what_is_bright() {
    const camera_t camera = facing_camera();
    const mat4f_t identity = mat4f_identity();
    const color_t clear = BLACK;
    renderer_t renderer(1);
    buffers_t longer(64, 64), brighter(64, 64), broken(64, 64);
    render_settings_t settings = dark_settings(0.3f, 1);
    const mesh_t bright = make_lamp(-0.5f, 0.5f, -0.5f, 0.5f, {6.0f, 2.0f, 1.0f}), darker = make_lamp(-0.5f, 0.5f, -0.5f, 0.5f, {3.0f, 1.0f, 0.5f});
    renderer.render_mesh(brighter.fb, brighter.db, &bright, &identity, &camera, &settings, &clear);
    settings.exposure = 2.0f;
    renderer.render_mesh(longer.fb, longer.db, &darker, &identity, &camera, &settings, &clear);
    CHECK(std::memcmp(brighter.fb->buffer, longer.fb->buffer, 64 * 64 * sizeof(color_t)) == 0 && brightness(longer.fb->buffer[64 * 32 + 32]) > 5.9,
          "twice the exposure: a lamp is %08x, one twice as bright %08x", longer.fb->buffer[64 * 32 + 32], brighter.fb->buffer[64 * 32 + 32]);

    for (int channel = 0; channel < 3; ++channel) {
        const mesh_t lamp = make_lamp(-0.5f, 0.5f, -0.5f, 0.5f, {channel == 0 ? NAN : 0.4f, channel == 1 ? NAN : 0.4f, channel == 2 ? NAN : 0.4f});
        renderer.render_mesh(broken.fb, broken.db, &lamp, &identity, &camera, &settings, &clear);
        int not_opaque = 0;
        for (size_t i = 0; i < 64 * 64; ++i) not_opaque += (broken.fb->buffer[i] >> 24) != 255;
        CHECK(not_opaque == 0, "channel %d of the light isn't a number: %d pixels say that they are too bright", channel, not_opaque);
    }

    render_settings_t most = settings, more = settings;
    most.glow = 1.0f;
    more.glow = 5.0f;
    std::memcpy(brighter.fb->buffer, longer.fb->buffer, 64 * 64 * sizeof(color_t));
    renderer.render_glow(brighter.fb, &most);
    renderer.render_glow(longer.fb, &more);
    CHECK(std::memcmp(brighter.fb->buffer, longer.fb->buffer, 64 * 64 * sizeof(color_t)) == 0, "a glow of 5 is another one than 1");
}

/**
 * @brief a line that covers 1, 2, 3 or 4 samples of its pixels gives off a quarter to all of the light of a row of pixels
 */
void test_thin_lamp() {
    const camera_t camera = facing_camera();
    const mat4f_t identity = mat4f_identity();
    const color_t clear = BLACK;
    renderer_t renderer(1);
    const render_settings_t settings = dark_settings(1.0f, 4);
    double light[5] = {}, green[5] = {};
    for (int covered = 1; covered <= 4; ++covered) {
        buffers_t buf(256, 256);
        // the samples of a row lie 1 / 8, 3 / 8, 5 / 8 and 7 / 8 of a pixel below its upper side
        const float top = 1.0f - 2.0f * 128.0f / 256.0f, pixel = 2.0f / 256.0f;
        const mesh_t lamp = make_lamp(-0.5f, 0.5f, top - pixel * static_cast<float>(covered) / 4.0f, top, {6.0f, 1.5f, 0.0f});
        renderer.render_mesh(buf.fb, buf.db, &lamp, &identity, &camera, &settings, &clear);
        std::vector<color_t> before(buf.fb->buffer, buf.fb->buffer + 256 * 256);
        renderer.render_glow(buf.fb, &settings);
        for (size_t i = 0; i < before.size(); ++i) {
            if ((before[i] & 0x00FFFFFFu) != 0) continue;
            light[covered] += linear(buf.fb->buffer[i], 16);
            green[covered] += linear(buf.fb->buffer[i], 8);
        }
    }
    for (int covered = 1; covered < 4; ++covered) {
        const double share = light[covered] / light[4], expected = covered / 4.0;
        CHECK(std::fabs(share / expected - 1.0) < 0.06, "a line that covers %d of 4 samples: %.3f of the light", covered, share);
        CHECK(std::fabs(green[covered] / light[covered] - 0.25) < 0.05, "a line that covers %d of 4 samples: the light has another color, %.3f of its red is green", covered, green[covered] / light[covered]);
    }
}

/**
 * @brief a pixel of 4 samples is as bright as they are on average, wherever it lies in the part of the picture that is wanted. the
 *        others don't change
 */
void test_average_of_samples() {
    using namespace openrast::render_detail;
    constexpr int32_t W = 50, H = 3;
    constexpr size_t PIXELS = size_t{W} * H;
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> peak(0.5f, 12.0f), far(-1.0f, 1.0f);
    std::vector<uint32_t> color(4 * PIXELS);
    std::vector<float> depth(4 * PIXELS);
    for (uint32_t &c : color) {
        c = 0xFF000000u | (rng() & 0x00FFFFFFu);
        if (rng() % 4 == 0) c = static_cast<uint32_t>(_mm256_cvtsi256_si32(keep_brightness(_mm256_set1_epi32(static_cast<int>(c)), _mm256_set1_ps(peak(rng)), _mm256_set1_epi32(-1))));
    }
    for (float &d : depth) d = far(rng);

    buffers_t buf(W, H);
    frame_t frame{};
    frame.fb = buf.fb;
    frame.db = buf.db;
    frame.samples = 4;
    frame.target = {color.data(), depth.data(), W, PIXELS};
    constexpr color_t OTHER = 0x7F123456u;
    int wrong = 0, outside = 0, bright = 0;
    for (int round = 0; round < 2000; ++round) {
        const int32_t x0 = static_cast<int32_t>(rng() % W), x1 = x0 + static_cast<int32_t>(rng() % static_cast<uint32_t>(W - x0));
        const pixel_rect_t rect = {x0, round % H, x1, H - 1};
        std::fill_n(buf.fb->buffer, PIXELS, OTHER);
        std::fill_n(buf.db->buffer, PIXELS, 5.0f);
        resolve_samples(frame, rect);
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y * W + x);
                const color_t pixel = buf.fb->buffer[i];
                if (x < rect.min_x || x > rect.max_x || y < rect.min_y) {
                    outside += pixel != OTHER || buf.db->buffer[i] != 5.0f;
                    continue;
                }
                double light = 0.0;
                float nearest = INFINITY;
                uint32_t sum[3] = {};
                for (size_t s = 0; s < 4; ++s) {
                    const uint32_t sample = color[s * PIXELS + i];
                    light += 0.25 * brightness(sample);
                    nearest = std::min(nearest, depth[s * PIXELS + i]);
                    for (int c = 0; c < 3; ++c) sum[c] += sample >> (8 * c) & 0xFF;
                }
                bool same = buf.db->buffer[i] == nearest && std::fabs(brightness(pixel) / light - 1.0) < 0.02;
                for (int c = 0; c < 3; ++c) same = same && (pixel >> (8 * c) & 0xFF) == (sum[c] + 2) / 4;
                wrong += !same;
                bright += light > 1.02;
            }
        }
    }
    CHECK(wrong == 0 && outside == 0 && bright > 20000, "4 samples: %d pixels aren't their average, %d others have changed, %d are too bright", wrong, outside, bright);
}

/**
 * @brief a sun in the background glows, and what a mesh with another kind of shading in front of it looks like doesn't matter
 */
void test_background_glow() {
    const camera_t camera = facing_camera();
    const mat4f_t identity = mat4f_identity();
    const color_t clear = BLACK;
    const hdr_image_t dark = panorama_build([](vec3f_t) -> vec3f_t { return {0.01f, 0.01f, 0.01f}; }, 8);
    for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
        std::vector<color_t> expected;
        for (const unsigned threads : {1u, 4u}) {
            renderer_t renderer(threads);
            buffers_t buf(200, 150);
            render_settings_t settings = dark_settings(0.4f, msaa);
            settings.shade = SHADE_SMOOTH;
            mesh_t board = make_lamp(-1.0f, 0.0f, -1.0f, 1.0f, {0.0f, 0.0f, 0.0f});
            board.uniform_rgb = {1.0f, 1.0f, 1.0f};
            settings.lighting = lighting_preset(LIGHTING_CAMERA);
            renderer.render_mesh(buf.fb, buf.db, &board, &identity, &camera, &settings, &clear);
            settings.lighting = {};
            settings.lighting.count = 1;
            settings.lighting.lights[0].direction = {0.2f, 0.0f, -1.0f};
            settings.lighting.lights[0].follow_camera = false;
            settings.lighting.lights[0].diffuse = {3.0f, 3.0f, 3.0f};
            settings.lighting.lights[0].disc = 0.05f;
            renderer.render_background(buf.fb, buf.db, &dark, &camera, &settings);
            int bright = 0;
            for (size_t i = 0; i < 200 * 150; ++i) bright += brightness(buf.fb->buffer[i]) > 7.0;
            const color_t before = buf.fb->buffer[200 * 75 + 140];
            renderer.render_glow(buf.fb, &settings);
            CHECK(bright > 20 && biggest_change(before, buf.fb->buffer[200 * 75 + 140]) > 0, "a sun in the background, msaa %d, %u threads: %d pixels of it, %08x became %08x",
                  msaa, threads, bright, before, buf.fb->buffer[200 * 75 + 140]);
            std::vector<color_t> picture(buf.fb->buffer, buf.fb->buffer + 200 * 150);
            if (threads == 1) expected = picture;
            CHECK(picture == expected, "a sun in the background, msaa %d: %u threads make another picture than one", msaa, threads);

            settings.glow = 0.0f;
            openrast::clear_DB(buf.db, INFINITY);
            renderer.render_background(buf.fb, buf.db, &dark, &camera, &settings);
            int not_opaque = 0;
            for (size_t i = 0; i < 200 * 150; ++i) not_opaque += (buf.fb->buffer[i] >> 24) != 255;
            CHECK(not_opaque == 0, "a sun in the background, msaa %d, %u threads: %d pixels aren't opaque without glow", msaa, threads, not_opaque);
        }
    }
}

} // namespace

void run_glow_tests() {
    test_brightness();
    test_tone_map_back();
    test_shape();
    test_sizes();
    test_mirrored();
    test_nothing_else();
    test_old_buffers();
    test_threads();
    test_lamp();
    test_what_is_bright();
    test_thin_lamp();
    test_average_of_samples();
    test_background_glow();
}
