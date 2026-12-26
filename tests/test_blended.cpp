/**
 * Tests for what can be seen through: the layers of a tile, how they get mixed, whole pictures of glass and smoke against pictures
 * of every layer on its own, which triangles of a mesh count as see-through, and the shadows they cast.
 */

#include "../src/render/blended.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/environment.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/panorama.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/soft_shadows.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace openrast::render_detail;
using openrast::simd::MSAA_SAMPLES;
using openrast::simd::pixel_rect_t;

int32_t random_int(std::mt19937 &rng, const int32_t first, const int32_t last) {
    return std::uniform_int_distribution<int32_t>(first, last)(rng);
}

float random_float(std::mt19937 &rng, const float first, const float last) {
    return std::uniform_real_distribution<float>(first, last)(rng);
}

pixel_rect_t random_tile(std::mt19937 &rng, const int32_t width, const int32_t height) {
    const int32_t w = random_int(rng, 1, LARGEST_TILE), h = random_int(rng, 1, LARGEST_TILE);
    const int32_t x = random_int(rng, 0, width - w), y = random_int(rng, 0, height - h);
    return {x, y, x + w - 1, y + h - 1};
}

struct layer_t {
    uint32_t color;
    float alpha;
    float depth[MSAA_SAMPLES]; // infinity where it doesn't cover a sample
};

float nearest_of(const layer_t &layer, const int samples) { return *std::min_element(layer.depth, layer.depth + samples); }

__m256i mask_of(const uint32_t bits) {
    return _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)), _mm256_setzero_si256());
}

uint32_t bits_of(const __m256i mask) { return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(mask))); }

/**
 * @brief adds layers to 8 pixels, the way the pixel loop does it
 * @param some a bit for each pixel that gets one
 * @param later the colors come after the layer
 * @return those that had room
 */
template <int S>
uint32_t add_layers(tile_layers_t *layers, const int32_t x, const int32_t y, const uint32_t some, const layer_t (&add)[8], const bool later) {
    alignas(32) float depth[S][8], alpha[8];
    alignas(32) int32_t color[8], where[8];
    __m256i pass[S];
    __m256 z[S];
    for (int s = 0; s < S; ++s) {
        uint32_t covered = 0;
        for (int k = 0; k < 8; ++k) {
            const bool in = (some >> k & 1) != 0 && add[k].depth[s] != INFINITY;
            depth[s][k] = in ? add[k].depth[s] : -7.0f; // whatever the pixel loop has there
            covered |= static_cast<uint32_t>(in) << k;
        }
        pass[s] = mask_of(covered);
        z[s] = _mm256_load_ps(depth[s]);
    }
    for (int k = 0; k < 8; ++k) {
        alpha[k] = add[k].alpha;
        color[k] = static_cast<int32_t>(add[k].color);
    }
    __m256i with_room = mask_of(some);
    if (layers->full(x, y, with_room)) with_room = layers->make_room<S>(x, y, with_room, pass, z);
    const uint32_t got = bits_of(with_room);
    if (got == 0) return 0;
    const __m256i colors = _mm256_load_si256(reinterpret_cast<const __m256i *>(color));
    _mm256_store_si256(reinterpret_cast<__m256i *>(where), layers->add<S>(x, y, with_room, pass, z, _mm256_load_ps(alpha), later ? nullptr : &colors));
    for (int k = 0; k < 8 && later; ++k) {
        if (got >> k & 1) layers->colors()[where[k]] = add[k].color;
    }
    return got;
}

// ---- the layers of a tile ----

/**
 * @brief every pixel has the layers that were added to it, in that order, and only the nearest ones when there are too many
 */
template <int S>
void check_layers(std::mt19937 &rng, tile_layers_t *layers, const int steps, int *wrong, int *left_out, size_t *most) {
    const pixel_rect_t rect = random_tile(rng, 3000, 2000);
    const int32_t width = rect.max_x - rect.min_x + 1, height = rect.max_y - rect.min_y + 1;
    std::vector<std::vector<layer_t>> expected(static_cast<size_t>(width) * static_cast<size_t>(height));
    layers->begin(rect, S);

    // most of them at a few places, where some pixels get more than their neighbours
    const int32_t busy_y = random_int(rng, 0, height - 1), busy_block = random_int(rng, 0, (width - 1) / 8);
    for (int step = 0; step < steps; ++step) {
        const bool busy = step % 4 != 0;
        const int32_t y = busy ? busy_y : random_int(rng, 0, height - 1), block = busy ? busy_block : random_int(rng, 0, (width - 1) / 8);
        layer_t add[8];
        uint32_t some = 0;
        for (int k = 0; k < 8; ++k) {
            add[k].color = static_cast<uint32_t>(rng());
            add[k].alpha = random_float(rng, 0.0f, 1.0f);
            bool any = false;
            for (float &d : add[k].depth) {
                // often as far away as another one
                d = random_int(rng, 0, 3) == 0 ? INFINITY : static_cast<float>(random_int(rng, 0, 1000)) * 0.001f;
                any |= d != INFINITY && &d < add[k].depth + S;
            }
            if (any && block * 8 + k < width && random_int(rng, 0, 7) <= k) some |= 1u << k;
        }
        if (some == 0) continue;
        uint32_t room = 0;
        for (int k = 0; k < 8; ++k) {
            if (!(some >> k & 1)) continue;
            auto &pixel = expected[static_cast<size_t>(y * width + block * 8 + k)];
            if (pixel.size() == static_cast<size_t>(MOST_LAYERS)) {
                const auto farther = [](const layer_t &a, const layer_t &b) { return nearest_of(a, S) < nearest_of(b, S); };
                const auto farthest = std::max_element(pixel.begin(), pixel.end(), farther); // the first of them
                ++*left_out;
                if (nearest_of(add[k], S) > nearest_of(*farthest, S)) continue;
                pixel.erase(farthest);
            }
            pixel.push_back(add[k]);
            room |= 1u << k;
        }
        *wrong += add_layers<S>(layers, rect.min_x + block * 8, rect.min_y + y, some, add, step % 3 == 0) != room;
    }

    for (int32_t y = 0; y < height; ++y) {
        const uint64_t columns = layers->take_row(rect.min_y + y);
        *wrong += layers->take_row(rect.min_y + y) != 0;
        for (int32_t x = 0; x < width; x += 8) {
            alignas(32) int32_t count[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(count), layers->take_counts(rect.min_x + x, rect.min_y + y));
            *wrong += !_mm256_testz_si256(layers->take_counts(rect.min_x + x, rect.min_y + y), _mm256_set1_epi32(-1));
            for (int32_t k = 0; k < 8 && x + k < width; ++k) {
                const auto &pixel = expected[static_cast<size_t>(y * width + x + k)];
                *most = std::max(*most, pixel.size());
                *wrong += (columns >> (x + k) & 1) != static_cast<uint64_t>(!pixel.empty()) || static_cast<size_t>(count[k]) != pixel.size();
                if (static_cast<size_t>(count[k]) != pixel.size()) continue;
                for (size_t n = 0; n < pixel.size(); ++n) {
                    alignas(32) uint32_t color[8];
                    alignas(32) float alpha[8], depth[8];
                    _mm256_store_si256(reinterpret_cast<__m256i *>(color), layers->color(rect.min_x + x, rect.min_y + y, static_cast<int>(n)));
                    _mm256_store_ps(alpha, layers->alpha(rect.min_x + x, rect.min_y + y, static_cast<int>(n)));
                    *wrong += color[k] != pixel[n].color || alpha[k] != pixel[n].alpha;
                    for (int s = 0; s < S; ++s) {
                        _mm256_store_ps(depth, layers->depth(rect.min_x + x, rect.min_y + y, static_cast<int>(n), s));
                        *wrong += depth[k] != pixel[n].depth[s];
                    }
                }
            }
        }
    }
}

void test_layers() {
    std::mt19937 rng(1);
    tile_layers_t layers; // one for all of them, with more samples than before and with fewer
    int wrong = 0, left_out = 0;
    size_t most = 0;
    for (int round = 0; round < 40; ++round) {
        // sometimes more than there is room for
        const int steps = round % 5 == 4 ? 900 : 60;
        if (round % 3 == 0) {
            check_layers<1>(rng, &layers, steps, &wrong, &left_out, &most);
        } else {
            check_layers<MSAA_SAMPLES>(rng, &layers, steps, &wrong, &left_out, &most);
        }
    }
    CHECK(wrong == 0, "layers: %d are wrong", wrong);
    CHECK(most == static_cast<size_t>(MOST_LAYERS) && left_out > 100, "layers: no pixel got more than %zu", most);
}

// ---- mixing them ----

struct difference_t {
    size_t colors = 0, depths = 0; // pixels that aren't the same to the bit
    int most = 0;                  // steps of 255
    double average = 0.0;
    bool none() const { return colors == 0 && depths == 0; }
};

struct light_t {
    double r, g, b;
};

double srgb_of(const double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055; }
double linear_of(const double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }

light_t mix_light(const light_t &behind, const light_t &layer, const double alpha) {
    return {behind.r + (layer.r - behind.r) * alpha, behind.g + (layer.g - behind.g) * alpha, behind.b + (layer.b - behind.b) * alpha};
}

double peak_light(const light_t &c) { return std::max(c.r, std::max(c.g, c.b)); }

/**
 * @brief the tone mapping of SHADE_PBR in double precision, and the way back
 */
light_t shown_light(const light_t &c) {
    const double peak = peak_light(c);
    if (peak < 0.76) return c;
    const double new_peak = 1.0 - 0.24 * 0.24 / (peak + 0.24 - 0.76), keep = 1.0 / (0.15 * (peak - new_peak) + 1.0);
    const auto squeeze = [&](const double v) { return v * new_peak / peak * keep + new_peak * (1.0 - keep); };
    return {squeeze(c.r), squeeze(c.g), squeeze(c.b)};
}

light_t light_before(const light_t &shown, const double peak) {
    if (peak < 0.76) return shown;
    const double new_peak = 1.0 - 0.24 * 0.24 / (peak + 0.24 - 0.76), keep = 1.0 / (0.15 * (peak - new_peak) + 1.0);
    const auto spread = [&](const double v) { return std::max(0.0, (v - new_peak * (1.0 - keep)) * peak / (new_peak * keep)); };
    return {spread(shown.r), spread(shown.g), spread(shown.b)};
}

/**
 * @return the highest byte of a pixel that is that bright
 */
uint32_t brightness_byte(const double peak) {
    float v = static_cast<float>(peak);
    int32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint32_t>(255 - std::clamp((bits - 0x3F800000) >> 17, 0, 255));
}

double brightness_from(const uint32_t pixel) {
    const int32_t bits = 0x3F800000 + static_cast<int32_t>((255 - (pixel >> 24)) << 17);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

/**
 * @brief packs channels from 0 to 1
 */
uint32_t packed(const double r, const double g, const double b) {
    const auto channel = [](const double v) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0)); };
    return 0xFF000000u | channel(r) << 16 | channel(g) << 8 | channel(b);
}

/**
 * @param more gets added after the tone mapping
 */
uint32_t pixel_of(const light_t &light, const light_t &more = {0.0, 0.0, 0.0}) {
    light_t shown = shown_light(light);
    shown = {shown.r + more.r, shown.g + more.g, shown.b + more.b};
    return (packed(srgb_of(shown.r), srgb_of(shown.g), srgb_of(shown.b)) & 0x00FFFFFFu) | brightness_byte(peak_light(light)) << 24;
}

double channel_of(const uint32_t pixel, const int shift) { return static_cast<double>(pixel >> shift & 0xFF) / 255.0; }

/**
 * @return how many steps of 255 the colors of two pixels are apart, that of the channel where they are farthest
 */
int steps_apart(const uint32_t a, const uint32_t b) {
    int most = 0;
    for (const int shift : {0, 8, 16}) most = std::max(most, std::abs(static_cast<int>(a >> shift & 0xFF) - static_cast<int>(b >> shift & 0xFF)));
    return most;
}

light_t linear_colors(const uint32_t pixel) { return {linear_of(channel_of(pixel, 16)), linear_of(channel_of(pixel, 8)), linear_of(channel_of(pixel, 0))}; }

/**
 * @brief the light of a pixel, as far as it says how bright it is. when it doesn't, that is at most as bright as the screen, also for
 *        colors that no light has after the tone mapping
 */
light_t light_of(const uint32_t pixel) {
    const light_t shown = linear_colors(pixel);
    const double brightest = peak_light(shown);
    if (pixel >> 24 != 255) return light_before(shown, brightness_from(pixel));
    if (brightest <= 0.76) return shown;
    const double peak = std::min(1.0, 0.24 * 0.24 / (1.0 - std::min(brightest, 0.999)) - 0.24 + 0.76), dimmer = peak_light(shown_light({peak, peak, peak})) / brightest;
    return light_before({shown.r * dimmer, shown.g * dimmer, shown.b * dimmer}, peak);
}

/**
 * @brief mixes layers of random light in any order, and does the same with the light itself. some of them have a color instead of light
 *        when mixing.unlit says so
 */
template <int S>
void check_mixing(std::mt19937 &rng, tile_layers_t *layers, const mixing_t &mixing, const bool bright, const int most_layers, difference_t *apart, int *wrong_brightness,
                  int *touched) {
    const bool light = mixing.light, keep = mixing.keep_brightness;
    constexpr int32_t W = 90, H = 70;
    constexpr size_t PLANE = static_cast<size_t>(W) * H;
    const pixel_rect_t rect = random_tile(rng, W, H);
    std::vector<uint32_t> color(S * PLANE);
    std::vector<float> depth(S * PLANE);
    std::vector<light_t> behind(S * PLANE);
    std::vector<light_t> rest(S * PLANE, {0.0, 0.0, 0.0}); // what the tone mapping doesn't make of that
    const auto random_light = [&] {
        const double scale = bright ? std::pow(2.0, random_float(rng, -4.0f, 3.9f)) : 0.75;
        return light_t{random_float(rng, 0.0f, 1.0f) * scale, random_float(rng, 0.0f, 1.0f) * scale, random_float(rng, 0.0f, 1.0f) * scale};
    };
    for (size_t p = 0; p < color.size(); ++p) {
        behind[p] = random_light();
        color[p] = light ? pixel_of(behind[p]) : static_cast<uint32_t>(rng()) | 0xFF000000u;
        depth[p] = random_int(rng, 0, 1) ? INFINITY : 1.0f;
        if (light && !keep) {
            // the pixel doesn't say how bright it is, so the light is no more than white. its alpha can be anything then
            behind[p] = light_of(color[p] | 0xFF000000u);
            const light_t shown = shown_light(behind[p]), c = linear_colors(color[p]);
            rest[p] = {c.r - shown.r, c.g - shown.g, c.b - shown.b};
        }
    }
    const std::vector<uint32_t> color_before = color;
    const std::vector<float> depth_before = depth;

    struct expected_t {
        std::vector<layer_t> layers;
        std::vector<light_t> lights;
    };
    std::vector<expected_t> pixels(PLANE);
    layers->begin(rect, S);
    for (int32_t y = rect.min_y; y <= rect.max_y; ++y) {
        for (int32_t x = rect.min_x; x <= rect.max_x; x += 8) {
            for (int n = random_int(rng, 0, most_layers); n > 0; --n) {
                layer_t add[8];
                uint32_t some = 0;
                for (int k = 0; k < 8; ++k) {
                    light_t here = random_light();
                    add[k].color = light ? pixel_of(here) : static_cast<uint32_t>(rng());
                    if (mixing.unlit) {
                        if (random_int(rng, 0, 1)) {
                            here = {0.0, 0.0, 0.0};
                            add[k].color = static_cast<uint32_t>(rng()) & 0x00FFFFFFu;
                        } else if (add[k].color >> 24 == 0) {
                            add[k].color |= 1u << 24; // one that is that bright has to leave the 0 to the others
                        }
                    }
                    add[k].alpha = random_int(rng, 0, 7) == 0 ? 1.0f : random_float(rng, 0.0f, 1.0f);
                    bool any = false;
                    for (int s = 0; s < S; ++s) {
                        add[k].depth[s] = S > 1 && random_int(rng, 0, 2) == 0 ? INFINITY : static_cast<float>(random_int(rng, 0, 12)) * 0.05f;
                        any |= add[k].depth[s] != INFINITY;
                    }
                    if (!any || x + k > rect.max_x || random_int(rng, 0, 4) == 0) continue;
                    some |= 1u << k;
                    expected_t &pixel = pixels[static_cast<size_t>(y * W + x + k)];
                    pixel.layers.push_back(add[k]);
                    pixel.lights.push_back(here);
                }
                if (some != 0) add_layers<S>(layers, x, y, some, add, false);
            }
        }
    }

    frame_t frame{};
    frame.target = {color.data(), depth.data(), W, PLANE};
    frame.samples = S;
    mix_layers(frame, mixing, layers);

    for (size_t p = 0; p < PLANE; ++p) {
        const expected_t &pixel = pixels[p];
        for (int s = 0; s < S; ++s) {
            const size_t at = static_cast<size_t>(s) * PLANE + p;
            std::vector<size_t> order;
            for (size_t i = 0; i < pixel.layers.size(); ++i) {
                if (pixel.layers[i].depth[s] != INFINITY) order.push_back(i);
            }
            *touched += depth[at] != depth_before[at];
            if (order.empty()) {
                *touched += color[at] != color_before[at];
                continue;
            }
            std::stable_sort(order.begin(), order.end(), [&](const size_t a, const size_t b) { return pixel.layers[a].depth[s] > pixel.layers[b].depth[s]; });
            light_t mixed = light ? behind[at] : light_t{channel_of(color_before[at], 16), channel_of(color_before[at], 8), channel_of(color_before[at], 0)};
            light_t past = rest[at]; // what doesn't go through the tone mapping
            for (const size_t i : order) {
                const layer_t &l = pixel.layers[i];
                const light_t here = light ? pixel.lights[i] : light_t{channel_of(l.color, 16), channel_of(l.color, 8), channel_of(l.color, 0)};
                mixed = mix_light(mixed, here, l.alpha);
                past = mix_light(past, mixing.unlit && l.color >> 24 == 0 ? linear_colors(l.color) : light_t{0.0, 0.0, 0.0}, l.alpha);
            }
            uint32_t expected = light ? pixel_of(mixed, past) : packed(mixed.r, mixed.g, mixed.b);
            if (light && pixel.layers[order.back()].alpha >= 1.0f) {
                expected = pixel.layers[order.back()].color;
                if (mixing.unlit && expected >> 24 == 0) expected |= 0xFF000000u; // it is no light
            }
            const int steps = steps_apart(color[at], expected);
            apart->most = std::max(apart->most, steps);
            apart->average += steps;
            ++apart->colors;
            const int byte = static_cast<int>(color[at] >> 24), expected_byte = light && keep ? static_cast<int>(expected >> 24) : 255;
            // up to a tenth brighter or darker: the pixels only hold it in steps
            *wrong_brightness += light && keep ? std::abs(byte - expected_byte) > 9 : byte != 255;
        }
    }
}

void test_mixing() {
    std::mt19937 rng(2);
    tile_layers_t layers;
    struct kind_t {
        const char *name;
        bool light, bright, unlit;
    };
    for (const kind_t &kind : {kind_t{"colors", false, false, false}, kind_t{"light", true, false, false}, kind_t{"bright light", true, true, false},
                               kind_t{"light and colors", true, false, true}, kind_t{"bright light and colors", true, true, true}}) {
        for (const bool keep : {false, true}) {
            difference_t apart; // of how many samples in colors
            int wrong_brightness = 0, touched = 0;
            for (int round = 0; round < 24; ++round) {
                const mixing_t mixing = {kind.light, keep, kind.unlit};
                const int most_layers = round % 4 == 0 ? 1 : round % 4 == 3 ? 24 : 5;
                if (round % 2) {
                    check_mixing<1>(rng, &layers, mixing, kind.bright, most_layers, &apart, &wrong_brightness, &touched);
                } else {
                    check_mixing<MSAA_SAMPLES>(rng, &layers, mixing, kind.bright, most_layers, &apart, &wrong_brightness, &touched);
                }
            }
            // the light itself was rounded to a pixel before, and what is very bright only has a few steps left for all of it
            apart.average /= static_cast<double>(apart.colors);
            CHECK(apart.most <= (kind.bright ? 10 : 1) && apart.average < (kind.bright ? 0.65 : kind.light ? 0.5 : 0.05), "mixing %s: up to %d steps off, %.3f on average", kind.name, apart.most,
                  apart.average);
            CHECK(touched == 0, "mixing %s: %d pixels without layers have changed, or their depth", kind.name, touched);
            CHECK(wrong_brightness == 0, "mixing %s: the brightness of %d pixels is wrong", kind.name, wrong_brightness);
        }
    }
}

/**
 * @brief pixels that need some care: those brighter than the screen can show, averages of such ones, and colors that no light gives
 */
void test_mixing_brightness() {
    tile_layers_t layers;
    // what a layer makes of a pixel behind it. only 4 pixels have it, the others have to stay as they are
    const auto mix_one = [&](const uint32_t behind, const uint32_t layer, const float alpha, const bool light, const bool keep = true, const bool unlit = false) {
        std::vector<uint32_t> color(64, behind);
        std::vector<float> depth(64, INFINITY);
        layers.begin({0, 0, 7, 7}, 1);
        layer_t add[8];
        for (layer_t &l : add) l = {layer, alpha, {0.5f, 0.5f, 0.5f, 0.5f}};
        add_layers<1>(&layers, 0, 0, 0x0F, add, false);
        frame_t frame{};
        frame.target = {color.data(), depth.data(), 8, 64};
        frame.samples = 1;
        mix_layers(frame, {light, keep, unlit}, &layers);
        CHECK(color[0] == color[3] && std::count(color.begin(), color.end(), behind) >= 60, "mixing: pixels next to the layers have changed");
        return color[0];
    };
    const auto bright = [](const uint32_t steps, const uint32_t rgb) { return (255u - steps) << 24 | rgb; }; // 2^(steps / 64) times
    const uint32_t black = 0xFF000000u;

    // the other modes know nothing about light, but what is behind their glass goes on glowing, as much of it as gets through
    const uint32_t behind = bright(3 * 64, 0x00F0E0D0u);
    const double half = brightness_from(mix_one(behind, 0xFF102030u, 0.5f, false));
    CHECK(half > 4.4 && half < 4.6, "half of a light that is 8 times too bright is %.2f times too bright", half);

    // some samples of a pixel show a lamp and the others are dark, and only the average of them is left. it looks darker than light
    // that bright, and has to get as dark behind glass as the average of all samples behind that glass
    for (const double share : {0.25, 0.5, 0.75}) {
        for (const float alpha : {0.1f, 0.5f, 0.9f}) {
            const light_t lamp = {8.0, 6.0, 4.0}, dark = {0.0, 0.0, 0.0};
            const auto average = [&](const light_t &a, const light_t &b, const light_t &more) {
                const uint32_t x = pixel_of(a, more), y = pixel_of(b, more);
                const auto both = [&](const int shift) { return channel_of(x, shift) * share + channel_of(y, shift) * (1.0 - share); };
                return (packed(both(16), both(8), both(0)) & 0x00FFFFFFu) | brightness_byte(peak_light(a) * share + peak_light(b) * (1.0 - share)) << 24;
            };
            const auto check = [&](const char *what, const uint32_t got, const uint32_t expected) {
                CHECK(steps_apart(got, expected) <= 2 && std::abs(static_cast<int>(got >> 24) - static_cast<int>(expected >> 24)) <= 2,
                      "%g of a lamp behind %s with an alpha of %g: %08x instead of %08x", share, what, static_cast<double>(alpha), got, expected);
            };
            for (const light_t &glass : {dark, light_t{0.1, 0.4, 0.7}}) {
                check("glass", mix_one(average(lamp, dark, dark), pixel_of(glass), alpha, true), average(mix_light(lamp, glass, alpha), mix_light(dark, glass, alpha), dark));
            }
            // something unlit gives no light but its color, and the same to all samples
            const uint32_t label = 0x0040C0FFu;
            check("a label", mix_one(average(lamp, dark, dark), label, alpha, true, true, true),
                  average(mix_light(lamp, dark, alpha), dark, mix_light(dark, linear_colors(label), alpha)));
        }
    }

    // without the glow the alpha of a pixel says nothing. a program that clears a picture can put anything there
    for (const bool light : {false, true}) {
        const uint32_t expected = mix_one(0xFF406080u, 0xFFA05010u, 0.3f, light, false), got = mix_one(0x05406080u, 0xFFA05010u, 0.3f, light, false);
        CHECK(got == expected, "a pixel with any alpha becomes %08x instead of %08x behind glass", got, expected);
    }

    // white and pure red aren't what the tone mapping makes of any light, but a clear color can be like that
    for (const uint32_t c : {0xFFFFFFFFu, 0xFFFF0000u, 0xFF00FFFFu}) {
        const uint32_t seen = mix_one(c, 0xFF808080u, 0.002f, true);
        CHECK(steps_apart(seen, c) <= 1, "behind something that can hardly be seen %08x becomes %08x", c, seen);
    }

    // however often something nearly invisible gets drawn in front of a lamp in a call of its own, it doesn't get darker
    uint32_t lamp = bright(100, 0x00FFF0E0u);
    for (int i = 0; i < 50; ++i) lamp = mix_one(lamp, black, 1e-5f, true);
    CHECK(lamp >> 24 == 255 - 100, "a lamp behind 50 things nobody can see is %.2f times too bright instead of %.2f", brightness_from(lamp), brightness_from(bright(100, 0)));
}

/**
 * @brief nothing behind something solid matters, however bright it is. not a single bit
 */
void test_behind_solid() {
    constexpr size_t PIXELS = 64 * 64;
    tile_layers_t layers;
    for (const bool light : {false, true}) {
        std::vector<uint32_t> color[2] = {std::vector<uint32_t>(PIXELS, 0xFF000000u), std::vector<uint32_t>(PIXELS, 0x00FFFFFFu)};
        for (std::vector<uint32_t> &picture : color) {
            std::mt19937 rng(11);
            layers.begin({0, 0, 63, 63}, 1);
            for (int32_t y = 0; y < 64; ++y) {
                for (int32_t x = 0; x < 64; x += 8) {
                    layer_t add[3][8];
                    for (int k = 0; k < 8; ++k) {
                        const auto some_dark = [&] { return 0xFF000000u | (static_cast<uint32_t>(rng()) & 0x000F0F0Fu); };
                        add[0][k] = {0x00FFFFFFu, random_float(rng, 0.0f, 0.9f), {0.7f}};
                        add[1][k] = {some_dark(), 1.0f, {0.5f}};
                        add[2][k] = {some_dark(), random_float(rng, 0.0f, 0.3f), {0.2f}};
                    }
                    for (int i = &picture == &color[0] ? 1 : 0; i < 3; ++i) add_layers<1>(&layers, x, y, 0xFF, add[i], false);
                }
            }
            std::vector<float> depth(PIXELS, INFINITY);
            frame_t frame{};
            frame.target = {picture.data(), depth.data(), 64, PIXELS};
            frame.samples = 1;
            mix_layers(frame, {light, true}, &layers);
        }
        CHECK(color[0] == color[1], "mixing: something behind a solid layer changes the picture");
    }
}

// ---- pictures ----

struct corner_t {
    float x, y, z;
};

struct face_t {
    std::vector<corner_t> corners;
    int material;
};

enum kind_t : int { COLORS = 1, TEXTURES = 2, NORMAL_MAPS = 4, SHADOWS = 8, LAMPS = 16, UNLIT = 32 };

// the first ones are solid
enum materials_t : int { PLAIN, CHECKER, BUMPY, METAL, FIRST_BLENDED, GLASS = FIRST_BLENDED, THIN, DENSE, SMOKE, MIST, FADE, LAMP, HAZE, MATERIALS };

/**
 * @brief an image that is see-through at one side and solid at the other, with colors that change too
 */
image_t smoke_image() {
    image_t smoke;
    smoke.width = smoke.height = 32;
    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 32; ++x) {
            const uint32_t alpha = static_cast<uint32_t>(std::clamp((static_cast<int>(x) - 6) * 13 + static_cast<int>(y % 8) * 4, 0, 255));
            smoke.pixels.push_back(alpha << 24 | (x * 8) << 16 | (y * 8) << 8 | (255 - x * 8));
        }
    }
    return smoke;
}

material_library_t make_library(const int kind) {
    image_t checker;
    checker.width = checker.height = 16;
    for (uint32_t i = 0; i < 256; ++i) checker.pixels.push_back(((i / 16 + i % 16) / 3) % 2 ? 0xFFF0E0D0u : 0xFF306040u);
    material_library_t library;
    library.images = {checker, smoke_image(), normal_map_from_heights(checker, 3.0f)};
    library.materials.resize(MATERIALS);
    const auto see_through = [&](const materials_t which, const float alpha) {
        library.materials[which].blended = true;
        library.materials[which].alpha = alpha;
    };
    const vec3f_t diffuse[MATERIALS] = {{0.8f, 0.5f, 0.3f}, {0.9f, 0.9f, 0.9f}, {0.7f, 0.7f, 0.7f}, {0.9f, 0.7f, 0.2f}, {0.2f, 0.8f, 0.3f}, {0.9f, 0.9f, 1.0f},
                                        {0.8f, 0.2f, 0.2f}, {1.0f, 1.0f, 1.0f}, {0.7f, 0.8f, 1.0f}, {0.3f, 0.3f, 0.9f}, {0.8f, 0.6f, 0.4f}, {0.6f, 0.7f, 0.7f}};
    for (size_t m = 0; m < MATERIALS; ++m) library.materials[m].diffuse = diffuse[m];
    library.materials[METAL].surface = {1.0f, 0.2f, {0.0f, 0.0f, 0.0f}, -1, -1};
    see_through(GLASS, 0.35f);
    see_through(THIN, 0.08f);
    see_through(DENSE, 0.9f);
    see_through(SMOKE, kind & TEXTURES ? 1.0f : 0.5f);
    see_through(MIST, 0.6f);
    see_through(FADE, 1.0f);
    see_through(LAMP, 0.5f);
    library.materials[GLASS].surface.roughness = 0.1f;
    if (kind & LAMPS) library.materials[LAMP].surface = {0.0f, 0.6f, {6.0f, 4.0f, 1.0f}, -1, -1};
    if (kind & TEXTURES) {
        library.materials[CHECKER].image = library.materials[BUMPY].image = 0;
        library.materials[SMOKE].image = library.materials[MIST].image = 1;
    }
    if (kind & UNLIT) {
        for (const materials_t m : {PLAIN, DENSE, SMOKE, FADE}) library.materials[m].surface.unlit = true;
    }
    if (kind & NORMAL_MAPS) library.materials[BUMPY].normal_image = library.materials[DENSE].normal_image = library.materials[MIST].normal_image = 2;
    return library;
}

/**
 * @brief a mesh of faces that share no corners. the vertices have any texture coordinates, and with COLORS any color. those of FADE
 *        have any alpha too, and so do the solid ones, where it doesn't matter
 */
mesh_t make_mesh(const std::vector<face_t> &faces, const int kind, const uint32_t seed, const material_library_t &library) {
    std::mt19937 rng(seed);
    std::string text, list;
    char line[200];
    int vertices = 0;
    for (const face_t &face : faces) {
        list += "f";
        for (const corner_t &p : face.corners) {
            ++vertices;
            // one after the other: compilers may call the functions between the brackets of a call in any order
            const float u = random_float(rng, -0.5f, 1.5f), v = random_float(rng, -0.5f, 1.5f);
            std::snprintf(line, sizeof(line), "v %f %f %f\nvt %f %f\n", p.x, p.y, p.z, u, v);
            text += line;
            std::snprintf(line, sizeof(line), " %d/%d", vertices, vertices);
            list += line;
        }
        list += "\n";
    }
    obj_model model{};
    CHECK(load_obj_text((text + list).c_str(), &model) && model.face_count == faces.size(), "blended: parse failed");
    for (size_t f = 0; f < model.face_count; ++f) {
        obj_face &face = model.faces[f];
        face.material = static_cast<uint32_t>(faces[f].material);
        for (size_t k = 0; k < face.count; ++k) {
            const uint32_t rgb = kind & COLORS ? static_cast<uint32_t>(rng()) | 0x00404040u : 0x00FFFFFFu;
            const bool any = faces[f].material == FADE || !library.materials[static_cast<size_t>(faces[f].material)].blended;
            model.vertices[face.indexes[k].v].color = (rgb & 0x00FFFFFFu) | (any ? static_cast<uint32_t>(random_int(rng, 0, 255)) << 24 : 0xFF000000u);
        }
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, 0.5f, &mesh), "blended: build failed");
    obj_free(&model);
    return mesh;
}

mesh_t make_mesh(const std::vector<face_t> &faces, const int kind, const uint32_t seed) {
    const mesh_t mesh = make_mesh(faces, kind, seed, make_library(kind));
    size_t see_through = 0;
    for (const face_t &face : faces) see_through += face.material >= FIRST_BLENDED ? face.corners.size() - 2 : 0;
    CHECK(mesh.blended_triangles == see_through && mesh.normal_mapped() == ((kind & NORMAL_MAPS) != 0), "blended: %zu of %zu triangles are see-through, not %zu",
          mesh.blended_triangles, mesh.triangle_count(), see_through);
    return mesh;
}

/**
 * @brief triangles of all sizes and materials all over the place, through each other and some behind the camera
 */
std::vector<face_t> make_mess(const int triangles, const uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<face_t> faces;
    for (int t = 0; t < triangles; ++t) {
        const bool solid = t % 5 == 0;
        const float reach = !solid && t % 4 == 1 ? 2.5f : 0.7f;
        const corner_t c = {random_float(rng, -1.0f, 1.0f), random_float(rng, -1.0f, 1.0f), random_float(rng, -1.0f, 1.0f)};
        face_t face = {{}, solid ? random_int(rng, PLAIN, METAL) : random_int(rng, FIRST_BLENDED, LAMP)};
        for (int k = 0; k < 3; ++k) face.corners.push_back({c.x + random_float(rng, -reach, reach), c.y + random_float(rng, -reach, reach), c.z + random_float(rng, -reach, reach)});
        faces.push_back(face);
    }
    return faces;
}

/**
 * @brief some of the triangles of a mesh, in another order. they have the same vertices
 * @param triangles the solid ones first
 */
mesh_t pick(const mesh_t &mesh, const std::vector<size_t> &triangles) {
    mesh_t out = mesh;
    const auto take = [&](const auto &all, auto *some, const size_t each) {
        if (all.empty()) return;
        some->clear();
        for (const size_t t : triangles) some->insert(some->end(), all.begin() + static_cast<ptrdiff_t>(t * each), all.begin() + static_cast<ptrdiff_t>((t + 1) * each));
    };
    take(mesh.indexes, &out.indexes, 3);
    take(mesh.face_normals, &out.face_normals, 1);
    take(mesh.face_colors, &out.face_colors, 1);
    take(mesh.triangle_textures, &out.triangle_textures, 1);
    take(mesh.triangle_normal_maps, &out.triangle_normal_maps, 1);
    take(mesh.triangle_surfaces, &out.triangle_surfaces, 1);
    take(mesh.triangle_sides, &out.triangle_sides, 1);
    out.blended_triangles = static_cast<size_t>(std::count_if(triangles.begin(), triangles.end(), [&](const size_t t) { return t >= mesh.solid_triangles(); }));
    return out;
}

/**
 * @brief a scene, how it gets shaded and where from
 */
struct view_t {
    const char *name;
    int kind;
    shade_mode_t shade;
    float distance, yaw, pitch;
};

const view_t VIEWS[] = {
    {"flat", COLORS | SHADOWS, SHADE_FLAT, 3.5f, 0.6f, 0.2f},
    {"flat, textures", TEXTURES, SHADE_FLAT, 3.5f, 2.6f, -0.2f},
    {"smooth", 0, SHADE_SMOOTH, 3.5f, 0.6f, 0.2f},
    {"smooth, inside", COLORS | SHADOWS, SHADE_SMOOTH, 0.2f, 1.6f, 0.1f},
    {"smooth, textures", TEXTURES | COLORS, SHADE_SMOOTH, 3.0f, 0.6f, 0.2f},
    {"smooth, normal maps", TEXTURES | NORMAL_MAPS | SHADOWS, SHADE_SMOOTH, 3.0f, 0.6f, 0.2f},
    {"normals", TEXTURES, SHADE_NORMALS, 3.5f, 0.6f, 0.2f},
    {"normals, inside", COLORS, SHADE_NORMALS, 0.1f, 0.6f, 0.2f},
    {"pbr", COLORS, SHADE_PBR, 3.5f, 0.6f, 0.2f},
    {"pbr, textures, inside", TEXTURES | SHADOWS, SHADE_PBR, 0.2f, 0.6f, 0.2f},
    {"pbr, normal maps", TEXTURES | NORMAL_MAPS | COLORS, SHADE_PBR, 3.0f, 1.6f, 0.2f},
    {"pbr, lamps", TEXTURES | LAMPS, SHADE_PBR, 3.0f, 0.6f, 0.2f},
    {"smooth, unlit", TEXTURES | UNLIT, SHADE_SMOOTH, 3.0f, 0.6f, 0.2f},
    {"pbr, unlit", TEXTURES | LAMPS | UNLIT, SHADE_PBR, 3.0f, 0.6f, 0.2f},
    {"pbr, unlit, inside", COLORS | SHADOWS | UNLIT, SHADE_PBR, 0.2f, 0.6f, 0.2f},
};

/**
 * @brief everything that it takes to draw one of these
 */
struct scene_t {
    mesh_t mesh;
    camera_t camera;
    render_settings_t settings;
    shadow_map_t map;
    mat4f_t model = mat4f_identity();

    scene_t(const view_t &view, const std::vector<face_t> &faces) : mesh(make_mesh(faces, view.kind, 5)) {
        camera.distance = view.distance;
        camera.yaw = view.yaw;
        camera.pitch = view.pitch;
        settings.shade = view.shade;
        settings.glow = 0.2f; // the pixels say how bright they are then
        if (view.kind & SHADOWS) {
            CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 2.0f, 256), "blended: no shadow map");
            renderer_t one(1);
            one.render_shadow_map(&map, &mesh, &model);
            settings.shadows = &map;
        }
    }
    scene_t(const scene_t &) = delete;
    scene_t &operator=(const scene_t &) = delete;
};

constexpr color_t BACKGROUND = 0xFF203040u;

difference_t compare(const buffers_t &a, const buffers_t &b) {
    difference_t out;
    const size_t pixels = static_cast<size_t>(a.fb->width) * a.fb->height;
    for (size_t p = 0; p < pixels; ++p) {
        out.colors += a.fb->buffer[p] != b.fb->buffer[p];
        out.depths += a.db->buffer[p] != b.db->buffer[p];
        const int steps = steps_apart(a.fb->buffer[p], b.fb->buffer[p]);
        out.most = std::max(out.most, steps);
        out.average += steps;
    }
    out.average /= static_cast<double>(pixels);
    return out;
}

/**
 * @brief a picture has to be what comes out when every triangle gets drawn on its own like a solid one, once with its color and once
 *        with its alpha for a color, and every pixel sorts and mixes what it finds in all of these pictures
 */
void test_against_reference() {
    constexpr uint32_t W = 150, H = 110;
    constexpr size_t PIXELS = static_cast<size_t>(W) * H;
    renderer_t renderer(1);
    size_t deepest = 0;
    for (const view_t &view : VIEWS) {
        scene_t scene(view, make_mess(90, 21));
        const mesh_t &mesh = scene.mesh;
        // what is there, with the light it takes to mix it
        buffers_t solid(W, H), got(W, H), single(W, H), alphas(W, H);
        scene.settings.parts = PARTS_SOLID;
        renderer.render_mesh(solid.fb, solid.db, &mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
        scene.settings.parts = PARTS_ALL;
        renderer.render_mesh(got.fb, got.db, &mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);

        // the alpha as a gray color: only ambient light, and textures and vertices that have it in all channels
        mesh_t gray = mesh;
        for (texture_t &t : gray.textures) {
            for (uint32_t &p : t.texels) p = 0xFF000000u | (t.see_through ? (p >> 24) * 0x00010101u : 0x00FFFFFFu);
        }
        for (size_t v = 0; v < gray.colors.size(); ++v) gray.colors[v] = {gray.alphas[v], gray.alphas[v], gray.alphas[v]};
        gray.uniform_color = false;
        render_settings_t ambient;
        ambient.shade = SHADE_SMOOTH;
        ambient.lighting.ambient = {1.0f, 1.0f, 1.0f};
        ambient.lighting.count = 0;
        ambient.normal_maps = false;

        struct found_t {
            float z;
            double alpha;
            uint32_t color;
            bool unlit;
        };
        std::vector<std::vector<found_t>> pixels(PIXELS);
        for (size_t t = mesh.solid_triangles(); t < mesh.triangle_count(); ++t) {
            mesh_t color_mesh = pick(mesh, {t}), alpha_mesh = pick(gray, {t});
            const bool unlit = mesh.has_unlit() && mesh.surfaces[mesh.triangle_surfaces[t]].unlit;
            color_mesh.blended_triangles = alpha_mesh.blended_triangles = 0;
            for (mesh_t *m : {&color_mesh, &alpha_mesh}) {
                for (texture_t &texture : m->textures) texture.alpha_cutoff = 0.0f; // that is for shadows
            }
            renderer.render_mesh(single.fb, single.db, &color_mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
            renderer.render_mesh(alphas.fb, alphas.db, &alpha_mesh, &scene.model, &scene.camera, &ambient, &BACKGROUND);
            for (size_t p = 0; p < PIXELS; ++p) {
                const float z = single.db->buffer[p];
                if (z != INFINITY && z <= solid.db->buffer[p]) pixels[p].push_back({z, channel_of(alphas.fb->buffer[p], 0), single.fb->buffer[p], unlit});
            }
        }

        const bool light = view.shade == SHADE_PBR;
        int most = 0;
        double sum = 0.0;
        size_t wrong_depths = 0, mixed_pixels = 0;
        for (size_t p = 0; p < PIXELS; ++p) {
            std::vector<found_t> &found = pixels[p];
            deepest = std::max(deepest, found.size());
            mixed_pixels += found.size() > 1;
            std::stable_sort(found.begin(), found.end(), [](const found_t &a, const found_t &b) { return a.z > b.z; });
            const auto start = [light](const uint32_t c) { return light ? light_of(c) : light_t{channel_of(c, 16), channel_of(c, 8), channel_of(c, 0)}; };
            const light_t none = {0.0, 0.0, 0.0};
            light_t mixed = start(solid.fb->buffer[p]), colors = none; // the colors of unlit ones don't get mixed with light
            for (const found_t &f : found) {
                const bool apart = light && f.unlit;
                mixed = mix_light(mixed, apart ? none : start(f.color), f.alpha);
                colors = mix_light(colors, apart ? linear_colors(f.color) : none, f.alpha);
            }
            const uint32_t expected = light ? pixel_of(mixed, colors) : packed(mixed.r, mixed.g, mixed.b);
            const int steps = steps_apart(got.fb->buffer[p], expected);
            most = std::max(most, steps);
            sum += steps;

            // only what is solid leaves a depth behind. that an alpha is a bit less than 1 can't be seen in the picture
            bool known = got.db->buffer[p] == solid.db->buffer[p];
            for (const found_t &f : found) known |= f.alpha == 1.0 && f.z == got.db->buffer[p];
            wrong_depths += !known;
        }
        // the alpha comes from a picture, so every layer can be off by half a step of it. and one surface of a single color can
        // be a step off in all of its pixels
        const int allowed = view.kind & LAMPS ? 6 : 3;
        const double average = sum / static_cast<double>(PIXELS);
        CHECK(most <= allowed && average < (light ? 1.0 : 0.6), "blended, %s: up to %d steps off, %.3f on average", view.name, most, average);
        CHECK(wrong_depths == 0, "blended, %s: %zu depths are wrong", view.name, wrong_depths);
        CHECK(mixed_pixels > PIXELS / 4, "blended, %s: only %zu pixels have several layers", view.name, mixed_pixels);
    }
    CHECK(deepest > 8, "blended: no pixel has more than %zu layers", deepest);
}

/**
 * @brief the same picture to the bit: in any order, on any number of threads, at once or with a call for each of the parts
 */
void test_same_pictures() {
    constexpr uint32_t W = 200, H = 140;
    renderer_t one(1), three(3), all(0);
    int pictures = 0, wrong = 0, changed = 0;
    for (const view_t &view : VIEWS) {
        scene_t scene(view, make_mess(150, 33));
        const mesh_t &mesh = scene.mesh;
        const size_t solid = mesh.solid_triangles(), triangles = mesh.triangle_count();
        std::vector<size_t> order(triangles);
        std::iota(order.begin(), order.end(), size_t{0});
        std::shuffle(order.begin() + static_cast<ptrdiff_t>(solid), order.end(), std::mt19937(4));
        const mesh_t shuffled = pick(mesh, order);
        std::vector<size_t> last(order.begin() + static_cast<ptrdiff_t>(solid), order.end());
        std::sort(last.begin(), last.end());
        const mesh_t only_blended = pick(mesh, last);

        for (const uint8_t samples : {uint8_t{1}, uint8_t{MSAA_SAMPLES}}) {
            scene.settings.msaa = samples;
            const auto draw = [&](renderer_t &renderer, const mesh_t &m, const mesh_parts_t parts, buffers_t *out, const color_t *clear) {
                scene.settings.parts = parts;
                renderer.render_mesh(out->fb, out->db, &m, &scene.model, &scene.camera, &scene.settings, clear);
            };
            buffers_t expected(W, H), solid_only(W, H), expected_blended(W, H);
            draw(one, mesh, PARTS_ALL, &expected, &BACKGROUND);
            draw(one, mesh, PARTS_SOLID, &solid_only, &BACKGROUND);
            changed += compare(expected, solid_only).colors > static_cast<size_t>(W) * H / 4;
            draw(one, only_blended, PARTS_ALL, &expected_blended, &BACKGROUND);

            const auto check = [&](const char *how, const buffers_t &should, const size_t allowed, const auto &draw_it) {
                buffers_t got(W, H);
                // garbage first, the clear has to reach every pixel
                std::fill_n(got.fb->buffer, static_cast<size_t>(W) * H, 0xDEADBEEFu);
                std::fill_n(got.db->buffer, static_cast<size_t>(W) * H, -1.0f);
                draw_it(&got);
                ++pictures;
                const difference_t d = compare(got, should);
                if ((d.colors > allowed || d.depths > 0) && ++wrong <= 8) {
                    printf("    differs: %s, %s, msaa %d: %zu colors, %zu depths, up to %d steps\n", view.name, how, samples, d.colors, d.depths, d.most);
                }
            };
            check("3 threads", expected, 0, [&](buffers_t *out) { draw(three, mesh, PARTS_ALL, out, &BACKGROUND); });
            // some samples have two that are exactly as far away, then the order in the mesh decides
            check("another order", expected, 10, [&](buffers_t *out) { draw(all, shuffled, PARTS_ALL, out, &BACKGROUND); });
            check("in two calls", expected, 0, [&](buffers_t *out) {
                draw(three, mesh, PARTS_SOLID, out, &BACKGROUND);
                draw(three, mesh, PARTS_BLENDED, out, nullptr);
            });
            check("only the see-through ones", expected_blended, 0, [&](buffers_t *out) { draw(three, mesh, PARTS_BLENDED, out, &BACKGROUND); });
            check("only those, one thread", expected_blended, 0, [&](buffers_t *out) { draw(one, mesh, PARTS_BLENDED, out, &BACKGROUND); });
        }
    }
    CHECK(wrong == 0 && changed == static_cast<int>(2 * std::size(VIEWS)), "blended: %d of %d pictures differ, in %d something can be seen", wrong, pictures, changed);
}

/**
 * @brief with an alpha of 1 everywhere, or as good as 1, it doesn't matter whether triangles count as see-through: not a single bit of
 *        the picture changes
 */
void test_solid_layers() {
    constexpr uint32_t W = 200, H = 140;
    renderer_t one(1), all(0);
    int wrong = 0, pictures = 0;
    std::vector<face_t> faces = make_mess(150, 8);
    for (face_t &face : faces) face.material %= FIRST_BLENDED;
    for (const view_t &view : VIEWS) {
        view_t with_colors = view;
        with_colors.kind |= COLORS; // the solid ones know when all vertices have the same color, and get it more exactly then
        scene_t scene(with_colors, faces);
        // two that are exactly as far away: the first solid one stays, and the last layer is on top
        const size_t triangles = scene.mesh.triangle_count(), as_layers = triangles * 2 / 3;
        std::vector<size_t> order;
        for (size_t t = as_layers; t < triangles; ++t) order.push_back(t);
        for (size_t t = as_layers; t > 0; --t) order.push_back(t - 1);
        mesh_t layers = pick(scene.mesh, order);
        layers.blended_triangles = as_layers;
        for (const uint8_t samples : {uint8_t{1}, uint8_t{MSAA_SAMPLES}}) {
            scene.settings.msaa = samples;
            for (const float glow : {0.0f, 0.2f}) {
                scene.settings.glow = glow;
                layers.alphas.assign(layers.vertex_count(), pictures % 3 ? 1.0f : 0.9995f);
                buffers_t expected(W, H), got(W, H);
                one.render_mesh(expected.fb, expected.db, &scene.mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
                all.render_mesh(got.fb, got.db, &layers, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
                ++pictures;
                const difference_t d = compare(expected, got);
                if (!d.none() && ++wrong <= 8) printf("    differs: %s, msaa %d, glow %.1f: %zu colors, %zu depths, up to %d steps\n", view.name, samples, static_cast<double>(glow), d.colors, d.depths, d.most);
            }
        }
    }
    CHECK(wrong == 0, "blended: %d of %d pictures of something solid change when it is drawn like glass", wrong, pictures);
}

/**
 * @brief panes one behind the other, which gives nearly the same picture as drawing them one by one, the farthest first: then
 *        every one of them gets rounded to a pixel. the edges with msaa too
 */
void test_one_by_one() {
    constexpr uint32_t W = 160, H = 120;
    constexpr int PANES = 36;
    std::mt19937 rng(9);
    std::vector<face_t> faces;
    for (int i = 0; i < PANES; ++i) {
        // the farthest first, none reaches into the next one
        const float z = -1.0f + 2.0f * static_cast<float>(i) / PANES;
        const corner_t c = {random_float(rng, -0.7f, 0.7f), random_float(rng, -0.7f, 0.7f), 0.0f};
        face_t face = {{}, i % 6 == 0 ? random_int(rng, PLAIN, METAL) : random_int(rng, FIRST_BLENDED, FADE)};
        for (int k = 0; k < 3; ++k) {
            const float angle = (static_cast<float>(k) + random_float(rng, 0.0f, 0.6f)) * 2.0944f, r = random_float(rng, 0.4f, 1.6f);
            face.corners.push_back({c.x + r * std::cos(angle), c.y + r * std::sin(angle), z + random_float(rng, 0.0f, 1.9f / PANES)});
        }
        faces.push_back(face);
    }
    renderer_t renderer(0);
    for (const view_t &view : VIEWS) {
        view_t from_front = view;
        from_front.distance = 3.0f;
        from_front.yaw = from_front.pitch = 0.0f;
        scene_t scene(from_front, faces);
        for (const uint8_t samples : {uint8_t{1}, uint8_t{MSAA_SAMPLES}}) {
            scene.settings.msaa = samples;
            buffers_t at_once(W, H), one_by_one(W, H);
            scene.settings.parts = PARTS_ALL;
            renderer.render_mesh(at_once.fb, at_once.db, &scene.mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
            scene.settings.parts = PARTS_SOLID;
            renderer.render_mesh(one_by_one.fb, one_by_one.db, &scene.mesh, &scene.model, &scene.camera, &scene.settings, &BACKGROUND);
            scene.settings.parts = PARTS_BLENDED;
            for (size_t t = scene.mesh.solid_triangles(); t < scene.mesh.triangle_count(); ++t) {
                const mesh_t pane = pick(scene.mesh, {t});
                renderer.render_mesh(one_by_one.fb, one_by_one.db, &pane, &scene.model, &scene.camera, &scene.settings, nullptr);
            }
            const difference_t d = compare(at_once, one_by_one);
            // the next call takes a color for light that the tone mapping has changed, also that of something unlit. with 120 other
            // sets of panes it was at most 41 and 5 steps
            const int allowed = view.shade == SHADE_PBR && (view.kind & UNLIT) ? 48 : 6;
            CHECK(d.most <= allowed && d.average < 0.6 && d.depths == 0, "blended, %s, msaa %d: up to %d steps between one call and many, %.3f on average, %zu depths", view.name,
                  samples, d.most, d.average, d.depths);
        }
    }
}

/**
 * @brief panes that fill the picture one behind the other, number 0 is the farthest. each has a color and is made of cells x cells
 *        squares, and all of their triangles come in any order
 */
mesh_t make_panes(const std::vector<vec3f_t> &colors, const float alpha, const int cells, std::mt19937 &rng) {
    mesh_t mesh;
    mesh.uniform_color = false;
    std::vector<uint32_t> indexes; // the triangles in order
    const auto corner = [cells](const int i) { return -4.0f + 8.0f * static_cast<float>(i) / static_cast<float>(cells); };
    for (size_t i = 0; i < colors.size(); ++i) {
        const float z = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(colors.size());
        const auto first = static_cast<uint32_t>(mesh.positions.size()), row = static_cast<uint32_t>(cells + 1);
        for (int y = 0; y <= cells; ++y) {
            for (int x = 0; x <= cells; ++x) {
                mesh.positions.push_back({corner(x), corner(y), z});
                mesh.normals.push_back({0.0f, 0.0f, 1.0f});
                mesh.colors.push_back(colors[i]);
                mesh.alphas.push_back(alpha);
                if (x < cells && y < cells) {
                    const uint32_t at = first + static_cast<uint32_t>(y) * row + static_cast<uint32_t>(x);
                    indexes.insert(indexes.end(), {at, at + 1, at + row + 1, at, at + row + 1, at + row});
                }
            }
        }
    }
    std::vector<size_t> order(indexes.size() / 3);
    std::iota(order.begin(), order.end(), size_t{0});
    std::shuffle(order.begin(), order.end(), rng);
    for (const size_t t : order) {
        for (size_t k = 0; k < 3; ++k) mesh.indexes.push_back(indexes[t * 3 + k]);
        mesh.face_normals.push_back({0.0f, 0.0f, 1.0f});
        mesh.face_colors.push_back(mesh.colors[indexes[t * 3]]);
    }
    mesh.blended_triangles = mesh.triangle_count();
    return mesh;
}

/**
 * @brief hundreds of panes, in any order, in one piece or many. what the farthest ones would add is left out when there are too many
 */
void test_many_layers() {
    constexpr uint32_t W = 70, H = 50;
    constexpr float ALPHA = 0.03f;
    struct case_t {
        shade_mode_t shade;
        int panes, cells;
    };
    const case_t cases[] = {{SHADE_FLAT, 1, 1}, {SHADE_FLAT, 7, 1},   {SHADE_FLAT, 8, 1},  {SHADE_FLAT, 9, 1},  {SHADE_FLAT, 33, 1},
                            {SHADE_FLAT, 255, 1}, {SHADE_FLAT, 256, 1}, {SHADE_FLAT, 300, 1}, {SHADE_FLAT, 40, 16}, {SHADE_PBR, 9, 16},
                            {SHADE_PBR, 40, 16},  {SHADE_PBR, 270, 16}};
    std::mt19937 rng(10);
    renderer_t renderer(0);
    const environment_t gray = environment_build([](const vec3f_t) { return vec3f_t{0.8f, 0.8f, 0.8f}; });
    for (const case_t &c : cases) {
        const bool light = c.shade == SHADE_PBR;
        std::vector<vec3f_t> colors;
        for (int i = 0; i < c.panes; ++i) colors.push_back({random_float(rng, 0.0f, 1.0f), random_float(rng, 0.0f, 1.0f), random_float(rng, 0.0f, 1.0f)});
        const mesh_t mesh = make_panes(colors, ALPHA, c.cells, rng);

        camera_t camera;
        camera.yaw = camera.pitch = 0.0f;
        render_settings_t settings;
        settings.shade = c.shade;
        settings.environment = &gray;
        settings.lighting.ambient = {1.0f, 1.0f, 1.0f};
        settings.lighting.count = 0;
        const mat4f_t model = mat4f_identity();

        // every pane alone and solid says which colors its layer has. they have steps of 255 there too
        constexpr size_t PIXELS = static_cast<size_t>(W) * H;
        const auto start = [light](const uint32_t p) { return light ? light_of(p) : light_t{channel_of(p, 16), channel_of(p, 8), channel_of(p, 0)}; };
        std::vector<light_t> mixed(PIXELS, start(BACKGROUND));
        buffers_t got(W, H), pane(W, H);
        for (size_t i = static_cast<size_t>(std::max(0, c.panes - MOST_LAYERS)); i < colors.size(); ++i) {
            mesh_t one = make_panes({colors[i]}, 1.0f, 1, rng);
            one.blended_triangles = 0;
            for (vec3f_t &p : one.positions) p.z = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(colors.size());
            renderer.render_mesh(pane.fb, pane.db, &one, &model, &camera, &settings, &BACKGROUND);
            for (size_t p = 0; p < PIXELS; ++p) mixed[p] = mix_light(mixed[p], start(pane.fb->buffer[p]), ALPHA);
        }

        for (const uint8_t samples : {uint8_t{1}, uint8_t{MSAA_SAMPLES}}) {
            // with msaa a pixel at an edge between two triangles of a pane has both of them, so less of the farthest panes is left
            if (samples > 1 && c.cells > 1 && 6 * c.panes > MOST_LAYERS) continue;
            const int allowed = samples > 1 && 2 * c.panes > MOST_LAYERS ? 3 : 1;
            settings.msaa = samples;
            renderer.render_mesh(got.fb, got.db, &mesh, &model, &camera, &settings, &BACKGROUND);
            int most = 0;
            size_t depths = 0;
            for (size_t p = 0; p < PIXELS; ++p) {
                const uint32_t expected = light ? pixel_of(mixed[p]) : packed(mixed[p].r, mixed[p].g, mixed[p].b);
                most = std::max(most, steps_apart(got.fb->buffer[p], expected));
                depths += got.db->buffer[p] != INFINITY;
            }
            CHECK(most <= allowed && depths == 0, "blended: %d panes, %s, msaa %d: up to %d steps off, %zu depths have changed", c.panes, shade_mode_name(c.shade), samples, most, depths);
        }
    }
}

/**
 * @brief what hides hardly anything can still be bright: some of a lamp shows however thin it is
 */
void test_faint_lamp() {
    material_library_t library = make_library(LAMPS);
    library.materials[LAMP].surface.emissive = {30.0f, 30.0f, 30.0f};
    library.materials[LAMP].alpha = 0.004f;
    const std::vector<face_t> face = {{{{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}}, LAMP}};
    const mesh_t mesh = make_mesh(face, 0, 1, library);
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    const camera_t camera;
    const mat4f_t model = mat4f_identity();
    const color_t black = 0xFF000000u;
    renderer_t renderer(1);
    buffers_t got(64, 64);
    renderer.render_mesh(got.fb, got.db, &mesh, &model, &camera, &settings, &black);
    // more than 16 times as bright as white doesn't count
    const double expected = srgb_of(0.004 * 16.0) * 255.0;
    const uint32_t middle = got.fb->buffer[32 * 64 + 32];
    CHECK(mesh.blended_triangles == 2 && std::fabs(static_cast<double>(middle & 0xFF) - expected) < 3.0, "blended: a very thin lamp looks like %08x, not like %.1f", middle, expected);
}

/**
 * @brief where two are equally far away the later one is on top, and what lies on something solid can be seen
 */
void test_ties() {
    std::vector<face_t> faces;
    for (const int material : {PLAIN, GLASS, DENSE}) faces.push_back({{{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}}, material});
    const mesh_t mesh = make_mesh(faces, 0, 1);
    render_settings_t settings;
    settings.shade = SHADE_FLAT;
    settings.lighting.ambient = {1.0f, 1.0f, 1.0f};
    settings.lighting.count = 0;
    const camera_t camera;
    const mat4f_t model = mat4f_identity();
    renderer_t renderer(1);
    buffers_t got(64, 64);
    renderer.render_mesh(got.fb, got.db, &mesh, &model, &camera, &settings, &BACKGROUND);
    const material_library_t library = make_library(0);
    const auto color = [&](const int m) {
        const vec3f_t c = library.materials[static_cast<size_t>(m)].diffuse;
        const auto rounded = [](const float v) { return static_cast<double>(std::lround(v * 255.0f)) / 255.0; };
        return light_t{rounded(c.x), rounded(c.y), rounded(c.z)};
    };
    const light_t mixed = mix_light(mix_light(color(PLAIN), color(GLASS), 0.35), color(DENSE), 0.9);
    const uint32_t middle = got.fb->buffer[32 * 64 + 32], expected = packed(mixed.r, mixed.g, mixed.b);
    CHECK(steps_apart(middle, expected) <= 1, "blended: %08x instead of %08x where three things lie in one plane", middle, expected);
}

/**
 * @brief the background goes between the solid parts and the see-through ones. the edges of a pane in front of it are smooth with msaa
 */
void test_background_behind() {
    constexpr uint32_t W = 160, H = 120;
    const hdr_image_t panorama = panorama_build([](const vec3f_t d) { return vec3f_t{0.35f + 0.3f * d.x, 0.4f, 0.4f - 0.3f * d.y}; }, 128);
    // the solid one leaves most of the picture to the pane, and that some of it to the background
    const mesh_t mesh = make_mesh({{{{-1.6f, -1.2f, -0.5f}, {0.3f, -1.0f, -0.5f}, {-0.9f, 0.4f, -0.5f}}, PLAIN}, {{{-1.2f, -0.9f, 0.0f}, {1.2f, -0.6f, 0.0f}, {0.1f, 1.1f, 0.0f}}, GLASS}}, 0, 3);
    const camera_t camera;
    const mat4f_t model = mat4f_identity();
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    renderer_t renderer(0);
    const auto draw = [&](const mesh_t &m, const uint8_t samples, const bool pane, buffers_t *out) {
        settings.msaa = samples;
        settings.parts = PARTS_SOLID;
        renderer.render_mesh(out->fb, out->db, &m, &model, &camera, &settings, &BACKGROUND);
        renderer.render_background(out->fb, out->db, &panorama, &camera, &settings);
        settings.parts = PARTS_BLENDED;
        if (pane) renderer.render_mesh(out->fb, out->db, &m, &model, &camera, &settings, nullptr);
    };
    buffers_t behind(W, H), alone(W, H), plain(W, H), smooth(W, H), smooth_behind(W, H);
    draw(mesh, 1, false, &behind);
    draw(mesh, 1, true, &plain);
    draw(mesh, MSAA_SAMPLES, true, &smooth);
    draw(mesh, MSAA_SAMPLES, false, &smooth_behind);
    mesh_t pane = pick(mesh, {1});
    pane.blended_triangles = 0;
    settings.msaa = 1;
    settings.parts = PARTS_ALL;
    renderer.render_mesh(alone.fb, alone.db, &pane, &model, &camera, &settings, &BACKGROUND);

    int most = 0, inside = 0, outside = 0, edges = 0, wrong_msaa = 0, in_front = 0;
    for (int y = 1; y + 1 < static_cast<int>(H); ++y) {
        for (int x = 1; x + 1 < static_cast<int>(W); ++x) {
            const auto at = [](const int px, const int py) { return static_cast<size_t>(py) * W + static_cast<size_t>(px); };
            const size_t p = at(x, y);
            int covered = 0, solid = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    covered += alone.db->buffer[at(x + dx, y + dy)] != INFINITY;
                    solid += behind.db->buffer[at(x + dx, y + dy)] != INFINITY;
                }
            }
            const uint32_t expected = alone.db->buffer[p] == INFINITY
                                          ? behind.fb->buffer[p]
                                          : pixel_of(mix_light(light_of(behind.fb->buffer[p]), light_of(alone.fb->buffer[p]), 0.35)) | 0xFF000000u;
            most = std::max(most, steps_apart(plain.fb->buffer[p], expected));
            in_front += solid == 9 && covered == 9;
            if (solid != 0 && solid != 9) continue;
            if (covered == 0 || covered == 9) {
                (covered == 0 ? outside : inside) += 1;
                wrong_msaa += smooth.fb->buffer[p] != plain.fb->buffer[p];
            } else if (smooth.fb->buffer[p] != plain.fb->buffer[p] && smooth.fb->buffer[p] != smooth_behind.fb->buffer[p]) {
                ++edges;
            }
        }
    }
    CHECK(most <= 1, "blended: a pane in front of the background is up to %d steps off", most);
    CHECK(wrong_msaa == 0 && inside > 1000 && outside > 1000 && in_front > 300 && edges > 100, "blended: msaa changes %d pixels inside of a pane (%d in, %d out, %d at the edge)",
          wrong_msaa, inside, outside, edges);
}

// ---- which triangles are see-through ----

/**
 * @brief a triangle somewhere on its own
 */
face_t triangle_at(const float x, const int material) { return {{{x, 0.0f, 0.0f}, {x + 0.5f, 0.0f, 0.0f}, {x, 0.5f, 0.0f}}, material}; }

/**
 * @brief the see-through triangles come last, and only those that something can be seen through. their vertices and textures know how
 *        much, and who casts a shadow
 */
void test_mesh_parts() {
    material_library_t library = make_library(TEXTURES);
    const auto set = [&](const materials_t m, const bool blended, const float alpha, const int image) {
        library.materials[m].blended = blended;
        library.materials[m].alpha = alpha;
        library.materials[m].image = image;
    };
    struct case_t {
        materials_t material;
        bool blended;
        float alpha;
        int image;
        bool see_through, shadow;
        float cutoff; // where the texture stops to cast a shadow
        bool alphas;  // whether those of the texture count
    };
    // most of it is thin and a few texels aren't. far away it is thin everywhere
    std::mt19937 rng(8);
    for (uint32_t &p : library.images[1].pixels) p = static_cast<uint32_t>(random_int(rng, 0, 9) == 0 ? 255 : 30) << 24 | (p & 0x00FFFFFFu);
    image_t haze = smoke_image(); // nowhere more than 127 of 255
    for (uint32_t &p : haze.pixels) p = (p >> 25) << 24 | (p & 0x00FFFFFFu);
    library.images.push_back(haze);
    const float nan = std::nanf("");
    const case_t cases[] = {
        {PLAIN, false, 0.2f, -1, false, true, 0.0f, false},          // the alpha of a solid one doesn't matter
        {GLASS, true, 0.35f, -1, true, false, 0.0f, false},
        {CHECKER, true, 1.0f, 0, false, true, 0.0f, false},          // blended, but the image is solid
        {BUMPY, false, 1.0f, 1, false, true, 0.0f, false},           // the other way around
        {SMOKE, true, 1.0f, 1, true, true, 0.5f, true},
        {MIST, true, 0.4f, 1, true, false, 0.0f, true},               // can't hide half of what is behind it anywhere
        {DENSE, true, 0.8f, 1, true, true, 0.5f / 0.8f, true},
        {THIN, true, nan, -1, true, false, 0.0f, false},
        {METAL, true, 7.0f, 0, false, true, 0.0f, false},
        {LAMP, true, 0.5f, 0, true, true, 0.0f, false},              // exactly half
        {HAZE, true, 1.0f, 3, true, false, 0.5f, true},               // the image hides less than half everywhere
    };
    std::vector<face_t> faces;
    for (const case_t &c : cases) {
        set(c.material, c.blended, c.alpha, c.image);
        faces.push_back(triangle_at(static_cast<float>(faces.size()), c.material));
    }
    faces.push_back(triangle_at(static_cast<float>(faces.size()), FADE));
    set(FADE, true, 1.0f, -1);
    const mesh_t mesh = make_mesh(faces, TEXTURES, 6, library);

    std::vector<size_t> order;
    for (const bool see_through : {false, true}) {
        for (size_t i = 0; i < std::size(cases); ++i) {
            if (cases[i].see_through == see_through) order.push_back(i);
        }
    }
    order.push_back(std::size(cases));
    CHECK(mesh.triangle_count() == order.size() && mesh.blended_triangles == 8 && mesh.solid_triangles() == 4 && mesh.alphas.size() == mesh.vertex_count() &&
              mesh.triangle_sides.size() == order.size(),
          "blended mesh: %zu triangles, %zu see-through", mesh.triangle_count(), mesh.blended_triangles);
    if (mesh.triangle_count() != order.size() || mesh.triangle_sides.size() != order.size() || mesh.alphas.size() != mesh.vertex_count()) return;
    for (size_t t = 0; t < order.size(); ++t) {
        const uint32_t *corner = &mesh.indexes[t * 3];
        CHECK(std::lround(mesh.positions[corner[0]].x) == static_cast<long>(order[t]), "blended mesh: triangle %zu isn't that of face %zu", t, order[t]);
        if (order[t] == std::size(cases)) break;
        const case_t &c = cases[order[t]];
        const float alpha = !c.see_through ? 1.0f : c.alpha > 0.0f ? c.alpha : 0.0f;
        for (size_t k = 0; k < 3; ++k) CHECK(mesh.alphas[corner[k]] == alpha, "blended mesh: face %zu has the alpha %g", order[t], static_cast<double>(mesh.alphas[corner[k]]));
        CHECK(((mesh.triangle_sides[t] & SIDE_NO_SHADOW) == 0) == c.shadow, "blended mesh: face %zu casts the wrong shadow", order[t]);
        const texture_t &texture = mesh.textures[mesh.triangle_textures[t]];
        CHECK(texture.alpha_cutoff == c.cutoff && texture.see_through == c.alphas && (mesh.triangle_textures[t] != 0) == (c.image >= 0),
              "blended mesh: the texture of face %zu has a cutoff of %g, its alphas count: %d", order[t], static_cast<double>(texture.alpha_cutoff), texture.see_through);
        if (!c.alphas) continue;
        texture_t smoke = texture_build(library.images[static_cast<size_t>(c.image)]);
        smoke.see_through = true;
        texture_keep_colors(&smoke);
        CHECK(texture.texels == smoke.texels, "blended mesh: the smoke of face %zu gets denser far away", order[t]);
    }
    int solid_vertices = 0, others = 0;
    for (size_t k = 0; k < 3; ++k) {
        const float a = mesh.alphas[mesh.indexes[(order.size() - 1) * 3 + k]];
        (a == 1.0f ? solid_vertices : others) += 1;
        CHECK(a >= 0.0f && a <= 1.0f && a * 255.0f == std::floor(a * 255.0f + 0.5f), "blended mesh: the alpha of a vertex is %g", static_cast<double>(a));
    }
    CHECK(others > 0, "blended mesh: %d of 3 vertices are solid", solid_vertices);

    // nothing see-through: as if nobody had said so
    for (material_t &m : library.materials) m.alpha = 1.0f;
    const mesh_t solid = make_mesh({triangle_at(0.0f, GLASS), triangle_at(1.0f, CHECKER)}, 0, 6, library);
    CHECK(solid.blended_triangles == 0 && solid.alphas.empty() && solid.triangle_sides.empty(), "blended mesh: %zu solid triangles are see-through", solid.blended_triangles);
}

/**
 * @brief the corners of a cube that all its sides share
 */
void add_cube(const float x, const int material, std::string *text, std::vector<int> *materials) {
    char line[100];
    const int first = static_cast<int>(materials->size()) / 6 * 8;
    for (int i = 0; i < 8; ++i) {
        std::snprintf(line, sizeof(line), "v %f %d %d\n", static_cast<double>(x + static_cast<float>(i & 1)), i >> 1 & 1, i >> 2 & 1);
        *text += line;
    }
    const int sides[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (const auto &side : sides) {
        std::snprintf(line, sizeof(line), "f %d %d %d %d\n", first + side[0] + 1, first + side[1] + 1, first + side[2] + 1, first + side[3] + 1);
        *text += line;
        materials->push_back(material);
    }
}

/**
 * @brief the back of closed glass can be seen through its front, that of something solid next to it can't
 */
void test_culling_of_glass() {
    std::string text;
    std::vector<int> materials;
    add_cube(-2.0f, PLAIN, &text, &materials);
    add_cube(0.0f, GLASS, &text, &materials);
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model) && model.face_count == materials.size(), "glass cube: parse failed");
    for (size_t f = 0; f < model.face_count; ++f) model.faces[f].material = static_cast<uint32_t>(materials[f]);
    material_library_t library = make_library(0);
    mesh_t mesh, one_sided;
    CHECK(mesh_build(&model, &library, 0.5f, &mesh) && mesh.blended_triangles == 12 && mesh.triangle_count() == 24 && !mesh.closed, "glass cube: build failed");
    int wrong = 0;
    for (size_t t = 0; t < mesh.triangle_sides.size(); ++t) wrong += ((mesh.triangle_sides[t] & SIDE_BACK_HIDDEN) != 0) != (t < 12);
    CHECK(wrong == 0 && mesh.triangle_sides.size() == 24, "glass cube: %d triangles are wrongly hidden, or not", wrong);
    library.materials[GLASS].one_sided = true;
    CHECK(mesh_build(&model, &library, 0.5f, &one_sided), "glass cube: build failed");
    obj_free(&model);

    camera_t camera;
    camera.distance = 4.0f;
    camera.yaw = 0.4f;
    camera.pitch = 0.3f;
    const mat4f_t identity = mat4f_identity();
    render_settings_t settings;
    renderer_t renderer(1);
    const auto draw = [&](const mesh_t &m, const culling_t culling, buffers_t *out) {
        settings.culling = culling;
        renderer.render_mesh(out->fb, out->db, &m, &identity, &camera, &settings, &BACKGROUND);
    };
    buffers_t automatic(160, 120), off(160, 120), on(160, 120), front(160, 120);
    draw(mesh, CULLING_AUTO, &automatic);
    draw(mesh, CULLING_OFF, &off);
    draw(mesh, CULLING_ON, &on);
    draw(one_sided, CULLING_AUTO, &front);
    CHECK(compare(automatic, off).none(), "glass cube: automatic culling changes the picture");
    CHECK(compare(automatic, on).colors > 1000, "glass cube: its back can't be seen");
    CHECK(compare(front, on).none(), "glass cube: the back of a one-sided material shows");
}

// ---- shadows ----

/**
 * @brief a shadow is all or nothing: what hides at least half of the light casts the same one as something solid, all else none
 */
void test_shadow_maps() {
    renderer_t renderer(0);
    const auto shadow_of = [&](const material_t &material, const bool with_it = true) {
        material_library_t library = make_library(TEXTURES);
        library.materials[GLASS] = material;
        std::vector<face_t> faces = make_mess(40, 17);
        for (size_t f = 0; f < faces.size(); ++f) faces[f].material = f % 4 == 0 ? CHECKER : GLASS;
        if (!with_it) faces.erase(std::remove_if(faces.begin(), faces.end(), [](const face_t &f) { return f.material == GLASS; }), faces.end());
        const mesh_t mesh = make_mesh(faces, TEXTURES, 7, library);
        lighting_t lighting = lighting_preset(LIGHTING_SUN);
        shadow_map_t map;
        const mat4f_t identity = mat4f_identity();
        CHECK(shadow_map_aim(&map, lighting, 0, camera_t{}, {0.0f, 0.0f, 0.0f}, 2.0f, 200), "blended: no shadow map");
        renderer.render_shadow_map(&map, &mesh, &identity);
        return map.depth;
    };
    const auto material = [](const bool blended, const float alpha, const int image, const float cutoff) {
        material_t m;
        m.blended = blended;
        m.alpha = alpha;
        m.image = image;
        m.alpha_cutoff = cutoff;
        return m;
    };
    const std::vector<float> all = shadow_of(material(false, 1.0f, -1, 0.0f)), smoke = shadow_of(material(false, 1.0f, 1, 0.5f)), thick = shadow_of(material(false, 1.0f, 1, 0.5f / 0.75f));
    const std::vector<float> none = shadow_of(material(false, 1.0f, -1, 0.0f), false);
    const auto texels = [](const std::vector<float> &map) { return std::count_if(map.begin(), map.end(), [](const float z) { return z != INFINITY; }); };
    CHECK(texels(none) + 1000 < texels(thick) && texels(thick) + 300 < texels(smoke) && texels(smoke) + 1000 < texels(all), "blended: %zd, %zd, %zd and %zd texels in the shadow maps", texels(none),
          texels(thick), texels(smoke), texels(all));
    CHECK(shadow_of(material(true, 0.1f, -1, 0.0f)) == none && shadow_of(material(true, 0.49f, -1, 0.0f)) == none, "blended: a pane that hides less than half casts a shadow");
    CHECK(shadow_of(material(true, 0.51f, -1, 0.0f)) == all, "blended: the shadow of a pane that hides more than half");
    CHECK(shadow_of(material(true, 1.0f, 1, 0.0f)) == smoke, "blended: the shadow of smoke");
    CHECK(shadow_of(material(true, 0.75f, 1, 0.0f)) == thick, "blended: the shadow of thinner smoke");
    CHECK(shadow_of(material(true, 0.49f, 1, 0.0f)) == none, "blended: smoke that hides less than half casts a shadow");
}

/**
 * @brief the same for the soft shadows and the light between the surfaces
 */
void test_soft_shadows() {
    environment_t environment = environment_build([](const vec3f_t d) { return vec3f_t{1.0f + 0.5f * d.y, 1.0f, 1.0f + 0.3f * d.x}; }, 32);
    render_settings_t settings;
    settings.environment = &environment;
    settings.lighting.count = 0;
    renderer_t renderer(0);
    const auto soft_of = [&](const material_t &material) {
        material_library_t library = make_library(TEXTURES);
        library.materials[GLASS] = material;
        image_t nothing = smoke_image();
        for (uint32_t &p : nothing.pixels) p &= 0x00FFFFFFu;
        library.images.push_back(nothing);
        // a box without a front that is around everything
        std::vector<face_t> faces = {{{{-1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}, METAL}, {{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}, PLAIN},
                                     {{{-1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, 1.0f}}, PLAIN}};
        for (int i = 0; i < 5; ++i) {
            const float y = 0.3f + 0.35f * static_cast<float>(i);
            faces.push_back({{{-0.8f, y, 0.8f}, {0.7f, y, 0.8f}, {0.7f, y + 0.1f, -0.7f}, {-0.8f, y + 0.1f, -0.7f}}, GLASS});
        }
        const mesh_t mesh = make_mesh(faces, TEXTURES, 7, library);
        const placed_mesh_t placed = {&mesh, mat4f_identity()};
        soft_shadows_t soft;
        CHECK(soft_shadows_aim(&soft, &placed, 1, 0.0f, settings, SOFT_SHADOWS_MIN_DIRECTIONS, 2) && renderer.render_soft_shadows(&soft) && soft.ready, "blended: no soft shadows");
        std::vector<float> numbers = soft.points;
        numbers.insert(numbers.end(), soft.bounced.begin(), soft.bounced.end());
        for (const uint16_t v : soft.ground_light) numbers.push_back(static_cast<float>(v) / 65535.0f);
        numbers.insert(numbers.end(), soft.ground_bounced.begin(), soft.ground_bounced.end());
        return numbers;
    };
    // on average. a few of the millions of numbers can be further apart: how the triangles are sorted changes the last bits of a place,
    // these decide whether something is just in the way, and _mm256_rcp_ps() has other last bits on processors of another make
    const auto apart = [](const std::vector<float> &a, const std::vector<float> &b) {
        if (a.size() != b.size() || a.empty()) return static_cast<double>(INFINITY);
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) sum += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        return sum / static_cast<double>(a.size());
    };
    material_t solid, pane, holes, all_hole, smoke;
    solid.diffuse = pane.diffuse = holes.diffuse = smoke.diffuse = {0.9f, 0.4f, 0.3f};
    pane.blended = smoke.blended = true;
    holes.image = smoke.image = 1;
    all_hole.image = 3;
    holes.alpha_cutoff = all_hole.alpha_cutoff = 0.5f;
    // even a pane that casts no shadow needs to know how much light it gets itself, so there are more places than without any
    const std::vector<float> with = soft_of(solid), with_holes = soft_of(holes), without = soft_of(all_hole);
    CHECK(apart(without, with) > 0.005 && apart(with, with_holes) > 0.005 && apart(without, with_holes) > 0.005, "blended: panes don't change the soft shadows");
    pane.alpha = 0.3f;
    CHECK(apart(soft_of(pane), without) < 5e-5, "blended: thin panes change the soft shadows by %g", apart(soft_of(pane), without));
    pane.alpha = 0.7f;
    CHECK(apart(soft_of(pane), with) < 5e-5, "blended: the soft shadows of thick panes are %g off", apart(soft_of(pane), with));
    CHECK(apart(soft_of(smoke), with_holes) < 5e-5, "blended: the soft shadows of smoke are %g off", apart(soft_of(smoke), with_holes));
}

} // namespace

/**
 * @brief everything something can be seen through
 */
void run_blended_tests() {
    test_layers();
    test_mixing();
    test_mixing_brightness();
    test_behind_solid();
    test_against_reference();
    test_same_pictures();
    test_solid_layers();
    test_one_by_one();
    test_many_layers();
    test_faint_lamp();
    test_ties();
    test_background_behind();
    test_mesh_parts();
    test_culling_of_glass();
    test_shadow_maps();
    test_soft_shadows();
}
