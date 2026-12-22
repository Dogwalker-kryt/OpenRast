/**
 * @file
 * @brief computed panoramas, and moving the sun in and out of one. panorama_blur() is in environment.cpp, it needs the maps
 *        from there
 */

#include "panorama.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace openrast {

namespace {

constexpr float PI = 3.14159265358979f;

/**
 * @brief where the pixels of a panorama lie on the unit sphere
 */
struct sphere_t {
    uint32_t width, height;
    float across, down; // one pixel in radians
    std::vector<float> x, z; // of the middle of every column, at the height of the horizon

    sphere_t(const uint32_t w, const uint32_t h) : width(w), height(h), across(2.0f * PI / static_cast<float>(w)), down(PI / static_cast<float>(h)), x(w), z(w) {
        for (uint32_t column = 0; column < w; ++column) {
            const vec3f_t d = direction(static_cast<float>(column) + 0.5f, 0.5f * static_cast<float>(h));
            x[column] = d.x;
            z[column] = d.z;
        }
    }

    /**
     * @brief the direction of a point of the picture, in pixels
     */
    vec3f_t direction(const float px, const float py) const {
        const float level = std::sin(py * down), turn = px * across - PI;
        return {level * std::sin(turn), std::cos(py * down), -level * std::cos(turn)};
    }

    /**
     * @brief of a pixel in this row
     */
    float solid_angle(const uint32_t row) const {
        return across * (std::cos(static_cast<float>(row) * down) - std::cos(static_cast<float>(row + 1) * down));
    }

    /**
     * @brief calls visit(column, direction) for the middles of all pixels in a row
     */
    template <typename Visit>
    void each_in_row(const uint32_t row, const Visit &visit) const {
        const float level = std::sin((static_cast<float>(row) + 0.5f) * down), up = std::cos((static_cast<float>(row) + 0.5f) * down);
        for (uint32_t column = 0; column < width; ++column) visit(column, vec3f_t{level * x[column], up, level * z[column]});
    }

    /**
     * @brief calls visit(row, column, distance_squared() to middle) for the pixels up to radius away from it, in radians
     */
    template <typename Visit>
    void each_around(const vec3f_t middle, const float radius, const Visit &visit) const;
};

/**
 * @brief how far two points of the unit sphere are apart, straight through it, squared. exact for small angles too
 */
float distance_squared(const vec3f_t a, const vec3f_t b) {
    const vec3f_t d = {a.x - b.x, a.y - b.y, a.z - b.z};
    return vec3f_dot(d, d);
}

/**
 * @brief distance_squared() of two points that angle lies between, up to half a turn
 */
float chord_squared(const float angle) {
    const float half = std::sin(0.5f * std::min(angle, PI));
    return 4.0f * half * half;
}

template <typename Visit>
void sphere_t::each_around(const vec3f_t middle, const float radius, const Visit &visit) const {
    const float place = std::acos(std::clamp(middle.y, -1.0f, 1.0f)) / down, reach = radius / down + 1.0f, limit = chord_squared(radius);
    const uint32_t last = static_cast<uint32_t>(std::min(place + reach, static_cast<float>(height) - 0.5f));
    for (uint32_t row = static_cast<uint32_t>(std::max(place - reach, 0.0f)); row <= last; ++row) {
        each_in_row(row, [&](const uint32_t column, const vec3f_t d) {
            const float distance = distance_squared(d, middle);
            if (distance <= limit) visit(row, column, distance);
        });
    }
}

bool has_pixels(const hdr_image_t &panorama) {
    return panorama.width > 0 && panorama.height > 0 && panorama.pixels.size() == static_cast<size_t>(panorama.width) * panorama.height;
}

float luminance(const vec3f_t c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

/**
 * @brief light with the direction it comes from: a vector as long as the light is strong. the sum of some that come from
 *        about the same direction is their light from the direction in between
 */
using flow_t = vec3f_t;

/**
 * @brief the light of a panorama, luminance times solid angle, from equal parts of the sphere about 1.5 degrees wide
 */
std::vector<flow_t> sum_up(const hdr_image_t &panorama, const sphere_t &sphere) {
    // rings around the vertical axis, cut into as many parts as fit
    const uint32_t rings = std::min(panorama.height, 120u);
    std::vector<size_t> first(rings + 1, 0);
    for (uint32_t i = 0; i < rings; ++i) {
        first[i + 1] = first[i] + std::max(static_cast<size_t>(2.0f * static_cast<float>(rings) * std::sin((static_cast<float>(i) + 0.5f) / static_cast<float>(rings) * PI)), size_t{4});
    }
    std::vector<flow_t> parts(first[rings], {0.0f, 0.0f, 0.0f});
    thread_pool_t pool(0);
    pool.parallel_for(rings, [&](const size_t ring, unsigned) {
        const size_t count = first[ring + 1] - first[ring];
        // the first row of a ring, rounded up
        const auto start = [&](const size_t i) { return static_cast<uint32_t>((i * panorama.height + rings - 1) / rings); };
        for (uint32_t row = start(ring); row < start(ring + 1); ++row) {
            const float angle = sphere.solid_angle(row);
            const uint32_t *pixels = &panorama.pixels[static_cast<size_t>(row) * panorama.width];
            sphere.each_in_row(row, [&](const uint32_t column, const vec3f_t d) {
                flow_t &part = parts[first[ring] + column * count / panorama.width];
                const float light = luminance(rgbe_unpack(pixels[column])) * angle;
                part = {part.x + d.x * light, part.y + d.y * light, part.z + d.z * light};
            });
        }
    });
    return parts;
}

} // namespace

uint32_t rgbe_pack(const vec3f_t rgb) {
    const auto clean = [](const float v) { return v > 0.0f ? std::min(v, 1e38f) : 0.0f; };
    const float r = clean(rgb.x), g = clean(rgb.y), b = clean(rgb.z);
    const float biggest = std::max({r, g, b});
    if (biggest < 1e-32f) return 0;
    // the exponent that leaves the biggest channel between 128 and 255
    int exponent = 0;
    std::frexp(biggest, &exponent);
    float scale = std::ldexp(1.0f, 8 - exponent);
    if (static_cast<int>(biggest * scale + 0.5f) == 256) {
        ++exponent;
        scale *= 0.5f;
    }
    const auto mantissa = [&](const float v) { return static_cast<uint32_t>(v * scale + 0.5f); };
    return (mantissa(r) << 24) | (mantissa(g) << 16) | (mantissa(b) << 8) | static_cast<uint32_t>(exponent + 128);
}

vec3f_t rgbe_unpack(const uint32_t pixel) {
    // 2^(exponent - 136), its bits put together. what is too small for a float is 0
    const uint32_t bits = static_cast<uint32_t>(std::max(static_cast<int>(pixel & 0xFF) - (136 - 127), 0)) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return {static_cast<float>(pixel >> 24) * scale, static_cast<float>((pixel >> 16) & 0xFF) * scale, static_cast<float>((pixel >> 8) & 0xFF) * scale};
}

hdr_image_t panorama_build(const std::function<vec3f_t(vec3f_t)> &radiance, const uint32_t width, const unsigned threads) {
    hdr_image_t out;
    out.width = std::clamp(width, 2u, IMAGE_MAX_SIDE);
    out.height = out.width / 2;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height);
    const sphere_t sphere(out.width, out.height);
    thread_pool_t pool(threads);
    pool.parallel_for(out.height, [&](const size_t row, unsigned) {
        uint32_t *pixels = &out.pixels[row * out.width];
        sphere.each_in_row(static_cast<uint32_t>(row), [&](const uint32_t column, const vec3f_t d) { pixels[column] = rgbe_pack(radiance(d)); });
    });
    return out;
}

bool panorama_take_sun(hdr_image_t *panorama, directional_light_t *sun) {
    // a lens smears the sun, and haze gives it a glow
    constexpr float REACH = 0.052f;
    if (!has_pixels(*panorama)) return false;
    const sphere_t sphere(panorama->width, panorama->height);
    const std::vector<flow_t> parts = sum_up(*panorama, sphere);
    const auto strength = [](const flow_t &f) { return vec3f_dot(f, f); };
    // no light has no direction, and neither has one that doesn't fit into a float
    const auto has_direction = [&](const flow_t &f) { return strength(f) > 0.0f && std::isfinite(strength(f)); };
    const flow_t strongest = *std::max_element(parts.begin(), parts.end(), [&](const flow_t &a, const flow_t &b) { return strength(a) < strength(b); });
    if (!has_direction(strongest)) return false;

    // the circle around the middle of the light, and as bright as its surroundings, the ring around the circle
    struct near_t {
        size_t pixel;
        uint32_t row, column;
    };
    std::vector<near_t> circle;
    std::vector<std::pair<float, size_t>> ring;
    vec3f_t middle = vec3f_normalize(strongest), level = {0.0f, 0.0f, 0.0f}, light = level;
    float peak = 0.0f;
    // the strongest part contains the sun somewhere, or a piece of it: so its middle has to be found first
    for (int round = 0; round < 4; ++round) {
        circle.clear();
        ring.clear();
        const float inside = chord_squared(REACH);
        sphere.each_around(middle, 1.5f * REACH, [&](const uint32_t row, const uint32_t column, const float distance) {
            const size_t pixel = static_cast<size_t>(row) * panorama->width + column;
            if (distance <= inside) circle.push_back({pixel, row, column});
            else ring.emplace_back(luminance(rgbe_unpack(panorama->pixels[pixel])), pixel);
        });
        if (circle.empty() || ring.empty()) return false;
        // nearly the brightest of its pixels: there can be trees and houses in the ring, the sun is in the sky between them
        const auto high = ring.begin() + static_cast<std::ptrdiff_t>(ring.size() * 9 / 10);
        std::nth_element(ring.begin(), high, ring.end());
        level = rgbe_unpack(panorama->pixels[high->second]);

        flow_t flow = {0.0f, 0.0f, 0.0f};
        light = flow;
        peak = 0.0f;
        for (const near_t &p : circle) {
            const vec3f_t color = rgbe_unpack(panorama->pixels[p.pixel]);
            const float angle = sphere.solid_angle(p.row) / PI;
            const vec3f_t more = {std::max(color.x - level.x, 0.0f) * angle, std::max(color.y - level.y, 0.0f) * angle, std::max(color.z - level.z, 0.0f) * angle};
            light = vec3f_add(light, more);
            const vec3f_t d = sphere.direction(static_cast<float>(p.column) + 0.5f, static_cast<float>(p.row) + 0.5f);
            const float strong = luminance(more);
            flow = {flow.x + d.x * strong, flow.y + d.y * strong, flow.z + d.z * strong};
            peak = std::max(peak, luminance(color));
        }
        if (!has_direction(flow)) return false;
        middle = vec3f_normalize(flow);
    }

    // what a surface that faces it gets from everywhere
    float all = 0.0f;
    for (const flow_t &part : parts) all += std::max(vec3f_dot(part, middle), 0.0f) / PI;
    // a disc of this size and as bright as the brightest pixel gives that light. what is bigger has no sharp shadows
    const float disc = std::sqrt(luminance(light) / peak);
    if (!(luminance(light) > 0.2f * all) || disc > 0.5f * REACH) return false;

    for (const near_t &p : circle) {
        const vec3f_t color = rgbe_unpack(panorama->pixels[p.pixel]);
        panorama->pixels[p.pixel] = rgbe_pack({std::min(color.x, level.x), std::min(color.y, level.y), std::min(color.z, level.z)});
    }
    *sun = {};
    sun->direction = middle;
    sun->diffuse = light;
    sun->specular = light;
    sun->follow_camera = false;
    sun->disc = std::max(disc, SUN_DISC);
    return true;
}

void panorama_add_disc(hdr_image_t *panorama, const directional_light_t &light) {
    const float length_squared = vec3f_dot(light.direction, light.direction), radius = std::min(light.disc, 1.0f);
    if (!has_pixels(*panorama) || !(radius > 0.0f) || !(length_squared > 0.0f) || !std::isfinite(length_squared)) return;
    const sphere_t sphere(panorama->width, panorama->height);
    const vec3f_t middle = vec3f_normalize(light.direction);

    // how much of a pixel it covers: all, nothing, or as much as of 16 x 16 points in it
    struct part_t {
        size_t pixel;
        float share;
    };
    std::vector<part_t> parts;
    float whole = 0.0f;
    const float edge = chord_squared(radius), reach = std::max(sphere.across, sphere.down);
    const float inner = radius > reach ? chord_squared(radius - reach) : 0.0f;
    sphere.each_around(middle, radius + reach, [&](const uint32_t row, const uint32_t column, const float distance) {
        int hits = 256;
        if (distance > inner) {
            hits = 0;
            for (int i = 0; i < 256; ++i) {
                const float x = static_cast<float>(column) + (static_cast<float>(i % 16) + 0.5f) / 16.0f, y = static_cast<float>(row) + (static_cast<float>(i / 16) + 0.5f) / 16.0f;
                hits += distance_squared(sphere.direction(x, y), middle) <= edge;
            }
        }
        if (hits == 0) return;
        parts.push_back({static_cast<size_t>(row) * panorama->width + column, static_cast<float>(hits) / 256.0f});
        whole += parts.back().share * sphere.solid_angle(row);
    });
    // it can be too small to meet any of the points
    if (parts.empty()) {
        const float x = (std::atan2(middle.x, -middle.z) + PI) / sphere.across, y = std::acos(std::clamp(middle.y, -1.0f, 1.0f)) / sphere.down;
        const uint32_t row = std::min(static_cast<uint32_t>(y), panorama->height - 1);
        parts.push_back({static_cast<size_t>(row) * panorama->width + std::min(static_cast<uint32_t>(std::max(x, 0.0f)), panorama->width - 1), 1.0f});
        whole = sphere.solid_angle(row);
    }

    // light of brightness 1 from a solid angle of pi makes a white surface that faces it white
    for (const part_t &part : parts) {
        const float scale = part.share * PI / whole;
        const vec3f_t old = rgbe_unpack(panorama->pixels[part.pixel]);
        panorama->pixels[part.pixel] = rgbe_pack({old.x + light.diffuse.x * scale, old.y + light.diffuse.y * scale, old.z + light.diffuse.z * scale});
    }
}

} // namespace openrast
