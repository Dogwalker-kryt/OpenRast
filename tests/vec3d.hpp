#pragma once

/**
 * @file
 * @brief vectors in double and the curves of the screen, for the tests that compute what a picture should look like
 */

#include "../src/render/camera.hpp"
#include "../src/render/environment_sample.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>

constexpr double PI = 3.14159265358979323846;

struct vec3d_t {
    double x, y, z;
};

inline vec3d_t operator+(const vec3d_t a, const vec3d_t b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3d_t operator-(const vec3d_t a, const vec3d_t b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3d_t operator*(const vec3d_t a, const double s) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3d_t operator*(const vec3d_t a, const vec3d_t b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline double dot(const vec3d_t a, const vec3d_t b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3d_t cross(const vec3d_t a, const vec3d_t b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline vec3d_t unit(const vec3d_t v) { return v * (1.0 / std::sqrt(dot(v, v))); }
inline vec3d_t to_double(const vec3f_t v) { return {v.x, v.y, v.z}; }
inline vec3f_t to_float(const vec3d_t v) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)}; }

/**
 * @brief the biggest difference of a channel
 */
inline double difference(const vec3d_t a, const vec3d_t b) {
    return std::max({std::fabs(a.x - b.x), std::fabs(a.y - b.y), std::fabs(a.z - b.z)});
}

inline vec3d_t random_direction(std::mt19937 &rng) {
    std::normal_distribution<double> normal;
    vec3d_t d;
    do {
        d = {normal(rng), normal(rng), normal(rng)};
    } while (dot(d, d) < 1e-6);
    return unit(d);
}

/**
 * @return one of the 8 colors
 */
inline vec3d_t lane(const openrast::rgb8_t &c, const int i) {
    alignas(32) float r[8], g[8], b[8];
    _mm256_store_ps(r, c.r);
    _mm256_store_ps(g, c.g);
    _mm256_store_ps(b, c.b);
    return {r[i], g[i], b[i]};
}

/**
 * @brief d turned by angle around the y axis, counterclockwise seen from above
 */
inline vec3d_t turned(const vec3d_t d, const double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {c * d.x + s * d.z, d.y, c * d.z - s * d.x};
}

/**
 * @brief what the pixels of a picture see, from the matrices of the camera
 */
struct view_t {
    mat4f_t view, projection;
    double width, height;

    view_t(const openrast::camera_t &camera, const uint32_t w, const uint32_t h)
        : view(openrast::camera_view(&camera)), projection(openrast::camera_projection(&camera, static_cast<float>(w) / static_cast<float>(h))), width(w), height(h) {}

    /**
     * @brief a direction in view space as one in world space
     */
    vec3d_t to_world(const vec3d_t d) const {
        const auto row = [&](const int i) { return view.m[0][i] * d.x + view.m[1][i] * d.y + view.m[2][i] * d.z; };
        return {row(0), row(1), row(2)};
    }

    /**
     * @brief where the camera is
     */
    vec3d_t eye() const { return to_world({-view.m[0][3], -view.m[1][3], -view.m[2][3]}); }

    /**
     * @brief the direction in which the middle of a pixel looks, unit, world space
     */
    vec3d_t ray(const uint32_t x, const uint32_t y) const {
        return unit(to_world({((x + 0.5) / width * 2.0 - 1.0) / projection.m[0][0], (1.0 - (y + 0.5) / height * 2.0) / projection.m[1][1], -1.0}));
    }
};

inline int channel(const uint32_t color, const int shift) {
    return static_cast<int>(color >> shift & 0xFF);
}

/**
 * @return the biggest difference of the four channels
 */
inline int color_difference(const uint32_t a, const uint32_t b) {
    int worst = 0;
    for (const int shift : {0, 8, 16, 24}) worst = std::max(worst, std::abs(channel(a, shift) - channel(b, shift)));
    return worst;
}

inline double srgb_encode(const double v) {
    return v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
}

inline double srgb_decode(const double c) {
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

/**
 * @brief the second half of the PBR neutral tone mapper, from its specification: bright colors get squeezed into what is
 *        left below 1 and lose their color
 */
inline vec3d_t compress_bright(const vec3d_t color) {
    constexpr double start = 0.8 - 0.04, desaturation = 0.15;
    const double peak = std::max({color.x, color.y, color.z});
    if (peak < start) return color;
    const double d = 1.0 - start, new_peak = 1.0 - d * d / (peak + d - start);
    const double g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    const vec3d_t scaled = color * (new_peak / peak);
    return scaled * (1.0 - g) + vec3d_t{new_peak, new_peak, new_peak} * g;
}

/**
 * @brief a color from 0 to 1 as the framebuffer has it
 */
inline uint32_t to_argb(const vec3d_t c) {
    const auto quantize = [](const double v) { return static_cast<uint32_t>(std::clamp(srgb_encode(std::clamp(v, 0.0, 1.0)), 0.0, 1.0) * 255.0 + 0.5); };
    return 0xFF000000u | quantize(c.x) << 16 | quantize(c.y) << 8 | quantize(c.z);
}
