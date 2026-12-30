#pragma once

/**
 * @file
 * @brief orbit camera, view and projection matrices and fitting a model into view
 */

#include "../rasterizer/math/mat4.h"
#include "mesh.hpp"
#include <algorithm>
#include <cmath>

namespace openrast {

/**
 * @brief orbit camera, looks at target from distance
 * @note angles are in radians, the model gets scaled to fit a sphere with radius 1 around the origin
 */
struct camera_t {
    float fov_y = 1.0471976f; // 60 deg
    float near = 0.01f;
    float far = 100.0f;
    float distance = 3.0f;
    float yaw = 0.6f;
    float pitch = 0.35f;
    vec3f_t target = {0.0f, 0.0f, 0.0f};
};

constexpr float CAMERA_MIN_DISTANCE = 0.05f;
constexpr float CAMERA_MAX_DISTANCE = 50.0f;
constexpr float CAMERA_MAX_PITCH = 1.55f; // a bit less than 90 deg, so the view never flips over

inline mat4f_t camera_rotation(const camera_t *camera) {
    return mat4f_mul(mat4f_rotate_x(camera->pitch), mat4f_rotate_y(camera->yaw));
}

inline mat4f_t camera_view(const camera_t *camera) {
    return mat4f_mul(
        mat4f_translate(0.0f, 0.0f, -camera->distance),
        mat4f_mul(camera_rotation(camera), mat4f_translate(-camera->target.x, -camera->target.y, -camera->target.z))
    );
}

/**
 * @param aspect width / height
 */
inline mat4f_t camera_projection(const camera_t *camera, const float aspect) {
    return mat4f_perspective(camera->fov_y, aspect, camera->near, camera->far);
}

inline void camera_orbit(camera_t *camera, const float yaw, const float pitch) {
    constexpr float two_pi = 6.28318530718f;
    camera->yaw = std::fmod(yaw, two_pi);
    camera->pitch = std::clamp(pitch, -CAMERA_MAX_PITCH, CAMERA_MAX_PITCH);
}

/**
 * @brief moves closer (factor < 1) or further away (factor > 1)
 */
inline void camera_zoom(camera_t *camera, const float factor) {
    camera->distance = std::clamp(camera->distance * factor, CAMERA_MIN_DISTANCE, CAMERA_MAX_DISTANCE);
}

/**
 * @brief slides target sideways so the point under the cursor follows the mouse
 * @param dx_pixels mouse movement to the right
 * @param dy_pixels mouse movement down
 * @param viewport_height in pixels
 */
inline void camera_pan(camera_t *camera, const float dx_pixels, const float dy_pixels, const float viewport_height) {
    const mat4f_t rotation = camera_rotation(camera);

    // rows of the view rotation are the camera axes in world space
    const vec3f_t right = {rotation.m[0][0], rotation.m[0][1], rotation.m[0][2]};
    const vec3f_t up = {rotation.m[1][0], rotation.m[1][1], rotation.m[1][2]};

    const float world_per_pixel = 2.0f * camera->distance * std::tan(camera->fov_y * 0.5f) / std::max(viewport_height, 1.0f);
    const float move_right = -dx_pixels * world_per_pixel;
    const float move_up = dy_pixels * world_per_pixel;

    camera->target.x += right.x * move_right + up.x * move_up;
    camera->target.y += right.y * move_right + up.y * move_up;
    camera->target.z += right.z * move_right + up.z * move_up;
}

/**
 * @brief camera distance at which a sphere with radius 1 fits in the view, with a bit of margin
 * @param aspect width / height
 */
inline float fit_camera_distance(const camera_t *camera, const float aspect) {
    const float half_fov_y = camera->fov_y * 0.5f;
    const float half_fov_x = std::atan(std::tan(half_fov_y) * aspect);
    const float half_fov = std::min(half_fov_x, half_fov_y);

    constexpr float margin = 1.15f;
    return margin / std::sin(half_fov);
}

/**
 * @brief builds a matrix that moves the mesh center to the origin and scales it into a sphere with radius 1
 */
inline mat4f_t fit_model_matrix(const mesh_t *mesh) {
    if (mesh->positions.empty()) return mat4f_identity();

    vec3f_t min = {INFINITY, INFINITY, INFINITY};
    vec3f_t max = {-INFINITY, -INFINITY, -INFINITY};

    for (const vec3f_t &p : mesh->positions) {
        min = {std::min(min.x, p.x), std::min(min.y, p.y), std::min(min.z, p.z)};
        max = {std::max(max.x, p.x), std::max(max.y, p.y), std::max(max.z, p.z)};
    }

    const vec3f_t center = {(min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f, (min.z + max.z) * 0.5f};

    float radius_squared = 0.0f;
    for (const vec3f_t &p : mesh->positions) {
        const vec3f_t d = {p.x - center.x, p.y - center.y, p.z - center.z};
        radius_squared = std::max(radius_squared, d.x * d.x + d.y * d.y + d.z * d.z);
    }

    const float radius = std::sqrt(radius_squared);
    const float scale = radius > 0.0f ? 1.0f / radius : 1.0f;

    return mat4f_mul(mat4f_scale(scale), mat4f_translate(-center.x, -center.y, -center.z));
}

} // namespace openrast
