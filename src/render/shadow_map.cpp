/**
 * @file
 * @brief aiming a shadow map at the scene
 */

#include "shadow_map.hpp"
#include <algorithm>
#include <cmath>

namespace openrast {

namespace {

vec3f_t cross(const vec3f_t a, const vec3f_t b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

} // namespace

bool shadow_map_aim(shadow_map_t *map, const lighting_t &lighting, const int light, const camera_t &camera, const vec3f_t center,
                    const float radius, const uint32_t size) {
    map->light = -1;
    map->empty = true;
    if (light < 0 || light >= std::min(lighting.count, MAX_LIGHTS)) return false;
    if (size == 0 || size > SHADOW_MAP_MAX_SIZE || !(radius > 0.0f) || !std::isfinite(radius)) return false;
    if (!std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z)) return false;

    vec3f_t d = lighting.lights[light].direction;
    if (lighting.lights[light].follow_camera) {
        // view space -> world space: the transpose of the camera rotation
        const mat4f_t r = camera_rotation(&camera);
        d = {r.m[0][0] * d.x + r.m[1][0] * d.y + r.m[2][0] * d.z,
             r.m[0][1] * d.x + r.m[1][1] * d.y + r.m[2][1] * d.z,
             r.m[0][2] * d.x + r.m[1][2] * d.y + r.m[2][2] * d.z};
    }
    const float length_squared = d.x * d.x + d.y * d.y + d.z * d.z;
    if (!(length_squared > 0.0f) || !std::isfinite(length_squared)) return false;
    const vec3f_t z = vec3f_normalize(d);

    // the light's view: z towards the light, x and y across, any up that isn't parallel to the light
    const vec3f_t up = std::fabs(z.y) < 0.99f ? vec3f_t{0.0f, 1.0f, 0.0f} : vec3f_t{1.0f, 0.0f, 0.0f};
    const vec3f_t x = vec3f_normalize(cross(up, z));
    const vec3f_t y = cross(z, x);

    // orthographic: the sphere fills the map, NDC depth -1 where it is closest to the light. a little extra room,
    // so a caster right on the sphere doesn't get clipped
    const float extent = radius * 1.01f;
    const float s = 1.0f / extent;
    const vec3f_t axes[3] = {x, y, {-z.x, -z.y, -z.z}};
    mat4f_t vp{};
    for (int row = 0; row < 3; ++row) {
        const vec3f_t a = axes[row];
        vp.m[row][0] = a.x * s;
        vp.m[row][1] = a.y * s;
        vp.m[row][2] = a.z * s;
        vp.m[row][3] = -(a.x * center.x + a.y * center.y + a.z * center.z) * s;
    }
    vp.m[3][3] = 1.0f;

    // NDC -> texels like the rasterizer's screen space: x to the right, y down
    const float half = static_cast<float>(size) * 0.5f;
    mat4f_t texel{};
    for (int c = 0; c < 4; ++c) {
        texel.m[0][c] = (vp.m[0][c] + vp.m[3][c]) * half;
        texel.m[1][c] = (vp.m[3][c] - vp.m[1][c]) * half;
        texel.m[2][c] = vp.m[2][c];
        texel.m[3][c] = vp.m[3][c];
    }

    map->size = size;
    map->light = light;
    map->direction = z;
    map->disc = lighting.lights[light].disc;
    map->radius = extent;
    map->texel = 2.0f * extent / static_cast<float>(size);
    map->view_projection = vp;
    map->world_to_texel = texel;
    map->depth.resize(static_cast<size_t>(size) * size);
    return true;
}

} // namespace openrast
