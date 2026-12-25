/**
 * @file
 * @brief the physically based shading of SHADE_PBR, and the table of how much microfacets reflect
 */

#include "pbr.hpp"
#include "glow.hpp"
#include "panorama_sample.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace openrast {

namespace {

// reflectance_table_t takes the average of this many microfacets times this many
constexpr int STEPS = 64;

struct turn_t {
    double cosine, sine;
};

/**
 * @brief both numbers of reflectance_table_t for one view angle and roughness: the average over the microfacets that can
 *        be seen, in steps that all have the same share of them (Heitz, "Sampling the GGX distribution of visible normals")
 * @param turns half a turn in even steps
 */
uint32_t integrate_reflectance(const double n_dot_v, const double roughness, const std::array<turn_t, STEPS> &turns) {
    const double a = roughness * roughness, a2 = a * a;
    // what Smith's masking function is made of, for light at this angle to the normal
    const auto lambda = [a2](const double cosine) { return (std::sqrt(1.0 + a2 * (1.0 - cosine * cosine) / (cosine * cosine)) - 1.0) * 0.5; };
    const double view_x = std::sqrt(1.0 - n_dot_v * n_dot_v), view_z = n_dot_v, view_lambda = lambda(n_dot_v);

    // the view direction where the microfacets are stretched to a half sphere
    const double length = std::sqrt(a2 * view_x * view_x + view_z * view_z);
    const double stretched_x = a * view_x / length, stretched_z = view_z / length;
    double all = 0.0, edge = 0.0;
    for (int i = 0; i < STEPS; ++i) {
        const double radius = std::sqrt((i + 0.5) / STEPS);
        for (const turn_t &turn : turns) {
            // a point on the half sphere's outline as seen from there. the two halves left and right are the same
            const double p1 = radius * turn.cosine;
            const double s = 0.5 * (1.0 + stretched_z);
            const double p2 = (1.0 - s) * std::sqrt(1.0 - p1 * p1) + s * radius * turn.sine;
            const double p3 = std::sqrt(std::max(1.0 - p1 * p1 - p2 * p2, 0.0));

            // the microfacet there, and the light it mirrors towards the viewer
            const double x = a * (p3 * stretched_x - p2 * stretched_z), y = a * p1, z = std::max(p2 * stretched_x + p3 * stretched_z, 0.0);
            const double scale = 1.0 / std::sqrt(x * x + y * y + z * z);
            const double v_dot_h = (view_x * x + view_z * z) * scale;
            const double n_dot_l = 2.0 * v_dot_h * z * scale - view_z;
            if (n_dot_l <= 0.0) continue;
            const double seen = (1.0 + view_lambda) / (1.0 + view_lambda + lambda(n_dot_l));
            const double away = 1.0 - v_dot_h, away2 = away * away;
            all += seen;
            edge += seen * away2 * away2 * away;
        }
    }
    const auto pack = [](const double sum) { return static_cast<uint32_t>(std::clamp(sum / (STEPS * STEPS), 0.0, 1.0) * 65535.0 + 0.5); };
    return (pack(all) << 16) | pack(edge);
}

/**
 * @brief a texel with a color as images have it, to linear light
 */
__always_inline rgb8_t texel_to_linear(const texel8_t &t) {
    const __m256 inv_255 = _mm256_set1_ps(1.0f / 255.0f);
    return {srgb_to_linear(_mm256_mul_ps(t.r, inv_255)), srgb_to_linear(_mm256_mul_ps(t.g, inv_255)), srgb_to_linear(_mm256_mul_ps(t.b, inv_255))};
}

__always_inline __m256 dot(const __m256 *a, const __m256 *b) {
    return _mm256_fmadd_ps(a[0], b[0], _mm256_fmadd_ps(a[1], b[1], _mm256_mul_ps(a[2], b[2])));
}

__always_inline void normalize(__m256 *v) {
    const __m256 scale = pbr_inverse_sqrt(dot(v, v));
    for (int i = 0; i < 3; ++i) v[i] = _mm256_mul_ps(v[i], scale);
}

__always_inline __m256 pow5(const __m256 x) {
    const __m256 x2 = _mm256_mul_ps(x, x);
    return _mm256_mul_ps(_mm256_mul_ps(x2, x2), x);
}

/**
 * @brief v[0] + v[1] * x + v[2] * y
 */
__always_inline void at_pixels(const vec3f_t *v, const __m256 x, const __m256 y, __m256 *out) {
    const auto at = [&](const float start, const float right, const float down) {
        return _mm256_fmadd_ps(x, _mm256_set1_ps(right), _mm256_fmadd_ps(y, _mm256_set1_ps(down), _mm256_set1_ps(start)));
    };
    out[0] = at(v[0].x, v[1].x, v[2].x);
    out[1] = at(v[0].y, v[1].y, v[2].y);
    out[2] = at(v[0].z, v[1].z, v[2].z);
}

/**
 * @brief what soft shadows make of the light from all around for 8 pixels
 */
struct open8_t {
    // how much of it gets there, from 0 to 1: of what the surface scatters, and of what it mirrors
    __m256 scattered;
    __m256 mirrored;
    // and what comes from other surfaces instead, only with soft_lookup_t::bounced
    rgb8_t to_scatter;
    rgb8_t to_mirror;
};

/**
 * @param surface the interpolated normal, unit
 * @param normal the one with the normal map, unit
 * @param mirror where the view is mirrored to, unit
 * @param n_dot_v normal . view, which is normal . mirror too
 */
__always_inline open8_t soft_shadows_open(const soft_lookup_t &soft, const pbr_pixels_t &p, const __m256 *surface, const __m256 *normal,
                                          const __m256 *mirror, const __m256 n_dot_v) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const auto clamp = [&](const __m256 v) { return _mm256_min_ps(_mm256_max_ps(v, zero), one); };

    // the place in the grid, and the normals in world space like it
    __m256 view[3];
    at_pixels(soft.view, p.x, p.y, view);
    const __m256 x = _mm256_fnmadd_ps(view[0], p.w, _mm256_set1_ps(soft.camera.x));
    const __m256 y = _mm256_fnmadd_ps(view[1], p.w, _mm256_set1_ps(soft.camera.y));
    const __m256 z = _mm256_fnmadd_ps(view[2], p.w, _mm256_set1_ps(soft.camera.z));
    const __m256 turn_cos = _mm256_set1_ps(soft.turn_cos), turn_sin = _mm256_set1_ps(soft.turn_sin);
    const auto to_world = [&](const __m256 *d, __m256 *out) {
        out[0] = _mm256_fmadd_ps(turn_cos, d[0], _mm256_mul_ps(turn_sin, d[2]));
        out[1] = d[1];
        out[2] = _mm256_fmsub_ps(turn_cos, d[2], _mm256_mul_ps(turn_sin, d[0]));
    };
    __m256 off[3], bumped[3], mirrored[3];
    to_world(surface, off);
    to_world(normal, bumped);
    to_world(mirror, mirrored);

    // a floor that lies on the ground is a part of it
    __m256 floor = zero, on_ground = zero;
    rgb8_t floor_bounced = {zero, zero, zero};
    if (soft.ground) {
        const __m256 height = _mm256_sub_ps(y, _mm256_set1_ps(soft.height));
        const __m256 close = _mm256_and_ps(_mm256_cmp_ps(height, _mm256_set1_ps(SOFT_FLOOR_HEIGHT), _CMP_LT_OQ), _mm256_cmp_ps(height, _mm256_set1_ps(-SOFT_FLOOR_DEPTH), _CMP_GT_OQ));
        floor = _mm256_and_ps(close, _mm256_cmp_ps(off[1], _mm256_set1_ps(SOFT_FLOOR_UP), _CMP_GT_OQ));
        const int lanes = _mm256_movemask_ps(floor);
        if (lanes != 0) {
            on_ground = soft_shadows_on_ground(soft, soft.ground, x, z);
            if (soft.ground_bounced) floor_bounced = soft_bounced_on_ground(soft, x, z);
        }
        if (lanes == 0xFF) return {on_ground, on_ground, floor_bounced, floor_bounced};
    }

    // looked up so far off the surface that none of the points around the place lies behind it
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 far = _mm256_add_ps(_mm256_andnot_ps(sign, off[0]), _mm256_add_ps(_mm256_andnot_ps(sign, off[1]), _mm256_andnot_ps(sign, off[2])));
    const soft_places8_t places = soft_places(soft, _mm256_fmadd_ps(off[0], far, x), _mm256_fmadd_ps(off[1], far, y), _mm256_fmadd_ps(off[2], far, z));
    const soft_light8_t light = soft_shadows_at(soft, places);
    const auto towards = [](const __m256 *l, const __m256 *n) { return _mm256_add_ps(l[0], dot(l + 1, n)); };

    // a mirroring surface sees the light around one direction, as if it were a dull one that faces halfway there: as much of
    // that one's light as the surface itself doesn't hide
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 scale = pbr_inverse_sqrt(_mm256_fmadd_ps(n_dot_v, _mm256_set1_ps(2.0f), _mm256_set1_ps(2.0f)));
    __m256 middle[3];
    for (int i = 0; i < 3; ++i) middle[i] = _mm256_mul_ps(_mm256_add_ps(bumped[i], mirrored[i]), scale);
    const __m256 seen = _mm256_fmadd_ps(dot(bumped, middle), half, half);
    open8_t out;
    out.scattered = _mm256_blendv_ps(clamp(towards(light.shares[0], bumped)), on_ground, floor);
    out.mirrored = _mm256_blendv_ps(clamp(_mm256_div_ps(towards(light.shares[1], middle), seen)), on_ground, floor);
    if (soft.bounced) {
        const soft_bounced8_t bounced = soft_bounced_at(soft, places);
        const auto light_for = [&](const __m256 *n) -> rgb8_t {
            const auto of = [&](const int c, const __m256 on_floor) { return _mm256_blendv_ps(_mm256_max_ps(towards(bounced.colors[c], n), zero), on_floor, floor); };
            return {of(0, floor_bounced.r), of(1, floor_bounced.g), of(2, floor_bounced.b)};
        };
        out.to_scatter = light_for(bumped);
        out.to_mirror = light_for(middle);
    }
    return out;
}

/**
 * @brief linear light as the screen shows it
 * @tparam Surface see tone_map()
 * @param glow see pbr_frame_t
 */
template <bool Surface>
__always_inline __m256i develop(const rgb8_t &light, const float exposure, const __m256i glow) {
    const __m256 e = _mm256_set1_ps(exposure);
    const rgb8_t exposed = {_mm256_mul_ps(light.r, e), _mm256_mul_ps(light.g, e), _mm256_mul_ps(light.b, e)};
    const rgb8_t mapped = tone_map<Surface>(exposed);
    const __m256i pixels = pack_rgb(linear_to_srgb(mapped.r), linear_to_srgb(mapped.g), linear_to_srgb(mapped.b));
    // max(nan, 0) is 0
    const auto clean = [](const __m256 v) { return _mm256_max_ps(v, _mm256_setzero_ps()); };
    return keep_brightness(pixels, _mm256_max_ps(clean(exposed.r), _mm256_max_ps(clean(exposed.g), clean(exposed.b))), glow);
}

} // namespace

const reflectance_table_t &reflectance_table() {
    static const reflectance_table_t table = [] {
        constexpr int SIZE = reflectance_table_t::SIZE;
        constexpr double PI = 3.14159265358979323846;
        std::array<turn_t, STEPS> turns;
        for (int j = 0; j < STEPS; ++j) {
            const double turn = PI * ((j + 0.5) / STEPS - 0.5);
            turns[static_cast<size_t>(j)] = {std::cos(turn), std::sin(turn)};
        }
        reflectance_table_t t;
        parallel_for(SIZE, 0, [&](const size_t y) {
            for (size_t x = 0; x < SIZE; ++x) {
                const double root = static_cast<double>(x) / (SIZE - 1), roughness = static_cast<double>(y) / (SIZE - 1);
                // a perfect mirror has no microfacets, and nothing can be seen edge on: just next to it instead
                t.entries[y * SIZE + x] = integrate_reflectance(std::max(root * root, 1e-4), std::max(roughness, 0.02), turns);
            }
        });
        return t;
    }();
    return table;
}

__m256i pbr_shade(const pbr_frame_t &frame, const pbr_material_t &material, const pbr_pixels_t &p) {
    const pbr_surface_t &made_of = *material.surface;
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 view[3];
    at_pixels(frame.view, p.x, p.y, view);
    normalize(view);

    // the material: base color, metallic, roughness, how much light from all around reaches it, and the light it gives off
    rgb8_t base = {_mm256_set1_ps(frame.base.x), _mm256_set1_ps(frame.base.y), _mm256_set1_ps(frame.base.z)};
    if (p.color) base = {base_color_to_linear(p.color[0]), base_color_to_linear(p.color[1]), base_color_to_linear(p.color[2])};
    __m256 metallic = _mm256_set1_ps(made_of.metallic);
    __m256 roughness = _mm256_set1_ps(made_of.roughness);
    __m256 around = _mm256_set1_ps(frame.environment_brightness);
    __m256 occlusion = one;
    rgb8_t emitted = {_mm256_set1_ps(made_of.emissive.x), _mm256_set1_ps(made_of.emissive.y), _mm256_set1_ps(made_of.emissive.z)};
    __m256 normal[3] = {p.normal[0], p.normal[1], p.normal[2]};
    __m256 surface[3] = {normal[0], normal[1], normal[2]};
    if (p.uv) {
        const auto sample = [&](const texture_t &texture) { return texture_sample(texture, frame.filter, p.uv[0], p.uv[1], p.ddx, p.ddy); };
        if (material.texture) {
            const rgb8_t t = texel_to_linear(sample(*material.texture));
            base = {_mm256_mul_ps(base.r, t.r), _mm256_mul_ps(base.g, t.g), _mm256_mul_ps(base.b, t.b)};
        }
        if (made_of.surface_map) {
            const texel8_t t = sample(*made_of.surface_map);
            const __m256 inv_255 = _mm256_set1_ps(1.0f / 255.0f);
            occlusion = _mm256_mul_ps(t.r, inv_255);
            around = _mm256_mul_ps(around, occlusion);
            roughness = _mm256_mul_ps(roughness, _mm256_mul_ps(t.g, inv_255));
            metallic = _mm256_mul_ps(metallic, _mm256_mul_ps(t.b, inv_255));
        }
        if (made_of.emissive_map) {
            const rgb8_t t = texel_to_linear(sample(*made_of.emissive_map));
            emitted = {_mm256_mul_ps(emitted.r, t.r), _mm256_mul_ps(emitted.g, t.g), _mm256_mul_ps(emitted.b, t.b)};
        }
        if (material.normal_map) apply_normal_map(sample(*material.normal_map), p.tangent, p.bitangent_sign, normal);
    }
    normalize(normal);

    // interpolated normals can point a bit away from the camera at the outline, they count as if they pointed towards it
    const __m256 facing = dot(normal, view);
    const __m256 n_dot_v = _mm256_min_ps(_mm256_max_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), facing), _mm256_set1_ps(1e-4f)), one);

    // a metal mirrors light in its color and scatters none, everything else mirrors a bit of white and scatters its color
    const __m256 dielectric = _mm256_set1_ps(PBR_DIELECTRIC_REFLECTANCE);
    const __m256 not_metal = _mm256_sub_ps(one, metallic);
    const __m256 f0[3] = {_mm256_fmadd_ps(_mm256_sub_ps(base.r, dielectric), metallic, dielectric),
                          _mm256_fmadd_ps(_mm256_sub_ps(base.g, dielectric), metallic, dielectric),
                          _mm256_fmadd_ps(_mm256_sub_ps(base.b, dielectric), metallic, dielectric)};

    // light that hits another microfacet on its way out isn't lost, it gets out later: scaled up by gain a white metal
    // reflects everything. what is mirrored doesn't get scattered, so no surface gives back more light than it gets
    const reflectance8_t reflectance = reflectance_lookup(*frame.reflectance, n_dot_v, roughness);
    const __m256 slope = _mm256_sub_ps(reflectance.all, reflectance.edge);
    const __m256 lost = _mm256_sub_ps(_mm256_div_ps(one, reflectance.all), one);
    const __m256 base_color[3] = {base.r, base.g, base.b};
    __m256 gain[3], mirrored[3], scattered[3];
    for (int c = 0; c < 3; ++c) {
        gain[c] = _mm256_fmadd_ps(f0[c], lost, one);
        mirrored[c] = _mm256_mul_ps(_mm256_fmadd_ps(f0[c], slope, reflectance.edge), gain[c]);
        scattered[c] = _mm256_mul_ps(_mm256_mul_ps(base_color[c], not_metal), _mm256_sub_ps(one, mirrored[c]));
    }

    // the light from all around, looked up where the view is mirrored to
    const __m256 twice = _mm256_add_ps(n_dot_v, n_dot_v);
    const __m256 mirror[3] = {_mm256_fmsub_ps(twice, normal[0], view[0]), _mm256_fmsub_ps(twice, normal[1], view[1]), _mm256_fmsub_ps(twice, normal[2], view[2])};
    rgb8_t reflection = environment_reflection(*frame.environment, mirror[0], mirror[1], mirror[2], roughness, !made_of.surface_map);
    rgb8_t irradiance = environment_irradiance(*frame.environment, normal[0], normal[1], normal[2]);
    __m256 light[3] = {zero, zero, zero};
    if (frame.soft.points) {
        normalize(surface);
        const open8_t open = soft_shadows_open(frame.soft, p, surface, normal, mirror, n_dot_v);
        // an occlusion map has the small folds, soft shadows the big ones: the darker one of them counts. around has the
        // map's share already. min(nan, 1) is 1, for a map that is black
        const auto dim = [&](rgb8_t *c, const __m256 share) {
            const __m256 rest = _mm256_min_ps(_mm256_div_ps(share, occlusion), one);
            *c = {_mm256_mul_ps(c->r, rest), _mm256_mul_ps(c->g, rest), _mm256_mul_ps(c->b, rest)};
        };
        dim(&irradiance, open.scattered);
        dim(&reflection, open.mirrored);
        if (frame.soft.bounced) {
            light[0] = _mm256_mul_ps(occlusion, _mm256_fmadd_ps(scattered[0], open.to_scatter.r, _mm256_mul_ps(mirrored[0], open.to_mirror.r)));
            light[1] = _mm256_mul_ps(occlusion, _mm256_fmadd_ps(scattered[1], open.to_scatter.g, _mm256_mul_ps(mirrored[1], open.to_mirror.g)));
            light[2] = _mm256_mul_ps(occlusion, _mm256_fmadd_ps(scattered[2], open.to_scatter.b, _mm256_mul_ps(mirrored[2], open.to_mirror.b)));
        }
    }
    light[0] = _mm256_fmadd_ps(around, _mm256_fmadd_ps(scattered[0], irradiance.r, _mm256_mul_ps(mirrored[0], reflection.r)), light[0]);
    light[1] = _mm256_fmadd_ps(around, _mm256_fmadd_ps(scattered[1], irradiance.g, _mm256_mul_ps(mirrored[1], reflection.g)), light[1]);
    light[2] = _mm256_fmadd_ps(around, _mm256_fmadd_ps(scattered[2], irradiance.b, _mm256_mul_ps(mirrored[2], reflection.b)), light[2]);

    if (frame.light_count > 0) {
        const __m256 clamped = _mm256_max_ps(roughness, _mm256_set1_ps(PBR_MIN_ROUGHNESS));
        const __m256 a = _mm256_mul_ps(clamped, clamped);
        const __m256 a2 = _mm256_mul_ps(a, a);
        const __m256 one_minus_a2 = _mm256_sub_ps(one, a2);
        const __m256 view_part = _mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_mul_ps(n_dot_v, n_dot_v), one_minus_a2, a2));
        for (int i = 0; i < frame.light_count; ++i) {
            const auto &l = frame.lights[i];
            const __m256 to_light[3] = {_mm256_set1_ps(l.direction.x), _mm256_set1_ps(l.direction.y), _mm256_set1_ps(l.direction.z)};
            const __m256 n_dot_l = _mm256_max_ps(dot(normal, to_light), zero);
            if (_mm256_movemask_ps(_mm256_cmp_ps(n_dot_l, zero, _CMP_GT_OQ)) == 0) continue;

            // h is halfway between the light and the viewer: |v + l|^2 = 2 + 2 v . l, and v . h = |v + l| / 2
            const __m256 v_dot_l = dot(view, to_light);
            const __m256 squared = _mm256_max_ps(_mm256_fmadd_ps(v_dot_l, _mm256_set1_ps(2.0f), _mm256_set1_ps(2.0f)), zero);
            const __m256 inverse = pbr_inverse_sqrt(squared);
            const __m256 n_dot_h = _mm256_min_ps(_mm256_mul_ps(_mm256_add_ps(n_dot_v, n_dot_l), inverse), one);
            const __m256 v_dot_h = _mm256_min_ps(_mm256_mul_ps(_mm256_mul_ps(squared, inverse), _mm256_set1_ps(0.5f)), one);

            // how many microfacets mirror the light to the viewer (GGX, times pi), how many of them both can see (Smith),
            // and how much they reflect at that angle (Schlick)
            const __m256 h2 = _mm256_mul_ps(n_dot_h, n_dot_h);
            const __m256 t = _mm256_fmadd_ps(h2, a2, _mm256_sub_ps(one, h2));
            const __m256 light_part = _mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_mul_ps(n_dot_l, n_dot_l), one_minus_a2, a2));
            const __m256 masking = _mm256_fmadd_ps(n_dot_l, view_part, _mm256_mul_ps(n_dot_v, light_part));
            const __m256 highlight = _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(a2, _mm256_set1_ps(0.5f)), n_dot_l), _mm256_mul_ps(_mm256_mul_ps(t, t), masking));
            const __m256 grazing = pow5(_mm256_sub_ps(one, v_dot_h));

            __m256 reaches = one;
            if (i == frame.shadowed && p.shadow) {
                const __m256 facing = _mm256_cmp_ps(n_dot_l, zero, _CMP_GT_OQ);
                reaches = frame.shadow->lit(p.shadow[0], p.shadow[1], p.shadow[2], p.normal[0], p.normal[1], p.normal[2], facing);
            }
            const float color[3] = {l.color.x, l.color.y, l.color.z};
            for (int c = 0; c < 3; ++c) {
                const __m256 fresnel = _mm256_fmadd_ps(_mm256_sub_ps(one, f0[c]), grazing, f0[c]);
                const __m256 shine = _mm256_mul_ps(_mm256_mul_ps(highlight, gain[c]), fresnel);
                const __m256 sum = _mm256_fmadd_ps(scattered[c], n_dot_l, shine);
                light[c] = _mm256_fmadd_ps(_mm256_mul_ps(sum, reaches), _mm256_set1_ps(color[c]), light[c]);
            }
        }
    }

    return develop<true>({_mm256_add_ps(light[0], emitted.r), _mm256_add_ps(light[1], emitted.g), _mm256_add_ps(light[2], emitted.b)}, frame.exposure, frame.glow);
}

__m256i pbr_shade_some_unlit(const pbr_frame_t &frame, const pbr_material_t &material, const pbr_pixels_t &p) {
    if (!material.surface->unlit) {
        const __m256i pixels = pbr_shade(frame, material, p);
        // almost 16 times as bright as the screen is the most that a pixel can say. a layer leaves the last step to the unlit ones
        return frame.layers ? _mm256_max_epu8(pixels, _mm256_set1_epi32(1 << 24)) : pixels;
    }
    rgb8_t color = {_mm256_set1_ps(frame.base.x), _mm256_set1_ps(frame.base.y), _mm256_set1_ps(frame.base.z)};
    if (p.color) color = {base_color_to_linear(p.color[0]), base_color_to_linear(p.color[1]), base_color_to_linear(p.color[2])};
    if (material.texture) {
        const rgb8_t t = texel_to_linear(texture_sample(*material.texture, frame.filter, p.uv[0], p.uv[1], p.ddx, p.ddy));
        color = {_mm256_mul_ps(color.r, t.r), _mm256_mul_ps(color.g, t.g), _mm256_mul_ps(color.b, t.b)};
    }
    // an A of 255, it is never too bright for the screen: something white doesn't glow
    const __m256i pixels = pack_rgb(linear_to_srgb(color.r), linear_to_srgb(color.g), linear_to_srgb(color.b));
    return frame.layers ? _mm256_and_si256(pixels, _mm256_set1_epi32(0xFFFFFF)) : pixels;
}

__m256i pbr_background(const background_frame_t &frame, const int32_t first_x, const int32_t first_y) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 x = pixel_middles_x(first_x), y = pixel_middles_y(first_y);
    __m256 view[3];
    at_pixels(frame.view, x, y, view);

    __m256 look[3] = {view[0], view[1], view[2]};
    __m256 on_ground = _mm256_setzero_ps();
    __m256 in_shadow = _mm256_setzero_ps(), in_soft_shadow = _mm256_setzero_ps();
    rgb8_t bounced = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    if (frame.ground) {
        // where the view hits the ground. close to the horizon that is far away, but never infinitely far
        on_ground = _mm256_cmp_ps(view[1], _mm256_setzero_ps(), _CMP_LT_OQ);
        const __m256 down = _mm256_max_ps(_mm256_xor_ps(view[1], _mm256_set1_ps(-0.0f)), _mm256_set1_ps(1e-6f));
        const __m256 far = _mm256_div_ps(_mm256_set1_ps(frame.above), down);
        if (frame.eye > 0.0f) {
            look[0] = _mm256_blendv_ps(view[0], _mm256_fmadd_ps(view[0], far, _mm256_set1_ps(frame.camera.x)), on_ground);
            look[1] = _mm256_blendv_ps(view[1], _mm256_set1_ps(-frame.eye), on_ground);
            look[2] = _mm256_blendv_ps(view[2], _mm256_fmadd_ps(view[2], far, _mm256_set1_ps(frame.camera.z)), on_ground);
        }
        if (frame.shadow.depth) {
            __m256 s[3];
            at_pixels(frame.shadow_view, x, y, s);
            s[0] = _mm256_fmadd_ps(s[0], far, _mm256_set1_ps(frame.shadow_camera.x));
            s[1] = _mm256_fmadd_ps(s[1], far, _mm256_set1_ps(frame.shadow_camera.y));
            s[2] = _mm256_fmadd_ps(s[2], far, _mm256_set1_ps(frame.shadow_camera.z));
            // only a small part of the ground is on the map
            const __m256 looked_up = _mm256_and_ps(on_ground, frame.shadow.on_map(s[0], s[1], s[2]));
            if (_mm256_movemask_ps(looked_up) != 0) {
                const __m256 zero = _mm256_setzero_ps();
                in_shadow = _mm256_and_ps(_mm256_sub_ps(one, frame.shadow.lit(s[0], s[1], s[2], zero, one, zero, looked_up)), looked_up);
            }
        }
        if (frame.soft.ground) {
            __m256 back[3];
            at_pixels(frame.soft.view, x, y, back);
            const __m256 place_x = _mm256_fnmadd_ps(back[0], far, _mm256_set1_ps(frame.soft.camera.x)), place_z = _mm256_fnmadd_ps(back[2], far, _mm256_set1_ps(frame.soft.camera.z));
            const __m256 open = soft_shadows_on_ground(frame.soft, frame.soft.ground, place_x, place_z);
            in_soft_shadow = _mm256_and_ps(_mm256_sub_ps(one, open), on_ground);
            if (frame.soft.ground_bounced) bounced = soft_bounced_on_ground(frame.soft, place_x, place_z);
        }
    }

    const rgb8_t light = panorama_sample(*frame.panorama, look[0], look[1], look[2]);
    // the ground gets less light in the shadows, and more where there are surfaces around it
    const auto light_up = [&](const __m256 c, const float share, const float around, const __m256 more, const float per_light) {
        const __m256 rest = _mm256_fnmadd_ps(in_soft_shadow, _mm256_set1_ps(around), _mm256_fnmadd_ps(in_shadow, _mm256_set1_ps(share), one));
        const __m256 all = _mm256_fmadd_ps(_mm256_and_ps(more, on_ground), _mm256_set1_ps(per_light), rest);
        return _mm256_mul_ps(_mm256_mul_ps(c, all), _mm256_set1_ps(frame.brightness));
    };
    __m256 color[3] = {light_up(light.r, frame.shadow_share.x, frame.around_share.x, bounced.r, frame.per_light.x),
                       light_up(light.g, frame.shadow_share.y, frame.around_share.y, bounced.g, frame.per_light.y),
                       light_up(light.b, frame.shadow_share.z, frame.around_share.z, bounced.b, frame.per_light.z)};

    if (frame.disc_count > 0) {
        normalize(view);
        for (int i = 0; i < frame.disc_count; ++i) {
            const auto &d = frame.discs[i];
            const __m256 middle[3] = {_mm256_set1_ps(d.direction.x), _mm256_set1_ps(d.direction.y), _mm256_set1_ps(d.direction.z)};
            const __m256 inside = _mm256_mul_ps(_mm256_sub_ps(dot(view, middle), _mm256_set1_ps(d.edge)), _mm256_set1_ps(d.slope));
            const __m256 share = _mm256_andnot_ps(on_ground, _mm256_min_ps(_mm256_max_ps(inside, _mm256_setzero_ps()), one));
            color[0] = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.x), color[0]);
            color[1] = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.y), color[1]);
            color[2] = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.z), color[2]);
        }
    }
    return develop<false>({color[0], color[1], color[2]}, frame.exposure, frame.glow);
}

} // namespace openrast
