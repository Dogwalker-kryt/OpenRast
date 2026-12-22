/**
 * @file
 * @brief the physically based shading of SHADE_PBR, and the table of how much microfacets reflect
 */

#include "pbr.hpp"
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
 * @brief v[0] + v[1] * x + v[2] * y in the middle of 8 pixels in a row
 * @param first_x, first_y the leftmost one
 */
__always_inline void at_pixels(const vec3f_t *v, const int32_t first_x, const int32_t first_y, __m256 *out) {
    const __m256 x = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(first_x)), _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f));
    const float y = static_cast<float>(first_y) + 0.5f;
    out[0] = _mm256_fmadd_ps(x, _mm256_set1_ps(v[1].x), _mm256_set1_ps(v[0].x + v[2].x * y));
    out[1] = _mm256_fmadd_ps(x, _mm256_set1_ps(v[1].y), _mm256_set1_ps(v[0].y + v[2].y * y));
    out[2] = _mm256_fmadd_ps(x, _mm256_set1_ps(v[1].z), _mm256_set1_ps(v[0].z + v[2].z * y));
}

/**
 * @brief linear light as the screen shows it
 * @tparam Surface see tone_map()
 */
template <bool Surface>
__always_inline __m256i develop(const rgb8_t &light, const float exposure) {
    const __m256 e = _mm256_set1_ps(exposure);
    const rgb8_t mapped = tone_map<Surface>({_mm256_mul_ps(light.r, e), _mm256_mul_ps(light.g, e), _mm256_mul_ps(light.b, e)});
    return pack_rgb(linear_to_srgb(mapped.r), linear_to_srgb(mapped.g), linear_to_srgb(mapped.b));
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

__m256i pbr_shade(const pbr_frame_t &frame, const pbr_pixels_t &p) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 view[3];
    at_pixels(frame.view, p.x, p.y, view);
    normalize(view);

    // the material: base color, metallic, roughness, how much light from all around reaches it, and the light it gives off
    rgb8_t base = {_mm256_set1_ps(frame.base.x), _mm256_set1_ps(frame.base.y), _mm256_set1_ps(frame.base.z)};
    if (p.color) base = {base_color_to_linear(p.color[0]), base_color_to_linear(p.color[1]), base_color_to_linear(p.color[2])};
    __m256 metallic = _mm256_set1_ps(p.surface->metallic);
    __m256 roughness = _mm256_set1_ps(p.surface->roughness);
    __m256 around = _mm256_set1_ps(frame.environment_brightness);
    rgb8_t emitted = {_mm256_set1_ps(p.surface->emissive.x), _mm256_set1_ps(p.surface->emissive.y), _mm256_set1_ps(p.surface->emissive.z)};
    __m256 normal[3] = {p.normal[0], p.normal[1], p.normal[2]};
    if (p.uv) {
        const __m256 u = texture_wrap(p.uv[0]);
        const __m256 v = texture_wrap(p.uv[1]);
        const auto sample = [&](const texture_t &texture) { return sample_filtered(texture, frame.filter, u, v, p.ddx, p.ddy); };
        if (p.texture) {
            const rgb8_t t = texel_to_linear(sample(*p.texture));
            base = {_mm256_mul_ps(base.r, t.r), _mm256_mul_ps(base.g, t.g), _mm256_mul_ps(base.b, t.b)};
        }
        if (p.surface->surface_map) {
            const texel8_t t = sample(*p.surface->surface_map);
            const __m256 inv_255 = _mm256_set1_ps(1.0f / 255.0f);
            around = _mm256_mul_ps(around, _mm256_mul_ps(t.r, inv_255));
            roughness = _mm256_mul_ps(roughness, _mm256_mul_ps(t.g, inv_255));
            metallic = _mm256_mul_ps(metallic, _mm256_mul_ps(t.b, inv_255));
        }
        if (p.surface->emissive_map) {
            const rgb8_t t = texel_to_linear(sample(*p.surface->emissive_map));
            emitted = {_mm256_mul_ps(emitted.r, t.r), _mm256_mul_ps(emitted.g, t.g), _mm256_mul_ps(emitted.b, t.b)};
        }
        if (p.normal_map) apply_normal_map(sample(*p.normal_map), p.tangent, _mm256_set1_ps(p.bitangent_sign), normal);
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
    const rgb8_t reflection = environment_reflection(*frame.environment, _mm256_fmsub_ps(twice, normal[0], view[0]), _mm256_fmsub_ps(twice, normal[1], view[1]),
                                                     _mm256_fmsub_ps(twice, normal[2], view[2]), roughness);
    const rgb8_t irradiance = environment_irradiance(*frame.environment, normal[0], normal[1], normal[2]);
    __m256 light[3] = {
        _mm256_mul_ps(around, _mm256_fmadd_ps(scattered[0], irradiance.r, _mm256_mul_ps(mirrored[0], reflection.r))),
        _mm256_mul_ps(around, _mm256_fmadd_ps(scattered[1], irradiance.g, _mm256_mul_ps(mirrored[1], reflection.g))),
        _mm256_mul_ps(around, _mm256_fmadd_ps(scattered[2], irradiance.b, _mm256_mul_ps(mirrored[2], reflection.b)))
    };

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
            if (i == frame.shadowed && p.shadow) reaches = frame.shadow->lit(p.shadow[0], p.shadow[1], p.shadow[2]);
            const float color[3] = {l.color.x, l.color.y, l.color.z};
            for (int c = 0; c < 3; ++c) {
                const __m256 fresnel = _mm256_fmadd_ps(_mm256_sub_ps(one, f0[c]), grazing, f0[c]);
                const __m256 shine = _mm256_mul_ps(_mm256_mul_ps(highlight, gain[c]), fresnel);
                const __m256 sum = _mm256_fmadd_ps(scattered[c], n_dot_l, shine);
                light[c] = _mm256_fmadd_ps(_mm256_mul_ps(sum, reaches), _mm256_set1_ps(color[c]), light[c]);
            }
        }
    }

    return develop<true>({_mm256_add_ps(light[0], emitted.r), _mm256_add_ps(light[1], emitted.g), _mm256_add_ps(light[2], emitted.b)}, frame.exposure);
}

__m256i pbr_background(const background_frame_t &frame, const int32_t x, const int32_t y) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 view[3];
    at_pixels(frame.view, x, y, view);

    __m256 look[3] = {view[0], view[1], view[2]};
    __m256 on_ground = _mm256_setzero_ps();
    __m256 in_shadow = _mm256_setzero_ps();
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
            const __m256 low = _mm256_min_ps(s[0], s[1]), high = _mm256_max_ps(s[0], s[1]);
            const __m256 on_map = _mm256_and_ps(_mm256_cmp_ps(low, _mm256_set1_ps(-1.0f), _CMP_GT_OQ),
                                                _mm256_cmp_ps(high, _mm256_cvtepi32_ps(_mm256_add_epi32(frame.shadow.size, _mm256_set1_epi32(1))), _CMP_LT_OQ));
            if (_mm256_movemask_ps(_mm256_and_ps(on_map, on_ground)) != 0) {
                in_shadow = _mm256_and_ps(_mm256_sub_ps(one, frame.shadow.lit(s[0], s[1], s[2])), on_ground);
            }
        }
    }

    const rgb8_t light = panorama_sample(*frame.panorama, look[0], look[1], look[2]);
    const auto dim = [&](const __m256 c, const float share) {
        return _mm256_mul_ps(_mm256_mul_ps(c, _mm256_fnmadd_ps(in_shadow, _mm256_set1_ps(share), one)), _mm256_set1_ps(frame.brightness));
    };
    __m256 color[3] = {dim(light.r, frame.shadow_share.x), dim(light.g, frame.shadow_share.y), dim(light.b, frame.shadow_share.z)};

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
    return develop<false>({color[0], color[1], color[2]}, frame.exposure);
}

} // namespace openrast
