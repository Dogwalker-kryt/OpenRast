#pragma once

/**
 * @file
 * @brief the lights in view space, blinn phong and the per pixel shaders
 */

#include "../rasterizer/math/mat4.h"
#include "../rasterizer/simd/loads.hpp"
#include "../rasterizer/vector/vec.h"
#include "lighting.hpp"
#include "texture_sample.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace openrast {

/**
 * @brief a directional light in view space, ready for shading
 * @note the viewer is treated as infinitely far away, so the half vector is the same for every pixel
 */
struct view_light_t {
    vec3f_t direction; // unit, points towards the light
    vec3f_t half;      // unit, halfway between direction and the viewer (0, 0, 1)
    vec3f_t diffuse;
    vec3f_t specular;
};

/**
 * @brief the lights of a frame, in view space
 */
struct frame_lights_t {
    vec3f_t ambient;
    int count;
    view_light_t lights[MAX_LIGHTS];
    int shadowed; // index into lights of the one a shadow map dims, -1 = none
};

/**
 * @brief turns the lights into view space
 * @param view_rotation world space -> view space, camera_rotation(), for the lights that don't follow the camera
 * @param shadowed index into lighting.lights of the light that has a shadow map, -1 = none
 * @note lights whose direction has no length or isn't finite are left out
 */
inline frame_lights_t lights_in_view(const lighting_t &lighting, const mat4f_t &view_rotation, const int shadowed = -1) {
    frame_lights_t out{};
    out.ambient = lighting.ambient;
    out.shadowed = -1;
    const int count = std::clamp(lighting.count, 0, MAX_LIGHTS);
    for (int i = 0; i < count; ++i) {
        const directional_light_t &light = lighting.lights[i];
        vec3f_t d = light.direction;
        if (!light.follow_camera) {
            const mat4f_t &r = view_rotation;
            d = {r.m[0][0] * d.x + r.m[0][1] * d.y + r.m[0][2] * d.z,
                 r.m[1][0] * d.x + r.m[1][1] * d.y + r.m[1][2] * d.z,
                 r.m[2][0] * d.x + r.m[2][1] * d.y + r.m[2][2] * d.z};
        }
        const float length_squared = d.x * d.x + d.y * d.y + d.z * d.z;
        if (!(length_squared > 0.0f) || !std::isfinite(length_squared)) continue;

        if (i == shadowed) out.shadowed = out.count;
        view_light_t &v = out.lights[out.count++];
        v.direction = vec3f_normalize(d);
        const vec3f_t half = {v.direction.x, v.direction.y, v.direction.z + 1.0f};
        // a light straight from behind has no half vector, its highlight could only show on faces turned away
        v.half = half.x == 0.0f && half.y == 0.0f && half.z == 0.0f ? v.direction : vec3f_normalize(half);
        v.diffuse = light.diffuse;
        v.specular = light.specular;
    }
    return out;
}

/**
 * @brief x^32 with 5 multiplications, the specular exponent
 */
template <typename T, typename Mul>
__always_inline T pow32(T x, Mul mul) {
    for (int i = 0; i < 5; ++i) x = mul(x, x);
    return x;
}

/**
 * @brief how much of its color a surface reflects (ambient + diffuse, per channel) and the highlight added on top
 * @param normal unit length, view space
 * @param shadowed_lit when not null, the light lights.shadowed goes in here and shadowed_shine instead of lit
 *        and shine, so a shadow can dim it later
 */
inline void light_terms_scalar(const frame_lights_t &lights, const vec3f_t normal, vec3f_t *lit, vec3f_t *shine,
                               vec3f_t *shadowed_lit = nullptr, vec3f_t *shadowed_shine = nullptr) {
    vec3f_t l = lights.ambient;
    vec3f_t s = {0.0f, 0.0f, 0.0f};
    if (shadowed_lit) *shadowed_lit = *shadowed_shine = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < lights.count; ++i) {
        const view_light_t &light = lights.lights[i];
        const float n_dot_l = std::max(vec3f_dot(normal, light.direction), 0.0f);
        const float n_dot_h = std::max(vec3f_dot(normal, light.half), 0.0f);
        const float highlight = pow32(n_dot_h, [](float a, float b) { return a * b; });
        const bool apart = shadowed_lit && i == lights.shadowed;
        vec3f_t &into_l = apart ? *shadowed_lit : l;
        vec3f_t &into_s = apart ? *shadowed_shine : s;
        into_l.x = into_l.x + light.diffuse.x * n_dot_l;
        into_l.y = into_l.y + light.diffuse.y * n_dot_l;
        into_l.z = into_l.z + light.diffuse.z * n_dot_l;
        into_s.x = into_s.x + light.specular.x * highlight;
        into_s.y = into_s.y + light.specular.y * highlight;
        into_s.z = into_s.z + light.specular.z * highlight;
    }
    *lit = l;
    *shine = s;
}

/**
 * @param normal unit length, view space
 * @param base surface color, rgb in [0, 1]
 * @return lit rgb, not clamped
 */
inline vec3f_t shade_scalar(const frame_lights_t &lights, const vec3f_t normal, const vec3f_t base) {
    vec3f_t lit, shine;
    light_terms_scalar(lights, normal, &lit, &shine);
    return {base.x * lit.x + shine.x, base.y * lit.y + shine.y, base.z * lit.z + shine.z};
}

/**
 * @brief the lights as 8 lane constants, built once per frame
 */
struct light8_t {
    struct lane_light_t {
        __m256 x, y, z;          // direction
        __m256 hx, hy, hz;       // half vector
        __m256 dr, dg, db;       // diffuse
        __m256 sr, sg, sb;       // specular
    };

    __m256 ambient_r, ambient_g, ambient_b;
    int count;
    int shadowed; // the light a shadow dims, see frame_lights_t
    lane_light_t lights[MAX_LIGHTS];

    explicit light8_t(const frame_lights_t &f)
        : ambient_r(_mm256_set1_ps(f.ambient.x)), ambient_g(_mm256_set1_ps(f.ambient.y)), ambient_b(_mm256_set1_ps(f.ambient.z)),
          count(f.count), shadowed(f.shadowed), lights(), single_gray(false) {
        const auto is_gray = [](const vec3f_t c) { return c.x == c.y && c.y == c.z; };
        single_gray = f.count == 1 && is_gray(f.ambient) && is_gray(f.lights[0].diffuse) && is_gray(f.lights[0].specular);
        for (int i = 0; i < f.count; ++i) {
            const view_light_t &l = f.lights[i];
            lights[i] = {_mm256_set1_ps(l.direction.x), _mm256_set1_ps(l.direction.y), _mm256_set1_ps(l.direction.z),
                         _mm256_set1_ps(l.half.x), _mm256_set1_ps(l.half.y), _mm256_set1_ps(l.half.z),
                         _mm256_set1_ps(l.diffuse.x), _mm256_set1_ps(l.diffuse.y), _mm256_set1_ps(l.diffuse.z),
                         _mm256_set1_ps(l.specular.x), _mm256_set1_ps(l.specular.y), _mm256_set1_ps(l.specular.z)};
        }
    }

    /**
     * @brief light_terms_scalar() for 8 interpolated normals, they don't have to be unit length
     * @param lit gets r, g, b
     * @param shine gets r, g, b
     * @param shadow with Shadow: how much of the light shadowed reaches the pixels, 0 to 1
     */
    template <bool Shadow = false>
    __always_inline void terms(const __m256 nx, const __m256 ny, const __m256 nz, __m256 *lit, __m256 *shine,
                               [[maybe_unused]] const __m256 shadow = _mm256_set1_ps(1.0f)) const {
        // one white light is what nearly every frame has, it stays inline. everything else would take registers
        // from the pixel loop, it gets a call
        if (__builtin_expect(single_gray, 1)) {
            __m256 n_dot_l, highlight;
            light_lanes(lights[0], nx, ny, nz, inverse_length(nx, ny, nz), &n_dot_l, &highlight);
            if constexpr (Shadow) {
                // with shadows the only light is the shadowed one
                n_dot_l = _mm256_mul_ps(n_dot_l, shadow);
                highlight = _mm256_mul_ps(highlight, shadow);
            }
            lit[0] = lit[1] = lit[2] = _mm256_fmadd_ps(lights[0].dr, n_dot_l, ambient_r);
            shine[0] = shine[1] = shine[2] = _mm256_mul_ps(lights[0].sr, highlight);
        } else {
            terms_general(nx, ny, nz, Shadow ? shadow : _mm256_set1_ps(1.0f), lit, shine);
        }
    }

private:
    bool single_gray;

    /**
     * @brief interpolated normals are shorter than 1, the dot products get scaled instead of the normal
     */
    __always_inline static __m256 inverse_length(const __m256 nx, const __m256 ny, const __m256 nz) {
        return _mm256_rsqrt_ps(_mm256_fmadd_ps(nx, nx, _mm256_fmadd_ps(ny, ny, _mm256_mul_ps(nz, nz))));
    }

    __always_inline static void light_lanes(const lane_light_t &l, const __m256 nx, const __m256 ny, const __m256 nz, const __m256 inv_length,
                                            __m256 *n_dot_l, __m256 *highlight) {
        const __m256 zero = _mm256_setzero_ps();
        *n_dot_l = _mm256_max_ps(_mm256_mul_ps(
            _mm256_fmadd_ps(nx, l.x, _mm256_fmadd_ps(ny, l.y, _mm256_mul_ps(nz, l.z))), inv_length), zero);
        const __m256 n_dot_h = _mm256_max_ps(_mm256_mul_ps(
            _mm256_fmadd_ps(nx, l.hx, _mm256_fmadd_ps(ny, l.hy, _mm256_mul_ps(nz, l.hz))), inv_length), zero);
        *highlight = pow32(n_dot_h, [](__m256 a, __m256 b) { return _mm256_mul_ps(a, b); });
    }

    /**
     * @brief any number of lights in any colors, the same math per light and channel as the inline case
     */
    __attribute__((noinline)) void terms_general(const __m256 nx, const __m256 ny, const __m256 nz, const __m256 shadow, __m256 *lit, __m256 *shine) const {
        const __m256 inv_length = inverse_length(nx, ny, nz);
        lit[0] = ambient_r;
        lit[1] = ambient_g;
        lit[2] = ambient_b;
        shine[0] = shine[1] = shine[2] = _mm256_setzero_ps();
        for (int i = 0; i < count; ++i) {
            const lane_light_t &l = lights[i];
            __m256 n_dot_l, highlight;
            light_lanes(l, nx, ny, nz, inv_length, &n_dot_l, &highlight);
            if (i == shadowed) {
                n_dot_l = _mm256_mul_ps(n_dot_l, shadow);
                highlight = _mm256_mul_ps(highlight, shadow);
            }
            lit[0] = _mm256_fmadd_ps(l.dr, n_dot_l, lit[0]);
            lit[1] = _mm256_fmadd_ps(l.dg, n_dot_l, lit[1]);
            lit[2] = _mm256_fmadd_ps(l.db, n_dot_l, lit[2]);
            shine[0] = _mm256_fmadd_ps(l.sr, highlight, shine[0]);
            shine[1] = _mm256_fmadd_ps(l.sg, highlight, shine[1]);
            shine[2] = _mm256_fmadd_ps(l.sb, highlight, shine[2]);
        }
    }
};

/**
 * @brief looks up a shadow map for 8 pixels
 * @note percentage closer filtering: the 4 texels around the point are each lit or not, blended bilinearly.
 *       that gives shadow edges a 1 texel wide soft border instead of stair steps
 */
struct shadow8_t {
    const float *depth;  // size * size, see shadow_map_t
    __m256i size;
    __m256 bias;         // NDC depth, a surface only shadows itself when it is this far behind the stored depth

    /**
     * @param u texel x, see shadow_map_t::world_to_texel
     * @param v texel y
     * @param z NDC depth seen from the light
     * @return how much light reaches the 8 pixels, 0 to 1. outside the map everything is lit, nan is in shadow
     */
    __always_inline __m256 lit(const __m256 u, const __m256 v, const __m256 z) const {
        const __m256 half = _mm256_set1_ps(0.5f);
        // texel i has its center at i + 0.5
        const __m256 x = _mm256_sub_ps(u, half);
        const __m256 y = _mm256_sub_ps(v, half);
        const __m256 x0 = _mm256_floor_ps(x);
        const __m256 y0 = _mm256_floor_ps(y);
        const __m256 fx = _mm256_sub_ps(x, x0);
        const __m256 fy = _mm256_sub_ps(y, y0);
        // nan and anything too big for an int become INT_MIN, which is outside
        const __m256i ix = _mm256_cvttps_epi32(x0);
        const __m256i iy = _mm256_cvttps_epi32(y0);
        const __m256 reference = _mm256_sub_ps(z, bias);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256i minus_one = _mm256_set1_epi32(-1);
        const __m256i jx = _mm256_sub_epi32(ix, minus_one);
        const __m256i jy = _mm256_sub_epi32(iy, minus_one);

        const auto within = [&](const __m256i cx, const __m256i cy) {
            return _mm256_and_si256(_mm256_and_si256(_mm256_cmpgt_epi32(cx, minus_one), _mm256_cmpgt_epi32(size, cx)),
                                    _mm256_and_si256(_mm256_cmpgt_epi32(cy, minus_one), _mm256_cmpgt_epi32(size, cy)));
        };
        // the 4 texels around the place: mostly all of them are inside, or none. outside nothing is in the way
        const __m256i far = _mm256_castps_si256(_mm256_set1_ps(INFINITY));
        openrast::simd::two8_t near_row = {far, far}, next_row = {far, far};
        const __m256i first = within(ix, iy), last = within(jx, jy);
        if (openrast::simd::all_lanes(_mm256_and_si256(first, last))) {
            const __m256i index = _mm256_add_epi32(_mm256_mullo_epi32(iy, size), ix);
            near_row = openrast::simd::load8_twice(depth, index);
            next_row = openrast::simd::load8_twice(depth, _mm256_add_epi32(index, size));
        } else {
            const __m256i others = _mm256_or_si256(within(jx, iy), within(ix, jy));
            if (_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(first, last), others)) != 0) {
                // only texels inside get looked at, the others load the first one
                const auto texel = [&](const __m256i cx, const __m256i cy) {
                    const __m256i inside = within(cx, cy);
                    const __m256i index = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(cy, size), cx), inside);
                    return _mm256_blendv_epi8(far, openrast::simd::load8(depth, index), inside);
                };
                near_row = {texel(ix, iy), texel(jx, iy)};
                next_row = {texel(ix, jy), texel(jx, jy)};
            }
        }
        const auto free = [&](const __m256i stored) { return _mm256_and_ps(_mm256_cmp_ps(reference, _mm256_castsi256_ps(stored), _CMP_LE_OQ), one); };
        const __m256 t00 = free(near_row.first);
        const __m256 t10 = free(near_row.second);
        const __m256 t01 = free(next_row.first);
        const __m256 t11 = free(next_row.second);
        const __m256 top = _mm256_fmadd_ps(fx, _mm256_sub_ps(t10, t00), t00);
        const __m256 bottom = _mm256_fmadd_ps(fx, _mm256_sub_ps(t11, t01), t01);
        // max(nan, 0) is 0: a nan coordinate ends up in shadow instead of making the color nan
        return _mm256_max_ps(_mm256_fmadd_ps(fy, _mm256_sub_ps(bottom, top), top), _mm256_setzero_ps());
    }
};

/**
 * @brief rgb in [0, 1] to packed ARGB, clamps and maps nan to 0 like pack_rgb() (std::clamp would let nan through,
 *        and converting that to an integer is undefined)
 */
inline color_t rgb_to_color(const vec3f_t rgb) {
    const auto channel = [](const float v) {
        const float c = v > 0.0f ? std::min(v, 1.0f) : 0.0f;
        return static_cast<uint32_t>(c * 255.0f + 0.5f);
    };
    return 0xFF000000u | (channel(rgb.x) << 16) | (channel(rgb.y) << 8) | channel(rgb.z);
}

/**
 * @brief 8 rgb values in [0, 1] to packed ARGB, clamps and maps nan to 0
 */
__always_inline __m256i pack_rgb(const __m256 r, const __m256 g, const __m256 b) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 scale = _mm256_set1_ps(255.0f);

    // max(nan, 0) returns the second operand, so nan ends up as 0
    const __m256i ri = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(r, zero), one), scale));
    const __m256i gi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(g, zero), one), scale));
    const __m256i bi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(b, zero), one), scale));

    return _mm256_or_si256(
        _mm256_or_si256(_mm256_slli_epi32(ri, 16), _mm256_slli_epi32(gi, 8)),
        _mm256_or_si256(bi, _mm256_set1_epi32(static_cast<int>(0xFF000000u)))
    );
}

/**
 * @brief the same color for every pixel of the triangle, lit once per triangle
 */
struct flat_shader_t {
    __m256i color;

    __always_inline __m256i shade(const __m256 *) const { return color; }
};

/**
 * @brief flat shading with shadows: the triangle is lit once, the shadow map decides per pixel how much of the
 *        shadowed light gets there. varyings: the shadow map coordinates
 */
struct flat_shadow_shader_t {
    static constexpr int VARYINGS = 3;

    const shadow8_t *shadow;
    __m256 rest_r, rest_g, rest_b; // the color without the shadowed light
    __m256 add_r, add_g, add_b;    // what the shadowed light adds where nothing is in its way

    __always_inline __m256i shade(const __m256 *var) const {
        const __m256 s = shadow->lit(var[0], var[1], var[2]);
        return pack_rgb(_mm256_fmadd_ps(s, add_r, rest_r), _mm256_fmadd_ps(s, add_g, rest_g), _mm256_fmadd_ps(s, add_b, rest_b));
    }
};

/**
 * @brief per pixel lighting, varyings: normal xyz, then rgb when VertexColor, then the shadow map coordinates
 *        when Shadow
 */
template <bool VertexColor, bool Shadow = false>
struct phong_shader_t {
    static constexpr int SHADOW = VertexColor ? 6 : 3;
    static constexpr int VARYINGS = SHADOW + (Shadow ? 3 : 0);

    light8_t light;
    __m256 base_r, base_g, base_b; // used when there are no vertex colors
    const shadow8_t *shadow;       // Shadow only

    phong_shader_t(const frame_lights_t &l, const vec3f_t base, const shadow8_t *s = nullptr)
        : light(l), base_r(_mm256_set1_ps(base.x)), base_g(_mm256_set1_ps(base.y)), base_b(_mm256_set1_ps(base.z)), shadow(s) {}

    __always_inline __m256i shade(const __m256 *var) const {
        __m256 lit[3], shine[3];
        if constexpr (Shadow) {
            light.template terms<true>(var[0], var[1], var[2], lit, shine, shadow->lit(var[SHADOW], var[SHADOW + 1], var[SHADOW + 2]));
        } else {
            light.terms(var[0], var[1], var[2], lit, shine);
        }

        __m256 r = base_r;
        __m256 g = base_g;
        __m256 b = base_b;
        if constexpr (VertexColor) {
            r = var[3];
            g = var[4];
            b = var[5];
        }

        return pack_rgb(
            _mm256_fmadd_ps(r, lit[0], shine[0]),
            _mm256_fmadd_ps(g, lit[1], shine[1]),
            _mm256_fmadd_ps(b, lit[2], shine[2])
        );
    }
};

/**
 * @brief texture_sample_anisotropic() kept out of line: it is big, and inlined into the textured shaders it would make
 *        their fill loop slower with the other filters too
 * @param ddx, ddy the derivatives of u and v
 */
__attribute__((noinline)) inline texel8_t sample_anisotropic(const texture_t &t, const __m256 u, const __m256 v, const __m256 *ddx,
                                                             const __m256 *ddy) {
    return texture_sample_anisotropic(t, u, v, ddx[0], ddx[1], ddy[0], ddy[1]);
}

/**
 * @brief a texture at (u, v), filtered as the settings say. there is one filter for the whole frame, so the branches
 *        always go the same way
 * @param u, v from texture_wrap()
 * @param ddx, ddy the derivatives of u and v
 * @tparam Texel texel8_t for the color, alpha8_t for the alpha, alpha_slope8_t for the alpha and its slope
 */
template <typename Texel = texel8_t>
__always_inline Texel sample_filtered(const texture_t &t, const texture_filter_t filter, const __m256 u, const __m256 v, const __m256 *ddx,
                                      const __m256 *ddy) {
    if (filter == FILTER_TRILINEAR) return texture_sample_trilinear<Texel>(t, u, v, texture_lod(t, ddx[0], ddx[1], ddy[0], ddy[1]));
    if (filter == FILTER_ANISOTROPIC) {
        if constexpr (std::is_same_v<Texel, texel8_t>) {
            return sample_anisotropic(t, u, v, ddx, ddy);
        } else {
            return texture_sample_anisotropic<Texel>(t, u, v, ddx[0], ddx[1], ddy[0], ddy[1]);
        }
    }
    if (filter == FILTER_BILINEAR) return texture_sample_bilinear<Texel>(t, u, v, _mm256_setzero_si256());
    return texture_sample_nearest<Texel>(t, u, v);
}

/**
 * @brief turns a normal like its normal map says: the texel (x, y, z) (see normal_map.hpp) gives x * tangent +
 *        y * bitangent + z * normal, the bitangent is bitangent_sign * cross(normal, tangent). none of them gets made
 *        unit length first, the light takes care of the length (that is also how bakers that follow MikkTSpace expect
 *        it). a flat texel (128, 128, 255) leaves the normal exactly as it is
 */
__always_inline void apply_normal_map(const texel8_t &t, const __m256 *tangent, const __m256 bitangent_sign, __m256 *normal) {
    // 128 is 0 and 255 is 1, exactly
    const __m256 center = _mm256_set1_ps(128.0f);
    const __m256 inv_127 = _mm256_set1_ps(1.0f / 127.0f);
    const __m256 x = _mm256_mul_ps(_mm256_sub_ps(t.r, center), inv_127);
    const __m256 y = _mm256_mul_ps(_mm256_sub_ps(t.g, center), inv_127);
    const __m256 z = _mm256_mul_ps(_mm256_sub_ps(t.b, center), inv_127);

    const __m256 nx = normal[0], ny = normal[1], nz = normal[2];
    const __m256 tx = tangent[0], ty = tangent[1], tz = tangent[2];
    const __m256 bx = _mm256_mul_ps(bitangent_sign, _mm256_fmsub_ps(ny, tz, _mm256_mul_ps(nz, ty)));
    const __m256 by = _mm256_mul_ps(bitangent_sign, _mm256_fmsub_ps(nz, tx, _mm256_mul_ps(nx, tz)));
    const __m256 bz = _mm256_mul_ps(bitangent_sign, _mm256_fmsub_ps(nx, ty, _mm256_mul_ps(ny, tx)));
    // the normal last, so z = 1 with x = y = 0 gives it back unchanged
    normal[0] = _mm256_fmadd_ps(nx, z, _mm256_fmadd_ps(bx, y, _mm256_mul_ps(tx, x)));
    normal[1] = _mm256_fmadd_ps(ny, z, _mm256_fmadd_ps(by, y, _mm256_mul_ps(ty, x)));
    normal[2] = _mm256_fmadd_ps(nz, z, _mm256_fmadd_ps(bz, y, _mm256_mul_ps(tz, x)));
}

/**
 * @brief the lanes where a cutout texture is solid: its alpha at (u, v), filtered like the color, is at least cutoff.
 *        kept out of line, so shaders that can cut out pixels are no bigger for the triangles that don't
 * @param cutoff texture_t::alpha_cutoff times 255
 * @param ddx, ddy the derivatives of u and v
 */
__attribute__((noinline)) inline __m256i alpha_cover(const texture_t &t, const __m256 u_raw, const __m256 v_raw, const __m256 *ddx,
                                                     const __m256 *ddy, const texture_filter_t filter, const __m256 cutoff) {
    const __m256 u = texture_wrap(u_raw);
    const __m256 v = texture_wrap(v_raw);
    const alpha8_t alpha = sample_filtered<alpha8_t>(t, filter, u, v, ddx, ddy);
    return _mm256_castps_si256(_mm256_cmp_ps(alpha.a, cutoff, _CMP_GE_OQ));
}

/**
 * @brief what msaa asks a cutout at the shading point of 8 pixels: margin, how far its alpha is above the cutoff, and
 *        dx and dy, how much that changes per pixel step. a sample x and y pixels away from the shading point stays
 *        where margin + dx * x + dy * y is at least 0
 */
struct cover_slope8_t {
    __m256 margin;
    __m256 dx, dy;
};

/**
 * @brief alpha_cover() for msaa: the alpha filtered like the color minus cutoff, and its slope on the screen, which is
 *        its slope along u and v times how much they change per pixel step. a slope that comes out nan or infinite (a
 *        broken triangle) counts as flat
 */
__attribute__((noinline)) inline cover_slope8_t alpha_cover_slope(const texture_t &t, const __m256 u_raw, const __m256 v_raw, const __m256 *ddx,
                                                                  const __m256 *ddy, const texture_filter_t filter, const __m256 cutoff) {
    const __m256 u = texture_wrap(u_raw);
    const __m256 v = texture_wrap(v_raw);
    const alpha_slope8_t alpha = sample_filtered<alpha_slope8_t>(t, filter, u, v, ddx, ddy);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 infinity = _mm256_set1_ps(INFINITY);
    __m256 dx = _mm256_fmadd_ps(alpha.da_du, ddx[0], _mm256_mul_ps(alpha.da_dv, ddx[1]));
    __m256 dy = _mm256_fmadd_ps(alpha.da_du, ddy[0], _mm256_mul_ps(alpha.da_dv, ddy[1]));
    dx = _mm256_and_ps(dx, _mm256_cmp_ps(_mm256_andnot_ps(sign, dx), infinity, _CMP_LT_OQ));
    dy = _mm256_and_ps(dy, _mm256_cmp_ps(_mm256_andnot_ps(sign, dy), infinity, _CMP_LT_OQ));
    return {_mm256_sub_ps(alpha.a, cutoff), dx, dy};
}

/**
 * @brief a texture times the surface color, lit per triangle (flat) or per pixel (Smooth)
 * @note varyings: normal xyz when Smooth, then the tangent xyz with NormalMap, then u v, then rgb when VertexColor,
 *       then the shadow map coordinates when Shadow. u and v are in image space: (0, 0) is the top left corner of
 *       the texture, (1, 1) the bottom right
 * @note with NormalMap the normal map turns the normal, see apply_normal_map()
 * @note with a cutout texture (texture_t::alpha_cutoff) the rasterizer asks cover() first, and leaves out the pixels
 *       where the texture is see-through before it writes their depth
 */
template <bool Smooth, bool VertexColor, bool Shadow = false, bool NormalMap = false>
struct textured_shader_t {
    static_assert(Smooth || !NormalMap, "normal maps need per pixel lighting");
    static constexpr bool CUTOUT = true;
    static constexpr int TANGENT = 3;
    static constexpr int UV = Smooth ? (NormalMap ? 6 : 3) : 0;
    static constexpr int COLOR = UV + 2;
    static constexpr int SHADOW = COLOR + (VertexColor ? 3 : 0);
    static constexpr int VARYINGS = SHADOW + (Shadow ? 3 : 0);
    static constexpr int DERIVATIVE_FIRST = UV;
    static constexpr int DERIVATIVES = 2;

    const texture_t *texture;
    const texture_t *normal_map;      // NormalMap only
    __m256 bitangent_sign;            // NormalMap only: the handedness of the tangents (mesh_t::tangents) times the facing
    const light8_t *light;            // Smooth only
    __m256 lit[3], shine[3];          // flat only, the triangle is lit once (without the shadowed light with Shadow)
    __m256 shadow_lit[3], shadow_shine[3]; // flat with Shadow: what the shadowed light adds
    __m256 base_r, base_g, base_b;    // surface color / 255, without VertexColor
    const shadow8_t *shadow;          // Shadow only
    texture_filter_t filter;
    bool cutout;                      // the texture is a cutout one
    __m256 cutoff;                    // its alpha_cutoff times 255

    /**
     * @brief the lanes where the texture is solid, only asked when cutout is set
     */
    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*texture, var[UV], var[UV + 1], ddx, ddy, filter, cutoff);
    }

    /**
     * @brief the same for msaa, which moves it to every sample
     */
    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*texture, var[UV], var[UV + 1], ddx, ddy, filter, cutoff);
    }

    __always_inline __m256i shade(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        const __m256 u = texture_wrap(var[UV]);
        const __m256 v = texture_wrap(var[UV + 1]);

        const texel8_t texel = sample_filtered(*texture, filter, u, v, ddx, ddy);

        __m256 r = base_r;
        __m256 g = base_g;
        __m256 b = base_b;
        if constexpr (VertexColor) {
            const __m256 inv_255 = _mm256_set1_ps(1.0f / 255.0f);
            r = _mm256_mul_ps(var[COLOR], inv_255);
            g = _mm256_mul_ps(var[COLOR + 1], inv_255);
            b = _mm256_mul_ps(var[COLOR + 2], inv_255);
        }
        r = _mm256_mul_ps(r, texel.r);
        g = _mm256_mul_ps(g, texel.g);
        b = _mm256_mul_ps(b, texel.b);

        [[maybe_unused]] __m256 in_light = _mm256_setzero_ps();
        if constexpr (Shadow) in_light = shadow->lit(var[SHADOW], var[SHADOW + 1], var[SHADOW + 2]);

        if constexpr (Smooth) {
            __m256 normal[3] = {var[0], var[1], var[2]};
            if constexpr (NormalMap) apply_normal_map(sample_filtered(*normal_map, filter, u, v, ddx, ddy), var + TANGENT, bitangent_sign, normal);
            __m256 l[3], s[3];
            light->template terms<Shadow>(normal[0], normal[1], normal[2], l, s, in_light);
            return pack_rgb(_mm256_fmadd_ps(r, l[0], s[0]), _mm256_fmadd_ps(g, l[1], s[1]), _mm256_fmadd_ps(b, l[2], s[2]));
        } else if constexpr (Shadow) {
            __m256 l[3], s[3];
            for (int c = 0; c < 3; ++c) {
                l[c] = _mm256_fmadd_ps(in_light, shadow_lit[c], lit[c]);
                s[c] = _mm256_fmadd_ps(in_light, shadow_shine[c], shine[c]);
            }
            return pack_rgb(_mm256_fmadd_ps(r, l[0], s[0]), _mm256_fmadd_ps(g, l[1], s[1]), _mm256_fmadd_ps(b, l[2], s[2]));
        } else {
            return pack_rgb(_mm256_fmadd_ps(r, lit[0], shine[0]), _mm256_fmadd_ps(g, lit[1], shine[1]), _mm256_fmadd_ps(b, lit[2], shine[2]));
        }
    }
};

/**
 * @brief shows the view space normal as a color, x -> red, y -> green, z (towards the camera) -> blue
 */
struct normal_shader_t {
    static constexpr int VARYINGS = 3;

    __always_inline __m256i shade(const __m256 *var) const {
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 length_squared = _mm256_fmadd_ps(var[0], var[0], _mm256_fmadd_ps(var[1], var[1], _mm256_mul_ps(var[2], var[2])));
        const __m256 scale = _mm256_mul_ps(_mm256_rsqrt_ps(length_squared), half);

        return pack_rgb(
            _mm256_fmadd_ps(var[0], scale, half),
            _mm256_fmadd_ps(var[1], scale, half),
            _mm256_fmadd_ps(var[2], scale, half)
        );
    }
};

} // namespace openrast
