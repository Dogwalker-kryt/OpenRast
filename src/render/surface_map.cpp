/**
 * @file
 * @brief puts the maps of a surface into one image, converts materials of the specular and glossiness model
 */

#include "surface_map.hpp"
#include "../rasterizer/simd/loads.hpp"
#include "lanes.hpp"
#include "srgb.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace openrast {

namespace {

/**
 * @brief where the texels of an image are that gets stretched to another size: between texel first and the one after it,
 *        by how much to the second
 */
struct stretch_t {
    std::vector<uint32_t> first;
    std::vector<uint32_t> second;
    std::vector<float> share;

    stretch_t(const uint32_t from, const uint32_t to) : first(to), second(to), share(to) {
        for (uint32_t i = 0; i < to; ++i) {
            const double at = std::clamp((i + 0.5) * from / to - 0.5, 0.0, from - 1.0);
            first[i] = static_cast<uint32_t>(at);
            second[i] = std::min(first[i] + 1, from - 1);
            share[i] = static_cast<float>(at - first[i]);
        }
    }
};

/**
 * @brief 8 numbers of a row, zeros in the lanes past its end
 */
__m256i load(const uint32_t *p, const __m256i lanes) {
    return _mm256_maskload_epi32(reinterpret_cast<const int *>(p), lanes);
}

/**
 * @brief reads an image as if it had another size, bilinear, 8 texels of a row at a time
 */
class stretched_image_t {
public:
    stretched_image_t(const image_t *image, const uint32_t width, const uint32_t height)
        : image_(image), same_(image && image->width == width && image->height == height), x_(image && !same_ ? image->width : 1, image && !same_ ? width : 0),
          y_(image && !same_ ? image->height : 1, image && !same_ ? height : 0) {}

    /**
     * @brief the texels it takes for 8 of the wanted size: one each, or the 4 around each and how much of them
     */
    struct texels_t {
        __m256i above_left, above_right, below_left, below_right;
        __m256 right, below;
    };

    texels_t read(const uint32_t x, const uint32_t y, const __m256i lanes) const {
        texels_t t{};
        if (!image_) return t;
        if (same_) {
            t.above_left = load(&image_->pixels[static_cast<size_t>(y) * image_->width + x], lanes);
            return t;
        }
        const __m256i left = load(&x_.first[x], lanes), right = load(&x_.second[x], lanes);
        const auto row = [this](const uint32_t i, const __m256i columns) {
            return openrast::simd::load8(&image_->pixels[static_cast<size_t>(i) * image_->width], columns);
        };
        t.above_left = row(y_.first[y], left);
        t.above_right = row(y_.first[y], right);
        t.below_left = row(y_.second[y], left);
        t.below_right = row(y_.second[y], right);
        t.right = _mm256_maskload_ps(&x_.share[x], lanes);
        t.below = _mm256_set1_ps(y_.share[y]);
        return t;
    }

    /**
     * @brief one channel of them, from 0 to 255. all 255 without an image
     */
    __m256 channel(const texels_t &t, const int shift) const {
        if (!image_) return _mm256_set1_ps(255.0f);
        const auto values = [shift](const __m256i pixels) {
            return _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srl_epi32(pixels, _mm_cvtsi32_si128(shift)), _mm256_set1_epi32(0xFF)));
        };
        if (same_) return values(t.above_left);
        const auto mix = [](const __m256 a, const __m256 b, const __m256 share) {
            return _mm256_fmadd_ps(a, _mm256_sub_ps(_mm256_set1_ps(1.0f), share), _mm256_mul_ps(b, share));
        };
        return mix(mix(values(t.above_left), values(t.below_left), t.below), mix(values(t.above_right), values(t.below_right), t.below), t.right);
    }

private:
    const image_t *image_;
    bool same_;
    stretch_t x_, y_;
};

const image_t *usable(const image_t *image) {
    return image && image->width > 0 && image->height > 0 ? image : nullptr;
}

/**
 * @brief makes out as big as the biggest of the images
 * @return false when there is none
 */
template <size_t N>
bool size_for(const std::array<const image_t *, N> &images, image_t *out) {
    *out = image_t{};
    for (const image_t *image : images) {
        if (!image) continue;
        out->width = std::max(out->width, image->width);
        out->height = std::max(out->height, image->height);
    }
    out->pixels.assign(static_cast<size_t>(out->width) * out->height, 0xFFFFFFFFu);
    return !out->pixels.empty();
}

/**
 * @brief 8 numbers from 0 to 255 as whole ones, the closest. those past the range, and nan, become its ends
 */
__m256i to_bytes(const __m256 v) {
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(255.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(clamped, _mm256_set1_ps(0.5f)));
}

/**
 * @brief v from 0 to 1, 0 for nan
 */
__m256 unit_range(const __m256 v) {
    return _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.0f));
}

/**
 * @brief 8 colors
 */
struct colors_t {
    __m256 r, g, b;
};

/**
 * @brief how bright colors look
 */
__m256 brightness(const colors_t &c) {
    const __m256 red = _mm256_mul_ps(_mm256_set1_ps(0.299f), _mm256_mul_ps(c.r, c.r));
    const __m256 red_green = _mm256_fmadd_ps(_mm256_set1_ps(0.587f), _mm256_mul_ps(c.g, c.g), red);
    return _mm256_sqrt_ps(_mm256_fmadd_ps(_mm256_set1_ps(0.114f), _mm256_mul_ps(c.b, c.b), red_green));
}

/**
 * @brief the public metallic_from_specular() for 8 colors
 */
colors_t metallic_from_specular(const colors_t &diffuse, const colors_t &specular, __m256 *metallic) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 dielectric = _mm256_set1_ps(0.04f);
    const __m256 by_dielectric = _mm256_set1_ps(1.0f / (1.0f - 0.04f));

    // how metallic it has to be to scatter and to mirror as much light as both colors do together: a quadratic equation
    const __m256 scattered = _mm256_mul_ps(_mm256_sub_ps(one, _mm256_max_ps(_mm256_max_ps(specular.r, specular.g), specular.b)), by_dielectric);
    const __m256 mirrored = brightness(specular);
    const __m256 b = _mm256_fmadd_ps(brightness(diffuse), scattered, _mm256_sub_ps(mirrored, _mm256_set1_ps(0.08f)));
    const __m256 inside = _mm256_fmadd_ps(b, b, _mm256_mul_ps(_mm256_set1_ps(0.16f), _mm256_sub_ps(mirrored, dielectric)));
    const __m256 root = _mm256_sqrt_ps(_mm256_max_ps(inside, _mm256_setzero_ps()));
    const __m256 share = unit_range(_mm256_mul_ps(_mm256_sub_ps(root, b), _mm256_set1_ps(1.0f / 0.08f)));
    const __m256 m = _mm256_and_ps(share, _mm256_cmp_ps(mirrored, dielectric, _CMP_GT_OQ));
    *metallic = m;

    // the base color that scatters the diffuse color is d * scattered / (1 - m), the one that mirrors the specular color is
    // (s - dielectric * (1 - m)) / m. the second one counts m * m, the first the rest, and the divisions cancel out
    const __m256 from_diffuse = _mm256_mul_ps(scattered, _mm256_add_ps(one, m));
    const __m256 dull = _mm256_mul_ps(dielectric, _mm256_sub_ps(one, m));
    const auto mix = [&](const __m256 d, const __m256 s) {
        return unit_range(_mm256_fmadd_ps(d, from_diffuse, _mm256_mul_ps(_mm256_sub_ps(s, dull), m)));
    };
    return {mix(diffuse.r, specular.r), mix(diffuse.g, specular.g), mix(diffuse.b, specular.b)};
}

} // namespace

image_t surface_map_build(const image_channel_t &occlusion, const float occlusion_strength, const image_channel_t &roughness, const image_channel_t &metallic) {
    const image_t *images[3] = {usable(occlusion.image), usable(roughness.image), usable(metallic.image)};
    image_t out;
    if (!size_for<3>({images[0], images[1], images[2]}, &out)) return out;

    const stretched_image_t red(images[0], out.width, out.height), green(images[1], out.width, out.height), blue(images[2], out.width, out.height);
    const __m256 strength = unit_range(_mm256_set1_ps(occlusion_strength));
    const __m256 all = _mm256_set1_ps(255.0f);
    for (uint32_t y = 0; y < out.height; ++y) {
        for (uint32_t x = 0; x < out.width; x += 8) {
            const __m256i lanes = first_lanes(out.width - x);
            const __m256 around = _mm256_fmadd_ps(strength, _mm256_sub_ps(red.channel(red.read(x, y, lanes), occlusion.shift), all), all);
            const __m256i r = _mm256_slli_epi32(to_bytes(around), 16);
            const __m256i g = _mm256_slli_epi32(to_bytes(green.channel(green.read(x, y, lanes), roughness.shift)), 8);
            const __m256i b = to_bytes(blue.channel(blue.read(x, y, lanes), metallic.shift));
            const __m256i pixels = _mm256_or_si256(_mm256_or_si256(_mm256_set1_epi32(static_cast<int>(0xFF000000u)), r), _mm256_or_si256(g, b));
            _mm256_maskstore_epi32(reinterpret_cast<int *>(&out.pixels[static_cast<size_t>(y) * out.width + x]), lanes, pixels);
        }
    }
    return out;
}

vec3f_t metallic_from_specular(const vec3f_t diffuse, const vec3f_t specular, float *metallic) {
    const auto same = [](const vec3f_t c) -> colors_t { return {_mm256_set1_ps(c.x), _mm256_set1_ps(c.y), _mm256_set1_ps(c.z)}; };
    __m256 m;
    const colors_t base = metallic_from_specular(same(diffuse), same(specular), &m);
    *metallic = _mm256_cvtss_f32(m);
    return {_mm256_cvtss_f32(base.r), _mm256_cvtss_f32(base.g), _mm256_cvtss_f32(base.b)};
}

void metallic_from_specular(const specular_glossiness_t &material, image_t *base, image_t *surface) {
    const image_t *images[2] = {usable(material.diffuse_image), usable(material.specular_image)};
    *surface = image_t{};
    if (!size_for<2>({images[0], images[1]}, base)) return;
    *surface = *base;

    const stretched_image_t diffuse(images[0], base->width, base->height), specular(images[1], base->width, base->height);
    const auto color = [](const stretched_image_t &image, const stretched_image_t::texels_t &texels, const vec3f_t factor) -> colors_t {
        const auto channel = [&](const int shift, const float f) {
            const __m256 light = srgb_to_linear(_mm256_mul_ps(image.channel(texels, shift), _mm256_set1_ps(1.0f / 255.0f)));
            return unit_range(_mm256_mul_ps(light, _mm256_set1_ps(f)));
        };
        return {channel(16, factor.x), channel(8, factor.y), channel(0, factor.z)};
    };
    const auto encode = [](const __m256 v) { return to_bytes(_mm256_mul_ps(linear_to_srgb(v), _mm256_set1_ps(255.0f))); };
    const __m256 all = _mm256_set1_ps(255.0f);
    const __m256 glossiness = _mm256_set1_ps(material.glossiness / 255.0f);
    for (uint32_t y = 0; y < base->height; ++y) {
        for (uint32_t x = 0; x < base->width; x += 8) {
            const __m256i lanes = first_lanes(base->width - x);
            const stretched_image_t::texels_t d = diffuse.read(x, y, lanes), s = specular.read(x, y, lanes);
            __m256 metallic;
            const colors_t c = metallic_from_specular(color(diffuse, d, material.diffuse), color(specular, s, material.specular), &metallic);
            const __m256 roughness = _mm256_fnmadd_ps(all, unit_range(_mm256_mul_ps(specular.channel(s, 24), glossiness)), all);

            const __m256i alpha_red = _mm256_or_si256(_mm256_slli_epi32(to_bytes(diffuse.channel(d, 24)), 24), _mm256_slli_epi32(encode(c.r), 16));
            const __m256i green_blue = _mm256_or_si256(_mm256_slli_epi32(encode(c.g), 8), encode(c.b));
            const __m256i rough_metal = _mm256_or_si256(_mm256_slli_epi32(to_bytes(roughness), 8), to_bytes(_mm256_mul_ps(metallic, all)));
            const size_t i = static_cast<size_t>(y) * base->width + x;
            _mm256_maskstore_epi32(reinterpret_cast<int *>(&base->pixels[i]), lanes, _mm256_or_si256(alpha_red, green_blue));
            _mm256_maskstore_epi32(reinterpret_cast<int *>(&surface->pixels[i]), lanes, _mm256_or_si256(_mm256_set1_epi32(static_cast<int>(0xFFFF0000u)), rough_metal));
        }
    }
}

} // namespace openrast
