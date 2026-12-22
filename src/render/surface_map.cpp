/**
 * @file
 * @brief puts the maps of a surface into one image, converts materials of the specular and glossiness model
 */

#include "surface_map.hpp"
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
 * @brief reads an image as if it had another size, bilinear. pixels from 0 to 255 per channel, all 255 without an image
 */
class stretched_image_t {
public:
    stretched_image_t(const image_t *image, const uint32_t width, const uint32_t height)
        : image_(image), same_(image && image->width == width && image->height == height), x_(image && !same_ ? image->width : 1, image && !same_ ? width : 0),
          y_(image && !same_ ? image->height : 1, image && !same_ ? height : 0) {}

    float channel(const uint32_t x, const uint32_t y, const int shift) const {
        if (!image_) return 255.0f;
        if (same_) return at(x, y, shift);
        const float left = at(x_.first[x], y_.first[y], shift) * (1.0f - y_.share[y]) + at(x_.first[x], y_.second[y], shift) * y_.share[y];
        const float right = at(x_.second[x], y_.first[y], shift) * (1.0f - y_.share[y]) + at(x_.second[x], y_.second[y], shift) * y_.share[y];
        return left * (1.0f - x_.share[x]) + right * x_.share[x];
    }

private:
    float at(const uint32_t x, const uint32_t y, const int shift) const {
        return static_cast<float>(image_->pixels[static_cast<size_t>(y) * image_->width + x] >> shift & 0xFF);
    }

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

uint32_t to_byte(const float v) {
    return v > 0.0f ? static_cast<uint32_t>(std::min(v, 255.0f) + 0.5f) : 0;
}

/**
 * @brief how bright a color looks
 */
float brightness(const vec3f_t c) {
    return std::sqrt(0.299f * c.x * c.x + 0.587f * c.y * c.y + 0.114f * c.z * c.z);
}

float unit_range(const float v) {
    return v > 0.0f ? std::min(v, 1.0f) : 0.0f;
}

} // namespace

image_t surface_map_build(const image_channel_t &occlusion, const float occlusion_strength, const image_channel_t &roughness, const image_channel_t &metallic) {
    const image_t *images[3] = {usable(occlusion.image), usable(roughness.image), usable(metallic.image)};
    image_t out;
    if (!size_for<3>({images[0], images[1], images[2]}, &out)) return out;

    const stretched_image_t red(images[0], out.width, out.height), green(images[1], out.width, out.height), blue(images[2], out.width, out.height);
    const float strength = unit_range(occlusion_strength);
    for (uint32_t y = 0; y < out.height; ++y) {
        for (uint32_t x = 0; x < out.width; ++x) {
            const float around = 255.0f + strength * (red.channel(x, y, occlusion.shift) - 255.0f);
            out.pixels[static_cast<size_t>(y) * out.width + x] = 0xFF000000u | to_byte(around) << 16 | to_byte(green.channel(x, y, roughness.shift)) << 8 |
                                                                 to_byte(blue.channel(x, y, metallic.shift));
        }
    }
    return out;
}

vec3f_t metallic_from_specular(const vec3f_t diffuse, const vec3f_t specular, float *metallic) {
    // how metallic it has to be to scatter and to mirror as much light as both colors do together: a quadratic equation
    constexpr float DIELECTRIC = 0.04f;
    const float scattered = 1.0f - std::max({specular.x, specular.y, specular.z});
    const float mirrored = brightness(specular);
    float m = 0.0f;
    if (mirrored > DIELECTRIC) {
        const float b = brightness(diffuse) * scattered / (1.0f - DIELECTRIC) + mirrored - 2.0f * DIELECTRIC;
        const float c = DIELECTRIC - mirrored;
        m = unit_range((-b + std::sqrt(std::max(b * b - 4.0f * DIELECTRIC * c, 0.0f))) / (2.0f * DIELECTRIC));
    }
    *metallic = m;

    // the base color that scatters the diffuse color, and the one that mirrors the specular color
    constexpr float TINY = 1e-6f;
    const float from_diffuse = scattered / (1.0f - DIELECTRIC) / std::max(1.0f - m, TINY);
    const float from_specular = 1.0f / std::max(m, TINY);
    const auto mix = [&](const float d, const float s) {
        const float a = d * from_diffuse, b = (s - DIELECTRIC * (1.0f - m)) * from_specular;
        return unit_range(a + (b - a) * m * m);
    };
    return {mix(diffuse.x, specular.x), mix(diffuse.y, specular.y), mix(diffuse.z, specular.z)};
}

void metallic_from_specular(const specular_glossiness_t &material, image_t *base, image_t *surface) {
    const image_t *images[2] = {usable(material.diffuse_image), usable(material.specular_image)};
    *surface = image_t{};
    if (!size_for<2>({images[0], images[1]}, base)) return;
    *surface = *base;

    // sRGB to linear for every byte, and back for 4097 values from 0 to 1: the closest one is less than half a byte off
    std::array<float, 256> linear;
    for (size_t i = 0; i < linear.size(); ++i) {
        const double c = static_cast<double>(i) / 255.0;
        linear[i] = static_cast<float>(c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4));
    }
    std::vector<uint8_t> encoded(4097);
    for (size_t i = 0; i < encoded.size(); ++i) {
        const double v = static_cast<double>(i) / 4096.0;
        encoded[i] = static_cast<uint8_t>((v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055) * 255.0 + 0.5);
    }
    const auto encode = [&encoded](const float v) { return static_cast<uint32_t>(encoded[static_cast<size_t>(unit_range(v) * 4096.0f + 0.5f)]); };

    const stretched_image_t diffuse(images[0], base->width, base->height), specular(images[1], base->width, base->height);
    const auto color = [&linear](const stretched_image_t &image, const uint32_t x, const uint32_t y, const vec3f_t factor) -> vec3f_t {
        const auto channel = [&](const int shift, const float f) { return unit_range(linear[to_byte(image.channel(x, y, shift))] * f); };
        return {channel(16, factor.x), channel(8, factor.y), channel(0, factor.z)};
    };
    for (uint32_t y = 0; y < base->height; ++y) {
        for (uint32_t x = 0; x < base->width; ++x) {
            float metallic;
            const vec3f_t c = metallic_from_specular(color(diffuse, x, y, material.diffuse), color(specular, x, y, material.specular), &metallic);
            const float roughness = 255.0f * (1.0f - unit_range(specular.channel(x, y, 24) / 255.0f * material.glossiness));
            const size_t i = static_cast<size_t>(y) * base->width + x;
            base->pixels[i] = to_byte(diffuse.channel(x, y, 24)) << 24 | encode(c.x) << 16 | encode(c.y) << 8 | encode(c.z);
            surface->pixels[i] = 0xFFFF0000u | to_byte(roughness) << 8 | to_byte(metallic * 255.0f);
        }
    }
}

} // namespace openrast
