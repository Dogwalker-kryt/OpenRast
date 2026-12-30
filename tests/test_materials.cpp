/**
 * how materials reflect light: surface_map_build() and the conversion of specular and glossiness materials, the statements of
 * mtl files and their maps, and what mesh_build() makes of it. the ones of glTF files are in test_gltf.cpp
 */

#include "test_common.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/surface_map.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

template <typename Pixel>
image_t make_image(const uint32_t width, const uint32_t height, const Pixel pixel) {
    image_t image;
    image.width = width;
    image.height = height;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) image.pixels.push_back(pixel(x, y));
    }
    return image;
}

uint32_t gray(const uint32_t v) { return 0xFF000000u | v << 16 | v << 8 | v; }

int channel(const uint32_t pixel, const int shift) { return static_cast<int>(pixel >> shift & 0xFF); }

bool near(const float a, const double b, const double tolerance = 1e-5) { return std::fabs(static_cast<double>(a) - b) <= tolerance; }

// ---------------------------------------------------------------------------------------------------- surface maps

void test_surface_map() {
    const image_t occlusion = make_image(3, 2, [](uint32_t x, uint32_t y) { return 0xFF000000u | (40 + x * 50 + y * 10) << 16 | 0x1234; });
    const image_t rough = make_image(3, 2, [](uint32_t x, uint32_t y) { return 0xFF000000u | (x * 60 + y * 7) << 8 | 0x990011; });
    const image_t metal = make_image(3, 2, [](uint32_t x, uint32_t y) { return (200 - x * 30 - y * 5) << 24 | 0x445566; });

    // every channel from an image of its own, wherever it is there
    const image_t all = surface_map_build({&occlusion, 16}, 1.0f, {&rough, 8}, {&metal, 24});
    CHECK(all.width == 3 && all.height == 2 && all.pixels.size() == 6, "surface map: %u x %u", all.width, all.height);
    for (uint32_t i = 0; i < all.pixels.size(); ++i) {
        const uint32_t p = all.pixels[i];
        CHECK(channel(p, 16) == channel(occlusion.pixels[i], 16) && channel(p, 8) == channel(rough.pixels[i], 8) && channel(p, 0) == channel(metal.pixels[i], 24) &&
                  channel(p, 24) == 255,
              "surface map: texel %u is %08x", i, p);
    }

    // half of the occlusion, and nothing but occlusion
    const image_t half = surface_map_build({&occlusion, 16}, 0.5f, {}, {});
    for (uint32_t i = 0; i < half.pixels.size(); ++i) {
        const double expected = 255.0 + 0.5 * (channel(occlusion.pixels[i], 16) - 255.0);
        CHECK(std::fabs(channel(half.pixels[i], 16) - expected) <= 0.5 && (half.pixels[i] & 0xFFFF) == 0xFFFF, "surface map: half of %d gives %08x",
              channel(occlusion.pixels[i], 16), half.pixels[i]);
    }
    for (const float strength : {0.0f, -3.0f, NAN}) {
        CHECK(surface_map_build({&occlusion, 16}, strength, {}, {}).pixels[0] == 0xFFFFFFFFu, "surface map: strength %g dims", strength);
    }
    CHECK(surface_map_build({&occlusion, 16}, 7.0f, {}, {}).pixels[0] == (0xFF00FFFFu | 40u << 16), "surface map: a strength above 1");

    // as wide and as high as the biggest, the others get interpolated between the centers of their texels
    const image_t two = make_image(2, 1, [](uint32_t x, uint32_t) { return gray(x * 200); });
    const image_t tall = make_image(4, 3, [](uint32_t x, uint32_t y) { return gray(x * 10 + y); });
    const image_t mixed = surface_map_build({}, 0.0f, {&two, 16}, {&tall, 0});
    CHECK(mixed.width == 4 && mixed.height == 3, "surface map: mixed sizes give %u x %u", mixed.width, mixed.height);
    const int stretched[4] = {0, 50, 150, 200};
    for (uint32_t y = 0; y < 3; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t p = mixed.pixels[y * 4 + x];
            CHECK(channel(p, 16) == 255 && channel(p, 8) == stretched[x] && channel(p, 0) == static_cast<int>(x * 10 + y), "surface map: %u %u is %08x", x, y, p);
        }
    }
    const image_t wide = make_image(4, 1, [](uint32_t x, uint32_t) { return gray(x); });
    const image_t high = make_image(1, 5, [](uint32_t, uint32_t y) { return gray(y); });
    const image_t both = surface_map_build({&wide, 16}, 1.0f, {&high, 16}, {});
    CHECK(both.width == 4 && both.height == 5 && both.pixels[4 * 3 + 2] == 0xFF0203FFu, "surface map: 4 x 1 and 1 x 5 give %u x %u", both.width, both.height);

    const image_t nothing;
    CHECK(surface_map_build({}, 1.0f, {}, {}).pixels.empty() && surface_map_build({&nothing, 16}, 1.0f, {&nothing, 8}, {}).pixels.empty(), "surface map: from nothing");
}

double srgb_encode(const double v) { return v <= 0.0031308 ? v * 12.92 : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055; }
double srgb_decode(const double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }

void test_specular_conversion() {
    // no metal: what scatters nothing but its diffuse color stays that. a metal: only the mirrored color counts
    float metallic = -1.0f;
    vec3f_t base = metallic_from_specular({0.5f, 0.25f, 0.125f}, {0.04f, 0.04f, 0.04f}, &metallic);
    CHECK(near(base.x, 0.5) && near(base.y, 0.25) && near(base.z, 0.125) && metallic == 0.0f, "conversion: plastic gives %g %g %g metallic %g", base.x, base.y, base.z,
          metallic);
    base = metallic_from_specular({0.0f, 0.0f, 0.0f}, {1.0f, 0.77f, 0.34f}, &metallic);
    CHECK(near(base.x, 1.0) && near(base.y, 0.77) && near(base.z, 0.34) && near(metallic, 1.0), "conversion: gold gives %g %g %g metallic %g", base.x, base.y, base.z,
          metallic);
    base = metallic_from_specular({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, &metallic);
    CHECK(base.x == 0.0f && metallic == 0.0f, "conversion: black gives %g metallic %g", base.x, metallic);
    // a mirror scatters nothing, whatever its diffuse color says
    base = metallic_from_specular({0.3f, 0.6f, 0.9f}, {1.0f, 1.0f, 1.0f}, &metallic);
    CHECK(near(base.x, 1.0) && near(base.y, 1.0) && near(base.z, 1.0) && near(metallic, 1.0), "conversion: a mirror gives %g %g %g metallic %g", base.x, base.y,
          base.z, metallic);

    // colors no metallic and roughness material has, a bit of both comes out. the numbers are from a program of its own
    base = metallic_from_specular({0.5f, 0.2f, 0.1f}, {0.3f, 0.2f, 0.25f}, &metallic);
    CHECK(near(base.x, 0.679113) && near(base.y, 0.304714) && near(base.z, 0.220607) && near(metallic, 0.488313), "conversion: %g %g %g metallic %g", base.x, base.y,
          base.z, metallic);
    base = metallic_from_specular({0.9f, 0.8f, 0.1f}, {0.1f, 0.12f, 0.4f}, &metallic);
    CHECK(near(base.x, 0.703372) && near(base.y, 0.631390) && near(base.z, 0.158752) && near(metallic, 0.223102), "conversion: %g %g %g metallic %g", base.x, base.y,
          base.z, metallic);

    // the other way round and back: the colors a metallic and roughness material scatters and mirrors
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> share(0.0f, 1.0f);
    double worst_gray = 0.0, worst_color = 0.0;
    for (int i = 0; i < 4000; ++i) {
        const bool colored = i % 2 == 1;
        const float m = i % 5 == 0 ? 0.0f : i % 7 == 0 ? 1.0f : share(rng);
        const float bright = 0.06f + 0.94f * share(rng);
        const float color[3] = {bright, colored ? bright * (0.5f + 0.5f * share(rng)) : bright, colored ? bright * (0.5f + 0.5f * share(rng)) : bright};
        float specular[3], diffuse[3];
        for (int c = 0; c < 3; ++c) specular[c] = 0.04f + (color[c] - 0.04f) * m;
        const float left = 1.0f - std::max({specular[0], specular[1], specular[2]});
        for (int c = 0; c < 3; ++c) diffuse[c] = left > 1e-4f ? color[c] * (1.0f - m) * 0.96f / left : 0.0f;
        const vec3f_t back = metallic_from_specular({diffuse[0], diffuse[1], diffuse[2]}, {specular[0], specular[1], specular[2]}, &metallic);
        const double off = std::max({std::fabs(back.x - color[0]), std::fabs(back.y - color[1]), std::fabs(back.z - color[2]), std::fabs(metallic - m)});
        (colored ? worst_color : worst_gray) = std::max(colored ? worst_color : worst_gray, off);
    }
    // for colors it is only close: how metallic it is comes from how bright they look
    CHECK(worst_gray < 0.002, "conversion: grays come back %g off", worst_gray);
    CHECK(worst_color < 0.05, "conversion: colors come back %g off", worst_color);

    // whatever comes in, what comes out is a color
    bool fine = true;
    for (int i = 0; i < 4000; ++i) {
        const auto any = [&] { return i % 3 == 0 ? static_cast<float>(rng() % 2) : share(rng); };
        const vec3f_t d = {any(), any(), any()}, s = {any(), any(), any()};
        const vec3f_t b = metallic_from_specular(d, s, &metallic);
        for (const float v : {b.x, b.y, b.z, metallic}) fine &= v >= 0.0f && v <= 1.0f;
    }
    CHECK(fine, "conversion: something outside of 0 to 1");
}

void test_converted_images() {
    // every texel like the numbers, with the alpha of the diffuse image and the roughness from that of the other one
    std::mt19937 rng(11);
    const auto noise = [&rng](uint32_t, uint32_t) { return static_cast<uint32_t>(rng()); };
    const image_t diffuse = make_image(8, 4, noise), specular = make_image(8, 4, noise);
    specular_glossiness_t material;
    material.diffuse = {0.9f, 0.8f, 1.0f};
    material.specular = {0.5f, 1.0f, 0.7f};
    material.glossiness = 0.75f;
    material.diffuse_image = &diffuse;
    material.specular_image = &specular;
    image_t base, surface;
    metallic_from_specular(material, &base, &surface);
    CHECK(base.width == 8 && base.height == 4 && surface.width == 8 && surface.height == 4 && base.pixels.size() == 32 && surface.pixels.size() == 32, "converted images: sizes");
    if (base.pixels.size() != 32 || surface.pixels.size() != 32) return;
    int worst = 0;
    for (size_t i = 0; i < 32; ++i) {
        const auto light = [](const uint32_t p, const int shift, const float factor) { return static_cast<float>(srgb_decode(channel(p, shift) / 255.0) * factor); };
        float metallic;
        const vec3f_t expected = metallic_from_specular({light(diffuse.pixels[i], 16, 0.9f), light(diffuse.pixels[i], 8, 0.8f), light(diffuse.pixels[i], 0, 1.0f)},
                                                        {light(specular.pixels[i], 16, 0.5f), light(specular.pixels[i], 8, 1.0f), light(specular.pixels[i], 0, 0.7f)},
                                                        &metallic);
        const auto off = [&worst](const int got, const double wanted) { worst = std::max(worst, static_cast<int>(std::lround(std::fabs(got - wanted * 255.0) - 0.49))); };
        off(channel(base.pixels[i], 16), srgb_encode(expected.x));
        off(channel(base.pixels[i], 8), srgb_encode(expected.y));
        off(channel(base.pixels[i], 0), srgb_encode(expected.z));
        off(channel(surface.pixels[i], 0), metallic);
        off(channel(surface.pixels[i], 8), 1.0 - channel(specular.pixels[i], 24) / 255.0 * 0.75);
        CHECK(channel(base.pixels[i], 24) == channel(diffuse.pixels[i], 24) && channel(surface.pixels[i], 16) == 255, "converted images: texel %zu", i);
    }
    CHECK(worst <= 1, "converted images: %d of 255 off", worst);

    // an image that is multiplied by 1 and is no metal comes out as it was
    material = {};
    material.specular = {0.04f, 0.04f, 0.04f};
    material.diffuse_image = &diffuse;
    metallic_from_specular(material, &base, &surface);
    CHECK(base.pixels == diffuse.pixels, "converted images: plastic changed its color");
    CHECK(surface.pixels.size() == 32 && surface.pixels[5] == 0xFFFF0000u, "converted images: polished plastic has the surface %08x", surface.pixels[5]);

    // only a specular image, and none at all
    material = {};
    material.diffuse = {0.0f, 0.0f, 0.0f};
    material.specular_image = &specular;
    metallic_from_specular(material, &base, &surface);
    CHECK(base.pixels.size() == 32 && channel(base.pixels[0], 24) == 255, "converted images: only a specular image");
    metallic_from_specular({}, &base, &surface);
    CHECK(base.pixels.empty() && surface.pixels.empty(), "converted images: from nothing");
}

/**
 * @brief a channel of an image stretched to width x height: bilinear between the centers of its texels, in double
 */
double stretched(const image_t &image, const uint32_t width, const uint32_t height, const uint32_t x, const uint32_t y, const int shift) {
    const double u = std::clamp((x + 0.5) * image.width / width - 0.5, 0.0, image.width - 1.0);
    const double v = std::clamp((y + 0.5) * image.height / height - 0.5, 0.0, image.height - 1.0);
    const auto left = static_cast<uint32_t>(u), top = static_cast<uint32_t>(v);
    double sum = 0.0;
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t column = std::min(left + i % 2, image.width - 1), row = std::min(top + i / 2, image.height - 1);
        const double share = (i % 2 ? u - left : 1.0 - (u - left)) * (i / 2 ? v - top : 1.0 - (v - top));
        sum += share * channel(image.pixels[static_cast<size_t>(row) * image.width + column], shift);
    }
    return sum;
}

/**
 * @brief the conversion as the Khronos group writes it, in double. color gets the base color, the return value is how
 *        metallic it is
 */
double convert_in_double(const double (&diffuse)[3], const double (&specular)[3], double (&color)[3]) {
    const auto bright = [](const double (&c)[3]) { return std::sqrt(0.299 * c[0] * c[0] + 0.587 * c[1] * c[1] + 0.114 * c[2] * c[2]); };
    const double rest = 1.0 - std::max({specular[0], specular[1], specular[2]});
    double metallic = 0.0;
    if (bright(specular) >= 0.04) {
        const double b = bright(diffuse) * rest / 0.96 + bright(specular) - 0.08, c = 0.04 - bright(specular);
        metallic = std::clamp((-b + std::sqrt(std::max(b * b - 0.16 * c, 0.0))) / 0.08, 0.0, 1.0);
    }
    for (int i = 0; i < 3; ++i) {
        const double from_diffuse = diffuse[i] * rest / 0.96 / std::max(1.0 - metallic, 1e-6);
        const double from_specular = (specular[i] - 0.04 * (1.0 - metallic)) / std::max(metallic, 1e-6);
        color[i] = std::clamp(from_diffuse + (from_specular - from_diffuse) * metallic * metallic, 0.0, 1.0);
    }
    return metallic;
}

/**
 * @brief surface maps and converted images of any sizes against the same in double
 */
void test_maps_against_double() {
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> share(0.0f, 1.0f);
    const auto noise = [&rng](uint32_t, uint32_t) { return static_cast<uint32_t>(rng()); };
    size_t texels = 0, wrong_maps = 0, wrong_colors = 0;
    for (int k = 0; k < 400; ++k) {
        // widths around the 8 texels that get computed at once. every fourth time all images have the same size
        const uint32_t w = 1 + rng() % 20, h = 1 + rng() % 5;
        const auto any_size = [&] { return k % 4 ? make_image(1 + rng() % 20, 1 + rng() % 5, noise) : make_image(w, h, noise); };
        const image_t a = any_size(), b = any_size(), c = any_size();

        const float strength = share(rng);
        const image_t map = surface_map_build({&a, 16}, strength, {&b, 24}, {&c, 0});
        for (uint32_t y = 0; y < map.height; ++y) {
            for (uint32_t x = 0; x < map.width; ++x) {
                const uint32_t p = map.pixels[static_cast<size_t>(y) * map.width + x];
                const auto fits = [](const int got, const double exact) { return std::fabs(got - exact) <= 0.501; };
                wrong_maps += !fits(channel(p, 16), 255.0 + static_cast<double>(strength) * (stretched(a, map.width, map.height, x, y, 16) - 255.0)) ||
                              !fits(channel(p, 8), stretched(b, map.width, map.height, x, y, 24)) ||
                              !fits(channel(p, 0), stretched(c, map.width, map.height, x, y, 0)) || p >> 24 != 0xFF;
                ++texels;
            }
        }
        CHECK(map.width == std::max({a.width, b.width, c.width}) && map.height == std::max({a.height, b.height, c.height}), "maps in double: %u x %u", map.width, map.height);

        specular_glossiness_t material;
        material.diffuse = {share(rng), 1.0f, 0.5f};
        material.specular = {1.0f, share(rng), 0.25f};
        material.glossiness = share(rng);
        material.diffuse_image = &a;
        material.specular_image = &b;
        image_t base, surface;
        metallic_from_specular(material, &base, &surface);
        for (uint32_t y = 0; y < base.height; ++y) {
            for (uint32_t x = 0; x < base.width; ++x) {
                // the bytes of the base color, its alpha, the roughness and how metallic it is, in double. off gets added to
                // the bytes of the diffuse and of the specular color
                using bytes_t = std::array<double, 6>;
                const auto convert = [&](const bytes_t &off) -> bytes_t {
                    const auto light = [&](const image_t &image, const int shift, const float factor, const double add) {
                        const double byte = std::clamp(stretched(image, base.width, base.height, x, y, shift) + add, 0.0, 255.0);
                        return srgb_decode(byte / 255.0) * static_cast<double>(factor);
                    };
                    const double diffuse[3] = {light(a, 16, material.diffuse.x, off[0]), light(a, 8, material.diffuse.y, off[1]), light(a, 0, material.diffuse.z, off[2])};
                    const double specular[3] = {light(b, 16, material.specular.x, off[3]), light(b, 8, material.specular.y, off[4]), light(b, 0, material.specular.z, off[5])};
                    double color[3];
                    const double metallic = convert_in_double(diffuse, specular, color);
                    const double roughness = 1.0 - stretched(b, base.width, base.height, x, y, 24) / 255.0 * static_cast<double>(material.glossiness);
                    return {srgb_encode(color[0]) * 255.0, srgb_encode(color[1]) * 255.0, srgb_encode(color[2]) * 255.0, stretched(a, base.width, base.height, x, y, 24),
                            roughness * 255.0, metallic * 255.0};
                };
                // srgb_to_linear() may be 0.06 of a byte off in every channel, and that counts for more in some places: from
                // dark plastics to dark metals the formula jumps (both look the same)
                const bytes_t exact = convert({});
                bytes_t low = exact, high = exact;
                const auto allow = [&](const bytes_t &off) {
                    const bytes_t other = convert(off);
                    for (size_t i = 0; i < 6; ++i) (other[i] < exact[i] ? low : high)[i] += other[i] - exact[i];
                };
                for (const double step : {-0.06, 0.06}) {
                    for (size_t i = 0; i < 6; ++i) {
                        bytes_t one{};
                        one[i] = step;
                        allow(one);
                    }
                    allow({step, step, step, step, step, step});
                    allow({step, step, step, -step, -step, -step});
                }
                const uint32_t p = base.pixels[static_cast<size_t>(y) * base.width + x], q = surface.pixels[static_cast<size_t>(y) * base.width + x];
                const int got[6] = {channel(p, 16), channel(p, 8), channel(p, 0), channel(p, 24), channel(q, 8), channel(q, 0)};
                bool wrong = q >> 16 != 0xFFFF;
                for (size_t i = 0; i < 6; ++i) wrong |= got[i] < low[i] - 0.51 || got[i] > high[i] + 0.51;
                wrong_colors += wrong;
            }
        }
    }
    CHECK(wrong_maps == 0, "maps in double: %zu of %zu texels are wrong", wrong_maps, texels);
    CHECK(wrong_colors == 0, "converted in double: %zu of %zu texels are wrong", wrong_colors, texels);
}

// ----------------------------------------------------------------------------------------------------------- mtl

void test_mtl_numbers() {
    const std::string materials =
        "newmtl plain\nKd 1 0 0\n"
        "newmtl exponent\nNs 30\n"
        "newmtl polished\nNs 100000\n"
        "newmtl no_highlight\nKs 0 0 0\nNs 500\n"
        "newmtl illum_1\nillum 1\nNs 500\n"
        "newmtl said\nNs 500\nPr 0.7\nPm 0.9\nillum 1\nKs 0 0 0\n"
        "newmtl reflecting\nKa 0.8 0.8 0.8\nKs 0.5 0.5 0.5\nNs 250\nillum 3\n"
        "newmtl shining\nKe 0.5 1 20\n"
        "newmtl out_of_range\nPr 7\nPm -0.5\nKe -1 nan 0\nNs -4\n"
        "newmtl broken\nPr x\nPm\nNs 1e99\nillum none\nKe 1 2\n";
    const std::vector<mtl_material_t> m = mtl_parse("# made by hand\n" + materials);
    CHECK(m.size() == 10, "mtl numbers: %zu materials", m.size());
    if (m.size() != 10) return;
    CHECK(m[0].roughness == 0.5f && m[0].metallic == 0.0f && m[0].emissive.x == 0.0f, "mtl numbers: plain is %g rough", m[0].roughness);
    // a highlight cos(a)^30 is as wide as the microfacets of roughness (2 / 32)^(1 / 4)
    CHECK(near(m[1].roughness, 0.5) && near(m[2].roughness, std::pow(2.0 / 100002.0, 0.25)), "mtl numbers: exponents give %g and %g", m[1].roughness, m[2].roughness);
    CHECK(m[3].roughness == 1.0f && m[4].roughness == 1.0f, "mtl numbers: without a highlight %g and %g", m[3].roughness, m[4].roughness);
    CHECK(m[5].roughness == 0.7f && m[5].metallic == 0.9f, "mtl numbers: Pr and Pm give %g and %g", m[5].roughness, m[5].metallic);
    CHECK(near(m[6].roughness, std::pow(2.0 / 252.0, 0.25)) && m[6].metallic == 0.0f, "mtl numbers: Ka of any program is %g metallic", m[6].metallic);
    CHECK(m[7].emissive.x == 0.5f && m[7].emissive.y == 1.0f && m[7].emissive.z == 20.0f, "mtl numbers: Ke");
    CHECK(m[8].roughness == 1.0f && m[8].metallic == 0.0f, "mtl numbers: out of range %g %g", m[8].roughness, m[8].metallic);
    CHECK(m[9].roughness == 0.5f && m[9].metallic == 0.0f && m[9].emissive.x == 0.0f, "mtl numbers: broken %g %g", m[9].roughness, m[9].metallic);

    // Blender writes 1000 * (1 - roughness)^2, and its metallic into Ka where illum says that it reflects
    const std::vector<mtl_material_t> b = mtl_parse("# Blender 4.2.0 MTL File: 'None'\n# www.blender.org\n\n" + materials);
    CHECK(b.size() == 10, "mtl of Blender: %zu materials", b.size());
    if (b.size() != 10) return;
    CHECK(near(b[6].roughness, 0.5) && near(b[6].metallic, 0.8), "mtl of Blender: roughness %g metallic %g", b[6].roughness, b[6].metallic);
    CHECK(b[2].roughness == 0.0f && b[3].roughness == 1.0f && b[5].roughness == 0.7f && b[5].metallic == 0.9f, "mtl of Blender: the others");
    // older versions wrote it in other ways and didn't say which they are
    const std::vector<mtl_material_t> old = mtl_parse("# Blender MTL File: 'None'\n" + materials);
    CHECK(old.size() == 10 && old[6].roughness == m[6].roughness && old[6].metallic == 0.0f, "mtl of an old Blender");
}

/**
 * @brief how much of what is behind it a material hides: d says it, or Tr the other way around
 */
void test_mtl_alphas() {
    const std::vector<mtl_material_t> m = mtl_parse("newmtl nothing\nKd 1 0 0\n"
                                                    "newmtl solid\nd 1\n"
                                                    "newmtl glass\nd 0.25\n"
                                                    "newmtl tr\nTr 0.75\n"
                                                    "newmtl solid_tr\nTr 0\n"
                                                    "newmtl d_goes_first\nTr 0.9\nd 0.5\n"
                                                    "newmtl in_any_order\nd 0.5\nTr 0.9\n"
                                                    "newmtl mixed_up\nTr 1\n" // more likely to be a d than something nobody can see
                                                    "newmtl nobody_can_see_it\nd 0\nTr 1\n"
                                                    "newmtl out_of_range\nd 7\n"
                                                    "newmtl negative\nd -1\nTr 0.5\n"
                                                    "newmtl broken\nd nan\nTr x\n"
                                                    "newmtl halo\nd -halo 0.5\n");
    const float expected[] = {1.0f, 1.0f, 0.25f, 0.25f, 1.0f, 0.5f, 0.5f, 1.0f, 0.0f, 1.0f, 0.5f, 1.0f, 1.0f};
    CHECK(m.size() == std::size(expected), "mtl alphas: %zu materials", m.size());
    for (size_t i = 0; i < std::min(m.size(), std::size(expected)); ++i) CHECK(m[i].alpha == expected[i], "mtl alphas: %s has %g", m[i].name.c_str(), m[i].alpha);
}

bool write_file(const std::string &path, const std::string &data) {
    FILE *file = fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = fwrite(data.data(), 1, data.size(), file) == data.size();
    return fclose(file) == 0 && ok;
}

/**
 * @brief the image as a binary pnm file, P5 when it is gray
 */
std::string pnm(const image_t &image, const bool is_gray) {
    std::string data = (is_gray ? "P5\n" : "P6\n") + std::to_string(image.width) + " " + std::to_string(image.height) + "\n255\n";
    for (const uint32_t p : image.pixels) {
        if (!is_gray) {
            data += static_cast<char>(p >> 16 & 0xFF);
            data += static_cast<char>(p >> 8 & 0xFF);
        }
        data += static_cast<char>(p & 0xFF);
    }
    return data;
}

void test_mtl_maps() {
    char directory[] = "/tmp/openrast_materials_XXXXXX";
    if (!mkdtemp(directory)) {
        CHECK(false, "mtl maps: no temporary directory");
        return;
    }
    const std::string dir = directory;
    const image_t rough = make_image(4, 4, [](uint32_t x, uint32_t y) { return gray(x * 50 + y); });
    const image_t metal = make_image(2, 2, [](uint32_t x, uint32_t y) { return gray(x * 200 + y * 55); });
    const image_t packed = make_image(4, 2, [](uint32_t x, uint32_t y) { return 0xFF000000u | (x * 10) << 16 | (100 + x) << 8 | (200 + y); });
    const char *files[] = {"rough.pgm", "metal.pgm", "packed.ppm", "broken.png", "m.mtl", "m.obj"};
    const std::string materials[] = {
        "newmtl two\nPr 0.3\nPm 0.4\nmap_Pr rough.pgm\nmap_Pm metal.pgm\n",
        "newmtl packed\nmap_Pr packed.ppm\nmap_Pm packed.ppm\nmap_Ke packed.ppm\nmap_Kd packed.ppm\n",
        "newmtl red\nmap_Pr -imfchan r packed.ppm\nPm 0.25\n",
        "newmtl metal_only\nPr 0.3\nmap_Pm metal.pgm\n",
        "newmtl again\nmap_Pr rough.pgm\nmap_Pm metal.pgm\n",
        "newmtl missing\nPr 0.3\nPm 0.4\nmap_Pr nothere.png\nmap_Pm metal.pgm\n",
        "newmtl broken\nPr 0.3\nPm 0.4\nmap_Pr broken.png\nKe 1 1 1\nmap_Ke nothere.png\n",
        "newmtl moved\nmap_Pr -s 2 3 -o 0.5 0.25 rough.pgm\nmap_Ke -s 4 4 packed.ppm\nKe 0.25 0 1\n",
        "newmtl lamp\nKe 1 0.5 3\n",
        "newmtl green\nmap_Pr -imfchan g packed.ppm\nPm 0.25\n",
    };
    std::string mtl, obj = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n";
    for (const std::string &m : materials) {
        mtl += m;
        obj += "usemtl" + m.substr(6, m.find('\n') - 6) + "\nf 1/1/1 2/2/1 3/3/1\n";
    }
    CHECK(write_file(dir + "/rough.pgm", pnm(rough, true)) && write_file(dir + "/metal.pgm", pnm(metal, true)) && write_file(dir + "/packed.ppm", pnm(packed, false)) &&
              write_file(dir + "/broken.png", "no png") && write_file(dir + "/m.mtl", mtl) && write_file(dir + "/m.obj", obj),
          "mtl maps: writing the files failed");

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(obj_load((dir + "/m.obj").c_str(), &model) && materials_load((dir + "/m.obj").c_str(), &model, &library, &warnings), "mtl maps: loading failed");
    const auto warned = [&warnings](const char *text) {
        for (const std::string &w : warnings) {
            if (w.find(text) != std::string::npos) return true;
        }
        return false;
    };
    const auto &m = library.materials;
    CHECK(m.size() == 10, "mtl maps: %zu materials", m.size());
    if (m.size() == 10) {
        const auto image = [&library](const int index) { return index >= 0 ? library.images[static_cast<size_t>(index)] : image_t{}; };

        // two gray images of different sizes in one, the numbers don't count any more
        const surface_t &two = m[0].surface;
        CHECK(two.surface_map >= 0 && two.roughness == 1.0f && two.metallic == 1.0f, "mtl maps: two is %g rough", two.roughness);
        CHECK(image(two.surface_map).pixels == surface_map_build({}, 0.0f, {&rough, 16}, {&metal, 16}).pixels, "mtl maps: the two maps");
        CHECK(m[4].surface.surface_map == two.surface_map, "mtl maps: the same two maps were loaded again");

        // both in one image in color, which is the texture and the emissive map as well. without a Ke that one shines
        const surface_t &one = m[1].surface;
        CHECK(image(one.surface_map).pixels == surface_map_build({}, 0.0f, {&packed, 8}, {&packed, 0}).pixels, "mtl maps: packed");
        CHECK(m[1].image >= 0 && one.emissive_map == m[1].image && image(one.emissive_map).pixels == packed.pixels, "mtl maps: emissive map %d, texture %d", one.emissive_map,
              m[1].image);
        CHECK(one.emissive.x == 1.0f && one.emissive.y == 1.0f && one.emissive.z == 1.0f, "mtl maps: a map_Ke without a Ke");

        // -imfchan, and only one of the maps
        const surface_t &red = m[2].surface;
        CHECK(red.roughness == 1.0f && red.metallic == 0.25f && image(red.surface_map).pixels == surface_map_build({}, 0.0f, {&packed, 16}, {}).pixels, "mtl maps: -imfchan r");
        CHECK(image(m[9].surface.surface_map).pixels == surface_map_build({}, 0.0f, {&packed, 8}, {}).pixels, "mtl maps: -imfchan g of the same file");
        const surface_t &metal_only = m[3].surface;
        CHECK(metal_only.roughness == 0.3f && metal_only.metallic == 1.0f && image(metal_only.surface_map).pixels == surface_map_build({}, 0.0f, {}, {&metal, 16}).pixels,
              "mtl maps: only map_Pm");

        // without its file a map leaves the number, and a lamp stays dark
        const surface_t &missing = m[5].surface;
        CHECK(missing.roughness == 0.3f && missing.metallic == 1.0f && missing.surface_map == metal_only.surface_map, "mtl maps: missing is %g rough, %g metallic, map %d",
              missing.roughness, missing.metallic, missing.surface_map);
        const surface_t &broken = m[6].surface;
        CHECK(broken.roughness == 0.3f && broken.metallic == 0.4f && broken.surface_map == -1 && broken.emissive_map == -1 && broken.emissive.x == 0.0f, "mtl maps: broken");
        CHECK(warned("roughness map nothere.png of material missing not found") && warned("broken.png: ") && warned("nothere.png of material broken not found"),
              "mtl maps: warnings about missing files");

        // the first map says how all are moved. a Ke is a color of the screen, linear is less
        CHECK(m[7].uv_scale.x == 2.0f && m[7].uv_scale.y == 3.0f && m[7].uv_offset.x == 0.5f && m[7].uv_offset.y == 0.25f, "mtl maps: moved by -s %g %g", m[7].uv_scale.x,
              m[7].uv_scale.y);
        CHECK(warned("the emissive map of material moved has other -s or -o options than its map_Pr, it uses those of map_Pr"), "mtl maps: warning about -s");
        CHECK(near(m[7].surface.emissive.x, srgb_decode(0.25)) && m[7].surface.emissive.y == 0.0f && m[7].surface.emissive.z == 1.0f && m[7].surface.emissive_map >= 0,
              "mtl maps: Ke 0.25 gives %g", m[7].surface.emissive.x);
        CHECK(near(m[8].surface.emissive.y, srgb_decode(0.5)) && m[8].surface.emissive.z == 3.0f && m[8].surface.emissive_map == -1, "mtl maps: Ke 3 gives %g",
              m[8].surface.emissive.z);
        // the texture, and the surface maps of two, packed, red, metal_only, moved and green
        CHECK(library.images.size() == 7 && library.image_paths.size() == 7, "mtl maps: %zu images", library.images.size());
    }

    // materials with no other map have texture coordinates as well
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.textured() && mesh.triangle_surfaces.size() == 10, "mtl maps: the mesh has %zu surfaces",
          mesh.surfaces.size());
    if (mesh.triangle_surfaces.size() == 10 && mesh.uvs.size() == mesh.vertex_count()) {
        const vec2f_t moved = mesh.uvs[mesh.indexes[7 * 3 + 1]];
        CHECK(near(moved.x, 2.5) && near(moved.y, 0.75), "mtl maps: moved is at %g %g", moved.x, moved.y);
        const surface_t &s = mesh.surfaces[mesh.triangle_surfaces[3]];
        CHECK(s.surface_map > 0 && static_cast<size_t>(s.surface_map) < mesh.textures.size() && mesh.textures[static_cast<size_t>(s.surface_map)].texels[1] == 0xFFFFFFC8u,
              "mtl maps: the texture of map_Pm is %d", s.surface_map);
    }
    obj_free(&model);
    for (const char *name : files) unlink((dir + "/" + name).c_str());
    rmdir(directory);
}

// ---------------------------------------------------------------------------------------------------------- mesh

void test_mesh_surfaces() {
    // 6 triangles: a, b, a, nothing, c (the same surface as b), d (its images don't exist)
    obj_model model{};
    const char *text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
                       "usemtl a\nf 1/1 2/2 3/3\nusemtl b\nf 1/1 2/2 3/3\nusemtl a\nf 1/1 2/2 3/3\nusemtl c\nf 1/1 2/2 3/3\nusemtl d\nf 1/1 2/2 3/3\n";
    CHECK(load_obj_text(text, &model) && model.material_name_count == 4, "mesh surfaces: obj");
    material_library_t library;
    library.materials.resize(4);
    library.images.assign(2, make_image(1, 1, [](uint32_t, uint32_t) { return 0xFF808080u; }));
    library.materials[0].surface.metallic = 1.0f;
    library.materials[1].surface.surface_map = 1;
    library.materials[1].diffuse = {1.0f, 0.0f, 0.0f};
    library.materials[2].surface.surface_map = 1;
    library.materials[3].surface.surface_map = 2;
    library.materials[3].surface.emissive_map = -7;
    library.materials[3].surface.roughness = 0.25f;
    library.default_surface.roughness = 0.75f;
    library.default_surface.emissive_map = 0; // makes no sense without texture coordinates

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh surfaces: out of memory");
    CHECK(mesh.surfaces.size() == 4 && mesh.triangle_surfaces.size() == 6, "mesh surfaces: %zu surfaces, %zu triangles", mesh.surfaces.size(), mesh.triangle_surfaces.size());
    if (mesh.surfaces.size() == 4 && mesh.triangle_surfaces.size() == 6) {
        const auto of = [&mesh](const size_t triangle) { return mesh.surfaces[mesh.triangle_surfaces[triangle]]; };
        CHECK(of(0).roughness == 0.75f && of(0).metallic == 0.0f && of(0).emissive_map == -1, "mesh surfaces: without a material");
        CHECK(of(1).metallic == 1.0f && of(1).surface_map == -1 && mesh.triangle_surfaces[3] == mesh.triangle_surfaces[1], "mesh surfaces: a");
        CHECK(of(2).metallic == 0.0f && of(2).surface_map == 2 && mesh.triangle_surfaces[4] == mesh.triangle_surfaces[2], "mesh surfaces: b and c");
        CHECK(of(5).roughness == 0.25f && of(5).surface_map == -1 && of(5).emissive_map == -1, "mesh surfaces: d");
    }
    // the surface map alone makes a textured mesh, without a texture its triangles are white
    CHECK(mesh.textured() && mesh.textures.size() == 3 && mesh.triangle_textures == std::vector<uint32_t>(6, 0u), "mesh surfaces: %zu textures", mesh.textures.size());
    bool has_uv = false, has_none = true;
    for (size_t k = 0; k < 3 && mesh.textured(); ++k) {
        has_uv |= mesh.uvs[mesh.indexes[2 * 3 + k]].x == 1.0f;
        has_none &= mesh.uvs[mesh.indexes[1 * 3 + k]].x == 0.0f;
    }
    CHECK(has_uv && has_none, "mesh surfaces: texture coordinates");

    // all the same: one surface, and nothing per triangle
    for (material_t &m : library.materials) m.surface = library.default_surface;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh surfaces: out of memory");
    CHECK(mesh.surfaces.size() == 2, "mesh surfaces: only the emissive map differs, %zu surfaces", mesh.surfaces.size());
    library.default_surface.emissive_map = -1;
    for (material_t &m : library.materials) m.surface = library.default_surface;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh surfaces: out of memory");
    CHECK(mesh.surfaces.size() == 1 && mesh.triangle_surfaces.empty() && mesh.surfaces[0].roughness == 0.75f && !mesh.textured(), "mesh surfaces: %zu instead of one",
          mesh.surfaces.size());

    // one that only differs in being unlit is another one. the bytes between and behind the numbers of a surface don't matter
    for (size_t i = 0; i < 4; ++i) {
        surface_t &s = library.materials[i].surface;
        std::memset(static_cast<void *>(&s), static_cast<int>(0x11 * (i + 1)), sizeof(s));
        s.metallic = 0.0f;
        s.roughness = 0.75f;
        s.emissive = {0.0f, 0.0f, 0.0f};
        s.surface_map = s.emissive_map = -1;
        s.unlit = i == 1;
    }
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.has_unlit(), "mesh surfaces: out of memory, or nothing is unlit");
    CHECK(mesh.surfaces.size() == 2 && mesh.triangle_surfaces == (std::vector<uint32_t>{0, 0, 1, 0, 0, 0}) && !mesh.surfaces[0].unlit && mesh.surfaces[1].unlit, "mesh surfaces: %zu, only b is unlit",
          mesh.surfaces.size());

    // no materials, no triangles: still a surface to change
    CHECK(mesh_build(&model, nullptr, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.surfaces.size() == 1 && mesh.surfaces[0].roughness == 0.5f && mesh.triangle_surfaces.empty(),
          "mesh surfaces: without a library");
    obj_free(&model);
    CHECK(load_obj_text("v 0 0 0\n", &model) && mesh_build(&model, nullptr, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.surfaces.size() == 1, "mesh surfaces: without triangles");
    obj_free(&model);
}

/**
 * @brief materials with a d less than 1 are blended, and map_d gives them an alpha for every texel instead of holes
 */
void test_blended_materials() {
    char directory[] = "/tmp/openrast_blended_XXXXXX";
    if (!mkdtemp(directory)) {
        CHECK(false, "blended materials: no temporary directory");
        return;
    }
    const std::string dir = directory;
    const image_t color = make_image(2, 2, [](uint32_t x, uint32_t y) { return 0xFF000000u | (x * 200) << 16 | (y * 100) << 8 | 7; });
    const image_t mask = make_image(2, 2, [](uint32_t x, uint32_t y) { return gray(x * 200 + y * 55); });
    const std::string mtl = "newmtl solid\nmap_Kd color.ppm\nd 1\n"
                            "newmtl glass\nKd 0.5 0.5 0.5\nd 0.25\n"
                            "newmtl smoke\nmap_Kd color.ppm\nmap_d mask.pgm\nd 0.75\n"
                            "newmtl leaf\nmap_Kd color.ppm\nmap_d mask.pgm\n"
                            "newmtl gone\nTr 0.5\nd 0\n";
    std::string obj = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    const char *names[] = {"gone", "smoke", "solid", "glass", "leaf"};
    for (const char *name : names) obj += std::string("usemtl ") + name + "\nf 1/1 2/2 3/3\n";
    const char *files[] = {"color.ppm", "mask.pgm", "m.mtl", "m.obj"};
    const std::string data[] = {pnm(color, false), pnm(mask, true), mtl, obj};
    for (size_t i = 0; i < std::size(files); ++i) CHECK(write_file(dir + "/" + files[i], data[i]), "blended materials: can't write %s", files[i]);

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(obj_load((dir + "/m.obj").c_str(), &model) && materials_load((dir + "/m.obj").c_str(), &model, &library, &warnings) && library.materials.size() == 5, "blended materials: load failed");
    if (library.materials.size() == 5) {
        const float alphas[] = {0.0f, 0.75f, 1.0f, 0.25f, 1.0f};
        for (size_t i = 0; i < 5; ++i) {
            const material_t &m = library.materials[i];
            CHECK(m.alpha == alphas[i] && m.blended == (alphas[i] < 1.0f) && m.alpha_cutoff == (i == 4 ? 0.5f : 0.0f), "blended materials: %s has the alpha %g and the cutoff %g", names[i], m.alpha,
                  m.alpha_cutoff);
        }
        const auto &m = library.materials;
        CHECK(m[1].image == m[4].image && m[1].image >= 0 && m[2].image >= 0 && m[1].image != m[2].image, "blended materials: the images are %d, %d and %d", m[1].image, m[2].image, m[4].image);
        const image_t &smoke = library.images[static_cast<size_t>(m[1].image)];
        for (size_t p = 0; p < 4; ++p) CHECK(smoke.pixels[p] == ((color.pixels[p] & 0x00FFFFFFu) | mask.pixels[p] << 24), "blended materials: texel %zu is %08x", p, smoke.pixels[p]);
    }
    CHECK(warnings.size() == 1 && warnings[0] == "material gone is see-through all over (d 0), nothing can be seen of it", "blended materials: %zu warnings", warnings.size());

    // glass, smoke and what nobody can see come last. smoke and the leaf share an image, but not what its alpha means
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.triangle_count() == 5 && mesh.blended_triangles == 3, "blended materials: %zu see-through triangles",
          mesh.blended_triangles);
    if (mesh.triangle_count() == 5 && mesh.blended_triangles == 3) {
        const texture_t &leaf = mesh.textures[mesh.triangle_textures[1]], &smoke = mesh.textures[mesh.triangle_textures[3]];
        CHECK(leaf.alpha_cutoff == 0.5f && !leaf.see_through && smoke.alpha_cutoff == 0.5f / 0.75f && smoke.see_through, "blended materials: cutoffs %g and %g", leaf.alpha_cutoff,
              smoke.alpha_cutoff);
        const float expected[] = {1.0f, 1.0f, 0.0f, 0.75f, 0.25f};
        for (size_t t = 0; t < 5; ++t) CHECK(mesh.alphas[mesh.indexes[t * 3]] == expected[t], "blended materials: triangle %zu has the alpha %g", t, mesh.alphas[mesh.indexes[t * 3]]);
    }
    obj_free(&model);
    for (const char *file : files) std::remove((dir + "/" + file).c_str());
    rmdir(directory);
}

} // namespace

void run_material_tests() {
    test_surface_map();
    test_specular_conversion();
    test_converted_images();
    test_maps_against_double();
    test_mtl_numbers();
    test_mtl_alphas();
    test_mtl_maps();
    test_blended_materials();
    test_mesh_surfaces();
}
