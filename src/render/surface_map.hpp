#pragma once

/**
 * @file
 * @brief the maps of a surface as material files have them, turned into the one image surface_t::surface_map wants
 */

#include "../image/image.hpp"
#include "../rasterizer/vector/vec.h"

namespace openrast {

/**
 * @brief one channel of an image
 */
struct image_channel_t {
    const image_t *image = nullptr; // null = 255 everywhere
    int shift = 16;                 // where it is in a pixel: 16 red, 8 green, 0 blue, 24 alpha
};

/**
 * @brief puts the maps of a surface into one image: red = occlusion, green = roughness, blue = metallic
 * @param occlusion_strength how much of the occlusion counts, from 0 (none) to 1
 * @return as wide and as high as the biggest of them, smaller ones get interpolated. empty when there is no image at all
 */
image_t surface_map_build(const image_channel_t &occlusion, float occlusion_strength, const image_channel_t &roughness, const image_channel_t &metallic);

/**
 * @brief a material that says which color it scatters and which it mirrors, instead of one color and how metallic it is:
 *        the specular and glossiness model of older files. colors are linear
 */
struct specular_glossiness_t {
    vec3f_t diffuse = {1.0f, 1.0f, 1.0f};
    vec3f_t specular = {1.0f, 1.0f, 1.0f};
    float glossiness = 1.0f;                 // 1 - roughness
    const image_t *diffuse_image = nullptr;  // times diffuse, null = none
    const image_t *specular_image = nullptr; // its color times specular, its alpha times glossiness, null = none
};

/**
 * @brief the closest color and share of metal to a color that is scattered and one that is mirrored (the conversion of the
 *        Khronos group): what mirrors about 4 % in white is no metal, what mirrors a lot is one in that color
 * @return the base color, linear
 */
vec3f_t metallic_from_specular(vec3f_t diffuse, vec3f_t specular, float *metallic);

/**
 * @brief metallic_from_specular() for every texel
 * @param base gets the base color as images have it, with the alpha of diffuse_image
 * @param surface gets the roughness and the metallic channel, its red is 255. both are as big as the bigger image, and empty
 *        when there is none
 */
void metallic_from_specular(const specular_glossiness_t &material, image_t *base, image_t *surface);

} // namespace openrast
