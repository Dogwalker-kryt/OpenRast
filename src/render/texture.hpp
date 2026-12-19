#pragma once

/**
 * @file
 * @brief textures with all their mip levels in one array, laid out for the avx2 samplers
 */

#include "../image/image.hpp"
#include <cstdint>
#include <vector>

namespace openrast {

enum texture_filter_t : uint8_t {
    FILTER_NEAREST,   // the closest texel of the full size image, blocky up close and noisy far away
    FILTER_BILINEAR,  // 4 texels of the full size image blended, smooth up close, still noisy far away
    FILTER_TRILINEAR, // bilinear in the two mip levels that fit the pixel size, blended
    FILTER_ANISOTROPIC, // up to TEXTURE_MAX_ANISOTROPY trilinear samples along the pixel's footprint, sharp at
                        // grazing angles where trilinear blurs
    FILTER_COUNT
};

// the most trilinear samples anisotropic filtering takes for one pixel
constexpr int TEXTURE_MAX_ANISOTROPY = 16;

// a 16384 px wide image has 15 levels
constexpr int TEXTURE_MAX_LEVELS = 16;

/**
 * @brief an image and its mip chain, every level half as big as the one before down to 1 x 1
 * @note texels are packed ARGB, all levels in one array, level 0 first
 */
struct texture_t {
    uint32_t width = 0;
    uint32_t height = 0;
    int levels = 0;
    std::vector<uint32_t> texels;

    // per level, laid out for the sampler: two 8 lane registers hold all 16 levels
    alignas(32) int32_t level_offset[TEXTURE_MAX_LEVELS] = {};
    alignas(32) int32_t level_width[TEXTURE_MAX_LEVELS] = {};
    alignas(32) int32_t level_height[TEXTURE_MAX_LEVELS] = {};

    // a cutout texture: where its alpha, filtered like the color, is less than this (from 0 to 1) the surface is
    // left out, as if it had a hole there. 0 for a texture whose alpha doesn't matter. set it before
    // texture_keep_coverage()
    float alpha_cutoff = 0.0f;
};

/**
 * @brief copies the image and builds the mip levels with a 2 x 2 box filter
 * @note odd sizes round down, a texel of such a level averages the area of the bigger level it covers (up to
 *       3 x 3 texels, weighted by how much of each), so no row or column is left out
 */
texture_t texture_build(const image_t &image);

/**
 * @brief for a cutout texture: scales the alpha of each smaller mip level so that about as much of it is solid
 *        (alpha at or above alpha_cutoff) as of level 0. averaging alone thins the alpha out, so thin leaves and
 *        fences would fade away in the distance, where the samplers take the smaller levels
 * @note mesh_build() does this for the textures of cutout materials. nothing changes without an alpha_cutoff, and
 *       level 0 and the colors never change
 */
void texture_keep_coverage(texture_t *texture);

/**
 * @brief 1 x 1 white, for triangles without a texture in a textured mesh
 */
texture_t texture_white();

/**
 * @brief 1 x 1 flat normal map (128, 128, 255), for triangles without a normal map in a mesh with normal maps:
 *        it leaves their normals exactly as they are
 */
texture_t texture_flat_normal();

} // namespace openrast
