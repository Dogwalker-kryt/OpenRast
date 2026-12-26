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

/**
 * @brief what a texture shows past its edges, where a coordinate is less than 0 or more than 1
 */
enum texture_wrap_t : uint8_t {
    WRAP_REPEAT, // the texture again and again
    WRAP_CLAMP,  // the texels at the edge
    WRAP_MIRROR, // the texture again and again, every other time as its mirror image
    WRAP_COUNT
};

/**
 * @brief how a texture wants to be looked up, whatever the filter is. a glTF file says it for every texture, in MTL files it
 *        is -clamp
 */
struct texture_sampler_t {
    texture_wrap_t wrap_u = WRAP_REPEAT;
    texture_wrap_t wrap_v = WRAP_REPEAT;
    // up close its texels are squares with sharp edges, for pixel art. otherwise they blend into each other (unless the
    // filter is FILTER_NEAREST, which makes squares of all of them)
    bool blocky = false;

    bool operator==(const texture_sampler_t &other) const { return wrap_u == other.wrap_u && wrap_v == other.wrap_v && blocky == other.blocky; }
    bool operator!=(const texture_sampler_t &other) const { return !(*this == other); }

    /**
     * @return whether it is like most of them: it repeats, and its texels blend
     */
    bool is_plain() const { return wrap_u == WRAP_REPEAT && wrap_v == WRAP_REPEAT && !blocky; }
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
    // it belongs to something see-through (material_t::blended), and its alpha says how much of what is behind that it hides
    bool see_through = false;
    texture_sampler_t sampler;
};

/**
 * @brief moves a coordinate into the texture as its wrap mode says
 * @return from 0 to 1, 0 for what isn't a finite number
 */
float texture_coordinate(float u, texture_wrap_t wrap);

/**
 * @brief copies the image and builds the mip levels with a 2 x 2 box filter
 * @note odd sizes round down, a texel of such a level averages the area of the bigger level it covers (up to
 *       3 x 3 texels, weighted by how much of each), so no row or column is left out
 */
texture_t texture_build(const image_t &image);

/**
 * @brief for a texture whose alpha counts, one with an alpha_cutoff or see_through: a texel that can't be seen has a color
 *        too, often black or white, and it would show as a fringe around the ones that can. in the smaller mip levels a
 *        color now counts as much as its alpha says, and on every level texels with an alpha of 0 get the color of
 *        what is next to them, because the filters mix it into their neighbours
 * @note mesh_build() does this for the textures of cutout and see-through materials. nothing changes in other textures and
 *       in solid ones, and no alpha changes. call it before texture_keep_coverage(), which does that
 */
void texture_keep_colors(texture_t *texture);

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
