#pragma once

/**
 * @file
 * @brief bump and normal maps of materials, turned into the tangent space normal maps the shaders read
 * @note a normal map as the shaders read it: red, green and blue hold x, y and z of the normal as
 *       (value - 128) / 127, so 128 is exactly 0 and 255 exactly 1. x points to the right in the image, y up
 *       (the convention of OpenGL and Blender, most OBJ files use it), z out of the surface. a texel of
 *       (128, 128, 255) leaves the surface normal as it is
 */

#include "../image/image.hpp"

namespace openrast {

/**
 * @brief the depth of a bump map: how many texels its white parts lie above the black ones, per 1024 texels of
 *        image size (the square root of width * height), times -bm. a 1024 x 1024 bump map gets 16 texels
 */
constexpr float BUMP_DEPTH_PER_1024_TEXELS = 16.0f;

/**
 * @return true when red, green and blue are within 2 of each other in every pixel: the image is a bump map that
 *         holds heights, not normals (a JPEG of a gray image can be off by 1 or 2)
 */
bool image_is_gray(const image_t &image);

/**
 * @brief the normal map of a bump map, white is high and black is low
 * @param multiplier -bm of the mtl statement, scales the depth (see BUMP_DEPTH_PER_1024_TEXELS)
 * @param repeats the slopes come from the neighbours on both sides. past the edges of a texture that repeats these are the
 *        texels at the other edge, otherwise the ones at the edge again
 */
image_t normal_map_from_heights(const image_t &heights, float multiplier, bool repeats = true);

/**
 * @brief a normal map file in the form the shaders read
 * @note the file is read the same way, (value - 128) / 127: most tools write a flat normal as (128, 128, 255),
 *       which stays exactly flat. a normal map that writes it as (127, 127, 255) leans by less than half a degree
 * @param multiplier -bm of the mtl statement: x and y get multiplied by it before the normal is made unit length
 *        again, so below 1 the bumps get flatter and above 1 steeper
 */
image_t normal_map_from_normals(const image_t &normals, float multiplier);

} // namespace openrast
