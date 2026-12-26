#pragma once

/**
 * @file
 * @brief pictures with alpha: whatever page they are put on can be seen where nothing is in front of it
 */

#include <cstddef>
#include <cstdint>

namespace openrast {

/**
 * @brief the same thing drawn several times, for picture_with_alpha(). packed ARGB, their A doesn't count
 */
struct alpha_pictures_t {
    const uint32_t *on_black = nullptr; // all of it in front of black, without glow
    const uint32_t *on_white = nullptr; // the same in front of white
    // not every scene has these, null = nothing
    const uint32_t *shadows = nullptr;  // only the shadows on the ground, in front of white: see renderer_t::render_plain_background()
    const uint32_t *glowing = nullptr;  // on_black after renderer_t::render_glow()
};

/**
 * @brief makes one picture with alpha out of them, for example to save it with IMAGE_WITH_ALPHA
 * @param count of the pixels in each of them
 * @param out packed ARGB, the colors aren't multiplied with the alpha. it can be one of the pictures
 * @note this works for everything that can be drawn: smooth edges, glass and smoke. the shadows look exactly like in the picture
 *       with them on a white page, and the glow like in that one on a black page. alpha can only be the same for all channels, so
 *       for glass with a color it is what fits both pages best
 */
void picture_with_alpha(const alpha_pictures_t &pictures, size_t count, uint32_t *out);

} // namespace openrast
