/**
 * @file
 * @brief finds out how see-through every pixel of a picture is, by comparing it in front of black and in front of white
 */

#include "alpha.hpp"
#include <algorithm>

namespace openrast {

namespace {

struct channels_t {
    float v[3]; // red, green, blue, from 0 to 255
};

channels_t channels_of(const uint32_t pixel) {
    return {{static_cast<float>((pixel >> 16) & 0xFF), static_cast<float>((pixel >> 8) & 0xFF), static_cast<float>(pixel & 0xFF)}};
}

} // namespace

void picture_with_alpha(const alpha_pictures_t &pictures, const size_t count, uint32_t *out) {
    for (size_t i = 0; i < count; ++i) {
        const channels_t black = channels_of(pictures.on_black[i]), white = channels_of(pictures.on_white[i]);
        // a page as bright as p, from 0 to 1, looks like color + p * through with this pixel in front of it. where one channel gets
        // more light through than another, these are as close as possible to both pictures together
        float through = 0.0f;
        for (int c = 0; c < 3; ++c) through += (white.v[c] - black.v[c]) * (1.0f / 3.0f);
        through = std::clamp(through, 0.0f, 255.0f);
        channels_t color;
        for (int c = 0; c < 3; ++c) color.v[c] = 0.5f * (black.v[c] + white.v[c] - through);

        if (pictures.shadows) {
            // a white page has to look exactly like this, so the darkest channel is the shadow and the others are light on it
            const channels_t ground = channels_of(pictures.shadows[i]);
            const float darkest = std::min({ground.v[0], ground.v[1], ground.v[2]}), share = through * (1.0f / 255.0f);
            for (int c = 0; c < 3; ++c) color.v[c] += (ground.v[c] - darkest) * share;
            through = darkest * share;
        }
        if (pictures.glowing) {
            // a black page has to look like it did without the glow, and the glow on top of that. no color can be brighter than the alpha
            const channels_t glowing = channels_of(pictures.glowing[i]);
            float most = 0.0f, brightest = 0.0f;
            for (int c = 0; c < 3; ++c) {
                const float more = glowing.v[c] - black.v[c];
                color.v[c] = std::clamp(color.v[c], 0.0f, 255.0f - through) + more;
                most = std::max(most, more);
                brightest = std::max(brightest, color.v[c]);
            }
            through = std::max(std::min(through * (1.0f - most * (1.0f / 255.0f)), 255.0f - brightest), 0.0f);
        }

        const uint32_t alpha = static_cast<uint32_t>(255.0f - through + 0.5f);
        if (alpha == 0) {
            out[i] = 0;
            continue;
        }
        const float whole = 255.0f / static_cast<float>(alpha);
        const auto channel = [&](const int c) { return static_cast<uint32_t>(std::clamp(color.v[c] * whole, 0.0f, 255.0f) + 0.5f); };
        out[i] = (alpha << 24) | (channel(0) << 16) | (channel(1) << 8) | channel(2);
    }
}

} // namespace openrast
