#pragma once

/**
 * @file
 * @brief the ARGB color type, named colors and small color helpers
 * @note C++ gets the named colors and COLOR() as constants in namespace openrast, so they can't clash with other
 *       code. C, which has no namespaces, gets them as macros
 */

#include <stdint.h>

typedef uint32_t color_t;
typedef color_t argb_t;

#ifdef __cplusplus

namespace openrast {

// named colors, 0xAARRGGBB
inline constexpr color_t WHITE = 0xFFFFFFFF;
inline constexpr color_t BLACK = 0xFF000000;
inline constexpr color_t RED = 0xFFFF0000;
inline constexpr color_t GREEN = 0xFF00FF00;
inline constexpr color_t BLUE = 0xFF0000FF;
inline constexpr color_t YELLOW = 0xFFFFFF00;
inline constexpr color_t CYAN = 0xFF00FFFF;
inline constexpr color_t MAGENTA = 0xFFFF00FF;
inline constexpr color_t ORANGE = 0xFFFFA500;
inline constexpr color_t PURPLE = 0xFF800080;
inline constexpr color_t LIGHT_GRAY = 0xFFD3D3D3;
inline constexpr color_t DARK_GRAY = 0xFFA9A9A9;
inline constexpr color_t TRANSPARENT = 0x00000000;

/**
 * @brief an opaque color from r, g and b, each from 0 to 255
 */
constexpr color_t COLOR(const uint32_t r, const uint32_t g, const uint32_t b) {
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

} // namespace openrast

#else

#define WHITE 0xFFFFFFFF
#define BLACK 0xFF000000
#define RED 0xFFFF0000
#define GREEN 0xFF00FF00
#define BLUE 0xFF0000FF
#define YELLOW 0xFFFFFF00
#define CYAN 0xFF00FFFF
#define MAGENTA 0xFFFF00FF
#define ORANGE 0xFFFFA500
#define PURPLE 0xFF800080
#define LIGHT_GRAY 0xFFD3D3D3
#define DARK_GRAY 0xFFA9A9A9
#define TRANSPARENT 0x00000000

#define COLOR(r, g, b) (0xFF000000 | ((r) << 16) | ((g) << 8) | (b))

#endif

/**
 * @brief multiplies r, g and b by intensity (clamped to [0, 1], nan counts as 0), alpha stays the same
 */
static inline color_t color_scale(const color_t color, float intensity) {
    // written so that nan fails the first test: converting nan to an integer is undefined
    intensity = intensity > 0.0f ? (intensity < 1.0f ? intensity : 1.0f) : 0.0f;

    const uint32_t r = (uint32_t)((float)((color >> 16) & 0xFF) * intensity + 0.5f);
    const uint32_t g = (uint32_t)((float)((color >> 8) & 0xFF) * intensity + 0.5f);
    const uint32_t b = (uint32_t)((float)(color & 0xFF) * intensity + 0.5f);

    return (color & 0xFF000000) | (r << 16) | (g << 8) | b;
}
