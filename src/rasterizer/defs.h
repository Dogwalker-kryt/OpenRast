#pragma once

/**
 * @file
 * @brief default framebuffer size (WIDTH x HEIGHT) and FB, a compile time sized framebuffer of that size
 */

#include "Framebuffer/Framebuffer.hpp"

#define WIDTH 1000
#define HEIGHT 500

using FB = openrast::Framebuffer<WIDTH, HEIGHT>;

// template<uint64_t width, uint64_t height>
// using FB2 = openrast::Framebuffer<width, height>;