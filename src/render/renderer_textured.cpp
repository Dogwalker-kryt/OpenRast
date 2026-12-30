/**
 * @file
 * @brief the draws of textured meshes without shadows, compiled on their own so they build in parallel with renderer.cpp
 */

#include "renderer_detail.hpp"

namespace openrast::render_detail {

template void draw_textured<false>(const textured_draw_t &d);

} // namespace openrast::render_detail
