/**
 * @file
 * @brief the draws of textured meshes with shadows, compiled on their own so they build in parallel with renderer.cpp
 */

#include "renderer_detail.hpp"

namespace openrast::render_detail {

template void draw_textured<true>(const textured_draw_t &d);

} // namespace openrast::render_detail
