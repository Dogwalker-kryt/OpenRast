/**
 * @file
 * @brief the draws of see-through triangles with all kinds of shading but SHADE_PBR, compiled on their own so they build in parallel
 */

#include "blended.hpp"

namespace openrast::render_detail {

namespace {

template <bool Shadow>
void draw_lit(const blended_draw_t &d) {
    const frame_t &frame = *d.frame;
    const __m256 none = _mm256_setzero_ps(); // the vertices always have their colors
    if (d.shade == SHADE_FLAT) {
        if (frame.mesh->textured()) {
            draw_layers(d, textured_flat_policy_t<true, Shadow>{d.filter, none, none, none});
        } else {
            draw_layers(d, flat_policy_t<Shadow>{});
        }
    } else if (frame.tangents) {
        draw_layers(d, textured_smooth_policy_t<true, Shadow, true>{d.filter, none, none, none, d.light8});
    } else if (frame.mesh->textured()) {
        draw_layers(d, textured_smooth_policy_t<true, Shadow>{d.filter, none, none, none, d.light8});
    } else {
        with_smooth_policy<true, Shadow>(frame, *d.light8, [&](const auto &policy) { draw_layers(d, policy); });
    }
}

} // namespace

void draw_blended(const blended_draw_t &d) {
    if (d.shade == SHADE_FLAT || d.shade == SHADE_SMOOTH) {
        d.frame->shadows ? draw_lit<true>(d) : draw_lit<false>(d);
    } else if (d.frame->mesh->textured()) {
        draw_layers(d, normals_cutout_policy_t{d.filter});
    } else {
        draw_layers(d, normals_policy_t{});
    }
}

} // namespace openrast::render_detail
