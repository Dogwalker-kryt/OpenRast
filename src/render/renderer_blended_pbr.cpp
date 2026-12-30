/**
 * @file
 * @brief the draws of see-through triangles with SHADE_PBR, compiled on their own so they build in parallel
 */

#include "blended.hpp"

namespace openrast::render_detail {

namespace {

template <bool Textured, bool NormalMap>
void draw_mesh(const blended_draw_t &d) {
    const mesh_t &mesh = *d.frame->mesh;
    const pbr_surface_t *surfaces = d.state->surfaces.data();
    // with a single surface there is nothing to choose from
    const uint32_t *triangle_surfaces = mesh.surfaces.size() > 1 && !mesh.triangle_surfaces.empty() ? mesh.triangle_surfaces.data() : nullptr;
    if (d.frame->shadows) {
        draw_layers(d, pbr_policy_t<Textured, NormalMap, true, true>{d.pbr, surfaces, triangle_surfaces});
    } else {
        draw_layers(d, pbr_policy_t<Textured, NormalMap, true, false>{d.pbr, surfaces, triangle_surfaces});
    }
}

} // namespace

void draw_blended_pbr(const blended_draw_t &d) {
    if (d.frame->tangents) {
        draw_mesh<true, true>(d);
    } else if (d.frame->mesh->textured()) {
        draw_mesh<true, false>(d);
    } else {
        draw_mesh<false, false>(d);
    }
}

} // namespace openrast::render_detail
