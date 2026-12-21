/**
 * @file
 * @brief the draws with SHADE_PBR, compiled on their own so they build in parallel with renderer.cpp
 */

#include "renderer_detail.hpp"

namespace openrast::render_detail {

namespace {

template <bool Textured, bool NormalMap, bool VertexColor>
void draw_mesh(const pbr_draw_t &d) {
    const mesh_t &mesh = *d.frame->mesh;
    const pbr_surface_t *surfaces = d.state->surfaces.data();
    // with a single surface there is nothing to choose from
    const uint32_t *triangle_surfaces = mesh.surfaces.size() > 1 && !mesh.triangle_surfaces.empty() ? mesh.triangle_surfaces.data() : nullptr;
    const auto draw = [&](const auto &policy) { d.state->draw(*d.frame, policy, *d.grid, d.tiled, d.clear_color, d.samples); };
    if (d.frame->shadows) {
        draw(pbr_policy_t<Textured, NormalMap, VertexColor, true>{d.pbr, surfaces, triangle_surfaces});
    } else {
        draw(pbr_policy_t<Textured, NormalMap, VertexColor, false>{d.pbr, surfaces, triangle_surfaces});
    }
}

} // namespace

void draw_pbr(const pbr_draw_t &d) {
    const mesh_t &mesh = *d.frame->mesh;
    if (d.frame->tangents) {
        mesh.uniform_color ? draw_mesh<true, true, false>(d) : draw_mesh<true, true, true>(d);
    } else if (mesh.textured()) {
        mesh.uniform_color ? draw_mesh<true, false, false>(d) : draw_mesh<true, false, true>(d);
    } else {
        mesh.uniform_color ? draw_mesh<false, false, false>(d) : draw_mesh<false, false, true>(d);
    }
}

} // namespace openrast::render_detail
