/**
 * @file
 * @brief the first step of drawing a tile in two: which triangle can be seen where. it doesn't depend on the colors, so it is
 *        compiled only once, here
 */

#include "renderer_detail.hpp"

namespace openrast::render_detail {

namespace {

/**
 * @brief says which triangle can be seen at every pixel instead of drawing it
 */
struct owner_shader_t {
    static constexpr bool WINS_TIES = true;
    static constexpr bool COLLECT = true;

    tile_owners_t *owners;
    seen_marks_t *marks;
    int32_t left, top; // the first pixel of the tile
    __m256i number;    // of the triangle, among those of the tile

    // triangles come in any order, but where two are equally far away the first one of the mesh wins, as if they came in order.
    // nobody has a negative number: what was there before the mesh wins too
    __always_inline __m256i wins_tie(const int32_t x, const int32_t y, const int s) const { return _mm256_cmpgt_epi32(owners->load(x, y, s), number); }

    template <int S>
    __always_inline bool collect(const __m256 *, const __m256 *, const __m256 *, __m256, const int32_t x, const int32_t y, const __m256i any, const __m256i *pass) const {
        for (int s = 0; s < S; ++s) owners->store(x, y, s, pass[s], number);
        marks->add(x - left, y - top, static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(any))));
        return true;
    }

    // never asked for, collect() takes all pixels
    __always_inline __m256i shade(const __m256 *, const __m256 * = nullptr, const __m256 * = nullptr) const { return _mm256_setzero_si256(); }
};

/**
 * @brief the same for a triangle with holes in its texture
 */
struct owner_cutout_shader_t : owner_shader_t {
    static constexpr bool CUTOUT = true;
    static constexpr int DERIVATIVE_FIRST = 0;
    static constexpr int DERIVATIVES = 2;

    const texture_t *texture;
    bool cutout;
    __m256 cutoff;
    texture_filter_t filter;

    __always_inline __m256i cover(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover(*texture, var[0], var[1], ddx, ddy, filter, cutoff);
    }
    __always_inline cover_slope8_t cover_slope(const __m256 *var, const __m256 *ddx, const __m256 *ddy) const {
        return alpha_cover_slope(*texture, var[0], var[1], ddx, ddy, filter, cutoff);
    }
};

/**
 * @brief goes through the triangles of a tile, roughly from near to far, without those that are hidden behind what is there by then
 * @param triangles gets all of them in mesh order
 * @param draw called as draw(n, chunk, entry, corners, bounds), n is the number of the triangle among those of the tile in mesh order
 *        and bounds are the pixels it can cover. returns where it was drawn to
 */
template <typename Draw>
void draw_from_near_to_far(const frame_t &frame, const tile_view_t &view, tile_triangle_t *triangles, const Draw &draw) {
    const std::vector<bin_chunk_t> &chunks = *view.chunks;
    const vec4f_t *screen = frame.scratch->screen.data();
    const auto corners_of = [&](const bin_chunk_t &chunk, const uint32_t entry, const vec4f_t **corners) {
        if (entry & CLIPPED_BIT) {
            const clipped_triangle_t &clipped = chunk.clipped[entry & ~CLIPPED_BIT];
            for (int k = 0; k < 3; ++k) corners[k] = &clipped.screen[k];
        } else {
            const uint32_t *corner = &frame.indexes[static_cast<size_t>(entry) * 3];
            for (int k = 0; k < 3; ++k) corners[k] = &screen[corner[k]];
        }
    };

    float low = INFINITY, high = -INFINITY;
    uint32_t count = 0;
    for (size_t c = 0; c < view.chunk_count; ++c) {
        for (const uint32_t entry : chunks[c].tiles[view.tile].entries) {
            const vec4f_t *s[3];
            corners_of(chunks[c], entry, s);
            const float nearest = std::min(std::min(s[0]->z, s[1]->z), s[2]->z) - openrast::simd::DEPTH_ERROR;
            low = std::min(low, nearest);
            high = std::max(high, nearest);
            triangles[count++] = {nearest, entry, static_cast<uint32_t>(c), 0};
        }
    }

    tile_depth_t depth(frame.target, frame.samples, view.rect, view.cleared);
    depth_order_t order(triangles, count, low, high);
    int hidden = 0;
    float nearest;
    for (uint32_t n = order.next_range(&nearest); n != depth_order_t::NONE; n = order.next_range(&nearest)) {
        // several hidden ones in a row: maybe the tile is full, and all that are left are behind that
        if (hidden >= 8) {
            if (depth.farthest() < nearest) return;
            hidden = 0;
        }
        for (; n != depth_order_t::NONE; n = triangles[n].next) {
            const tile_triangle_t &triangle = triangles[n];
            const bin_chunk_t &chunk = chunks[triangle.chunk];
            const vec4f_t *s[3];
            corners_of(chunk, triangle.entry, s);
            pixel_rect_t bounds;
            if (!openrast::simd::triangle_pixel_bounds(s[0]->x, s[0]->y, s[1]->x, s[1]->y, s[2]->x, s[2]->y, view.rect, &bounds, frame.sample_reach)) continue;
            if (depth.hides(bounds, triangle.nearest)) {
                ++hidden;
                continue;
            }
            const seen_pixels_t drawn = draw(n, chunk, triangle.entry, s, bounds);
            if (drawn.min_x > drawn.max_x) continue;
            depth.change(drawn);
            hidden = 0;
        }
    }
}

} // namespace

void find_visible(const frame_t &frame, const tile_view_t &view, const int uv, const texture_filter_t filter, tile_scratch_t *scratch) {
    if (scratch->triangles.size() < view.count) scratch->triangles.resize(view.count);
    scratch->seen.assign(view.count, NOT_SEEN);
    seen_pixels_t *seen = scratch->seen.data();
    tile_owners_t &owners = scratch->owners;
    const pixel_rect_t &rect = view.rect;
    owners.reset(rect, frame.samples);

    const mesh_t &mesh = *frame.mesh;
    draw_from_near_to_far(frame, view, scratch->triangles.data(),
                          [&](const uint32_t n, const bin_chunk_t &chunk, const uint32_t entry, const vec4f_t *const *s, const pixel_rect_t &bounds) {
        const double area = openrast::simd::triangle_area_exact(s[0]->x, s[0]->y, s[1]->x, s[1]->y, s[2]->x, s[2]->y);
        seen_marks_t marks;
        const owner_shader_t shader = {&owners, &marks, rect.min_x, rect.min_y, _mm256_set1_epi32(static_cast<int>(n))};
        const clipped_triangle_t *clipped = entry & CLIPPED_BIT ? &chunk.clipped[entry & ~CLIPPED_BIT] : nullptr;
        const texture_t *texture = frame.cutouts ? &mesh.textures[mesh.triangle_textures[clipped ? clipped->triangle : entry]] : nullptr;
        if (texture && texture->alpha_cutoff > 0.0f) {
            const auto load = [&](const int k, float *out) {
                if (clipped) {
                    std::copy_n(clipped->var[k] + uv, 2, out);
                } else {
                    const vec2f_t at = mesh.uvs[frame.indexes[static_cast<size_t>(entry) * 3 + static_cast<size_t>(k)]];
                    out[0] = at.x;
                    out[1] = at.y;
                }
            };
            const owner_cutout_shader_t cutout = {shader, texture, true, _mm256_set1_ps(texture->alpha_cutoff * 255.0f), filter};
            fill_triangle<2>(frame, rect, bounds, area, *s[0], *s[1], *s[2], load, cutout);
        } else {
            fill_triangle<0>(frame, rect, bounds, area, *s[0], *s[1], *s[2], [](int, float *) {}, shader);
        }
        return seen[n] = marks.pixels();
    });
}

} // namespace openrast::render_detail
