#pragma once

/**
 * @file
 * @brief how a mesh gets into a pose, piece by piece, so several threads can do it
 */

#include "../rasterizer/math/mat4d.hpp"
#include "animation.hpp"
#include "mesh.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace openrast {

/**
 * @brief a transform as its four columns, each x, y, z and an unused number
 */
struct alignas(32) columns_t {
    float m[4][4];
};

/**
 * @brief a mesh on its way into a pose: the constructor finds out where everything goes, vertices() and triangles() take it there. both
 *        can run on many threads at once, but no triangle before the last vertex
 */
class posing_t {
public:
    static constexpr size_t CHUNK = 1024; // vertices or triangles for one call

    posing_t(const animation_t &animation, const pose_t &pose, mesh_t *mesh);

    size_t vertex_chunks() const { return (vertex_count_ + CHUNK - 1) / CHUNK; }
    size_t triangle_chunks() const { return (triangle_count_ + CHUNK - 1) / CHUNK; }
    void vertices(size_t chunk) const;
    void triangles(size_t chunk) const;

private:
    struct placed_part_t {
        columns_t matrix;          // of parts without a skin: from the part to the model
        columns_t normal_matrix;   // for their normals, which end up on the right side also when it mirrors
        const columns_t *bones = nullptr;
        bool mirrored = false;
    };

    void bend(const animation_part_t &part, size_t first, size_t count, vec3f_t *positions, vec3f_t *normals) const;

    const animation_t &animation_;
    mesh_t &mesh_;
    const std::vector<float> &weights_;
    size_t vertex_count_ = 0, triangle_count_ = 0; // 0 when the mesh isn't the one of the animation
    std::vector<columns_t> bones_;                 // of all skins
    std::vector<placed_part_t> placed_;            // per part
};

/**
 * @brief ties the parts of an animation, as gltf_load() leaves them, to the mesh that was built from the same model, and puts the
 *        mesh into its pose at rest
 * @param sources per vertex of the mesh the vertex of the model it comes from
 */
void animation_bind(animation_t *animation, mesh_t *mesh, const std::vector<uint32_t> &sources);

} // namespace openrast
