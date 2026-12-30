#pragma once

/**
 * @file
 * @brief the render mesh: indexed triangles with normals, colors and texture coordinates
 */

#include "../obj_parser/obj_parser.h"
#include "material.hpp"
#include "texture.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

struct animation_t;

/**
 * @brief what is known about the sides of a triangle, the bits of mesh_t::triangle_sides
 */
enum triangle_side_t : uint8_t {
    SIDE_NO_BACK = 1,     // it can't be seen from the back, its material is one-sided (material_t::one_sided)
    SIDE_NO_FRONT = 2,    // the same, but mesh_build() turned it around, so it is its front that can't be seen
    SIDE_BACK_HIDDEN = 4, // it is part of a closed surface without holes: seen from outside there is a front face before its back
    SIDE_NO_SHADOW = 8,   // more than half of the light gets through, so it doesn't cast a shadow, see mesh_t::blended_triangles
};

/**
 * @brief indexed triangle mesh ready for rendering, built once from an obj_model
 * @note every render vertex is a unique (position, normal, uv, material) combination, so vertices on hard edges,
 *       texture seams and material borders get split. with normal maps also where the texture is mirrored
 * @note triangles are wound counter clockwise seen from their front, the side the vertex normals point to. neighbours stay
 *       wound alike where a normal from the file bends away from a small fold, so back face culling works for any closed model
 */
/**
 * @brief a triangle of a mesh that also speaks for some of the others
 */
struct mesh_sample_t {
    uint32_t triangle;
    float stands_for; // that many triangles, itself included
};

struct mesh_t {
    std::vector<vec3f_t> positions;     // per vertex, model space
    std::vector<vec3f_t> normals;       // per vertex, unit length, model space
    std::vector<vec3f_t> colors;        // per vertex, rgb in [0, 1], vertex color times the material color
    std::vector<uint32_t> indexes;      // 3 per triangle

    // only when a material has a texture of any kind: uv per vertex in image space ((0, 0) top left, (1, 1) bottom right,
    // the texture's sampler says what is beyond), a texture per triangle, textures[0] is plain white for triangles without
    // one. a cutout material's texture has its alpha_cutoff. an image that is used in several ways has a texture for each
    std::vector<vec2f_t> uvs;
    std::vector<uint32_t> triangle_textures;
    std::vector<texture_t> textures;

    // only when a material has a normal map: per vertex the direction in which u grows (x, y, z, unit length and
    // at right angles to the normal, model space) and in w the handedness, +1 or -1: the image's up (where v of
    // the obj file grows) is w * cross(normal, tangent). per triangle the index of its normal map in textures,
    // triangles without one get a flat normal map (see normal_map.hpp)
    std::vector<vec4f_t> tangents;
    std::vector<uint32_t> triangle_normal_maps;

    // for SHADE_PBR: how the materials reflect light, and per triangle which of them it has. triangle_surfaces is empty
    // when there is only one, no surfaces at all are the same as a single surface_t{}. mesh_build() makes at least one,
    // change them as you like
    std::vector<surface_t> surfaces;
    std::vector<uint32_t> triangle_surfaces;

    // only when something can be seen through (material_t::blended), glass or smoke for example: its triangles are the last ones
    // of indexes, this many, and alphas has for every vertex how much of what is behind it it hides, from 0 to 1, times the
    // alpha of the texture. they always take their color from colors, uniform_color doesn't matter. shadows are all or nothing:
    // where it hides at least half it casts one, that is what the alpha_cutoff of its texture says
    size_t blended_triangles = 0;
    std::vector<float> alphas;

    std::vector<vec3f_t> face_normals;  // per triangle, unit length, (0, 0, 0) for degenerate triangles
    std::vector<vec3f_t> face_colors;   // per triangle, average of its corners

    bool uniform_color = true;          // every vertex has the same color, shaders can skip interpolating it
    vec3f_t uniform_rgb = {1.0f, 1.0f, 1.0f};
    // every edge is shared by exactly two triangles running along it in opposite directions, and the front faces of every
    // connected piece point out. light can only reach the inside through a front face then, and so can the view from outside:
    // shadow maps and CULLING_AUTO skip the back faces. when you cut a hole into a mesh, or when a part of it is turned
    // inside out and reaches out of the rest, set it to false and clear triangle_sides
    bool closed = false;
    // per triangle the bits of triangle_side_t, when not all of them are alike: some materials are one-sided, or only some
    // pieces are closed. empty: closed holds for all triangles
    std::vector<uint8_t> triangle_sides;

    // some of the solid triangles, for a quick guess at how many of them lie behind each other in a picture, see mesh_sample()
    std::vector<mesh_sample_t> samples;

    size_t file_normal_corners = 0;     // corners that use a vn from the file
    size_t computed_normal_corners = 0; // corners whose normal got computed from the faces around them
    size_t reoriented_triangles = 0;    // triangles that got flipped to agree with their neighbours

    size_t triangle_count() const { return indexes.size() / 3; }
    size_t solid_triangles() const { return triangle_count() - blended_triangles; }
    size_t vertex_count() const { return positions.size(); }
    bool textured() const { return !textures.empty(); }
    bool normal_mapped() const { return !tangents.empty(); }
    // some of its textures have holes, at least for the light (texture_t::alpha_cutoff)
    bool has_cutouts() const {
        for (const texture_t &t : textures) {
            if (t.alpha_cutoff > 0.0f) return true;
        }
        return false;
    }
    bool has_unlit() const {
        for (const surface_t &s : surfaces) {
            if (s.unlit) return true;
        }
        return false;
    }
};

/**
 * @brief fan triangulates the faces, picks a normal for every corner and merges equal corners into shared vertices
 * @note the textures are built side by side, on threads that end before this returns
 * @param library materials of the model from materials_load(), can be null. textures of all kinds come from its images
 * @param crease_angle radians, corners without a vn from the file average the normals of the faces around them
 *        that are within this angle of their own face, so a cube keeps hard edges and a sphere gets smooth
 * @param animation what gltf_load() found out about how model moves, null or empty when it stands still. the mesh is in the pose at
 *        rest then, renderer_t::pose_mesh() puts it into others
 * @return false when out of memory
 */
bool mesh_build(const obj_model *model, const material_library_t *library, float crease_angle, mesh_t *mesh, animation_t *animation = nullptr);

/**
 * @brief picks mesh->samples. a renderer with one thread looks at them before it draws the mesh: where the triangles lie several layers
 *        deep it is quicker to sort them into tiles first and to shade only what can be seen in the end. the picture is the same
 *        either way, and without samples the triangles just get drawn one after the other
 * @note mesh_build() calls it. call it after making a mesh by hand, it needs positions and indexes
 */
void mesh_sample(mesh_t *mesh);

/**
 * @brief the crease angle of mesh_load_obj(), 60 degrees: a cube keeps its hard edges, a sphere gets smooth
 */
constexpr float MESH_DEFAULT_CREASE_ANGLE = 1.0471976f;

/**
 * @brief loads an obj file with its materials and textures into a render mesh: obj_load(), materials_load() and
 *        mesh_build() with MESH_DEFAULT_CREASE_ANGLE in one call
 * @param warnings when not null, gets what could be worked around: missing or broken texture files, materials that
 *        aren't defined, ... (those parts get white)
 * @param error when not null, gets why it failed
 * @return false when the file can't be read, isn't a valid obj, or memory runs out
 * @note numbers are read with a '.' as the decimal point whatever the locale, see obj_parse_file()
 */
bool mesh_load_obj(const char *path, mesh_t *mesh, std::vector<std::string> *warnings = nullptr, std::string *error = nullptr);

/**
 * @return true when path ends in .gltf or .glb, in any case: mesh_load() reads it as glTF 2.0
 */
bool is_gltf_path(const char *path);

/**
 * @brief mesh_load_obj() for any model file OpenRast reads: glTF 2.0 for paths ending in .gltf or .glb (gltf_load()
 *        in gltf/gltf.hpp), wavefront obj for the others
 * @param warnings when not null, gets what could be worked around or was left out
 * @param error when not null, gets why it failed
 * @param animation when not null, gets what moves in the model, see animation.hpp. empty when nothing does
 */
bool mesh_load(const char *path, mesh_t *mesh, std::vector<std::string> *warnings = nullptr, std::string *error = nullptr,
               animation_t *animation = nullptr);

} // namespace openrast
