#pragma once

/**
 * @file
 * @brief glTF 2.0 models, .gltf with its buffers and images and .glb, in the form mesh_build() takes
 */

#include "../obj_parser/obj_parser.h"
#include "../render/animation.hpp"
#include "../render/material.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief reads a glTF 2.0 file into what mesh_build() takes: the triangles of every mesh in the scene, with the
 *        transforms of their nodes applied, as an obj_model (one position, normal and texture coordinate per glTF
 *        vertex, faces of 3 corners), and its materials as a material library
 * @note what is used: triangles, triangle strips and fans; positions, normals, texture coordinates and vertex
 *       colors; all the factors and textures of the materials: base color, metallic and roughness, normal, occlusion and
 *       emissive, with KHR_texture_transform and KHR_materials_emissive_strength. materials that only have
 *       KHR_materials_pbrSpecularGlossiness are converted, and those with KHR_materials_unlit only have a base color; images
 *       as PNG or JPEG, inside the file or next to it; the instances of EXT_mesh_gpu_instancing; skins, morph targets and
 *       animations. primitives without normals get flat ones, as the glTF specification says
 * @note several images are decoded side by side, on threads that end before this returns
 * @param model gets zeroed and filled, must be freed with obj_free() even on failure
 * @param warnings what was left out, each once and at most about a hundred: points and lines, images that can't be
 *        read, a normal or occlusion map read with other texture coordinates than the texture, lights, ...
 * @param error why it failed: the file can't be read, isn't glTF 2.0, needs an extension OpenRast doesn't support
 *        (Draco or meshopt compression, ...) or has data that doesn't fit
 * @param animation null: the model stands still, bent by its skins and morph targets the way they are when nothing plays. else it
 *        gets everything that moves, and model has the vertices where they are before anything moves them. give both to
 *        mesh_build() then. a file without animations, skins and morph targets leaves it empty, and nothing is different
 * @return false on failure or when memory runs out
 */
bool gltf_load(const char *path, obj_model *model, material_library_t *library, std::vector<std::string> *warnings,
               std::string *error, animation_t *animation = nullptr);

/**
 * @brief how many triangles gltf_load() takes at most, about 2 GB as an obj_model: nodes can place a mesh many times,
 *        so a small file can describe more than memory holds
 */
constexpr size_t GLTF_MAX_TRIANGLES = size_t(1) << 25;

/**
 * @brief gltf_load() of a .gltf or .glb file that is already in memory
 * @param directory where to look for the files it names, relative to the current directory and ending in '/', or
 *        empty for the current directory itself
 * @param max_triangles more triangles than this fail, and three times as many vertices, or more placed primitives
 *        without triangles. at most GLTF_MAX_TRIANGLES, a larger value counts as GLTF_MAX_TRIANGLES
 */
bool gltf_parse(const uint8_t *data, size_t size, const std::string &directory, obj_model *model, material_library_t *library,
                std::vector<std::string> *warnings, std::string *error, size_t max_triangles = GLTF_MAX_TRIANGLES,
                animation_t *animation = nullptr);

} // namespace openrast
