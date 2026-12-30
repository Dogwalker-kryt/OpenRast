#pragma once

/**
 * @file
 * @brief what moves in a glTF file: skins, morph targets and animations
 * @note only for the loader itself, gltf.hpp is for everyone else. whatever is wrong with these parts of a file, it only costs the
 *       movement: a warning says so, and the model still shows
 */

#include "../render/animation.hpp"
#include "gltf_reader.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief how the vertices of a primitive hang on the bones of a skin
 */
struct gltf_influences_t {
    uint32_t each = 0;           // bones per vertex, 1, 2, 3, 4 or 8. 0: there is no skin
    std::vector<uint16_t> joints; // numbers in the joints of the skin
    std::vector<float> weights;   // how much a vertex follows them, together 1
};

/**
 * @brief how far a morph target moves the vertices of a primitive, 3 numbers per vertex. empty where it changes nothing
 */
struct gltf_target_t {
    std::vector<float> positions, normals;
};

/**
 * @brief reads a skin
 * @param numbers per node of the file its number in animation_t::nodes
 * @return false when there is something wrong with it, reader.error says what
 */
bool gltf_read_skin(gltf_reader_t &reader, size_t index, const std::vector<uint32_t> &numbers, animation_skin_t *skin);

/**
 * @brief reads JOINTS_n and WEIGHTS_n of a primitive
 * @param count of its vertices
 * @param bones how many the skin has
 * @return false when there is something wrong with them. influences->each is 0 when there are none
 */
bool gltf_read_influences(gltf_reader_t &reader, const json_t &attributes, size_t count, size_t bones, const std::string &name, gltf_influences_t *influences);

/**
 * @brief reads one of the morph targets of a primitive
 */
bool gltf_read_target(gltf_reader_t &reader, const json_t &target, size_t count, const std::string &name, gltf_target_t *read);

/**
 * @return how many morph targets the primitives of a mesh have
 */
size_t gltf_target_count(const json_t &mesh);

/**
 * @brief the weights of the morph targets of a node when nothing plays: its own, or those of its mesh
 * @param count of the targets
 */
std::vector<float> gltf_target_weights(const json_t &node, const json_t &mesh, size_t count);

/**
 * @brief reads the animations into animation->clips. its nodes have to be there
 * @param numbers per node of the file its number in animation->nodes, ANIMATION_NONE for those that aren't there
 */
void gltf_read_clips(gltf_reader_t &reader, const std::vector<uint32_t> &numbers, animation_t *animation);

} // namespace openrast
