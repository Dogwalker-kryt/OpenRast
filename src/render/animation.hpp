#pragma once

/**
 * @file
 * @brief models that move: their tree of nodes, the skins and morph targets that bend them, and the clips that say how it goes on
 */

#include "../rasterizer/math/mat4.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openrast {

struct mesh_t;

// instead of the number of a node or a skin when there is none
constexpr uint32_t ANIMATION_NONE = UINT32_MAX;

/**
 * @brief where a node is, seen from its parent: what belongs to it gets scaled, then turned, then moved
 */
struct node_transform_t {
    vec3f_t translation = {0.0f, 0.0f, 0.0f};
    vec4f_t rotation = {0.0f, 0.0f, 0.0f, 1.0f}; // a quaternion (x, y, z, w) of any length
    vec3f_t scale = {1.0f, 1.0f, 1.0f};
};

/**
 * @brief a node of the tree a model consists of. what moves it moves everything below it as well
 */
struct animation_node_t {
    std::string name;
    uint32_t parent = ANIMATION_NONE; // parents always come before their children
    node_transform_t rest;            // where the file has it
    // the file has a matrix for it instead of rest. then it stays there, whatever a pose says
    bool has_matrix = false;
    mat4f_t matrix = {{{0}}};
    uint32_t first_weight = 0, weight_count = 0; // where the weights of its morph targets are in pose_t::weights
};

/**
 * @brief bones: every vertex follows some of them, more or less
 */
struct animation_skin_t {
    std::vector<uint32_t> joints;      // the nodes that are its bones
    std::vector<mat4f_t> inverse_bind; // per bone: from where the vertices are to where they are as seen from the unbent bone
};

/**
 * @brief what of a node a channel changes
 */
enum animation_path_t : uint8_t { PATH_TRANSLATION, PATH_ROTATION, PATH_SCALE, PATH_WEIGHTS, PATH_COUNT };

/**
 * @brief how it goes on from one key to the next
 */
enum interpolation_t : uint8_t {
    INTERPOLATION_STEP,   // not at all until the next one
    INTERPOLATION_LINEAR, // straight, turns around the shorter way
    INTERPOLATION_CUBIC,  // along a curve (cubic Hermite spline)
};

/**
 * @brief values that change with time
 */
struct animation_sampler_t {
    interpolation_t interpolation = INTERPOLATION_LINEAR;
    std::vector<float> times;  // of the keys in seconds, they never go down
    std::vector<float> values; // per key 3 numbers, 4 for a turn or one per morph target. cubic: three times as many, how fast it
                               // comes in (in values per second), the value and how fast it goes out
};

struct animation_channel_t {
    uint32_t node = 0;
    uint32_t sampler = 0; // of the clip
    animation_path_t path = PATH_TRANSLATION;
};

/**
 * @brief something the model can do: walk, for example
 */
struct animation_clip_t {
    std::string name;
    float duration = 0.0f; // in seconds, until its last key
    std::vector<animation_sampler_t> samplers;
    std::vector<animation_channel_t> channels;
};

/**
 * @brief a part of the mesh that moves in one way: with a node, or with the bones of a skin
 */
struct animation_part_t {
    uint32_t node = 0;              // has the weights of its morph targets, and moves it when there is no skin
    uint32_t skin = ANIMATION_NONE;
    mat4f_t offset = {{{0}}};       // from the part to the node
    bool flat = false;              // the file has no normals for it: they are those of its triangles, bent or not
    uint32_t first_vertex = 0, vertex_count = 0;
    uint32_t first_triangle = 0, triangle_count = 0;
    uint32_t influences = 0;        // how many bones a vertex follows
    size_t first_influence = 0;     // of its first vertex, in animation_t::joints and joint_weights
    uint32_t first_target = 0, target_count = 0; // in animation_t::targets
    // one of its triangles, and what its second corner is as long as no transform mirrors the part. mirrored triangles are wound the
    // other way round. ANIMATION_NONE when it doesn't matter
    uint32_t witness = ANIMATION_NONE, witness_corner = 0;

    bool bends() const { return influences > 0 || target_count > 0; }
};

/**
 * @brief how far a morph target moves a vertex and its normal at full weight
 */
struct morph_delta_t {
    uint32_t vertex = 0; // counted from the first of its part
    vec3f_t position = {0.0f, 0.0f, 0.0f};
    vec3f_t normal = {0.0f, 0.0f, 0.0f};
};

struct morph_target_t {
    size_t first = 0, count = 0; // in animation_t::deltas, sorted by vertex
};

/**
 * @brief where all the nodes of a model are at one moment. fill it with animation_rest() and animation_sample(), change what you like
 *        and give it to renderer_t::pose_mesh()
 */
struct pose_t {
    std::vector<node_transform_t> nodes; // as many as animation_t::nodes
    std::vector<float> weights;          // how much of each morph target, animation_node_t::first_weight says whose they are
};

/**
 * @brief everything that moves in a model, mesh_load() reads it from glTF files. it belongs to the mesh it came with
 */
struct animation_t {
    std::vector<animation_node_t> nodes;
    std::vector<animation_skin_t> skins;
    std::vector<animation_clip_t> clips;
    std::vector<float> weights; // of the morph targets, as the file has them

    // how the mesh hangs on all that. mesh_build() puts it together, the mesh itself is always in one pose
    std::vector<animation_part_t> parts;     // sorted by their first vertices, and by their first triangles
    std::vector<vec3f_t> positions;          // of all vertices, each in the space of its part, unbent
    std::vector<vec3f_t> normals;
    std::vector<vec4f_t> tangents;
    std::vector<vec3f_t> face_normals;
    std::vector<uint16_t> joints;            // numbers in animation_skin_t::joints
    std::vector<float> joint_weights;        // those of a vertex add up to 1
    std::vector<morph_target_t> targets;
    std::vector<morph_delta_t> deltas;

    /**
     * @brief nothing can move, the mesh always stays as it is
     */
    bool empty() const { return parts.empty(); }

    /**
     * @return the number of the first node with this name, ANIMATION_NONE when there is none
     */
    uint32_t find_node(const std::string &name) const;

    /**
     * @return the number of the first clip with this name, clips.size() when there is none
     */
    size_t find_clip(const std::string &name) const;
};

/**
 * @brief the pose the file has the model in when nothing plays
 */
pose_t animation_rest(const animation_t &animation);

/**
 * @brief moves the nodes a clip moves to where they are at some moment, and leaves the others alone
 * @param seconds from the start of the clip. before its first key the model stays as in the first one, after the last as in that. to
 *        play it in a loop pass std::fmod(seconds, duration)
 */
void animation_sample(const animation_t &animation, size_t clip, float seconds, pose_t *pose);

/**
 * @brief a pose between two: from walking to running, for example
 * @param pose gets closer to other
 * @param share 0 leaves it as it is, 1 makes it the same as other
 */
void pose_mix(pose_t *pose, const pose_t &other, float share);

/**
 * @brief the clips that can play at the same time, because none moves what another one moves: the first, and all that go with it
 */
std::vector<size_t> animation_together(const animation_t &animation);

/**
 * @brief puts a mesh into a pose, on one thread. renderer_t::pose_mesh() does the same on all of its threads
 * @param mesh the one that was built with animation. its positions, normals, tangents and face normals change, and the order of the
 *        corners of what gets mirrored
 */
void mesh_pose(const animation_t &animation, const pose_t &pose, mesh_t *mesh);

} // namespace openrast
