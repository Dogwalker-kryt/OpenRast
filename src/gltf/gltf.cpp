/**
 * @file
 * @brief gltf_load(): the GLB container, the node tree, primitives and materials of glTF 2.0
 * @note every index, offset and count in the file is checked before it is used: a broken or hostile file fails
 *       with a reason instead of reading past the end of a buffer
 */

#include "gltf.hpp"
#include "gltf_animation.hpp"
#include "gltf_reader.hpp"
#include "json.hpp"
#include "../image/image.hpp"
#include "../render/image_jobs.hpp"
#include "../render/normal_map.hpp"
#include "../render/surface_map.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <utility>

namespace openrast {

namespace {

constexpr uint32_t GLB_MAGIC = 0x46546C67; // "glTF"
constexpr uint32_t GLB_CHUNK_JSON = 0x4E4F534A;
constexpr uint32_t GLB_CHUNK_BIN = 0x004E4942;

uint32_t read_u32(const uint8_t *p) {
    uint32_t value;
    std::memcpy(&value, p, sizeof(value)); // glTF is little endian, so is x86
    return value;
}

/**
 * @brief how texture coordinates turn into those a texture is read with (KHR_texture_transform), in glTF's uv space
 *        where v goes down: u' = m[0] u + m[1] v + m[2], v' = m[3] u + m[4] v + m[5]
 */
struct uv_transform_t {
    double m[6] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
};

/**
 * @brief the texture coordinates a texture is read with: which set (TEXCOORD_n) and its transform
 */
struct texture_uv_t {
    int set = 0;
    uv_transform_t transform;
};

/**
 * @brief what the primitives of a material need to know about it
 */
struct material_use_t {
    texture_uv_t uv;     // of all its textures
    bool hidden = false; // it is see-through all over: its primitives are left out
};

// the texture coordinate sets a material can name, TEXCOORD_0 to TEXCOORD_7
constexpr uint64_t MAX_TEXCOORD_SETS = 8;

// weights of morph targets, of all nodes together
constexpr size_t MAX_WEIGHTS = size_t(1) << 20;

/**
 * @brief glTF colors are linear, the renderer works with the sRGB values images have
 */
float linear_to_srgb(const double linear) {
    const double c = linear > 0.0 ? (linear < 1.0 ? linear : 1.0) : 0.0;
    return static_cast<float>(c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055);
}

std::string directory_of(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

/**
 * @brief what gets built: an obj_model in std::vectors, copied into the malloc'ed arrays obj_free() frees at the end
 */
struct building_t {
    std::vector<vertex_t> vertices;
    std::vector<vec2f_t> texcoords;
    std::vector<vec3f_t> normals;
    std::vector<obj_list_idx> corners;
    std::vector<uint32_t> face_materials;
};

/**
 * @brief a node on the way down the tree
 */
struct visited_t {
    const json_t *json;
    size_t index;    // in the nodes of the file
    uint32_t parent; // its number here, ANIMATION_NONE at the top
    mat4d_t place;   // from the node to the scene
};

struct skin_t {
    bool tried = false, ok = false;
    uint32_t number = 0;        // in animation_t::skins
    size_t joint_count = 0;
    std::vector<mat4d_t> bones; // at rest, from the vertices to the scene. only when nothing moves
    bool mirrored = false;
};

/**
 * @brief where a mesh goes
 */
struct place_t {
    uint32_t node;              // its number
    mat4d_t transform;          // to the scene, or to the node when the model can move
    const skin_t *skin;         // it holds the mesh then, not the transform. null = none
    std::vector<float> weights; // of the morph targets, at rest
};

/**
 * @brief the vertices of a primitive as the file has them, and its triangles
 */
struct shape_t {
    size_t count = 0;
    std::vector<float> positions, normals, texcoords, colors; // 3, 3, 2 and color_components numbers per vertex, or none at all
    size_t color_components = 0;
    std::vector<uint32_t> triangles; // 3 vertices each
    gltf_influences_t influences;
    std::vector<gltf_target_t> targets;

    /**
     * @brief gives every corner of a triangle a vertex of its own
     */
    void split_corners() {
        const auto spread = [this](std::vector<float> &values, const size_t components) {
            if (values.empty()) return;
            std::vector<float> all;
            all.reserve(triangles.size() * components);
            for (const uint32_t v : triangles) all.insert(all.end(), values.begin() + static_cast<ptrdiff_t>(v * components), values.begin() + static_cast<ptrdiff_t>((v + 1) * components));
            values = std::move(all);
        };
        spread(positions, 3);
        spread(normals, 3);
        spread(texcoords, 2);
        spread(colors, color_components);
        spread(influences.weights, influences.each);
        std::vector<uint16_t> joints;
        for (const uint32_t v : triangles) {
            for (size_t k = 0; k < influences.each; ++k) joints.push_back(influences.joints[v * influences.each + k]);
        }
        influences.joints = std::move(joints);
        for (gltf_target_t &target : targets) {
            spread(target.positions, 3);
            spread(target.normals, 3);
        }
        count = triangles.size();
        for (size_t i = 0; i < count; ++i) triangles[i] = static_cast<uint32_t>(i);
    }

    /**
     * @brief moves the vertices as far as the morph targets say
     */
    void bend(const std::vector<float> &weights) {
        const auto add = [](std::vector<float> &values, const std::vector<float> &change, const float weight) {
            for (size_t i = 0; i < std::min(values.size(), change.size()); ++i) values[i] += change[i] * weight;
        };
        for (size_t t = 0; t < std::min(targets.size(), weights.size()); ++t) {
            if (weights[t] == 0.0f) continue;
            add(positions, targets[t].positions, weights[t]);
            add(normals, targets[t].normals, weights[t]);
        }
    }
};

struct reader_t : gltf_reader_t {
    animation_t *animation; // null: nothing moves, the vertices go where they are at rest
    building_t out;
    std::vector<material_use_t> material_uses; // per material
    uint64_t empty_placements = 0; // primitives placed that added no triangles
    uint64_t target_room;          // vertices the morph targets of the file may still have, all together
    std::vector<visited_t> visited;  // the nodes of the scene and, for skins, all others too. parents come before their children
    std::vector<uint32_t> numbers;   // per node of the file where it is in there, or ANIMATION_NONE
    std::vector<bool> placed;        // per node of the file whether the walk has found it already
    std::vector<json_t> made_up;     // nodes for the meshes of a file that has none
    std::vector<size_t> target_counts; // per mesh of the file how many morph targets it has
    std::vector<skin_t> skins;       // of the file

    reader_t(const json_t &json, const std::string &files, const uint8_t *chunk, const size_t chunk_size, std::vector<std::string> *all_warnings, std::string *why,
             const uint64_t most_triangles, animation_t *moves)
        : gltf_reader_t{json, files, chunk, chunk_size, all_warnings, why, most_triangles, {}, {}}, animation(moves), target_room(3 * most_triangles) {}

    /**
     * @brief read_floats() for something the vertices of a primitive have
     */
    bool read_attribute(const json_t &index, const int min_components, const int max_components, std::vector<float> *values, gltf_accessor_t *accessor, const std::string &what) {
        return read_floats(index, min_components, max_components, 3 * max_triangles - out.vertices.size(), values, accessor, what.c_str());
    }

    /**
     * @brief the transform of a node relative to its parent: its matrix, or translation * rotation * scale
     */
    bool node_matrix(const json_t &node, const size_t index, mat4d_t *result) {
        const std::string name = "node " + number_text(index);
        if (!node["matrix"].is_null()) {
            double m[16];
            if (!get_numbers(node["matrix"], 16, m)) return fail(name + " has a bad matrix");
            for (int column = 0; column < 4; ++column) {
                for (int row = 0; row < 4; ++row) result->m[row][column] = m[column * 4 + row];
            }
            return true;
        }

        double t[3] = {0.0, 0.0, 0.0};
        double q[4] = {0.0, 0.0, 0.0, 1.0};
        double s[3] = {1.0, 1.0, 1.0};
        if ((!node["translation"].is_null() && !get_numbers(node["translation"], 3, t)) ||
            (!node["rotation"].is_null() && !get_numbers(node["rotation"], 4, q)) ||
            (!node["scale"].is_null() && !get_numbers(node["scale"], 3, s))) {
            return fail(name + " has a bad translation, rotation or scale");
        }
        *result = mat4d_from_trs(t, q, s);
        return true;
    }

    /**
     * @brief the transforms of the instances of EXT_mesh_gpu_instancing, relative to their node: translation,
     *        rotation and scale per instance, those an instance lacks are 0, no turn and 1
     */
    bool instance_matrices(const json_t &attributes, const size_t node, std::vector<mat4d_t> *instances) {
        const std::string name = "node " + number_text(node) + " instances";
        const char *const keys[3] = {"TRANSLATION", "ROTATION", "SCALE"};
        const int components[3] = {3, 4, 3};
        std::vector<float> values[3];
        size_t count = 0;
        for (int k = 0; k < 3; ++k) {
            if (attributes[keys[k]].is_null()) continue;
            gltf_accessor_t accessor;
            if (!read_attribute(attributes[keys[k]], components[k], components[k], &values[k], &accessor, name + " " + keys[k])) return false;
            if (accessor.count != count && count != 0) return fail(name + ": TRANSLATION, ROTATION and SCALE have different counts");
            count = accessor.count;
        }
        if (count == 0) return fail(name + " have no TRANSLATION, ROTATION or SCALE");

        instances->resize(count);
        for (size_t i = 0; i < count; ++i) {
            double t[3] = {0.0, 0.0, 0.0};
            double q[4] = {0.0, 0.0, 0.0, 1.0};
            double s[3] = {1.0, 1.0, 1.0};
            for (int c = 0; c < 3; ++c) {
                if (!values[0].empty()) t[c] = values[0][i * 3 + c];
                if (!values[2].empty()) s[c] = values[2][i * 3 + c];
            }
            for (int c = 0; c < 4 && !values[1].empty(); ++c) q[c] = values[1][i * 4 + c];
            (*instances)[i] = mat4d_from_trs(t, q, s);
        }
        return true;
    }

    /**
     * @brief walks the tree of nodes down from some of them
     * @param in_scene false: a broken node is where its parent is
     */
    bool visit_nodes(const std::vector<size_t> &roots, const bool in_scene) {
        // glTF gives every node one place in the tree. a node listed again, also one that would close a cycle, is
        // left out there, so the walk visits each node once at most
        const json_t &nodes = doc["nodes"];
        struct visit_t {
            size_t node;
            uint32_t parent;
        };
        std::vector<visit_t> stack;
        const auto push = [&](const size_t node, const uint32_t parent) {
            if (placed[node]) {
                warn("node " + number_text(node) + " has more than one place in the node tree, only the first is used");
                return;
            }
            placed[node] = true;
            stack.push_back({node, parent});
        };
        for (size_t i = roots.size(); i-- > 0;) push(roots[i], ANIMATION_NONE);

        while (!stack.empty()) {
            const visit_t visit = stack.back();
            stack.pop_back();

            const json_t &node = nodes[visit.node];
            mat4d_t local = mat4d_identity();
            if (!node_matrix(node, visit.node, &local)) {
                if (in_scene) return false;
                error->clear();
                local = mat4d_identity();
            }
            const uint32_t number = static_cast<uint32_t>(visited.size());
            numbers[visit.node] = number;
            visited.push_back({&node, visit.node, visit.parent, visit.parent == ANIMATION_NONE ? local : mat4d_mul(visited[visit.parent].place, local)});

            // the children in reverse, so the first comes off the stack first
            const json_t &children = node["children"];
            for (size_t k = children.size(); k-- > 0;) {
                size_t child;
                if (get_index(children[k], nodes.size(), &child)) push(child, number);
                else if (in_scene) return fail("node " + number_text(visit.node) + " has a child that doesn't exist");
            }
        }
        return true;
    }

    /**
     * @return the nodes that aren't the child of another
     */
    std::vector<size_t> nodes_without_parent() const {
        const json_t &nodes = doc["nodes"];
        std::vector<bool> child(nodes.size(), false);
        for (size_t i = 0; i < nodes.size(); ++i) {
            const json_t &children = nodes[i]["children"];
            for (size_t k = 0; k < children.size(); ++k) {
                size_t c;
                if (get_index(children[k], nodes.size(), &c)) child[c] = true;
            }
        }
        std::vector<size_t> found;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!child[i]) found.push_back(i);
        }
        return found;
    }

    /**
     * @brief a skin of the file, it gets read the first time a node asks for it
     * @return null when it can't be read
     */
    const skin_t *skin_of(const json_t &index_value) {
        size_t index;
        if (!get_index(index_value, skins.size(), &index)) {
            warn("a node names a skin that doesn't exist");
            return nullptr;
        }
        skin_t &skin = skins[index];
        if (skin.tried) return skin.ok ? &skin : nullptr;
        skin.tried = true;
        animation_skin_t read;
        skin.ok = try_to("skin " + number_text(index), [&] { return gltf_read_skin(*this, index, numbers, &read); });
        if (!skin.ok) return nullptr;

        skin.joint_count = read.joints.size();
        if (animation) {
            skin.number = static_cast<uint32_t>(animation->skins.size());
            animation->skins.push_back(std::move(read));
            return &skin;
        }
        size_t mirrored = 0;
        for (size_t j = 0; j < read.joints.size(); ++j) {
            mat4d_t bind;
            for (int row = 0; row < 4; ++row) {
                for (int column = 0; column < 4; ++column) bind.m[row][column] = static_cast<double>(read.inverse_bind[j].m[row][column]);
            }
            skin.bones.push_back(mat4d_mul(visited[read.joints[j]].place, bind));
            double cofactor[3][3];
            mirrored += mat4d_cofactors(skin.bones.back(), cofactor) < 0.0;
        }
        skin.mirrored = mirrored * 2 > read.joints.size();
        return &skin;
    }

    /**
     * @brief appends the triangles of every primitive of a mesh
     */
    bool add_mesh(const size_t mesh_index, const place_t &place) {
        const json_t &mesh = doc["meshes"][mesh_index];
        const json_t &primitives = mesh["primitives"];
        if (!primitives.is_array()) return fail("mesh " + number_text(mesh_index) + " has no primitives");

        for (size_t p = 0; p < primitives.size(); ++p) {
            const size_t corners_before = out.corners.size();
            if (!add_primitive(primitives[p], "mesh " + number_text(mesh_index) + " primitive " + number_text(p), place)) return false;
            // the triangles limit how often primitives with triangles can be placed, this those without: points and
            // lines placed by a million nodes would only keep the loader busy
            if (out.corners.size() == corners_before && ++empty_placements > max_triangles) {
                return fail("the scene places primitives without triangles more than " + std::to_string(max_triangles) + " times");
            }
        }
        return true;
    }

    /**
     * @brief reads what the vertices of a primitive have
     * @param uv which texture coordinates its material needs
     */
    bool read_vertices(const json_t &primitive, const std::string &name, const texture_uv_t &uv, const place_t &place, shape_t *shape) {
        const json_t &attributes = primitive["attributes"];
        const std::string texcoord_name = "TEXCOORD_" + std::to_string(uv.set);
        gltf_accessor_t accessor;
        if (!read_attribute(attributes["POSITION"], 3, 3, &shape->positions, &accessor, name + " positions")) return false;
        const size_t count = shape->count = accessor.count;
        if (!attributes["NORMAL"].is_null()) {
            if (!read_attribute(attributes["NORMAL"], 3, 3, &shape->normals, &accessor, name + " normals")) return false;
            if (accessor.count != count) return fail(name + " has a different number of normals and positions");
        }
        if (!attributes[texcoord_name.c_str()].is_null()) {
            if (!read_attribute(attributes[texcoord_name.c_str()], 2, 2, &shape->texcoords, &accessor, name + " texture coordinates")) return false;
            if (accessor.count != count) return fail(name + " has a different number of texture coordinates and positions");
        }
        if (!attributes["COLOR_0"].is_null()) {
            if (!read_attribute(attributes["COLOR_0"], 3, 4, &shape->colors, &accessor, name + " colors")) return false;
            if (accessor.count != count) return fail(name + " has a different number of colors and positions");
            shape->color_components = static_cast<size_t>(accessor.components);
        }

        // what bends it. it does without when there is something wrong with that
        if (place.skin && !try_to("the skin of " + name, [&] { return gltf_read_influences(*this, attributes, count, place.skin->joint_count, name, &shape->influences); })) {
            shape->influences = {};
        }
        const json_t &targets = primitive["targets"];
        shape->targets.resize(std::min(targets.size(), place.weights.size()));
        for (size_t t = 0; t < shape->targets.size(); ++t) {
            if (!animation && place.weights[t] == 0.0f) continue;
            const std::string target = name + " morph target " + number_text(t);
            if (count > target_room) {
                warn("the file has too many morph targets, some are left out");
                break;
            }
            target_room -= count;
            if (!try_to(target, [&] { return gltf_read_target(*this, targets[t], count, target, &shape->targets[t]); })) shape->targets[t] = {};
        }
        return true;
    }

    /**
     * @brief reads which vertices the triangles of a primitive have
     * @param mode 4: triangles, 5: a strip, 6: a fan
     */
    bool read_triangles(const json_t &primitive, const uint64_t mode, const std::string &name, shape_t *shape) {
        std::vector<uint32_t> indices;
        if (!primitive["indices"].is_null()) {
            if (!read_indices(primitive["indices"], &indices, (name + " indices").c_str())) return false;
        } else {
            indices.resize(shape->count);
            for (size_t i = 0; i < shape->count; ++i) indices[i] = static_cast<uint32_t>(i);
        }
        for (const uint32_t i : indices) {
            if (i >= shape->count) return fail(name + " has an index past its vertices");
        }

        std::vector<uint32_t> &triangles = shape->triangles;
        const size_t n = indices.size();
        if (mode == 4) {
            triangles.assign(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(n / 3 * 3));
        } else {
            for (size_t i = 0; i + 2 < n; ++i) {
                if (mode == 5) {
                    // a strip: every second triangle the other way round, so all face the same side
                    triangles.insert(triangles.end(), {indices[i], indices[i + 1 + i % 2], indices[i + 2 - i % 2]});
                } else {
                    triangles.insert(triangles.end(), {indices[i + 1], indices[i + 2], indices[0]});
                }
            }
        }
        if (out.corners.size() / 3 + triangles.size() / 3 > max_triangles) return fail_too_big();
        return true;
    }

    bool fail_too_big() {
        return fail("the model has more than " + std::to_string(max_triangles) + " triangles or three times as many vertices");
    }

    bool add_primitive(const json_t &primitive, const std::string &name, const place_t &place) {
        uint64_t mode;
        if (!get_size(primitive["mode"], 4, &mode)) return fail(name + " has a bad mode");
        if (mode > 6) {
            warn(name + " has the unknown mode " + std::to_string(mode) + " and is left out");
            return true;
        }
        if (mode < 4) {
            warn("points and lines are left out, only triangles are drawn");
            return true;
        }
        if (primitive["attributes"]["POSITION"].is_null()) {
            warn(name + " has no positions and is left out");
            return true;
        }

        // the material first: its textures pick the set of texture coordinates
        size_t material_index;
        uint32_t material = OBJ_IDX_NONE;
        if (get_index(primitive["material"], doc["materials"].size(), &material_index)) {
            material = static_cast<uint32_t>(material_index);
        } else if (!primitive["material"].is_null()) {
            warn(name + " names a material that doesn't exist, it gets the default one");
        }
        const material_use_t use = material < material_uses.size() ? material_uses[material] : material_use_t{};
        if (use.hidden) return true;

        shape_t shape;
        if (!read_vertices(primitive, name, use.uv, place, &shape) || !read_triangles(primitive, mode, name, &shape)) return false;
        const bool bends = shape.influences.each > 0 || !shape.targets.empty();
        // two flat triangles in a plane can share a vertex, but not any more when something bends them
        if (animation && bends && shape.normals.empty()) shape.split_corners();
        if (out.vertices.size() + shape.count > 3 * max_triangles) return fail_too_big();
        if (!animation) shape.bend(place.weights);

        const uint32_t first_vertex = static_cast<uint32_t>(out.vertices.size());
        const bool mirrored = add_vertices(shape, use.uv.transform, place);
        add_triangles(shape, first_vertex, mirrored, material);
        if (animation && !shape.triangles.empty()) add_part(shape, first_vertex, place);
        return true;
    }

    /**
     * @brief the vertices, moved into the space of the scene. while the model can move they stay where the file has them
     * @return whether that mirrors them: their triangles have to be wound the other way round then
     */
    bool add_vertices(const shape_t &shape, const uv_transform_t &uv, const place_t &place) {
        // normals turn with the inverse transpose of the upper 3 x 3, which is its cofactor matrix divided by the
        // determinant; a negative determinant mirrors
        mat4d_t transform = animation ? mat4d_identity() : place.transform;
        double cofactor[3][3];
        bool mirrored = mat4d_cofactors(transform, cofactor) < 0.0;
        const uint32_t influences = animation ? 0 : shape.influences.each;
        if (influences > 0) mirrored = place.skin->mirrored;
        for (size_t i = 0; i < shape.count; ++i) {
            if (influences > 0) {
                transform = {};
                for (size_t k = 0; k < influences; ++k) {
                    const mat4d_t &bone = place.skin->bones[shape.influences.joints[i * influences + k]];
                    const double weight = shape.influences.weights[i * influences + k];
                    for (int row = 0; row < 3; ++row) {
                        for (int column = 0; column < 4; ++column) transform.m[row][column] += bone.m[row][column] * weight;
                    }
                }
                mat4d_cofactors(transform, cofactor);
            }
            const double x = shape.positions[i * 3], y = shape.positions[i * 3 + 1], z = shape.positions[i * 3 + 2];
            vertex_t vertex;
            vertex.pos.x = static_cast<float>(transform.m[0][0] * x + transform.m[0][1] * y + transform.m[0][2] * z + transform.m[0][3]);
            vertex.pos.y = static_cast<float>(transform.m[1][0] * x + transform.m[1][1] * y + transform.m[1][2] * z + transform.m[1][3]);
            vertex.pos.z = static_cast<float>(transform.m[2][0] * x + transform.m[2][1] * y + transform.m[2][2] * z + transform.m[2][3]);
            vertex.pos.w = 1.0f;
            vertex.color = WHITE;
            if (!shape.colors.empty()) {
                const float *c = &shape.colors[i * shape.color_components];
                const auto channel = [](const float value) { return static_cast<uint32_t>(linear_to_srgb(value) * 255.0f + 0.5f); };
                vertex.color = COLOR(channel(c[0]), channel(c[1]), channel(c[2]));
                // the alpha only counts for blended materials, see mesh_build()
                if (shape.color_components == 4) vertex.color = (vertex.color & 0x00FFFFFFu) | static_cast<uint32_t>(std::max(0.0f, std::min(c[3], 1.0f)) * 255.0f + 0.5f) << 24;
            }
            out.vertices.push_back(vertex);

            if (!shape.normals.empty()) {
                const double nx = shape.normals[i * 3], ny = shape.normals[i * 3 + 1], nz = shape.normals[i * 3 + 2];
                const double sign = mirrored ? -1.0 : 1.0;
                double turned[3];
                for (int row = 0; row < 3; ++row) turned[row] = sign * (cofactor[row][0] * nx + cofactor[row][1] * ny + cofactor[row][2] * nz);
                out.normals.push_back(unit(turned));
            }
            if (!shape.texcoords.empty()) {
                // the transform of the material's texture applied here, then glTF's v down the image becomes v up
                const double u = shape.texcoords[i * 2], v = shape.texcoords[i * 2 + 1];
                const double *t = uv.m;
                out.texcoords.push_back({static_cast<float>(t[0] * u + t[1] * v + t[2]), static_cast<float>(1.0 - (t[3] * u + t[4] * v + t[5]))});
            }
        }
        return mirrored;
    }

    void add_triangles(const shape_t &shape, const uint32_t first_vertex, const bool mirrored, const uint32_t material) {
        const uint32_t first_normal = static_cast<uint32_t>(out.normals.size() - shape.normals.size() / 3);
        const uint32_t first_texcoord = static_cast<uint32_t>(out.texcoords.size() - shape.texcoords.size() / 2);
        for (size_t t = 0; t + 2 < shape.triangles.size(); t += 3) {
            uint32_t corner[3] = {shape.triangles[t], shape.triangles[t + 1], shape.triangles[t + 2]};
            if (mirrored) std::swap(corner[1], corner[2]);

            // without normals in the file a primitive is flat, as the glTF specification says
            uint32_t flat = OBJ_IDX_NONE;
            if (shape.normals.empty()) {
                const vec4f_t &a = out.vertices[first_vertex + corner[0]].pos;
                const vec4f_t &b = out.vertices[first_vertex + corner[1]].pos;
                const vec4f_t &c = out.vertices[first_vertex + corner[2]].pos;
                const double e1[3] = {static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y, static_cast<double>(b.z) - a.z};
                const double e2[3] = {static_cast<double>(c.x) - a.x, static_cast<double>(c.y) - a.y, static_cast<double>(c.z) - a.z};
                double normal[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                flat = static_cast<uint32_t>(out.normals.size());
                out.normals.push_back(unit(normal));
            }

            for (const uint32_t k : corner) {
                obj_list_idx idx;
                idx.v = first_vertex + k;
                idx.vt = shape.texcoords.empty() ? OBJ_IDX_NONE : first_texcoord + k;
                idx.vn = shape.normals.empty() ? flat : first_normal + k;
                out.corners.push_back(idx);
            }
            out.face_materials.push_back(material);
        }
    }

    /**
     * @brief what the vertices just added move with. mesh_build() ties it to those of the mesh
     */
    void add_part(const shape_t &shape, const uint32_t first_vertex, const place_t &place) {
        animation_part_t part;
        part.node = place.node;
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 4; ++column) part.offset.m[row][column] = static_cast<float>(place.transform.m[row][column]);
        }
        part.flat = shape.normals.empty();
        part.first_vertex = first_vertex;
        part.vertex_count = static_cast<uint32_t>(shape.count);
        part.influences = shape.influences.each;
        if (part.influences > 0) part.skin = place.skin->number;
        part.first_influence = animation->joints.size();
        animation->joints.insert(animation->joints.end(), shape.influences.joints.begin(), shape.influences.joints.end());
        animation->joint_weights.insert(animation->joint_weights.end(), shape.influences.weights.begin(), shape.influences.weights.end());

        part.first_target = static_cast<uint32_t>(animation->targets.size());
        part.target_count = static_cast<uint32_t>(shape.targets.size());
        for (const gltf_target_t &target : shape.targets) {
            const auto change = [](const std::vector<float> &values, const size_t v) -> vec3f_t {
                return values.empty() ? vec3f_t{0.0f, 0.0f, 0.0f} : vec3f_t{values[v * 3], values[v * 3 + 1], values[v * 3 + 2]};
            };
            morph_target_t moved;
            moved.first = animation->deltas.size();
            for (size_t v = 0; v < shape.count; ++v) {
                const morph_delta_t delta = {static_cast<uint32_t>(v), change(target.positions, v), change(target.normals, v)};
                const vec3f_t &p = delta.position, &n = delta.normal;
                if (p.x != 0.0f || p.y != 0.0f || p.z != 0.0f || n.x != 0.0f || n.y != 0.0f || n.z != 0.0f) animation->deltas.push_back(delta);
            }
            moved.count = animation->deltas.size() - moved.first;
            animation->targets.push_back(moved);
        }
        animation->parts.push_back(part);
    }

    static vec3f_t unit(const double (&v)[3]) {
        const double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (!(length > 0.0) || !std::isfinite(length)) return {0.0f, 0.0f, 0.0f};
        return {static_cast<float>(v[0] / length), static_cast<float>(v[1] / length), static_cast<float>(v[2] / length)};
    }

    /**
     * @brief the nodes and clips for animation. when nothing in the file can move it stays empty, and the vertices go where they belong
     */
    void describe_movement() {
        for (const visited_t &v : visited) {
            const json_t &json = *v.json;
            animation_node_t node;
            if (json["name"].is_string()) node.name = json["name"].string;
            node.parent = v.parent;
            double m[16], t[3], q[4], s[3];
            node.has_matrix = !json["matrix"].is_null();
            node.matrix = mat4f_identity();
            if (node.has_matrix && get_numbers(json["matrix"], 16, m)) {
                for (int n = 0; n < 16; ++n) node.matrix.m[n % 4][n / 4] = static_cast<float>(m[n]);
            }
            if (get_numbers(json["translation"], 3, t)) node.rest.translation = {static_cast<float>(t[0]), static_cast<float>(t[1]), static_cast<float>(t[2])};
            if (get_numbers(json["rotation"], 4, q)) node.rest.rotation = {static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]), static_cast<float>(q[3])};
            if (get_numbers(json["scale"], 3, s)) node.rest.scale = {static_cast<float>(s[0]), static_cast<float>(s[1]), static_cast<float>(s[2])};

            // every node with a mesh has its own, so a small file can ask for a lot of them
            const std::vector<float> weights = weights_of(json, MAX_WEIGHTS - animation->weights.size());
            node.first_weight = static_cast<uint32_t>(animation->weights.size());
            node.weight_count = static_cast<uint32_t>(weights.size());
            animation->weights.insert(animation->weights.end(), weights.begin(), weights.end());
            animation->nodes.push_back(std::move(node));
        }
        gltf_read_clips(*this, numbers, animation);
        if (animation->clips.empty() && animation->weights.empty() && skins.empty()) {
            *animation = {};
            animation = nullptr;
        }
    }

    /**
     * @return the weights of the morph targets of a node when nothing plays
     * @param most how many it gets at most
     */
    std::vector<float> weights_of(const json_t &node, const size_t most) const {
        size_t mesh;
        if (!get_index(node["mesh"], doc["meshes"].size(), &mesh)) return {};
        return gltf_target_weights(node, doc["meshes"][mesh], std::min(target_counts[mesh], most));
    }

    /**
     * @brief walks the node tree of the scene and adds the meshes it places
     */
    bool add_scene() {
        const json_t &nodes = doc["nodes"];
        const json_t &scenes = doc["scenes"];
        numbers.assign(nodes.size(), ANIMATION_NONE);
        placed.assign(nodes.size(), false);
        skins.resize(doc["skins"].size());
        for (size_t m = 0; m < doc["meshes"].size(); ++m) target_counts.push_back(gltf_target_count(doc["meshes"][m]));

        // the nodes at the top of the tree
        std::vector<size_t> roots;
        if (scenes.size() > 0) {
            size_t scene = 0;
            if (!doc["scene"].is_null() && !get_index(doc["scene"], scenes.size(), &scene)) return fail("the scene to show doesn't exist");
            const json_t &list = scenes[scene]["nodes"];
            for (size_t i = 0; i < list.size(); ++i) {
                size_t node;
                if (!get_index(list[i], nodes.size(), &node)) return fail("scene " + number_text(scene) + " names a node that doesn't exist");
                roots.push_back(node);
            }
        } else if (nodes.size() > 0) {
            // no scene: every node that isn't the child of another
            roots = nodes_without_parent();
        } else {
            // neither scenes nor nodes, only meshes: each as it is, as if a node of its own had it
            for (size_t m = 0; m < doc["meshes"].size(); ++m) {
                json_t mesh, node;
                mesh.kind = json_t::NUMBER;
                mesh.number = static_cast<double>(m);
                node.kind = json_t::OBJECT;
                node.members.emplace_back("mesh", mesh);
                made_up.push_back(node);
            }
            for (size_t m = 0; m < made_up.size(); ++m) visited.push_back({&made_up[m], m, ANIMATION_NONE, mat4d_identity()});
        }
        if (!visit_nodes(roots, true)) return false;
        const size_t in_scene = visited.size();
        if (!skins.empty()) {
            // bones can also be where they shouldn't be, outside of the scene. when all trees are done only circles are left
            for (const size_t node : nodes_without_parent()) {
                if (!placed[node]) visit_nodes({node}, false);
            }
            for (size_t node = 0; node < nodes.size(); ++node) {
                if (!placed[node]) visit_nodes({node}, false);
            }
        }
        if (animation) describe_movement();

        for (size_t i = 0; i < in_scene; ++i) {
            const json_t &node = *visited[i].json;
            if (node["mesh"].is_null()) continue;
            size_t mesh;
            if (!get_index(node["mesh"], doc["meshes"].size(), &mesh)) return fail("node " + number_text(visited[i].index) + " names a mesh that doesn't exist");
            place_t place = {static_cast<uint32_t>(i), animation ? mat4d_identity() : visited[i].place, nullptr, {}};
            if (animation) {
                const auto first = animation->weights.begin() + animation->nodes[i].first_weight;
                place.weights.assign(first, first + animation->nodes[i].weight_count);
            } else {
                place.weights = weights_of(node, MAX_WEIGHTS);
            }
            const json_t &instancing = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
            if (instancing.is_object()) {
                // the mesh once per instance, each moved by its own transform within the node
                std::vector<mat4d_t> instances;
                if (!instance_matrices(instancing, visited[i].index, &instances)) return false;
                const mat4d_t to_scene = place.transform;
                for (const mat4d_t &instance : instances) {
                    place.transform = mat4d_mul(to_scene, instance);
                    if (!add_mesh(mesh, place)) return false;
                }
                continue;
            }
            if (!node["skin"].is_null()) place.skin = skin_of(node["skin"]);
            if (!add_mesh(mesh, place)) return false;
        }
        return true;
    }

    /**
     * @brief what a material says about itself
     */
    struct description_t {
        std::string name;
        std::string label; // in warnings
        bool unlit;        // it shows its color as it is, whatever light there is
        bool convert;      // it only has the older specular and glossiness model
        const json_t *color_factor;
        // the textures it is drawn with, in the order they say which texture coordinates count. null values for those it
        // doesn't have and those that would change nothing
        const json_t *color;
        const json_t *normal;
        const json_t *shine;
        const json_t *occlusion;
        const json_t *emissive;
        float occlusion_strength;
        vec3f_t emitted; // the light it gives off, linear
    };

    static description_t describe(const json_t &json, const size_t index) {
        static const json_t none;
        const bool named = json["name"].is_string() && !json["name"].string.empty();
        const json_t &pbr = json["pbrMetallicRoughness"];
        const json_t &glossy = json["extensions"]["KHR_materials_pbrSpecularGlossiness"];

        description_t d;
        d.name = named ? json["name"].string : "material " + number_text(index);
        d.label = named ? "material " + d.name : d.name;
        d.unlit = json["extensions"]["KHR_materials_unlit"].is_object();
        const bool older = glossy.is_object() && pbr["baseColorFactor"].is_null() && pbr["baseColorTexture"].is_null();
        d.convert = older && !d.unlit;
        d.color_factor = &(older ? glossy["diffuseFactor"] : pbr["baseColorFactor"]);
        d.color = &(older ? glossy["diffuseTexture"] : pbr["baseColorTexture"]);
        if (d.unlit) {
            // the rest is there for programs that don't know the extension
            d.normal = d.shine = d.occlusion = d.emissive = &none;
            d.occlusion_strength = 0.0f;
            d.emitted = {0.0f, 0.0f, 0.0f};
            return d;
        }
        d.normal = &json["normalTexture"];
        d.shine = &(d.convert ? glossy["specularGlossinessTexture"] : pbr["metallicRoughnessTexture"]);
        d.occlusion_strength = share_of(json["occlusionTexture"]["strength"], 1.0);
        d.occlusion = d.occlusion_strength > 0.0f ? &json["occlusionTexture"] : &none;

        double factor[3] = {0.0, 0.0, 0.0};
        get_numbers(json["emissiveFactor"], 3, factor);
        const double strength = json["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].number_or(1.0);
        const auto light = [&](const double c) { return static_cast<float>(std::max(0.0, std::min(c * (std::isfinite(strength) ? strength : 1.0), 1e6))); };
        d.emitted = {light(factor[0]), light(factor[1]), light(factor[2])};
        // without a color it gives off no light, whatever the texture says
        d.emissive = d.emitted.x > 0.0f || d.emitted.y > 0.0f || d.emitted.z > 0.0f ? &json["emissiveTexture"] : &none;
        return d;
    }

    /**
     * @brief an image of the file
     */
    struct source_t {
        image_t image;    // empty when it can't be read
        std::string name; // the path when it came from a file, empty when no material uses it
        std::string why;  // it can't be read
    };
    std::vector<source_t> sources;

    /**
     * @brief the image a texture is made from. files with webp images have others next to them for programs that can't read those
     * @return false when there is none OpenRast can read
     */
    bool image_of(const size_t texture, size_t *image) const {
        const json_t &json = doc["textures"][texture];
        return get_index(json["extensions"]["EXT_texture_webp"]["source"], doc["images"].size(), image) || get_index(json["source"], doc["images"].size(), image);
    }

    /**
     * @brief decodes the images the materials use, side by side
     */
    void decode_images(const std::vector<description_t> &descriptions) {
        struct encoded_t {
            source_t *source;
            const std::string *uri; // null when it is in a buffer
            const uint8_t *data;
            size_t size;
        };
        std::vector<encoded_t> encoded;
        size_t bytes_to_decode = 0;

        // where they are, one after the other: view() reads the buffers when they are asked for the first time
        sources.resize(doc["images"].size());
        for (const description_t &d : descriptions) {
            for (const json_t *info : {d.color, d.normal, d.shine, d.occlusion, d.emissive}) {
                size_t texture;
                size_t index;
                if (!get_index((*info)["index"], doc["textures"].size(), &texture) || !image_of(texture, &index) || !sources[index].name.empty()) continue;
                source_t &s = sources[index];
                s.name = "image " + number_text(index);
                const json_t &json = doc["images"][index];
                if (json["uri"].is_string()) {
                    const std::string &uri = json["uri"].string;
                    encoded.push_back({&s, &uri, nullptr, 0});
                    // files get opened by the threads too, it takes their size to be worth it
                    bytes_to_decode += uri.compare(0, 5, "data:") == 0 ? uri.size() : PARALLEL_IMAGE_BYTES;
                } else if (!json["bufferView"].is_null()) {
                    const uint8_t *data;
                    size_t size;
                    size_t stride;
                    std::string earlier;
                    std::swap(earlier, *error);
                    if (view(json["bufferView"], &data, &size, &stride)) {
                        encoded.push_back({&s, nullptr, data, size});
                        bytes_to_decode += size;
                    } else {
                        // a broken image only costs the texture, not the model
                        s.why = *error;
                    }
                    std::swap(earlier, *error);
                } else {
                    s.why = "it has neither uri nor bufferView";
                }
            }
        }

        parallel_for(encoded.size(), bytes_to_decode < PARALLEL_IMAGE_BYTES ? 1 : 0, [&](const size_t i) {
            const encoded_t &e = encoded[i];
            source_t &s = *e.source;
            std::vector<uint8_t> bytes;
            if (e.uri && !load_uri(*e.uri, &bytes, &s.why, &s.name)) return;
            if (!image_decode(e.uri ? bytes.data() : e.data, e.uri ? bytes.size() : e.size, s.name.c_str(), &s.image, &s.why)) s.image = {};
        });
    }

    /**
     * @brief the image of a source, null for -1
     */
    const image_t *decoded(const int source_index) const { return source_index >= 0 ? &sources[static_cast<size_t>(source_index)].image : nullptr; }

    /**
     * @brief which images the ones in the library are made from, how and with which numbers, to make each once
     */
    enum recipe_t : uint32_t { FROM_COLOR, FROM_NORMALS, FROM_SURFACE, CONVERTED_COLOR, CONVERTED_SURFACE };
    std::map<std::vector<uint32_t>, int> made;

    /**
     * @brief the index of the image a recipe makes
     * @param from the source that gives it its name
     * @return true when it is new, the caller then adds the job that makes it
     */
    bool index_for(const std::vector<uint32_t> &recipe, const int from, image_jobs_t *jobs, int *index) {
        const auto entry = made.try_emplace(recipe, 0);
        if (entry.second) entry.first->second = jobs->reserve(sources[static_cast<size_t>(from)].name);
        *index = entry.first->second;
        return entry.second;
    }

    /**
     * @brief an image as it is
     */
    int add_plain_image(const int source, image_jobs_t *jobs) {
        int index;
        if (index_for({FROM_COLOR, static_cast<uint32_t>(source)}, source, jobs, &index)) jobs->add_move(index, &sources[static_cast<size_t>(source)].image);
        return index;
    }

    /**
     * @brief a surface map of the occlusion and the roughness and metallic image of a material, -1 for none
     */
    int add_surface_image(const int occlusion, const float occlusion_strength, const int roughness, image_jobs_t *jobs) {
        if (occlusion < 0 && roughness < 0) return -1;
        // most files have the occlusion in the red channel of the other image, which has nothing else there. then it is
        // what the shader wants already
        if (occlusion == roughness && occlusion_strength == 1.0f) return add_plain_image(roughness, jobs);

        const float strength = occlusion >= 0 ? occlusion_strength : 1.0f;
        int index;
        if (index_for({FROM_SURFACE, static_cast<uint32_t>(roughness), static_cast<uint32_t>(occlusion), bits_of(strength)},
                      roughness >= 0 ? roughness : occlusion, jobs, &index)) {
            jobs->add([this, index, occlusion, strength, roughness](std::vector<image_t> &images) {
                images[static_cast<size_t>(index)] = surface_map_build({decoded(occlusion), 16}, strength, {decoded(roughness), 8}, {decoded(roughness), 0});
            });
        }
        return index;
    }

    static uint32_t bits_of(const float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }

    /**
     * @brief the image of a textureInfo, the set of texture coordinates it is read with and its KHR_texture_transform
     * @param material the material in warnings, "material 3" or "material Wood"
     * @return false when there is none that could be read
     */
    bool texture_of(const json_t &info, const std::string &material, size_t *image, texture_uv_t *uv) {
        size_t texture;
        if (!get_index(info["index"], doc["textures"].size(), &texture)) {
            warn(material + " names a texture that doesn't exist");
            return false;
        }
        const json_t &transform = info["extensions"]["KHR_texture_transform"];
        uint64_t texcoord;
        if (!get_size(transform["texCoord"].is_null() ? info["texCoord"] : transform["texCoord"], 0, &texcoord) || texcoord >= MAX_TEXCOORD_SETS) {
            warn(material + " names a set of texture coordinates past TEXCOORD_7, its texture is left out");
            return false;
        }
        uv->set = static_cast<int>(texcoord);

        // offset * rotation * scale, the rotation as the glTF sample viewer turns the coordinates
        double offset[2] = {0.0, 0.0};
        double scaling[2] = {1.0, 1.0};
        get_numbers(transform["offset"], 2, offset);
        get_numbers(transform["scale"], 2, scaling);
        const double rotation = transform["rotation"].number_or(0.0);
        const double c = std::isfinite(rotation) ? std::cos(rotation) : 1.0;
        const double s = std::isfinite(rotation) ? std::sin(rotation) : 0.0;
        uv->transform = {{c * scaling[0], s * scaling[1], offset[0], -s * scaling[0], c * scaling[1], offset[1]}};

        if (!image_of(texture, image)) {
            warn("texture " + number_text(texture) + " has no PNG, JPEG or WebP image (KTX2 and AVIF are not supported), its materials get no texture");
            return false;
        }
        const source_t &source = sources[*image];
        if (source.image.pixels.empty()) {
            warn(source.name + ": " + source.why + ", its materials get no texture");
            return false;
        }
        return true;
    }

    /**
     * @brief how a texture wants to be looked up. without a sampler it repeats and its texels blend
     * @param info the textureInfo a material names it with
     */
    texture_sampler_t sampler_of(const json_t &info) const {
        texture_sampler_t sampler;
        size_t texture;
        size_t index;
        if (!get_index(info["index"], doc["textures"].size(), &texture) || !get_index(doc["textures"][texture]["sampler"], doc["samplers"].size(), &index)) return sampler;
        const json_t &json = doc["samplers"][index];
        // the numbers OpenGL has for them
        constexpr double NEAREST = 9728, CLAMP_TO_EDGE = 33071, MIRRORED_REPEAT = 33648;
        const auto wrap = [&](const char *name) {
            const double mode = json[name].number_or(0.0);
            return mode == CLAMP_TO_EDGE ? WRAP_CLAMP : mode == MIRRORED_REPEAT ? WRAP_MIRROR : WRAP_REPEAT;
        };
        sampler.wrap_u = wrap("wrapS");
        sampler.wrap_v = wrap("wrapT");
        sampler.blocky = json["magFilter"].number_or(0.0) == NEAREST;
        return sampler;
    }

    /**
     * @brief a number of a material from 0 to 1, fallback when it isn't there
     */
    static float share_of(const json_t &json, const double fallback) {
        const double v = json.number_or(fallback);
        return std::isfinite(v) ? static_cast<float>(std::max(0.0, std::min(v, 1.0))) : static_cast<float>(fallback);
    }

    void add_materials(material_library_t *library, std::vector<std::string> *names) {
        // what the glTF specification says a material without any numbers is like
        library->default_surface.metallic = 1.0f;
        library->default_surface.roughness = 1.0f;
        library->default_one_sided = true;

        const json_t &materials = doc["materials"];
        std::vector<description_t> descriptions;
        descriptions.reserve(materials.size());
        for (size_t i = 0; i < materials.size(); ++i) descriptions.push_back(describe(materials[i], i));
        decode_images(descriptions);

        image_jobs_t jobs(library);
        for (size_t i = 0; i < materials.size(); ++i) {
            const json_t &json = materials[i];
            const description_t &d = descriptions[i];
            const std::string &label = d.label;
            names->push_back(d.name);

            // the image of a texture the material has, -1 when there is none or it can't be used. all of them are read
            // with the texture coordinates of the first one
            material_use_t use;
            const char *first = nullptr;
            const auto image_of = [&](const json_t &info, const char *what) {
                size_t image;
                texture_uv_t uv;
                if (!info.is_object() || !texture_of(info, label, &image, &uv)) return -1;
                if (!first) {
                    first = what;
                    use.uv = uv;
                } else if (uv.set != use.uv.set) {
                    warn(label + " reads its " + what + " with other texture coordinates than its " + first + ", the " + what + " is left out");
                    return -1;
                } else if (!std::equal(std::begin(uv.transform.m), std::end(uv.transform.m), std::begin(use.uv.transform.m))) {
                    warn(label + " has another KHR_texture_transform on its " + what + " than on its " + first + ", it uses the " + first + "'s");
                }
                return static_cast<int>(image);
            };

            // the metallic and roughness model, or the older specular and glossiness one when the material only has that
            material_t material;
            material.image_sampler = sampler_of(d.color->is_object() ? *d.color : *d.shine); // a converted one can be made of both
            material.normal_sampler = sampler_of(*d.normal);
            material.surface_sampler = sampler_of(d.shine->is_object() ? *d.shine : *d.occlusion);
            material.emissive_sampler = sampler_of(*d.emissive);
            const json_t &pbr = json["pbrMetallicRoughness"];
            const json_t &glossy = json["extensions"]["KHR_materials_pbrSpecularGlossiness"];
            double factor[4] = {1.0, 1.0, 1.0, 1.0};
            const bool has_factor = get_numbers(*d.color_factor, 4, factor);
            const int color = image_of(*d.color, "texture");
            if (!d.convert && has_factor) material.diffuse = {linear_to_srgb(factor[0]), linear_to_srgb(factor[1]), linear_to_srgb(factor[2])};
            if (!d.convert && color >= 0) material.image = add_plain_image(color, &jobs);

            const int normals = image_of(*d.normal, "normal map");
            if (normals >= 0) {
                const float number = static_cast<float>((*d.normal)["scale"].number_or(1.0));
                const float scale = std::isfinite(number) ? number : 1.0f;
                int index;
                if (index_for({FROM_NORMALS, static_cast<uint32_t>(normals), bits_of(scale)}, normals, &jobs, &index)) {
                    jobs.add([this, index, normals, scale](std::vector<image_t> &images) {
                        images[static_cast<size_t>(index)] = normal_map_from_normals(*decoded(normals), scale);
                    });
                }
                material.normal_image = index;
            }

            // the first map says which texture coordinates count, so the order of these lines matters
            const int shine = image_of(*d.shine, d.convert ? "specular map" : "roughness map");
            const int occlusion = image_of(*d.occlusion, "occlusion map");
            if (d.convert) {
                add_specular_glossiness(glossy, factor, color, shine, occlusion, d.occlusion_strength, &jobs, &material);
            } else {
                material.surface.metallic = share_of(pbr["metallicFactor"], 1.0);
                material.surface.roughness = share_of(pbr["roughnessFactor"], 1.0);
                material.surface.surface_map = add_surface_image(occlusion, d.occlusion_strength, shine, &jobs);
            }

            const int emissive = image_of(*d.emissive, "emissive map");
            if (emissive >= 0) material.surface.emissive_map = add_plain_image(emissive, &jobs);
            // a map that is missing only had some places shine, not everything
            if (emissive >= 0 || !d.emissive->is_object()) material.surface.emissive = d.emitted;
            material.surface.unlit = d.unlit;

            const json_t &both_sides = json["doubleSided"];
            material.one_sided = !(both_sides.kind == json_t::BOOLEAN && both_sides.boolean);

            // a cutout: solid where the alpha of the factor times the texture is at least alphaCutoff. the
            // factor moves into the cutoff the texture's alpha gets, without a texture it decides alone
            const json_t &mode = json["alphaMode"];
            if (mode.is_string() && mode.string == "MASK") {
                const double cutoff = json["alphaCutoff"].number_or(0.5);
                const double alpha = std::max(0.0, std::min(factor[3], 1.0));
                if (!(cutoff >= 0.0) || !std::isfinite(cutoff)) {
                    warn(label + " has a bad alphaCutoff, it is drawn solid");
                } else if (alpha < cutoff) {
                    use.hidden = true;
                } else if (material.image >= 0 && cutoff > 0.0) {
                    material.alpha_cutoff = static_cast<float>(cutoff / alpha);
                }
            } else if (mode.is_string() && mode.string == "BLEND") {
                material.blended = true;
                material.alpha = static_cast<float>(std::max(0.0, std::min(factor[3], 1.0)));
                use.hidden = !(material.alpha > 0.0f);
            }

            // the texture coordinates carry the transform, see add_primitive()
            library->materials.push_back(material);
            material_uses.push_back(use);
        }

        size_t texels = 0;
        for (const source_t &s : sources) texels += s.image.pixels.size();
        jobs.run(texels);
        sources = {}; // what the materials need of them is in the library now
    }

    /**
     * @brief a material of the specular and glossiness model (KHR_materials_pbrSpecularGlossiness)
     * @param diffuse its diffuseFactor
     * @param color, specular, occlusion its images, -1 for none
     */
    void add_specular_glossiness(const json_t &json, const double (&diffuse)[4], const int color, const int specular, const int occlusion,
                                 const float occlusion_strength, image_jobs_t *jobs, material_t *material) {
        const auto linear = [](const double v) { return static_cast<float>(std::max(0.0, std::min(v, 1.0))); };
        double mirrored[3] = {1.0, 1.0, 1.0};
        get_numbers(json["specularFactor"], 3, mirrored);
        specular_glossiness_t s;
        s.diffuse = {linear(diffuse[0]), linear(diffuse[1]), linear(diffuse[2])};
        s.specular = {linear(mirrored[0]), linear(mirrored[1]), linear(mirrored[2])};
        s.glossiness = share_of(json["glossinessFactor"], 1.0);
        s.diffuse_image = decoded(color);
        s.specular_image = decoded(specular);

        surface_t &surface = material->surface;
        const vec3f_t base = metallic_from_specular(s.diffuse, s.specular, &surface.metallic);
        surface.roughness = 1.0f - s.glossiness;
        if (specular < 0 && (color < 0 || surface.metallic == 0.0f)) {
            // one specular color for all of it: either there are no images, or it is no metal whatever the diffuse color is
            material->diffuse = {linear_to_srgb(base.x), linear_to_srgb(base.y), linear_to_srgb(base.z)};
            if (color >= 0) material->image = add_plain_image(color, jobs);
            surface.surface_map = add_surface_image(occlusion, occlusion_strength, -1, jobs);
            return;
        }

        // the images get the numbers of the material too
        std::vector<uint32_t> recipe = {CONVERTED_COLOR, static_cast<uint32_t>(color), static_cast<uint32_t>(specular), bits_of(s.diffuse.x),
                                        bits_of(s.diffuse.y), bits_of(s.diffuse.z), bits_of(s.specular.x), bits_of(s.specular.y), bits_of(s.specular.z),
                                        bits_of(s.glossiness)};
        const int from = color >= 0 ? color : specular;
        int base_index;
        int surface_index;
        const bool new_base = index_for(recipe, from, jobs, &base_index);
        recipe[0] = CONVERTED_SURFACE;
        recipe.push_back(static_cast<uint32_t>(occlusion));
        recipe.push_back(bits_of(occlusion_strength));
        const bool new_surface = index_for(recipe, from, jobs, &surface_index);
        if (new_base || new_surface) {
            jobs->add([this, s, occlusion, occlusion_strength, new_base, base_index, new_surface, surface_index](std::vector<image_t> &images) {
                image_t base_image, surface_image;
                metallic_from_specular(s, &base_image, &surface_image);
                if (occlusion >= 0) surface_image = surface_map_build({decoded(occlusion), 16}, occlusion_strength, {&surface_image, 8}, {&surface_image, 0});
                if (new_base) images[static_cast<size_t>(base_index)] = std::move(base_image);
                if (new_surface) images[static_cast<size_t>(surface_index)] = std::move(surface_image);
            });
        }
        material->image = base_index;
        surface.surface_map = surface_index;
        surface.metallic = 1.0f;
        surface.roughness = 1.0f;
    }
};

/**
 * @brief malloc'ed copies, as obj_free() frees them
 */
template <typename T>
bool copy_out(const std::vector<T> &from, T **to) {
    *to = nullptr;
    if (from.empty()) return true;
    *to = static_cast<T *>(std::malloc(from.size() * sizeof(T)));
    if (!*to) return false;
    std::memcpy(*to, from.data(), from.size() * sizeof(T));
    return true;
}

bool parse(const uint8_t *data, const size_t size, const std::string &directory, obj_model *model, material_library_t *library,
           std::vector<std::string> *warnings, std::string *error, const size_t max_triangles, animation_t *animation) {
    // a .glb: a header, the JSON chunk and maybe a binary chunk
    const char *json_text = reinterpret_cast<const char *>(data);
    size_t json_size = size;
    const uint8_t *bin = nullptr;
    size_t bin_size = 0;
    if (size >= 4 && read_u32(data) == GLB_MAGIC) {
        if (size < 20) {
            *error = "the .glb file is cut short";
            return false;
        }
        if (read_u32(data + 4) != 2) {
            *error = "the .glb file is version " + std::to_string(read_u32(data + 4)) + ", only version 2 is supported";
            return false;
        }
        const size_t length = std::min<size_t>(read_u32(data + 8), size);
        const size_t json_length = read_u32(data + 12);
        if (length < 20 || read_u32(data + 16) != GLB_CHUNK_JSON || json_length > length - 20) {
            *error = "the .glb file has no JSON chunk";
            return false;
        }
        json_text = reinterpret_cast<const char *>(data + 20);
        json_size = json_length;
        const size_t next = 20 + json_length; // at most length, see above
        if (length - next >= 8 && read_u32(data + next + 4) == GLB_CHUNK_BIN) {
            // a chunk cut short keeps what is there: a buffer that reaches past it fails and says so
            bin = data + next + 8;
            bin_size = std::min<size_t>(read_u32(data + next), length - next - 8);
        }
    }

    json_t doc;
    std::string json_error;
    if (!json_parse(json_text, json_size, &doc, &json_error)) {
        *error = "not valid JSON, " + json_error;
        return false;
    }
    if (!doc.is_object() || !doc["asset"]["version"].is_string()) {
        *error = "not a glTF file, it has no asset.version";
        return false;
    }
    const std::string &version = doc["asset"]["version"].string;
    if (version.compare(0, 2, "2.") != 0) {
        *error = "glTF " + version + " is not supported, only glTF 2";
        return false;
    }
    const json_t &min_version = doc["asset"]["minVersion"];
    if (min_version.is_string() && min_version.string != "2.0") {
        *error = "the file needs glTF " + min_version.string + ", only glTF 2.0 is supported";
        return false;
    }

    reader_t reader(doc, directory, bin, bin_size, warnings, error, max_triangles, animation);

    // extensions a file can't be read without: those OpenRast reads, those it can show the model without (saying
    // what is left out), and the others: compressed meshes, for example, can't be shown at all
    const json_t &required = doc["extensionsRequired"];
    for (size_t i = 0; i < required.size(); ++i) {
        if (!required[i].is_string()) continue; // names nothing
        const std::string &extension = required[i].string;
        if (extension == "KHR_mesh_quantization" || extension == "KHR_texture_transform" || extension == "EXT_mesh_gpu_instancing" ||
            extension == "KHR_materials_pbrSpecularGlossiness" || extension == "KHR_materials_emissive_strength" || extension == "KHR_materials_unlit" ||
            extension == "EXT_texture_webp") {
            continue;
        }
        if (extension.compare(0, 14, "KHR_materials_") == 0) {
            reader.warn("the material extension " + extension + " is left out");
        } else if (extension == "KHR_lights_punctual" || extension == "EXT_lights_image_based") {
            reader.warn("the lights of the file (" + extension + ") are left out, OpenRast lights the model itself");
        } else if (extension == "KHR_texture_basisu" || extension == "EXT_texture_avif") {
            reader.warn("the textures in " + extension + " are left out, OpenRast reads PNG, JPEG and WebP");
        } else if (extension == "KHR_xmp_json_ld" || extension == "KHR_animation_pointer") {
            continue; // metadata and animation, nothing to see in a still model
        } else {
            return reader.fail("the file needs the glTF extension " + extension + ", which OpenRast doesn't support");
        }
    }

    reader.buffers.resize(doc["buffers"].size());
    std::vector<std::string> material_names;
    reader.add_materials(library, &material_names);
    if (!reader.add_scene()) return false;

    // into the obj_model, whose arrays obj_free() frees
    const building_t &built = reader.out;
    const size_t face_count = built.face_materials.size();
    std::vector<obj_face> faces(face_count);
    bool ok = copy_out(built.vertices, &model->vertices) && copy_out(built.texcoords, &model->texcoords) &&
              copy_out(built.normals, &model->normals) && copy_out(built.corners, &model->corners);
    model->vertex_count = model->vertices ? built.vertices.size() : 0;
    model->texcoords_count = model->texcoords ? built.texcoords.size() : 0;
    model->normals_count = model->normals ? built.normals.size() : 0;
    model->corner_count = model->corners ? built.corners.size() : 0;
    if (ok) {
        for (size_t f = 0; f < face_count; ++f) faces[f] = {model->corners + f * 3, 3, built.face_materials[f]};
        ok = copy_out(faces, &model->faces);
        model->face_count = model->faces ? face_count : 0;
    }
    if (ok && !material_names.empty()) {
        model->material_names = static_cast<char **>(std::calloc(material_names.size(), sizeof(char *)));
        ok = model->material_names != nullptr;
        for (size_t i = 0; ok && i < material_names.size(); ++i) {
            model->material_names[i] = static_cast<char *>(std::malloc(material_names[i].size() + 1));
            if (!model->material_names[i]) {
                ok = false;
                break;
            }
            std::memcpy(model->material_names[i], material_names[i].c_str(), material_names[i].size() + 1);
            model->material_name_count = i + 1;
        }
    }
    if (!ok) {
        *error = "out of memory while reading the glTF file";
        return false;
    }
    return true;
}

} // namespace

bool gltf_parse(const uint8_t *data, const size_t size, const std::string &directory, obj_model *model, material_library_t *library,
                std::vector<std::string> *warnings, std::string *error, const size_t max_triangles, animation_t *animation) {
    std::memset(model, 0, sizeof(*model));
    *library = material_library_t{};
    if (animation) *animation = animation_t{};
    error->clear();
    bool ok = false;
    try {
        ok = parse(data, size, directory, model, library, warnings, error, std::min(max_triangles, GLTF_MAX_TRIANGLES), animation);
    } catch (const std::bad_alloc &) {
        *error = "out of memory while reading the glTF file";
    } catch (const std::length_error &) {
        *error = "out of memory while reading the glTF file";
    }
    if (!ok) {
        *library = material_library_t{};
        if (animation) *animation = animation_t{};
    }
    return ok;
}

bool gltf_load(const char *path, obj_model *model, material_library_t *library, std::vector<std::string> *warnings, std::string *error, animation_t *animation) {
    std::memset(model, 0, sizeof(*model));
    *library = material_library_t{};
    if (animation) *animation = animation_t{};
    std::vector<uint8_t> bytes;
    try {
        if (!read_file(path, &bytes)) {
            *error = std::string("could not read ") + path;
            return false;
        }
    } catch (const std::bad_alloc &) {
        *error = "out of memory while reading the glTF file";
        return false;
    }
    return gltf_parse(bytes.data(), bytes.size(), directory_of(path), model, library, warnings, error, GLTF_MAX_TRIANGLES, animation);
}

} // namespace openrast
