/**
 * @file
 * @brief animation tests: what clips say between their keys, poses of random models with nodes, skins and morph targets against a
 *        second implementation in double that moves every corner of every triangle on its own, the same bits for any number of
 *        threads, clips read from files, and files with broken skins, targets and clips
 */

#include "gltf_doc.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include "../src/render/animation.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/renderer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------------- the reference

/**
 * @brief where the three axes and the origin of a space are, seen from another one
 */
struct space_t {
    vec3d_t x = {1.0, 0.0, 0.0}, y = {0.0, 1.0, 0.0}, z = {0.0, 0.0, 1.0}, origin = {0.0, 0.0, 0.0};

    vec3d_t direction(const vec3d_t v) const { return x * v.x + y * v.y + z * v.z; }
    vec3d_t point(const vec3d_t p) const { return direction(p) + origin; }
    bool mirrors() const { return dot(cross(x, y), z) < 0.0; }
};

space_t operator*(const space_t &a, const space_t &b) {
    return {a.direction(b.x), a.direction(b.y), a.direction(b.z), a.point(b.origin)};
}

/**
 * @brief a size, then a turn, then a way
 */
struct placing_t {
    vec3d_t move = {0.0, 0.0, 0.0};
    double turn[4] = {0.0, 0.0, 0.0, 1.0}; // a quaternion of any length
    vec3d_t size = {1.0, 1.0, 1.0};

    space_t space() const {
        const double length = std::sqrt(turn[0] * turn[0] + turn[1] * turn[1] + turn[2] * turn[2] + turn[3] * turn[3]);
        const vec3d_t axis = vec3d_t{turn[0], turn[1], turn[2]} * (1.0 / length);
        const double w = turn[3] / length;
        const auto turned = [&](const vec3d_t v) {
            const vec3d_t c = cross(axis, v) * 2.0;
            return v + c * w + cross(axis, c);
        };
        return {turned({size.x, 0.0, 0.0}), turned({0.0, size.y, 0.0}), turned({0.0, 0.0, size.z}), move};
    }
};

struct bent_t {
    std::vector<vec3d_t> positions, normals; // per vertex how far it goes, none = not at all
};

struct primitive_t {
    std::vector<vec3d_t> positions, normals; // without normals it is flat
    std::vector<uint32_t> triangles;
    std::vector<bent_t> targets;
    std::vector<std::vector<std::pair<uint32_t, double>>> bones; // per vertex: a joint of the skin, and how much it follows it
};

struct model_node_t {
    int parent = -1;
    placing_t rest;
    bool fixed = false; // the file has a matrix for it
    int mesh = -1, skin = -1;
    std::vector<double> weights;       // none = those of the mesh
    std::vector<placing_t> instances;
};

struct model_mesh_t {
    std::vector<primitive_t> primitives;
    std::vector<double> weights;
};

struct model_skin_t {
    std::vector<uint32_t> joints;
    std::vector<placing_t> inverse_bind; // none = they do nothing
};

/**
 * @brief a corner of a triangle where it belongs
 */
struct corner_at_t {
    vec3d_t position, normal;
    double blur;        // how far off its position may be, from the size of the numbers it is made of
    double normal_blur; // the same for its normal
    space_t space;      // of its vertex
    vec3d_t own_normal; // what its space makes of its normal in the file, or of that of its triangle when there is none
    double own_blur;
};

struct model_t {
    std::vector<model_node_t> nodes; // parents first
    std::vector<model_mesh_t> meshes;
    std::vector<model_skin_t> skins;

    /**
     * @brief the nodes as a walk through the tree finds them: a node, then all below its first child, and so on
     */
    std::vector<size_t> in_order() const {
        std::vector<size_t> order;
        const std::function<void(int)> walk = [&](const int parent) {
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (nodes[i].parent != parent) continue;
                order.push_back(i);
                walk(static_cast<int>(i));
            }
        };
        walk(-1);
        return order;
    }

    size_t target_count(const size_t mesh) const {
        size_t count = 0;
        for (const primitive_t &p : meshes[mesh].primitives) count = std::max(count, p.targets.size());
        return count;
    }

    std::vector<double> weights_of(const model_node_t &node) const {
        if (node.mesh < 0) return {};
        const size_t mesh = static_cast<size_t>(node.mesh);
        std::vector<double> weights = node.weights.empty() ? meshes[mesh].weights : node.weights;
        weights.resize(target_count(mesh), 0.0);
        return weights;
    }
};

/**
 * @brief where everything is at some moment
 */
struct moment_t {
    std::vector<placing_t> nodes;
    std::vector<std::vector<double>> weights;
};

moment_t rest_of(const model_t &model) {
    moment_t at;
    for (const model_node_t &node : model.nodes) {
        at.nodes.push_back(node.rest);
        at.weights.push_back(model.weights_of(node));
    }
    return at;
}

/**
 * @brief all corners of all triangles of a model in a pose, in the order the loader has them
 * @param mirrored per triangle whether it is wound the other way round
 */
std::vector<corner_at_t> corners_of(const model_t &model, const moment_t &at, std::vector<bool> *mirrored) {
    std::vector<space_t> spaces;
    for (size_t i = 0; i < model.nodes.size(); ++i) {
        const model_node_t &node = model.nodes[i];
        const space_t own = (node.fixed ? node.rest : at.nodes[i]).space();
        spaces.push_back(node.parent < 0 ? own : spaces[static_cast<size_t>(node.parent)] * own);
    }

    std::vector<corner_at_t> corners;
    mirrored->clear();
    for (const size_t n : model.in_order()) {
        const model_node_t &node = model.nodes[n];
        if (node.mesh < 0) continue;
        std::vector<space_t> bones;
        size_t mirrors = 0;
        if (node.skin >= 0 && node.instances.empty()) {
            const model_skin_t &skin = model.skins[static_cast<size_t>(node.skin)];
            for (size_t j = 0; j < skin.joints.size(); ++j) {
                bones.push_back(skin.inverse_bind.empty() ? spaces[skin.joints[j]] : spaces[skin.joints[j]] * skin.inverse_bind[j].space());
                mirrors += bones.back().mirrors();
            }
        }
        for (size_t instance = 0; instance < std::max<size_t>(node.instances.size(), 1); ++instance) {
            const space_t whole = node.instances.empty() ? spaces[n] : spaces[n] * node.instances[instance].space();
            for (const primitive_t &p : model.meshes[static_cast<size_t>(node.mesh)].primitives) {
                const bool skinned = !bones.empty() && !p.bones.empty();
                const bool turned = skinned ? mirrors * 2 > bones.size() : whole.mirrors();
                // flat is the normal of the triangle in the file, the only one its corners have when there are none
                const auto place = [&](const uint32_t v, const vec3d_t &flat) {
                    vec3d_t position = p.positions[v], normal = p.normals.empty() ? flat : p.normals[v];
                    double size = std::sqrt(dot(position, position));
                    for (size_t t = 0; t < p.targets.size(); ++t) {
                        const double weight = at.weights[n][t];
                        if (!p.targets[t].positions.empty()) {
                            position = position + p.targets[t].positions[v] * weight;
                            size += std::fabs(weight) * std::sqrt(dot(p.targets[t].positions[v], p.targets[t].positions[v]));
                        }
                        if (!p.targets[t].normals.empty() && !p.normals.empty()) normal = normal + p.targets[t].normals[v] * weight;
                    }
                    // the average of its bones, each as much as it follows it
                    space_t space = whole;
                    double largest = 0.0, reach = 0.0;
                    const auto count = [&](const space_t &s, const double weight) {
                        const double scale = std::sqrt(dot(s.x, s.x) + dot(s.y, s.y) + dot(s.z, s.z));
                        largest += weight * scale;
                        reach += weight * (scale * size + std::sqrt(dot(s.origin, s.origin)));
                    };
                    if (skinned) {
                        space = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
                        double all = 0.0;
                        for (const std::pair<uint32_t, double> &b : p.bones[v]) all += b.second;
                        for (const std::pair<uint32_t, double> &b : p.bones[v]) {
                            const space_t &bone = bones[b.first];
                            const double weight = b.second / all;
                            space = {space.x + bone.x * weight, space.y + bone.y * weight, space.z + bone.z * weight, space.origin + bone.origin * weight};
                            count(bone, weight);
                        }
                    } else {
                        count(whole, 1.0);
                    }
                    // a normal is at right angles to two directions along the surface, and stays that
                    normal = unit(normal);
                    const vec3d_t along = unit(cross(normal, std::fabs(normal.x) < 0.7 ? vec3d_t{1.0, 0.0, 0.0} : vec3d_t{0.0, 1.0, 0.0}));
                    const vec3d_t bent = cross(space.direction(along), space.direction(cross(normal, along))) * (turned ? -1.0 : 1.0);
                    const double length = std::sqrt(dot(bent, bent));
                    const double blur = 1e-6 * std::max(largest * largest / length, 3.0);
                    return corner_at_t{space.point(position), bent * (1.0 / length), 1e-6 * reach, blur, space, bent * (1.0 / length), blur};
                };
                for (size_t t = 0; t < p.triangles.size(); t += 3) {
                    corner_at_t c[3];
                    const vec3d_t &first = p.positions[p.triangles[t]];
                    const vec3d_t flat = unit(cross(p.positions[p.triangles[t + 1]] - first, p.positions[p.triangles[t + 2]] - first));
                    for (size_t k = 0; k < 3; ++k) c[k] = place(p.triangles[t + k], flat);
                    if (turned) std::swap(c[1], c[2]);
                    if (p.normals.empty()) {
                        // the corners say how it lies
                        const vec3d_t e1 = c[1].position - c[0].position, e2 = c[2].position - c[0].position, across = cross(e1, e2);
                        const double area = std::sqrt(dot(across, across));
                        const double blur = 4.0 * std::max({c[0].blur, c[1].blur, c[2].blur}) * std::sqrt(std::max(dot(e1, e1), dot(e2, e2))) / area + 1e-6;
                        for (corner_at_t &corner : c) {
                            corner.normal = across * (1.0 / area);
                            corner.normal_blur = blur;
                        }
                    }
                    corners.insert(corners.end(), c, c + 3);
                    mirrored->push_back(turned);
                }
            }
        }
    }
    return corners;
}

// ------------------------------------------------------------------------------------------------- models and files

std::string number(const double v) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.17g", v);
    return text;
}

std::string numbers(const std::vector<double> &values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) out += (i ? "," : "") + number(values[i]);
    return out + "]";
}

std::vector<double> matrix_of(const space_t &s) {
    return {s.x.x, s.x.y, s.x.z, 0.0, s.y.x, s.y.y, s.y.z, 0.0, s.z.x, s.z.y, s.z.z, 0.0, s.origin.x, s.origin.y, s.origin.z, 1.0};
}

/**
 * @brief an accessor of points, a sparse one lists only those that aren't 0
 */
size_t points(doc_t *d, const std::vector<vec3d_t> &values, const bool sparse = false) {
    std::vector<float> all, listed;
    std::vector<uint16_t> which;
    for (size_t i = 0; i < values.size(); ++i) {
        const vec3f_t v = to_float(values[i]);
        all.insert(all.end(), {v.x, v.y, v.z});
        if (v.x == 0.0f && v.y == 0.0f && v.z == 0.0f) continue;
        listed.insert(listed.end(), {v.x, v.y, v.z});
        which.push_back(static_cast<uint16_t>(i));
    }
    if (!sparse || which.empty()) return d->floats(all, "VEC3");
    const size_t indices = d->view_of(which), elements = d->view_of(listed);
    d->accessors.push_back("{\"componentType\":5126,\"count\":" + text_of(values.size()) + ",\"type\":\"VEC3\",\"sparse\":{\"count\":" + text_of(which.size()) +
                           ",\"indices\":{\"bufferView\":" + text_of(indices) + ",\"componentType\":5123},\"values\":{\"bufferView\":" + text_of(elements) + "}}}");
    return d->accessors.size() - 1;
}

/**
 * @brief JOINTS_n and WEIGHTS_n, 4 bones each, in one of the types a file can have them in
 */
std::string bones_json(doc_t *d, const primitive_t &p, std::mt19937 &rng) {
    size_t most = 0;
    for (const auto &bones : p.bones) most = std::max(most, bones.size());
    std::string json;
    for (size_t set = 0; set * 4 < most; ++set) {
        std::vector<uint8_t> small_joints, small_weights;
        std::vector<uint16_t> joints, weights;
        std::vector<float> floats;
        for (const auto &bones : p.bones) {
            for (size_t k = set * 4; k < set * 4 + 4; ++k) {
                // what no bone needs can name any joint
                const std::pair<uint32_t, double> b = k < bones.size() ? bones[k] : std::pair<uint32_t, double>{rng() % 200, 0.0};
                joints.push_back(static_cast<uint16_t>(b.first));
                small_joints.push_back(static_cast<uint8_t>(b.first));
                floats.push_back(static_cast<float>(b.second));
                weights.push_back(static_cast<uint16_t>(std::lround(b.second * 65535.0)));
                small_weights.push_back(static_cast<uint8_t>(std::lround(b.second * 255.0)));
            }
        }
        const size_t count = p.bones.size();
        const size_t j = rng() % 2 ? d->accessor(d->view_of(joints), 0, 5123, count, "VEC4") : d->accessor(d->view_of(small_joints), 0, 5121, count, "VEC4");
        const uint32_t type = rng() % 3;
        const size_t w = type == 0 ? d->floats(floats, "VEC4") : type == 1 ? d->accessor(d->view_of(weights), 0, 5123, count, "VEC4", true)
                                                                           : d->accessor(d->view_of(small_weights), 0, 5121, count, "VEC4", true);
        json += ",\"JOINTS_" + text_of(set) + "\":" + text_of(j) + ",\"WEIGHTS_" + text_of(set) + "\":" + text_of(w);
    }
    return json;
}

/**
 * @brief a model as a glTF file, its nodes in any order. they are called n0, n1 and so on
 * @param textured gives the vertices texture coordinates, and everything the first material
 */
doc_t file_of(const model_t &model, std::mt19937 &rng, const bool textured) {
    doc_t d;
    for (const model_mesh_t &mesh : model.meshes) {
        std::string json = "{\"weights\":" + numbers(mesh.weights) + ",\"primitives\":[";
        for (size_t i = 0; i < mesh.primitives.size(); ++i) {
            const primitive_t &p = mesh.primitives[i];
            json += std::string(i ? "," : "") + "{\"attributes\":{\"POSITION\":" + text_of(points(&d, p.positions));
            if (!p.normals.empty()) json += ",\"NORMAL\":" + text_of(points(&d, p.normals));
            if (textured) {
                std::vector<float> uvs;
                for (const vec3d_t &v : p.positions) uvs.insert(uvs.end(), {static_cast<float>(v.x + 0.3 * v.z), static_cast<float>(v.y - 0.2 * v.x)});
                json += ",\"TEXCOORD_0\":" + text_of(d.floats(uvs, "VEC2"));
            }
            json += bones_json(&d, p, rng) + "},\"indices\":" + text_of(d.accessor(d.view_of(p.triangles), 0, 5125, p.triangles.size(), "SCALAR"));
            if (textured) json += ",\"material\":0";
            for (size_t t = 0; t < p.targets.size(); ++t) {
                json += t ? ",{" : ",\"targets\":[{";
                if (!p.targets[t].positions.empty()) json += "\"POSITION\":" + text_of(points(&d, p.targets[t].positions, rng() % 2));
                if (!p.targets[t].normals.empty()) json += std::string(p.targets[t].positions.empty() ? "" : ",") + "\"NORMAL\":" + text_of(points(&d, p.targets[t].normals, rng() % 2));
                json += t + 1 == p.targets.size() ? "}]" : "}";
            }
            json += "}";
        }
        d.meshes.push_back(json + "]}");
    }

    std::vector<size_t> place(model.nodes.size()); // where a node is in the file
    std::iota(place.begin(), place.end(), size_t{0});
    std::shuffle(place.begin(), place.end(), rng);
    const auto below = [&](const int parent) {
        std::string list;
        for (size_t i = 0; i < model.nodes.size(); ++i) {
            if (model.nodes[i].parent == parent) list += (list.empty() ? "" : ",") + text_of(place[i]);
        }
        return "[" + list + "]";
    };
    d.nodes.resize(model.nodes.size());
    for (size_t i = 0; i < model.nodes.size(); ++i) {
        const model_node_t &node = model.nodes[i];
        const auto three = [](const vec3d_t v) { return numbers({v.x, v.y, v.z}); };
        const auto four = [](const double (&q)[4]) { return numbers({q[0], q[1], q[2], q[3]}); };
        std::string json = "{\"name\":\"n" + text_of(i) + "\",\"children\":" + below(static_cast<int>(i));
        if (node.fixed) json += ",\"matrix\":" + numbers(matrix_of(node.rest.space()));
        else json += ",\"translation\":" + three(node.rest.move) + ",\"rotation\":" + four(node.rest.turn) + ",\"scale\":" + three(node.rest.size);
        if (node.mesh >= 0) json += ",\"mesh\":" + std::to_string(node.mesh);
        if (node.skin >= 0) json += ",\"skin\":" + std::to_string(node.skin);
        if (!node.weights.empty()) json += ",\"weights\":" + numbers(node.weights);
        if (!node.instances.empty()) {
            std::vector<vec3d_t> moves, sizes;
            std::vector<float> turns;
            for (const placing_t &p : node.instances) {
                moves.push_back(p.move);
                sizes.push_back(p.size);
                for (const double q : p.turn) turns.push_back(static_cast<float>(q));
            }
            json += ",\"extensions\":{\"EXT_mesh_gpu_instancing\":{\"attributes\":{\"TRANSLATION\":" + text_of(points(&d, moves)) + ",\"ROTATION\":" +
                    text_of(d.floats(turns, "VEC4")) + ",\"SCALE\":" + text_of(points(&d, sizes)) + "}}}";
        }
        d.nodes[place[i]] = json + "}";
    }
    d.scenes = "[{\"nodes\":" + below(-1) + "}]";

    for (const model_skin_t &skin : model.skins) {
        std::string json = "{\"joints\":[";
        for (size_t j = 0; j < skin.joints.size(); ++j) json += (j ? "," : "") + text_of(place[skin.joints[j]]);
        json += "]";
        if (!skin.inverse_bind.empty()) {
            std::vector<float> matrices;
            for (const placing_t &p : skin.inverse_bind) {
                for (const double v : matrix_of(p.space())) matrices.push_back(static_cast<float>(v));
            }
            json += ",\"inverseBindMatrices\":" + text_of(d.floats(matrices, "MAT4"));
        }
        d.skins.push_back(json + "}");
    }
    if (textured) d.materials = {"{}"};
    // something has to move, or the loader leaves the animation out
    const size_t times = d.floats({0.0f, 1.0f}, "SCALAR"), values = d.floats({0, 0, 0, 1, 1, 1}, "VEC3");
    d.animations.push_back("{\"name\":\"go\",\"samplers\":[{\"input\":" + text_of(times) + ",\"output\":" + text_of(values) +
                           "}],\"channels\":[{\"sampler\":0,\"target\":{\"node\":" + text_of(place[0]) + ",\"path\":\"translation\"}}]}");
    return d;
}

double random_number(std::mt19937 &rng, const double least, const double most) {
    // no more digits than a float has, the files can't have them either
    return static_cast<double>(static_cast<float>(std::uniform_real_distribution<double>(least, most)(rng)));
}

vec3d_t random_point(std::mt19937 &rng, const double reach) {
    return {random_number(rng, -reach, reach), random_number(rng, -reach, reach), random_number(rng, -reach, reach)};
}

placing_t random_placing(std::mt19937 &rng, const double reach) {
    placing_t p;
    p.move = random_point(rng, reach);
    const double length = random_number(rng, 0.5, 2.0);
    std::normal_distribution<double> normal;
    for (double &q : p.turn) q = static_cast<double>(static_cast<float>(normal(rng) * length + 0.01));
    p.size = {random_number(rng, 0.4, 1.8), random_number(rng, 0.4, 1.8), random_number(rng, 0.4, 1.8)};
    if (rng() % 6 == 0) p.size.y = -p.size.y;
    return p;
}

/**
 * @brief a wavy patch somewhere, its normals fit to it
 * @param columns, rows squares of two triangles
 */
primitive_t random_patch(std::mt19937 &rng, const uint32_t columns, const uint32_t rows, const bool normals) {
    primitive_t p;
    placing_t anywhere = random_placing(rng, 1.0);
    anywhere.size = {1.0, 1.0, 1.0};
    const space_t at = anywhere.space();
    const double a = random_number(rng, 0.05, 0.3), b = random_number(rng, 1.0, 4.0), c = random_number(rng, 1.0, 4.0);
    for (uint32_t row = 0; row <= rows; ++row) {
        for (uint32_t column = 0; column <= columns; ++column) {
            const double x = 2.0 * column / columns - 1.0, y = 2.0 * row / rows - 1.0;
            p.positions.push_back(to_double(to_float(at.point({x, y, a * std::sin(b * x) * std::cos(c * y)}))));
            const vec3d_t n = {-a * b * std::cos(b * x) * std::cos(c * y), a * c * std::sin(b * x) * std::sin(c * y), 1.0};
            if (normals) p.normals.push_back(to_double(to_float(at.direction(unit(n)))));
        }
    }
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t column = 0; column < columns; ++column) {
            const uint32_t v = row * (columns + 1) + column;
            p.triangles.insert(p.triangles.end(), {v, v + 1, v + columns + 2, v, v + columns + 2, v + columns + 1});
        }
    }
    return p;
}

/**
 * @param size how many squares a patch has along its sides at most
 */
model_t random_model(std::mt19937 &rng, const uint32_t size) {
    const auto chance = [&](const uint32_t percent) { return rng() % 100 < percent; };
    model_t model;
    const size_t node_count = 1 + rng() % 8, joints = 1 + rng() % node_count;
    const bool skins = chance(60);
    for (size_t m = 0; m < 1 + rng() % 3; ++m) {
        model_mesh_t mesh;
        const size_t targets = chance(50) ? 1 + rng() % 3 : 0;
        for (size_t t = 0; t < targets && chance(80); ++t) mesh.weights.push_back(random_number(rng, -0.3, 1.0));
        for (size_t i = 0; i < 1 + rng() % 2; ++i) {
            primitive_t p = random_patch(rng, 1 + rng() % size, 1 + rng() % size, chance(70));
            for (size_t t = 0; t < targets; ++t) {
                bent_t target;
                const bool everywhere = chance(30);
                for (size_t v = 0; v < p.positions.size() && !(t == 1 && chance(5)); ++v) {
                    const bool changes = everywhere || chance(30);
                    target.positions.push_back(changes ? random_point(rng, 0.1) : vec3d_t{0.0, 0.0, 0.0});
                    target.normals.push_back(changes ? random_point(rng, 0.2) : vec3d_t{0.0, 0.0, 0.0});
                }
                target.positions.resize(target.positions.empty() ? 0 : p.positions.size());
                target.normals.resize(target.normals.empty() ? 0 : p.positions.size());
                if (chance(30) || p.normals.empty()) target.normals.clear();
                p.targets.push_back(target);
            }
            // most vertices follow a few bones, those of some primitives more than are kept
            const uint32_t most = chance(20) ? 16 : 1 + rng() % 4;
            for (size_t v = 0; v < p.positions.size() && skins && !(i == 1 && p.bones.empty() && chance(20)); ++v) {
                std::vector<std::pair<uint32_t, double>> bones;
                for (size_t k = 0; k < 1 + rng() % most; ++k) bones.push_back({rng() % joints, (1 + rng() % 255) / 255.0});
                p.bones.push_back(bones);
            }
            if (p.bones.size() != p.positions.size()) p.bones.clear();
            mesh.primitives.push_back(p);
        }
        model.meshes.push_back(mesh);
    }
    for (size_t s = 0; s < 1 + rng() % 2 && skins; ++s) {
        model_skin_t skin;
        std::vector<uint32_t> all(node_count);
        std::iota(all.begin(), all.end(), 0u);
        std::shuffle(all.begin(), all.end(), rng);
        skin.joints.assign(all.begin(), all.begin() + static_cast<ptrdiff_t>(joints));
        for (size_t j = 0; j < joints && !(j == 0 && chance(20)); ++j) skin.inverse_bind.push_back(random_placing(rng, 0.5));
        if (skin.inverse_bind.size() != joints) skin.inverse_bind.clear();
        model.skins.push_back(skin);
    }
    for (size_t n = 0; n < node_count; ++n) {
        model_node_t node;
        if (n > 0 && chance(75)) node.parent = static_cast<int>(rng() % n);
        node.rest = random_placing(rng, 1.0);
        node.fixed = n > 0 && chance(20);
        if (n == 0 || chance(70)) node.mesh = static_cast<int>(rng() % model.meshes.size());
        if (skins && node.mesh >= 0 && chance(70)) node.skin = static_cast<int>(rng() % model.skins.size());
        if (node.mesh >= 0 && chance(40)) {
            for (size_t t = 0; t < model.target_count(static_cast<size_t>(node.mesh)); ++t) node.weights.push_back(random_number(rng, -0.3, 1.0));
        }
        for (size_t i = 0; i < 1 + rng() % 3 && node.mesh >= 0 && node.skin < 0 && (i > 0 || chance(20)); ++i) node.instances.push_back(random_placing(rng, 1.0));
        model.nodes.push_back(node);
    }
    return model;
}

/**
 * @brief the strongest 8 bones of every vertex, the loader drops the others
 */
model_t strongest_bones(model_t model) {
    for (model_mesh_t &mesh : model.meshes) {
        for (primitive_t &p : mesh.primitives) {
            for (auto &bones : p.bones) {
                std::stable_sort(bones.begin(), bones.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
                if (bones.size() > 8) bones.resize(8);
            }
        }
    }
    return model;
}

/**
 * @brief std::max() that doesn't lose what isn't a number
 */
void raise(double *worst, const double off) {
    *worst = std::max(*worst, std::isfinite(off) ? off : INFINITY);
}

/**
 * @brief how far meshes are from where they should be, as parts of what is allowed
 */
struct deviation_t {
    double positions = 0.0, normals = 0.0, faces = 0.0, tangents = 0.0;
    size_t corners = 0, skipped = 0, broken = 0, wrong_hands = 0;

    void add(double *worst, const double off, const double allowed) {
        ++corners;
        // where hardly anything is left of a direction, rounding decides where it points
        if (allowed > 0.05) ++skipped;
        else raise(worst, off / allowed);
    }
};

double distance(const vec3f_t a, const vec3d_t b) {
    const vec3d_t d = to_double(a) - b;
    return std::sqrt(dot(d, d));
}

/**
 * @param animation the mesh was built with it, null = without
 * @param mirrored per triangle whether it is wound the other way round
 */
void compare(const mesh_t &mesh, const animation_t *animation, const std::vector<corner_at_t> &expected, const std::vector<bool> &mirrored, deviation_t *worst) {
    if (mesh.indexes.size() != expected.size() || mesh.face_normals.size() * 3 != expected.size() || mesh.normals.size() != mesh.positions.size()) {
        ++worst->broken;
        return;
    }
    for (size_t t = 0; t < mesh.triangle_count(); ++t) {
        corner_at_t c[3] = {expected[t * 3], expected[t * 3 + 1], expected[t * 3 + 2]};
        const uint32_t *v = &mesh.indexes[t * 3];
        // mesh_build() turns triangles to the side their normals are on. a bent shape can have some that weren't
        if (!animation && distance(mesh.positions[v[1]], c[2].position) < distance(mesh.positions[v[1]], c[1].position)) std::swap(c[1], c[2]);
        for (size_t k = 0; k < 3; ++k) {
            const vec3f_t n = mesh.normals[v[k]];
            ++worst->corners;
            raise(&worst->positions, distance(mesh.positions[v[k]], c[k].position) / c[k].blur);
            worst->add(&worst->normals, distance(n, c[k].normal), c[k].normal_blur);
            if (!animation || mesh.tangents.empty()) continue;

            // where the texture goes to, at right angles to the normal. where the shape bends and is flat, first to the one the corner would
            // have if it moved on its own. the less is left of it, the more rounding matters
            const vec4f_t &before = animation->tangents[v[k]], &after = mesh.tangents[v[k]];
            const vec3d_t tangent = unit(c[k].space.direction({before.x, before.y, before.z})), own = tangent - c[k].own_normal * dot(c[k].own_normal, tangent);
            const vec3d_t across = unit(own) - c[k].normal * dot(c[k].normal, unit(own));
            const double own_blur = c[k].own_blur / std::sqrt(dot(own, own));
            worst->add(&worst->tangents, distance({after.x, after.y, after.z}, unit(across)), 4.0 * (own_blur + c[k].normal_blur) / std::sqrt(dot(across, across)));
            // it still points to the side of the texture that goes up
            worst->wrong_hands += after.w != (mirrored[t] ? -before.w : before.w);
        }
        const vec3d_t e1 = c[1].position - c[0].position, e2 = c[2].position - c[0].position, up = cross(e1, e2);
        const double area = std::sqrt(dot(up, up)), longest = std::sqrt(std::max(dot(e1, e1), dot(e2, e2)));
        worst->add(&worst->faces, distance(mesh.face_normals[t], up * (1.0 / area)), 4.0 * std::max({c[0].blur, c[1].blur, c[2].blur}) * longest / area + 1e-6 * longest * longest / area);
    }
}

/**
 * @brief the same moment for the library
 */
pose_t pose_of(const animation_t &animation, const model_t &model, const moment_t &at) {
    pose_t pose = animation_rest(animation);
    for (size_t i = 0; i < model.nodes.size(); ++i) {
        const uint32_t number = animation.find_node("n" + text_of(i));
        CHECK(number != ANIMATION_NONE, "node n%zu is missing", i);
        if (number == ANIMATION_NONE) continue;
        const placing_t &p = at.nodes[i];
        pose.nodes[number] = {to_float(p.move), {static_cast<float>(p.turn[0]), static_cast<float>(p.turn[1]), static_cast<float>(p.turn[2]), static_cast<float>(p.turn[3])}, to_float(p.size)};
        for (size_t w = 0; w < at.weights[i].size(); ++w) pose.weights[animation.nodes[number].first_weight + w] = static_cast<float>(at.weights[i][w]);
    }
    return pose;
}

moment_t random_moment(const model_t &model, std::mt19937 &rng) {
    moment_t at = rest_of(model);
    for (placing_t &p : at.nodes) p = random_placing(rng, 1.0);
    for (std::vector<double> &weights : at.weights) {
        for (double &w : weights) w = rng() % 4 == 0 ? 0.0 : random_number(rng, -0.5, 1.5);
    }
    return at;
}

/**
 * @brief a mesh with everything it needs to move
 */
struct moving_t {
    loaded_t file;
    mesh_t mesh;
    animation_t animation; // that of mesh
    bool ok = false;

    /**
     * @param textured gives the first material a normal map
     * @param holes gives it a texture with holes
     */
    moving_t(const std::string &bytes, const bool moves, const bool textured, const bool holes = false) {
        file.moves = moves;
        file.load(bytes);
        if (!file.ok) return;
        if (holes && !file.library.materials.empty()) {
            image_t image;
            image.width = image.height = 4;
            for (uint32_t i = 0; i < 16; ++i) image.pixels.push_back(i % 5 == 0 ? 0x00FFFFFFu : WHITE);
            file.library.images.push_back(image);
            file.library.image_paths.push_back("holes");
            file.library.materials[0].image = static_cast<int>(file.library.images.size()) - 1;
            file.library.materials[0].alpha_cutoff = 0.5f;
        }
        if (textured && !file.library.materials.empty()) {
            image_t image;
            image.width = image.height = 4;
            image.pixels.assign(16, 0xFF8080FFu);
            file.library.images.push_back(image);
            file.library.image_paths.push_back("normals");
            file.library.materials[0].normal_image = static_cast<int>(file.library.images.size()) - 1;
        }
        animation = file.animation;
        ok = mesh_build(&file.model, &file.library, MESH_DEFAULT_CREASE_ANGLE, &mesh, moves ? &animation : nullptr);
    }
};

bool same_meshes(const mesh_t &a, const mesh_t &b) {
    const auto same = [](const auto &u, const auto &v) { return u.size() == v.size() && (u.empty() || std::memcmp(u.data(), v.data(), u.size() * sizeof(u[0])) == 0); };
    return same(a.positions, b.positions) && same(a.normals, b.normals) && same(a.tangents, b.tangents) && same(a.face_normals, b.face_normals) && same(a.indexes, b.indexes);
}

/**
 * @brief random models at rest, loaded with and without everything that moves, then in random poses
 */
void test_poses() {
    std::mt19937 rng(20241);
    deviation_t still, resting, posed;
    size_t skinned = 0, bent = 0, flat = 0, mirrored = 0, tangents = 0, not_back = 0;
    for (int i = 0; i < 400; ++i) {
        const bool textured = i % 3 == 0;
        const model_t model = random_model(rng, i % 50 == 49 ? 45 : 5), kept = strongest_bones(model);
        const std::string bytes = file_of(model, rng, textured).glb();
        const moving_t fixed(bytes, false, textured);
        moving_t moving(bytes, true, textured);
        const loaded_t &file = moving.file;
        CHECK(fixed.ok && moving.ok, "model %d: %s", i, file.error.c_str());
        CHECK(file.warnings.empty() && fixed.file.warnings.empty(), "model %d: %s", i, file.warnings.empty() ? "" : file.warnings[0].c_str());
        CHECK(!moving.animation.empty() && moving.animation.clips.size() == 1, "model %d has no animation", i);
        if (!fixed.ok || !moving.ok || moving.animation.empty()) continue;

        std::vector<bool> turned;
        const std::vector<corner_at_t> at_rest = corners_of(kept, rest_of(kept), &turned);
        compare(fixed.mesh, nullptr, at_rest, turned, &still);
        compare(moving.mesh, &moving.animation, at_rest, turned, &resting);
        const mesh_t rest = moving.mesh;
        for (int k = 0; k < 3; ++k) {
            const moment_t at = random_moment(kept, rng);
            mesh_pose(moving.animation, pose_of(moving.animation, kept, at), &moving.mesh);
            const std::vector<corner_at_t> expected = corners_of(kept, at, &turned);
            compare(moving.mesh, &moving.animation, expected, turned, &posed);
            mirrored += std::find(turned.begin(), turned.end(), true) != turned.end();
        }
        // and back again: nothing of a pose may stay
        mesh_pose(moving.animation, animation_rest(moving.animation), &moving.mesh);
        not_back += !same_meshes(moving.mesh, rest);
        for (const animation_part_t &part : moving.animation.parts) {
            skinned += part.influences > 0;
            bent += part.target_count > 0;
            flat += part.flat && part.bends();
        }
        tangents += !moving.mesh.tangents.empty();
    }
    CHECK(skinned > 200 && bent > 200 && flat > 100 && mirrored > 200 && tangents > 100, "too few of something: %zu skins, %zu morph targets, %zu flat, %zu mirrored, %zu with tangents",
          skinned, bent, flat, mirrored, tangents);
    CHECK(not_back == 0, "%zu of 400 models don't get back to their rest pose", not_back);
    const std::pair<const char *, const deviation_t *> all[] = {{"without animation", &still}, {"at rest", &resting}, {"in poses", &posed}};
    for (const auto &[name, d] : all) {
        CHECK(d->broken == 0, "%s: %zu meshes have other triangles than expected", name, d->broken);
        CHECK(d->positions < 1.0 && d->normals < 1.0 && d->faces < 1.0 && d->tangents < 1.0,
              "%s: positions are %.2f times as far off as allowed, normals %.2f, face normals %.2f, tangents %.2f", name, d->positions, d->normals, d->faces, d->tangents);
        CHECK(d->wrong_hands == 0, "%s: %zu tangents have the wrong handedness", name, d->wrong_hands);
        CHECK(d->skipped * 1000 < d->corners, "%s: %zu of %zu directions can't be tested", name, d->skipped, d->corners);
    }
}

// ------------------------------------------------------------------------------------------------------------ threads

/**
 * @brief the renderer splits the work among its threads: the same bits for any number of them, and as on one thread without it
 */
void test_threads() {
    std::mt19937 rng(77);
    int different = 0, vertices = 0;
    for (int i = 0; i < 12; ++i) {
        model_t model = random_model(rng, 5);
        // some big parts, some small ones: the work is cut into pieces wherever they begin
        for (model_mesh_t &mesh : model.meshes) {
            for (primitive_t &p : mesh.primitives) {
                if (rng() % 2) p = random_patch(rng, 60, 30 + rng() % 30, rng() % 3 > 0);
            }
        }
        for (model_node_t &node : model.nodes) node.weights.clear();
        const moving_t moving(file_of(model, rng, i % 2 == 0).glb(), true, i % 2 == 0);
        CHECK(moving.ok, "threads: model %d: %s", i, moving.file.error.c_str());
        if (!moving.ok) continue;
        vertices += static_cast<int>(moving.mesh.vertex_count());
        const pose_t pose = pose_of(moving.animation, model, random_moment(model, rng));
        mesh_t expected = moving.mesh;
        mesh_pose(moving.animation, pose, &expected);
        for (const unsigned threads : {1u, 2u, 3u, 5u}) {
            renderer_t renderer(threads);
            mesh_t mesh = moving.mesh;
            renderer.pose_mesh(moving.animation, pose, &mesh);
            different += !same_meshes(mesh, expected);
        }
    }
    CHECK(different == 0 && vertices > 50000, "threads: %d of 48 meshes differ, %d vertices", different, vertices);
}

// -------------------------------------------------------------------------------------------------------------- clips

/**
 * @brief a node that moves along a sampler
 * @param width how many numbers a key has
 */
animation_t one_channel(const animation_path_t path, const animation_sampler_t &sampler, const uint32_t width) {
    animation_t animation;
    animation.nodes.resize(2);
    animation.nodes[1].parent = 0;
    if (path == PATH_WEIGHTS) {
        // the weights of the first node come before
        animation.nodes[0].weight_count = 2;
        animation.nodes[1].first_weight = 2;
        animation.nodes[1].weight_count = width;
    }
    animation.weights.assign(2 + width, 0.25f);
    animation.clips.resize(1);
    animation.clips[0].samplers = {{}, sampler};
    animation.clips[0].channels = {{1, 1, path}};
    animation.clips[0].duration = sampler.times.back();
    return animation;
}

/**
 * @brief one of the numbers of a node, as they are in a sampler
 */
float number_of(const pose_t &pose, const animation_path_t path, const uint32_t i) {
    const node_transform_t &n = pose.nodes[1];
    const float three[3][3] = {{n.translation.x, n.translation.y, n.translation.z}, {n.scale.x, n.scale.y, n.scale.z}, {0.0f, 0.0f, 0.0f}};
    const float turn[4] = {n.rotation.x, n.rotation.y, n.rotation.z, n.rotation.w};
    return path == PATH_WEIGHTS ? pose.weights[2 + i] : path == PATH_ROTATION ? turn[i] : three[path == PATH_SCALE][i];
}

/**
 * @brief clips between their keys, before the first and after the last, against the formulas of the glTF specification in double
 */
void test_sampling() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> any(-2.0f, 2.0f);
    double worst = 0.0, worst_turn = 0.0, worst_curve = 0.0;
    int others = 0;
    for (int i = 0; i < 4000; ++i) {
        const animation_path_t path = static_cast<animation_path_t>(rng() % PATH_COUNT);
        const uint32_t width = path == PATH_ROTATION ? 4 : path == PATH_WEIGHTS ? 1 + rng() % 5 : 3;
        animation_sampler_t s;
        s.interpolation = static_cast<interpolation_t>(rng() % 3);
        const size_t keys = 1 + rng() % 6;
        float time = any(rng);
        for (size_t k = 0; k < keys; ++k) {
            s.times.push_back(time);
            // now and then two at the same time: a jump
            if (rng() % 8) time += 0.05f + std::fabs(any(rng));
            for (size_t part = 0; part < (s.interpolation == INTERPOLATION_CUBIC ? 3u : 1u); ++part) {
                vec4f_t q = {any(rng), any(rng), any(rng), any(rng)};
                // turns that are the same or nearly, and one that is the other way around
                if (path == PATH_ROTATION && k > 0 && s.interpolation == INTERPOLATION_LINEAR && rng() % 3 == 0) {
                    const float *before = &s.values[(k - 1) * 4];
                    const float sign = rng() % 2 ? 1.0f : -1.0f, near = std::array<float, 4>{0.0f, 0.003f, 0.03f, 0.1f}[rng() % 4];
                    q = {before[0] * sign + near * q.x, before[1] * sign + near * q.y, before[2] * sign + near * q.z, before[3] * sign + near * q.w};
                }
                const float all[4] = {q.x, q.y, q.z, q.w};
                for (uint32_t n = 0; n < width; ++n) s.values.push_back(n < 4 && path == PATH_ROTATION ? all[n] : any(rng));
            }
        }
        const animation_t animation = one_channel(path, s, width);

        for (int m = 0; m < 6; ++m) {
            const float seconds = m == 0 ? s.times[rng() % keys] : std::uniform_real_distribution<float>(s.times[0] - 0.5f, s.times.back() + 0.5f)(rng);
            pose_t pose = animation_rest(animation);
            animation_sample(animation, 0, seconds, &pose);

            // the last key that isn't after it, and how far it is to the next
            size_t key = 0;
            for (size_t k = 0; k < keys; ++k) {
                if (s.times[k] <= seconds) key = k;
            }
            const double span = key + 1 < keys ? static_cast<double>(s.times[key + 1]) - s.times[key] : 0.0;
            const double u = span > 0.0 && seconds > s.times[key] ? (static_cast<double>(seconds) - s.times[key]) / span : 0.0;
            const auto value = [&](const size_t k, const size_t part, const uint32_t n) {
                return static_cast<double>(s.values[(s.interpolation == INTERPOLATION_CUBIC ? k * 3 + part : k) * width + n]);
            };
            std::vector<double> expected;
            for (uint32_t n = 0; n < width; ++n) {
                const double a = value(key, 1, n);
                if (u == 0.0 || s.interpolation == INTERPOLATION_STEP) {
                    expected.push_back(a);
                } else if (s.interpolation == INTERPOLATION_LINEAR) {
                    expected.push_back(a * (1.0 - u) + value(key + 1, 1, n) * u);
                } else {
                    const double out = span * value(key, 2, n), in = span * value(key + 1, 0, n), b = value(key + 1, 1, n);
                    expected.push_back((2 * u * u * u - 3 * u * u + 1) * a + (u * u * u - 2 * u * u + u) * out + (3 * u * u - 2 * u * u * u) * b + (u * u * u - u * u) * in);
                }
            }
            if (path == PATH_ROTATION) {
                if (u > 0.0 && s.interpolation == INTERPOLATION_LINEAR) {
                    // turned at the same speed all the way, the shorter way
                    double a[4], b[4], length_a = 0.0, length_b = 0.0, cosine = 0.0;
                    for (uint32_t n = 0; n < 4; ++n) {
                        a[n] = value(key, 1, n);
                        b[n] = value(key + 1, 1, n);
                        length_a += a[n] * a[n];
                        length_b += b[n] * b[n];
                    }
                    for (uint32_t n = 0; n < 4; ++n) cosine += (a[n] /= std::sqrt(length_a)) * (b[n] /= std::sqrt(length_b));
                    const double angle = std::acos(std::min(std::fabs(cosine), 1.0)), sine = std::sin(angle);
                    for (uint32_t n = 0; n < 4; ++n) {
                        expected[n] = sine < 1e-9 ? a[n] : (a[n] * std::sin((1.0 - u) * angle) + b[n] * (cosine < 0.0 ? -1.0 : 1.0) * std::sin(u * angle)) / sine;
                    }
                }
                double length = 0.0, found_length = 0.0, same = 0.0;
                for (uint32_t n = 0; n < 4; ++n) {
                    length += expected[n] * expected[n];
                    found_length += std::pow(number_of(pose, path, n), 2.0);
                }
                for (uint32_t n = 0; n < 4; ++n) same += expected[n] / std::sqrt(length) * number_of(pose, path, n) / std::sqrt(found_length);
                // a cubic one can come close to nothing on its way, then its direction is a matter of the last digits
                if (s.interpolation != INTERPOLATION_CUBIC) raise(&worst_turn, 1.0 - std::fabs(same));
                else if (length > 0.01) raise(&worst_curve, 1.0 - std::fabs(same));
            } else {
                for (uint32_t n = 0; n < width; ++n) raise(&worst, std::fabs(expected[n] - number_of(pose, path, n)));
            }

            // nothing else has changed
            pose_t rest = animation_rest(animation);
            node_transform_t &moved = pose.nodes[1];
            if (path == PATH_TRANSLATION) moved.translation = {0.0f, 0.0f, 0.0f};
            if (path == PATH_ROTATION) moved.rotation = {0.0f, 0.0f, 0.0f, 1.0f};
            if (path == PATH_SCALE) moved.scale = {1.0f, 1.0f, 1.0f};
            if (path == PATH_WEIGHTS) std::fill(pose.weights.begin() + 2, pose.weights.end(), 0.25f);
            others += std::memcmp(pose.nodes.data(), rest.nodes.data(), 2 * sizeof(node_transform_t)) != 0 || pose.weights != rest.weights;
        }
    }
    CHECK(worst < 3e-5, "sampling: values are off by %g", worst);
    CHECK(worst_turn < 1e-12 && worst_curve < 1e-9, "sampling: turns are off by %g, those along curves by %g", worst_turn, worst_curve);
    CHECK(others == 0, "sampling: %d times something else has moved too", others);

    // a turn of no length says nothing: the way to the next one is a jump in its middle
    animation_sampler_t nothing;
    nothing.times = {0.0f, 1.0f, 2.0f};
    nothing.values = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    const animation_t jumps = one_channel(PATH_ROTATION, nothing, 4);
    const std::pair<float, vec4f_t> turns[] = {{0.25f, {0, 1, 0, 0}}, {0.75f, {0, 0, 0, 0}}, {1.0f, {0, 0, 0, 0}}, {1.25f, {0, 0, 0, 0}}, {1.75f, {1, 0, 0, 0}}};
    for (const auto &[seconds, turn] : turns) {
        pose_t jumping = animation_rest(jumps);
        animation_sample(jumps, 0, seconds, &jumping);
        CHECK(std::memcmp(&jumping.nodes[1].rotation, &turn, sizeof(turn)) == 0, "sampling: a turn of no length, after %g seconds", seconds);
    }

    // a clip that isn't there, and a pose of something smaller
    animation_sampler_t s;
    s.times = {0.0f};
    s.values = {1.0f, 2.0f, 3.0f};
    const animation_t animation = one_channel(PATH_TRANSLATION, s, 3);
    pose_t pose = animation_rest(animation);
    animation_sample(animation, 1, 0.0f, &pose);
    CHECK(pose.nodes[1].translation.x == 0.0f, "sampling: a clip that doesn't exist moves something");
    pose.nodes.resize(1);
    animation_sample(animation, 0, 0.0f, &pose);
    CHECK(pose.nodes.size() == 1 && pose.nodes[0].translation.x == 0.0f, "sampling: a small pose has changed");
}

void test_mixing() {
    pose_t a, b;
    a.nodes = {{{1, 2, 3}, {0, 0, 0, 1}, {1, 1, 1}}, {}};
    b.nodes = {{{3, 2, 1}, {0, 0, std::sin(0.5f), std::cos(0.5f)}, {2, 1, 0}}, {}};
    a.weights = {0.0f, 1.0f, 0.5f};
    b.weights = {1.0f, 0.0f};
    pose_t half = a, none = a, all = a;
    pose_mix(&half, b, 0.25f);
    pose_mix(&none, b, 0.0f);
    pose_mix(&all, b, 1.0f);
    const node_transform_t &n = half.nodes[0];
    CHECK(n.translation.x == 1.5f && n.translation.y == 2.0f && n.translation.z == 2.5f && n.scale.x == 1.25f && n.scale.z == 0.75f, "mixing: a quarter of the way");
    CHECK(std::fabs(n.rotation.z - std::sin(0.125f)) < 1e-6f && std::fabs(n.rotation.w - std::cos(0.125f)) < 1e-6f, "mixing: a quarter of the turn, %g", n.rotation.z);
    CHECK(half.weights == std::vector<float>({0.25f, 0.75f, 0.5f}), "mixing: weights, those only one has stay");
    CHECK(none.nodes[0].translation.x == 1.0f && none.nodes[0].rotation.w == 1.0f && none.weights == a.weights, "mixing: none of the other");
    CHECK(all.nodes[0].translation.x == 3.0f && std::fabs(all.nodes[0].rotation.z - std::sin(0.5f)) < 1e-6f && all.nodes[0].scale.z == 0.0f, "mixing: all of the other");
}

void test_together() {
    animation_t animation;
    CHECK(animation_together(animation).empty() && animation.empty() && animation.find_clip("a") == 0 && animation.find_node("a") == ANIMATION_NONE, "nothing in there");
    animation.nodes.resize(3);
    animation.nodes[1].name = animation.nodes[2].name = "b";
    animation.clips.resize(5);
    animation.clips[0].channels = {{0, 0, PATH_TRANSLATION}, {1, 0, PATH_ROTATION}};
    animation.clips[1].channels = {{0, 0, PATH_ROTATION}};                           // the same node, but another way
    animation.clips[2].channels = {{2, 0, PATH_SCALE}, {1, 0, PATH_ROTATION}};       // like the first
    animation.clips[3].channels = {{2, 0, PATH_SCALE}};                              // only like one that doesn't play
    animation.clips[4].channels = {{0, 0, PATH_ROTATION}};
    animation.clips[2].name = animation.clips[4].name = "c";
    CHECK(animation_together(animation) == std::vector<size_t>({0, 1, 3}), "together: %zu clips", animation_together(animation).size());
    CHECK(animation.find_clip("c") == 2 && animation.find_clip("d") == 5 && animation.find_node("b") == 1, "the first with a name");
}

// -------------------------------------------------------------------------------------------------------------- files

/**
 * @brief a file with a flag: three rows of two vertices. the upper end follows the second bone of its skin, which is 5 in front of where
 *        it was, and a morph target pulls all of it half a step to the front. a clip moves that bone from there to 7. without the skin
 *        the flag is where its node has it, 10 to the right
 */
struct flag_t {
    doc_t d;
    std::string joints = "[1,2]", inverse_bind, bones, target, samplers, channels, more_channels;
    std::string first_node = "\"mesh\":0,\"skin\":0,\"translation\":[10,0,0]", tip = "\"translation\":[0,1,5]", scene = "[0,1]";
    size_t times, moves; // accessors of the clip

    flag_t() {
        inverse_bind = text_of(d.floats({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1}, "MAT4"));
        bones = "\"JOINTS_0\":" + text_of(d.accessor(d.view_of<uint8_t>({0, 9, 9, 9, 0, 9, 9, 9, 0, 1, 9, 9, 0, 1, 9, 9, 1, 0, 0, 0, 1, 0, 0, 0}), 0, 5121, 6, "VEC4")) +
                ",\"WEIGHTS_0\":" + text_of(d.floats({1, 0, 0, 0, 1, 0, 0, 0, 0.5f, 0.5f, 0, 0, 0.5f, 0.5f, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, "VEC4"));
        target = "\"POSITION\":" + text_of(d.floats({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, "VEC3"));
        times = d.floats({0.5f, 1.5f}, "SCALAR");
        moves = d.floats({0, 1, 5, 0, 1, 7}, "VEC3");
        samplers = "{\"input\":" + text_of(times) + ",\"output\":" + text_of(moves) + "}";
        channels = "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"translation\"}}";
    }

    std::string bytes() {
        doc_t file = d;
        const size_t positions = file.floats({0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 2, 0, 1, 2, 0}, "VEC3");
        const size_t normals = file.floats({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, "VEC3");
        file.meshes = {"{\"weights\":[0.5],\"primitives\":[{\"attributes\":{\"POSITION\":" + text_of(positions) + ",\"NORMAL\":" + text_of(normals) + (bones.empty() ? "" : ",") + bones +
                       "},\"indices\":" + text_of(file.indices({0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4})) + ",\"targets\":[{" + target + "}]}]}"};
        file.nodes.insert(file.nodes.begin(), {"{" + first_node + "}", "{\"name\":\"root\",\"children\":[2]}", "{\"name\":\"tip\"," + tip + "}"});
        file.skins = {"{\"joints\":" + joints + (inverse_bind.empty() ? "" : ",\"inverseBindMatrices\":" + inverse_bind) + "}"};
        file.animations.insert(file.animations.begin(), "{\"name\":\"wave\",\"samplers\":[" + samplers + "],\"channels\":[" + channels + "]}");
        if (file.scenes.empty()) file.scenes = "[{\"nodes\":" + scene + "}]";
        return file.json();
    }
};

/**
 * @brief how far in front the three rows of the flag are, and that it is where it should be otherwise
 */
bool flag_is_at(const mesh_t &mesh, const float right, const float low, const float middle, const float high) {
    if (mesh.vertex_count() != 6 || mesh.triangle_count() != 4) return false;
    const float in_front[3] = {low, middle, high};
    for (size_t i = 0; i < 6; ++i) {
        const vec3f_t expected = {right + static_cast<float>(i % 2), static_cast<float>(i / 2), in_front[i / 2]};
        if (distance(mesh.positions[mesh.indexes[std::vector<size_t>{0, 1, 5, 2, 11, 8}[i]]], to_double(expected)) > 1e-5) return false;
    }
    return true;
}

/**
 * @brief the flag, then with one thing after the other broken: that only costs what depends on it, and a warning says so
 */
void test_broken_files() {
    struct broken_t {
        const char *name, *warning; // null = there is none
        bool skin, target, clip;    // what is left
        std::function<void(flag_t *)> change;
    };
    const auto accessor = [](flag_t *f, const std::vector<float> &values, const char *type) { return text_of(f->d.floats(values, type)); };
    const std::vector<float> nans(32, NAN);
    const auto sampler = [](const std::string &input, const std::string &output, const std::string &more = "") { return "{\"input\":" + input + ",\"output\":" + output + more + "}"; };
    const std::string moving = "\"path\":\"translation\"}}";
    const broken_t all[] = {
        {"nothing", nullptr, true, true, true, [](flag_t *) {}},
        {"a skin that doesn't exist", "names a skin that doesn't exist", false, true, true, [](flag_t *f) { f->first_node = "\"mesh\":0,\"skin\":1,\"translation\":[10,0,0]"; }},
        {"no joints", "skin 0 is left out: it has no joints", false, true, true, [](flag_t *f) { f->joints = "[]"; }},
        {"a joint that doesn't exist", "skin 0 is left out: it names a node that doesn't exist", false, true, true, [](flag_t *f) { f->joints = "[1,7]"; }},
        {"a joint that is no number", "skin 0 is left out: it names a node", false, true, true, [](flag_t *f) { f->joints = "[1,\"2\"]"; }},
        {"too few matrices", "skin 0 is left out: it has fewer inverse bind matrices than joints", false, true, true, [](flag_t *f) { f->joints = "[1,2,2]"; }},
        {"matrices that are none", "skin 0 is left out: its inverse bind matrices aren't numbers", false, true, true, [&](flag_t *f) { f->inverse_bind = accessor(f, nans, "MAT4"); }},
        {"matrices of another type", "skin 0 is left out: inverse bind matrices, accessor", false, true, true, [&](flag_t *f) { f->inverse_bind = accessor(f, nans, "VEC4"); }},
        {"a bone the skin doesn't have", "names a joint its skin doesn't have", false, true, true, [](flag_t *f) { f->joints = "[1]"; }},
        {"too few weights", "different number of joint weights and positions", false, true, true, [&](flag_t *f) {
             f->bones = "\"JOINTS_0\":" + accessor(f, std::vector<float>(24, 0.0f), "VEC4") + ",\"WEIGHTS_0\":" + accessor(f, std::vector<float>(20, 1.0f), "VEC4");
         }},
        {"too few joints", "different number of joints and positions", false, true, true, [&](flag_t *f) {
             f->bones = "\"JOINTS_0\":" + accessor(f, std::vector<float>(20, 0.0f), "VEC4") + ",\"WEIGHTS_0\":" + accessor(f, std::vector<float>(24, 1.0f), "VEC4");
         }},
        {"joints without weights", nullptr, false, true, true, [&](flag_t *f) { f->bones = "\"JOINTS_0\":" + accessor(f, std::vector<float>(24, 0.0f), "VEC4"); }},
        {"a target with too few vertices", "morph target 0 is left out: mesh 0 primitive 0 morph target 0 has a different number", true, false, true,
         [&](flag_t *f) { f->target = "\"POSITION\":" + accessor(f, {0, 0, 1}, "VEC3"); }},
        {"a target that is nowhere", "morph target 0 is left out", true, false, true, [&](flag_t *f) { f->target = "\"POSITION\":" + accessor(f, std::vector<float>(18, NAN), "VEC3"); }},
        {"a target without anything", nullptr, true, false, true, [](flag_t *f) { f->target = ""; }},
        {"a target that also changes colors", "only change the shape", true, true, true, [&](flag_t *f) { f->target += ",\"COLOR_0\":0"; }},
        {"a channel of a node that doesn't exist", "channel 0 of animation wave is left out: it moves a node that doesn't exist", true, true, false,
         [&](flag_t *f) { f->channels = "{\"sampler\":0,\"target\":{\"node\":9," + moving; }},
        {"a channel without a sampler", "channel 0 of animation wave is left out: it names a sampler that doesn't exist", true, true, false,
         [&](flag_t *f) { f->channels = "{\"sampler\":1,\"target\":{\"node\":2," + moving; }},
        {"a channel of a node with a matrix", "it moves a node that has a matrix", true, true, false, [](flag_t *f) { f->tip = "\"matrix\":[1,0,0,0,0,1,0,0,0,0,1,0,0,1,5,1]"; }},
        {"a channel for something else", "also changes something else (pointer)", true, true, false,
         [](flag_t *f) { f->channels = "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"pointer\"}}"; }},
        {"a channel without a node", nullptr, true, true, false, [&](flag_t *f) { f->channels = "{\"sampler\":0,\"target\":{" + moving; }},
        {"a channel for weights nobody has", nullptr, true, true, false, [](flag_t *f) { f->channels = "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"weights\"}}"; }},
        {"a channel with a broken one before", "channel 0 of animation wave", true, true, true,
         [&](flag_t *f) { f->channels = "{\"sampler\":4,\"target\":{\"node\":2," + moving + "," + f->channels; }},
        {"a sampler with too many values", "it has 6 numbers instead of 8", true, true, false,
         [](flag_t *f) { f->channels = "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"rotation\"}}"; }},
        {"a curve with too few values", "it has 6 numbers instead of 18", true, true, false,
         [&](flag_t *f) { f->samplers = sampler(text_of(f->times), text_of(f->moves), ",\"interpolation\":\"CUBICSPLINE\""); }},
        {"an unknown curve", "an unknown interpolation", true, true, false, [&](flag_t *f) { f->samplers = sampler(text_of(f->times), text_of(f->moves), ",\"interpolation\":\"BEZIER\""); }},
        {"keys that go back", "keys that go back in time", true, true, false, [&](flag_t *f) { f->samplers = sampler(accessor(f, {1.0f, 0.5f}, "SCALAR"), text_of(f->moves)); }},
        {"a key at no time", "a key that isn't a number", true, true, false, [&](flag_t *f) { f->samplers = sampler(accessor(f, {1.0f, NAN}, "SCALAR"), text_of(f->moves)); }},
        {"a key that is nowhere", "a key that isn't a number", true, true, false,
         [&](flag_t *f) { f->samplers = sampler(text_of(f->times), accessor(f, {0, 1, 5, 0, INFINITY, 7}, "VEC3")); }},
        {"a sampler without keys", "key times: an accessor that doesn't exist", true, true, false, [](flag_t *f) { f->samplers = "{}"; }},
        {"bones that aren't in the scene", nullptr, true, true, true, [](flag_t *f) { f->scene = "[0]"; }},
        {"bones in a circle", "more than one place in the node tree", true, true, true, [](flag_t *f) {
             f->scene = "[0]";
             f->tip += ",\"children\":[1]";
         }},
    };

    for (const broken_t &b : all) {
        flag_t flag;
        b.change(&flag);
        const std::string bytes = flag.bytes();
        for (const bool moves : {false, true}) {
            moving_t m(bytes, moves, false);
            const char *how = moves ? "moving" : "still";
            CHECK(m.ok, "%s, %s: %s", b.name, how, m.file.error.c_str());
            if (!m.ok) continue;
            const float target = b.target ? 0.5f : 0.0f, right = b.skin ? 0.0f : 10.0f;
            CHECK(flag_is_at(m.mesh, right, target, target + (b.skin ? 2.5f : 0.0f), target + (b.skin ? 5.0f : 0.0f)), "%s, %s: at rest it is somewhere else", b.name, how);
            // clips only get read when they are wanted
            const bool of_clip = !b.clip || (b.warning && std::strstr(b.warning, "channel")), quiet = m.file.warnings.empty();
            CHECK(b.warning && (moves || !of_clip) ? m.file.warned(b.warning) : quiet, "%s, %s: %zu warnings: %s", b.name, how, m.file.warnings.size(), quiet ? "" : m.file.warnings[0].c_str());
            if (!moves) continue;

            CHECK(m.animation.clips.size() == (b.clip ? 1 : 0), "%s: %zu clips", b.name, m.animation.clips.size());
            if (m.animation.clips.size() != 1) continue;
            CHECK(m.animation.clips[0].name == "wave" && m.animation.clips[0].duration == 1.5f && m.animation.clips[0].channels.size() == 1, "%s: the clip", b.name);
            const std::pair<float, float> at[] = {{0.0f, 5.0f}, {1.0f, 6.0f}, {1.25f, 6.5f}, {9.0f, 7.0f}};
            for (const auto &[seconds, tip] : at) {
                pose_t pose = animation_rest(m.animation);
                animation_sample(m.animation, 0, seconds, &pose);
                mesh_pose(m.animation, pose, &m.mesh);
                CHECK(flag_is_at(m.mesh, right, target, target + (b.skin ? tip / 2.0f : 0.0f), target + (b.skin ? tip : 0.0f)), "%s: after %g seconds it is somewhere else", b.name, seconds);
            }
        }
    }

    // vertices that follow no bone, which a file mustn't have, follow the first one it names
    flag_t loose;
    loose.bones = "\"JOINTS_0\":" + accessor(&loose, {0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0}, "VEC4") + ",\"WEIGHTS_0\":" +
                  accessor(&loose, {0, 0, 0, 0, -1, 0, 0, 0, NAN, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, "VEC4");
    const moving_t loosened(loose.bytes(), true, false);
    CHECK(loosened.ok && loosened.file.warnings.empty() && loosened.mesh.vertex_count() == 6, "vertices without weights: %s", loosened.file.error.c_str());
    if (loosened.mesh.vertex_count() == 6) {
        const float expected[6] = {0.5f, 0.5f, 5.5f, 5.5f, 5.5f, 0.5f};
        for (size_t i = 0; i < 6; ++i) {
            const vec3f_t p = loosened.mesh.positions[loosened.mesh.indexes[std::vector<size_t>{0, 1, 5, 2, 11, 8}[i]]];
            CHECK(std::fabs(p.z - expected[i]) < 1e-5f, "vertex %zu without weights is at %g", i, p.z);
        }
    }
}

/**
 * @brief small files that ask for a lot of targets or keys
 */
void test_limits() {
    flag_t flag;
    const size_t times = flag.d.accessor(flag.d.view_of(std::vector<float>(50, 1.0f)), 0, 5126, 50, "SCALAR"), values = flag.d.accessor(flag.d.view_of(std::vector<float>(150, 1.0f)), 0, 5126, 50, "VEC3");
    flag.samplers = flag.channels = "";
    for (int i = 0; i < 20; ++i) {
        flag.samplers += std::string(i ? "," : "") + "{\"input\":" + text_of(times) + ",\"output\":" + text_of(values) + "}";
        flag.channels += std::string(i ? "," : "") + "{\"sampler\":" + std::to_string(i) + ",\"target\":{\"node\":2,\"path\":\"translation\"}}";
    }
    const std::string one = flag.target;
    for (int i = 1; i < 60; ++i) flag.target += "},{" + one;
    loaded_t file;
    file.moves = true;
    file.load(flag.bytes(), 100);
    CHECK(file.ok && file.warned("the animations of the file are too long") && file.animation.clips.size() == 1 && file.animation.clips[0].samplers.size() == 6,
          "limits: %zu samplers, %s", file.animation.clips.empty() ? 0 : file.animation.clips[0].samplers.size(), file.error.c_str());
    CHECK(file.warned("too many morph targets") && file.animation.deltas.size() == 300, "limits: %zu vertices in morph targets", file.animation.deltas.size());
}

/**
 * @brief clips with everything a file can say about them
 */
void test_clips() {
    flag_t f;
    const auto normalized = [&](const auto &values, const int type, const size_t count, const char *kind) { return text_of(f.d.accessor(f.d.view_of(values), 0, type, count, kind, true)); };
    const std::string times = text_of(f.times);
    const std::string bytes = normalized(std::vector<int8_t>{0, 0, 0, 127, 0, 0, 90, -128}, 5120, 2, "VEC4");
    const std::string shorts = normalized(std::vector<int16_t>{0, 0, 0, 32767, 0, 23170, 0, -32768}, 5122, 2, "VEC4");
    const std::string weights = normalized(std::vector<uint8_t>{255, 51}, 5121, 2, "SCALAR");
    const std::string curve = text_of(f.d.floats({0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5}, "VEC3"));
    const auto sampler = [&](const std::string &output, const std::string &more = "") { return "{\"input\":" + times + ",\"output\":" + output + more + "}"; };
    const auto channel = [](const int number, const int node, const char *path) {
        return "{\"sampler\":" + std::to_string(number) + ",\"target\":{\"node\":" + std::to_string(node) + ",\"path\":\"" + path + "\"}}";
    };
    f.samplers = sampler(bytes) + "," + sampler(shorts, ",\"interpolation\":\"STEP\"") + "," + sampler(weights, ",\"interpolation\":\"LINEAR\"") + "," + sampler(curve, ",\"interpolation\":\"CUBICSPLINE\"");
    f.channels = channel(3, 2, "scale") + "," + channel(0, 1, "rotation") + "," + channel(2, 0, "weights") + "," + channel(1, 2, "rotation") + "," + channel(3, 2, "translation");
    // one without a name, one that does nothing, and one for a node that isn't in the scene
    const std::string shorter = "{\"input\":" + text_of(f.d.floats({0.25f, 0.75f}, "SCALAR")) + ",\"output\":" + text_of(f.moves) + "}";
    f.d.animations = {"{\"samplers\":[" + sampler(text_of(f.moves)) + "," + shorter + "],\"channels\":[" + channel(0, 1, "translation") + "," + channel(1, 1, "scale") + "]}", "{\"name\":\"idle\",\"samplers\":[],\"channels\":[]}",
                      "{\"name\":\"elsewhere\",\"samplers\":[" + sampler(text_of(f.moves)) + "],\"channels\":[" + channel(0, 3, "translation") + "," + channel(0, 1, "scale") + "]}"};
    const std::string file = f.bytes();
    const moving_t m(file, true, false);
    CHECK(m.ok && m.file.warned("node that doesn't exist") && m.file.warnings.size() == 1, "clips: %s", m.file.error.c_str());
    CHECK(m.animation.clips.size() == 3, "clips: %zu", m.animation.clips.size());
    if (m.animation.clips.size() != 3) return;
    const animation_clip_t &all = m.animation.clips[0], &second = m.animation.clips[1], &last = m.animation.clips[2];
    CHECK(all.name == "wave" && second.name == "animation 1" && last.name == "elsewhere", "clips: called %s, %s and %s", all.name.c_str(), second.name.c_str(), last.name.c_str());
    CHECK(second.duration == 1.5f && second.channels.size() == 2 && last.channels.size() == 1 && last.channels[0].path == PATH_SCALE, "clips: the small ones");
    const uint32_t root = m.animation.find_node("root"), tip = m.animation.find_node("tip");
    CHECK(root == 1 && tip == 2 && m.animation.nodes[tip].parent == root && m.animation.nodes[0].weight_count == 1 && m.animation.weights == std::vector<float>{0.5f}, "clips: nodes");
    // samplers are there once, in the order the channels ask for them
    CHECK(all.samplers.size() == 4 && all.channels.size() == 5, "clips: %zu samplers, %zu channels", all.samplers.size(), all.channels.size());
    if (all.samplers.size() != 4 || all.channels.size() != 5) return;
    const std::pair<uint32_t, animation_path_t> expected[5] = {{tip, PATH_SCALE}, {root, PATH_ROTATION}, {0, PATH_WEIGHTS}, {tip, PATH_ROTATION}, {tip, PATH_TRANSLATION}};
    const uint32_t samplers[5] = {0, 1, 2, 3, 0};
    for (size_t i = 0; i < 5; ++i) {
        CHECK(all.channels[i].node == expected[i].first && all.channels[i].path == expected[i].second && all.channels[i].sampler == samplers[i], "clips: channel %zu", i);
    }
    CHECK(all.samplers[0].interpolation == INTERPOLATION_CUBIC && all.samplers[0].values.size() == 18 && all.samplers[0].values[17] == 5.0f, "clips: the curve");
    CHECK(all.samplers[1].interpolation == INTERPOLATION_LINEAR && all.samplers[1].values[3] == 1.0f && all.samplers[1].values[6] == 90.0f / 127.0f && all.samplers[1].values[7] == -1.0f, "clips: bytes");
    CHECK(all.samplers[2].interpolation == INTERPOLATION_LINEAR && all.samplers[2].values == std::vector<float>({1.0f, 0.2f}), "clips: weights");
    CHECK(all.samplers[3].interpolation == INTERPOLATION_STEP && all.samplers[3].times == std::vector<float>({0.5f, 1.5f}) && std::fabs(all.samplers[3].values[5] - 0.70711f) < 1e-4f, "clips: shorts");

    // nothing in a file that can move, and other files: there is no animation, and the mesh is the same as without asking for one
    doc_t still;
    still.mesh("\"POSITION\":" + text_of(still.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3")));
    still.nodes = {"{\"mesh\":0,\"rotation\":[0.1,0.2,0.3,0.927],\"scale\":[1.1,1.2,1.3]}"};
    const moving_t asked(still.json(), true, false), unasked(still.json(), false, false);
    CHECK(asked.ok && unasked.ok && asked.animation.empty() && asked.animation.nodes.empty() && asked.mesh.vertex_count() == 3 && same_meshes(asked.mesh, unasked.mesh), "a file without movement");
    animation_t old = m.animation;
    mesh_t mesh;
    CHECK(mesh_load(OPENRAST_TEST_DATA_DIR "/materials/scene.obj", &mesh, nullptr, nullptr, &old) && mesh.triangle_count() > 0 && old.empty() && old.nodes.empty(), "an obj file has no animation");
}

// ---------------------------------------------------------------------------------------------------------- pictures

/**
 * @brief a box of 8 vertices from -1 to 1 without normals, as attributes of a primitive with indices
 */
std::string box_json(doc_t *d, const std::string &more) {
    std::vector<float> corners;
    for (int i = 0; i < 8; ++i) corners.insert(corners.end(), {i & 1 ? 1.0f : -1.0f, i & 2 ? 1.0f : -1.0f, i & 4 ? 1.0f : -1.0f});
    const std::vector<uint16_t> sides = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
    return "{\"attributes\":{\"POSITION\":" + text_of(d->floats(corners, "VEC3")) + more + "},\"indices\":" + text_of(d->indices(sides));
}

/**
 * @brief which sides of triangles can be seen: what bends can turn inside out, what only moves stays closed. and what mirrors it
 *        still shows its outside
 */
void test_sides() {
    std::vector<float> weights, joints(32, 0.0f), normals, uvs;
    const float side = 1.0f / std::sqrt(3.0f);
    for (int i = 0; i < 8; ++i) {
        weights.insert(weights.end(), {1.0f, 0.0f, 0.0f, 0.0f});
        normals.insert(normals.end(), {i & 1 ? side : -side, i & 2 ? side : -side, i & 4 ? side : -side});
        uvs.insert(uvs.end(), {i & 1 ? 1.0f : 0.0f, i & 2 ? 1.0f : 0.0f});
    }
    // smooth ones have normals in the file. without them every triangle of what bends has three vertices of its own
    const auto boxes = [&](const bool rigid, const bool skinned, const bool one_sided, const bool smooth = false) {
        doc_t d;
        const std::string all = smooth ? ",\"NORMAL\":" + text_of(d.floats(normals, "VEC3")) + ",\"TEXCOORD_0\":" + text_of(d.floats(uvs, "VEC2")) : "";
        const std::string bones = all + ",\"JOINTS_0\":" + text_of(d.floats(joints, "VEC4")) + ",\"WEIGHTS_0\":" + text_of(d.floats(weights, "VEC4"));
        d.materials = {std::string("{\"doubleSided\":") + (one_sided ? "false" : "true") + "}"};
        d.meshes = {"{\"primitives\":[" + box_json(&d, all) + ",\"material\":0}]}", "{\"primitives\":[" + box_json(&d, bones) + ",\"material\":0}]}"};
        d.nodes = {"{\"name\":\"rigid\",\"mesh\":0}", "{\"name\":\"skinned\",\"mesh\":1,\"skin\":0}", "{\"name\":\"bone\",\"translation\":[3,0,0]}"};
        d.scenes = std::string("[{\"nodes\":[") + (rigid ? "0," : "") + (skinned ? "1," : "") + "2]}]";
        d.skins = {"{\"joints\":[2]}"};
        const std::string sampler = "{\"input\":" + text_of(d.floats({0, 1}, "SCALAR")) + ",\"output\":" + text_of(d.floats({0, 0, 0, 1, 1, 1}, "VEC3")) + "}";
        d.animations = {"{\"samplers\":[" + sampler + "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"translation\"}}]}"};
        return d.json();
    };

    // whether the first box and the last one, 12 triangles each, have these sides. -1 = the mesh says nothing about them
    const auto sides_are = [](const mesh_t &mesh, const int first, const int last) {
        const std::vector<uint8_t> &s = mesh.triangle_sides;
        if (s.empty()) return first == -1 && last == -1;
        return std::all_of(s.begin(), s.begin() + 12, [&](const uint8_t v) { return v == first; }) && std::all_of(s.end() - 12, s.end(), [&](const uint8_t v) { return v == last; });
    };
    const moving_t rigid(boxes(true, false, false), true, false), skinned(boxes(false, true, false), true, false), both(boxes(true, true, false), true, false);
    const moving_t rigid_one(boxes(true, false, true), true, false), both_one(boxes(true, true, true), true, false);
    CHECK(rigid.ok && skinned.ok && both.ok && rigid_one.ok && both_one.ok, "boxes: %s", both.file.error.c_str());
    if (!rigid.ok || !skinned.ok || !both.ok || !rigid_one.ok || !both_one.ok) return;
    CHECK(rigid.mesh.closed && sides_are(rigid.mesh, -1, -1), "a rigid box is closed");
    CHECK(!skinned.mesh.closed && sides_are(skinned.mesh, -1, -1), "a skinned box can bend");
    CHECK(!both.mesh.closed && sides_are(both.mesh, SIDE_BACK_HIDDEN, 0), "a rigid and a skinned box");
    CHECK(rigid_one.mesh.closed && sides_are(rigid_one.mesh, SIDE_NO_BACK | SIDE_BACK_HIDDEN, SIDE_NO_BACK | SIDE_BACK_HIDDEN), "a one-sided rigid box");
    CHECK(!both_one.mesh.closed && sides_are(both_one.mesh, SIDE_NO_BACK | SIDE_BACK_HIDDEN, SIDE_NO_BACK), "one-sided boxes");
    const moving_t smooth(boxes(true, true, false, true), true, false), smooth_skinned(boxes(false, true, false, true), true, false);
    const moving_t smooth_one(boxes(true, true, true, true), true, false), holes(boxes(true, true, false, true), true, false, true);
    CHECK(smooth.ok && smooth_skinned.ok && smooth_one.ok && holes.ok && smooth.mesh.vertex_count() == 16, "smooth boxes: %s", smooth.file.error.c_str());
    if (!smooth.ok || !smooth_skinned.ok || !smooth_one.ok || !holes.ok) return;
    CHECK(!smooth.mesh.closed && sides_are(smooth.mesh, SIDE_BACK_HIDDEN, 0), "a rigid and a skinned box with normals");
    CHECK(!smooth_skinned.mesh.closed && sides_are(smooth_skinned.mesh, -1, -1), "a skinned box with normals");
    CHECK(!smooth_one.mesh.closed && sides_are(smooth_one.mesh, SIDE_NO_BACK | SIDE_BACK_HIDDEN, SIDE_NO_BACK), "one-sided boxes with normals");
    CHECK(holes.mesh.has_cutouts() && !holes.mesh.closed && sides_are(holes.mesh, -1, -1), "boxes with holes");

    // seen from outside a box covers the same pixels with and without its back faces, also after a mirror has turned it around. along
    // its outline a back face can be drawn over the front one: there they are at the same depth
    size_t different = 0, colors = 0, covered = 0;
    int empty = 0;
    std::mt19937 rng(8);
    renderer_t renderer(2);
    camera_t camera;
    camera_orbit(&camera, 0.5f, 0.4f);
    camera.distance = 9.0f;
    render_settings_t settings;
    settings.lighting = lighting_preset(LIGHTING_SUN);
    const mat4f_t identity = mat4f_identity();
    const color_t background = BLACK;
    for (int i = 0; i < 40; ++i) {
        mesh_t mesh = both_one.mesh;
        pose_t pose = animation_rest(both_one.animation);
        for (const char *const name : {"rigid", "bone"}) {
            node_transform_t &n = pose.nodes[both_one.animation.find_node(name)];
            const placing_t p = random_placing(rng, 1.0);
            n = {{n.translation.x + to_float(p.move).x, to_float(p.move).y, to_float(p.move).z}, {to_float(p.move).x, to_float(p.move).y, 0.3f, 0.8f}, to_float(p.size)};
            if (rng() % 2) n.scale.x = -n.scale.x;
        }
        mesh_pose(both_one.animation, pose, &mesh);
        const mesh_t one_side = mesh;
        mesh.triangle_sides.clear();
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
            settings.shade = shade;
            buffers_t some(160, 120), all(160, 120);
            settings.culling = CULLING_AUTO;
            renderer.render_mesh(some.fb, some.db, &one_side, &identity, &camera, &settings, &background);
            settings.culling = CULLING_OFF;
            renderer.render_mesh(all.fb, all.db, &mesh, &identity, &camera, &settings, &background);
            size_t drawn = 0;
            for (size_t p = 0; p < size_t{160} * 120; ++p) {
                drawn += some.db->buffer[p] < INFINITY;
                different += (some.db->buffer[p] < INFINITY) != (all.db->buffer[p] < INFINITY);
                colors += some.fb->buffer[p] != all.fb->buffer[p];
            }
            covered += drawn;
            empty += drawn < 200;
        }
    }
    CHECK(different == 0 && colors * 1000 < covered, "boxes in poses: %zu of %zu pixels are only covered with or without back faces, %zu have another color", different, covered, colors);
    CHECK(empty == 0, "boxes in poses: %d of 80 pictures are nearly empty", empty);
}

/**
 * @brief what has no direction any more, and what is close to nothing. files hide things by giving them no size
 */
void test_squeezed() {
    // a square from (0, 0) to (1, 1) whose texture goes to the right along x: one that moves with its node, one that hangs on a bone, one of
    // these without normals, and one whose morph target turns the normals to where the texture goes
    const auto everything_is = [](const std::vector<vec3f_t> &v, const vec3f_t &wanted, const float off) {
        return std::all_of(v.begin(), v.end(), [&](const vec3f_t &a) { return std::fabs(a.x - wanted.x) <= off && std::fabs(a.y - wanted.y) <= off && std::fabs(a.z - wanted.z) <= off; });
    };
    for (const char *const kind : {"rigid", "skinned", "flat", "morphed"}) {
        doc_t d;
        const bool skinned = std::strcmp(kind, "skinned") == 0 || std::strcmp(kind, "flat") == 0, morphed = std::strcmp(kind, "morphed") == 0;
        std::string attributes = "\"POSITION\":" + text_of(d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0}, "VEC3")) + ",\"TEXCOORD_0\":" + text_of(d.floats({0, 1, 1, 1, 0, 0, 1, 0}, "VEC2"));
        if (std::strcmp(kind, "flat") != 0) attributes += ",\"NORMAL\":" + text_of(d.floats({0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, "VEC3"));
        if (skinned) attributes += ",\"JOINTS_0\":" + text_of(d.floats(std::vector<float>(16, 0.0f), "VEC4")) + ",\"WEIGHTS_0\":" + text_of(d.floats({1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, "VEC4"));
        // the first triangle has two corners in one place, so it doesn't show which way round it is wound
        std::string more = ",\"material\":0,\"indices\":" + text_of(d.indices({0, 1, 1, 0, 1, 3, 0, 3, 2}));
        if (morphed) more += ",\"targets\":[{\"NORMAL\":" + text_of(d.floats({1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, -1}, "VEC3")) + "}]";
        d.mesh(attributes, more);
        d.materials = {"{}"};
        d.nodes = {std::string("{\"mesh\":0") + (skinned ? ",\"skin\":0}" : ",\"name\":\"it\"}")};
        if (skinned) d.nodes.push_back("{\"name\":\"it\"}");
        if (skinned) d.skins = {"{\"joints\":[1]}"};
        d.scenes = skinned ? "[{\"nodes\":[0,1]}]" : "[{\"nodes\":[0]}]";
        const std::string sampler = "{\"input\":" + text_of(d.floats({0, 1}, "SCALAR")) + ",\"output\":" + text_of(d.floats({0, 0, 0, 1, 1, 1}, "VEC3")) + "}";
        d.animations = {"{\"samplers\":[" + sampler + "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":" + (skinned ? "1" : "0") + ",\"path\":\"translation\"}}]}"};
        const moving_t m(d.json(), true, true);
        CHECK(m.ok && m.mesh.triangle_count() == 3 && !m.mesh.tangents.empty() && m.animation.find_node("it") != ANIMATION_NONE, "squeezed, %s: %s", kind, m.file.error.c_str());
        if (!m.ok || m.mesh.triangle_count() != 3 || m.mesh.tangents.empty()) continue;
        const uint32_t node = m.animation.find_node("it");
        const pose_t rest = animation_rest(m.animation);
        mesh_t mesh = m.mesh;
        const auto finite = [&]() {
            const auto good = [](const float v) { return std::isfinite(v); };
            const auto all = [&](const std::vector<vec3f_t> &v) { return std::all_of(v.begin(), v.end(), [&](const vec3f_t &a) { return good(a.x) && good(a.y) && good(a.z); }); };
            return all(mesh.positions) && all(mesh.normals) && all(mesh.face_normals) &&
                   std::all_of(mesh.tangents.begin(), mesh.tangents.end(), [&](const vec4f_t &t) { return good(t.x) && good(t.y) && good(t.z) && std::fabs(t.w) == 1.0f; });
        };
        // the whole triangles are wound so that they face the front, and their normals point there. the one without an inside has none
        const auto faces_front = [&](const float off = 0.0f) {
            for (size_t t = 1; t < 3; ++t) {
                const vec3f_t a = mesh.positions[mesh.indexes[t * 3]], b = mesh.positions[mesh.indexes[t * 3 + 1]], c = mesh.positions[mesh.indexes[t * 3 + 2]];
                if (!((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) > 0.0f)) return false;
                if (distance(mesh.face_normals[t], {0, 0, 1}) > static_cast<double>(off)) return false;
                for (size_t k = 0; k < 3; ++k) {
                    if (distance(mesh.normals[mesh.indexes[t * 3 + k]], {0, 0, 1}) > static_cast<double>(off)) return false;
                }
            }
            return true;
        };

        pose_t pose = rest;
        pose.nodes[node].translation = {3.0f, 4.0f, 5.0f};
        pose.nodes[node].scale = {0.0f, 0.0f, 0.0f};
        mesh_pose(m.animation, pose, &mesh);
        CHECK(finite() && everything_is(mesh.positions, {3.0f, 4.0f, 5.0f}, 0.0f) && everything_is(mesh.normals, {0.0f, 0.0f, 0.0f}, 0.0f) && everything_is(mesh.face_normals, {0.0f, 0.0f, 0.0f}, 0.0f),
              "squeezed, %s: no size", kind);
        pose.nodes[node].scale = {0.0f, 2.0f, 1.0f};
        mesh_pose(m.animation, pose, &mesh);
        CHECK(finite() && everything_is(mesh.normals, {0.0f, 0.0f, 0.0f}, 0.0f), "squeezed, %s: a line", kind);

        // no turn at all, which a file mustn't have, is none
        pose.nodes[node].rotation = {0.0f, 0.0f, 0.0f, 0.0f};
        pose.nodes[node].scale = {1.0f, 1.0f, 1.0f};
        mesh_pose(m.animation, pose, &mesh);
        CHECK(finite() && mesh.positions[mesh.indexes[5]].x == 4.0f && mesh.positions[mesh.indexes[5]].y == 5.0f && faces_front(),
              "squeezed, %s: a turn of no length", kind);

        // mirrored, twice, and back
        for (int i = 0; i < 2; ++i) {
            pose.nodes[node].scale.x = -1.0f;
            mesh_pose(m.animation, pose, &mesh);
            CHECK(finite() && mesh.positions[mesh.indexes[4]].x == 2.0f && faces_front(),
                  "squeezed, %s: mirrored for the %d. time", kind, i + 1);
        }
        mesh_pose(m.animation, rest, &mesh);
        CHECK(same_meshes(mesh, m.mesh) && faces_front(), "squeezed, %s: back at rest", kind);

        if (std::strcmp(kind, "rigid") == 0) {
            // so small that the squares of its cofactors are nothing in float
            pose = rest;
            pose.nodes[node].scale = {1e-15f, 1e-15f, 1e-15f};
            mesh_pose(m.animation, pose, &mesh);
            CHECK(finite() && faces_front(1e-6f), "squeezed: tiny");
        }
        if (morphed) {
            // the tangents have to point somewhere, at right angles to the normals
            pose = rest;
            pose.weights[0] = 1.0f;
            mesh_pose(m.animation, pose, &mesh);
            CHECK(finite() && everything_is(mesh.normals, {1.0f, 0.0f, 0.0f}, 0.0f), "squeezed: turned normals");
            for (const vec4f_t &t : mesh.tangents) CHECK(t.x == 0.0f && std::fabs(t.y * t.y + t.z * t.z - 1.0f) < 1e-6f, "squeezed: a tangent of (%g, %g, %g)", t.x, t.y, t.z);
        }
    }
}

/**
 * @brief what can be seen through comes last in a mesh, wherever it is in the file. every part still moves with its own node
 */
void test_blended_order() {
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.materials = {"{\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.5]}}", "{}"};
    for (const char *const material : {"0", "1", "0", "1"}) d.mesh("\"POSITION\":" + text_of(positions), std::string(",\"targets\":[{\"POSITION\":") + text_of(positions) + "}],\"material\":" + material);
    d.nodes = {"{\"name\":\"a\",\"mesh\":0}", "{\"name\":\"b\",\"mesh\":1}", "{\"name\":\"c\",\"mesh\":2}", "{\"name\":\"d\",\"mesh\":3}"};
    d.scenes = "[{\"nodes\":[0,1,2,3]}]";
    const moving_t m(d.json(), true, false);
    CHECK(m.ok && m.mesh.blended_triangles == 2 && m.mesh.triangle_count() == 4 && m.animation.parts.size() == 4, "blended parts: %s", m.file.error.c_str());
    if (!m.ok || m.mesh.triangle_count() != 4) return;
    pose_t pose = animation_rest(m.animation);
    const char *const names[4] = {"a", "b", "c", "d"};
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t node = m.animation.find_node(names[i]);
        pose.nodes[node].translation.z = 1.0f + static_cast<float>(i);
        pose.weights[m.animation.nodes[node].first_weight] = static_cast<float>(i);
    }
    mesh_t mesh = m.mesh;
    mesh_pose(m.animation, pose, &mesh);
    const float order[4] = {1.0f, 3.0f, 0.0f, 2.0f}; // b and d are solid
    for (size_t t = 0; t < 4; ++t) {
        const vec3f_t p = mesh.positions[mesh.indexes[t * 3 + 1]];
        CHECK(p.z == 1.0f + order[t] && p.x == 1.0f + order[t], "blended parts: triangle %zu is at (%g, %g, %g)", t, p.x, p.y, p.z);
    }
}

} // namespace

void run_animation_tests() {
    test_poses();
    test_threads();
    test_sampling();
    test_mixing();
    test_together();
    test_broken_files();
    test_limits();
    test_clips();
    test_sides();
    test_squeezed();
    test_blended_order();
}
