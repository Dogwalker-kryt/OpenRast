/**
 * @file
 * @brief animations: poses from clips, and meshes in poses
 */

#include "animation.hpp"
#include "animation_detail.hpp"
#include <cmath>
#include <immintrin.h>
#include <set>
#include <utility>

namespace openrast {

namespace {

/**
 * @brief a moment between two keys
 */
struct moment_t {
    size_t key;  // the last one before it
    float share; // how far it is on the way to the next one, from 0 to 1. 0 when there is no next one
    float span;  // how many seconds that way takes
};

moment_t find_moment(const std::vector<float> &times, const float seconds) {
    const auto next = std::upper_bound(times.begin(), times.end(), seconds);
    if (next == times.begin()) return {0, 0.0f, 0.0f};
    const size_t key = static_cast<size_t>(next - times.begin()) - 1;
    if (next == times.end()) return {key, 0.0f, 0.0f};
    const float span = next[0] - next[-1];
    return {key, (seconds - next[-1]) / span, span};
}

/**
 * @brief one of the numbers of a sampler
 * @param width how many numbers a key has
 */
float value_at(const animation_sampler_t &sampler, const moment_t &moment, const size_t width, const size_t number) {
    const float *values = sampler.values.data();
    if (sampler.interpolation == INTERPOLATION_CUBIC) {
        // per key: how it comes in, the value, how it goes out
        const float *key = values + moment.key * width * 3 + number;
        const float value = key[width];
        if (!(moment.share > 0.0f)) return value;
        const float out = key[width * 2] * moment.span, in = key[width * 3] * moment.span, next = key[width * 4];
        const float t = moment.share, t2 = t * t, t3 = t2 * t;
        return (2.0f * t3 - 3.0f * t2 + 1.0f) * value + (t3 - 2.0f * t2 + t) * out + (3.0f * t2 - 2.0f * t3) * next + (t3 - t2) * in;
    }
    const float value = values[moment.key * width + number];
    if (sampler.interpolation == INTERPOLATION_STEP || !(moment.share > 0.0f)) return value;
    return value + (values[(moment.key + 1) * width + number] - value) * moment.share;
}

float length_of(const vec4f_t q) {
    return std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
}

/**
 * @brief a turn between two others, the shorter way around
 */
vec4f_t slerp(vec4f_t a, vec4f_t b, const float share) {
    const float length_a = length_of(a), length_b = length_of(b);
    if (!(length_a > 0.0f) || !(length_b > 0.0f)) return share < 0.5f ? a : b;
    a = {a.x / length_a, a.y / length_a, a.z / length_a, a.w / length_a};
    b = {b.x / length_b, b.y / length_b, b.z / length_b, b.w / length_b};
    const float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    const float sign = d < 0.0f ? -1.0f : 1.0f;
    float from = 1.0f - share, to = share;
    // where the way is short a straight line is the same, and the sines are too small to divide by
    if (std::fabs(d) < 0.9995f) {
        const float angle = std::acos(std::fabs(d)), sine = std::sin(angle);
        from = std::sin(angle * from) / sine;
        to = std::sin(angle * to) / sine;
    }
    to *= sign;
    return {a.x * from + b.x * to, a.y * from + b.y * to, a.z * from + b.z * to, a.w * from + b.w * to};
}

vec4f_t turn_of(const float *q) {
    return {q[0], q[1], q[2], q[3]};
}

columns_t columns_of(const mat4d_t &matrix) {
    columns_t columns{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 4; ++column) columns.m[column][row] = static_cast<float>(matrix.m[row][column]);
    }
    return columns;
}

mat4d_t exact(const mat4f_t &matrix) {
    mat4d_t m;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) m.m[row][column] = static_cast<double>(matrix.m[row][column]);
    }
    return m;
}

/**
 * @brief from every node to the model
 */
std::vector<mat4d_t> node_places(const animation_t &animation, const pose_t &pose) {
    std::vector<mat4d_t> places(animation.nodes.size());
    for (size_t i = 0; i < places.size(); ++i) {
        const animation_node_t &node = animation.nodes[i];
        if (node.has_matrix) {
            places[i] = exact(node.matrix);
        } else {
            const node_transform_t &t = i < pose.nodes.size() ? pose.nodes[i] : node.rest;
            places[i] = mat4d_from_trs({t.translation.x, t.translation.y, t.translation.z}, {t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w},
                                       {t.scale.x, t.scale.y, t.scale.z});
        }
        if (node.parent < i) places[i] = mat4d_mul(places[node.parent], places[i]);
    }
    return places;
}

__always_inline void store3(vec3f_t *to, const __m128 v) {
    _mm_storel_pi(reinterpret_cast<__m64 *>(&to->x), v);
    _mm_store_ss(&to->z, _mm_movehl_ps(v, v));
}

__always_inline __m128 load3(const vec3f_t &v) {
    return _mm_insert_ps(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(&v.x))), _mm_load_ss(&v.z), 0x20);
}

/**
 * @brief c0 * v.x + c1 * v.y + c2 * v.z + add
 */
__always_inline __m128 transform(const __m128 c0, const __m128 c1, const __m128 c2, const vec3f_t &v, const __m128 add) {
    return _mm_fmadd_ps(c0, _mm_broadcast_ss(&v.x), _mm_fmadd_ps(c1, _mm_broadcast_ss(&v.y), _mm_fmadd_ps(c2, _mm_broadcast_ss(&v.z), add)));
}

__always_inline __m128 turn(const __m128 c0, const __m128 c1, const __m128 c2, const vec3f_t &v) {
    return _mm_fmadd_ps(c0, _mm_broadcast_ss(&v.x), _mm_fmadd_ps(c1, _mm_broadcast_ss(&v.y), _mm_mul_ps(c2, _mm_broadcast_ss(&v.z))));
}

__always_inline __m128 cross3(const __m128 a, const __m128 b) {
    const __m128 a_yzx = _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 0, 2, 1)), b_yzx = _mm_shuffle_ps(b, b, _MM_SHUFFLE(3, 0, 2, 1));
    const __m128 zxy = _mm_fmsub_ps(a, b_yzx, _mm_mul_ps(a_yzx, b));
    return _mm_shuffle_ps(zxy, zxy, _MM_SHUFFLE(3, 0, 2, 1));
}

/**
 * @return the dot product of x, y and z in all four numbers
 */
__always_inline __m128 dot3(const __m128 a, const __m128 b) {
    return _mm_dp_ps(a, b, 0x7F);
}

/**
 * @return v at unit length, zeros when it has no direction
 */
__always_inline __m128 unit_or_zero(const __m128 v) {
    const __m128 square = dot3(v, v);
    const __m128 good = _mm_and_ps(_mm_cmpgt_ps(square, _mm_setzero_ps()), _mm_cmplt_ps(square, _mm_set1_ps(INFINITY)));
    return _mm_and_ps(_mm_div_ps(v, _mm_sqrt_ps(square)), good);
}

/**
 * @return a direction at right angles to n, whichever
 */
__m128 any_across(const __m128 n) {
    alignas(16) float v[4];
    _mm_store_ps(v, n);
    // the axis it points along the least
    const float x = std::fabs(v[0]), y = std::fabs(v[1]), z = std::fabs(v[2]);
    const __m128 axis = x <= y && x <= z ? _mm_setr_ps(1.0f, 0.0f, 0.0f, 0.0f) : y <= z ? _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f) : _mm_setr_ps(0.0f, 0.0f, 1.0f, 0.0f);
    return unit_or_zero(cross3(n, axis));
}

/**
 * @brief the tangent that belongs to a normal: at right angles to it, close to where the texture says
 */
__always_inline void store_tangent(vec4f_t *to, const __m128 along, const __m128 normal, const float hand) {
    __m128 t = unit_or_zero(_mm_fnmadd_ps(normal, dot3(normal, along), along));
    if (__builtin_expect(_mm_movemask_ps(_mm_cmpneq_ps(t, _mm_setzero_ps())) == 0, 0)) t = any_across(normal);
    _mm_storeu_ps(&to->x, _mm_insert_ps(t, _mm_load_ss(&hand), 0x30));
}

/**
 * @brief some vertices before and after a pose
 */
struct vertices_t {
    size_t count;
    const vec3f_t *positions, *normals;
    const vec4f_t *tangents; // null = none
    vec3f_t *posed_positions, *posed_normals;
    vec4f_t *posed_tangents;
    float hand; // times the handedness of the tangents
};

template <bool Tangents>
void place_rigid(const vertices_t &v, const columns_t &matrix, const columns_t &normal_matrix) {
    const __m128 c0 = _mm_load_ps(matrix.m[0]), c1 = _mm_load_ps(matrix.m[1]), c2 = _mm_load_ps(matrix.m[2]), c3 = _mm_load_ps(matrix.m[3]);
    const __m128 n0 = _mm_load_ps(normal_matrix.m[0]), n1 = _mm_load_ps(normal_matrix.m[1]), n2 = _mm_load_ps(normal_matrix.m[2]);
    for (size_t i = 0; i < v.count; ++i) {
        store3(v.posed_positions + i, transform(c0, c1, c2, v.positions[i], c3));
        const __m128 normal = unit_or_zero(turn(n0, n1, n2, v.normals[i]));
        store3(v.posed_normals + i, normal);
        if constexpr (Tangents) {
            const vec4f_t &t = v.tangents[i];
            store_tangent(v.posed_tangents + i, turn(c0, c1, c2, {t.x, t.y, t.z}), normal, t.w * v.hand);
        }
    }
}

/**
 * @param bones the matrices of the skin
 * @param joints K numbers of bones per vertex, and how much of each it follows
 * @param side -1 when its triangles are wound the other way round
 */
template <int K, bool Tangents>
void place_skinned(const vertices_t &v, const columns_t *bones, const uint16_t *joints, const float *weights, const float side) {
    const __m128 sign = _mm_set1_ps(side);
    for (size_t i = 0; i < v.count; ++i, joints += K, weights += K) {
        // the average of the matrices, two columns at a time
        __m256 c01 = _mm256_mul_ps(_mm256_broadcast_ss(weights), _mm256_load_ps(bones[joints[0]].m[0]));
        __m256 c23 = _mm256_mul_ps(_mm256_broadcast_ss(weights), _mm256_load_ps(bones[joints[0]].m[2]));
        for (int k = 1; k < K; ++k) {
            const __m256 weight = _mm256_broadcast_ss(weights + k);
            c01 = _mm256_fmadd_ps(weight, _mm256_load_ps(bones[joints[k]].m[0]), c01);
            c23 = _mm256_fmadd_ps(weight, _mm256_load_ps(bones[joints[k]].m[2]), c23);
        }
        const __m128 c0 = _mm256_castps256_ps128(c01), c1 = _mm256_extractf128_ps(c01, 1);
        const __m128 c2 = _mm256_castps256_ps128(c23), c3 = _mm256_extractf128_ps(c23, 1);
        store3(v.posed_positions + i, transform(c0, c1, c2, v.positions[i], c3));
        // its cofactors turn the normals, they fit to the triangles also where bones squeeze them
        const __m128 normal = unit_or_zero(_mm_mul_ps(sign, turn(cross3(c1, c2), cross3(c2, c0), cross3(c0, c1), v.normals[i])));
        store3(v.posed_normals + i, normal);
        if constexpr (Tangents) {
            const vec4f_t &t = v.tangents[i];
            store_tangent(v.posed_tangents + i, turn(c0, c1, c2, {t.x, t.y, t.z}), normal, t.w * v.hand);
        }
    }
}

template <bool Tangents>
void place_skinned(const vertices_t &v, const uint32_t influences, const columns_t *bones, const uint16_t *joints, const float *weights, const float side) {
    switch (influences) {
        case 1: return place_skinned<1, Tangents>(v, bones, joints, weights, side);
        case 2: return place_skinned<2, Tangents>(v, bones, joints, weights, side);
        case 3: return place_skinned<3, Tangents>(v, bones, joints, weights, side);
        case 4: return place_skinned<4, Tangents>(v, bones, joints, weights, side);
        default: return place_skinned<8, Tangents>(v, bones, joints, weights, side);
    }
}

/**
 * @brief calls use(part, its number, first, last) for the parts of a chunk of the vertices or triangles
 * @param range gives the first one of a part and how many there are
 */
template <typename Range, typename Use>
void each_part(const std::vector<animation_part_t> &parts, const size_t first, const size_t last, const Range &range, const Use &use) {
    size_t p = static_cast<size_t>(std::upper_bound(parts.begin(), parts.end(), first, [&](const size_t f, const animation_part_t &part) {
        return f < range(part).first;
    }) - parts.begin());
    if (p > 0) --p;
    for (; p < parts.size() && range(parts[p]).first < last; ++p) {
        const std::pair<size_t, size_t> r = range(parts[p]);
        const size_t from = std::max(first, r.first), to = std::min(last, r.first + r.second);
        if (from < to) use(parts[p], p, from, to);
    }
}

std::pair<size_t, size_t> vertex_range(const animation_part_t &part) {
    return {part.first_vertex, part.vertex_count};
}

std::pair<size_t, size_t> triangle_range(const animation_part_t &part) {
    return {part.first_triangle, part.triangle_count};
}

} // namespace

uint32_t animation_t::find_node(const std::string &name) const {
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].name == name) return static_cast<uint32_t>(i);
    }
    return ANIMATION_NONE;
}

size_t animation_t::find_clip(const std::string &name) const {
    size_t i = 0;
    while (i < clips.size() && clips[i].name != name) ++i;
    return i;
}

pose_t animation_rest(const animation_t &animation) {
    pose_t pose;
    pose.nodes.reserve(animation.nodes.size());
    for (const animation_node_t &node : animation.nodes) pose.nodes.push_back(node.rest);
    pose.weights = animation.weights;
    return pose;
}

void animation_sample(const animation_t &animation, const size_t clip, const float seconds, pose_t *pose) {
    if (clip >= animation.clips.size()) return;
    const animation_clip_t &played = animation.clips[clip];
    for (const animation_channel_t &channel : played.channels) {
        const animation_sampler_t &sampler = played.samplers[channel.sampler];
        if (channel.node >= pose->nodes.size() || sampler.times.empty()) continue;
        const moment_t moment = find_moment(sampler.times, seconds);
        node_transform_t &node = pose->nodes[channel.node];
        const auto three = [&]() -> vec3f_t { return {value_at(sampler, moment, 3, 0), value_at(sampler, moment, 3, 1), value_at(sampler, moment, 3, 2)}; };
        switch (channel.path) {
            case PATH_TRANSLATION: node.translation = three(); break;
            case PATH_SCALE: node.scale = three(); break;
            case PATH_ROTATION:
                if (sampler.interpolation == INTERPOLATION_LINEAR && moment.share > 0.0f) {
                    const float *key = sampler.values.data() + moment.key * 4;
                    node.rotation = slerp(turn_of(key), turn_of(key + 4), moment.share);
                } else {
                    node.rotation = {value_at(sampler, moment, 4, 0), value_at(sampler, moment, 4, 1), value_at(sampler, moment, 4, 2), value_at(sampler, moment, 4, 3)};
                }
                break;
            default: {
                const animation_node_t &owner = animation.nodes[channel.node];
                for (size_t w = 0; w < owner.weight_count && owner.first_weight + w < pose->weights.size(); ++w) {
                    pose->weights[owner.first_weight + w] = value_at(sampler, moment, owner.weight_count, w);
                }
            }
        }
    }
}

void pose_mix(pose_t *pose, const pose_t &other, const float share) {
    const auto mix = [share](const vec3f_t a, const vec3f_t b) -> vec3f_t {
        return {a.x + (b.x - a.x) * share, a.y + (b.y - a.y) * share, a.z + (b.z - a.z) * share};
    };
    for (size_t i = 0; i < std::min(pose->nodes.size(), other.nodes.size()); ++i) {
        node_transform_t &a = pose->nodes[i];
        const node_transform_t &b = other.nodes[i];
        a = {mix(a.translation, b.translation), slerp(a.rotation, b.rotation, share), mix(a.scale, b.scale)};
    }
    for (size_t i = 0; i < std::min(pose->weights.size(), other.weights.size()); ++i) pose->weights[i] += (other.weights[i] - pose->weights[i]) * share;
}

std::vector<size_t> animation_together(const animation_t &animation) {
    std::vector<size_t> together;
    std::set<std::pair<uint32_t, animation_path_t>> moved;
    for (size_t i = 0; i < animation.clips.size(); ++i) {
        const std::vector<animation_channel_t> &channels = animation.clips[i].channels;
        if (std::any_of(channels.begin(), channels.end(), [&](const animation_channel_t &c) { return moved.count({c.node, c.path}) > 0; })) continue;
        for (const animation_channel_t &c : channels) moved.insert({c.node, c.path});
        together.push_back(i);
    }
    return together;
}

posing_t::posing_t(const animation_t &animation, const pose_t &pose, mesh_t *mesh) : animation_(animation), mesh_(*mesh), weights_(pose.weights) {
    if (mesh->positions.size() != animation.positions.size() || mesh->face_normals.size() != animation.face_normals.size() ||
        mesh->tangents.size() != animation.tangents.size()) {
        return;
    }
    vertex_count_ = mesh->positions.size();
    triangle_count_ = mesh->face_normals.size();

    const std::vector<mat4d_t> places = node_places(animation, pose);
    // the bones, and whether most of those of a skin mirror
    std::vector<size_t> first_bones;
    std::vector<bool> mirrors;
    size_t count = 0;
    for (const animation_skin_t &skin : animation.skins) {
        first_bones.push_back(count);
        count += skin.joints.size();
    }
    bones_.reserve(count);
    double cofactor[3][3];
    for (const animation_skin_t &skin : animation.skins) {
        size_t mirrored = 0;
        for (size_t j = 0; j < skin.joints.size(); ++j) {
            const mat4d_t bone = mat4d_mul(places[skin.joints[j]], exact(skin.inverse_bind[j]));
            mirrored += mat4d_cofactors(bone, cofactor) < 0.0;
            bones_.push_back(columns_of(bone));
        }
        mirrors.push_back(mirrored * 2 > skin.joints.size());
    }

    placed_.resize(animation.parts.size());
    for (size_t p = 0; p < placed_.size(); ++p) {
        const animation_part_t &part = animation.parts[p];
        placed_part_t &placed = placed_[p];
        if (part.influences > 0) {
            placed.bones = bones_.data() + first_bones[part.skin];
            placed.mirrored = mirrors[part.skin];
        } else {
            const mat4d_t place = mat4d_mul(places[part.node], exact(part.offset));
            placed.matrix = columns_of(place);
            placed.mirrored = mat4d_cofactors(place, cofactor) < 0.0;
            // only their direction matters, so they can be of any size: the largest number becomes 1
            double largest = 0.0;
            for (const auto &row : cofactor) {
                for (const double c : row) largest = std::max(largest, std::fabs(c));
            }
            const double size = largest > 0.0 && std::isfinite(largest) ? (placed.mirrored ? -1.0 : 1.0) / largest : 0.0;
            placed.normal_matrix = {};
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) placed.normal_matrix.m[column][row] = static_cast<float>(cofactor[row][column] * size);
            }
        }

        // wound the other way round than until now
        if (part.witness != ANIMATION_NONE && (mesh->indexes[static_cast<size_t>(part.witness) * 3 + 1] != part.witness_corner) != placed.mirrored) {
            uint32_t *corners = mesh->indexes.data() + static_cast<size_t>(part.first_triangle) * 3;
            for (size_t t = 0; t < part.triangle_count; ++t) std::swap(corners[t * 3 + 1], corners[t * 3 + 2]);
        }
    }
}

/**
 * @brief what the morph targets make of some vertices of a part
 * @param first counted from the first of the part
 */
void posing_t::bend(const animation_part_t &part, const size_t first, const size_t count, vec3f_t *positions, vec3f_t *normals) const {
    std::copy_n(animation_.positions.data() + part.first_vertex + first, count, positions);
    std::copy_n(animation_.normals.data() + part.first_vertex + first, count, normals);
    const animation_node_t &node = animation_.nodes[part.node];
    for (uint32_t t = 0; t < part.target_count && t < node.weight_count; ++t) {
        const size_t number = static_cast<size_t>(node.first_weight) + t;
        const float weight = number < weights_.size() ? weights_[number] : 0.0f;
        if (weight == 0.0f) continue;
        const morph_target_t &target = animation_.targets[part.first_target + t];
        const morph_delta_t *end = animation_.deltas.data() + target.first + target.count;
        const morph_delta_t *delta = std::lower_bound(end - target.count, end, first, [](const morph_delta_t &d, const size_t v) { return d.vertex < v; });
        for (; delta != end && delta->vertex < first + count; ++delta) {
            vec3f_t &p = positions[delta->vertex - first], &n = normals[delta->vertex - first];
            p = {p.x + delta->position.x * weight, p.y + delta->position.y * weight, p.z + delta->position.z * weight};
            n = {n.x + delta->normal.x * weight, n.y + delta->normal.y * weight, n.z + delta->normal.z * weight};
        }
    }
}

void posing_t::vertices(const size_t chunk) const {
    const size_t begin = chunk * CHUNK, end = std::min(begin + CHUNK, vertex_count_);
    each_part(animation_.parts, begin, end, vertex_range, [&](const animation_part_t &part, const size_t number, const size_t first, const size_t last) {
        const placed_part_t &placed = placed_[number];
        vertices_t v;
        v.count = last - first;
        v.positions = animation_.positions.data() + first;
        v.normals = animation_.normals.data() + first;
        v.tangents = animation_.tangents.empty() ? nullptr : animation_.tangents.data() + first;
        v.posed_positions = mesh_.positions.data() + first;
        v.posed_normals = mesh_.normals.data() + first;
        v.posed_tangents = mesh_.tangents.empty() ? nullptr : mesh_.tangents.data() + first;
        v.hand = placed.mirrored ? -1.0f : 1.0f;

        vec3f_t bent_positions[CHUNK], bent_normals[CHUNK];
        if (part.target_count > 0) {
            bend(part, first - part.first_vertex, v.count, bent_positions, bent_normals);
            v.positions = bent_positions;
            v.normals = bent_normals;
        }
        if (part.influences > 0) {
            const size_t entry = part.first_influence + (first - part.first_vertex) * part.influences;
            const auto place = v.tangents ? place_skinned<true> : place_skinned<false>;
            place(v, part.influences, placed.bones, animation_.joints.data() + entry, animation_.joint_weights.data() + entry, v.hand);
        } else {
            (v.tangents ? place_rigid<true> : place_rigid<false>)(v, placed.matrix, placed.normal_matrix);
        }
    });
}

void posing_t::triangles(const size_t chunk) const {
    const size_t begin = chunk * CHUNK, end = std::min(begin + CHUNK, triangle_count_);
    each_part(animation_.parts, begin, end, triangle_range, [&](const animation_part_t &part, const size_t number, const size_t first, const size_t last) {
        vec3f_t *faces = mesh_.face_normals.data();
        if (!part.bends()) {
            const columns_t &matrix = placed_[number].normal_matrix;
            const __m128 n0 = _mm_load_ps(matrix.m[0]), n1 = _mm_load_ps(matrix.m[1]), n2 = _mm_load_ps(matrix.m[2]);
            for (size_t t = first; t < last; ++t) store3(faces + t, unit_or_zero(turn(n0, n1, n2, animation_.face_normals[t])));
            return;
        }
        const vec3f_t *positions = mesh_.positions.data();
        for (size_t t = first; t < last; ++t) {
            const uint32_t *corners = mesh_.indexes.data() + t * 3;
            const __m128 a = load3(positions[corners[0]]);
            const __m128 normal = unit_or_zero(cross3(_mm_sub_ps(load3(positions[corners[1]]), a), _mm_sub_ps(load3(positions[corners[2]]), a)));
            store3(faces + t, normal);
            if (!part.flat) continue;
            // its corners belong to no other triangle
            for (size_t k = 0; k < 3; ++k) {
                store3(mesh_.normals.data() + corners[k], normal);
                if (mesh_.tangents.empty()) continue;
                vec4f_t &tangent = mesh_.tangents[corners[k]];
                store_tangent(&tangent, _mm_loadu_ps(&tangent.x), normal, tangent.w);
            }
        }
    });
}

void mesh_pose(const animation_t &animation, const pose_t &pose, mesh_t *mesh) {
    const posing_t posing(animation, pose, mesh);
    for (size_t i = 0; i < posing.vertex_chunks(); ++i) posing.vertices(i);
    for (size_t i = 0; i < posing.triangle_chunks(); ++i) posing.triangles(i);
}

void animation_bind(animation_t *animation, mesh_t *mesh, const std::vector<uint32_t> &sources) {
    const std::vector<animation_part_t> loose = std::move(animation->parts); // their vertices are those of the model
    const auto part_of = [&](const uint32_t source) {
        const auto next = std::upper_bound(loose.begin(), loose.end(), source, [](const uint32_t s, const animation_part_t &part) { return s < part.first_vertex; });
        return static_cast<size_t>(next - loose.begin()) - 1;
    };

    // the vertices of a part come one after the other in the mesh too, and so do its triangles: a part has only one material. parts that
    // can be seen through moved to the end
    animation->parts.clear();
    std::vector<uint16_t> joints;
    std::vector<float> joint_weights;
    std::vector<morph_target_t> targets;
    std::vector<morph_delta_t> deltas;
    std::vector<uint32_t> delta_of; // per vertex of the part in the model
    for (size_t v = 0; v < sources.size();) {
        const animation_part_t &old = loose[part_of(sources[v])];
        animation_part_t part = old;
        part.first_vertex = static_cast<uint32_t>(v);
        while (v < sources.size() && sources[v] - old.first_vertex < old.vertex_count) ++v;
        part.vertex_count = static_cast<uint32_t>(v) - part.first_vertex;

        part.first_influence = joints.size();
        for (size_t i = part.first_vertex; i < v && part.influences > 0; ++i) {
            const size_t entry = old.first_influence + static_cast<size_t>(sources[i] - old.first_vertex) * old.influences;
            joints.insert(joints.end(), animation->joints.begin() + static_cast<ptrdiff_t>(entry), animation->joints.begin() + static_cast<ptrdiff_t>(entry + old.influences));
            joint_weights.insert(joint_weights.end(), animation->joint_weights.begin() + static_cast<ptrdiff_t>(entry),
                                 animation->joint_weights.begin() + static_cast<ptrdiff_t>(entry + old.influences));
        }

        part.first_target = static_cast<uint32_t>(targets.size());
        for (uint32_t t = 0; t < old.target_count; ++t) {
            const morph_target_t &target = animation->targets[old.first_target + t];
            delta_of.assign(old.vertex_count, ANIMATION_NONE);
            for (size_t d = 0; d < target.count; ++d) delta_of[animation->deltas[target.first + d].vertex] = static_cast<uint32_t>(d);
            morph_target_t moved;
            moved.first = deltas.size();
            for (size_t i = part.first_vertex; i < v; ++i) {
                const uint32_t d = delta_of[sources[i] - old.first_vertex];
                if (d == ANIMATION_NONE) continue;
                deltas.push_back(animation->deltas[target.first + d]);
                deltas.back().vertex = static_cast<uint32_t>(i) - part.first_vertex;
            }
            moved.count = deltas.size() - moved.first;
            targets.push_back(moved);
        }
        animation->parts.push_back(part);
    }
    animation->joints = std::move(joints);
    animation->joint_weights = std::move(joint_weights);
    animation->targets = std::move(targets);
    animation->deltas = std::move(deltas);

    size_t t = 0;
    const size_t triangles = mesh->triangle_count();
    for (animation_part_t &part : animation->parts) {
        part.first_triangle = static_cast<uint32_t>(t);
        while (t < triangles && mesh->indexes[t * 3] - part.first_vertex < part.vertex_count) {
            if (part.witness == ANIMATION_NONE && mesh->indexes[t * 3 + 1] != mesh->indexes[t * 3 + 2]) {
                part.witness = static_cast<uint32_t>(t);
                part.witness_corner = mesh->indexes[t * 3 + 1];
            }
            ++t;
        }
        part.triangle_count = static_cast<uint32_t>(t) - part.first_triangle;
    }

    // what bends can turn inside out here and there, so its backs can come into view. parts that only move stay as they are
    if (std::any_of(animation->parts.begin(), animation->parts.end(), [](const animation_part_t &part) { return part.bends(); })) {
        std::vector<uint8_t> &sides = mesh->triangle_sides;
        // closed goes for all of them then, but not where there are holes
        if (sides.empty() && mesh->closed && !mesh->has_cutouts()) sides.assign(triangles, SIDE_BACK_HIDDEN);
        mesh->closed = false;
        for (const animation_part_t &part : animation->parts) {
            if (!part.bends() || sides.empty()) continue;
            for (size_t i = part.first_triangle; i < static_cast<size_t>(part.first_triangle) + part.triangle_count; ++i) {
                sides[i] = static_cast<uint8_t>(sides[i] & ~SIDE_BACK_HIDDEN);
            }
        }
        if (std::all_of(sides.begin(), sides.end(), [](const uint8_t s) { return s == 0; })) sides = {};
    }

    animation->positions = mesh->positions;
    animation->normals = mesh->normals;
    animation->tangents = mesh->tangents;
    animation->face_normals = mesh->face_normals;
    mesh_pose(*animation, animation_rest(*animation), mesh);
}

} // namespace openrast
