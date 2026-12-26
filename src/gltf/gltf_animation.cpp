/**
 * @file
 * @brief reads the skins, morph targets and animations of glTF files
 */

#include "gltf_animation.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace openrast {

namespace {

constexpr size_t MAX_JOINTS = 65536;  // vertices name them with 16 bits
constexpr size_t MAX_JOINT_SETS = 4;  // JOINTS_0 to JOINTS_3, 4 bones each
constexpr size_t MAX_INFLUENCES = 8;  // bones a vertex keeps, the strongest

bool finite(const std::vector<float> &values) {
    return std::all_of(values.begin(), values.end(), [](const float v) { return std::isfinite(v); });
}

} // namespace

bool gltf_read_skin(gltf_reader_t &reader, const size_t index, const std::vector<uint32_t> &numbers, animation_skin_t *skin) {
    const json_t &json = reader.doc["skins"][index];
    const json_t &joints = json["joints"];
    if (joints.size() == 0) return reader.fail("it has no joints");
    if (joints.size() > MAX_JOINTS) return reader.fail("it has more than " + number_text(MAX_JOINTS) + " joints");
    for (size_t i = 0; i < joints.size(); ++i) {
        size_t node;
        if (!get_index(joints[i], numbers.size(), &node) || numbers[node] == ANIMATION_NONE) return reader.fail("it names a node that doesn't exist");
        skin->joints.push_back(numbers[node]);
    }

    std::vector<float> values;
    if (!json["inverseBindMatrices"].is_null()) {
        gltf_accessor_t accessor;
        if (!reader.read_floats(json["inverseBindMatrices"], 16, 16, MAX_JOINTS, &values, &accessor, "inverse bind matrices")) return false;
        if (accessor.count < joints.size()) return reader.fail("it has fewer inverse bind matrices than joints");
        if (!finite(values)) return reader.fail("its inverse bind matrices aren't numbers");
    }
    for (size_t i = 0; i < joints.size(); ++i) {
        mat4f_t matrix = mat4f_identity();
        for (size_t n = 0; n < 12 && !values.empty(); ++n) matrix.m[n % 3][n / 3] = values[i * 16 + n / 3 * 4 + n % 3];
        skin->inverse_bind.push_back(matrix);
    }
    return true;
}

bool gltf_read_influences(gltf_reader_t &reader, const json_t &attributes, const size_t count, const size_t bones, const std::string &name, gltf_influences_t *influences) {
    std::vector<float> joints[MAX_JOINT_SETS], weights[MAX_JOINT_SETS];
    size_t sets = 0;
    for (; sets < MAX_JOINT_SETS; ++sets) {
        const std::string number = number_text(sets);
        const json_t &named = attributes[("JOINTS_" + number).c_str()], &weighted = attributes[("WEIGHTS_" + number).c_str()];
        if (named.is_null() || weighted.is_null()) break;
        gltf_accessor_t accessor;
        if (!reader.read_floats(named, 4, 4, count, &joints[sets], &accessor, (name + " joints").c_str())) return false;
        if (accessor.count != count) return reader.fail(name + " has a different number of joints and positions");
        if (!reader.read_floats(weighted, 4, 4, count, &weights[sets], &accessor, (name + " joint weights").c_str())) return false;
        if (accessor.count != count) return reader.fail(name + " has a different number of joint weights and positions");
    }
    if (sets == 0) return true;

    using influence_t = std::pair<float, uint16_t>; // weight and joint
    std::vector<influence_t> kept(count * MAX_INFLUENCES, influence_t{0.0f, uint16_t{0}});
    size_t most = 1;
    for (size_t v = 0; v < count; ++v) {
        influence_t found[MAX_JOINT_SETS * 4];
        size_t n = 0;
        float sum = 0.0f;
        for (size_t s = 0; s < sets; ++s) {
            for (size_t k = 0; k < 4; ++k) {
                const float weight = weights[s][v * 4 + k], joint = joints[s][v * 4 + k];
                if (!(weight > 0.0f) || !std::isfinite(weight)) continue;
                if (!(joint >= 0.0f) || !(joint < static_cast<float>(bones))) return reader.fail(name + " names a joint its skin doesn't have");
                found[n++] = {weight, static_cast<uint16_t>(joint)};
            }
        }
        if (n > MAX_INFLUENCES) {
            std::stable_sort(found, found + n, [](const influence_t &a, const influence_t &b) { return a.first > b.first; });
            n = MAX_INFLUENCES;
        }
        for (size_t i = 0; i < n; ++i) sum += found[i].first;
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
            // it follows none, which a file mustn't say: it gets the first one
            const float joint = joints[0][v * 4];
            found[0] = {1.0f, static_cast<uint16_t>(joint >= 0.0f && joint < static_cast<float>(bones) ? joint : 0.0f)};
            n = 1;
            sum = 1.0f;
        }
        for (size_t i = 0; i < n; ++i) kept[v * MAX_INFLUENCES + i] = {found[i].first / sum, found[i].second};
        most = std::max(most, n);
    }

    influences->each = static_cast<uint32_t>(most <= 4 ? most : MAX_INFLUENCES);
    influences->joints.reserve(count * influences->each);
    influences->weights.reserve(count * influences->each);
    for (size_t v = 0; v < count; ++v) {
        for (size_t i = 0; i < influences->each; ++i) {
            influences->weights.push_back(kept[v * MAX_INFLUENCES + i].first);
            influences->joints.push_back(kept[v * MAX_INFLUENCES + i].second);
        }
    }
    return true;
}

bool gltf_read_target(gltf_reader_t &reader, const json_t &target, const size_t count, const std::string &name, gltf_target_t *read) {
    const auto attribute = [&](const char *key, const char *what, std::vector<float> *values) {
        if (target[key].is_null()) return true;
        gltf_accessor_t accessor;
        if (!reader.read_floats(target[key], 3, 3, count, values, &accessor, (name + what).c_str())) return false;
        if (accessor.count != count) return reader.fail(name + " has a different number of vertices than the primitive");
        return finite(*values) || reader.fail(name + " has something that isn't a number");
    };
    if (!attribute("POSITION", " positions", &read->positions) || !attribute("NORMAL", " normals", &read->normals)) return false;
    for (const char *const key : {"TEXCOORD_0", "TEXCOORD_1", "COLOR_0"}) {
        if (!target[key].is_null()) reader.warn("morph targets only change the shape of the model, not its colors or texture coordinates");
    }
    return true;
}

size_t gltf_target_count(const json_t &mesh) {
    const json_t &primitives = mesh["primitives"];
    size_t count = 0;
    for (size_t p = 0; p < primitives.size(); ++p) count = std::max(count, primitives[p]["targets"].size());
    return count;
}

std::vector<float> gltf_target_weights(const json_t &node, const json_t &mesh, const size_t count) {
    std::vector<float> weights(count, 0.0f);
    const json_t &given = node["weights"].is_array() ? node["weights"] : mesh["weights"];
    for (size_t i = 0; i < std::min(count, given.size()); ++i) {
        const double weight = given[i].number_or(0.0);
        if (std::isfinite(weight)) weights[i] = static_cast<float>(weight);
    }
    return weights;
}

void gltf_read_clips(gltf_reader_t &reader, const std::vector<uint32_t> &numbers, animation_t *animation) {
    const json_t &animations = reader.doc["animations"];
    // the keys of a big file are nothing next to its vertices, but a small one can name the same big list again and again
    const uint64_t most = 12 * reader.max_triangles;
    uint64_t room = most;

    for (size_t a = 0; a < animations.size(); ++a) {
        const json_t &json = animations[a];
        const json_t &samplers = json["samplers"], &channels = json["channels"];
        const bool named = json["name"].is_string() && !json["name"].string.empty();
        animation_clip_t clip;
        clip.name = named ? json["name"].string : "animation " + number_text(a);
        const std::string label = named ? "animation " + clip.name : clip.name;

        std::vector<uint32_t> known(samplers.size(), ANIMATION_NONE); // where they are in the clip
        const auto read_sampler = [&](const size_t index) {
            const json_t &described = samplers[index];
            animation_sampler_t sampler;
            const json_t &how = described["interpolation"];
            if (how.is_string() && how.string == "STEP") sampler.interpolation = INTERPOLATION_STEP;
            else if (how.is_string() && how.string == "CUBICSPLINE") sampler.interpolation = INTERPOLATION_CUBIC;
            else if (!how.is_null() && !(how.is_string() && how.string == "LINEAR")) return reader.fail("an unknown interpolation");

            gltf_accessor_t times, values;
            if (!reader.locate(described["input"], 1, 1, most, &times, "key times") || !reader.locate(described["output"], 1, 4, most, &values, "key values")) return false;
            const uint64_t size = times.count + static_cast<uint64_t>(values.count) * static_cast<uint64_t>(values.components);
            if (size > room) return reader.fail("the animations of the file are too long");
            room -= size;
            if (!reader.copy_floats(times, &sampler.times, "key times") || !reader.copy_floats(values, &sampler.values, "key values")) return false;
            if (!finite(sampler.times) || !finite(sampler.values)) return reader.fail("a key that isn't a number");
            if (!std::is_sorted(sampler.times.begin(), sampler.times.end())) return reader.fail("keys that go back in time");
            known[index] = static_cast<uint32_t>(clip.samplers.size());
            clip.samplers.push_back(std::move(sampler));
            return true;
        };

        for (size_t c = 0; c < channels.size(); ++c) {
            const json_t &target = channels[c]["target"];
            const std::string path = target["path"].is_string() ? target["path"].string : "";
            const std::string what = "channel " + number_text(c) + " of " + label;
            animation_channel_t channel;
            if (path == "translation") channel.path = PATH_TRANSLATION;
            else if (path == "rotation") channel.path = PATH_ROTATION;
            else if (path == "scale") channel.path = PATH_SCALE;
            else if (path == "weights") channel.path = PATH_WEIGHTS;
            else {
                reader.warn("animations only move nodes and morph targets, " + label + " also changes something else (" + path + ")");
                continue;
            }
            if (target["node"].is_null()) continue; // some extension knows what it moves
            size_t node;
            if (!get_index(target["node"], numbers.size(), &node)) {
                reader.warn(what + " is left out: it moves a node that doesn't exist");
                continue;
            }
            if (numbers[node] == ANIMATION_NONE) continue; // not in the scene
            channel.node = numbers[node];
            const animation_node_t &moved = animation->nodes[channel.node];
            if (channel.path == PATH_WEIGHTS && moved.weight_count == 0) continue; // it has nothing to change

            reader.try_to(what, [&] {
                size_t index;
                if (!get_index(channels[c]["sampler"], samplers.size(), &index)) return reader.fail("it names a sampler that doesn't exist");
                if (moved.has_matrix) return reader.fail("it moves a node that has a matrix");
                if (known[index] == ANIMATION_NONE && !read_sampler(index)) return false;
                channel.sampler = known[index];
                const animation_sampler_t &sampler = clip.samplers[channel.sampler];
                const size_t width = channel.path == PATH_ROTATION ? 4 : channel.path == PATH_WEIGHTS ? moved.weight_count : 3;
                const size_t needed = sampler.times.size() * width * (sampler.interpolation == INTERPOLATION_CUBIC ? 3 : 1);
                if (sampler.values.size() != needed) return reader.fail("it has " + number_text(sampler.values.size()) + " numbers instead of " + number_text(needed));
                clip.duration = std::max(clip.duration, sampler.times.back());
                clip.channels.push_back(channel);
                return true;
            });
        }
        if (!clip.channels.empty()) animation->clips.push_back(std::move(clip));
    }
}

} // namespace openrast
