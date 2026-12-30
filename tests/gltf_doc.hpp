#pragma once

/**
 * @file
 * @brief glTF files made in memory, and what the loader makes of them
 */

#include "../src/gltf/gltf.hpp"
#include "../src/render/material.hpp"
#include "test_common.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

inline std::string base64(const std::vector<uint8_t> &bytes) {
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const size_t left = bytes.size() - i;
        const uint32_t n = static_cast<uint32_t>(bytes[i]) << 16 | (left > 1 ? static_cast<uint32_t>(bytes[i + 1]) << 8 : 0) |
                           (left > 2 ? bytes[i + 2] : 0);
        out += digits[n >> 18 & 63];
        out += digits[n >> 12 & 63];
        out += left > 1 ? digits[n >> 6 & 63] : '=';
        out += left > 2 ? digits[n & 63] : '=';
    }
    return out;
}

inline std::string text_of(const size_t n) { return std::to_string(n); }

/**
 * @brief a glTF file in the making: one buffer, and lists of JSON objects for the rest
 */
struct doc_t {
    std::vector<uint8_t> bin;
    std::vector<std::string> views, accessors, meshes, nodes, materials, textures, images, skins, animations;
    std::string scenes;     // the whole array, left out when empty
    std::string extra;      // more members of the top object, each followed by a ','
    std::string asset = "{\"version\":\"2.0\"}";

    /**
     * @brief values at the end of the buffer, 4 byte aligned, and a buffer view of them
     * @return the index of the buffer view
     */
    template <typename T>
    size_t view_of(const std::vector<T> &values, const size_t stride = 0) {
        while (bin.size() % 4) bin.push_back(0);
        const size_t offset = bin.size();
        bin.resize(offset + values.size() * sizeof(T));
        if (!values.empty()) std::memcpy(bin.data() + offset, values.data(), values.size() * sizeof(T));
        return add_view(offset, bin.size() - offset, stride);
    }

    size_t view_of_bytes(const std::vector<uint8_t> &bytes) {
        while (bin.size() % 4) bin.push_back(0);
        const size_t offset = bin.size();
        bin.insert(bin.end(), bytes.begin(), bytes.end());
        return add_view(offset, bytes.size(), 0);
    }

    size_t add_view(const size_t offset, const size_t length, const size_t stride) {
        std::string json = "{\"buffer\":0,\"byteOffset\":" + text_of(offset) + ",\"byteLength\":" + text_of(length);
        if (stride) json += ",\"byteStride\":" + text_of(stride);
        views.push_back(json + "}");
        return views.size() - 1;
    }

    size_t accessor(const size_t view, const size_t offset, const int component_type, const size_t count, const char *type,
                    const bool normalized = false, const std::string &more = "") {
        std::string json = "{\"bufferView\":" + text_of(view) + ",\"byteOffset\":" + text_of(offset) + ",\"componentType\":" +
                           std::to_string(component_type) + ",\"count\":" + text_of(count) + ",\"type\":\"" + type + "\"";
        if (normalized) json += ",\"normalized\":true";
        accessors.push_back(json + more + "}");
        return accessors.size() - 1;
    }

    /**
     * @brief floats in an accessor of their own, components per element after the type
     */
    size_t floats(const std::vector<float> &values, const char *type) {
        const size_t components = std::strncmp(type, "VEC", 3) == 0 ? static_cast<size_t>(type[3] - '0') : std::strcmp(type, "MAT4") == 0 ? 16 : 1;
        return accessor(view_of(values), 0, 5126, values.size() / components, type);
    }

    size_t indices(const std::vector<uint16_t> &values) { return accessor(view_of(values), 0, 5123, values.size(), "SCALAR"); }

    /**
     * @brief a mesh of one primitive, attributes as JSON members
     * @return the index of the mesh
     */
    size_t mesh(const std::string &attributes, const std::string &more = "") {
        meshes.push_back("{\"primitives\":[{\"attributes\":{" + attributes + "}" + more + "}]}");
        return meshes.size() - 1;
    }

    static std::string list(const std::vector<std::string> &items) {
        std::string out = "[";
        for (size_t i = 0; i < items.size(); ++i) out += (i ? "," : "") + items[i];
        return out + "]";
    }

    /**
     * @brief the JSON, with the buffer as a data uri or, for a .glb, as its binary chunk
     */
    std::string json(const bool glb = false) const {
        std::string out = "{\"asset\":" + asset + "," + extra;
        if (!bin.empty()) {
            out += "\"buffers\":[{\"byteLength\":" + text_of(bin.size());
            if (!glb) out += ",\"uri\":\"data:application/octet-stream;base64," + base64(bin) + "\"";
            out += "}],";
        }
        const std::pair<const char *, const std::vector<std::string> *> arrays[] = {
            {"bufferViews", &views}, {"accessors", &accessors}, {"meshes", &meshes},     {"nodes", &nodes},
            {"materials", &materials}, {"textures", &textures}, {"images", &images},     {"skins", &skins},
            {"animations", &animations},
        };
        for (const auto &array : arrays) {
            if (!array.second->empty()) out += "\"" + std::string(array.first) + "\":" + list(*array.second) + ",";
        }
        if (!scenes.empty()) out += "\"scenes\":" + scenes + ",";
        out.back() = '}';
        return out;
    }

    /**
     * @param pad spaces after the JSON to a multiple of 4 bytes, as the specification asks
     */
    std::string glb(const bool pad = true) const {
        std::string text = json(true);
        while (pad && text.size() % 4) text.push_back(' ');
        std::vector<uint8_t> chunk = bin;
        while (chunk.size() % 4) chunk.push_back(0);
        std::string out;
        const auto u32 = [&out](const size_t value) {
            const uint32_t v = static_cast<uint32_t>(value);
            out.append(reinterpret_cast<const char *>(&v), 4);
        };
        u32(0x46546C67);
        u32(2);
        u32(12 + 8 + text.size() + (chunk.empty() ? 0 : 8 + chunk.size()));
        u32(text.size());
        u32(0x4E4F534A);
        out += text;
        if (!chunk.empty()) {
            u32(chunk.size());
            u32(0x004E4942);
            out.append(reinterpret_cast<const char *>(chunk.data()), chunk.size());
        }
        return out;
    }
};

/**
 * @brief what gltf_parse() made of a file
 */
struct loaded_t {
    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    std::string error;
    animation_t animation;
    bool moves = false; // it gets the animation
    bool ok = false;

    loaded_t() = default;
    explicit loaded_t(const std::string &bytes, const size_t max_triangles = GLTF_MAX_TRIANGLES) { load(bytes, max_triangles); }
    ~loaded_t() { obj_free(&model); }
    loaded_t(const loaded_t &) = delete;
    loaded_t &operator=(const loaded_t &) = delete;

    void load(const std::string &bytes, const size_t max_triangles = GLTF_MAX_TRIANGLES) {
        obj_free(&model);
        warnings.clear();
        ok = gltf_parse(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), "", &model, &library, &warnings, &error, max_triangles, moves ? &animation : nullptr);
    }

    bool warned(const char *part) const {
        for (const std::string &w : warnings) {
            if (w.find(part) != std::string::npos) return true;
        }
        return false;
    }

    vec3f_t position(const size_t corner) const {
        const vec4f_t &p = model.vertices[model.corners[corner].v].pos;
        return {p.x, p.y, p.z};
    }
    vec3f_t normal(const size_t corner) const { return model.normals[model.corners[corner].vn]; }
};
