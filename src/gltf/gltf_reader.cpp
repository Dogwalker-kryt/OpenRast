/**
 * @file
 * @brief gltf_reader_t: the JSON values, buffers, buffer views and accessors of a glTF file
 */

#include "gltf_reader.hpp"
#include "../render/material.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace openrast {

namespace {

// elements of an accessor without a buffer view, which are zeros and take no room in the file
constexpr uint64_t MAX_ZERO_ELEMENTS = uint64_t(1) << 20;

constexpr int BYTE = 5120;
constexpr int UNSIGNED_BYTE = 5121;
constexpr int SHORT = 5122;
constexpr int UNSIGNED_SHORT = 5123;
constexpr int UNSIGNED_INT = 5125;
constexpr int FLOAT = 5126;

// different warnings listed at most, a broken file can have one per node or material
constexpr size_t MAX_WARNINGS = 100;

int base64_value(const char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62; // '-' and '_' are the url safe variant
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool base64_decode(const char *text, size_t size, std::vector<uint8_t> *out) {
    while (size > 0 && text[size - 1] == '=') --size;
    out->clear();
    out->reserve(size / 4 * 3 + 3);
    uint32_t bits = 0;
    int count = 0;
    for (size_t i = 0; i < size; ++i) {
        const int value = base64_value(text[i]);
        if (value < 0) return false;
        bits = bits << 6 | static_cast<uint32_t>(value);
        if (++count == 4) {
            out->push_back(static_cast<uint8_t>(bits >> 16));
            out->push_back(static_cast<uint8_t>(bits >> 8));
            out->push_back(static_cast<uint8_t>(bits));
            bits = 0;
            count = 0;
        }
    }
    if (count == 1) return false;
    if (count == 2) out->push_back(static_cast<uint8_t>(bits >> 4));
    if (count == 3) {
        out->push_back(static_cast<uint8_t>(bits >> 10));
        out->push_back(static_cast<uint8_t>(bits >> 2));
    }
    return true;
}

/**
 * @brief %20 and the like in a uri back to the bytes they stand for
 */
std::string percent_decode(const std::string &uri) {
    std::string out;
    for (size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size() && std::isxdigit(static_cast<unsigned char>(uri[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(uri[i + 2]))) {
            out.push_back(static_cast<char>(std::stoi(uri.substr(i + 1, 2), nullptr, 16)));
            i += 2;
        } else {
            out.push_back(uri[i]);
        }
    }
    return out;
}

int component_size(const int type) {
    switch (type) {
        case BYTE:
        case UNSIGNED_BYTE: return 1;
        case SHORT:
        case UNSIGNED_SHORT: return 2;
        case UNSIGNED_INT:
        case FLOAT: return 4;
        default: return 0;
    }
}

/**
 * @brief one component as a number, normalized integers as the glTF specification maps them
 */
double read_component(const uint8_t *p, const int type, const bool normalized) {
    switch (type) {
        case BYTE: {
            int8_t v;
            std::memcpy(&v, p, 1);
            return normalized ? std::max(v / 127.0, -1.0) : v;
        }
        case UNSIGNED_BYTE: return normalized ? *p / 255.0 : *p;
        case SHORT: {
            int16_t v;
            std::memcpy(&v, p, 2);
            return normalized ? std::max(v / 32767.0, -1.0) : v;
        }
        case UNSIGNED_SHORT: {
            uint16_t v;
            std::memcpy(&v, p, 2);
            return normalized ? v / 65535.0 : v;
        }
        case UNSIGNED_INT: {
            uint32_t v;
            std::memcpy(&v, p, 4);
            return v;
        }
        default: {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
    }
}

} // namespace

bool get_index(const json_t &value, const uint64_t limit, size_t *out) {
    if (!value.is_number()) return false;
    const double n = value.number;
    if (!(n >= 0.0) || n >= static_cast<double>(limit) || n != std::floor(n)) return false;
    *out = static_cast<size_t>(n);
    return true;
}

bool get_size(const json_t &value, const uint64_t fallback, uint64_t *out) {
    if (value.is_null()) {
        *out = fallback;
        return true;
    }
    size_t n;
    if (!get_index(value, uint64_t(1) << 53, &n)) return false;
    *out = n;
    return true;
}

bool get_numbers(const json_t &value, const size_t count, double *out) {
    if (!value.is_array() || value.size() != count) return false;
    for (size_t i = 0; i < count; ++i) {
        const json_t &item = value[i];
        if (!item.is_number() || !std::isfinite(item.number)) return false;
        out[i] = item.number;
    }
    return true;
}

std::string number_text(const size_t n) {
    return std::to_string(n);
}

bool gltf_reader_t::fail(const std::string &why) {
    if (error->empty()) *error = why;
    return false;
}

void gltf_reader_t::warn(const std::string &what) {
    if (warned.size() > MAX_WARNINGS || !warned.insert(what).second) return;
    warnings->push_back(warned.size() <= MAX_WARNINGS ? what : "more warnings are left out, these are the first " + std::to_string(MAX_WARNINGS));
}

bool gltf_reader_t::load_uri(const std::string &uri, std::vector<uint8_t> *bytes, std::string *why, std::string *file) const {
    if (uri.compare(0, 5, "data:") == 0) {
        const size_t comma = uri.find(',');
        if (comma == std::string::npos) {
            *why = "a data uri without data";
            return false;
        }
        const std::string header = uri.substr(5, comma - 5);
        if (header.size() < 7 || header.compare(header.size() - 7, 7, ";base64") != 0) {
            *why = "a data uri that isn't base64";
            return false;
        }
        if (!base64_decode(uri.data() + comma + 1, uri.size() - comma - 1, bytes)) {
            *why = "a data uri with broken base64";
            return false;
        }
        return true;
    }
    if (uri.find("://") != std::string::npos) {
        *why = uri + " is not a file next to the model";
        return false;
    }
    const std::string name = percent_decode(uri);
    const std::string path = name.empty() ? std::string() : find_file(name[0] == '/' ? name : directory + name);
    if (path.empty() || !read_file(path, bytes)) {
        *why = name + " not found";
        return false;
    }
    if (file) *file = path;
    return true;
}

const gltf_buffer_t *gltf_reader_t::buffer(const size_t index) {
    gltf_buffer_t &b = buffers[index];
    if (!b.tried) {
        b.tried = true;
        b.ok = open_buffer(index, &b);
        if (!b.ok) b.owned = {};
    }
    if (b.ok) return &b;
    fail(b.why);
    return nullptr;
}

bool gltf_reader_t::open_buffer(const size_t index, gltf_buffer_t *b) const {
    const std::string name = "buffer " + number_text(index);
    const json_t &json = doc["buffers"][index];
    uint64_t length;
    if (!get_size(json["byteLength"], UINT64_MAX, &length) || length == UINT64_MAX) {
        b->why = name + " has no byteLength";
        return false;
    }
    const json_t &uri = json["uri"];
    if (uri.is_string()) {
        std::string why;
        if (!load_uri(uri.string, &b->owned, &why)) {
            b->why = name + ": " + why;
            return false;
        }
        b->data = b->owned.data();
        b->size = b->owned.size();
    } else if (index == 0 && bin) {
        b->data = bin;
        b->size = bin_size;
    } else {
        b->why = name + " has no uri and isn't the binary chunk of a .glb";
        return false;
    }
    if (b->size < length) {
        b->why = name + " is shorter than its byteLength";
        return false;
    }
    b->size = static_cast<size_t>(length);
    return true;
}

bool gltf_reader_t::view(const json_t &index_value, const uint8_t **data, size_t *size, size_t *stride) {
    size_t index;
    if (!get_index(index_value, doc["bufferViews"].size(), &index)) return fail("a buffer view that doesn't exist");
    const json_t &json = doc["bufferViews"][index];
    const std::string name = "buffer view " + number_text(index);

    size_t buffer_index;
    if (!get_index(json["buffer"], doc["buffers"].size(), &buffer_index)) return fail(name + " names no buffer");
    const gltf_buffer_t *b = buffer(buffer_index);
    if (!b) return false;

    uint64_t offset;
    uint64_t length;
    uint64_t byte_stride;
    if (!get_size(json["byteOffset"], 0, &offset) || !get_size(json["byteLength"], UINT64_MAX, &length) ||
        !get_size(json["byteStride"], 0, &byte_stride) || length == UINT64_MAX || byte_stride > 252) {
        return fail(name + " has a bad byteOffset, byteLength or byteStride");
    }
    if (offset > b->size || length > b->size - offset) return fail(name + " goes past the end of its buffer");

    *data = b->data + offset;
    *size = static_cast<size_t>(length);
    *stride = static_cast<size_t>(byte_stride);
    return true;
}

bool gltf_reader_t::locate(const json_t &index_value, const int min_components, const int max_components, const uint64_t max_count,
                           gltf_accessor_t *found, const char *what) {
    size_t index;
    if (!get_index(index_value, doc["accessors"].size(), &index)) return fail(std::string(what) + ": an accessor that doesn't exist");
    const json_t &json = doc["accessors"][index];
    const std::string name = std::string(what) + ", accessor " + number_text(index);

    const json_t &type = json["type"];
    const int components = !type.is_string() ? 0
                         : type.string == "SCALAR" ? 1
                         : type.string == "VEC2"   ? 2
                         : type.string == "VEC3"   ? 3
                         : type.string == "VEC4"   ? 4
                         : type.string == "MAT4"   ? 16
                                                   : 0;
    if (components < min_components || components > max_components) return fail(name + " has the wrong type");

    size_t component_type;
    if (!get_index(json["componentType"], 6000, &component_type) || component_size(static_cast<int>(component_type)) == 0) {
        return fail(name + " has an unknown componentType");
    }
    uint64_t count;
    if (!get_size(json["count"], 0, &count) || count == 0) return fail(name + " has a bad count");
    if (count > max_count || (json["bufferView"].is_null() && count > MAX_ZERO_ELEMENTS)) {
        return fail("the model has more than " + std::to_string(max_triangles) + " triangles or three times as many vertices");
    }

    found->component_type = static_cast<int>(component_type);
    found->components = components;
    found->count = static_cast<size_t>(count);
    found->normalized = json["normalized"].kind == json_t::BOOLEAN && json["normalized"].boolean;
    found->sparse = json["sparse"].is_object() ? &json["sparse"] : nullptr;
    found->data = nullptr;

    const size_t element = static_cast<size_t>(component_size(found->component_type) * components);
    if (!json["bufferView"].is_null()) {
        const uint8_t *data;
        size_t size;
        size_t stride;
        if (!view(json["bufferView"], &data, &size, &stride)) return false;
        if (stride == 0) stride = element;
        uint64_t offset;
        if (!get_size(json["byteOffset"], 0, &offset)) return fail(name + " has a bad byteOffset");
        if (stride < element) return fail(name + " has elements that overlap");
        // the last element has to end inside the view, (count - 1) * stride can't overflow: both are small
        const uint64_t needed = offset + (count - 1) * stride + element;
        if (offset > size || needed > size) return fail(name + " goes past the end of its buffer view");
        found->data = data + offset;
        found->stride = stride;
    }
    return true;
}

bool gltf_reader_t::copy_floats(const gltf_accessor_t &accessor, std::vector<float> *values, const char *what) {
    const size_t components = static_cast<size_t>(accessor.components);
    const size_t size = static_cast<size_t>(component_size(accessor.component_type));
    values->assign(accessor.count * components, 0.0f);
    if (accessor.data) {
        for (size_t i = 0; i < accessor.count; ++i) {
            const uint8_t *element = accessor.data + i * accessor.stride;
            for (size_t c = 0; c < components; ++c) {
                (*values)[i * components + c] = static_cast<float>(read_component(element + c * size, accessor.component_type, accessor.normalized));
            }
        }
    }
    return !accessor.sparse || apply_sparse(accessor, values, nullptr, what);
}

bool gltf_reader_t::read_indices(const json_t &index, std::vector<uint32_t> *values, const char *what) {
    gltf_accessor_t accessor;
    if (!locate(index, 1, 1, 3 * max_triangles + 2, &accessor, what)) return false;
    if (accessor.component_type != UNSIGNED_BYTE && accessor.component_type != UNSIGNED_SHORT &&
        accessor.component_type != UNSIGNED_INT) {
        return fail(std::string(what) + " are not unsigned integers");
    }
    values->assign(accessor.count, 0);
    if (accessor.data) {
        for (size_t i = 0; i < accessor.count; ++i) {
            (*values)[i] = static_cast<uint32_t>(read_component(accessor.data + i * accessor.stride, accessor.component_type, false));
        }
    }
    return !accessor.sparse || apply_sparse(accessor, nullptr, values, what);
}

bool gltf_reader_t::apply_sparse(const gltf_accessor_t &accessor, std::vector<float> *floats, std::vector<uint32_t> *indices, const char *what) {
    const json_t &sparse = *accessor.sparse;
    const std::string name = std::string(what) + ", sparse accessor";
    uint64_t count;
    if (!get_size(sparse["count"], 0, &count) || count == 0 || count > accessor.count) return fail(name + " has a bad count");

    size_t index_type;
    const json_t &where = sparse["indices"];
    if (!get_index(where["componentType"], 6000, &index_type) ||
        (index_type != UNSIGNED_BYTE && index_type != UNSIGNED_SHORT && index_type != UNSIGNED_INT)) {
        return fail(name + " has indices of a bad componentType");
    }
    const size_t index_size = static_cast<size_t>(component_size(static_cast<int>(index_type)));
    const size_t value_size = static_cast<size_t>(component_size(accessor.component_type));
    const size_t components = static_cast<size_t>(accessor.components);

    const uint8_t *index_data;
    const uint8_t *value_data;
    size_t index_bytes;
    size_t value_bytes;
    size_t unused_stride;
    uint64_t index_offset;
    uint64_t value_offset;
    if (!view(where["bufferView"], &index_data, &index_bytes, &unused_stride) ||
        !view(sparse["values"]["bufferView"], &value_data, &value_bytes, &unused_stride)) {
        return false;
    }
    if (!get_size(where["byteOffset"], 0, &index_offset) || !get_size(sparse["values"]["byteOffset"], 0, &value_offset) ||
        index_offset > index_bytes || count * index_size > index_bytes - index_offset || value_offset > value_bytes ||
        count * value_size * components > value_bytes - value_offset) {
        return fail(name + " goes past the end of its buffer views");
    }

    for (size_t k = 0; k < count; ++k) {
        const size_t target = static_cast<size_t>(read_component(index_data + index_offset + k * index_size, static_cast<int>(index_type), false));
        if (target >= accessor.count) return fail(name + " replaces an element past its end");
        const uint8_t *element = value_data + value_offset + k * value_size * components;
        for (size_t c = 0; c < components; ++c) {
            const double value = read_component(element + c * value_size, accessor.component_type, accessor.normalized);
            if (floats) (*floats)[target * components + c] = static_cast<float>(value);
            if (indices) (*indices)[target] = static_cast<uint32_t>(value);
        }
    }
    return true;
}

} // namespace openrast
