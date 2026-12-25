/**
 * @file
 * @brief gltf_load(): the GLB container, buffers, accessors, the node tree, primitives and materials of glTF 2.0
 * @note every index, offset and count in the file is checked before it is used: a broken or hostile file fails
 *       with a reason instead of reading past the end of a buffer
 */

#include "gltf.hpp"
#include "json.hpp"
#include "../image/image.hpp"
#include "../render/image_jobs.hpp"
#include "../render/normal_map.hpp"
#include "../render/surface_map.hpp"
#include <algorithm>
#include <cctype>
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

// elements of an accessor without a buffer view, which are zeros and take no room in the file
constexpr uint64_t MAX_ZERO_ELEMENTS = uint64_t(1) << 20;

constexpr uint32_t GLB_MAGIC = 0x46546C67; // "glTF"
constexpr uint32_t GLB_CHUNK_JSON = 0x4E4F534A;
constexpr uint32_t GLB_CHUNK_BIN = 0x004E4942;

constexpr int BYTE = 5120;
constexpr int UNSIGNED_BYTE = 5121;
constexpr int SHORT = 5122;
constexpr int UNSIGNED_SHORT = 5123;
constexpr int UNSIGNED_INT = 5125;
constexpr int FLOAT = 5126;

uint32_t read_u32(const uint8_t *p) {
    uint32_t value;
    std::memcpy(&value, p, sizeof(value)); // glTF is little endian, so is x86
    return value;
}

/**
 * @brief 4 x 4, m[row][column], points are columns: a node's transform takes its points to its parent's space
 */
struct matrix_t {
    double m[4][4];
};

matrix_t identity() {
    matrix_t r{};
    for (int i = 0; i < 4; ++i) r.m[i][i] = 1.0;
    return r;
}

matrix_t multiply(const matrix_t &a, const matrix_t &b) {
    matrix_t r{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
        }
    }
    return r;
}

/**
 * @brief translation * rotation * scale, the rotation a quaternion (x, y, z, w) that gets made unit length
 */
matrix_t trs_matrix(const double (&t)[3], const double (&rotation)[4], const double (&s)[3]) {
    double q[4] = {rotation[0], rotation[1], rotation[2], rotation[3]};
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (length > 0.0 && std::isfinite(length)) {
        for (double &c : q) c /= length;
    } else {
        q[0] = q[1] = q[2] = 0.0;
        q[3] = 1.0;
    }
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double r[3][3] = {
        {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
        {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
        {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)},
    };
    matrix_t result = identity();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) result.m[row][column] = r[row][column] * s[column];
        result.m[row][3] = t[row];
    }
    return result;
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

// different warnings listed at most, a broken file can have one per node or material
constexpr size_t MAX_WARNINGS = 100;

/**
 * @brief a JSON number that is a whole number from 0 to limit - 1
 */
bool get_index(const json_t &value, const uint64_t limit, size_t *out) {
    if (!value.is_number()) return false;
    const double n = value.number;
    if (!(n >= 0.0) || n >= static_cast<double>(limit) || n != std::floor(n)) return false;
    *out = static_cast<size_t>(n);
    return true;
}

/**
 * @brief an optional whole number from 0 to 2^53, fallback when it isn't there
 */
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

/**
 * @brief an array of exactly count finite numbers
 */
bool get_numbers(const json_t &value, const size_t count, double *out) {
    if (!value.is_array() || value.size() != count) return false;
    for (size_t i = 0; i < count; ++i) {
        const json_t &item = value[i];
        if (!item.is_number() || !std::isfinite(item.number)) return false;
        out[i] = item.number;
    }
    return true;
}

/**
 * @brief glTF colors are linear, the renderer works with the sRGB values images have
 */
float linear_to_srgb(const double linear) {
    const double c = linear > 0.0 ? (linear < 1.0 ? linear : 1.0) : 0.0;
    return static_cast<float>(c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055);
}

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

std::string directory_of(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

std::string number_text(const size_t n) {
    return std::to_string(n);
}

/**
 * @brief where the elements of an accessor are
 */
struct accessor_t {
    const uint8_t *data = nullptr; // null when it has no buffer view: all zeros, unless sparse
    size_t stride = 0;
    size_t count = 0;
    int component_type = 0;
    int components = 0;
    bool normalized = false;
    const json_t *sparse = nullptr;
};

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

struct buffer_t {
    bool tried = false;
    bool ok = false;
    std::string why; // it can't be read
    std::vector<uint8_t> owned;
    const uint8_t *data = nullptr;
    size_t size = 0;
};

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

struct reader_t {
    const json_t &doc;
    const std::string &directory;
    const uint8_t *bin; // the BIN chunk of a .glb, null for a .gltf
    size_t bin_size;
    std::vector<std::string> *warnings;
    std::string *error;
    uint64_t max_triangles;
    std::vector<buffer_t> buffers;
    building_t out;
    std::vector<material_use_t> material_uses; // per material
    uint64_t empty_placements = 0; // primitives placed that added no triangles
    std::set<std::string> warned;  // each warning is listed once

    bool fail(const std::string &why) {
        if (error->empty()) *error = why;
        return false;
    }

    void warn(const std::string &what) {
        if (warned.size() > MAX_WARNINGS || !warned.insert(what).second) return;
        warnings->push_back(warned.size() <= MAX_WARNINGS ? what : "more warnings are left out, these are the first " + std::to_string(MAX_WARNINGS));
    }

    /**
     * @brief the bytes a uri names: a data uri, or a file relative to the glTF file
     * @param file when not null and the uri names a file, gets where it was found
     */
    bool load_uri(const std::string &uri, std::vector<uint8_t> *bytes, std::string *why, std::string *file = nullptr) const {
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

    const buffer_t *buffer(const size_t index) {
        buffer_t &b = buffers[index];
        if (!b.tried) {
            b.tried = true;
            b.ok = open_buffer(index, &b);
            if (!b.ok) b.owned = {};
        }
        if (b.ok) return &b;
        fail(b.why);
        return nullptr;
    }

    bool open_buffer(const size_t index, buffer_t *b) const {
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

    /**
     * @brief the bytes of a buffer view and its byteStride (0 when it has none)
     */
    bool view(const json_t &index_value, const uint8_t **data, size_t *size, size_t *stride) {
        size_t index;
        if (!get_index(index_value, doc["bufferViews"].size(), &index)) return fail("a buffer view that doesn't exist");
        const json_t &json = doc["bufferViews"][index];
        const std::string name = "buffer view " + number_text(index);

        size_t buffer_index;
        if (!get_index(json["buffer"], doc["buffers"].size(), &buffer_index)) return fail(name + " names no buffer");
        const buffer_t *b = buffer(buffer_index);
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

    /**
     * @brief checks an accessor and finds its data, it has to have one of the given numbers of components and at most
     *        max_count elements
     */
    bool locate(const json_t &index_value, const int min_components, const int max_components, const uint64_t max_count,
                accessor_t *found, const char *what) {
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

    /**
     * @brief the elements of an accessor as floats, components after each other, with the sparse ones put in
     */
    bool read_floats(const json_t &index, const int min_components, const int max_components, std::vector<float> *values,
                     accessor_t *accessor, const char *what) {
        const uint64_t room = 3 * max_triangles - out.vertices.size();
        if (!locate(index, min_components, max_components, room, accessor, what)) return false;
        const size_t components = static_cast<size_t>(accessor->components);
        const size_t size = static_cast<size_t>(component_size(accessor->component_type));
        values->assign(accessor->count * components, 0.0f);
        if (accessor->data) {
            for (size_t i = 0; i < accessor->count; ++i) {
                const uint8_t *element = accessor->data + i * accessor->stride;
                for (size_t c = 0; c < components; ++c) {
                    (*values)[i * components + c] = static_cast<float>(read_component(element + c * size, accessor->component_type, accessor->normalized));
                }
            }
        }
        return !accessor->sparse || apply_sparse(*accessor, values, nullptr, what);
    }

    /**
     * @brief the elements of a SCALAR accessor of unsigned integers, for indices
     */
    bool read_indices(const json_t &index, std::vector<uint32_t> *values, const char *what) {
        accessor_t accessor;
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

    /**
     * @brief replaces the elements a sparse accessor lists, in floats or in indices
     */
    bool apply_sparse(const accessor_t &accessor, std::vector<float> *floats, std::vector<uint32_t> *indices, const char *what) {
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

    /**
     * @brief the transform of a node relative to its parent: its matrix, or translation * rotation * scale
     */
    bool node_matrix(const json_t &node, const size_t index, matrix_t *result) {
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
        *result = trs_matrix(t, q, s);
        return true;
    }

    /**
     * @brief the transforms of the instances of EXT_mesh_gpu_instancing, relative to their node: translation,
     *        rotation and scale per instance, those an instance lacks are 0, no turn and 1
     */
    bool instance_matrices(const json_t &attributes, const size_t node, std::vector<matrix_t> *instances) {
        const std::string name = "node " + number_text(node) + " instances";
        const char *const keys[3] = {"TRANSLATION", "ROTATION", "SCALE"};
        const int components[3] = {3, 4, 3};
        std::vector<float> values[3];
        size_t count = 0;
        for (int k = 0; k < 3; ++k) {
            if (attributes[keys[k]].is_null()) continue;
            accessor_t accessor;
            if (!read_floats(attributes[keys[k]], components[k], components[k], &values[k], &accessor, (name + " " + keys[k]).c_str())) return false;
            if (count != 0 && accessor.count != count) return fail(name + ": TRANSLATION, ROTATION and SCALE have different counts");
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
            (*instances)[i] = trs_matrix(t, q, s);
        }
        return true;
    }

    /**
     * @brief appends the triangles of every primitive of mesh, moved by transform
     */
    bool add_mesh(const size_t mesh_index, const matrix_t &transform) {
        const json_t &mesh = doc["meshes"][mesh_index];
        const json_t &primitives = mesh["primitives"];
        if (!primitives.is_array()) return fail("mesh " + number_text(mesh_index) + " has no primitives");

        // normals turn with the inverse transpose of the upper 3 x 3, which is its cofactor matrix divided by the
        // determinant; a negative determinant mirrors, and the triangles have to be wound the other way round
        const double (*m)[4] = transform.m;
        double cofactor[3][3];
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                const int r1 = (row + 1) % 3, r2 = (row + 2) % 3, c1 = (column + 1) % 3, c2 = (column + 2) % 3;
                cofactor[row][column] = m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
            }
        }
        const double determinant = m[0][0] * cofactor[0][0] + m[0][1] * cofactor[0][1] + m[0][2] * cofactor[0][2];
        const bool mirrored = determinant < 0.0;

        for (size_t p = 0; p < primitives.size(); ++p) {
            const size_t corners_before = out.corners.size();
            if (!add_primitive(primitives[p], mesh_index, p, transform, cofactor, mirrored)) return false;
            // the triangles limit how often primitives with triangles can be placed, this those without: points and
            // lines placed by a million nodes would only keep the loader busy
            if (out.corners.size() == corners_before && ++empty_placements > max_triangles) {
                return fail("the scene places primitives without triangles more than " + std::to_string(max_triangles) + " times");
            }
        }
        return true;
    }

    bool add_primitive(const json_t &primitive, const size_t mesh_index, const size_t primitive_index, const matrix_t &transform,
                       const double (&cofactor)[3][3], const bool mirrored) {
        const std::string name = "mesh " + number_text(mesh_index) + " primitive " + number_text(primitive_index);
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
        const json_t &attributes = primitive["attributes"];
        if (attributes["POSITION"].is_null()) {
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
        const texture_uv_t &uv = use.uv;
        const std::string texcoord_name = "TEXCOORD_" + std::to_string(uv.set);

        accessor_t accessor;
        std::vector<float> positions;
        if (!read_floats(attributes["POSITION"], 3, 3, &positions, &accessor, (name + " positions").c_str())) return false;
        const size_t count = accessor.count;

        std::vector<float> normals;
        std::vector<float> texcoords;
        std::vector<float> colors;
        accessor_t colors_accessor;
        if (!attributes["NORMAL"].is_null()) {
            if (!read_floats(attributes["NORMAL"], 3, 3, &normals, &accessor, (name + " normals").c_str())) return false;
            if (accessor.count != count) return fail(name + " has a different number of normals and positions");
        }
        if (!attributes[texcoord_name.c_str()].is_null()) {
            if (!read_floats(attributes[texcoord_name.c_str()], 2, 2, &texcoords, &accessor, (name + " texture coordinates").c_str())) return false;
            if (accessor.count != count) return fail(name + " has a different number of texture coordinates and positions");
        }
        if (!attributes["COLOR_0"].is_null()) {
            if (!read_floats(attributes["COLOR_0"], 3, 4, &colors, &colors_accessor, (name + " colors").c_str())) return false;
            if (colors_accessor.count != count) return fail(name + " has a different number of colors and positions");
        }

        // the corners of the triangles, as indices into this primitive's vertices
        std::vector<uint32_t> indices;
        if (!primitive["indices"].is_null()) {
            if (!read_indices(primitive["indices"], &indices, (name + " indices").c_str())) return false;
        } else {
            indices.resize(count);
            for (size_t i = 0; i < count; ++i) indices[i] = static_cast<uint32_t>(i);
        }
        for (const uint32_t i : indices) {
            if (i >= count) return fail(name + " has an index past its vertices");
        }

        std::vector<uint32_t> triangles; // 3 indices each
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
        if (out.corners.size() / 3 + triangles.size() / 3 > max_triangles) {
            return fail("the model has more than " + std::to_string(max_triangles) + " triangles or three times as many vertices");
        }

        // the vertices, moved into the space of the scene
        const uint32_t first_vertex = static_cast<uint32_t>(out.vertices.size());
        const uint32_t first_normal = static_cast<uint32_t>(out.normals.size());
        const uint32_t first_texcoord = static_cast<uint32_t>(out.texcoords.size());
        const size_t color_components = static_cast<size_t>(colors_accessor.components);
        for (size_t i = 0; i < count; ++i) {
            const double x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
            vertex_t vertex;
            vertex.pos.x = static_cast<float>(transform.m[0][0] * x + transform.m[0][1] * y + transform.m[0][2] * z + transform.m[0][3]);
            vertex.pos.y = static_cast<float>(transform.m[1][0] * x + transform.m[1][1] * y + transform.m[1][2] * z + transform.m[1][3]);
            vertex.pos.z = static_cast<float>(transform.m[2][0] * x + transform.m[2][1] * y + transform.m[2][2] * z + transform.m[2][3]);
            vertex.pos.w = 1.0f;
            vertex.color = WHITE;
            if (!colors.empty()) {
                const float *c = &colors[i * color_components];
                const auto channel = [](const float value) { return static_cast<uint32_t>(linear_to_srgb(value) * 255.0f + 0.5f); };
                vertex.color = COLOR(channel(c[0]), channel(c[1]), channel(c[2]));
                // the alpha only counts for blended materials, see mesh_build()
                if (color_components == 4) vertex.color = (vertex.color & 0x00FFFFFFu) | static_cast<uint32_t>(std::max(0.0f, std::min(c[3], 1.0f)) * 255.0f + 0.5f) << 24;
            }
            out.vertices.push_back(vertex);

            if (!normals.empty()) {
                const double nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
                const double sign = mirrored ? -1.0 : 1.0;
                double turned[3];
                for (int row = 0; row < 3; ++row) turned[row] = sign * (cofactor[row][0] * nx + cofactor[row][1] * ny + cofactor[row][2] * nz);
                out.normals.push_back(unit(turned));
            }
            if (!texcoords.empty()) {
                // the transform of the material's texture applied here, then glTF's v down the image becomes v up
                const double u = texcoords[i * 2], v = texcoords[i * 2 + 1];
                const double *t = uv.transform.m;
                out.texcoords.push_back({static_cast<float>(t[0] * u + t[1] * v + t[2]), static_cast<float>(1.0 - (t[3] * u + t[4] * v + t[5]))});
            }
        }

        for (size_t t = 0; t + 2 < triangles.size(); t += 3) {
            uint32_t corner[3] = {triangles[t], triangles[t + 1], triangles[t + 2]};
            if (mirrored) std::swap(corner[1], corner[2]);

            // without normals in the file a primitive is flat, as the glTF specification says
            uint32_t flat = OBJ_IDX_NONE;
            if (normals.empty()) {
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
                idx.vt = texcoords.empty() ? OBJ_IDX_NONE : first_texcoord + k;
                idx.vn = normals.empty() ? flat : first_normal + k;
                out.corners.push_back(idx);
            }
            out.face_materials.push_back(material);
        }
        return true;
    }

    static vec3f_t unit(const double (&v)[3]) {
        const double length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (!(length > 0.0) || !std::isfinite(length)) return {0.0f, 0.0f, 0.0f};
        return {static_cast<float>(v[0] / length), static_cast<float>(v[1] / length), static_cast<float>(v[2] / length)};
    }

    /**
     * @brief walks the node tree of the scene and adds the meshes it places
     */
    bool add_scene() {
        const json_t &nodes = doc["nodes"];
        const json_t &scenes = doc["scenes"];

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
            std::vector<bool> child(nodes.size(), false);
            for (size_t i = 0; i < nodes.size(); ++i) {
                const json_t &children = nodes[i]["children"];
                for (size_t k = 0; k < children.size(); ++k) {
                    size_t c;
                    if (get_index(children[k], nodes.size(), &c)) child[c] = true;
                }
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!child[i]) roots.push_back(i);
            }
        } else {
            // neither scenes nor nodes, only meshes: each as it is
            for (size_t m = 0; m < doc["meshes"].size(); ++m) {
                if (!add_mesh(m, identity())) return false;
            }
            return true;
        }

        // glTF gives every node one place in the tree. a node listed again, also one that would close a cycle, is
        // left out there, so the walk visits each node once at most
        std::vector<bool> placed(nodes.size(), false);
        struct visit_t {
            size_t node;
            matrix_t parent;
        };
        std::vector<visit_t> stack;
        const auto push = [&](const size_t node, const matrix_t &parent) {
            if (placed[node]) {
                warn("node " + number_text(node) + " has more than one place in the node tree, only the first is used");
                return;
            }
            placed[node] = true;
            stack.push_back({node, parent});
        };
        for (size_t i = roots.size(); i-- > 0;) push(roots[i], identity());

        while (!stack.empty()) {
            const visit_t visit = stack.back();
            stack.pop_back();

            const json_t &node = nodes[visit.node];
            matrix_t local;
            if (!node_matrix(node, visit.node, &local)) return false;
            const matrix_t world = multiply(visit.parent, local);

            if (!node["mesh"].is_null()) {
                size_t mesh;
                if (!get_index(node["mesh"], doc["meshes"].size(), &mesh)) return fail("node " + number_text(visit.node) + " names a mesh that doesn't exist");
                const json_t &instancing = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
                if (instancing.is_object()) {
                    // the mesh once per instance, each moved by its own transform within the node
                    std::vector<matrix_t> instances;
                    if (!instance_matrices(instancing, visit.node, &instances)) return false;
                    for (const matrix_t &instance : instances) {
                        if (!add_mesh(mesh, multiply(world, instance))) return false;
                    }
                } else if (!add_mesh(mesh, world)) {
                    return false;
                }
            }

            // the children in reverse, so the first comes off the stack first
            const json_t &children = node["children"];
            for (size_t k = children.size(); k-- > 0;) {
                size_t child;
                if (!get_index(children[k], nodes.size(), &child)) return fail("node " + number_text(visit.node) + " has a child that doesn't exist");
                push(child, world);
            }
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
                if (!get_index((*info)["index"], doc["textures"].size(), &texture) ||
                    !get_index(doc["textures"][texture]["source"], doc["images"].size(), &index) || !sources[index].name.empty()) {
                    continue;
                }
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

        if (!get_index(doc["textures"][texture]["source"], doc["images"].size(), image)) {
            warn("texture " + number_text(texture) + " has no PNG or JPEG image (KTX2 and WebP are not supported), its materials get no texture");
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
           std::vector<std::string> *warnings, std::string *error, const size_t max_triangles) {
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

    reader_t reader{doc, directory, bin, bin_size, warnings, error, max_triangles, {}, {}, {}, 0, {}, {}, {}};

    // extensions a file can't be read without: those OpenRast reads, those it can show the model without (saying
    // what is left out), and the others: compressed meshes, for example, can't be shown at all
    const json_t &required = doc["extensionsRequired"];
    for (size_t i = 0; i < required.size(); ++i) {
        if (!required[i].is_string()) continue; // names nothing
        const std::string &extension = required[i].string;
        if (extension == "KHR_mesh_quantization" || extension == "KHR_texture_transform" || extension == "EXT_mesh_gpu_instancing" ||
            extension == "KHR_materials_pbrSpecularGlossiness" || extension == "KHR_materials_emissive_strength" || extension == "KHR_materials_unlit") {
            continue;
        }
        if (extension.compare(0, 14, "KHR_materials_") == 0) {
            reader.warn("the material extension " + extension + " is left out");
        } else if (extension == "KHR_lights_punctual" || extension == "EXT_lights_image_based") {
            reader.warn("the lights of the file (" + extension + ") are left out, OpenRast lights the model itself");
        } else if (extension == "KHR_texture_basisu" || extension == "EXT_texture_webp" || extension == "EXT_texture_avif") {
            reader.warn("the textures in " + extension + " are left out, OpenRast reads PNG and JPEG");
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
                std::vector<std::string> *warnings, std::string *error, const size_t max_triangles) try {
    std::memset(model, 0, sizeof(*model));
    *library = material_library_t{};
    error->clear();
    if (!parse(data, size, directory, model, library, warnings, error, std::min(max_triangles, GLTF_MAX_TRIANGLES))) {
        *library = material_library_t{};
        return false;
    }
    return true;
} catch (const std::bad_alloc &) {
    *library = material_library_t{};
    *error = "out of memory while reading the glTF file";
    return false;
} catch (const std::length_error &) {
    *library = material_library_t{};
    *error = "out of memory while reading the glTF file";
    return false;
}

bool gltf_load(const char *path, obj_model *model, material_library_t *library, std::vector<std::string> *warnings, std::string *error) {
    std::memset(model, 0, sizeof(*model));
    *library = material_library_t{};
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
    return gltf_parse(bytes.data(), bytes.size(), directory_of(path), model, library, warnings, error);
}

} // namespace openrast
