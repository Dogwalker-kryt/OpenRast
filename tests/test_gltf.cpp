/**
 * @file
 * @brief glTF tests: the JSON parser, then gltf_parse() on files made here in memory, as .gltf with data uris and as
 *        .glb: accessors (interleaved, sparse, quantized), node transforms, strips and fans, materials and textures,
 *        scenes, broken files and the limits. a cube from glTF and from obj builds the same render mesh
 */

#include "test_common.hpp"
#include "../src/gltf/gltf.hpp"
#include "../src/gltf/json.hpp"
#include "../src/image/deflate.hpp"
#include "../src/image/image.hpp"
#include "../src/image/inflate.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/surface_map.hpp"
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------------------- JSON

bool parse_json(const std::string &text, json_t *value, std::string *error) {
    return json_parse(text.data(), text.size(), value, error);
}

void test_json_values() {
    json_t v;
    std::string error;
    const bool ok = parse_json("{\"a\": [1, 2.5, -3e2, true, false, null, \"x\\u00e9\\ud83d\\ude00\\n\"], \"b\": {}, \"c\": \"\"}", &v, &error);
    CHECK(ok, "%s", error.c_str());
    CHECK(v.is_object() && v.size() == 3, "kind %d, size %zu", v.kind, v.size());
    const json_t &a = v["a"];
    CHECK(a.is_array() && a.size() == 7, "size %zu", a.size());
    CHECK(a[0].is_number() && a[0].number == 1.0 && a[1].number == 2.5 && a[2].number == -300.0, "numbers");
    CHECK(a[3].kind == json_t::BOOLEAN && a[3].boolean && a[4].kind == json_t::BOOLEAN && !a[4].boolean, "booleans");
    CHECK(a[5].is_null(), "null");
    CHECK(a[6].is_string() && a[6].string == "x\xC3\xA9\xF0\x9F\x98\x80\n", "string with escapes: %s", a[6].string.c_str());
    CHECK(v["b"].is_object() && v["b"].size() == 0, "empty object");
    CHECK(v["c"].is_string() && v["c"].string.empty(), "empty string");

    // what isn't there is null, also asked of the wrong kind of value
    CHECK(v["missing"].is_null() && a[7].is_null() && a["x"].is_null() && v[size_t(0)].is_null() && a[0]["x"].is_null(), "missing values");
    CHECK(v["missing"]["deeper"][3].is_null(), "missing values chained");
    CHECK(a[1].number_or(7.0) == 2.5 && a[5].number_or(7.0) == 7.0, "number_or");

    // the last of members with the same name wins, as in most JSON readers
    CHECK(parse_json("{\"k\": 1, \"j\": 5, \"k\": 2}", &v, &error) && v["k"].number == 2.0 && v["j"].number == 5.0, "duplicate names");

    // a big object: every member is found, whatever the order in the text
    std::string text = "{";
    for (int i = 0; i < 1000; ++i) text += (i ? ",\"m" : "\"m") + std::to_string((i * 389) % 1000) + "\":" + std::to_string((i * 389) % 1000);
    text += "}";
    CHECK(parse_json(text, &v, &error), "%s", error.c_str());
    int found = 0;
    for (int i = 0; i < 1000; ++i) found += v[("m" + std::to_string(i)).c_str()].number == i;
    CHECK(found == 1000, "%d of 1000 members found", found);
    CHECK(v["m1000"].is_null() && v["m"].is_null() && v[""].is_null(), "names that aren't there");

    // numbers JSON allows that don't fit a double, and -0
    CHECK(parse_json("[1e999, -1e999, 1e-400, -0, 0.1, 123456789012345678901234567890]", &v, &error), "%s", error.c_str());
    CHECK(std::isinf(v[size_t(0)].number) && v[size_t(0)].number > 0 && std::isinf(v[1].number) && v[1].number < 0, "inf");
    CHECK(v[2].number == 0.0 && v[3].number == 0.0 && std::signbit(v[3].number), "zeros");
    CHECK(v[4].number == 0.1 && v[5].number == 123456789012345678901234567890.0, "rounding");

    // a byte order mark is skipped, a lone surrogate becomes U+FFFD, \u0000 stays in the string
    CHECK(parse_json("\xEF\xBB\xBF [true]", &v, &error) && v[size_t(0)].boolean, "byte order mark: %s", error.c_str());
    CHECK(parse_json("\"a\\ud800b\\udc00\"", &v, &error) && v.string == "a\xEF\xBF\xBD" "b\xEF\xBF\xBD", "lone surrogates");
    CHECK(parse_json("\"a\\u0000b\"", &v, &error) && v.string.size() == 3 && v.string[1] == '\0', "\\u0000");
}

void test_json_errors() {
    json_t v;
    std::string error;
    const char *const broken[] = {
        "", " ", "[1,]", "{\"a\":1,}", "['a']", "{a:1}", "01", ".5", "1.", "+1", "1e", "-", "\"abc", "[1", "{\"a\"",
        "{\"a\" 1}", "tru", "nul", "falsey", "[1] x", "\"\\x\"", "\"\\u12g4\"", "\"a\nb\"", "NaN", "Infinity", "// c\n1",
        "[1 2]", "{,}", "{\"a\":1}}",
    };
    for (const char *text : broken) {
        error.clear();
        const bool ok = parse_json(text, &v, &error);
        CHECK(!ok && !error.empty() && v.is_null(), "accepted %s", text);
    }

    // where it failed, as line and column
    CHECK(!parse_json("{\n  \"a\": tru\n}", &v, &error) && error == "line 2, column 8: expected a value", "%s", error.c_str());
    CHECK(!parse_json("[1,\n\n 2,]", &v, &error) && error.compare(0, 17, "line 3, column 4:") == 0, "%s", error.c_str());

    // nested as deep as allowed, and one deeper
    const std::string deepest = std::string(JSON_MAX_DEPTH, '[') + std::string(JSON_MAX_DEPTH, ']');
    const std::string too_deep = std::string(JSON_MAX_DEPTH + 1, '[') + std::string(JSON_MAX_DEPTH + 1, ']');
    CHECK(parse_json(deepest, &v, &error), "%s", error.c_str());
    CHECK(!parse_json(too_deep, &v, &error) && error.find("nested too deep") != std::string::npos, "%s", error.c_str());

    // a number in a text that doesn't end after it, as in a .glb whose JSON chunk is followed by binary data
    const std::string glued = "[25]9";
    CHECK(json_parse(glued.data(), 4, &v, &error) && v[size_t(0)].number == 25.0, "%s", error.c_str());
}

void test_json_locale() {
    // numbers read the same where the decimal point is a comma
    const std::string previous = std::setlocale(LC_ALL, nullptr);
    if (!std::setlocale(LC_ALL, "de_DE.UTF-8") && !std::setlocale(LC_ALL, "de_DE.utf8")) {
        printf("  skipped the JSON locale test, there is no de_DE.UTF-8 locale\n");
        return;
    }
    json_t v;
    std::string error;
    const bool ok = parse_json("[1.5, -2.25e1]", &v, &error);
    std::setlocale(LC_ALL, previous.c_str());
    CHECK(ok && v[size_t(0)].number == 1.5 && v[1].number == -22.5, "%s %g %g", error.c_str(), v[size_t(0)].number, v[1].number);
}

// ---------------------------------------------------------------------------------------------------------- glTF

std::string base64(const std::vector<uint8_t> &bytes) {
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

std::string text_of(const size_t n) { return std::to_string(n); }

/**
 * @brief a glTF file in the making: one buffer, and lists of JSON objects for the rest
 */
struct doc_t {
    std::vector<uint8_t> bin;
    std::vector<std::string> views, accessors, meshes, nodes, materials, textures, images;
    std::string scenes;     // the whole array, left out when empty
    std::string extra;      // more members of the top object, each followed by a ','
    std::string asset = "{\"version\":\"2.0\"}";

    /**
     * @brief values at the end of the buffer, 4 byte aligned, and a buffer view of them
     * @return the index of the buffer view
     */
    template <typename T>
    size_t view_of(const std::initializer_list<T> values, const size_t stride = 0) {
        while (bin.size() % 4) bin.push_back(0);
        const size_t offset = bin.size();
        for (const T value : values) {
            uint8_t raw[sizeof(T)];
            std::memcpy(raw, &value, sizeof(T));
            bin.insert(bin.end(), raw, raw + sizeof(T));
        }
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
    size_t floats(const std::initializer_list<float> values, const char *type) {
        const size_t components = std::strncmp(type, "VEC", 3) == 0 ? static_cast<size_t>(type[3] - '0') : 1;
        return accessor(view_of(values), 0, 5126, values.size() / components, type);
    }

    size_t indices(const std::initializer_list<uint16_t> values) { return accessor(view_of(values), 0, 5123, values.size(), "SCALAR"); }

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
            {"materials", &materials}, {"textures", &textures}, {"images", &images},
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
    bool ok = false;

    loaded_t() = default;
    explicit loaded_t(const std::string &bytes, const size_t max_triangles = GLTF_MAX_TRIANGLES) { load(bytes, max_triangles); }
    ~loaded_t() { obj_free(&model); }
    loaded_t(const loaded_t &) = delete;
    loaded_t &operator=(const loaded_t &) = delete;

    void load(const std::string &bytes, const size_t max_triangles = GLTF_MAX_TRIANGLES) {
        obj_free(&model);
        warnings.clear();
        ok = gltf_parse(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), "", &model, &library, &warnings, &error, max_triangles);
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

bool near(const vec3f_t a, const vec3f_t b, const float tolerance = 1e-5f) {
    return std::fabs(a.x - b.x) <= tolerance && std::fabs(a.y - b.y) <= tolerance && std::fabs(a.z - b.z) <= tolerance;
}

bool near2(const vec2f_t a, const vec2f_t b) { return std::fabs(a.x - b.x) <= 1e-6f && std::fabs(a.y - b.y) <= 1e-6f; }

/**
 * @brief the triangle of corners t * 3 .. t * 3 + 2 faces where its normals point: its winding agrees with them
 */
bool faces_its_normal(const loaded_t &l, const size_t t) {
    const vec3f_t a = l.position(t * 3), b = l.position(t * 3 + 1), c = l.position(t * 3 + 2);
    const vec3f_t e1 = {b.x - a.x, b.y - a.y, b.z - a.z}, e2 = {c.x - a.x, c.y - a.y, c.z - a.z};
    const vec3f_t cross = {e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
    const vec3f_t n = l.normal(t * 3);
    return cross.x * n.x + cross.y * n.y + cross.z * n.z > 0.0f;
}

void test_triangle() {
    // the smallest file: one triangle, positions only, as .gltf and as .glb
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    d.nodes.push_back("{\"mesh\":0}");
    d.scenes = "[{\"nodes\":[0]}]";

    for (const bool glb : {false, true}) {
        loaded_t l(glb ? d.glb() : d.json());
        CHECK(l.ok, "%s: %s", glb ? "glb" : "gltf", l.error.c_str());
        if (!l.ok) continue;
        const obj_model &m = l.model;
        CHECK(m.vertex_count == 3 && m.face_count == 1 && m.corner_count == 3 && m.texcoords_count == 0, "%zu vertices, %zu faces", m.vertex_count, m.face_count);
        CHECK(m.faces[0].count == 3 && m.faces[0].indexes == m.corners && m.faces[0].material == OBJ_IDX_NONE, "face");
        CHECK(near(l.position(1), {1, 0, 0}) && near(l.position(2), {0, 1, 0}) && m.vertices[0].pos.w == 1.0f, "positions");
        CHECK(m.vertices[0].color == WHITE, "no vertex colors: white");
        // no normals in the file: flat ones, as the glTF specification says
        CHECK(m.normals_count == 1 && near(l.normal(0), {0, 0, 1}) && m.corners[2].vn == 0, "flat normal");
        CHECK(m.corners[0].vt == OBJ_IDX_NONE, "no texture coordinates");
        CHECK(m.material_name_count == 0 && l.library.materials.empty() && l.warnings.empty(), "nothing else");
    }

    // without padding after the JSON, the binary chunk right after it and not aligned
    d.asset = "{\"version\":\"2.0\" }";
    const std::string unpadded = d.glb(false);
    loaded_t l(unpadded);
    CHECK(unpadded.size() % 4 != 0 && l.ok && near(l.position(1), {1, 0, 0}), "unpadded glb: %s", l.error.c_str());
}

void test_attributes() {
    // positions and normals interleaved in one buffer view, texture coordinates and colors of their own, 16 bit indices
    doc_t d;
    const size_t view = d.view_of<float>({0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1}, 24);
    const size_t positions = d.accessor(view, 0, 5126, 4, "VEC3");
    const size_t normals = d.accessor(view, 12, 5126, 4, "VEC3");
    const size_t texcoords = d.floats({0, 1, 1, 1, 1, 0, 0, 0}, "VEC2");
    const size_t colors = d.floats({1, 0.5f, 0, 1, 1, 0.5f, 0, 1, 1, 0.5f, 0, 1, 1, 0.5f, 0, 1}, "VEC4");
    const size_t byte_colors = d.accessor(d.view_of<uint8_t>({255, 0, 128, 0, 255, 0, 128, 0, 255, 0, 128, 0, 255, 0, 128, 0}, 4), 0, 5121, 4, "VEC3", true);
    const size_t indices = d.indices({0, 1, 2, 0, 2, 3});
    const std::string attributes = "\"POSITION\":" + text_of(positions) + ",\"NORMAL\":" + text_of(normals) + ",\"TEXCOORD_0\":" + text_of(texcoords);
    d.meshes.push_back("{\"primitives\":[{\"attributes\":{" + attributes + ",\"COLOR_0\":" + text_of(colors) + "},\"indices\":" + text_of(indices) +
                       "},{\"attributes\":{" + attributes + ",\"COLOR_0\":" + text_of(byte_colors) + "},\"indices\":" + text_of(indices) + "}]}");
    d.nodes.push_back("{\"mesh\":0}");
    d.scenes = "[{\"nodes\":[0]}]";

    loaded_t l(d.json());
    CHECK(l.ok, "%s", l.error.c_str());
    if (!l.ok) return;
    const obj_model &m = l.model;
    CHECK(m.vertex_count == 8 && m.face_count == 4 && m.normals_count == 8 && m.texcoords_count == 8, "%zu vertices, %zu faces", m.vertex_count, m.face_count);
    const uint32_t expected[6] = {0, 1, 2, 0, 2, 3};
    bool corners_ok = true;
    for (size_t i = 0; i < 6; ++i) {
        corners_ok &= m.corners[i].v == expected[i] && m.corners[i].vn == expected[i] && m.corners[i].vt == expected[i];
        corners_ok &= m.corners[6 + i].v == expected[i] + 4 && m.corners[6 + i].vn == expected[i] + 4 && m.corners[6 + i].vt == expected[i] + 4;
    }
    CHECK(corners_ok, "corners point at the vertices of their primitive");
    CHECK(near(l.position(2), {1, 1, 0}) && near(l.normal(2), {0, 0, 1}), "interleaved positions and normals");
    // glTF's v goes down the image, obj's up
    CHECK(near2(m.texcoords[0], {0, 0}) && near2(m.texcoords[1], {1, 0}) && near2(m.texcoords[2], {1, 1}) && near2(m.texcoords[3], {0, 1}), "texture coordinates");
    // linear colors become the sRGB values the renderer works with: 0.5 is 188
    CHECK(m.vertices[0].color == COLOR(255u, 188u, 0u), "float colors: %08x", m.vertices[0].color);
    CHECK(m.vertices[4].color == COLOR(255u, 0u, 188u), "normalized byte colors: %08x", m.vertices[4].color);
    for (size_t t = 0; t < m.face_count; ++t) CHECK(faces_its_normal(l, t), "triangle %zu", t);
}

void test_transforms() {
    // node 0 moves its child, node 1 turns its mesh 90 degrees around z and makes it twice as big
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    d.nodes = {"{\"children\":[1],\"translation\":[10,0,0]}", "{\"mesh\":0,\"rotation\":[0,0,0.70710678,0.70710678],\"scale\":[2,2,2]}"};
    d.scenes = "[{\"nodes\":[0]}]";

    loaded_t l(d.json());
    CHECK(l.ok, "%s", l.error.c_str());
    if (!l.ok) return;
    CHECK(near(l.position(0), {10, 0, 0}) && near(l.position(1), {10, 2, 0}) && near(l.position(2), {8, 0, 0}),
          "translation, rotation, scale: (%g %g %g)", l.position(1).x, l.position(1).y, l.position(1).z);
    CHECK(near(l.normal(0), {0, 0, 1}), "flat normal after the transform");

    // the same as a matrix, column by column
    d.nodes[1] = "{\"mesh\":0,\"matrix\":[0,2,0,0, -2,0,0,0, 0,0,2,0, 0,0,0,1]}";
    l.load(d.json());
    CHECK(l.ok && near(l.position(1), {10, 2, 0}) && near(l.position(2), {8, 0, 0}), "matrix: %s", l.error.c_str());

    // a mirroring transform: the triangles get wound the other way round, so they still face their normals
    doc_t mirrored;
    const size_t p2 = mirrored.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t n2 = mirrored.floats({0, 0, 1, 0, 0, 1, 0, 0, 1}, "VEC3");
    mirrored.mesh("\"POSITION\":" + text_of(p2) + ",\"NORMAL\":" + text_of(n2));
    mirrored.nodes = {"{\"mesh\":0,\"scale\":[-1,1,1]}"};
    mirrored.scenes = "[{\"nodes\":[0]}]";
    l.load(mirrored.json());
    CHECK(l.ok, "%s", l.error.c_str());
    if (l.ok) {
        CHECK(near(l.position(0), {0, 0, 0}) && near(l.position(1), {0, 1, 0}) && near(l.position(2), {-1, 0, 0}), "mirrored corners swapped");
        CHECK(near(l.normal(0), {0, 0, 1}) && faces_its_normal(l, 0), "mirrored normal");
    }

    // without mirroring and without normals: flat normals that face the same way
    mirrored.meshes.clear();
    mirrored.mesh("\"POSITION\":" + text_of(p2));
    l.load(mirrored.json());
    CHECK(l.ok && near(l.normal(0), {0, 0, 1}), "mirrored flat normal");

    // a stretched mesh: normals turn with the inverse transpose, not with the transform itself
    doc_t stretched;
    const size_t p3 = stretched.floats({0, 0, 0, 1, -1, 0, 0, 0, 1}, "VEC3");
    const float s = 0.70710678f;
    const size_t n3 = stretched.floats({s, s, 0, s, s, 0, s, s, 0}, "VEC3");
    stretched.mesh("\"POSITION\":" + text_of(p3) + ",\"NORMAL\":" + text_of(n3));
    stretched.nodes = {"{\"mesh\":0,\"scale\":[1,2,1]}"};
    stretched.scenes = "[{\"nodes\":[0]}]";
    l.load(stretched.json());
    CHECK(l.ok && near(l.normal(0), {0.89442719f, 0.44721360f, 0}), "stretched normal: (%g %g %g)", l.normal(0).x, l.normal(0).y, l.normal(0).z);
}

void test_modes() {
    // a strip and a fan of five vertices each, points and lines, triangles with an index too many
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 2, 0, 0}, "VEC3");
    const size_t around = d.floats({0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, -1, 1, 0}, "VEC3");
    const std::string p = "{\"attributes\":{\"POSITION\":" + text_of(positions) + "}";
    const std::string fan = "{\"attributes\":{\"POSITION\":" + text_of(around) + "}";
    const size_t four = d.indices({0, 1, 2, 3});
    d.meshes.push_back("{\"primitives\":[" + p + ",\"mode\":5}," + fan + ",\"mode\":6}," + p + ",\"mode\":0}," + p + ",\"mode\":1}," + p +
                       ",\"mode\":3}," + p + ",\"indices\":" + text_of(four) + "}]}");
    d.nodes.push_back("{\"mesh\":0}");
    d.scenes = "[{\"nodes\":[0]}]";

    loaded_t l(d.json());
    CHECK(l.ok, "%s", l.error.c_str());
    if (!l.ok) return;
    const uint32_t expected[] = {0, 1, 2, 1, 3, 2, 2, 3, 4,  // the strip: every second triangle turned around
                                 6, 7, 5, 7, 8, 5, 8, 9, 5,  // the fan around the first vertex
                                 // points and lines are left out, then the one whole triangle of four indices
                                 10, 11, 12};
    const size_t count = sizeof(expected) / sizeof(expected[0]);
    CHECK(l.model.corner_count == count, "%zu corners", l.model.corner_count);
    bool same = l.model.corner_count == count;
    for (size_t i = 0; same && i < count; ++i) same = l.model.corners[i].v == expected[i];
    CHECK(same, "strip and fan corners");
    CHECK(l.warned("points and lines are left out") && l.warnings.size() == 1, "%zu warnings", l.warnings.size());
    // the strip faces one side all along, the fan around its first vertex too
    CHECK(near(l.normal(0), {0, 0, -1}) && near(l.normal(3), {0, 0, -1}) && near(l.normal(6), {0, 0, -1}), "strip normals");
    CHECK(near(l.normal(9), {0, 0, 1}) && near(l.normal(12), {0, 0, 1}) && near(l.normal(15), {0, 0, 1}), "fan normals");
}

void test_sparse_and_quantized() {
    doc_t d;
    // positions with the third replaced by a sparse accessor
    const size_t base = d.view_of<float>({0, 0, 0, 1, 0, 0, 0, 1, 0});
    const size_t sparse_indices = d.view_of<uint8_t>({2});
    const size_t sparse_values = d.view_of<float>({5, 5, 5});
    const size_t positions = d.accessor(base, 0, 5126, 3, "VEC3", false,
                                        ",\"sparse\":{\"count\":1,\"indices\":{\"bufferView\":" + text_of(sparse_indices) +
                                            ",\"componentType\":5121},\"values\":{\"bufferView\":" + text_of(sparse_values) + "}}");
    // an accessor without a buffer view is zeros, here with two of them replaced
    const size_t zero_indices = d.view_of<uint16_t>({0, 2});
    const size_t zero_values = d.view_of<float>({1, 2, 3, 4, 5, 6});
    d.accessors.push_back("{\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"sparse\":{\"count\":2,\"indices\":{\"bufferView\":" +
                          text_of(zero_indices) + ",\"componentType\":5123},\"values\":{\"bufferView\":" + text_of(zero_values) + "}}}");
    const size_t zeros = d.accessors.size() - 1;
    // indices with a sparse part too
    const size_t index_base = d.view_of<uint16_t>({0, 0, 0, 0});
    const size_t index_targets = d.view_of<uint32_t>({1, 2});
    const size_t index_values = d.view_of<uint16_t>({1, 2});
    const size_t indices = d.accessor(index_base, 0, 5123, 3, "SCALAR", false,
                                      ",\"sparse\":{\"count\":2,\"indices\":{\"bufferView\":" + text_of(index_targets) +
                                          ",\"componentType\":5125},\"values\":{\"bufferView\":" + text_of(index_values) + "}}");
    d.meshes.push_back("{\"primitives\":[{\"attributes\":{\"POSITION\":" + text_of(positions) + "}},{\"attributes\":{\"POSITION\":" +
                       text_of(zeros) + "}},{\"attributes\":{\"POSITION\":" + text_of(positions) + "},\"indices\":" + text_of(indices) + "}]}");

    // KHR_mesh_quantization: 16 bit positions scaled by the node, normalized 8 bit normals, 16 bit texture coordinates
    const size_t q_positions = d.accessor(d.view_of<int16_t>({0, 0, 0, 0, 100, 0, 0, 0, 0, 100, 0, 0}, 8), 0, 5122, 3, "VEC3");
    const size_t q_normals = d.accessor(d.view_of<int8_t>({0, 0, 127, 0, 0, 0, 127, 0, 0, 0, -128, 0}, 4), 0, 5120, 3, "VEC3", true);
    const size_t q_texcoords = d.accessor(d.view_of<uint16_t>({0, 65535, 65535, 65535, 0, 0}), 0, 5123, 3, "VEC2", true);
    d.mesh("\"POSITION\":" + text_of(q_positions) + ",\"NORMAL\":" + text_of(q_normals) + ",\"TEXCOORD_0\":" + text_of(q_texcoords));
    d.nodes = {"{\"mesh\":0}", "{\"mesh\":1,\"scale\":[0.01,0.01,0.01]}"};
    d.scenes = "[{\"nodes\":[0,1]}]";
    d.extra = "\"extensionsUsed\":[\"KHR_mesh_quantization\"],\"extensionsRequired\":[\"KHR_mesh_quantization\"],";

    loaded_t l(d.json());
    CHECK(l.ok, "%s", l.error.c_str());
    if (!l.ok) return;
    CHECK(l.model.face_count == 4, "%zu faces", l.model.face_count);
    if (l.model.face_count != 4) return;
    CHECK(near(l.position(0), {0, 0, 0}) && near(l.position(1), {1, 0, 0}) && near(l.position(2), {5, 5, 5}), "sparse positions");
    CHECK(near(l.position(3), {1, 2, 3}) && near(l.position(4), {0, 0, 0}) && near(l.position(5), {4, 5, 6}), "sparse zeros");
    CHECK(l.model.corners[6].v == 6 && l.model.corners[7].v == 7 && l.model.corners[8].v == 8, "sparse indices");
    CHECK(near(l.position(9), {0, 0, 0}) && near(l.position(10), {1, 0, 0}) && near(l.position(11), {0, 1, 0}), "quantized positions");
    // -128 is -1 as well, as the specification says
    CHECK(near(l.normal(9), {0, 0, 1}) && near(l.normal(11), {0, 0, -1}), "normalized normals");
    CHECK(near2(l.model.texcoords[0], {0, 0}) && near2(l.model.texcoords[1], {1, 0}) && near2(l.model.texcoords[2], {0, 1}), "normalized texture coordinates");
}

std::vector<uint8_t> png_of(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    std::vector<uint8_t> png;
    std::string error;
    CHECK(png_encode(pixels.data(), width, height, &png, &error), "%s", error.c_str());
    return png;
}

/**
 * @brief a png with an alpha channel, which png_encode() leaves out. not compressed, at most 65535 bytes
 */
std::vector<uint8_t> rgba_png_of(const std::vector<uint32_t> &pixels, const uint32_t width, const uint32_t height) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    const auto u32 = [](std::vector<uint8_t> *to, const uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) to->push_back(static_cast<uint8_t>(v >> shift));
    };
    const auto chunk = [&](const char *type, const std::vector<uint8_t> &data) {
        u32(&png, static_cast<uint32_t>(data.size()));
        const size_t start = png.size();
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        u32(&png, crc32(png.data() + start, png.size() - start));
    };
    std::vector<uint8_t> header;
    u32(&header, width);
    u32(&header, height);
    header.insert(header.end(), {8, 6, 0, 0, 0}); // 8 bits, rgba

    std::vector<uint8_t> rows;
    for (uint32_t y = 0; y < height; ++y) {
        rows.push_back(0); // no filter
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t p = pixels[y * width + x];
            for (const int shift : {16, 8, 0, 24}) rows.push_back(static_cast<uint8_t>(p >> shift));
        }
    }
    const uint32_t n = static_cast<uint32_t>(rows.size());
    std::vector<uint8_t> data = {0x78, 0x01, 1, static_cast<uint8_t>(n), static_cast<uint8_t>(n >> 8), static_cast<uint8_t>(~n), static_cast<uint8_t>(~n >> 8)};
    data.insert(data.end(), rows.begin(), rows.end());
    u32(&data, adler32(rows.data(), rows.size()));
    chunk("IHDR", header);
    chunk("IDAT", data);
    chunk("IEND", {});
    return png;
}

void test_materials() {
    // a .glb with a png inside: base colors, a texture with KHR_texture_transform, normal maps of two strengths
    doc_t d;
    const std::vector<uint32_t> pixels = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu};
    const size_t image_view = d.view_of_bytes(png_of(pixels, 2, 2));
    d.images.push_back("{\"bufferView\":" + text_of(image_view) + ",\"mimeType\":\"image/png\"}");
    d.textures.push_back("{\"source\":0}");
    d.materials = {
        "{\"name\":\"red\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.5,0.25,0,1]}}",
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"extensions\":{\"KHR_texture_transform\":{\"offset\":[0.25,0.5],"
        "\"scale\":[2,3]}}}},\"normalTexture\":{\"index\":0,\"scale\":0.5}}",
        "{\"normalTexture\":{\"index\":0,\"scale\":0.5}}",
        "{\"normalTexture\":{\"index\":0}}",
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":1}}}",
    };
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t texcoords = d.floats({0, 0, 1, 0, 0, 1}, "VEC2");
    const size_t not_an_image = d.view_of<uint8_t>({1, 2, 3, 4});
    std::string primitives;
    for (const char *material : {"0", "1", "2", "3", "4", "9"}) {
        primitives += std::string(primitives.empty() ? "" : ",") + "{\"attributes\":{\"POSITION\":" + text_of(positions) +
                      ",\"TEXCOORD_0\":" + text_of(texcoords) + "},\"material\":" + material + "}";
    }
    d.meshes.push_back("{\"primitives\":[" + primitives + "]}");
    d.nodes.push_back("{\"mesh\":0}");
    d.scenes = "[{\"nodes\":[0]}]";
    d.extra = "\"extensionsRequired\":[\"KHR_texture_transform\",\"KHR_materials_emissive_strength\",\"KHR_materials_clearcoat\"],";

    loaded_t l(d.glb());
    CHECK(l.ok, "%s", l.error.c_str());
    if (!l.ok) return;
    const material_library_t &library = l.library;
    CHECK(library.materials.size() == 5 && l.model.material_name_count == 5, "%zu materials", library.materials.size());
    if (library.materials.size() != 5) return;
    CHECK(std::string(l.model.material_names[0]) == "red" && std::string(l.model.material_names[1]) == "material 1", "names");

    // a linear base color in sRGB
    const material_t &red = library.materials[0];
    CHECK(near(red.diffuse, {0.73535699f, 0.53709871f, 0.0f}) && red.image == -1 && red.normal_image == -1, "base color factor");

    // the texture, decoded once, and the transform of glTF's v down the image applied to obj's v up
    const material_t &textured = library.materials[1];
    CHECK(textured.image == 0 && library.images.size() == 3, "texture %d, %zu images", textured.image, library.images.size());
    if (library.images.size() == 3) {
        CHECK(library.images[0].width == 2 && library.images[0].pixels == pixels, "texture pixels");
        CHECK(library.image_paths[0] == "image 0", "%s", library.image_paths[0].c_str());
    }
    // the texture coordinates of the material's primitive carry the transform: (2 u + 0.25, 3 v + 0.5), v then flipped
    const vec2f_t *uv = l.model.texcoords + 3;
    CHECK(near2(textured.uv_scale, {1, 1}) && near2(textured.uv_offset, {0, 0}), "the material keeps no transform");
    CHECK(near2(uv[0], {0.25f, 0.5f}) && near2(uv[1], {2.25f, 0.5f}) && near2(uv[2], {0.25f, -2.5f}), "texture transform (%g %g) (%g %g) (%g %g)",
          uv[0].x, uv[0].y, uv[1].x, uv[1].y, uv[2].x, uv[2].y);
    CHECK(near2(l.model.texcoords[0], {0, 1}) && near2(l.model.texcoords[6], {0, 1}), "no transform for the others");
    CHECK(textured.normal_image == 1, "normal map %d", textured.normal_image);

    // the same image as a normal map of the same strength is decoded once, of another strength again
    CHECK(library.materials[2].normal_image == 1 && library.materials[2].image == -1, "same normal map");
    CHECK(library.materials[3].normal_image == 2, "normal map of another strength");

    // what is left out says so
    // texCoord 1 reads TEXCOORD_1, which this primitive lacks: no texture coordinates for it
    CHECK(library.materials[4].image == 0 && l.model.corners[12].vt == OBJ_IDX_NONE && l.model.corners[9].vt != OBJ_IDX_NONE, "texCoord 1");
    CHECK(l.warned("KHR_materials_clearcoat") && !l.warned("KHR_materials_emissive_strength"), "material extensions");
    CHECK(l.model.faces[5].material == OBJ_IDX_NONE && l.warned("names a material that doesn't exist"), "material 9");
    CHECK(l.model.faces[1].material == 1 && l.model.faces[4].material == 4, "face materials");

    // the whole way to a render mesh: textured and normal mapped
    mesh_t mesh;
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.textured() && mesh.normal_mapped(), "mesh");
    CHECK(mesh.triangle_count() == 6, "%zu triangles", mesh.triangle_count());

    // an image that can't be read only costs its texture
    doc_t broken = d;
    broken.images[0] = "{\"uri\":\"missing.png\"}";
    loaded_t b(broken.glb());
    CHECK(b.ok && b.library.materials.size() == 5 && b.library.materials[1].image == -1 && b.library.images.empty(), "%s", b.error.c_str());
    CHECK(b.warned("image 0: missing.png not found, its materials get no texture"), "missing image");
    broken.images[0] = "{\"bufferView\":" + text_of(not_an_image) + "}";
    b.load(broken.glb());
    CHECK(b.ok && b.library.materials[1].image == -1 && b.warned("image 0: unknown image format"), "not an image: %s", b.error.c_str());
}

void test_scenes() {
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    d.mesh("\"POSITION\":" + text_of(positions));

    // neither scenes nor nodes: every mesh as it is
    loaded_t l(d.json());
    CHECK(l.ok && l.model.face_count == 2, "meshes without nodes: %s", l.error.c_str());

    // nodes without a scene: the ones that are nobody's child are the roots
    d.nodes = {"{\"mesh\":0,\"children\":[1]}", "{\"mesh\":1,\"translation\":[0,0,5]}", "{\"mesh\":0,\"translation\":[0,5,0]}"};
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 3, "nodes without a scene: %s, %zu faces", l.error.c_str(), l.model.face_count);
    if (l.ok && l.model.face_count == 3) CHECK(near(l.position(3), {0, 0, 5}) && near(l.position(6), {0, 5, 0}), "roots");

    // the scene the file names, else the first
    d.scenes = "[{\"nodes\":[0]},{\"nodes\":[2]}]";
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 2, "first scene");
    d.extra = "\"scene\":1,";
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 1 && near(l.position(0), {0, 5, 0}), "scene 1");
    d.extra.clear();

    // a node in two places, and a cycle: each node is used once, the file still loads
    d.scenes = "[{\"nodes\":[0,0]}]";
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 2 && l.warned("node 0 has more than one place"), "node twice: %s", l.error.c_str());
    d.nodes[1] = "{\"mesh\":1,\"children\":[0]}";
    d.scenes = "[{\"nodes\":[0]}]";
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 2 && l.warned("more than one place"), "cycle: %s", l.error.c_str());

    // a node on its own child list
    d.nodes = {"{\"mesh\":0,\"children\":[0]}"};
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 1, "node its own child");

    // a scene without meshes loads, with nothing in it
    d.nodes = {"{}"};
    d.meshes.clear();
    l.load(d.json());
    CHECK(l.ok && l.model.face_count == 0 && l.model.vertex_count == 0, "empty scene: %s", l.error.c_str());
}

/**
 * @brief a file in dir, written whole
 */
bool write_file(const std::string &path, const void *data, const size_t size) {
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = std::fwrite(data, 1, size, file) == size;
    return std::fclose(file) == 0 && ok;
}

void test_files() {
    // a .gltf next to its buffer and its texture, with a space in a name and letters of another case
    char dir_template[] = "/tmp/openrast_gltf_XXXXXX";
    const char *dir = mkdtemp(dir_template);
    CHECK(dir != nullptr, "mkdtemp");
    if (!dir) return;
    const std::string base = std::string(dir) + "/";

    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t texcoords = d.floats({0, 0, 1, 0, 0, 1}, "VEC2");
    d.mesh("\"POSITION\":" + text_of(positions) + ",\"TEXCOORD_0\":" + text_of(texcoords), ",\"material\":0");
    d.nodes.push_back("{\"mesh\":0}");
    d.scenes = "[{\"nodes\":[0]}]";
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}}");
    d.textures.push_back("{\"source\":0}");
    d.images.push_back("{\"uri\":\"tex.png\"}");
    std::string json = d.json(true);
    const std::string length = "{\"byteLength\":" + text_of(d.bin.size());
    json.replace(json.find(length), length.size(), length + ",\"uri\":\"my%20data.bin\"");

    const std::vector<uint32_t> pixels = {0xFF102030u, 0xFF405060u};
    const std::vector<uint8_t> png = png_of(pixels, 2, 1);
    const bool written = write_file(base + "model.gltf", json.data(), json.size()) && write_file(base + "my data.bin", d.bin.data(), d.bin.size()) &&
                         write_file(base + "Tex.PNG", png.data(), png.size());
    CHECK(written, "writing the files");

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    std::string error;
    const bool ok = gltf_load((base + "model.gltf").c_str(), &model, &library, &warnings, &error);
    CHECK(ok && model.face_count == 1 && warnings.empty(), "%s", ok ? (warnings.empty() ? "" : warnings[0].c_str()) : error.c_str());
    CHECK(library.images.size() == 1 && library.images[0].pixels == pixels && library.materials.size() == 1 && library.materials[0].image == 0, "texture file");
    if (!library.image_paths.empty()) CHECK(library.image_paths[0] == base + "Tex.PNG", "%s", library.image_paths[0].c_str());
    obj_free(&model);

    // the same through mesh_load(), and as a .glb
    mesh_t mesh;
    CHECK(mesh_load((base + "model.gltf").c_str(), &mesh, &warnings, &error) && mesh.triangle_count() == 1 && mesh.textured(), "mesh_load: %s", error.c_str());
    const std::string glb = d.glb();
    CHECK(write_file(base + "model.glb", glb.data(), glb.size()), "writing the glb");
    mesh = mesh_t{};
    CHECK(mesh_load((base + "model.glb").c_str(), &mesh, &warnings, &error) && mesh.triangle_count() == 1, "mesh_load glb: %s", error.c_str());

    // a missing buffer file fails, and says which file
    std::remove((base + "my data.bin").c_str());
    CHECK(!gltf_load((base + "model.gltf").c_str(), &model, &library, &warnings, &error) && error == "buffer 0: my data.bin not found", "%s", error.c_str());
    obj_free(&model);
    CHECK(!gltf_load((base + "nothing.gltf").c_str(), &model, &library, &warnings, &error) && error.find("could not read") == 0, "%s", error.c_str());
    obj_free(&model);
    CHECK(!mesh_load((base + "nothing.glb").c_str(), &mesh, &warnings, &error) && !error.empty(), "mesh_load of a missing file");
    // a directory with the name of a model fails as well, it doesn't throw
    CHECK(mkdir((base + "folder.gltf").c_str(), 0700) == 0, "mkdir");
    CHECK(!gltf_load((base + "folder.gltf").c_str(), &model, &library, &warnings, &error) && error.find("could not read") == 0, "%s", error.c_str());
    obj_free(&model);
    CHECK(!mesh_load((base + "folder.gltf").c_str(), &mesh, &warnings, &error) && !error.empty(), "mesh_load of a directory");
    std::vector<uint8_t> bytes = {1, 2, 3};
    CHECK(!read_file(base + "folder.gltf", &bytes) && bytes.empty(), "read_file of a directory");
    CHECK(read_file(base + "Tex.PNG", &bytes) && bytes == png, "read_file");
    rmdir((base + "folder.gltf").c_str());

    for (const char *name : {"model.gltf", "model.glb", "Tex.PNG"}) std::remove((base + name).c_str());
    rmdir(dir);
}

void test_broken() {
    // each of these fails, and says why
    doc_t good;
    const size_t positions = good.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t normals = good.floats({0, 0, 1, 0, 0, 1}, "VEC3");
    const size_t float_indices = good.floats({0, 1, 2}, "SCALAR");
    const size_t indices = good.indices({0, 1, 3});
    good.mesh("\"POSITION\":" + text_of(positions));
    good.nodes.push_back("{\"mesh\":0}");
    good.scenes = "[{\"nodes\":[0]}]";
    CHECK(loaded_t(good.json()).ok, "the good file");

    struct case_t {
        std::string bytes;
        const char *reason;
    };
    std::vector<case_t> cases;
    const auto with = [&good](const std::function<void(doc_t &)> &change) {
        doc_t d = good;
        change(d);
        return d.json();
    };
    const std::string p = "\"POSITION\":" + text_of(positions);
    cases.push_back({"", "not valid JSON"});
    cases.push_back({"{\"asset\":", "not valid JSON, line 1, column 10"});
    cases.push_back({"[]", "it has no asset.version"});
    cases.push_back({"{\"asset\":{\"version\":\"1.0\"}}", "only glTF 2"});
    cases.push_back({"{\"asset\":{\"version\":\"2.0\",\"minVersion\":\"2.1\"}}", "needs glTF 2.1"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"extensionsRequired\":[\"KHR_draco_mesh_compression\"],"; }), "KHR_draco_mesh_compression"});
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"bufferView\":0,\"byteOffset\":4,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}"; }),
                     "goes past the end of its buffer view"});
    cases.push_back({with([](doc_t &d) { d.views[0] = "{\"buffer\":0,\"byteOffset\":4,\"byteLength\":1000}"; }), "goes past the end of its buffer"});
    cases.push_back({with([](doc_t &d) { d.views[0] = "{\"buffer\":3,\"byteLength\":36}"; }), "names no buffer"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"buffers\":[{\"byteLength\":1000000,\"uri\":\"data:application/octet-stream;base64,AAAA\"}],"; d.bin.clear(); }),
                     "shorter than its byteLength"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"buffers\":[{\"byteLength\":36,\"uri\":\"data:application/octet-stream;base64,@@@@\"}],"; d.bin.clear(); }),
                     "broken base64"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"buffers\":[{\"byteLength\":36,\"uri\":\"data:,abc\"}],"; d.bin.clear(); }), "isn't base64"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"buffers\":[{\"byteLength\":36,\"uri\":\"https://example.com/a.bin\"}],"; d.bin.clear(); }),
                     "is not a file next to the model"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"buffers\":[{\"byteLength\":36}],"; d.bin.clear(); }), "isn't the binary chunk of a .glb"});
    cases.push_back({with([&](doc_t &d) { d.meshes[0] = "{\"primitives\":[{\"attributes\":{" + p + "},\"indices\":" + text_of(indices) + "}]}"; }),
                     "has an index past its vertices"});
    cases.push_back({with([&](doc_t &d) { d.meshes[0] = "{\"primitives\":[{\"attributes\":{" + p + "},\"indices\":" + text_of(float_indices) + "}]}"; }),
                     "indices are not unsigned integers"});
    cases.push_back({with([&](doc_t &d) { d.meshes[0] = "{\"primitives\":[{\"attributes\":{" + p + ",\"NORMAL\":" + text_of(normals) + "}}]}"; }),
                     "a different number of normals and positions"});
    cases.push_back({with([&](doc_t &d) { d.meshes[0] = "{\"primitives\":[{\"attributes\":{" + p + "},\"mode\":2.5}]}"; }), "has a bad mode"});
    cases.push_back({with([](doc_t &d) { d.views[0] = "{\"buffer\":0,\"byteLength\":36,\"byteStride\":4}"; }), "has elements that overlap"});
    cases.push_back({with([](doc_t &d) { d.views[0] = "{\"buffer\":0,\"byteLength\":36,\"byteStride\":256}"; }), "bad byteOffset, byteLength or byteStride"});
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5124,\"count\":3,\"type\":\"VEC3\"}"; }),
                     "has an unknown componentType"});
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5126,\"count\":1,\"type\":\"MAT4\"}"; }),
                     "positions, accessor 0 has the wrong type"});
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5126,\"count\":0,\"type\":\"VEC3\"}"; }), "has a bad count"});
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5126,\"type\":\"VEC3\"}"; }),
                     "positions, accessor 0 has a bad count"});
    cases.push_back({with([&](doc_t &d) { d.meshes[0] = "{\"primitives\":[{\"attributes\":{\"POSITION\":17}}]}"; }), "an accessor that doesn't exist"});
    cases.push_back({with([](doc_t &d) { d.meshes[0] = "{\"name\":\"no primitives\"}"; }), "mesh 0 has no primitives"});
    cases.push_back({with([](doc_t &d) { d.extra = "\"scene\":5,"; }), "the scene to show doesn't exist"});
    cases.push_back({with([](doc_t &d) { d.nodes[0] = "{\"mesh\":7}"; }), "node 0 names a mesh that doesn't exist"});
    cases.push_back({with([](doc_t &d) { d.scenes = "[{\"nodes\":[9]}]"; }), "scene 0 names a node that doesn't exist"});
    cases.push_back({with([](doc_t &d) { d.nodes[0] = "{\"mesh\":0,\"children\":[9]}"; }), "node 0 has a child that doesn't exist"});
    cases.push_back({with([](doc_t &d) { d.nodes[0] = "{\"mesh\":0,\"matrix\":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0]}"; }), "node 0 has a bad matrix"});
    cases.push_back({with([](doc_t &d) { d.nodes[0] = "{\"mesh\":0,\"rotation\":[0,0,1]}"; }), "bad translation, rotation or scale"});
    cases.push_back({with([](doc_t &d) { d.nodes[0] = "{\"mesh\":0,\"scale\":[1,\"2\",1]}"; }), "bad translation, rotation or scale"});
    cases.push_back({with([&](doc_t &d) {
                         d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"sparse\":{\"count\":1,"
                                                  "\"indices\":{\"bufferView\":3,\"byteOffset\":4,\"componentType\":5123},\"values\":{\"bufferView\":0}}}";
                     }),
                     "replaces an element past its end"});
    cases.push_back({with([&](doc_t &d) {
                         d.accessors[positions] = "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"sparse\":{\"count\":4,"
                                                  "\"indices\":{\"bufferView\":3,\"componentType\":5123},\"values\":{\"bufferView\":0}}}";
                     }),
                     "sparse accessor has a bad count"});
    // a zero accessor can't be as big as the file likes
    cases.push_back({with([&](doc_t &d) { d.accessors[positions] = "{\"componentType\":5126,\"count\":2000000,\"type\":\"VEC3\"}"; }), "more than"});

    // broken .glb containers
    std::string glb = good.glb();
    cases.push_back({glb.substr(0, 12), "the .glb file is cut short"});
    std::string version = glb;
    version[4] = 1;
    cases.push_back({version, "the .glb file is version 1"});
    std::string no_json = glb;
    no_json[16] = 'X';
    cases.push_back({no_json, "the .glb file has no JSON chunk"});
    std::string long_json = glb;
    long_json[13] = 0x7F;
    cases.push_back({long_json, "the .glb file has no JSON chunk"});
    cases.push_back({glb.substr(0, glb.size() - 8), "shorter than its byteLength"});

    for (const case_t &c : cases) {
        loaded_t l(c.bytes);
        CHECK(!l.ok && l.error.find(c.reason) != std::string::npos, "expected \"%s\", got \"%s\"", c.reason, l.ok ? "success" : l.error.c_str());
        CHECK(l.library.materials.empty() && l.library.images.empty(), "library left empty");
    }
}

void test_limits() {
    // more triangles than allowed fail, counted over all the places a mesh is put
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    d.nodes = {"{\"mesh\":0}", "{\"mesh\":0,\"translation\":[1,0,0]}", "{\"mesh\":0,\"translation\":[2,0,0]}"};
    d.scenes = "[{\"nodes\":[0,1,2]}]";
    CHECK(loaded_t(d.json(), 3).ok, "three triangles");
    loaded_t l(d.json(), 2);
    CHECK(!l.ok && l.error == "the model has more than 2 triangles or three times as many vertices", "%s", l.error.c_str());
    // more than GLTF_MAX_TRIANGLES counts as that many
    CHECK(loaded_t(d.json(), SIZE_MAX).ok, "SIZE_MAX");

    // vertices count too: 7 vertices are more than 3 x 2
    doc_t many;
    const size_t seven = many.floats({0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, "VEC3");
    many.mesh("\"POSITION\":" + text_of(seven));
    l.load(many.json(), 2);
    CHECK(!l.ok && l.error.find("more than 2 triangles") != std::string::npos, "%s", l.error.c_str());

    // primitives that add nothing still count
    doc_t points;
    const size_t p = points.floats({0, 0, 0}, "VEC3");
    const std::string primitive = "{\"attributes\":{\"POSITION\":" + text_of(p) + "},\"mode\":0}";
    points.meshes.push_back("{\"primitives\":[" + primitive + "," + primitive + "," + primitive + "]}");
    l.load(points.json(), 2);
    CHECK(!l.ok && l.error == "the scene places primitives without triangles more than 2 times", "%s", l.error.c_str());
}

void test_matches_obj() {
    // a cube from an obj file and from a glTF file without normals: the same render mesh, flat sides with hard edges
    const float corner[8][3] = {{-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {-1, 1, 1}, {1, 1, 1}};
    const int quads[6][4] = {{4, 5, 7, 6}, {0, 2, 3, 1}, {1, 3, 7, 5}, {0, 4, 6, 2}, {2, 6, 7, 3}, {0, 1, 5, 4}};

    std::string obj;
    for (const auto &c : corner) obj += "v " + std::to_string(c[0]) + " " + std::to_string(c[1]) + " " + std::to_string(c[2]) + "\n";
    for (const auto &q : quads) obj += "f " + std::to_string(q[0] + 1) + " " + std::to_string(q[1] + 1) + " " + std::to_string(q[2] + 1) + " " + std::to_string(q[3] + 1) + "\n";

    doc_t d;
    std::vector<float> floats;
    for (const auto &c : corner) floats.insert(floats.end(), c, c + 3);
    while (d.bin.size() % 4) d.bin.push_back(0);
    d.bin.insert(d.bin.end(), reinterpret_cast<const uint8_t *>(floats.data()), reinterpret_cast<const uint8_t *>(floats.data() + floats.size()));
    const size_t positions = d.accessor(d.add_view(0, floats.size() * 4, 0), 0, 5126, 8, "VEC3");
    std::vector<uint16_t> fan;
    for (const auto &q : quads) fan.insert(fan.end(), {uint16_t(q[0]), uint16_t(q[1]), uint16_t(q[2]), uint16_t(q[0]), uint16_t(q[2]), uint16_t(q[3])});
    const size_t offset = d.bin.size();
    d.bin.insert(d.bin.end(), reinterpret_cast<const uint8_t *>(fan.data()), reinterpret_cast<const uint8_t *>(fan.data() + fan.size()));
    const size_t indices = d.accessor(d.add_view(offset, fan.size() * 2, 0), 0, 5123, fan.size(), "SCALAR");
    d.mesh("\"POSITION\":" + text_of(positions), ",\"indices\":" + text_of(indices));

    obj_model from_obj{};
    CHECK(load_obj_text(obj.c_str(), &from_obj), "%s", from_obj.error);
    loaded_t from_gltf(d.json());
    CHECK(from_gltf.ok, "%s", from_gltf.error.c_str());

    mesh_t a, b;
    const bool built = mesh_build(&from_obj, nullptr, MESH_DEFAULT_CREASE_ANGLE, &a) && mesh_build(&from_gltf.model, nullptr, MESH_DEFAULT_CREASE_ANGLE, &b);
    obj_free(&from_obj);
    CHECK(built, "mesh_build");
    CHECK(a.vertex_count() == 24 && b.vertex_count() == 24 && a.indexes == b.indexes, "%zu and %zu vertices", a.vertex_count(), b.vertex_count());
    bool same = a.vertex_count() == b.vertex_count();
    for (size_t i = 0; same && i < a.vertex_count(); ++i) same = near(a.positions[i], b.positions[i], 0.0f) && near(a.normals[i], b.normals[i], 1e-6f);
    CHECK(same, "positions and normals");
    CHECK(a.closed && b.closed && b.reoriented_triangles == 0, "closed, nothing flipped");
}

void test_texture_rotation() {
    // KHR_texture_transform turns the coordinates as the glTF sample viewer does: a quarter turn takes (1, 0) to (0, -1)
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t texcoords = d.floats({0, 0, 1, 0, 0, 1}, "VEC2");
    d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(png_of({0xFFFFFFFFu}, 1, 1))) + "}");
    d.textures.push_back("{\"source\":0}");
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"extensions\":{\"KHR_texture_transform\":"
                          "{\"rotation\":1.5707963267948966,\"offset\":[0.5,0],\"scale\":[2,1]}}}}}");
    d.mesh("\"POSITION\":" + text_of(positions) + ",\"TEXCOORD_0\":" + text_of(texcoords), ",\"material\":0");
    loaded_t l(d.json());
    CHECK(l.ok && l.model.texcoords_count == 3, "%s", l.error.c_str());
    if (!l.ok || l.model.texcoords_count != 3) return;
    // (u, v) -> (cos * 2u + sin * v + 0.5, -sin * 2u + cos * v), then v flipped: (0, 0) -> (0.5, 1), (1, 0) -> (0.5, 3), (0, 1) -> (1.5, 1)
    const vec2f_t *uv = l.model.texcoords;
    CHECK(near2(uv[0], {0.5f, 1}) && near2(uv[1], {0.5f, 3}) && near2(uv[2], {1.5f, 1}), "rotation (%g %g) (%g %g) (%g %g)", uv[0].x, uv[0].y,
          uv[1].x, uv[1].y, uv[2].x, uv[2].y);
}

void test_instancing() {
    // EXT_mesh_gpu_instancing: the mesh once per instance, each with its own translation, rotation and scale
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    const size_t translations = d.floats({0, 0, 0, 10, 0, 0, 0, 10, 0}, "VEC3");
    const size_t rotations = d.accessor(d.view_of<int16_t>({0, 0, 0, 32767, 0, 0, 23170, 23170, 0, 0, 0, 32767}), 0, 5122, 3, "VEC4", true);
    const size_t scales = d.floats({1, 1, 1, 1, 1, 1, 3, 3, 3}, "VEC3");
    d.nodes.push_back("{\"mesh\":0,\"translation\":[0,0,5],\"extensions\":{\"EXT_mesh_gpu_instancing\":{\"attributes\":{\"TRANSLATION\":" +
                      text_of(translations) + ",\"ROTATION\":" + text_of(rotations) + ",\"SCALE\":" + text_of(scales) + "}}}}");
    d.scenes = "[{\"nodes\":[0]}]";
    d.extra = "\"extensionsUsed\":[\"EXT_mesh_gpu_instancing\"],\"extensionsRequired\":[\"EXT_mesh_gpu_instancing\"],";
    loaded_t l(d.json());
    CHECK(l.ok && l.model.face_count == 3, "%s, %zu faces", l.error.c_str(), l.model.face_count);
    if (!l.ok || l.model.face_count != 3) return;
    // instance 1: a quarter turn around z (a normalized 16 bit quaternion) at (10, 0) in the node, which sits at z = 5
    CHECK(near(l.position(3), {10, 0, 5}) && near(l.position(4), {10, 1, 5}, 1e-4f), "instance 1: (%g %g %g)", l.position(4).x, l.position(4).y, l.position(4).z);
    // instance 2: three times as big at (0, 10)
    CHECK(near(l.position(7), {3, 10, 5}) && near(l.position(8), {0, 13, 5}), "instance 2: (%g %g %g)", l.position(7).x, l.position(7).y, l.position(7).z);

    // attributes of different counts fail
    d.accessors[scales] = "{\"bufferView\":" + text_of(d.views.size() - 1) + ",\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}";
    l.load(d.json());
    CHECK(!l.ok && l.error.find("different counts") != std::string::npos, "%s", l.error.c_str());
}

void test_texcoord_sets() {
    // a material whose texture reads TEXCOORD_1: those are the texture coordinates of its primitives
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t first = d.floats({0, 0, 0, 0, 0, 0}, "VEC2");
    const size_t second = d.floats({0.5f, 0.25f, 1, 0.25f, 0.5f, 1}, "VEC2");
    // an image that loads: a texture that can't be read leaves the normal map its own texture coordinates
    d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(png_of({0xFFFFFFFFu}, 1, 1))) + "}");
    d.textures.push_back("{\"source\":0}");
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":1}}}");
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}},\"normalTexture\":{\"index\":0,\"texCoord\":1}}");
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":8}}}");
    const std::string attributes = "{\"POSITION\":" + text_of(positions) + ",\"TEXCOORD_0\":" + text_of(first) + ",\"TEXCOORD_1\":" + text_of(second) + "}";
    d.meshes.push_back("{\"primitives\":[{\"attributes\":" + attributes + ",\"material\":0},{\"attributes\":" + attributes +
                       ",\"material\":1},{\"attributes\":" + attributes + ",\"material\":2}]}");
    loaded_t l(d.json());
    CHECK(l.ok && l.model.texcoords_count == 9, "%s", l.error.c_str());
    if (!l.ok || l.model.texcoords_count != 9) return;
    CHECK(near2(l.model.texcoords[0], {0.5f, 0.75f}) && near2(l.model.texcoords[2], {0.5f, 0.0f}), "TEXCOORD_1, v flipped");
    CHECK(near2(l.model.texcoords[3], {0, 1}) && l.library.materials[1].normal_image == -1 && l.warned("other texture coordinates than its texture"),
          "normal map of another set");
    CHECK(l.library.materials[2].image == -1 && l.warned("past TEXCOORD_7"), "set 8");
}

void test_surfaces() {
    // how materials reflect light: the numbers, and the images they come in
    doc_t d;
    const std::vector<uint32_t> colors = {0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu, 0xFFFFFFFFu};
    const std::vector<uint32_t> packed = {0xFF102030u, 0xFF405060u, 0xFF708090u, 0xFFA0B0C0u};
    const std::vector<uint32_t> occlusion = {0xFF000000u, 0xFF646464u, 0xFFC8C8C8u, 0xFFFFFFFFu, 0xFF000000u, 0xFF646464u, 0xFFC8C8C8u, 0xFFFFFFFFu,
                                             0xFF000000u, 0xFF646464u, 0xFFC8C8C8u, 0xFFFFFFFFu, 0xFF000000u, 0xFF646464u, 0xFFC8C8C8u, 0xFFFFFFFFu};
    for (const std::vector<uint8_t> &png : {png_of(colors, 2, 2), png_of(packed, 2, 2), png_of(occlusion, 4, 4)}) {
        d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(png)) + "}");
        d.textures.push_back("{\"source\":" + text_of(d.textures.size()) + "}");
    }
    d.images.push_back("{\"uri\":\"missing.png\"}");
    d.textures.push_back("{\"source\":3}");
    const char *roughness = "\"pbrMetallicRoughness\":{\"metallicRoughnessTexture\":{\"index\":1}}";
    d.materials = {
        "{}",
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":0.25,\"roughnessFactor\":0.75},\"emissiveFactor\":[1,0.5,0],"
        "\"extensions\":{\"KHR_materials_emissive_strength\":{\"emissiveStrength\":4}}}",
        "{" + std::string(roughness) + "}",
        "{" + std::string(roughness) + ",\"occlusionTexture\":{\"index\":1}}",
        "{" + std::string(roughness) + ",\"occlusionTexture\":{\"index\":2,\"strength\":0.5}}",
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}},\"occlusionTexture\":{\"index\":2,\"texCoord\":1}}",
        "{\"emissiveTexture\":{\"index\":0}}",
        "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}},\"emissiveTexture\":{\"index\":0},\"emissiveFactor\":[0.5,1,1]}",
        "{\"emissiveTexture\":{\"index\":3},\"emissiveFactor\":[1,1,1]}",
        "{" + std::string(roughness) + ",\"occlusionTexture\":{\"index\":2,\"strength\":0.5}}",
        "{\"occlusionTexture\":{\"index\":2,\"strength\":0}}",
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":-3,\"roughnessFactor\":\"rough\"},\"emissiveFactor\":[-1,1e300,0.5],\"emissiveTexture\":7}",
        "{\"occlusionTexture\":{\"index\":2}}",
        "{" + std::string(roughness) + ",\"occlusionTexture\":{\"index\":2}}",
        "{" + std::string(roughness) + ",\"occlusionTexture\":{\"index\":1,\"strength\":0.5}}",
    };
    const std::string attributes = "{\"POSITION\":" + text_of(d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3")) + ",\"TEXCOORD_0\":" +
                                   text_of(d.floats({0, 0, 1, 0, 0, 1}, "VEC2")) + "}";
    d.meshes.push_back("{\"primitives\":[{\"attributes\":" + attributes + "},{\"attributes\":" + attributes + ",\"material\":4},{\"attributes\":" + attributes +
                       ",\"material\":7}]}");
    d.extra = "\"extensionsRequired\":[\"KHR_materials_emissive_strength\"],";
    loaded_t l(d.glb());
    CHECK(l.ok && l.library.materials.size() == 15, "surfaces: %s", l.error.c_str());
    if (!l.ok || l.library.materials.size() != 15) return;
    const auto surface = [&l](const size_t material) { return l.library.materials[material].surface; };
    const auto pixels = [&l](const int image) { return image >= 0 ? l.library.images[static_cast<size_t>(image)].pixels : std::vector<uint32_t>(); };

    // a material that says nothing is a dull white metal, and so is what has no material
    CHECK(surface(0).metallic == 1.0f && surface(0).roughness == 1.0f && surface(0).surface_map == -1 && surface(0).emissive.x == 0.0f, "surfaces: the default");
    CHECK(l.library.default_surface.metallic == 1.0f && l.library.default_surface.roughness == 1.0f, "surfaces: without a material");
    CHECK(surface(1).metallic == 0.25f && surface(1).roughness == 0.75f && near(surface(1).emissive, {4, 2, 0}), "surfaces: numbers");

    // the red of a roughness map means nothing, unless it is the occlusion map as well
    CHECK(pixels(surface(2).surface_map) == (std::vector<uint32_t>{0xFFFF2030u, 0xFFFF5060u, 0xFFFF8090u, 0xFFFFB0C0u}), "surfaces: roughness map");
    CHECK(pixels(surface(3).surface_map) == packed, "surfaces: one image for both");
    // another image for the occlusion, bigger and only half as strong
    const std::vector<uint32_t> both = pixels(surface(4).surface_map);
    CHECK(both.size() == 16 && both[0] == 0xFF802030u && (both[1] & 0xFFFF0000u) == 0xFFB20000u && (both[3] & 0xFFFFu) == 0x5060u && both[15] == 0xFFFFB0C0u,
          "surfaces: two images, %zu texels, %08x %08x", both.size(), both.empty() ? 0 : both[0], both.empty() ? 0 : both[1]);
    CHECK(surface(9).surface_map == surface(4).surface_map, "surfaces: the same images were put together again");
    CHECK(pixels(surface(13).surface_map).size() == 16 && pixels(surface(13).surface_map)[0] == 0xFF002030u, "surfaces: the same images, the occlusion twice as strong");
    CHECK(pixels(surface(14).surface_map) == (std::vector<uint32_t>{0xFF882030u, 0xFFA05060u, 0xFFB88090u, 0xFFD0B0C0u}), "surfaces: one image for both, half as strong");
    CHECK(surface(5).surface_map == -1 && l.library.materials[5].image >= 0 &&
              l.warned("material 5 reads its occlusion map with other texture coordinates than its texture, the occlusion map is left out"),
          "surfaces: occlusion with other texture coordinates");
    CHECK(surface(10).surface_map == -1, "surfaces: occlusion of no strength");
    CHECK(pixels(surface(12).surface_map).size() == 16 && pixels(surface(12).surface_map)[1] == 0xFF64FFFFu && surface(12).roughness == 1.0f, "surfaces: only occlusion");

    // the emissive map is a texture like any other, black times a map is black, and without its map nothing shines
    CHECK(surface(6).emissive_map == -1 && surface(6).emissive.x == 0.0f, "surfaces: an emissive map times black");
    CHECK(surface(7).emissive_map >= 0 && surface(7).emissive_map == l.library.materials[7].image && near(surface(7).emissive, {0.5f, 1, 1}), "surfaces: emissive map %d",
          surface(7).emissive_map);
    CHECK(surface(8).emissive_map == -1 && surface(8).emissive.x == 0.0f && l.warned("image 3: missing.png not found"), "surfaces: missing emissive map");

    // nonsense
    CHECK(surface(11).metallic == 0.0f && surface(11).roughness == 1.0f && surface(11).emissive.x == 0.0f && surface(11).emissive.y == 1e6f && surface(11).emissive.z == 0.5f,
          "surfaces: nonsense gives %g %g, %g", surface(11).metallic, surface(11).roughness, surface(11).emissive.y);

    // into the mesh
    mesh_t mesh;
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.surfaces.size() == 3 && mesh.triangle_surfaces.size() == 3, "surfaces: %zu in the mesh",
          mesh.surfaces.size());
    if (mesh.surfaces.size() != 3 || mesh.triangle_surfaces.size() != 3) return;
    const surface_t &s = mesh.surfaces[mesh.triangle_surfaces[1]];
    CHECK(mesh.surfaces[mesh.triangle_surfaces[0]].metallic == 1.0f && mesh.surfaces[mesh.triangle_surfaces[0]].surface_map == -1, "surfaces: the first triangle");
    CHECK(s.surface_map > 0 && mesh.textures[static_cast<size_t>(s.surface_map)].texels[0] == 0xFF802030u, "surfaces: the texture of the second triangle");
    CHECK(mesh.surfaces[mesh.triangle_surfaces[2]].emissive_map == static_cast<int>(mesh.triangle_textures[2]), "surfaces: the texture of the third triangle");
}

void test_double_sided() {
    // materials are one-sided unless they say doubleSided, triangles without a material too. a node that mirrors doesn't
    // change which side is the front
    doc_t d;
    const std::string positions = "\"POSITION\":" + text_of(d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3"));
    d.materials = {"{}", "{\"doubleSided\":true}", "{\"doubleSided\":false}", "{\"doubleSided\":1}"};
    d.mesh(positions);
    for (int m = 0; m < 4; ++m) d.mesh(positions, ",\"material\":" + std::to_string(m));
    for (int m = 0; m < 5; ++m) d.nodes.push_back("{\"mesh\":" + std::to_string(m) + ",\"translation\":[0,0," + std::to_string(m) + "]}");
    d.nodes.push_back("{\"mesh\":1,\"scale\":[-1,1,1],\"translation\":[0,0,5]}");
    loaded_t l(d.json());
    CHECK(l.ok && l.model.face_count == 6, "%s, %zu faces", l.error.c_str(), l.model.face_count);
    const std::vector<material_t> &m = l.library.materials;
    CHECK(l.library.default_one_sided && m.size() == 4 && m[0].one_sided && !m[1].one_sided && m[2].one_sided && m[3].one_sided, "one_sided");
    mesh_t mesh;
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh_build");
    CHECK((mesh.triangle_sides == std::vector<uint8_t>{SIDE_NO_BACK, SIDE_NO_BACK, 0, SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_BACK}), "%zu sides", mesh.triangle_sides.size());
    bool forward = mesh.face_normals.size() == 6;
    for (const vec3f_t n : mesh.face_normals) forward = forward && n.z > 0.99f;
    CHECK(forward, "a front looks to the back");
}

void test_specular_glossiness() {
    // the older material model, a color that is scattered and one that is mirrored
    doc_t d;
    const std::string attributes = "{\"POSITION\":" + text_of(d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3")) + "}";
    d.meshes.push_back("{\"primitives\":[{\"attributes\":" + attributes + ",\"material\":0}]}");
    const std::vector<uint32_t> diffuse = {0xFF804020u, 0xFF000000u, 0x80C0C0C0u, 0xFFFFFFFFu};
    const std::vector<uint32_t> specular = {0xC0101010u, 0xFFFFC040u, 0x00000000u, 0x40FFFFFFu};
    const std::vector<uint32_t> occlusion = {0xFF000000u, 0xFF404040u, 0xFF808080u, 0xFFFFFFFFu};
    for (const std::vector<uint32_t> *image : {&diffuse, &specular, &occlusion}) {
        d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(rgba_png_of(*image, 2, 2))) + "}");
        d.textures.push_back("{\"source\":" + text_of(d.textures.size()) + "}");
    }
    const auto material = [&d](const std::string &numbers, const std::string &more = "") {
        d.materials.push_back("{\"extensions\":{\"KHR_materials_pbrSpecularGlossiness\":{" + numbers + "}}" + more + "}");
    };
    const char *textures = "\"diffuseTexture\":{\"index\":0},\"specularGlossinessTexture\":{\"index\":1}";
    const char *plastic = "\"diffuseTexture\":{\"index\":0},\"specularFactor\":[0.03,0.03,0.03],\"glossinessFactor\":0.25";
    material("\"diffuseFactor\":[0.25,0.5,0,1],\"specularFactor\":[0.04,0.04,0.04],\"glossinessFactor\":0.75", ",\"pbrMetallicRoughness\":{\"metallicFactor\":0}");
    // with a base color as well, as a fallback for viewers without the extension: OpenRast takes that one
    material("\"diffuseFactor\":[0.25,0.5,0,1]", ",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,1]}");
    material("\"diffuseFactor\":[0,0,0,1],\"specularFactor\":[1,0.5,0.25]");
    material("");
    material(textures);
    material(textures, ",\"occlusionTexture\":{\"index\":2,\"strength\":0.5}");
    material(plastic);
    material(plastic, ",\"occlusionTexture\":{\"index\":2}");
    material("\"diffuseTexture\":{\"index\":0},\"specularFactor\":[0.5,0.5,0.5]");
    d.extra = "\"extensionsRequired\":[\"KHR_materials_pbrSpecularGlossiness\"],";
    loaded_t l(d.json());
    CHECK(l.ok && l.library.materials.size() == 9 && l.warnings.empty(), "specular: %s, %zu warnings", l.error.c_str(), l.warnings.size());
    if (!l.ok || l.library.materials.size() != 9) return;
    const auto &m = l.library.materials;
    const auto pixels = [&l](const int image) { return image >= 0 ? l.library.images[static_cast<size_t>(image)].pixels : std::vector<uint32_t>(); };
    CHECK(near(m[0].diffuse, {0.53709871f, 0.73535699f, 0.0f}) && m[0].surface.metallic == 0.0f && m[0].surface.roughness == 0.25f, "specular: plastic");
    CHECK(near(m[1].diffuse, {1, 0, 0}) && m[1].surface.metallic == 1.0f && m[1].surface.roughness == 1.0f, "specular: the base color first");
    CHECK(near(m[2].diffuse, {1.0f, 0.73535699f, 0.53709871f}) && near({m[2].surface.metallic, m[2].surface.roughness, 0}, {1, 0, 0}), "specular: a copper mirror");
    CHECK(near(m[3].diffuse, {1, 1, 1}) && near({m[3].surface.metallic, m[3].surface.roughness, 0}, {1, 0, 0}), "specular: without any numbers it is a mirror");

    // two images become two others, like metallic_from_specular() makes them
    specular_glossiness_t both;
    image_t images[2], base, surface;
    for (image_t &image : images) image.width = image.height = 2;
    images[0].pixels = diffuse;
    images[1].pixels = specular;
    both.diffuse_image = &images[0];
    both.specular_image = &images[1];
    metallic_from_specular(both, &base, &surface);
    CHECK(pixels(m[4].image) == base.pixels && pixels(m[4].surface.surface_map) == surface.pixels && m[4].surface.metallic == 1.0f && near(m[4].diffuse, {1, 1, 1}),
          "specular: images");
    CHECK(m[5].image == m[4].image, "specular: the same images were converted again");
    std::vector<uint32_t> dimmed = surface.pixels;
    const uint32_t around[4] = {0x80u, 0xA0u, 0xC0u, 0xFFu};
    for (size_t i = 0; i < 4; ++i) dimmed[i] = (dimmed[i] & 0xFF00FFFFu) | around[i] << 16;
    CHECK(pixels(m[5].surface.surface_map) == dimmed, "specular: with occlusion");
    // plastic of any color keeps its image, what mirrors more doesn't
    CHECK(pixels(m[6].image) == diffuse && m[6].surface.surface_map == -1 && m[6].surface.metallic == 0.0f && m[6].surface.roughness == 0.75f, "specular: a texture of plastic");
    CHECK(m[7].image == m[6].image && pixels(m[7].surface.surface_map)[1] == 0xFF40FFFFu && m[7].surface.roughness == 0.75f, "specular: plastic with occlusion");
    CHECK(m[8].image != m[6].image && pixels(m[8].surface.surface_map).size() == 4 && (pixels(m[8].surface.surface_map)[1] & 0xFFu) > 0xF0u, "specular: half a mirror");
}

void test_unlit() {
    // KHR_materials_unlit: a material is nothing but its base color then. what else it has is there for programs that don't know the
    // extension, so its images don't even get looked for
    doc_t d;
    const std::vector<uint32_t> texels = {0xFF804020u, 0x80FFFFFFu, 0x00C0C0C0u, 0xFF0000FFu};
    d.images = {"{\"bufferView\":" + text_of(d.view_of_bytes(rgba_png_of(texels, 2, 2))) + "}", "{\"uri\":\"missing.png\"}"};
    d.textures = {"{\"source\":0}", "{\"source\":1}"};
    const std::string unlit = "\"KHR_materials_unlit\":{}";
    const std::string pbr = "\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0.5,0.25,0.5],\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0.25,\"roughnessFactor\":0.75,"
                            "\"metallicRoughnessTexture\":{\"index\":1}}";
    const std::string rest = "\"normalTexture\":{\"index\":1},\"occlusionTexture\":{\"index\":1},\"emissiveTexture\":{\"index\":1},\"emissiveFactor\":[1,1,1]";
    const std::string glossy = "\"KHR_materials_pbrSpecularGlossiness\":{\"diffuseFactor\":[0.25,0.5,0,0.75],\"diffuseTexture\":{\"index\":0},\"specularGlossinessTexture\":{\"index\":1}}";
    d.materials = {
        "{" + pbr + "," + rest + ",\"extensions\":{" + unlit + ",\"KHR_materials_emissive_strength\":{\"emissiveStrength\":4}},\"alphaMode\":\"BLEND\",\"doubleSided\":true}",
        "{" + pbr + ",\"extensions\":{" + unlit + "},\"alphaMode\":\"MASK\",\"alphaCutoff\":0.25}",
        "{\"emissiveFactor\":[1,1,1],\"extensions\":{" + unlit + "}}",
        // two extensions that say what the rest is. its color is the one it scatters then, with nothing taken off for what it mirrors
        "{\"extensions\":{" + unlit + "," + glossy + "}}",
        "{" + pbr + ",\"extensions\":{" + unlit + "," + glossy + "}}",
        // these are lit
        "{}",
        "{\"extensions\":{\"KHR_materials_unlit\":true}}",
    };
    const std::string attributes = "{\"POSITION\":" + text_of(d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3")) + ",\"TEXCOORD_0\":" + text_of(d.floats({0, 0, 1, 0, 0, 1}, "VEC2")) + "}";
    d.meshes.push_back("{\"primitives\":[{\"attributes\":" + attributes + ",\"material\":5},{\"attributes\":" + attributes + ",\"material\":1},{\"attributes\":" + attributes + "}]}");
    loaded_t l(d.glb());
    CHECK(l.ok && l.library.materials.size() == 7 && l.warnings.empty(), "unlit: %s, %zu warnings", l.error.c_str(), l.warnings.size());
    if (!l.ok || l.library.materials.size() != 7) return;
    const std::vector<material_t> &m = l.library.materials;
    CHECK(l.library.images.size() == 1 && l.library.images[0].pixels == texels, "unlit: %zu images", l.library.images.size());
    for (size_t i = 0; i < m.size(); ++i) {
        const surface_t &s = m[i].surface;
        CHECK(s.unlit == (i < 5) && m[i].normal_image == -1 && s.surface_map == -1 && s.emissive_map == -1 && s.emissive.x == 0.0f && s.emissive.y == 0.0f && s.emissive.z == 0.0f,
              "unlit: material %zu is %s, or it has more than a color", i, s.unlit ? "unlit" : "lit");
    }
    CHECK(!l.library.default_surface.unlit, "unlit: what has no material");
    // the color with its alpha and its holes, and which sides it has
    CHECK(near(m[0].diffuse, {1.0f, 0.73535699f, 0.53709871f}) && m[0].image == 0 && m[0].blended && m[0].alpha == 0.5f && !m[0].one_sided, "unlit: see-through");
    CHECK(near(m[1].diffuse, m[0].diffuse) && m[1].image == 0 && !m[1].blended && m[1].alpha_cutoff == 0.5f && m[1].one_sided, "unlit: with holes, a cutoff of %g", static_cast<double>(m[1].alpha_cutoff));
    CHECK(near(m[2].diffuse, {1, 1, 1}) && m[2].image == -1, "unlit: without a color it is white");
    CHECK(near(m[3].diffuse, {0.53709871f, 0.73535699f, 0.0f}) && m[3].image == 0, "unlit: the color of the older model");
    CHECK(near(m[4].diffuse, m[0].diffuse) && m[4].image == 0, "unlit: the base color first");
    // for who wants to light it after all
    CHECK(m[0].surface.metallic == 0.25f && m[0].surface.roughness == 0.75f, "unlit: how metallic and rough it says it is");

    mesh_t mesh;
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.triangle_surfaces.size() == 3 && mesh.has_unlit(), "unlit: %zu triangles know their surface",
          mesh.triangle_surfaces.size());
    if (mesh.triangle_surfaces.size() != 3) return;
    const auto of = [&mesh](const size_t triangle) { return mesh.surfaces[mesh.triangle_surfaces[triangle]].unlit; };
    CHECK(!of(0) && of(1) && !of(2), "unlit: the wrong triangles of the mesh are unlit");
}

void test_required_extensions() {
    // what a file may require: read, left out with a warning, or failed with a reason
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    d.mesh("\"POSITION\":" + text_of(positions));
    struct case_t {
        const char *extension;
        const char *warning; // null: loads without one, "": fails
    };
    const case_t cases[] = {
        {"KHR_mesh_quantization", nullptr},
        {"KHR_texture_transform", nullptr},
        {"KHR_xmp_json_ld", nullptr},
        {"KHR_materials_unlit", nullptr},
        {"KHR_materials_clearcoat", "the material extension KHR_materials_clearcoat is left out"},
        {"KHR_lights_punctual", "the lights of the file (KHR_lights_punctual) are left out"},
        {"KHR_texture_basisu", "the textures in KHR_texture_basisu are left out"},
        {"KHR_draco_mesh_compression", ""},
        {"EXT_meshopt_compression", ""},
        {"MSFT_unknown_extension", ""},
    };
    for (const case_t &c : cases) {
        d.extra = std::string("\"extensionsRequired\":[\"") + c.extension + "\"],";
        loaded_t l(d.json());
        if (c.warning && !*c.warning) {
            CHECK(!l.ok && l.error == std::string("the file needs the glTF extension ") + c.extension + ", which OpenRast doesn't support", "%s: %s", c.extension, l.error.c_str());
        } else {
            CHECK(l.ok && l.model.face_count == 1, "%s: %s", c.extension, l.error.c_str());
            CHECK(c.warning ? l.warned(c.warning) : l.warnings.empty(), "%s: %zu warnings", c.extension, l.warnings.size());
        }
    }
}

void test_warnings() {
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t texcoords = d.floats({0, 0, 1, 0, 0, 1}, "VEC2");
    const std::string attributes = "{\"POSITION\":" + text_of(positions) + ",\"TEXCOORD_0\":" + text_of(texcoords) + "}";
    // a mode glTF doesn't have: that primitive is left out
    d.meshes.push_back("{\"primitives\":[{\"attributes\":" + attributes + ",\"material\":0},{\"attributes\":" + attributes + ",\"mode\":9}]}");
    d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(png_of({0xFFFFFFFFu}, 1, 1))) + "}");
    d.textures.push_back("{\"source\":0}");
    // a normal map with another transform than its texture: it is read with the texture's
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"extensions\":{\"KHR_texture_transform\":{\"scale\":[2,2]}}}},"
                          "\"normalTexture\":{\"index\":0}}");
    // a material without a name is "material 1" in warnings
    d.materials.push_back("{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":4}}}");
    d.extra = "\"extensionsRequired\":[\"KHR_lights_punctual\",\"KHR_lights_punctual\",7],";
    loaded_t l(d.json());
    CHECK(l.ok && l.model.face_count == 1, "%s, %zu faces", l.error.c_str(), l.model.face_count);
    CHECK(l.warned("mesh 0 primitive 1 has the unknown mode 9 and is left out"), "unknown mode");
    CHECK(l.library.materials.size() == 2 && l.library.materials[0].normal_image >= 0 &&
              l.warned("material 0 has another KHR_texture_transform on its normal map than on its texture, it uses the texture's"),
          "normal map transform");
    CHECK(l.warned("material 1 names a texture that doesn't exist") && !l.warned("material material"), "material names in warnings");
    size_t lights = 0;
    for (const std::string &w : l.warnings) lights += w.find("KHR_lights_punctual") != std::string::npos ? 1 : 0;
    CHECK(lights == 1, "%zu warnings about the lights", lights);
    CHECK(l.warnings.size() == 4, "%zu warnings", l.warnings.size());

    // a hundred different warnings at most, then one that says so
    doc_t many;
    many.mesh("\"POSITION\":" + text_of(many.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3")));
    for (int i = 0; i < 150; ++i) {
        many.materials.push_back("{\"name\":\"m" + std::to_string(i) + "\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}}");
    }
    l.load(many.json());
    CHECK(l.ok && l.warnings.size() == 101 && l.warnings.back() == "more warnings are left out, these are the first 100", "%zu warnings",
          l.warnings.size());
    CHECK(l.warned("material m99 names a texture") && !l.warned("material m100 "), "the first hundred");
}

void test_alpha_modes() {
    // MASK: the alpha of the base color factor moves into the cutoff the texture gets, without a texture it decides
    // alone. BLEND keeps it
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t texcoords = d.floats({0, 0, 1, 0, 0, 1}, "VEC2");
    d.images.push_back("{\"bufferView\":" + text_of(d.view_of_bytes(png_of({0xFFFFFFFFu}, 1, 1))) + "}");
    d.textures.push_back("{\"source\":0}");
    const std::string texture = "{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}";
    d.materials = {
        texture + "},\"alphaMode\":\"MASK\"}",                                                         // cutoff 0.5
        texture + ",\"baseColorFactor\":[1,1,1,0.8]},\"alphaMode\":\"MASK\",\"alphaCutoff\":0.4}",   // 0.4 / 0.8
        texture + ",\"baseColorFactor\":[1,1,1,0.3]},\"alphaMode\":\"MASK\",\"alphaCutoff\":0.4}",   // see-through everywhere
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0.75]},\"alphaMode\":\"MASK\"}",          // solid everywhere
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0.25]},\"alphaMode\":\"MASK\"}",          // see-through everywhere
        texture + "},\"alphaMode\":\"MASK\",\"alphaCutoff\":0}",                                       // solid
        texture + "},\"alphaMode\":\"MASK\",\"alphaCutoff\":-1}",                                      // bad, solid
        texture + "},\"alphaMode\":\"BLEND\"}",                                                        // the texture has the alpha
        texture + "},\"alphaMode\":\"OPAQUE\",\"alphaCutoff\":0.7}",                                   // the cutoff doesn't count
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0.25]},\"alphaMode\":\"BLEND\",\"alphaCutoff\":0.7}",
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0]},\"alphaMode\":\"BLEND\"}",            // nothing can be seen of it
        "{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,0.25]}}",                                 // OPAQUE, solid
    };
    std::string primitives;
    for (size_t m = 0; m < d.materials.size(); ++m) {
        primitives += std::string(m ? "," : "") + "{\"attributes\":{\"POSITION\":" + text_of(positions) + ",\"TEXCOORD_0\":" + text_of(texcoords) +
                      "},\"material\":" + text_of(m) + "}";
    }
    d.meshes.push_back("{\"primitives\":[" + primitives + "]}");
    loaded_t l(d.json());
    CHECK(l.ok && l.library.materials.size() == 12, "%s", l.error.c_str());
    if (!l.ok || l.library.materials.size() != 12) return;

    const float cutoffs[12] = {0.5f, 0.5f}, alphas[12] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.25f, 0.0f, 1.0f};
    for (size_t m = 0; m < 12; ++m) {
        const material_t &material = l.library.materials[m];
        CHECK(material.alpha_cutoff == cutoffs[m] && material.blended == (m == 7 || m == 9 || m == 10) && material.alpha == alphas[m],
              "material %zu has the cutoff %g and the alpha %g, blended %d", m, material.alpha_cutoff, material.alpha, material.blended);
    }
    // the primitives of the materials that are see-through everywhere are left out, the materials stay
    const uint32_t materials[9] = {0, 1, 3, 5, 6, 7, 8, 9, 11};
    CHECK(l.model.face_count == 9, "%zu faces", l.model.face_count);
    for (size_t f = 0; f < 9 && f < l.model.face_count; ++f) CHECK(l.model.faces[f].material == materials[f], "face %zu has material %u", f, l.model.faces[f].material);
    CHECK(l.warned("material 6 has a bad alphaCutoff, it is drawn solid"), "bad alphaCutoff");
    CHECK(l.warnings.size() == 1, "%zu warnings", l.warnings.size());

    // the cutouts keep their texture, the others get a copy of it without the cutoff. the image has no alpha, so only one triangle
    // is see-through, and it is the last one now
    mesh_t mesh;
    const std::vector<uint32_t> textures = {1, 1, 0, 2, 2, 2, 2, 0, 0};
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.textures.size() == 3 && mesh.triangle_textures == textures &&
              mesh.textures[1].alpha_cutoff == 0.5f && mesh.textures[2].alpha_cutoff == 0.0f,
          "mesh textures");
    CHECK(mesh.blended_triangles == 1 && mesh.alphas.size() == mesh.vertex_count() && mesh.alphas[mesh.indexes.back()] == 0.25f, "%zu see-through triangles", mesh.blended_triangles);
}

/**
 * @brief the alpha of COLOR_0 counts for a blended material, and only there
 */
void test_vertex_alphas() {
    doc_t d;
    const size_t positions = d.floats({0, 0, 0, 1, 0, 0, 0, 1, 0}, "VEC3");
    const size_t colors = d.floats({1, 0, 0, 0.5f, 0, 1, 0, 1, 0, 0, 1, 0}, "VEC4"), solid = d.floats({1, 0, 0, 0, 1, 0, 0, 0, 1}, "VEC3"),
                 strange = d.floats({1, 0, 0, 7, 0, 1, 0, -3, 0, 0, 1, 1}, "VEC4");
    d.materials = {"{\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.5]}}", "{\"alphaMode\":\"BLEND\"}", "{}"};
    std::string primitives;
    for (const size_t c : {colors, solid, strange}) {
        for (size_t m = 0; m < d.materials.size(); ++m) {
            primitives += std::string(primitives.empty() ? "" : ",") + "{\"attributes\":{\"POSITION\":" + text_of(positions) + ",\"COLOR_0\":" + text_of(c) + "},\"material\":" + text_of(m) + "}";
        }
    }
    d.meshes.push_back("{\"primitives\":[" + primitives + "]}");
    loaded_t l(d.json());
    CHECK(l.ok && l.model.vertex_count == 27 && l.warnings.empty(), "%s", l.error.c_str());
    if (!l.ok || l.model.vertex_count != 27) return;
    const uint32_t expected[3][3] = {{128, 255, 0}, {255, 255, 255}, {255, 0, 255}};
    for (size_t v = 0; v < 27; ++v) CHECK(l.model.vertices[v].color >> 24 == expected[v / 9][v % 3], "vertex %zu has the alpha %u", v, l.model.vertices[v].color >> 24);

    // the first material is see-through anyway. the second one is where a vertex is, which goes for all of its triangles
    mesh_t mesh;
    CHECK(mesh_build(&l.model, &l.library, MESH_DEFAULT_CREASE_ANGLE, &mesh) && mesh.triangle_count() == 9 && mesh.blended_triangles == 6, "%zu see-through triangles", mesh.blended_triangles);
    if (mesh.triangle_count() != 9 || mesh.blended_triangles != 6) return;
    // material 0 and 1 with each of the colors, in the order of the file
    for (size_t t = 0; t < 6; ++t) {
        for (size_t k = 0; k < 3; ++k) {
            const float alpha = static_cast<float>(expected[t / 2][k]) / 255.0f * (t % 2 ? 1.0f : 0.5f), got = mesh.alphas[mesh.indexes[(3 + t) * 3 + k]];
            CHECK(std::fabs(got - alpha) < 1e-6f, "corner %zu of see-through triangle %zu has the alpha %g", k, t, got);
        }
    }
}

} // namespace

void run_gltf_tests() {
    test_json_values();
    test_json_errors();
    test_json_locale();
    test_triangle();
    test_attributes();
    test_transforms();
    test_modes();
    test_sparse_and_quantized();
    test_materials();
    test_scenes();
    test_files();
    test_broken();
    test_limits();
    test_matches_obj();
    test_texture_rotation();
    test_texcoord_sets();
    test_instancing();
    test_surfaces();
    test_double_sided();
    test_specular_glossiness();
    test_unlit();
    test_required_extensions();
    test_warnings();
    test_alpha_modes();
    test_vertex_alphas();
}
