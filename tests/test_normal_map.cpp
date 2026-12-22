/**
 * @file
 * @brief normal map tests: the mtl statements, bump maps turned into normal maps, tangents, loading from files, and
 *        normal mapped surfaces against geometry whose normals are turned the same way
 */

#include "test_common.hpp"
#include "../src/render/camera.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include <array>
#include <cstdlib>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t W = 96;
constexpr uint32_t H = 96;
constexpr color_t BACKGROUND = 0xFF000000u;

int channel(const uint32_t color, const int shift) {
    return static_cast<int>(color >> shift & 0xFF);
}

image_t solid(const uint32_t w, const uint32_t h, const uint32_t color) {
    image_t image;
    image.width = w;
    image.height = h;
    image.pixels.assign(static_cast<size_t>(w) * h, color);
    return image;
}

/**
 * @brief an image with one row
 */
image_t make_colors(const std::vector<uint32_t> &colors) {
    image_t image;
    image.width = static_cast<uint32_t>(colors.size());
    image.height = 1;
    image.pixels = colors;
    return image;
}

/**
 * @brief x / z of an encoded normal: the slope it stands for
 */
float slope_x(const uint32_t texel) {
    return static_cast<float>(channel(texel, 16) - 128) / static_cast<float>(channel(texel, 0) - 128);
}

std::vector<uint32_t> render(renderer_t &renderer, const mesh_t &mesh, const camera_t &camera, const render_settings_t &settings) {
    buffers_t buf(W, H);
    const mat4f_t model = mat4f_identity();
    renderer.render_mesh(buf.fb, buf.db, &mesh, &model, &camera, &settings, &BACKGROUND);
    return std::vector<uint32_t>(buf.fb->buffer, buf.fb->buffer + static_cast<size_t>(W) * H);
}

/**
 * @return the biggest difference of a channel between a and b
 */
int max_difference(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    int worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (const int shift : {16, 8, 0}) worst = std::max(worst, std::abs(channel(a[i], shift) - channel(b[i], shift)));
    }
    return worst;
}

int drawn_pixels(const std::vector<uint32_t> &image) {
    int drawn = 0;
    for (const uint32_t p : image) drawn += p != BACKGROUND;
    return drawn;
}

/**
 * @brief a mesh from obj text: every material gets the 2 x 2 white texture, and the normal map when one is given
 */
mesh_t build(const std::string &text, const image_t *normal_map) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "normal maps: parse failed");
    material_library_t library;
    library.images.push_back(solid(2, 2, 0xFFFFFFFFu));
    if (normal_map) library.images.push_back(*normal_map);
    library.materials.resize(model.material_name_count);
    for (material_t &m : library.materials) {
        m.image = 0;
        if (normal_map) m.normal_image = 1;
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "normal maps: build failed");
    obj_free(&model);
    return mesh;
}

/**
 * @brief the square [-1, 1] x [-1, 1] at z = 0 facing +z, its normal n, the texture mapped by uv(x, y) at the corners
 */
std::string square_text(const vec3f_t n, const char *uvs) {
    char text[512];
    snprintf(text, sizeof(text),
             "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n%svn %.9g %.9g %.9g\nusemtl m\nf 1/1/1 2/2/1 3/3/1 4/4/1\n", uvs, n.x, n.y, n.z);
    return text;
}

// texture coordinates of the square's corners (-1, -1), (1, -1), (1, 1), (-1, 1): u to the right and v up, u to
// the left (a mirrored texture), and turned: u up, v to the left
const char *UV_PLAIN = "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n";
const char *UV_MIRRORED = "vt 1 0\nvt 0 0\nvt 0 1\nvt 1 1\n";
const char *UV_TURNED = "vt 0 1\nvt 0 0\nvt 1 0\nvt 1 1\n";

/**
 * @brief bump, map_Bump and norm statements in mtl text
 */
void test_bump_statements() {
    const std::vector<mtl_material_t> m = mtl_parse(
        "newmtl a\nmap_Kd a.png\nbump -bm 0.5 h.png\n"
        "newmtl b\nmap_Bump -s 2 3 1 -o 0.5 0.25 sub\\n.png\n"
        "newmtl c\nnorm -bm 2 n2.png\nbump h2.png\n"
        "newmtl d\nbump -bm 3 h3.png\nnorm n3.png\n"
        "newmtl e\nMAP_BUMP x y.png\n"
        "newmtl f\nKd 1 0 0\n");
    CHECK(m.size() == 6, "bump statements: %zu materials, expected 6", m.size());
    if (m.size() != 6) return;

    CHECK(m[0].bump_map.file == "h.png" && m[0].bump_multiplier == 0.5f && !m[0].bump_is_normal_map && m[0].diffuse_map.file == "a.png",
          "bump statements: a has '%s' -bm %g", m[0].bump_map.file.c_str(), m[0].bump_multiplier);
    CHECK(m[1].bump_map.file == "sub/n.png" && m[1].bump_map.uv_scale.x == 2.0f && m[1].bump_map.uv_scale.y == 3.0f && m[1].bump_map.uv_offset.x == 0.5f &&
              m[1].bump_map.uv_offset.y == 0.25f && m[1].diffuse_map.uv_scale.x == 1.0f && m[1].bump_multiplier == 1.0f,
          "bump statements: b has '%s', -s %g %g, -o %g %g", m[1].bump_map.file.c_str(), m[1].bump_map.uv_scale.x, m[1].bump_map.uv_scale.y,
          m[1].bump_map.uv_offset.x, m[1].bump_map.uv_offset.y);
    CHECK(m[2].bump_map.file == "n2.png" && m[2].bump_is_normal_map && m[2].bump_multiplier == 2.0f,
          "bump statements: norm has to win over a later bump, c has '%s'", m[2].bump_map.file.c_str());
    CHECK(m[3].bump_map.file == "n3.png" && m[3].bump_is_normal_map && m[3].bump_multiplier == 1.0f,
          "bump statements: norm has to replace an earlier bump, d has '%s' -bm %g", m[3].bump_map.file.c_str(), m[3].bump_multiplier);
    CHECK(m[4].bump_map.file == "x y.png" && !m[4].bump_is_normal_map, "bump statements: e has '%s'", m[4].bump_map.file.c_str());
    CHECK(m[5].bump_map.file.empty(), "bump statements: f has a bump map '%s'", m[5].bump_map.file.c_str());
}

/**
 * @brief gray images are heights, others normals
 */
void test_gray_detection() {
    image_t gray = solid(4, 4, 0xFF808080u);
    gray.pixels[3] = 0xFF7F8081u; // off by 1 and 2, like a jpeg
    CHECK(image_is_gray(gray), "gray: a gray image with jpeg noise isn't gray");
    CHECK(!image_is_gray(solid(4, 4, 0xFF8080FFu)), "gray: a flat normal map counts as gray");
    gray.pixels[5] = 0xFF808084u;
    CHECK(!image_is_gray(gray), "gray: a pixel 4 apart counts as gray");
}

/**
 * @brief slopes of a height map: direction, size with -bm, wrapping at the edges
 */
void test_heights_to_normals() {
    // the same height everywhere is flat
    const image_t flat = normal_map_from_heights(solid(7, 5, 0xFF646464u), 1.0f);
    bool all_flat = flat.width == 7 && flat.height == 5 && flat.pixels.size() == 35;
    for (const uint32_t p : flat.pixels) all_flat &= p == 0xFF8080FFu;
    CHECK(all_flat, "heights: an even height map doesn't give flat normals");

    // rising to the right: the normal leans to the left, as much as the depth says
    image_t ramp;
    ramp.width = 64;
    ramp.height = 8;
    for (uint32_t y = 0; y < 8; ++y) {
        for (uint32_t x = 0; x < 64; ++x) ramp.pixels.push_back(0xFF000000u | (x * 4) * 0x010101u);
    }
    const image_t steep = normal_map_from_heights(ramp, 32.0f);
    const image_t steeper = normal_map_from_heights(ramp, 64.0f);
    // 4 / 255 of the depth per texel, the depth is 16 / 1024 * sqrt(64 * 8) * 32 texels
    const double s = 4.0 / 255.0 * BUMP_DEPTH_PER_1024_TEXELS / 1024.0 * std::sqrt(64.0 * 8.0) * 32.0;
    const int expected_red = static_cast<int>(std::lround(-s / std::sqrt(1.0 + s * s) * 127.0 + 128.0));
    bool even = true;
    for (uint32_t y = 0; y < 8; ++y) {
        for (uint32_t x = 1; x < 63; ++x) even &= steep.pixels[y * 64 + x] == steep.pixels[3 * 64 + 10];
    }
    const uint32_t a = steep.pixels[3 * 64 + 10];
    const uint32_t b = steeper.pixels[3 * 64 + 10];
    CHECK(even, "heights: an even slope gives different normals");
    CHECK(std::abs(channel(a, 16) - expected_red) <= 1 && channel(a, 8) == 128,
          "heights: rising to the right gives %08x, expected red %d and green 128", a, expected_red);
    CHECK(std::fabs(slope_x(b) / slope_x(a) - 2.0f) < 0.1f, "heights: -bm 64 gives slope %g, -bm 32 gives %g, expected twice", slope_x(b), slope_x(a));
    // the texture repeats: at the left edge it falls from 252 to 0 and rises to 4, the normal leans the other way
    CHECK(channel(steep.pixels[0], 16) > 128, "heights: the left edge doesn't wrap around, %08x", steep.pixels[0]);

    // rising downwards in the image: the normal leans up (y of the normal map points up)
    image_t down;
    down.width = 8;
    down.height = 64;
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 8; ++x) down.pixels.push_back(0xFF000000u | (y * 4) * 0x010101u);
    }
    const uint32_t d = normal_map_from_heights(down, 32.0f).pixels[20 * 8 + 3];
    CHECK(channel(d, 8) > 128 && channel(d, 16) == 128, "heights: rising downwards gives %08x, expected green above 128", d);

    // no size, no pixels
    CHECK(normal_map_from_heights(image_t{}, 1.0f).pixels.empty(), "heights: an empty image gives pixels");
}

/**
 * @brief normal map files: 128 stays exactly 0, -bm steepens or flattens
 */
void test_normals_to_normals() {
    image_t in;
    in.width = 6;
    in.height = 1;
    in.pixels = {0xFF8080FFu, 0xFF7F7FFFu, 0xFFA080FAu, 0xFFFF8080u, 0xFF000000u, 0xFF8080FFu};
    const image_t same = normal_map_from_normals(in, 1.0f);
    const image_t steeper = normal_map_from_normals(in, 2.0f);
    const image_t flat = normal_map_from_normals(in, 0.0f);
    CHECK(same.pixels[0] == 0xFF8080FFu, "normals: flat becomes %08x", same.pixels[0]);
    // 127 is a little below 0, and stays so
    CHECK(same.pixels[1] == 0xFF7F7FFFu, "normals: 7f7fff becomes %08x", same.pixels[1]);
    CHECK(std::abs(channel(same.pixels[2], 16) - 0xA0) <= 1 && channel(same.pixels[2], 8) == 128,
          "normals: a leaning normal changes to %08x", same.pixels[2]);
    CHECK(std::fabs(slope_x(steeper.pixels[2]) / slope_x(same.pixels[2]) - 2.0f) < 0.1f, "normals: -bm 2 gives slope %g instead of twice %g",
          slope_x(steeper.pixels[2]), slope_x(same.pixels[2]));
    CHECK(channel(same.pixels[3], 16) == 255, "normals: pointing right becomes %08x", same.pixels[3]);
    CHECK(flat.pixels[2] == 0xFF8080FFu, "normals: -bm 0 isn't flat, %08x", flat.pixels[2]);
    // all channels 0 points away from the surface: it still gets encoded, without nan
    CHECK((same.pixels[4] & 0xFF000000u) == 0xFF000000u && channel(same.pixels[4], 0) < 128, "normals: pointing inwards gives %08x", same.pixels[4]);
}

/**
 * @brief whether a texel is the normal (x, y, z), give or take what the rounding of floats does right between two bytes
 */
bool is_normal(const uint32_t texel, const double x, const double y, const double z) {
    const double length = std::sqrt(x * x + y * y + z * z);
    if (length == 0.0) return texel == 0xFF8080FFu;
    const auto fits = [length](const int got, const double v) { return std::fabs(got - (v / length * 127.0 + 128.0)) <= 0.501; };
    return texel >> 24 == 0xFF && fits(channel(texel, 16), x) && fits(channel(texel, 8), y) && fits(channel(texel, 0), z);
}

/**
 * @brief both kinds of maps against the definition in double, in sizes around the 8 texels that get computed at once
 */
void test_against_double() {
    std::mt19937 rng(17);
    size_t wrong_normals = 0, wrong_heights = 0, texels = 0;
    for (int k = 0; k < 600; ++k) {
        const float multiplier = std::array<float, 6>{1.0f, 0.0f, -1.5f, 0.3f, 12.0f, 40.0f}[k % 6];
        const int w = 1 + static_cast<int>(rng() % 20), h = 1 + static_cast<int>(rng() % 6);
        image_t image = solid(static_cast<uint32_t>(w), static_cast<uint32_t>(h), 0);
        // every third one from few colors, so that many normals have no length
        for (uint32_t &p : image.pixels) p = k % 3 ? static_cast<uint32_t>(rng()) : 0xFF7F7F7Fu + (rng() % 3) * 0x010101u;
        texels += image.pixels.size();

        const image_t normals = normal_map_from_normals(image, multiplier);
        for (size_t i = 0; i < image.pixels.size(); ++i) {
            const auto part = [&](const int shift) { return (channel(image.pixels[i], shift) - 128) / 127.0; };
            wrong_normals += !is_normal(normals.pixels[i], part(16) * static_cast<double>(multiplier), part(8) * static_cast<double>(multiplier), part(0));
        }

        const image_t bumps = normal_map_from_heights(image, multiplier);
        const double depth = static_cast<double>(BUMP_DEPTH_PER_1024_TEXELS) / 1024.0 * std::sqrt(w * h) * static_cast<double>(multiplier);
        const auto height = [&](const int x, const int y) {
            const uint32_t p = image.pixels[static_cast<size_t>((y + h) % h * w + (x + w) % w)];
            return (channel(p, 16) + channel(p, 8) + channel(p, 0)) / 765.0 * depth;
        };
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                wrong_heights += !is_normal(bumps.pixels[static_cast<size_t>(y * w + x)], (height(x - 1, y) - height(x + 1, y)) / 2.0, (height(x, y + 1) - height(x, y - 1)) / 2.0, 1.0);
            }
        }
    }
    CHECK(wrong_normals == 0, "normals: %zu of %zu texels are wrong", wrong_normals, texels);
    CHECK(wrong_heights == 0, "heights: %zu of %zu texels are wrong", wrong_heights, texels);

    // multipliers no float can hold the normals of
    const image_t image = make_colors({0xFFFF8080u, 0xFF008080u, 0xFF8000FFu, 0xFFFFFFFFu, 0xFF123456u});
    for (const float multiplier : {INFINITY, -INFINITY, NAN, 1e30f}) {
        const image_t normals = normal_map_from_normals(image, multiplier), bumps = normal_map_from_heights(image, multiplier);
        int flat = 0;
        for (size_t i = 0; i < image.pixels.size(); ++i) flat += (normals.pixels[i] == 0xFF8080FFu) + (bumps.pixels[i] == 0xFF8080FFu);
        CHECK(flat == 10, "multiplier %g: %d of 10 texels are flat", multiplier, flat);
    }
    // so small that their squares lose most of their digits: the direction stays, and no channel runs into the next one
    const image_t tiny = normal_map_from_normals(image, 1e-22f);
    CHECK(tiny.pixels[0] == 0xFFFF8080u && tiny.pixels[1] == 0xFF018080u, "multiplier 1e-22: %08x %08x", tiny.pixels[0], tiny.pixels[1]);
}

/**
 * @brief tangents follow u, the handedness follows v, vertices on a mirror seam get split
 */
void test_tangents() {
    const image_t flat = solid(1, 1, 0xFF8080FFu);
    struct case_t {
        const char *uvs;
        vec4f_t tangent;
        const char *name;
    };
    const case_t cases[] = {
        {UV_PLAIN, {1.0f, 0.0f, 0.0f, 1.0f}, "plain"},
        {UV_MIRRORED, {-1.0f, 0.0f, 0.0f, -1.0f}, "mirrored"},
        {UV_TURNED, {0.0f, 1.0f, 0.0f, 1.0f}, "turned"},
    };
    for (const case_t &c : cases) {
        const mesh_t mesh = build(square_text({0.0f, 0.0f, 1.0f}, c.uvs), &flat);
        bool right = mesh.normal_mapped() && mesh.tangents.size() == mesh.vertex_count() && mesh.vertex_count() == 4;
        for (const vec4f_t &t : mesh.tangents) {
            right &= std::fabs(t.x - c.tangent.x) < 1e-6f && std::fabs(t.y - c.tangent.y) < 1e-6f && std::fabs(t.z - c.tangent.z) < 1e-6f &&
                     t.w == c.tangent.w;
        }
        const vec4f_t t = mesh.tangents.empty() ? vec4f_t{} : mesh.tangents[0];
        CHECK(right, "tangents: %s square has (%g %g %g %g), expected (%g %g %g %g)", c.name, t.x, t.y, t.z, t.w, c.tangent.x, c.tangent.y,
              c.tangent.z, c.tangent.w);
    }

    // vertex normals that lean away from the face: the tangent has to stand at right angles to them, unit length
    const mesh_t leaning = build(square_text({0.6f, 0.0f, 0.8f}, UV_PLAIN), &flat);
    bool square = leaning.tangents.size() == 4;
    for (size_t v = 0; square && v < leaning.vertex_count(); ++v) {
        const vec4f_t t = leaning.tangents[v];
        const vec3f_t n = leaning.normals[v];
        square &= std::fabs(t.x * n.x + t.y * n.y + t.z * n.z) < 1e-6f && std::fabs(t.x * t.x + t.y * t.y + t.z * t.z - 1.0f) < 1e-6f &&
                  t.x > 0.0f && t.w == 1.0f;
    }
    CHECK(square, "tangents: with leaning vertex normals the tangent isn't at right angles to them");

    // two squares side by side, the right one with the texture mirrored, the same uv on the edge between them
    const std::string seam =
        "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\nv 1 1 0\nv 2 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\nvn 0 0 1\nusemtl m\n"
        "f 1/1/1 2/2/1 5/4/1 4/3/1\nf 2/2/1 3/1/1 6/3/1 5/4/1\n";
    const mesh_t split = build(seam, &flat);
    const mesh_t shared = build(seam, nullptr);
    CHECK(split.vertex_count() == 8 && shared.vertex_count() == 6,
          "tangents: the mirror seam has %zu vertices with a normal map (expected 8) and %zu without (expected 6)", split.vertex_count(),
          shared.vertex_count());
    bool sides = split.tangents.size() == 8;
    for (size_t t = 0; sides && t < split.triangle_count(); ++t) {
        const float expected = t < 2 ? 1.0f : -1.0f;
        for (int k = 0; k < 3; ++k) {
            const vec4f_t tangent = split.tangents[split.indexes[t * 3 + k]];
            sides &= tangent.w == expected && std::fabs(tangent.x - expected) < 1e-6f;
        }
    }
    CHECK(sides, "tangents: the two sides of the mirror seam don't keep their own tangents");
    CHECK(!shared.normal_mapped() && shared.triangle_normal_maps.empty(), "tangents: a mesh without normal maps has tangents");

    // only one of two materials has a normal map: the other gets the flat one
    obj_model model{};
    CHECK(load_obj_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl a\nf 1/1 2/2 3/3\nusemtl b\nf 2/2 4/3 3/1\n", &model),
          "tangents: parse failed");
    material_library_t library;
    library.images = {solid(2, 2, 0xFFFF0000u), solid(2, 2, 0xFF9080F0u)};
    library.materials.resize(2);
    library.materials[0].normal_image = 1;
    library.materials[1].image = 0;
    mesh_t mixed;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mixed), "tangents: build failed");
    obj_free(&model);
    const bool flat_last = mixed.textures.size() == 4 && mixed.textures.back().texels.size() == 1 && mixed.textures.back().texels[0] == 0xFF8080FFu;
    CHECK(flat_last && mixed.triangle_normal_maps.size() == 2 && mixed.triangle_normal_maps[0] == 2 && mixed.triangle_normal_maps[1] == 3 &&
              mixed.triangle_textures[0] == 0 && mixed.triangle_textures[1] == 1,
          "tangents: textures or normal maps of two materials are wrong (%zu textures)", mixed.textures.size());
}

/**
 * @brief a normal map that turns the normal has to look like geometry whose normals are turned the same way, for
 *        plain, mirrored and turned texture coordinates, from the front and from behind, with one white light and
 *        with three colored ones, and from so close that the triangles get clipped
 */
void test_turned_normals() {
    // a normal leaning right, a bit down and out of the surface, as the shader decodes it
    const uint32_t texel = 0xFFC86AE0u;
    const vec3f_t d = {(0xC8 - 128) / 127.0f, (0x6A - 128) / 127.0f, (0xE0 - 128) / 127.0f};
    const image_t map = solid(4, 4, texel);

    // the same normal in model space: tangent * x + bitangent * y + normal * z
    struct case_t {
        const char *uvs;
        vec3f_t tangent;
        vec3f_t bitangent;
        const char *name;
    };
    const case_t cases[] = {
        {UV_PLAIN, {1, 0, 0}, {0, 1, 0}, "plain"},
        {UV_MIRRORED, {-1, 0, 0}, {0, 1, 0}, "mirrored"},
        {UV_TURNED, {0, 1, 0}, {-1, 0, 0}, "turned"},
    };

    // one white light that stays in the world, on the side the camera looks at, and three colored ones
    lighting_t key;
    key.lights[0].follow_camera = false;
    const lighting_t studio = lighting_preset(LIGHTING_STUDIO);

    renderer_t renderer(1);
    for (const case_t &c : cases) {
        // the square's normal is (0, 0, 1)
        const vec3f_t turned = {c.tangent.x * d.x + c.bitangent.x * d.y, c.tangent.y * d.x + c.bitangent.y * d.y,
                                c.tangent.z * d.x + c.bitangent.z * d.y + d.z};
        const mesh_t mapped = build(square_text({0.0f, 0.0f, 1.0f}, c.uvs), &map);
        const mesh_t reference = build(square_text(turned, c.uvs), nullptr);
        const mesh_t unturned = build(square_text({0.0f, 0.0f, 1.0f}, c.uvs), nullptr);

        for (const float yaw : {0.0f, 3.14159265f}) {
            // from the left, where the turned normal looks clearly different
            key.lights[0].direction = {-0.8f, 0.3f, yaw == 0.0f ? 0.6f : -0.6f};
            for (const lighting_t *lighting : {static_cast<const lighting_t *>(&key), &studio}) {
              for (const float distance : {3.0f, 0.08f}) {
                camera_t camera;
                camera.distance = distance;
                camera.yaw = yaw;
                camera.pitch = 0.0f;
                render_settings_t settings;
                settings.lighting = *lighting;
                const std::vector<uint32_t> a = render(renderer, mapped, camera, settings);
                const std::vector<uint32_t> b = render(renderer, reference, camera, settings);
                const std::vector<uint32_t> flat = render(renderer, unturned, camera, settings);
                const int difference = max_difference(a, b);
                CHECK(drawn_pixels(a) > static_cast<int>(W * H / 4) && difference <= 2,
                      "turned normals: %s, %s, %s lights, distance %g: differs from turned geometry by up to %d", c.name,
                      yaw == 0.0f ? "front" : "back", lighting == &key ? "one" : "studio", distance, difference);
                CHECK(max_difference(a, flat) > 20, "turned normals: %s, %s: the normal map changes nothing (%08x %08x %08x)", c.name,
                      yaw == 0.0f ? "front" : "back", a[W * H / 2 + W / 2], b[W * H / 2 + W / 2], flat[W * H / 2 + W / 2]);

                // switched off it is the surface without the normal map
                settings.normal_maps = false;
                CHECK(render(renderer, mapped, camera, settings) == flat, "turned normals: %s with normal maps off differs from no normal map", c.name);
              }
            }
        }
    }
}

/**
 * @brief a flat normal map changes no bit: with shadows, msaa, several threads, all filters
 */
void test_flat_normal_map() {
    // a square on the ground and a small one above it that shadows it
    const std::string text =
        "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\nv -0.3 0.6 -0.3\nv 0.3 0.6 -0.3\nv 0.3 0.6 0.3\nv -0.3 0.6 0.3\n"
        "vt 0 0\nvt 2 0\nvt 2 2\nvt 0 2\nvn 0 1 0\nusemtl m\n"
        "f 1/1/1 4/4/1 3/3/1 2/2/1\nf 5/1/1 8/4/1 7/3/1 6/2/1\n";
    const image_t flat_map = solid(1, 1, 0xFF8080FFu);
    image_t checker = solid(8, 8, 0xFF2040A0u);
    for (size_t i = 0; i < checker.pixels.size(); ++i) {
        if ((i / 8 + i % 8) % 2) checker.pixels[i] = 0xFFE0C080u;
    }

    // the checker as texture, with and without the flat normal map
    const auto build_checker = [&](const bool with_map) {
        obj_model model{};
        CHECK(load_obj_text(text.c_str(), &model), "flat normal map: parse failed");
        material_library_t library;
        library.images = {checker, flat_map};
        library.materials.resize(1);
        library.materials[0].image = 0;
        if (with_map) library.materials[0].normal_image = 1;
        mesh_t mesh;
        CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "flat normal map: build failed");
        obj_free(&model);
        return mesh;
    };
    const mesh_t mapped = build_checker(true);
    const mesh_t plain = build_checker(false);
    CHECK(mapped.normal_mapped() && !plain.normal_mapped(), "flat normal map: the meshes aren't what they should be");

    lighting_t sun = lighting_preset(LIGHTING_SUN);
    camera_t camera;
    camera.distance = 3.0f;
    camera.yaw = 0.5f;
    camera.pitch = 0.6f;
    shadow_map_t map;
    int cases = 0;
    int mismatched = 0;
    for (const unsigned threads : {1u, 3u}) {
        renderer_t renderer(threads);
        for (const bool shadows : {false, true}) {
            const mat4f_t model = mat4f_identity();
            if (shadows) {
                CHECK(shadow_map_aim(&map, sun, 0, camera, {0.0f, 0.0f, 0.0f}, 1.5f, 256), "flat normal map: aiming failed");
                renderer.render_shadow_map(&map, &plain, &model);
            }
            for (const uint8_t msaa : {1, 4}) {
                for (int filter = 0; filter < FILTER_COUNT; ++filter) {
                    for (const lighting_t &lighting : {sun, lighting_preset(LIGHTING_STUDIO)}) {
                        render_settings_t settings;
                        settings.lighting = lighting;
                        settings.msaa = msaa;
                        settings.filter = static_cast<texture_filter_t>(filter);
                        settings.shadows = shadows ? &map : nullptr;
                        const std::vector<uint32_t> a = render(renderer, mapped, camera, settings);
                        const std::vector<uint32_t> b = render(renderer, plain, camera, settings);
                        ++cases;
                        if (a != b) {
                            ++mismatched;
                            printf("  flat normal map: %u threads, shadows %d, msaa %d, filter %d differ by up to %d\n", threads, shadows, msaa, filter,
                                   max_difference(a, b));
                        }
                    }
                }
            }
        }
    }
    CHECK(mismatched == 0, "flat normal map: %d of %d renders differ from the same mesh without normal map", mismatched, cases);
}

/**
 * @brief writes data to path
 */
bool write_file(const std::string &path, const std::string &data) {
    FILE *file = fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool ok = fwrite(data.data(), 1, data.size(), file) == data.size();
    return fclose(file) == 0 && ok;
}

/**
 * @brief a binary pnm file: P5 gray or P6 color, w x h, every pixel from pixel(x, y)
 */
template <typename Pixel>
std::string pnm(const bool gray, const uint32_t w, const uint32_t h, Pixel pixel) {
    std::string data = (gray ? "P5\n" : "P6\n") + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t p = pixel(x, y);
            if (gray) {
                data += static_cast<char>(p & 0xFF);
            } else {
                data += static_cast<char>(p >> 16 & 0xFF);
                data += static_cast<char>(p >> 8 & 0xFF);
                data += static_cast<char>(p & 0xFF);
            }
        }
    }
    return data;
}

/**
 * @brief an obj with an mtl and image files on disk: gray bump maps become heights, colored ones and norm
 *        normals, files used twice load once, missing ones warn
 */
void test_load_from_files() {
    char directory[] = "/tmp/openrast_normal_maps_XXXXXX";
    if (!mkdtemp(directory)) {
        CHECK(false, "load: no temporary directory");
        return;
    }
    const std::string dir = directory;
    const auto ramp = [](const uint32_t x, uint32_t) { return x * 30 * 0x010101u; };
    const auto leaning = [](uint32_t, uint32_t) { return 0xC080F0u; };
    const bool written =
        write_file(dir + "/heights.pgm", pnm(true, 8, 8, ramp)) && write_file(dir + "/normals.ppm", pnm(false, 4, 4, leaning)) &&
        write_file(dir + "/m.mtl",
                   "newmtl heights\nbump heights.pgm\n"
                   "newmtl normals\nmap_Bump normals.ppm\n"
                   "newmtl forced\nnorm -bm 1 heights.pgm\n"
                   "newmtl again\nbump heights.pgm\n"
                   "newmtl moved\nmap_Kd -s 2 2 normals.ppm\nbump heights.pgm\n"
                   "newmtl missing\nbump nothing.png\n") &&
        write_file(dir + "/m.obj",
                   "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n"
                   "usemtl heights\nf 1/1/1 2/2/1 3/3/1\nusemtl normals\nf 1/1/1 2/2/1 3/3/1\nusemtl forced\nf 1/1/1 2/2/1 3/3/1\n"
                   "usemtl again\nf 1/1/1 2/2/1 3/3/1\nusemtl moved\nf 1/1/1 2/2/1 3/3/1\nusemtl missing\nf 1/1/1 2/2/1 3/3/1\n");
    CHECK(written, "load: writing the files failed");

    obj_model model{};
    CHECK(obj_load((dir + "/m.obj").c_str(), &model), "load: obj failed: %s", model.error);
    material_library_t library;
    std::vector<std::string> warnings;
    CHECK(materials_load((dir + "/m.obj").c_str(), &model, &library, &warnings), "load: materials failed");

    const auto &m = library.materials;
    CHECK(m.size() == 6, "load: %zu materials", m.size());
    if (m.size() == 6) {
        // heights, normals, heights read as normals, the diffuse texture of moved: 4 images, heights once
        CHECK(library.images.size() == 4, "load: %zu images, expected 4", library.images.size());
        CHECK(m[0].normal_image >= 0 && m[3].normal_image == m[0].normal_image && m[4].normal_image == m[0].normal_image,
              "load: the same bump map isn't shared (%d, %d, %d)", m[0].normal_image, m[3].normal_image, m[4].normal_image);
        CHECK(m[1].normal_image >= 0 && m[2].normal_image >= 0 && m[1].normal_image != m[0].normal_image && m[2].normal_image != m[0].normal_image,
              "load: normals or norm share the height map (%d, %d)", m[1].normal_image, m[2].normal_image);
        CHECK(m[5].normal_image == -1 && m[0].image == -1, "load: missing has normal image %d, heights image %d", m[5].normal_image, m[0].image);
        if (library.images.size() == 4 && m[0].normal_image >= 0 && m[1].normal_image >= 0 && m[2].normal_image >= 0) {
            const uint32_t from_heights = library.images[m[0].normal_image].pixels[3 * 8 + 4];
            const uint32_t from_normals = library.images[m[1].normal_image].pixels[5];
            const uint32_t forced = library.images[m[2].normal_image].pixels[3 * 8 + 4];
            CHECK(channel(from_heights, 16) < 128 && channel(from_heights, 8) == 128, "load: the ramp gives %08x, expected leaning left", from_heights);
            CHECK(std::abs(channel(from_normals, 16) - 0xC0) <= 1 && channel(from_normals, 8) == 128,
                  "load: the normal map gives %08x, expected about c080f0", from_normals);
            // norm reads the gray ramp as normals: gray means pointing into all three directions alike
            CHECK(channel(forced, 16) == channel(forced, 8), "load: norm turned a gray image into %08x", forced);
        }
        // moved takes the -s of map_Kd and warns about the other one of bump
        CHECK(m[4].uv_scale.x == 2.0f, "load: moved has -s %g", m[4].uv_scale.x);
    }
    bool warned_options = false;
    bool warned_missing = false;
    for (const std::string &w : warnings) {
        warned_options |= w.find("other -s or -o") != std::string::npos;
        warned_missing |= w.find("nothing.png") != std::string::npos;
    }
    CHECK(warned_options && warned_missing, "load: missing warnings (options %d, missing file %d)", warned_options, warned_missing);

    mesh_t mesh;
    CHECK(mesh_build(&model, &library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "load: mesh failed");
    CHECK(mesh.normal_mapped() && mesh.textured() && mesh.triangle_normal_maps.size() == 6, "load: the mesh has no normal maps");
    obj_free(&model);

    for (const char *name : {"heights.pgm", "normals.ppm", "m.mtl", "m.obj"}) unlink((dir + "/" + name).c_str());
    rmdir(directory);
}

} // namespace

void run_normal_map_tests() {
    test_bump_statements();
    test_gray_detection();
    test_heights_to_normals();
    test_normals_to_normals();
    test_against_double();
    test_tangents();
    test_turned_normals();
    test_flat_normal_map();
    test_load_from_files();
}
