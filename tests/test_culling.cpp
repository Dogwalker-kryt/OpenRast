/**
 * Tests for the sides of triangles: what mesh_build() finds out about them, that CULLING_AUTO only leaves out what nobody can
 * see, one-sided materials, and matrices that make the mirror image of a mesh.
 */

#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/soft_shadows.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t WIDTH = 240, HEIGHT = 180;
constexpr color_t BACKGROUND = 0xFF102030u;

/**
 * @brief text of an obj file, put together from several shapes
 */
struct shapes_t {
    std::string text;
    int vertices = 0;
    int triangles = 0;

    void vertex(const vec3f_t p) {
        char line[96];
        snprintf(line, sizeof(line), "v %.6f %.6f %.6f\nvt %.6f %.6f\n", p.x, p.y, p.z, p.x * 0.8f + 0.1f, p.y * 0.8f + p.z * 0.6f);
        text += line;
        ++vertices;
    }

    /**
     * @param corners counted from first
     */
    void face(const int first, const std::vector<int> &corners, const bool turned = false) {
        text += "f";
        for (size_t i = 0; i < corners.size(); ++i) {
            const std::string c = std::to_string(first + 1 + corners[turned ? corners.size() - 1 - i : i]);
            text += " " + c + "/" + c;
        }
        text += "\n";
        triangles += static_cast<int>(corners.size()) - 2;
    }

    enum ball_t { CLOSED, INSIDE_OUT, BOWL };

    /**
     * @param kind INSIDE_OUT: its front faces point in, BOWL: its upper part is missing
     */
    void ball(const vec3f_t center, const float radius, const ball_t kind = CLOSED) {
        constexpr int ROWS = 14, COLUMNS = 20;
        const bool inside_out = kind == INSIDE_OUT;
        const int first = vertices;
        const auto point = [&](const float down, const float around) {
            vertex({center.x + radius * std::sin(down) * std::cos(around), center.y + radius * std::cos(down), center.z + radius * std::sin(down) * std::sin(around)});
        };
        constexpr float PI = 3.14159265f;
        point(0.0f, 0.0f);
        point(PI, 0.0f);
        for (int r = 1; r < ROWS; ++r) {
            for (int c = 0; c < COLUMNS; ++c) point(PI * static_cast<float>(r) / ROWS, 2.0f * PI * static_cast<float>(c) / COLUMNS);
        }
        const auto at = [](const int r, const int c) { return 2 + (r - 1) * COLUMNS + c % COLUMNS; };
        for (int c = 0; c < COLUMNS; ++c) {
            if (kind != BOWL) face(first, {0, at(1, c + 1), at(1, c)}, inside_out);
            face(first, {1, at(ROWS - 1, c), at(ROWS - 1, c + 1)}, inside_out);
            for (int r = kind == BOWL ? 5 : 1; r + 1 < ROWS; ++r) face(first, {at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)}, inside_out);
        }
    }

    /**
     * @brief a square that isn't closed, its front looks towards +z
     */
    void sheet(const vec3f_t center, const float half) {
        const int first = vertices;
        for (const auto &p : {vec3f_t{-half, -half, 0.0f}, {half, -half, 0.0f}, {half, half, 0.0f}, {-half, half, 0.0f}}) vertex(vec3f_add(center, p));
        face(first, {0, 1, 2, 3});
    }
};

/**
 * @param library with a material for every usemtl of the text, in the order they show up
 */
mesh_t build(const std::string &text, const material_library_t *library = nullptr) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "%s", model.error);
    mesh_t mesh;
    CHECK(mesh_build(&model, library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "mesh_build");
    obj_free(&model);
    return mesh;
}

struct picture_t {
    std::vector<uint32_t> colors;
    std::vector<float> depths;

    bool covered(const size_t i) const { return depths[i] < INFINITY; }
    int covered() const { return static_cast<int>(std::count_if(depths.begin(), depths.end(), [](const float d) { return d < INFINITY; })); }
    bool operator==(const picture_t &other) const {
        return colors == other.colors && std::memcmp(depths.data(), other.depths.data(), depths.size() * sizeof(float)) == 0;
    }
};

picture_t render(const mesh_t &mesh, const camera_t &camera, const render_settings_t &settings, const mat4f_t &matrix = mat4f_identity(), const unsigned threads = 1) {
    static renderer_t one(1), three(3);
    static buffers_t buffers(WIDTH, HEIGHT);
    (threads == 1 ? one : three).render_mesh(buffers.fb, buffers.db, &mesh, &matrix, &camera, &settings, &BACKGROUND);
    constexpr size_t PIXELS = size_t{WIDTH} * HEIGHT;
    return {std::vector<uint32_t>(buffers.fb->buffer, buffers.fb->buffer + PIXELS), std::vector<float>(buffers.db->buffer, buffers.db->buffer + PIXELS)};
}

render_settings_t with(render_settings_t settings, const culling_t culling) {
    settings.culling = culling;
    return settings;
}

/**
 * @brief every shading, with and without msaa
 */
std::vector<render_settings_t> all_settings() {
    std::vector<render_settings_t> out;
    for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
        for (const uint8_t msaa : {1, 4}) {
            render_settings_t s;
            s.shade = static_cast<shade_mode_t>(shade);
            s.msaa = msaa;
            out.push_back(s);
        }
    }
    return out;
}

/**
 * @brief counts what is different between two pictures
 */
struct difference_t {
    int covered = 0;  // pixels that only one of them has something in
    int colors = 0;   // pixels with another color
    int most = 0;     // the biggest difference of a channel

    difference_t(const picture_t &a, const picture_t &b) {
        for (size_t i = 0; i < a.colors.size(); ++i) {
            covered += a.covered(i) != b.covered(i);
            colors += a.colors[i] != b.colors[i];
            for (const int shift : {0, 8, 16}) {
                most = std::max(most, std::abs(static_cast<int>(a.colors[i] >> shift & 0xFF) - static_cast<int>(b.colors[i] >> shift & 0xFF)));
            }
        }
    }
};

int count_sides(const mesh_t &mesh, const uint8_t sides) {
    return static_cast<int>(std::count(mesh.triangle_sides.begin(), mesh.triangle_sides.end(), sides));
}

/**
 * @brief closed surfaces from outside: the back faces cover exactly the pixels the front faces do, so without them the
 *        picture is the same but for a few pixels at the outlines, where rounding let a back win
 */
void test_from_outside() {
    shapes_t shapes;
    shapes.ball({0.0f, 0.0f, 0.0f}, 1.0f);
    shapes.ball({0.9f, 0.5f, 0.3f}, 0.7f); // one goes through the other
    shapes.ball({-1.3f, -0.6f, 0.4f}, 0.3f);
    const mesh_t mesh = build(shapes.text);
    CHECK(mesh.closed && mesh.triangle_sides.empty(), "closed %d, %zu sides", mesh.closed, mesh.triangle_sides.size());

    int changed = 0, covered = 0;
    for (const render_settings_t &settings : all_settings()) {
        for (int view = 0; view < 4; ++view) {
            camera_t camera;
            camera.yaw = static_cast<float>(view) * 1.7f;
            camera.pitch = static_cast<float>(view) * 0.6f - 0.9f;
            const picture_t automatic = render(mesh, camera, with(settings, CULLING_AUTO)), off = render(mesh, camera, with(settings, CULLING_OFF));
            const char *shade = shade_mode_name(settings.shade);
            CHECK(automatic == render(mesh, camera, with(settings, CULLING_ON)), "%s, msaa %d: not what CULLING_ON draws", shade, settings.msaa);
            CHECK(automatic == render(mesh, camera, with(settings, CULLING_AUTO), mat4f_identity(), 3), "%s, msaa %d: another picture with 3 threads", shade, settings.msaa);
            const difference_t d(automatic, off);
            CHECK(d.covered == 0, "%s, msaa %d: %d pixels are only covered with or without back faces", shade, settings.msaa, d.covered);
            changed += d.colors;
            covered += automatic.covered();
        }
    }
    CHECK(covered > 200000 && changed < covered / 1000, "%d of %d pixels changed", changed, covered);
}

/**
 * @brief inside a closed surface, and where the near plane cuts it open, the backs can be seen and have to be there
 */
void test_from_inside() {
    shapes_t shapes;
    shapes.ball({0.0f, 0.0f, 0.0f}, 1.0f);
    const mesh_t ball = build(shapes.text);
    for (const render_settings_t &settings : all_settings()) {
        for (const bool inside : {true, false}) {
            camera_t camera;
            if (inside) {
                camera.distance = 0.2f;
            } else {
                camera.near = 2.7f; // 0.3 behind the front of the ball
            }
            const picture_t automatic = render(ball, camera, with(settings, CULLING_AUTO)), on = render(ball, camera, with(settings, CULLING_ON));
            const char *shade = shade_mode_name(settings.shade), *where = inside ? "inside" : "cut open";
            CHECK(automatic == render(ball, camera, with(settings, CULLING_OFF)), "%s, %s, msaa %d: something is missing", where, shade, settings.msaa);
            CHECK(automatic.covered() > on.covered() + 1000, "%s, %s, msaa %d: %d pixels, %d without the backs", where, shade, settings.msaa, automatic.covered(), on.covered());
        }
    }
}

/**
 * @brief of a mesh with closed and open pieces only the closed ones lose their backs. one that is turned inside out has none
 */
void test_pieces() {
    shapes_t shapes;
    shapes.ball({-1.0f, 0.0f, 0.0f}, 0.8f);
    const int ball = shapes.triangles;
    shapes.sheet({0.2f, 0.0f, 0.0f}, 0.7f);
    shapes.ball({1.2f, 0.1f, 0.0f}, 0.6f, shapes_t::INSIDE_OUT);
    shapes.ball({-0.9f, 1.3f, 0.0f}, 0.4f, shapes_t::BOWL);
    // two sheets back to back, sewn together at their edges, enclose nothing
    const int first = shapes.vertices;
    for (const vec3f_t p : {vec3f_t{-0.4f, 1.0f, 0.0f}, {0.4f, 1.0f, 0.0f}, {0.4f, 1.6f, 0.1f}, {-0.4f, 1.6f, 0.1f}}) shapes.vertex(p);
    shapes.face(first, {0, 1, 2, 3});
    shapes.face(first, {3, 2, 1, 0});
    const mesh_t mesh = build(shapes.text);
    CHECK(!mesh.closed && mesh.triangle_sides.size() == mesh.triangle_count(), "closed %d, %zu sides", mesh.closed, mesh.triangle_sides.size());
    CHECK(count_sides(mesh, SIDE_BACK_HIDDEN) == ball && count_sides(mesh, 0) == shapes.triangles - ball &&
          std::count(mesh.triangle_sides.begin(), mesh.triangle_sides.begin() + ball, SIDE_BACK_HIDDEN) == ball,
          "%d of the triangles are part of a closed surface, expected the %d of the first ball", count_sides(mesh, SIDE_BACK_HIDDEN), ball);

    int changed = 0, covered = 0;
    for (const render_settings_t &settings : all_settings()) {
        for (int view = 0; view < 4; ++view) {
            camera_t camera;
            camera.yaw = 0.3f + static_cast<float>(view) * 1.6f;
            camera.distance = 3.6f;
            const picture_t automatic = render(mesh, camera, with(settings, CULLING_AUTO));
            const difference_t d(automatic, render(mesh, camera, with(settings, CULLING_OFF)));
            CHECK(d.covered == 0, "%s, msaa %d, view %d: %d pixels are only covered with or without back faces", shade_mode_name(settings.shade), settings.msaa,
                  view, d.covered);
            CHECK(automatic == render(mesh, camera, with(settings, CULLING_AUTO), mat4f_identity(), 3), "another picture with 3 threads");
            changed += d.colors;
            covered += automatic.covered();
        }
    }
    CHECK(covered > 200000 && changed < covered / 1000, "%d of %d pixels changed", changed, covered);

    // the shadow map doesn't miss the backs either
    render_settings_t settings;
    settings.lighting = lighting_preset(LIGHTING_SUN);
    mesh_t open = mesh;
    open.triangle_sides.clear();
    shadow_map_t maps[2];
    renderer_t renderer(1);
    const mat4f_t identity = mat4f_identity();
    for (int i = 0; i < 2; ++i) {
        CHECK(shadow_map_aim(&maps[i], settings.lighting, 0, camera_t{}, {0.0f, 0.4f, 0.0f}, 2.2f, 256), "aim");
        renderer.render_shadow_map(&maps[i], i == 0 ? &mesh : &open, &identity);
    }
    int holes = 0, drawn = 0;
    float most = 0.0f;
    for (size_t i = 0; i < maps[0].depth.size(); ++i) {
        const float a = maps[0].depth[i], b = maps[1].depth[i];
        holes += (a < INFINITY) != (b < INFINITY);
        drawn += a < INFINITY;
        if (a < INFINITY && b < INFINITY) most = std::max(most, std::fabs(a - b));
    }
    CHECK(holes == 0 && drawn > 5000 && most < 0.02f, "shadow map: %d of %d texels are empty with or without back faces, depths up to %g apart", holes, drawn, most);
}

/**
 * @brief a side of a box whose normals point in gets turned around by mesh_build(). every edge still has two triangles, but
 *        now the back of that side is outside, so nothing may be left out
 */
void test_turned_side() {
    std::string text;
    for (int i = 0; i < 8; ++i) {
        const auto place = [&](const int bit) { return i >> bit & 1 ? " 0.6" : " -0.6"; };
        text += std::string("v") + place(0) + place(1) + place(2) + "\n";
    }
    text += "vn 0 0 1\nvn 0 0 -1\nvn 1 0 0\nvn -1 0 0\nvn 0 1 0\nvn 0 -1 0\n";
    const char *sides[] = {"1 3 4 2", "6 8 4 2", "5 7 3 1", "7 8 4 3", "5 6 2 1", "5 6 8 7"}; // -z, x, -x, y, -y, z
    const int normals[] = {2, 3, 4, 5, 6, 1};
    const bool backwards[] = {false, true, false, false, true, false};
    for (const bool wrong : {false, true}) {
        std::string box = text;
        for (int side = 0; side < 6; ++side) {
            std::string corners[4];
            int k = 0;
            for (const char *c = sides[side]; *c; ++c) {
                // the last side is the one towards the camera
                if (*c != ' ') corners[k++] = std::string(" ") + *c + "//" + std::to_string(side == 5 && wrong ? 2 : normals[side]);
            }
            box += "f";
            for (int i = 0; i < 4; ++i) box += corners[backwards[side] ? 3 - i : i];
            box += "\n";
        }
        const mesh_t mesh = build(box);
        CHECK(mesh.closed == !wrong && mesh.triangle_sides.empty() && mesh.reoriented_triangles == 0, "wrong %d: closed %d, %zu sides, %zu turned", wrong, mesh.closed,
              mesh.triangle_sides.size(), mesh.reoriented_triangles);
        camera_t camera;
        const render_settings_t settings;
        const picture_t automatic = render(mesh, camera, with(settings, CULLING_AUTO));
        CHECK(automatic == render(mesh, camera, with(settings, CULLING_OFF)), "wrong %d: another picture without back faces", wrong);
        CHECK((automatic == render(mesh, camera, with(settings, CULLING_ON))) == !wrong, "wrong %d: what CULLING_ON draws", wrong);
    }
}

/**
 * @brief through the holes of a cutout the inside can be seen. a closed piece without the cutout still loses its backs
 */
void test_cutouts() {
    shapes_t shapes;
    shapes.text = "usemtl cage\n";
    shapes.ball({-0.8f, 0.0f, 0.0f}, 0.8f);
    const int ball = shapes.triangles;
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.materials[0].alpha_cutoff = 0.5f;
    image_t holes;
    holes.width = holes.height = 16;
    for (uint32_t i = 0; i < 256; ++i) holes.pixels.push_back((i / 16 / 4 + i % 16 / 4) % 2 ? 0xFFE0C080u : 0x00E0C080u);
    library.images = {holes};
    library.image_paths = {"holes.png"};

    const mesh_t alone = build(shapes.text, &library);
    CHECK(alone.closed && alone.has_cutouts() && alone.triangle_sides.empty(), "closed %d, cutouts %d, %zu sides", alone.closed, alone.has_cutouts(),
          alone.triangle_sides.size());
    shapes.text += "usemtl plain\n";
    shapes.ball({0.9f, 0.0f, 0.0f}, 0.7f);
    library.materials.resize(2);
    const mesh_t both = build(shapes.text, &library);
    CHECK(both.closed && count_sides(both, SIDE_BACK_HIDDEN) == ball && count_sides(both, 0) == ball, "%d triangles of closed surfaces without holes",
          count_sides(both, SIDE_BACK_HIDDEN));

    for (const render_settings_t &settings : all_settings()) {
        const camera_t camera;
        const picture_t automatic = render(alone, camera, with(settings, CULLING_AUTO));
        const char *shade = shade_mode_name(settings.shade);
        CHECK(automatic == render(alone, camera, with(settings, CULLING_OFF)), "%s, msaa %d: the inside is missing", shade, settings.msaa);
        CHECK(automatic.covered() > render(alone, camera, with(settings, CULLING_ON)).covered() + 500, "%s, msaa %d: no inside to be seen", shade, settings.msaa);
        const difference_t d(render(both, camera, with(settings, CULLING_AUTO)), render(both, camera, with(settings, CULLING_OFF)));
        CHECK(d.covered == 0 && d.colors < 40, "%s, msaa %d, both: %d pixels covered in only one, %d different", shade, settings.msaa, d.covered, d.colors);
    }
}

/**
 * @brief a one-sided material shows on the side its corners go around counterclockwise in the file, whatever the normals
 *        and its neighbours say
 */
void test_one_sided() {
    material_library_t library;
    library.materials.resize(2);
    library.materials[0].one_sided = true;
    const std::string positions = "v -1 -1 0\nv 0 -1 0\nv 0 1 0\nv -1 1 0\nv 1 -1 0\nv 1 1 0\nvn 0 0 1\nvn 0 0 -1\n";
    struct case_t {
        const char *name;
        const char *faces;
        bool default_one_sided;
        bool shown[2][2]; // [from the front, from the back][left half, right half]
        std::vector<uint8_t> sides;
    };
    const case_t cases[] = {
        {"one-sided", "usemtl a\nf 1 2 3 4\nf 2 5 6 3\n", false, {{true, true}, {false, false}}, {SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_BACK}},
        {"one of two", "usemtl a\nf 1 2 3 4\nusemtl b\nf 2 5 6 3\n", false, {{true, true}, {false, true}}, {SIDE_NO_BACK, SIDE_NO_BACK, 0, 0}},
        {"both sides", "usemtl b\nf 1 2 3 4\nf 2 5 6 3\n", false, {{true, true}, {true, true}}, {}},
        {"normals to the back", "usemtl a\nf 1//2 2//2 3//2 4//2\nf 2//2 5//2 6//2 3//2\n", false, {{true, true}, {false, false}},
         {SIDE_NO_FRONT, SIDE_NO_FRONT, SIDE_NO_FRONT, SIDE_NO_FRONT}},
        // the smaller half goes around the other way. mesh_build() turns it around, but it is still seen from where it was
        {"against its neighbour", "usemtl a\nf 1 2 3 4\nf 2 3 5\n", false, {{true, false}, {false, true}}, {SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_FRONT}},
        {"no material", "f 1 2 3 4\nf 2 5 6 3\n", true, {{true, true}, {false, false}}, {SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_BACK, SIDE_NO_BACK}},
    };
    for (const case_t &c : cases) {
        library.default_one_sided = c.default_one_sided;
        // names in the order a, b, whatever the faces use
        const mesh_t mesh = build(positions + "usemtl a\nusemtl b\n" + (c.default_one_sided ? "usemtl\n" : "") + c.faces, &library);
        if (c.default_one_sided && !mesh.triangle_surfaces.empty()) printf("    %s: has materials\n", c.name);
        CHECK(mesh.triangle_sides == c.sides, "%s: other sides than expected", c.name);
        for (const render_settings_t &settings : all_settings()) {
            for (const bool back : {false, true}) {
                camera_t camera;
                camera.yaw = back ? 3.14159265f : 0.0f;
                camera.pitch = 0.0f;
                const picture_t automatic = render(mesh, camera, with(settings, CULLING_AUTO)), off = render(mesh, camera, with(settings, CULLING_OFF));
                // a quarter of the way from the middle to the edges, low enough for the triangle
                const auto shown = [&](const picture_t &p, const int half) {
                    const int x = static_cast<int>(WIDTH) / 2 + (half == (back ? 0 : 1) ? 12 : -12);
                    return p.covered(static_cast<size_t>(static_cast<int>(HEIGHT) * 5 / 8 * static_cast<int>(WIDTH) + x));
                };
                for (int half = 0; half < 2; ++half) {
                    CHECK(shown(automatic, half) == c.shown[back][half], "%s, %s, msaa %d, from the %s: half %d is %s", c.name, shade_mode_name(settings.shade),
                          settings.msaa, back ? "back" : "front", half, shown(automatic, half) ? "there" : "missing");
                    CHECK(shown(off, half), "%s: half %d is missing without culling", c.name, half);
                }
            }
        }
    }
}

/**
 * @brief the mesh as a mirror shows it, with x turned around
 */
mesh_t mirrored(mesh_t mesh) {
    for (vec3f_t &p : mesh.positions) p.x = -p.x;
    for (vec3f_t &n : mesh.normals) n.x = -n.x;
    for (vec3f_t &n : mesh.face_normals) n.x = -n.x;
    for (vec4f_t &t : mesh.tangents) t = {-t.x, t.y, t.z, -t.w};
    for (size_t t = 0; t < mesh.triangle_count(); ++t) std::swap(mesh.indexes[t * 3 + 1], mesh.indexes[t * 3 + 2]);
    return mesh;
}

/**
 * @brief a matrix that mirrors draws what a mirrored mesh does: the same sides, light, normal maps and shadows
 */
void test_mirror() {
    shapes_t shapes;
    shapes.text = "usemtl bumpy\n";
    shapes.ball({-0.6f, 0.1f, 0.0f}, 0.8f);
    shapes.text += "usemtl sheet\n";
    shapes.sheet({0.9f, -0.1f, 0.2f}, 0.6f);
    material_library_t library;
    library.materials.resize(2);
    library.materials[1].one_sided = true;
    library.materials[1].diffuse = {0.9f, 0.4f, 0.2f};
    image_t bumps;
    bumps.width = bumps.height = 32;
    for (uint32_t i = 0; i < 1024; ++i) bumps.pixels.push_back(0xFF000000u | static_cast<uint32_t>(128.0 + 100.0 * std::sin(i % 32 * 0.39269908) * std::sin(i / 32 * 0.19634954)) * 0x010101u);
    library.images = {normal_map_from_heights(bumps, 5.0f)};
    library.image_paths = {"bumps.png"};
    for (material_t &m : library.materials) m.normal_image = 0;
    const mesh_t mesh = build(shapes.text, &library), by_hand = mirrored(mesh);
    CHECK(mesh.normal_mapped() && !mesh.triangle_sides.empty(), "normal maps %d, %zu sides", mesh.normal_mapped(), mesh.triangle_sides.size());

    mat4f_t mirror = mat4f_identity();
    mirror.m[0][0] = -1.0f;
    const mat4f_t identity = mat4f_identity();
    const lighting_t sun = lighting_preset(LIGHTING_SUN);
    renderer_t renderer(2);

    // the shadow map first, then the pictures with it
    shadow_map_t maps[2];
    for (int i = 0; i < 2; ++i) {
        CHECK(shadow_map_aim(&maps[i], sun, 0, camera_t{}, {0.0f, 0.0f, 0.0f}, 1.7f, 300), "aim");
        renderer.render_shadow_map(&maps[i], i == 0 ? &mesh : &by_hand, i == 0 ? &mirror : &identity);
    }
    int apart = 0, drawn = 0;
    for (size_t i = 0; i < maps[0].depth.size(); ++i) {
        const float a = maps[0].depth[i], b = maps[1].depth[i];
        drawn += a < INFINITY;
        apart += !(a == b || std::fabs(a - b) < 1e-4f);
    }
    CHECK(apart == 0 && drawn > 10000, "shadow map: %d of %d texels are different", apart, drawn);

    // the light from all around, looked up at points around the mesh, and around one that is all closed
    shapes_t balls;
    balls.ball({-0.6f, 0.1f, 0.0f}, 0.8f);
    balls.ball({0.7f, -0.2f, 0.3f}, 0.5f);
    const mesh_t closed = build(balls.text), closed_by_hand = mirrored(closed);
    CHECK(closed.closed && !mesh.closed, "closed: %d, %d", closed.closed, mesh.closed);
    render_settings_t soft_settings;
    soft_settings.shade = SHADE_PBR;
    for (const bool all_closed : {false, true}) {
        soft_shadows_t soft[2];
        for (int i = 0; i < 2; ++i) {
            const mesh_t *meshes[] = {&mesh, &by_hand, &closed, &closed_by_hand};
            const placed_mesh_t placed[] = {{meshes[(all_closed ? 2 : 0) + i], i == 0 ? mirror : identity}};
            CHECK(soft_shadows_aim(&soft[i], placed, 1, -INFINITY, soft_settings, SOFT_SHADOWS_MIN_DIRECTIONS, 0), "aim soft shadows");
            renderer.render_soft_shadows(&soft[i]);
        }
        CHECK(soft[0].points.size() == soft[1].points.size() && !soft[0].points.empty(), "%zu and %zu numbers", soft[0].points.size(), soft[1].points.size());
        double sum = 0.0;
        for (size_t i = 0; i < std::min(soft[0].points.size(), soft[1].points.size()); ++i) sum += std::fabs(soft[0].points[i] - soft[1].points[i]);
        sum /= static_cast<double>(std::max<size_t>(soft[0].points.size(), 1));
        CHECK(sum < 1e-4, "closed %d: soft shadows are %g apart on average", all_closed, sum);
    }

    for (render_settings_t settings : all_settings()) {
        settings.lighting = sun;
        for (int view = 0; view < 4; ++view) {
            for (const culling_t culling : {CULLING_AUTO, CULLING_OFF, CULLING_ON}) {
                camera_t camera;
                camera.yaw = 0.4f + static_cast<float>(view) * 1.5f;
                render_settings_t s = with(settings, culling);
                s.shadows = view % 2 == 0 ? &maps[0] : nullptr;
                const picture_t a = render(mesh, camera, s, mirror);
                s.shadows = view % 2 == 0 ? &maps[1] : nullptr;
                const picture_t b = render(by_hand, camera, s);
                const difference_t d(a, b);
                CHECK(d.covered == 0 && a.covered() > 1000 && d.most <= 12 && d.colors < a.covered() / 4,
                      "%s, msaa %d, culling %s, view %d: %d of %d pixels covered in only one, %d different, by up to %d", shade_mode_name(settings.shade),
                      settings.msaa, culling_name(culling), view, d.covered, a.covered(), d.colors, d.most);
            }
        }
    }
}

/**
 * @brief a closed mesh that reaches out of the shadow map towards the light is cut open there, its back throws the shadow
 */
void test_cut_shadow() {
    shapes_t shapes;
    shapes.ball({0.0f, 0.0f, 0.0f}, 1.0f);
    const mesh_t ball = build(shapes.text);
    const lighting_t sun = lighting_preset(LIGHTING_SUN);
    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(1);
    shadow_map_t map;
    // around a point below the middle of the ball, seen from the light
    const vec3f_t to_light = vec3f_normalize(sun.lights[0].direction), center = {-to_light.x * 0.7f, -to_light.y * 0.7f, -to_light.z * 0.7f};
    CHECK(shadow_map_aim(&map, sun, 0, camera_t{}, center, 0.5f, 64), "aim");
    renderer.render_shadow_map(&map, &ball, &identity);
    const int empty = static_cast<int>(std::count(map.depth.begin(), map.depth.end(), INFINITY));
    CHECK(empty == 0, "%d of %zu texels get light through the ball", empty, map.depth.size());
}

void test_names() {
    for (int i = 0; i < CULLING_COUNT; ++i) {
        culling_t culling = CULLING_COUNT;
        CHECK(culling_parse(culling_name(static_cast<culling_t>(i)), &culling) && culling == i, "%s", culling_name(static_cast<culling_t>(i)));
    }
    culling_t culling = CULLING_ON;
    CHECK(!culling_parse("maybe", &culling) && culling == CULLING_ON, "took a name that doesn't exist");
}

} // namespace

/**
 * @brief the sides of triangles, culling and mirror images
 */
void run_culling_tests() {
    test_from_outside();
    test_from_inside();
    test_pieces();
    test_turned_side();
    test_cutouts();
    test_one_sided();
    test_mirror();
    test_cut_shadow();
    test_names();
}
