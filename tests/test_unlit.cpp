/**
 * Tests for unlit surfaces (surface_t::unlit): pixels with exactly the colors of an image, factors, vertex colors, holes and layers
 * against rays computed in double, that no light changes them, and that the lit triangles of the same mesh stay as they are.
 */

#include "../src/render/camera.hpp"
#include "../src/render/environment.hpp"
#include "../src/render/material.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/normal_map.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "../src/render/soft_shadows.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr shade_mode_t SHADES[] = {SHADE_FLAT, SHADE_SMOOTH, SHADE_PBR};
constexpr const char *SHADE_NAMES[] = {"flat", "smooth", "pbr"};
constexpr color_t BACKGROUND = 0xFF203040u;

struct corner_t {
    vec3f_t place;
    vec2f_t uv;     // (0, 0) is the bottom left of the image
    uint32_t color; // ARGB
};

struct face_t {
    std::array<corner_t, 3> corners;
    uint32_t material;
};

/**
 * @brief a mesh of triangles that share no corners
 */
mesh_t make_mesh(const std::vector<face_t> &faces, const material_library_t &library) {
    std::string text, list;
    char line[200];
    int vertices = 0;
    for (const face_t &face : faces) {
        for (const corner_t &c : face.corners) {
            snprintf(line, sizeof(line), "v %.9g %.9g %.9g\nvt %.9g %.9g\n", static_cast<double>(c.place.x), static_cast<double>(c.place.y), static_cast<double>(c.place.z),
                     static_cast<double>(c.uv.x), static_cast<double>(c.uv.y));
            text += line;
        }
        snprintf(line, sizeof(line), "f %d/%d %d/%d %d/%d\n", vertices + 1, vertices + 1, vertices + 2, vertices + 2, vertices + 3, vertices + 3);
        list += line;
        vertices += 3;
    }
    obj_model model{};
    CHECK(load_obj_text((text + list).c_str(), &model) && model.face_count == faces.size(), "unlit: parse failed");
    for (size_t f = 0; f < model.face_count; ++f) {
        model.faces[f].material = faces[f].material;
        for (size_t k = 0; k < 3; ++k) model.vertices[model.faces[f].indexes[k].v].color = faces[f].corners[k].color;
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, &library, 0.0f, &mesh), "unlit: build failed");
    obj_free(&model);
    return mesh;
}

/**
 * @brief a rectangle that faces the camera of facing_camera()
 */
std::vector<face_t> rectangle(const float x0, const float x1, const float y0, const float y1, const float z, const uint32_t material) {
    const corner_t a = {{x0, y0, z}, {0.0f, 0.0f}, 0xFFFFFFFFu}, b = {{x1, y0, z}, {1.0f, 0.0f}, 0xFFFFFFFFu};
    const corner_t c = {{x1, y1, z}, {1.0f, 1.0f}, 0xFFFFFFFFu}, d = {{x0, y1, z}, {0.0f, 1.0f}, 0xFFFFFFFFu};
    return {{{a, b, c}, material}, {{a, c, d}, material}};
}

/**
 * @brief x and y from -1 to 1 fill a square picture at z = 0
 */
camera_t facing_camera() {
    camera_t camera;
    camera.yaw = camera.pitch = 0.0f;
    camera.distance = 1.0f / std::tan(camera.fov_y * 0.5f);
    return camera;
}

/**
 * @brief all the light that something in front of a mesh leaves it: lamps with a shadow map, red light from all around with soft shadows,
 *        what surfaces give each other, a long exposure and glow
 */
struct bright_light_t {
    environment_t red = environment_build([](const vec3f_t d) -> vec3f_t { return {3.0f + d.y, 0.3f, 0.2f}; }, 16);
    shadow_map_t map;
    soft_shadows_t soft;
    render_settings_t settings;

    bright_light_t(const mesh_t &mesh, const mesh_t &in_front, const camera_t &camera) {
        const mat4f_t identity = mat4f_identity();
        renderer_t renderer(2);
        settings.lighting = lighting_preset(LIGHTING_STUDIO);
        settings.environment = &red;
        settings.exposure = 2.5f;
        settings.glow = 0.5f;
        CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 2.0f, 256), "unlit: no shadow map");
        for (const mesh_t *m : {&mesh, &in_front}) renderer.render_shadow_map(&map, m, &identity);
        settings.shadows = &map;
        const placed_mesh_t placed[] = {{&mesh, identity}, {&in_front, identity}};
        CHECK(soft_shadows_aim(&soft, placed, 2, -INFINITY, settings, SOFT_SHADOWS_MIN_DIRECTIONS, 2) && renderer.render_soft_shadows(&soft), "unlit: no soft shadows");
        settings.soft_shadows = &soft;
    }
    bright_light_t(const bright_light_t &) = delete;
    bright_light_t &operator=(const bright_light_t &) = delete;
};

/**
 * @brief a picture of a mesh, and its depth
 */
struct picture_t {
    std::vector<uint32_t> color;
    std::vector<float> depth;
    bool operator==(const picture_t &other) const { return color == other.color && depth == other.depth; }
};

picture_t draw(renderer_t &renderer, const mesh_t &mesh, const camera_t &camera, const render_settings_t &settings, const uint32_t width, const uint32_t height) {
    buffers_t buf(width, height);
    const mat4f_t identity = mat4f_identity();
    renderer.render_mesh(buf.fb, buf.db, &mesh, &identity, &camera, &settings, &BACKGROUND);
    renderer.render_glow(buf.fb, &settings);
    const size_t pixels = static_cast<size_t>(width) * height;
    return {std::vector<uint32_t>(buf.fb->buffer, buf.fb->buffer + pixels), std::vector<float>(buf.db->buffer, buf.db->buffer + pixels)};
}

/**
 * @brief a mesh whose surfaces are all unlit, or all lit
 */
mesh_t with_all(mesh_t mesh, const bool unlit) {
    for (surface_t &s : mesh.surfaces) s.unlit = unlit;
    return mesh;
}

/**
 * @brief an image with every value in every channel fills the picture, 8 x 8 pixels for a texel. its material has all that a
 *        material can have, and it stands in bright light with shadows on it. still every pixel is its texel, to the bit, and none of
 *        the white ones glows. it doesn't matter whether it counts as see-through when nothing can be seen through it
 */
void test_image_as_it_is() {
    constexpr uint32_t TEXELS = 16, SIZE = TEXELS * 8;
    material_library_t library;
    image_t image;
    image.width = image.height = TEXELS;
    for (uint32_t i = 0; i < 256; ++i) image.pixels.push_back(0xFF000000u | i << 16 | (255 - i) << 8 | (i * 7 + 3) % 256);
    library.images = {image, normal_map_from_heights(image, 4.0f)};
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.materials[0].normal_image = 1;
    library.materials[0].surface = {1.0f, 0.2f, {5.0f, 5.0f, 5.0f}, 0, 0, true};
    const camera_t camera = facing_camera();
    mesh_t unlit[2];
    for (mesh_t &mesh : unlit) mesh = make_mesh(rectangle(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 0), library);
    unlit[1].blended_triangles = 2;
    unlit[1].alphas.assign(unlit[1].positions.size(), 1.0f);
    const mesh_t lit = with_all(unlit[0], false), in_front = make_mesh(rectangle(-0.5f, 0.2f, -0.3f, 0.6f, 0.4f, 0), library);
    CHECK(unlit[0].triangle_count() == 2 && unlit[0].has_unlit() && !lit.has_unlit(), "unlit image: not the meshes this needs");
    bright_light_t light(unlit[0], in_front, camera);
    light.settings.filter = FILTER_NEAREST;

    renderer_t one(1), three(3);
    for (size_t shade = 0; shade < std::size(SHADES); ++shade) {
        light.settings.shade = SHADES[shade];
        for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
            light.settings.msaa = msaa;
            const auto wrong = [&](const picture_t &picture) {
                int count = 0;
                for (size_t p = 0; p < picture.color.size(); ++p) count += picture.color[p] != image.pixels[p / SIZE / 8 * TEXELS + p % SIZE / 8];
                return count;
            };
            for (const mesh_t &mesh : unlit) {
                for (renderer_t *renderer : {&one, &three}) {
                    const int count = wrong(draw(*renderer, mesh, camera, light.settings, SIZE, SIZE));
                    CHECK(count == 0, "unlit image, %s, msaa %d%s: %d pixels don't have the color of their texel", SHADE_NAMES[shade], msaa, &mesh == unlit ? "" : ", see-through", count);
                }
            }
            CHECK(wrong(draw(one, lit, camera, light.settings, SIZE, SIZE)) > 15000, "unlit image, %s: light and shadows don't change a lit one", SHADE_NAMES[shade]);
        }
    }
}

// ---- against rays ----

/**
 * @brief what a ray finds on a triangle
 */
struct found_t {
    size_t triangle;
    double depth;
    vec3d_t color; // the numbers of the screen, for SHADE_PBR as light: that is how it gets mixed
    double alpha;
};

/**
 * @brief looks at a mesh of unlit surfaces along rays, in double
 */
struct tracer_t {
    const mesh_t &mesh;
    view_t view;
    shade_mode_t shade = SHADE_SMOOTH;
    texture_filter_t filter = FILTER_NEAREST; // or bilinear

    vec3d_t mixable(const vec3d_t c) const { return shade == SHADE_PBR ? vec3d_t{srgb_decode(c.x), srgb_decode(c.y), srgb_decode(c.z)} : c; }

    /**
     * @brief the color of a texture that repeats, and its alpha
     */
    vec3d_t texel(const texture_t &t, const double u, const double v, double *alpha) const {
        const bool smooth = filter == FILTER_BILINEAR;
        const double x = u * t.width - (smooth ? 0.5 : 0.0), y = v * t.height - (smooth ? 0.5 : 0.0), right = x - std::floor(x), down = y - std::floor(y);
        const auto wrap = [](const double at, const uint32_t size) { return static_cast<size_t>(std::floor(at) - std::floor(std::floor(at) / size) * size); };
        vec3d_t sum = {0.0, 0.0, 0.0};
        *alpha = 0.0;
        for (int i = 0; i < (smooth ? 4 : 1); ++i) {
            const uint32_t c = t.texels[wrap(y + (i >> 1), t.height) * t.width + wrap(x + (i & 1), t.width)];
            const double weight = smooth ? ((i & 1) ? right : 1.0 - right) * ((i >> 1) ? down : 1.0 - down) : 1.0;
            sum = sum + vec3d_t{channel(c, 16) / 255.0, channel(c, 8) / 255.0, channel(c, 0) / 255.0} * weight;
            *alpha += channel(c, 24) / 255.0 * weight;
        }
        return sum;
    }

    /**
     * @brief everything that can be seen at a place in the picture up to something solid, the nearest first
     * @param at_x, at_y in pixels
     */
    std::vector<found_t> at(const double at_x, const double at_y) const {
        const vec3d_t from = view.eye();
        const vec3d_t ray = view.to_world({(at_x / view.width * 2.0 - 1.0) / static_cast<double>(view.projection.m[0][0]), (1.0 - at_y / view.height * 2.0) / static_cast<double>(view.projection.m[1][1]), -1.0});
        std::vector<found_t> found;
        for (size_t t = 0; t < mesh.triangle_count(); ++t) {
            const uint32_t *corners = &mesh.indexes[t * 3];
            const vec3d_t a = to_double(mesh.positions[corners[0]]), first = to_double(mesh.positions[corners[1]]) - a, second = to_double(mesh.positions[corners[2]]) - a;
            const vec3d_t p = cross(ray, second), s = from - a, q = cross(s, first);
            const double det = dot(first, p), v = dot(s, p) / det, w = dot(ray, q) / det, share[3] = {1.0 - v - w, v, w};
            const bool see_through = t >= mesh.solid_triangles();
            found_t f = {t, dot(second, q) / det, {0.0, 0.0, 0.0}, see_through ? 0.0 : 1.0};
            if (!(share[0] >= 0.0 && v >= 0.0 && w >= 0.0 && f.depth > 0.0)) continue;
            double texture_u = 0.0, texture_v = 0.0;
            for (int i = 0; i < 3; ++i) {
                f.color = f.color + to_double(mesh.colors[corners[i]]) * share[i];
                if (see_through) f.alpha += static_cast<double>(mesh.alphas[corners[i]]) * share[i];
                if (mesh.textured()) texture_u += static_cast<double>(mesh.uvs[corners[i]].x) * share[i];
                if (mesh.textured()) texture_v += static_cast<double>(mesh.uvs[corners[i]].y) * share[i];
            }
            if (shade == SHADE_FLAT && !mesh.textured()) f.color = to_double(mesh.face_colors[t]);
            f.color = mixable(f.color);
            if (mesh.textured()) {
                const texture_t &texture = mesh.textures[mesh.triangle_textures[t]];
                double alpha = 1.0;
                f.color = f.color * mixable(texel(texture, texture_u, texture_v, &alpha));
                if (see_through) f.alpha *= alpha;
                else if (alpha < static_cast<double>(texture.alpha_cutoff)) continue; // a hole
            }
            found.push_back(f);
        }
        std::sort(found.begin(), found.end(), [](const found_t &a, const found_t &b) { return a.depth < b.depth; });
        const auto solid = std::find_if(found.begin(), found.end(), [this](const found_t &f) { return f.triangle < mesh.solid_triangles(); });
        if (solid != found.end()) found.erase(solid + 1, found.end());
        return found;
    }

    /**
     * @return whether a pixel shows the same triangles everywhere, also in the narrow holes of slanted ones
     */
    bool away_from_edges(const uint32_t x, const uint32_t y) const {
        const std::vector<found_t> middle = at(x + 0.5, y + 0.5);
        bool same = !middle.empty();
        for (int i = 0; i < 49 && same; ++i) {
            // the corners first
            const int place = i * 6 % 49;
            const std::vector<found_t> there = at(x - 0.1 + place % 7 * 0.2, y - 0.1 + place / 7 * 0.2);
            same = std::equal(middle.begin(), middle.end(), there.begin(), there.end(), [](const found_t &a, const found_t &b) { return a.triangle == b.triangle; });
        }
        return same;
    }

    uint32_t color_at(const double x, const double y) const {
        const std::vector<found_t> found = at(x, y);
        vec3d_t color = mixable({channel(BACKGROUND, 16) / 255.0, channel(BACKGROUND, 8) / 255.0, channel(BACKGROUND, 0) / 255.0});
        for (size_t i = found.size(); i-- > 0;) color = color * (1.0 - found[i].alpha) + found[i].color * found[i].alpha;
        return to_argb(shade == SHADE_PBR ? color : vec3d_t{srgb_decode(color.x), srgb_decode(color.y), srgb_decode(color.z)});
    }
};

/**
 * @brief the ways a mess of triangles can be made
 */
struct mess_t {
    bool textures, colors; // colors: one for every corner, else all of them have the same
};

/**
 * @brief triangles all over the place that cut through each other: solid ones, some with holes, and see-through ones. none of them has a
 *        color as bright as the screen, light like that would be mixed another way when it is behind something
 */
mesh_t make_mess(const mess_t kind, const int triangles, const uint32_t seed) {
    std::mt19937 rng(seed);
    const auto uniform = [&](const float low, const float high) { return std::uniform_real_distribution<float>(low, high)(rng); };
    image_t image, holes;
    image.width = image.height = holes.width = holes.height = 8;
    for (uint32_t i = 0; i < 64; ++i) {
        image.pixels.push_back(static_cast<uint32_t>(rng()));
        holes.pixels.push_back((image.pixels.back() & 0x00FFFFFFu) | (rng() % 3 ? 0xFF000000u : 0u));
    }
    enum material_index_t : uint32_t { PLAIN, IMAGE, HOLES, GLASS, SMOKE, MATERIALS };
    material_library_t library;
    library.images = {image, holes, normal_map_from_heights(image, 4.0f)};
    library.materials.resize(MATERIALS);
    for (material_t &m : library.materials) {
        m.surface.unlit = true;
        if (!kind.colors) m.diffuse = {0.81f, 0.52f, 0.33f};
    }
    library.materials[GLASS].blended = library.materials[SMOKE].blended = true;
    library.materials[GLASS].alpha = 0.4f;
    library.materials[SMOKE].alpha = 0.9f;
    if (kind.textures) {
        library.materials[IMAGE].image = library.materials[SMOKE].image = 0;
        library.materials[HOLES].image = 1;
        library.materials[HOLES].alpha_cutoff = 0.5f;
        library.materials[IMAGE].normal_image = library.materials[GLASS].normal_image = 2;
    }
    const uint32_t one_by_one[] = {PLAIN, GLASS, IMAGE, SMOKE, HOLES, GLASS, SMOKE};
    std::vector<face_t> faces;
    for (int t = 0; t < triangles; ++t) {
        const vec3f_t c = {uniform(-1.0f, 1.0f), uniform(-0.8f, 0.8f), uniform(-1.0f, 1.0f)};
        face_t face = {{}, one_by_one[static_cast<size_t>(t) % std::size(one_by_one)]};
        for (corner_t &corner : face.corners) {
            corner.place = {c.x + uniform(-1.4f, 1.4f), c.y + uniform(-1.4f, 1.4f), c.z + uniform(-0.8f, 0.8f)};
            corner.uv = {uniform(-0.5f, 1.5f), uniform(-0.5f, 1.5f)};
            corner.color = kind.colors ? static_cast<uint32_t>(rng() % 256) << 24 | (rng() % 216) << 16 | (rng() % 216) << 8 | rng() % 216 : 0xFFFFFFFFu;
        }
        faces.push_back(face);
    }
    return make_mesh(faces, library);
}

/**
 * @brief factors, vertex colors, textures, holes and what can be seen through layers: the pixels show what a ray through their
 *        middle finds. those at an edge are left out
 */
void test_against_rays() {
    constexpr uint32_t W = 140, H = 105;
    camera_t camera;
    camera.distance = 3.0f;
    renderer_t renderer(2);
    for (const mess_t kind : {mess_t{false, false}, mess_t{false, true}, mess_t{true, false}, mess_t{true, true}}) {
        const mesh_t mesh = make_mess(kind, 30, 5);
        CHECK(mesh.uniform_color != kind.colors && mesh.textured() == kind.textures && mesh.has_cutouts() == kind.textures && mesh.blended_triangles > 10, "unlit mess: it isn't one");
        const bright_light_t light(mesh, mesh, camera);
        tracer_t tracer = {mesh, view_t(camera, W, H)};
        for (const texture_filter_t filter : {FILTER_NEAREST, FILTER_BILINEAR}) {
            if (filter == FILTER_BILINEAR && !kind.textures) continue;
            tracer.filter = filter;
            std::vector<uint32_t> pixels;
            for (uint32_t p = 0; p < W * H; ++p) {
                if (tracer.away_from_edges(p % W, p / W)) pixels.push_back(p);
            }
            const auto layers = std::count_if(pixels.begin(), pixels.end(), [&](const uint32_t p) { return tracer.at(p % W + 0.5, p / W + 0.5).size() > 1; });
            CHECK(pixels.size() > 4000 && layers > 700, "unlit mess: only %zu pixels away from the edges, %td with layers", pixels.size(), layers);
            for (size_t shade = 0; shade < std::size(SHADES); ++shade) {
                tracer.shade = SHADES[shade];
                for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                    if (msaa == 4 && filter == FILTER_BILINEAR) continue; // its samples guess where a smooth hole begins
                    render_settings_t settings = light.settings;
                    settings.shade = SHADES[shade];
                    settings.filter = filter;
                    settings.msaa = msaa;
                    if (msaa == 4) settings.shadows = nullptr;
                    const picture_t got = draw(renderer, mesh, camera, settings, W, H);
                    int wrong = 0;
                    double sum = 0.0;
                    for (const uint32_t p : pixels) {
                        const double x = p % W + 0.5, y = p / W + 0.5;
                        int off = color_difference(got.color[p], tracer.color_at(x, y));
                        // where two texels meet the renderer can be on the other side, its corners are rounded to 1/16 pixel
                        for (int side = 0; side < 4 && off > 2; ++side) {
                            off = std::min(off, color_difference(got.color[p], tracer.color_at(x + ((side & 1) ? 0.035 : -0.035), y + ((side & 2) ? 0.035 : -0.035))));
                        }
                        wrong += off > 2;
                        sum += off;
                    }
                    // a hole can be narrower than the places away_from_edges() looks at are apart, but there are few pixels like that
                    CHECK(wrong <= 3 && sum < 0.4 * static_cast<double>(pixels.size()), "unlit mess, %s%s%s%s, msaa %d: %d pixels are more than 2 steps of 255 off, all of them %.3f on average",
                          SHADE_NAMES[shade], kind.textures ? ", textures" : "", kind.colors ? ", colors" : "", filter == FILTER_BILINEAR ? ", bilinear" : "", msaa, wrong,
                          sum / static_cast<double>(pixels.size()));
                }
            }
        }
    }
}

// ---- whatever light there is ----

/**
 * @brief with flat and smooth shading an unlit mesh looks like a lit one in light of 1 that comes from everywhere, and nothing else
 *        changes a bit of it: no lamps, shadows, normal maps, and nothing about its surface. with physically based shading the same is
 *        true where only a texture has a color, then no shading makes a difference. with normals for colors it looks like a lit one
 */
void test_any_light() {
    constexpr uint32_t W = 150, H = 110;
    camera_t camera;
    camera.distance = 2.5f;
    renderer_t one(1), three(3);
    int wrong = 0, pictures = 0;
    for (const mess_t kind : {mess_t{false, false}, mess_t{false, true}, mess_t{true, false}, mess_t{true, true}}) {
        mesh_t unlit = make_mess(kind, 60, 6);
        const bright_light_t light(unlit, unlit, camera);
        for (int white = 0; white <= (kind.colors ? 0 : 1); ++white) {
            if (white) {
                std::fill(unlit.colors.begin(), unlit.colors.end(), vec3f_t{1.0f, 1.0f, 1.0f});
                std::fill(unlit.face_colors.begin(), unlit.face_colors.end(), vec3f_t{1.0f, 1.0f, 1.0f});
                unlit.uniform_rgb = {1.0f, 1.0f, 1.0f};
            }
            const mesh_t lit = with_all(unlit, false);
            mesh_t strange = unlit;
            for (surface_t &s : strange.surfaces) s = {0.7f, 0.0f, {1.0f, 2.0f, 3.0f}, 0, 0, true};
            for (int filter = 0; filter < FILTER_COUNT; ++filter) {
                for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                    render_settings_t plain, bright = light.settings;
                    plain.lighting.count = 0;
                    plain.lighting.ambient = {1.0f, 1.0f, 1.0f};
                    plain.normal_maps = false;
                    plain.msaa = bright.msaa = msaa;
                    plain.filter = bright.filter = static_cast<texture_filter_t>(filter);
                    const auto check = [&](const char *what, const mesh_t &mesh, const render_settings_t &settings, const picture_t &expected) {
                        ++pictures;
                        if (!(draw(three, mesh, camera, settings, W, H) == expected) && ++wrong <= 8) {
                            printf("    differs: %s, %s, msaa %d, filter %d%s%s%s\n", what, shade_mode_name(settings.shade), msaa, filter, kind.textures ? ", textures" : "", kind.colors ? ", colors" : "",
                                   white ? ", white" : "");
                        }
                    };
                    picture_t smooth;
                    for (const shade_mode_t shade : SHADES) {
                        plain.shade = bright.shade = shade;
                        // the physically based one isn't as simple as that, there the picture without any light has to do
                        const picture_t expected = draw(one, shade == SHADE_PBR ? unlit : lit, camera, plain, W, H);
                        if (shade == SHADE_SMOOTH) smooth = expected;
                        check("in bright light", unlit, bright, expected);
                        render_settings_t some = bright;
                        some.shadows = nullptr;
                        some.normal_maps = false;
                        check("without shadows and normal maps", unlit, some, expected);
                        check("with another surface", strange, bright, expected);
                    }
                    if (white) {
                        // to light and back: a color between two of the 256 steps can come out as the other one
                        plain.shade = SHADE_SMOOTH;
                        plain.parts = bright.parts = PARTS_SOLID;
                        const picture_t expected = draw(one, lit, camera, plain, W, H), got = draw(three, unlit, camera, bright, W, H);
                        int most = 0, count = 0;
                        for (size_t p = 0; p < got.color.size(); ++p) {
                            most = std::max(most, color_difference(got.color[p], expected.color[p]));
                            count += got.color[p] != expected.color[p];
                        }
                        const bool exact = !kind.textures || filter == FILTER_NEAREST;
                        CHECK(got.depth == expected.depth && most <= (exact ? 0 : 1) && count < static_cast<int>(W * H / 16), "unlit, only a texture has a color, filter %d, msaa %d: up to %d steps between pbr and smooth, %d pixels",
                              filter, msaa, most, count);
                    }
                    plain.shade = bright.shade = SHADE_NORMALS;
                    check("normals", unlit, bright, draw(one, lit, camera, plain, W, H));
                }
            }
        }
    }
    CHECK(wrong == 0, "unlit: %d of %d pictures aren't what they should be", wrong, pictures);
}

/**
 * @brief unlit and lit triangles in one mesh: every pixel is the same to the bit as in the picture of a mesh whose surfaces are all like the
 *        one that can be seen there
 */
void test_beside_lit() {
    constexpr uint32_t W = 150, H = 110;
    camera_t camera;
    camera.distance = 2.5f;
    renderer_t one(1), three(3);
    for (const mess_t kind : {mess_t{false, false}, mess_t{false, true}, mess_t{true, false}, mess_t{true, true}}) {
        mesh_t some = make_mess(kind, 60, 7);
        // the see-through ones would show both kinds in a pixel
        some.blended_triangles = 0;
        some.alphas.clear();
        some.surfaces = {{0.6f, 0.3f, {0.1f, 0.0f, 0.2f}, -1, -1, true}, {0.0f, 0.5f, {0.0f, 0.0f, 0.0f}, -1, -1, false}, {1.0f, 0.4f, {0.0f, 0.0f, 0.0f}, -1, -1, true}};
        some.triangle_surfaces.clear();
        for (size_t t = 0; t < some.triangle_count(); ++t) some.triangle_surfaces.push_back(static_cast<uint32_t>(t * 7 % 5 % 3));
        const mesh_t unlit = with_all(some, true), lit = with_all(some, false);
        // white where a triangle is unlit, black where one is lit, and gray at the edges between them
        mesh_t mask = unlit;
        mask.uniform_color = false;
        for (texture_t &t : mask.textures) {
            for (uint32_t &texel : t.texels) texel |= 0x00FFFFFFu;
        }
        for (size_t t = 0; t < mask.triangle_count(); ++t) {
            const float v = some.surfaces[some.triangle_surfaces[t]].unlit ? 1.0f : 0.0f;
            mask.face_colors[t] = {v, v, v};
            for (size_t k = 0; k < 3; ++k) mask.colors[mask.indexes[t * 3 + k]] = {v, v, v};
        }
        const bright_light_t light(some, some, camera);
        for (size_t shade = 0; shade < std::size(SHADES); ++shade) {
            for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                for (const bool shadows : {false, true}) {
                    render_settings_t settings = light.settings;
                    settings.glow = 0.0f;
                    settings.shade = SHADES[shade];
                    settings.msaa = msaa;
                    if (!shadows) settings.shadows = nullptr;
                    const picture_t got = draw(three, some, camera, settings, W, H), as_unlit = draw(one, unlit, camera, settings, W, H), as_lit = draw(one, lit, camera, settings, W, H);
                    const picture_t which = draw(one, mask, camera, settings, W, H);
                    int wrong = 0, count[2] = {}, different = 0;
                    for (size_t p = 0; p < got.color.size(); ++p) {
                        const bool is_unlit = which.color[p] == 0xFFFFFFFFu;
                        if (which.depth[p] == INFINITY || (!is_unlit && which.color[p] != 0xFF000000u)) continue;
                        ++count[is_unlit];
                        wrong += got.color[p] != (is_unlit ? as_unlit : as_lit).color[p];
                        different += as_unlit.color[p] != as_lit.color[p];
                    }
                    CHECK(wrong == 0 && got.depth == as_lit.depth, "unlit beside lit, %s%s%s, msaa %d%s: %d pixels have another color", SHADE_NAMES[shade], kind.textures ? ", textures" : "",
                          kind.colors ? ", colors" : "", msaa, shadows ? ", shadows" : "", wrong);
                    CHECK(count[0] > 1000 && count[1] > 1000 && different > 2000, "unlit beside lit: only %d lit pixels, %d unlit ones, %d differ", count[0], count[1], different);
                }
            }
        }
    }
}

/**
 * @brief lamps as bright as a pixel can say, solid and see-through ones, shine beside something unlit as they do beside something lit
 */
void test_lamp_beside_unlit() {
    constexpr uint32_t SIZE = 64;
    const camera_t camera = facing_camera();
    renderer_t renderer(1);
    std::vector<face_t> faces = rectangle(-1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0);
    for (const face_t &face : rectangle(0.0f, 1.0f, -1.0f, 1.0f, 0.0f, 1)) faces.push_back(face);
    for (const bool see_through : {false, true}) {
        material_library_t library;
        library.materials.resize(2);
        for (material_t &m : library.materials) {
            m.blended = see_through;
            m.alpha = see_through ? 0.5f : 1.0f;
        }
        library.materials[0].surface.unlit = true;
        library.materials[1].surface.emissive = {1000.0f, 1000.0f, 1000.0f};
        const mesh_t some = make_mesh(faces, library), lit = with_all(some, false);
        CHECK(some.blended_triangles == (see_through ? 4u : 0u), "unlit beside a lamp: %zu see-through triangles", some.blended_triangles);
        render_settings_t settings;
        settings.shade = SHADE_PBR;
        settings.glow = 0.5f; // so the pixels say how bright they are, before render_glow() has seen them
        const mat4f_t identity = mat4f_identity();
        buffers_t got(SIZE, SIZE), expected(SIZE, SIZE);
        renderer.render_mesh(got.fb, got.db, &some, &identity, &camera, &settings, &BACKGROUND);
        renderer.render_mesh(expected.fb, expected.db, &lit, &identity, &camera, &settings, &BACKGROUND);
        int most = 0;
        uint32_t darkest = 0;
        for (uint32_t p = 0; p < SIZE * SIZE; ++p) {
            if (p % SIZE < SIZE / 2) continue;
            const uint32_t a = got.fb->buffer[p], b = expected.fb->buffer[p];
            for (int shift = 0; shift < 32; shift += 8) most = std::max(most, std::abs(static_cast<int>(a >> shift & 0xFF) - static_cast<int>(b >> shift & 0xFF)));
            darkest = std::max(darkest, b >> 24);
        }
        // only a layer has to be a bit darker, the brightest one looks unlit
        CHECK(most <= (see_through ? 1 : 0) && darkest <= (see_through ? 80u : 0u), "unlit beside a %s lamp: it is up to %d steps off, and the darkest pixel has an alpha byte of %u",
              see_through ? "see-through" : "solid", most, darkest);
    }
}

/**
 * @brief an unlit surface casts the same shadow as a lit one
 */
void test_shadow() {
    camera_t camera;
    const mesh_t unlit = make_mess({true, true}, 40, 8), lit = with_all(unlit, false);
    const mat4f_t identity = mat4f_identity();
    renderer_t renderer(2);
    shadow_map_t maps[2];
    for (shadow_map_t &map : maps) {
        CHECK(shadow_map_aim(&map, lighting_preset(LIGHTING_STUDIO), 0, camera, {0.0f, 0.0f, 0.0f}, 2.0f, 128), "unlit shadow: no map");
        renderer.render_shadow_map(&map, &map == maps ? &unlit : &lit, &identity);
    }
    const auto covered = std::count_if(maps[0].depth.begin(), maps[0].depth.end(), [](const float d) { return d != INFINITY; });
    CHECK(maps[0].depth == maps[1].depth && covered > 1000, "unlit shadow: another one than that of a lit mesh, or none, %td texels", covered);
}

} // namespace

void run_unlit_tests() {
    test_image_as_it_is();
    test_against_rays();
    test_any_light();
    test_beside_lit();
    test_lamp_beside_unlit();
    test_shadow();
}
