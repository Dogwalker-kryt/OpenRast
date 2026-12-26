/**
 * Tests for the lights: the 8 lane terms against the scalar ones, colored lights, world and view space lights
 * and lights that can't be used.
 */

#include "../src/render/camera.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shading.hpp"
#include "test_common.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

/**
 * @brief a uv sphere with radius 1, smooth normals, texture coordinates when textured
 */
mesh_t make_sphere(const bool textured) {
    constexpr int RINGS = 24;
    constexpr int SEGMENTS = 48;
    std::string text;
    char line[256];
    for (int r = 0; r <= RINGS; ++r) {
        const float theta = 3.14159265f * static_cast<float>(r) / RINGS;
        for (int s = 0; s <= SEGMENTS; ++s) {
            const float phi = 6.2831853f * static_cast<float>(s) / SEGMENTS;
            const float x = std::sin(theta) * std::cos(phi);
            const float y = std::cos(theta);
            const float z = std::sin(theta) * std::sin(phi);
            snprintf(line, sizeof(line), "v %f %f %f\nvn %f %f %f\nvt %f %f\n", x, y, z, x, y, z,
                     static_cast<float>(s) / SEGMENTS * 3.0f, static_cast<float>(r) / RINGS * 2.0f);
            text += line;
        }
    }
    if (textured) text += "usemtl white\n";
    for (int r = 0; r < RINGS; ++r) {
        for (int s = 0; s < SEGMENTS; ++s) {
            const int a = r * (SEGMENTS + 1) + s + 1;
            const int b = a + SEGMENTS + 1;
            snprintf(line, sizeof(line), "f %d/%d/%d %d/%d/%d %d/%d/%d %d/%d/%d\n", a, a, a, a + 1, a + 1, a + 1, b + 1, b + 1, b + 1, b, b, b);
            text += line;
        }
    }

    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "sphere: parse failed");
    material_library_t library;
    if (textured) {
        // a white texture, so the textured shaders have to give the same light as the plain ones
        library.materials.resize(model.material_name_count);
        library.materials[0].image = 0;
        image_t white;
        white.width = 4;
        white.height = 4;
        white.pixels.assign(16, 0xFFFFFFFFu);
        library.images.push_back(white);
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, textured ? &library : nullptr, MESH_DEFAULT_CREASE_ANGLE, &mesh), "sphere: build failed");
    obj_free(&model);
    return mesh;
}

constexpr uint32_t W = 160;
constexpr uint32_t H = 120;
constexpr color_t BACKGROUND = 0xFF000000u;

std::vector<uint32_t> render(renderer_t &renderer, const mesh_t &mesh, const camera_t &camera, const render_settings_t &settings) {
    buffers_t buf(W, H);
    const mat4f_t model = mat4f_identity();
    renderer.render_mesh(buf.fb, buf.db, &mesh, &model, &camera, &settings, &BACKGROUND);
    return std::vector<uint32_t>(buf.fb->buffer, buf.fb->buffer + static_cast<size_t>(W) * H);
}

camera_t test_camera() {
    camera_t camera;
    camera.distance = 3.2f;
    camera.yaw = 0.7f;
    camera.pitch = 0.4f;
    return camera;
}

int channel(const uint32_t color, const int shift) {
    return static_cast<int>(color >> shift & 0xFF);
}

lighting_t random_lighting(std::mt19937 &rng, const int count) {
    std::uniform_real_distribution<float> dir(-1.0f, 1.0f);
    std::uniform_real_distribution<float> strength(0.0f, 0.6f);
    lighting_t lighting;
    lighting.ambient = {strength(rng) * 0.3f, strength(rng) * 0.3f, strength(rng) * 0.3f};
    lighting.count = count;
    for (int i = 0; i < count; ++i) {
        directional_light_t &l = lighting.lights[i];
        l.direction = {dir(rng), dir(rng), dir(rng)};
        l.diffuse = {strength(rng), strength(rng), strength(rng)};
        l.specular = {strength(rng), strength(rng), strength(rng)};
        l.follow_camera = i % 2 == 0;
    }
    return lighting;
}

/**
 * @brief every preset is found by its name and has lights, only none has none: flat and smooth shading are black then,
 *        pbr shading still has the environment
 */
void test_presets() {
    for (int i = 0; i < LIGHTING_PRESET_COUNT; ++i) {
        const auto preset = static_cast<lighting_preset_t>(i);
        const char *name = lighting_preset_name(preset);
        lighting_preset_t parsed = LIGHTING_PRESET_COUNT;
        CHECK(lighting_preset_parse(name, &parsed) && parsed == preset, "preset %d: not found by its name %s", i, name);
        const lighting_t lighting = lighting_preset(preset);
        CHECK((lighting.count > 0) == (preset != LIGHTING_NONE), "preset %s: %d lights", name, lighting.count);
        for (int l = 0; l < lighting.count; ++l) {
            const directional_light_t &light = lighting.lights[l];
            CHECK(vec3f_length(light.direction) > 0.0f && light.diffuse.x + light.diffuse.y + light.diffuse.z > 0.0f,
                  "preset %s: light %d does nothing", name, l);
        }
    }
    for (const char *name : {"", "su", "sunny", "Sun", "?"}) {
        lighting_preset_t kept = LIGHTING_SUN;
        CHECK(!lighting_preset_parse(name, &kept) && kept == LIGHTING_SUN, "preset \"%s\" isn't one", name);
    }

    renderer_t renderer(1);
    const mesh_t mesh = make_sphere(false);
    render_settings_t settings;
    settings.lighting = lighting_preset(LIGHTING_NONE);
    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH, SHADE_PBR}) {
        settings.shade = shade;
        const std::vector<uint32_t> pixels = render(renderer, mesh, test_camera(), settings);
        const auto lit = std::count_if(pixels.begin(), pixels.end(), [](const uint32_t p) { return (p & 0xFFFFFFu) != 0; });
        CHECK((lit > 0) == (shade == SHADE_PBR), "no lights, %s: %d pixels aren't black", shade_mode_name(shade), static_cast<int>(lit));
    }
}

/**
 * @brief light8_t::terms() for normals of any length against light_terms_scalar() for the unit normal
 */
void test_light_terms() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dir(-1.0f, 1.0f);
    std::uniform_real_distribution<float> length(0.4f, 1.6f);
    const camera_t camera = test_camera();
    const mat4f_t rotation = camera_rotation(&camera);

    int worst_lanes = 0;
    float worst = 0.0f;
    for (int config = 0; config < 40; ++config) {
        lighting_t lighting;
        if (config == 1) lighting = lighting_preset(LIGHTING_SUN);
        if (config == 2) lighting = lighting_preset(LIGHTING_STUDIO);
        if (config == 3) lighting.ambient = {0.05f, 0.2f, 0.4f}; // one white light, but colored ambient light
        if (config == 4) lighting.lights[0].specular = {0.4f, 0.3f, 0.2f};
        if (config >= 5) lighting = random_lighting(rng, 1 + config % MAX_LIGHTS);
        const frame_lights_t lights = lights_in_view(lighting, rotation);
        const light8_t light8(lights);

        for (int round = 0; round < 50; ++round) {
            alignas(32) float nx[8], ny[8], nz[8];
            vec3f_t unit[8];
            for (int lane = 0; lane < 8; ++lane) {
                vec3f_t n = {dir(rng), dir(rng), dir(rng)};
                if (n.x * n.x + n.y * n.y + n.z * n.z < 0.01f) n = {0.0f, 0.0f, 1.0f};
                unit[lane] = vec3f_normalize(n);
                const float l = length(rng);
                nx[lane] = unit[lane].x * l;
                ny[lane] = unit[lane].y * l;
                nz[lane] = unit[lane].z * l;
            }
            __m256 lit[3], shine[3];
            light8.terms(_mm256_load_ps(nx), _mm256_load_ps(ny), _mm256_load_ps(nz), lit, shine);
            alignas(32) float out[6][8];
            for (int c = 0; c < 3; ++c) {
                _mm256_store_ps(out[c], lit[c]);
                _mm256_store_ps(out[3 + c], shine[c]);
            }
            for (int lane = 0; lane < 8; ++lane) {
                vec3f_t expected_lit, expected_shine;
                light_terms_scalar(lights, unit[lane], &expected_lit, &expected_shine);
                const float e[6] = {expected_lit.x, expected_lit.y, expected_lit.z, expected_shine.x, expected_shine.y, expected_shine.z};
                bool bad = false;
                for (int c = 0; c < 6; ++c) {
                    // rsqrt is good to 12 bits, x^32 turns that into about 1 % of the highlight
                    const float error = std::fabs(out[c][lane] - e[c]);
                    const float allowed = c < 3 ? 2e-3f : 2e-3f + 0.03f * e[c];
                    worst = std::max(worst, error);
                    bad = bad || !(error <= allowed);
                }
                worst_lanes += bad;
            }
        }
    }
    CHECK(worst_lanes == 0, "light terms: %d lanes differ from the scalar terms, worst %g", worst_lanes, worst);
}

/**
 * @brief a red diffuse and a blue specular light on a white sphere: green has to stay 0 in every shade mode
 */
void test_light_channels() {
    lighting_t lighting;
    lighting.ambient = {0.0f, 0.0f, 0.0f};
    lighting.count = 2;
    lighting.lights[0].diffuse = {1.0f, 0.0f, 0.0f};
    lighting.lights[0].specular = {0.0f, 0.0f, 0.0f};
    lighting.lights[1].direction = {-0.3f, 0.2f, 1.0f};
    lighting.lights[1].diffuse = {0.0f, 0.0f, 0.0f};
    lighting.lights[1].specular = {0.0f, 0.0f, 1.0f};

    renderer_t renderer(2);
    const camera_t camera = test_camera();
    for (const bool textured : {false, true}) {
        const mesh_t mesh = make_sphere(textured);
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
            render_settings_t settings;
            settings.shade = shade;
            settings.lighting = lighting;
            const std::vector<uint32_t> image = render(renderer, mesh, camera, settings);
            int green = 0, red = 0, blue = 0;
            for (const uint32_t c : image) {
                green += channel(c, 8) != 0;
                red += channel(c, 16) > 100;
                blue += channel(c, 0) > 100;
            }
            CHECK(green == 0 && red > 1000 && blue > 20, "light channels, %s%s: %d green pixels, %d red, %d blue",
                  textured ? "textured " : "", shade_mode_name(shade), green, red, blue);
        }
    }
}

/**
 * @brief a light in world space has to look like a light that follows the camera from the same direction in view space
 */
void test_light_spaces() {
    renderer_t renderer(1);
    const camera_t camera = test_camera();
    const mat4f_t rotation = camera_rotation(&camera);
    const vec3f_t world = {0.6f, 0.9f, -0.4f};
    const vec3f_t view = {rotation.m[0][0] * world.x + rotation.m[0][1] * world.y + rotation.m[0][2] * world.z,
                          rotation.m[1][0] * world.x + rotation.m[1][1] * world.y + rotation.m[1][2] * world.z,
                          rotation.m[2][0] * world.x + rotation.m[2][1] * world.y + rotation.m[2][2] * world.z};

    const mesh_t mesh = make_sphere(false);
    for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
        render_settings_t in_world;
        in_world.shade = shade;
        in_world.lighting.lights[0].direction = world;
        in_world.lighting.lights[0].follow_camera = false;
        render_settings_t in_view = in_world;
        in_view.lighting.lights[0].direction = view;
        in_view.lighting.lights[0].follow_camera = true;
        render_settings_t plain;
        plain.shade = shade;

        const std::vector<uint32_t> a = render(renderer, mesh, camera, in_world);
        const std::vector<uint32_t> b = render(renderer, mesh, camera, in_view);
        const std::vector<uint32_t> c = render(renderer, mesh, camera, plain);
        int worst = 0, differ_from_default = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            for (int shift = 0; shift < 24; shift += 8) worst = std::max(worst, std::abs(channel(a[i], shift) - channel(b[i], shift)));
            differ_from_default += a[i] != c[i];
        }
        CHECK(worst <= 1 && differ_from_default > 1000, "light spaces, %s: world and view space light differ by %d, %d pixels differ from the default light",
              shade_mode_name(shade), worst, differ_from_default);
    }
}

/**
 * @brief lights without a usable direction are left out, a light that adds nothing changes nothing, count gets clamped
 */
void test_unusable_lights() {
    renderer_t renderer(3);
    const camera_t camera = test_camera();
    for (const bool textured : {false, true}) {
        const mesh_t mesh = make_sphere(textured);
        for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
            render_settings_t plain;
            plain.shade = shade;
            const std::vector<uint32_t> expected = render(renderer, mesh, camera, plain);

            // the default light twice, the second without any light: takes the general path, must give the same bits
            render_settings_t dark_second = plain;
            dark_second.lighting.count = 2;
            dark_second.lighting.lights[1].direction = {-1.0f, 0.2f, 0.3f};
            dark_second.lighting.lights[1].diffuse = {0.0f, 0.0f, 0.0f};
            dark_second.lighting.lights[1].specular = {0.0f, 0.0f, 0.0f};
            CHECK(render(renderer, mesh, camera, dark_second) == expected, "unusable lights, %s: a light of strength 0 changed the image", shade_mode_name(shade));

            render_settings_t broken = plain;
            broken.lighting.count = 4;
            broken.lighting.lights[0] = directional_light_t{};
            broken.lighting.lights[0].direction = {0.0f, 0.0f, 0.0f};
            broken.lighting.lights[1].direction = {NAN, 1.0f, 0.0f};
            broken.lighting.lights[2] = directional_light_t{}; // the default one, the only one that's used
            broken.lighting.lights[3].direction = {INFINITY, 0.0f, 0.0f};
            CHECK(render(renderer, mesh, camera, broken) == expected, "unusable lights, %s: a light without direction wasn't left out", shade_mode_name(shade));

            render_settings_t too_many = plain;
            too_many.lighting.count = 1000;
            for (directional_light_t &l : too_many.lighting.lights) l.diffuse = l.specular = {0.0f, 0.0f, 0.0f};
            too_many.lighting.lights[0] = directional_light_t{};
            CHECK(render(renderer, mesh, camera, too_many) == expected, "unusable lights, %s: count past MAX_LIGHTS", shade_mode_name(shade));

            // no lights: only the ambient part of the white surface
            render_settings_t none = plain;
            none.lighting.count = -3;
            none.lighting.ambient = {0.2f, 0.4f, 0.6f};
            const color_t ambient_only = rgb_to_color({0.2f, 0.4f, 0.6f});
            int wrong = 0, drawn = 0;
            for (const uint32_t c : render(renderer, mesh, camera, none)) {
                if (c == BACKGROUND) continue;
                ++drawn;
                wrong += c != ambient_only;
            }
            CHECK(drawn > 1000 && wrong == 0, "unusable lights, %s: %d of %d pixels aren't only ambient light without lights", shade_mode_name(shade), wrong, drawn);
        }
    }
}

/**
 * @brief a mesh from obj text, every face white. textured: material white is a white texture
 */
mesh_t mesh_from_text(const std::string &text, const bool textured = false) {
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "shadows: parse failed");
    material_library_t library;
    if (textured) {
        library.materials.resize(model.material_name_count);
        library.materials[0].image = 0;
        image_t white;
        white.width = 2;
        white.height = 2;
        white.pixels.assign(4, 0xFFFFFFFFu);
        library.images.push_back(white);
    }
    mesh_t mesh;
    CHECK(mesh_build(&model, textured ? &library : nullptr, MESH_DEFAULT_CREASE_ANGLE, &mesh), "shadows: build failed");
    obj_free(&model);
    return mesh;
}

/**
 * @brief a square in the plane through center with normal n, side 2 * half
 */
mesh_t make_square(const vec3f_t center, const vec3f_t n, const float half, const bool textured = false) {
    const vec3f_t up = std::fabs(n.y) < 0.9f ? vec3f_t{0.0f, 1.0f, 0.0f} : vec3f_t{1.0f, 0.0f, 0.0f};
    const vec3f_t a = vec3f_normalize({up.y * n.z - up.z * n.y, up.z * n.x - up.x * n.z, up.x * n.y - up.y * n.x});
    const vec3f_t b = {n.y * a.z - n.z * a.y, n.z * a.x - n.x * a.z, n.x * a.y - n.y * a.x};
    std::string text;
    char line[160];
    const float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (const auto &c : corners) {
        snprintf(line, sizeof(line), "v %f %f %f\n", center.x + (a.x * c[0] + b.x * c[1]) * half, center.y + (a.y * c[0] + b.y * c[1]) * half,
                 center.z + (a.z * c[0] + b.z * c[1]) * half);
        text += line;
    }
    snprintf(line, sizeof(line), "vn %f %f %f\n", n.x, n.y, n.z);
    text += line;
    text += textured ? "vt 0 0\nvt 3 0\nvt 3 3\nvt 0 3\nusemtl white\nf 1/1/1 2/2/1 3/3/1 4/4/1\n" : "f 1//1 2//1 3//1 4//1\n";
    return mesh_from_text(text, textured);
}

/**
 * @brief the sun straight from above, no highlight: lit white is 255, in shadow 51
 */
lighting_t overhead_sun() {
    lighting_t lighting;
    lighting.ambient = {0.2f, 0.2f, 0.2f};
    lighting.lights[0].direction = {0.0f, 1.0f, 0.0f};
    lighting.lights[0].diffuse = {0.8f, 0.8f, 0.8f};
    lighting.lights[0].specular = {0.0f, 0.0f, 0.0f};
    lighting.lights[0].follow_camera = false;
    return lighting;
}

camera_t overhead_camera() {
    camera_t camera;
    camera.distance = 4.0f;
    camera.yaw = 0.3f;
    camera.pitch = 1.1f;
    camera.target = {0.0f, 0.0f, 0.0f};
    return camera;
}

/**
 * @brief where the ray through the center of pixel (x, y) hits the plane y = 0
 */
vec3f_t floor_point(const camera_t &camera, const uint32_t x, const uint32_t y) {
    const mat4f_t r = camera_rotation(&camera);
    const float tan_half = std::tan(camera.fov_y * 0.5f);
    const float aspect = static_cast<float>(W) / static_cast<float>(H);
    const vec3f_t view = {((static_cast<float>(x) + 0.5f) / W * 2.0f - 1.0f) * tan_half * aspect,
                          (1.0f - (static_cast<float>(y) + 0.5f) / H * 2.0f) * tan_half, -1.0f};
    // view space -> world space with the transpose of the rotation, the camera sits distance back from target
    const auto to_world = [&](const vec3f_t v) {
        return vec3f_t{r.m[0][0] * v.x + r.m[1][0] * v.y + r.m[2][0] * v.z, r.m[0][1] * v.x + r.m[1][1] * v.y + r.m[2][1] * v.z,
                       r.m[0][2] * v.x + r.m[1][2] * v.y + r.m[2][2] * v.z};
    };
    const vec3f_t dir = to_world(view);
    const vec3f_t back = to_world({0.0f, 0.0f, camera.distance});
    const vec3f_t eye = {camera.target.x + back.x, camera.target.y + back.y, camera.target.z + back.z};
    const float t = -eye.y / dir.y;
    return {eye.x + dir.x * t, 0.0f, eye.z + dir.z * t};
}

/**
 * @brief a square floating over a floor, the sun right above: under the square the floor has to look exactly like
 *        without the sun, everywhere else exactly like without shadows. every shade mode, textured or not, the sun
 *        alone or as the second light, one or several threads, msaa
 */
void test_shadow_under_square() {
    constexpr float HALF = 0.5f;
    const mesh_t square = make_square({0.0f, 0.6f, 0.0f}, {0.0f, 1.0f, 0.0f}, HALF);
    const mat4f_t identity = mat4f_identity();
    const camera_t camera = overhead_camera();

    // the sun alone, or a dim side light first and the sun second
    lighting_t two = overhead_sun();
    two.count = 2;
    two.lights[1] = two.lights[0];
    two.lights[0].direction = {1.0f, 0.4f, 0.2f};
    two.lights[0].diffuse = {0.15f, 0.1f, 0.05f};
    two.lights[0].specular = {0.0f, 0.0f, 0.0f};
    const lighting_t lightings[2] = {overhead_sun(), two};

    for (const bool textured : {false, true}) {
        const mesh_t floor = make_square({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 5.0f, textured);
        for (const unsigned threads : {1u, 3u}) {
            renderer_t renderer(threads);
            for (int l = 0; l < 2; ++l) {
                const int sun = l; // index of the sun in lightings[l]
                render_settings_t settings;
                settings.lighting = lightings[l];
                lighting_t no_sun = lightings[l];
                no_sun.lights[sun].diffuse = no_sun.lights[sun].specular = {0.0f, 0.0f, 0.0f};

                shadow_map_t map;
                CHECK(shadow_map_aim(&map, settings.lighting, sun, camera, {0.0f, 0.6f, 0.0f}, 0.8f, 512), "shadow square: aim failed");
                renderer.render_shadow_map(&map, &square, &identity);
                renderer.render_shadow_map(&map, &floor, &identity); // the floor casts too, it mustn't shadow itself
                // texels for the soft border and the snapping of the corners to 1/16 texel
                const float margin = 2.5f * map.texel;

                for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
                    for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                        settings.shade = shade;
                        settings.msaa = msaa;
                        settings.shadows = nullptr;
                        settings.lighting = lightings[l];
                        const std::vector<uint32_t> plain = render(renderer, floor, camera, settings);
                        settings.lighting = no_sun;
                        const std::vector<uint32_t> dark = render(renderer, floor, camera, settings);
                        settings.lighting = lightings[l];
                        settings.shadows = &map;
                        const std::vector<uint32_t> shadowed = render(renderer, floor, camera, settings);

                        // flat splits the light into two sums, that can round differently by one
                        const int allowed = shade == SHADE_FLAT ? 1 : 0;
                        const auto differ = [&](const uint32_t a, const uint32_t b) {
                            int worst = 0;
                            for (int shift = 0; shift < 24; shift += 8) worst = std::max(worst, std::abs(channel(a, shift) - channel(b, shift)));
                            return worst > allowed;
                        };
                        int under = 0, around = 0, wrong_under = 0, wrong_around = 0;
                        for (uint32_t y = 0; y < H; ++y) {
                            for (uint32_t x = 0; x < W; ++x) {
                                const size_t i = static_cast<size_t>(y) * W + x;
                                if (plain[i] == BACKGROUND) continue;
                                const vec3f_t p = floor_point(camera, x, y);
                                const float out = std::max(std::fabs(p.x), std::fabs(p.z));
                                if (out < HALF - margin) {
                                    ++under;
                                    wrong_under += differ(shadowed[i], dark[i]);
                                } else if (out > HALF + margin) {
                                    ++around;
                                    wrong_around += differ(shadowed[i], plain[i]);
                                }
                            }
                        }
                        CHECK(under > 300 && around > 3000 && wrong_under == 0 && wrong_around == 0,
                              "shadow square, %s%s, %d lights, %u threads, msaa %d: %d of %d pixels under the square not in shadow, %d of %d around it changed",
                              textured ? "textured " : "", shade_mode_name(shade), l + 1, threads, msaa, wrong_under, under, wrong_around, around);
                    }
                }
            }
        }
    }
}

/**
 * @brief shadow8_t::lit_unprepared() on a map made by hand: which texels the circle around a place covers and how much of them, the
 *        bias, the border
 */
void test_shadow_lookup() {
    constexpr int SIZE = 8;
    std::vector<float> depth(SIZE * SIZE, INFINITY);
    depth[4 * SIZE + 3] = -0.5f; // texel (3, 4), its middle is at (3.5, 4.5)
    shadow8_t shadow;
    shadow.depth = depth.data();
    shadow.size = SIZE;
    shadow.bias = 0.01f;
    shadow.right = {1.0f, 0.0f, 0.0f};
    shadow.up = {0.0f, 1.0f, 0.0f};
    shadow.towards = {0.0f, 0.0f, 1.0f};
    const auto look_up = [&shadow](const float u, const float v, const float z, float *out) {
        _mm256_store_ps(out, shadow.lit_unprepared(_mm256_set1_ps(u), _mm256_set1_ps(v), _mm256_set1_ps(z), {0.0f, 0.0f, 1.0f}));
    };

    // a circle with a radius of 1.5 covers 5 / 4 - d^2 / 3 of a texel whose middle is d away, but not less than nothing and not
    // more than all of it. around the middle of a texel that is 1 + 4 * 11 / 12 + 4 * 7 / 12 = 7 texels, and just as many halfway
    // between two. around the corner of 4 texels it is 4 + 8 * 5 / 12 = 22 / 3
    struct probe_t {
        float u, v, z, expected;
    };
    const probe_t probes[] = {
        {3.5f, 4.5f, 0.0f, 1.0f - 1.0f / 7.0f},     // on the middle of the texel in the way
        {4.5f, 4.5f, 0.0f, 1.0f - 11.0f / 84.0f},   // on its neighbours to the right
        {3.5f, 3.5f, 0.0f, 1.0f - 11.0f / 84.0f},   // above it
        {2.5f, 5.5f, 0.0f, 1.0f - 7.0f / 84.0f},    // and at one of its corners
        {5.5f, 4.5f, 0.0f, 1.0f},                   // the one after the next is too far away
        {4.0f, 4.5f, 0.0f, 1.0f - 1.0f / 7.0f},     // halfway to the neighbour
        {5.0f, 4.5f, 0.0f, 1.0f - 1.0f / 14.0f},    // and one further
        {4.0f, 5.0f, 0.0f, 1.0f - 3.0f / 22.0f},    // the corner of 4 texels, one in the way
        {5.0f, 5.0f, 0.0f, 1.0f - 5.0f / 88.0f},    // the corner next to that
        {3.5f, 4.5f, -0.495f, 1.0f},                // behind the stored depth by less than the bias
        {3.5f, 4.5f, -0.48f, 1.0f - 1.0f / 7.0f},   // by more
        {-3.0f, 4.5f, 0.0f, 1.0f},                  // outside of the map
        {1e20f, 4.5f, 0.0f, 1.0f},
        {3.5f, -1e20f, 0.0f, 1.0f},
        {NAN, 4.5f, 0.0f, 0.0f},                    // nan is in shadow
        {3.5f, NAN, 0.0f, 0.0f},
        {3.5f, 4.5f, NAN, 0.0f},
    };
    int wrong = 0;
    for (const probe_t &p : probes) {
        alignas(32) float out[8];
        look_up(p.u, p.v, p.z, out);
        if (!(std::fabs(out[0] - p.expected) <= 1e-6f && std::fabs(out[7] - p.expected) <= 1e-6f)) {
            if (wrong++ < 3) printf("    lookup at (%g, %g) depth %g gave %g, expected %g\n", p.u, p.v, p.z, out[0], p.expected);
        }
    }
    CHECK(wrong == 0, "shadow lookup: %d of %zu lookups wrong", wrong, sizeof(probes) / sizeof(probes[0]));

    // a texel at the edge of the map, what is outside counts as lit
    std::fill(depth.begin(), depth.end(), INFINITY);
    depth[SIZE - 1] = -0.5f; // texel (7, 0)
    alignas(32) float out[8];
    look_up(8.0f, 0.0f, 0.0f, out);
    CHECK(std::fabs(out[0] - (1.0f - 3.0f / 22.0f)) < 1e-6f, "shadow lookup: the corner of the map gave %g, expected 19 / 22", out[0]);

    // left of texel (0, 4) is outside, not the end of the row above
    depth[3 * SIZE + SIZE - 1] = -0.5f; // texel (7, 3)
    look_up(-0.5f, 4.5f, 0.0f, out);
    CHECK(out[0] == 1.0f, "shadow lookup: left of the map gave %g, expected 1, it wrapped around to the row above", out[0]);

    // everything is in the way, up to the last texel
    std::fill(depth.begin(), depth.end(), -0.5f);
    look_up(5.5f, 5.5f, 0.0f, out);
    CHECK(out[0] == 0.0f, "shadow lookup: %g of the light gets through a closed thing", out[0]);
}

/**
 * @brief a plane alone, tilted against the light, casts onto itself: shadows must change nothing (no acne)
 */
void test_shadow_no_acne() {
    renderer_t renderer(2);
    const mat4f_t identity = mat4f_identity();
    const camera_t camera = overhead_camera();
    for (const float degrees : {0.0f, 30.0f, 60.0f, 75.0f, 85.0f, 180.0f, 150.0f, 120.0f}) {
        // past 90 degrees the front faces away from the light, the camera sees the back of the plane, lit from above
        const float a = degrees * 3.14159265f / 180.0f;
        const mesh_t plane = make_square({0.0f, 0.0f, 0.0f}, {std::sin(a) * 0.6f, std::cos(a), std::sin(a) * 0.8f}, 1.0f);
        for (const uint32_t size : {256u, 2048u}) {
            render_settings_t settings;
            settings.lighting = overhead_sun();
            shadow_map_t map;
            shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.5f, size);
            renderer.render_shadow_map(&map, &plane, &identity);
            const std::vector<uint32_t> plain = render(renderer, plane, camera, settings);
            settings.shadows = &map;
            const std::vector<uint32_t> shadowed = render(renderer, plane, camera, settings);
            int drawn = 0, changed = 0;
            for (size_t i = 0; i < plain.size(); ++i) {
                drawn += plain[i] != BACKGROUND;
                changed += plain[i] != shadowed[i];
            }
            CHECK(drawn > 500 && changed == 0, "shadow acne: a plane tilted %.0f degrees, %u texels: %d of %d pixels shadow themselves",
                  degrees, size, changed, drawn);
        }
    }

    // a sphere is convex, nothing on its lit side can be in shadow. near the edge of the light the light is so
    // weak that a shadow changes nothing anyway
    const mesh_t sphere = make_sphere(false);
    for (const uint32_t size : {256u, 1024u, 4096u}) {
        render_settings_t settings;
        settings.lighting = lighting_preset(LIGHTING_SUN);
        shadow_map_t map;
        shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, size);
        renderer.render_shadow_map(&map, &sphere, &identity);
        // how much light every pixel gets: n · l in 0 to 255
        render_settings_t probe = settings;
        probe.lighting.ambient = {0.0f, 0.0f, 0.0f};
        probe.lighting.lights[0].diffuse = {1.0f, 1.0f, 1.0f};
        probe.lighting.lights[0].specular = {0.0f, 0.0f, 0.0f};
        const std::vector<uint32_t> n_dot_l = render(renderer, sphere, camera, probe);
        const std::vector<uint32_t> plain = render(renderer, sphere, camera, settings);
        settings.shadows = &map;
        const std::vector<uint32_t> shadowed = render(renderer, sphere, camera, settings);
        int lit = 0, changed = 0;
        for (size_t i = 0; i < plain.size(); ++i) {
            if (channel(n_dot_l[i], 8) < 20) continue;
            ++lit;
            changed += plain[i] != shadowed[i];
        }
        CHECK(lit > 1000 && changed == 0, "shadow acne: %d of %d lit pixels of a sphere shadow themselves with %u texels", changed, lit, size);
    }
}

/**
 * @brief the shadow map and the shadowed image are the same bits on every thread count, several casters give the
 *        same map as one mesh with all of them
 */
void test_shadow_threads() {
    const mesh_t sphere = make_sphere(false);
    const mesh_t textured = make_sphere(true);
    const mesh_t floor = make_square({0.0f, -1.2f, 0.0f}, {0.0f, 1.0f, 0.0f}, 4.0f);
    const mat4f_t identity = mat4f_identity();
    const mat4f_t moved = mat4f_mul(mat4f_translate(0.4f, -0.2f, 0.3f), mat4f_scale(0.5f));
    camera_t camera = test_camera();
    camera.distance = 4.5f;

    lighting_t lighting = lighting_preset(LIGHTING_STUDIO);
    lighting.lights[0].follow_camera = false;
    std::vector<float> reference_map;
    std::vector<std::vector<uint32_t>> reference;
    int map_mismatches = 0, image_mismatches = 0, cases = 0;
    for (const unsigned threads : {1u, 3u, 8u, 0u}) {
        renderer_t renderer(threads);
        shadow_map_t map;
        shadow_map_aim(&map, lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.3f, 1024);
        renderer.render_shadow_map(&map, &sphere, &identity);
        renderer.render_shadow_map(&map, &sphere, &moved);
        if (reference_map.empty()) reference_map = map.depth;
        map_mismatches += map.depth != reference_map;

        std::vector<std::vector<uint32_t>> images;
        for (const mesh_t *mesh : {&sphere, &textured}) {
            for (const shade_mode_t shade : {SHADE_FLAT, SHADE_SMOOTH}) {
                for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                    render_settings_t settings;
                    settings.shade = shade;
                    settings.msaa = msaa;
                    settings.lighting = lighting;
                    settings.shadows = &map;
                    buffers_t buf(W, H);
                    renderer.render_mesh(buf.fb, buf.db, mesh, &identity, &camera, &settings, &BACKGROUND);
                    renderer.render_mesh(buf.fb, buf.db, &sphere, &moved, &camera, &settings, nullptr);
                    renderer.render_mesh(buf.fb, buf.db, &floor, &identity, &camera, &settings, nullptr);
                    images.emplace_back(buf.fb->buffer, buf.fb->buffer + static_cast<size_t>(W) * H);
                }
            }
        }
        if (reference.empty()) reference = images;
        for (size_t i = 0; i < images.size(); ++i) {
            ++cases;
            image_mismatches += images[i] != reference[i];
        }
    }
    CHECK(map_mismatches == 0 && image_mismatches == 0, "shadow threads: %d shadow maps and %d of %d images differ from one thread",
          map_mismatches, image_mismatches, cases);

    // the floor has to show the shadow, else the comparison proves little
    renderer_t renderer(1);
    shadow_map_t map;
    shadow_map_aim(&map, lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.3f, 1024);
    renderer.render_shadow_map(&map, &sphere, &identity);
    render_settings_t settings;
    settings.lighting = lighting;
    const std::vector<uint32_t> plain = render(renderer, floor, camera, settings);
    settings.shadows = &map;
    const std::vector<uint32_t> shadowed = render(renderer, floor, camera, settings);
    int darker = 0;
    for (size_t i = 0; i < plain.size(); ++i) darker += channel(shadowed[i], 16) + 20 < channel(plain[i], 16);
    CHECK(darker > 300, "shadow threads: only %d floor pixels are in the shadow of the sphere", darker);
}

/**
 * @brief maps that make no shadows: not aimed, aimed at a light that doesn't work, nothing drawn, an empty mesh
 */
void test_shadow_unusable() {
    renderer_t renderer(2);
    const mesh_t sphere = make_sphere(false);
    const mat4f_t identity = mat4f_identity();
    const camera_t camera = test_camera();
    render_settings_t settings;
    settings.lighting = lighting_preset(LIGHTING_SUN);
    const std::vector<uint32_t> expected = render(renderer, sphere, camera, settings);

    shadow_map_t map;
    settings.shadows = &map;
    CHECK(render(renderer, sphere, camera, settings) == expected, "unusable shadows: a map that was never aimed made shadows");

    lighting_t broken = settings.lighting;
    broken.lights[0].direction = {0.0f, 0.0f, 0.0f};
    CHECK(!shadow_map_aim(&map, broken, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 256), "unusable shadows: aimed along a light without direction");
    CHECK(!shadow_map_aim(&map, settings.lighting, 1, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 256), "unusable shadows: aimed along a light that isn't there");
    CHECK(!shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 0.0f, 256), "unusable shadows: aimed at a sphere without size");
    CHECK(!shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, SHADOW_MAP_MAX_SIZE + 1), "unusable shadows: too big");
    renderer.render_shadow_map(&map, &sphere, &identity);
    CHECK(render(renderer, sphere, camera, settings) == expected, "unusable shadows: a map that failed to aim made shadows");

    CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 256), "unusable shadows: aim failed");
    CHECK(render(renderer, sphere, camera, settings) == expected, "unusable shadows: a map nothing was drawn into made shadows");

    const mesh_t empty;
    renderer.render_shadow_map(&map, &sphere, &identity);
    CHECK(shadow_map_aim(&map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 256), "unusable shadows: aim failed");
    renderer.render_shadow_map(&map, &empty, &identity);
    int cleared = 0;
    for (const float d : map.depth) cleared += d == INFINITY;
    CHECK(cleared == 256 * 256, "unusable shadows: an empty mesh left %d of %d texels of the old map", 256 * 256 - cleared, 256 * 256);
    // a map with nothing in it may split the light differently, but must not darken anything
    const std::vector<uint32_t> nothing = render(renderer, sphere, camera, settings);
    int darker = 0;
    for (size_t i = 0; i < nothing.size(); ++i) darker += channel(nothing[i], 8) + 1 < channel(expected[i], 8);
    CHECK(darker == 0, "unusable shadows: %d pixels got darker from an empty map", darker);

    // the normals mode has no light to shadow
    settings.shade = SHADE_NORMALS;
    renderer.render_shadow_map(&map, &sphere, &identity);
    const std::vector<uint32_t> normals_shadowed = render(renderer, sphere, camera, settings);
    settings.shadows = nullptr;
    CHECK(render(renderer, sphere, camera, settings) == normals_shadowed, "unusable shadows: the normals mode got shadows");
}

/**
 * @brief a model that is 4 times as big, seen from 4 times as far away, looks the same in every shade mode: the scale of
 *        the model matrix must not make its normals longer
 */
void test_scaled_model() {
    renderer_t renderer(2);
    const mat4f_t scaled = mat4f_scale(4.0f);
    const camera_t camera = test_camera();
    camera_t far_camera = camera;
    far_camera.distance *= 4.0f;
    far_camera.near *= 4.0f;
    far_camera.far *= 4.0f;
    for (const bool textured : {false, true}) {
        const mesh_t sphere = make_sphere(textured);
        for (int shade = 0; shade < SHADE_MODE_COUNT; ++shade) {
            render_settings_t settings;
            settings.shade = static_cast<shade_mode_t>(shade);
            settings.lighting = lighting_preset(LIGHTING_STUDIO);
            const std::vector<uint32_t> expected = render(renderer, sphere, camera, settings);
            buffers_t buf(W, H);
            renderer.render_mesh(buf.fb, buf.db, &sphere, &scaled, &far_camera, &settings, &BACKGROUND);
            int worst = 0;
            for (size_t p = 0; p < expected.size(); ++p) {
                for (const int shift : {0, 8, 16}) worst = std::max(worst, std::abs(channel(buf.fb->buffer[p], shift) - channel(expected[p], shift)));
            }
            CHECK(worst <= 1, "scaled model: %s shading%s is %d of 255 off", shade_mode_name(settings.shade), textured ? " with a texture" : "", worst);
        }
    }
}

} // namespace

void run_lighting_tests() {
    test_presets();
    test_light_terms();
    test_light_channels();
    test_light_spaces();
    test_unusable_lights();
    test_scaled_model();
    test_shadow_lookup();
    test_shadow_under_square();
    test_shadow_no_acne();
    test_shadow_threads();
    test_shadow_unusable();
}
