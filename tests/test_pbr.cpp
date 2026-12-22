/**
 * Tests for the physically based shading: the color curves, the tone mapping, the table of what microfacets reflect,
 * the shader against one written in double, a white furnace, and whole pictures through the renderer.
 */

#include "../src/render/camera.hpp"
#include "../src/render/mesh.hpp"
#include "../src/render/pbr.hpp"
#include "../src/render/renderer.hpp"
#include "../src/render/shadow_map.hpp"
#include "test_common.hpp"
#include "vec3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

double first(const __m256 v) {
    return static_cast<double>(_mm256_cvtss_f32(v));
}

vec3d_t first(const rgb8_t &c) {
    return {first(c.r), first(c.g), first(c.b)};
}

// ---- the curves ----

void test_srgb() {
    double worst_encode = 0.0, worst_decode = 0.0;
    int falling = 0;
    double last_encoded = -1.0, last_decoded = -1.0;
    constexpr int STEPS = 200000;
    for (int i = 0; i <= STEPS; ++i) {
        const double v = static_cast<double>(i) / STEPS;
        const __m256 v8 = _mm256_set1_ps(static_cast<float>(v));
        const double encoded = first(linear_to_srgb(v8)), decoded = first(srgb_to_linear(v8));
        worst_encode = std::max(worst_encode, std::fabs(encoded - srgb_encode(v)) * 255.0);
        // what the error of the linear value means on the screen
        worst_decode = std::max(worst_decode, std::fabs(srgb_encode(std::max(decoded, 0.0)) - v) * 255.0);
        falling += encoded < last_encoded - 2e-7 || decoded < last_decoded - 2e-7;
        last_encoded = encoded;
        last_decoded = decoded;
    }
    CHECK(worst_encode < 0.012, "sRGB: linear to sRGB is %.4f of 255 off", worst_encode);
    CHECK(worst_decode < 0.06, "sRGB: sRGB to linear is %.4f of 255 off", worst_decode);
    CHECK(falling == 0, "sRGB: %d places where a curve goes down", falling);

    // every value an image can have comes back as itself
    int changed = 0;
    for (int c = 0; c < 256; ++c) {
        const __m256 back = linear_to_srgb(srgb_to_linear(_mm256_set1_ps(static_cast<float>(c) / 255.0f)));
        changed += channel(static_cast<uint32_t>(_mm256_cvtsi256_si32(pack_rgb(back, back, back))), 0) != c;
    }
    CHECK(changed == 0, "sRGB: %d of 256 values don't come back", changed);
}

/**
 * @brief the PBR neutral tone mapper as its specification has it
 */
vec3d_t neutral_tone_map(const vec3d_t c) {
    constexpr double F90 = 0.04;
    const double x = std::min({c.x, c.y, c.z});
    const double offset = x <= 2.0 * F90 ? x - x * x / (4.0 * F90) : F90;
    return compress_bright(c - vec3d_t{offset, offset, offset});
}

template <bool Surface = true>
vec3d_t tone_map_one(const vec3d_t c) {
    const vec3f_t f = to_float(c);
    return first(tone_map<Surface>({_mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z)}));
}

void test_tone_map() {
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> exponent(-6.0, 6.0);
    double worst = 0.0, biggest = 0.0;
    for (int i = 0; i < 50000; ++i) {
        const vec3d_t c = {std::exp2(exponent(rng)), std::exp2(exponent(rng)), std::exp2(exponent(rng))};
        const vec3d_t got = tone_map_one(c);
        // the background isn't a surface, nothing gets taken away from it
        worst = std::max({worst, difference(got, neutral_tone_map(c)), difference(tone_map_one<false>(c), compress_bright(c))});
        biggest = std::max({biggest, got.x, got.y, got.z});
    }
    CHECK(worst < 2e-6 && biggest <= 1.0, "tone map: %.2g off its specification, up to %.4f", worst, biggest);

    // a base color in full light, with the 4 % every surface mirrors, looks like it was chosen
    const vec3d_t base = {0.5, 0.3, 0.12};
    const double changed = difference(tone_map_one(base + vec3d_t{0.04, 0.04, 0.04}), base);
    CHECK(changed < 1e-6, "tone map: a base color changed by %.4f", changed);

    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const rgb8_t bad = tone_map({_mm256_setr_ps(nan, inf, -inf, -1.0f, 0.0f, nan, 1e38f, inf), _mm256_setr_ps(nan, inf, -inf, -1.0f, 0.0f, 0.5f, 1e38f, 0.0f),
                                 _mm256_setr_ps(nan, inf, -inf, -1.0f, 0.0f, 0.5f, 1e38f, 0.0f)});
    alignas(32) float r[8], g[8];
    _mm256_store_ps(r, bad.r);
    _mm256_store_ps(g, bad.g);
    CHECK(r[0] == 0.0f && r[2] == 0.0f && r[3] == 0.0f && r[4] == 0.0f && r[5] == 0.0f && r[1] > 0.999f && r[6] > 0.999f && r[7] > 0.999f && g[7] <= 1.0f && g[7] > 0.0f,
          "tone map: nan, infinity and negative light give %g %g %g %g %g %g %g %g", static_cast<double>(r[0]), static_cast<double>(r[1]),
          static_cast<double>(r[2]), static_cast<double>(r[3]), static_cast<double>(r[4]), static_cast<double>(r[5]), static_cast<double>(r[6]),
          static_cast<double>(r[7]));
}

// ---- the microfacets ----

/**
 * @brief how many microfacets point along h (GGX)
 */
double facets(const double n_dot_h, const double a2) {
    const double t = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * t * t);
}

/**
 * @brief the share of them that both sides see (Smith, with the heights of the facets), over 4 n.v n.l
 */
double visibility(const double n_dot_v, const double n_dot_l, const double a2) {
    return 0.5 / (n_dot_l * std::sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2) + n_dot_v * std::sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2));
}

/**
 * @brief both numbers of the table summed up over directions to the light: around the mirrored view, more of them where
 *        the facets are. nothing in common with how the table gets computed but the formulas of the surface
 */
void reference_reflectance(const double n_dot_v, const double roughness, double *all, double *edge) {
    constexpr int STEPS = 300;
    const double a2 = std::pow(roughness, 4.0);
    const vec3d_t v = {std::sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v};
    *all = *edge = 0.0;
    for (int i = 0; i < STEPS; ++i) {
        const double u = (i + 0.5) / STEPS, cosine = std::sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u)), sine = std::sqrt(1.0 - cosine * cosine);
        for (int j = 0; j < STEPS; ++j) {
            const double turn = 2.0 * PI * (j + 0.5) / STEPS;
            const vec3d_t h = {sine * std::cos(turn), sine * std::sin(turn), cosine};
            const double v_dot_h = dot(v, h);
            const vec3d_t l = h * (2.0 * v_dot_h) - v;
            if (l.z <= 0.0 || v_dot_h <= 0.0) continue;
            // facets(h) n.h is how many of the steps are there, as directions of h. those of l are 4 v.h times as wide
            const double share = visibility(n_dot_v, l.z, a2) * l.z * 4.0 * v_dot_h / cosine;
            *all += share;
            *edge += share * std::pow(1.0 - v_dot_h, 5.0);
        }
    }
    *all /= STEPS * STEPS;
    *edge /= STEPS * STEPS;
}

void test_reflectance() {
    const reflectance_table_t &table = reflectance_table();
    CHECK(&table == &reflectance_table(), "reflectance: the table should be there once");
    double worst_all = 0.0, worst_edge = 0.0, sum = 0.0;
    int count = 0;
    for (const double roughness : {0.09, 0.17, 0.3, 0.42, 0.5, 0.63, 0.75, 0.9, 1.0}) {
        for (const double n_dot_v : {0.1, 0.17, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0}) {
            double all, edge;
            reference_reflectance(n_dot_v, roughness, &all, &edge);
            const reflectance8_t got = reflectance_lookup(table, _mm256_set1_ps(static_cast<float>(n_dot_v)), _mm256_set1_ps(static_cast<float>(roughness)));
            worst_all = std::max(worst_all, std::fabs(first(got.all) - all));
            worst_edge = std::max(worst_edge, std::fabs(first(got.edge) - edge));
            sum += std::fabs(first(got.all) - all);
            ++count;
        }
    }
    CHECK(worst_all < 0.01 && worst_edge < 0.012 && sum / count < 0.002, "reflectance: up to %.4f and %.4f off, %.4f on average", worst_all, worst_edge, sum / count);

    // the corners: a polished surface seen from ahead loses nothing, and nothing gets read past the table
    const reflectance8_t mirror = reflectance_lookup(table, _mm256_set1_ps(1.0f), _mm256_setzero_ps());
    CHECK(first(mirror.all) > 0.999 && first(mirror.all) <= 1.0 && first(mirror.edge) < 0.001, "reflectance: a mirror reflects %.5f, %.5f", first(mirror.all), first(mirror.edge));
    double least = 1.0, most = 0.0;
    for (const float n_dot_v : {0.0f, 1e-4f, 1.0f}) {
        for (const float roughness : {0.0f, 1.0f}) {
            const double all = first(reflectance_lookup(table, _mm256_set1_ps(n_dot_v), _mm256_set1_ps(roughness)).all);
            least = std::min(least, all);
            most = std::max(most, all);
        }
    }
    CHECK(least > 0.2 && most <= 1.0, "reflectance: from %.4f to %.4f at the corners", least, most);
}

// ---- the shader ----

/**
 * @brief everything pbr_shade() gets, for one pixel in all 8 lanes
 */
struct scene_t {
    pbr_frame_t frame{};
    pbr_surface_t surface{};
    vec3d_t normal; // not unit length
    vec3d_t view;   // unit
    vec3d_t color;  // sRGB
    const environment_t *environment;
};

/**
 * @brief the same as pbr_shade() in double, written from the formulas and not from its code. the environment and the
 *        table come from their own lookups, they have their own tests
 */
vec3d_t reference_light(const scene_t &s) {
    const vec3d_t n = unit(s.normal);
    const double n_dot_v = std::clamp(std::fabs(dot(n, s.view)), 1e-4, 1.0);
    const double metallic = s.surface.metallic, roughness = s.surface.roughness;
    const vec3d_t base = {srgb_decode(s.color.x), srgb_decode(s.color.y), srgb_decode(s.color.z)};
    const vec3d_t f0 = base * metallic + vec3d_t{0.04, 0.04, 0.04} * (1.0 - metallic);

    const reflectance8_t r = reflectance_lookup(reflectance_table(), _mm256_set1_ps(static_cast<float>(n_dot_v)), _mm256_set1_ps(static_cast<float>(roughness)));
    const double all = first(r.all), edge = first(r.edge);
    const vec3d_t white = {1.0, 1.0, 1.0};
    const vec3d_t gain = white + f0 * (1.0 / all - 1.0);
    const vec3d_t mirrored = (f0 * (all - edge) + white * edge) * gain;
    const vec3d_t scattered = base * (white - mirrored) * (1.0 - metallic);

    const vec3f_t reflected = to_float(n * (2.0 * n_dot_v) - s.view), nf = to_float(n);
    const vec3d_t reflection = first(environment_reflection(*s.environment, _mm256_set1_ps(reflected.x), _mm256_set1_ps(reflected.y), _mm256_set1_ps(reflected.z),
                                                            _mm256_set1_ps(static_cast<float>(roughness))));
    const vec3d_t irradiance = first(environment_irradiance(*s.environment, _mm256_set1_ps(nf.x), _mm256_set1_ps(nf.y), _mm256_set1_ps(nf.z)));
    vec3d_t light = (scattered * irradiance + mirrored * reflection) * static_cast<double>(s.frame.environment_brightness) + to_double(s.surface.emissive);

    const double a2 = std::pow(std::max(roughness, static_cast<double>(PBR_MIN_ROUGHNESS)), 4.0);
    for (int i = 0; i < s.frame.light_count; ++i) {
        const vec3d_t l = to_double(s.frame.lights[i].direction);
        const double n_dot_l = dot(n, l);
        if (n_dot_l <= 0.0) continue;
        const vec3d_t h = unit(l + s.view);
        const double v_dot_h = dot(s.view, h);
        // for a normal that points away from the viewer n.v counts as positive, and n.h has to fit
        const double n_dot_h = std::min((n_dot_v + n_dot_l) / std::sqrt(dot(l + s.view, l + s.view)), 1.0);
        const vec3d_t fresnel = f0 + (white - f0) * std::pow(1.0 - v_dot_h, 5.0);
        const vec3d_t shine = fresnel * gain * (facets(n_dot_h, a2) * visibility(n_dot_v, n_dot_l, a2) * PI);
        light = light + (scattered + shine) * to_double(s.frame.lights[i].color) * n_dot_l;
    }
    return light * static_cast<double>(s.frame.exposure);
}

uint32_t to_pixel(const vec3d_t light) { return to_argb(neutral_tone_map(light)); }

uint32_t shade(const scene_t &s) {
    const vec3f_t n = to_float(s.normal), c = to_float(s.color);
    const __m256 normal[3] = {_mm256_set1_ps(n.x), _mm256_set1_ps(n.y), _mm256_set1_ps(n.z)};
    const __m256 color[3] = {_mm256_set1_ps(c.x), _mm256_set1_ps(c.y), _mm256_set1_ps(c.z)};
    pbr_frame_t frame = s.frame;
    frame.view[0] = to_float(s.view * 3.0); // any length, and the same for every pixel
    frame.view[1] = frame.view[2] = {0.0f, 0.0f, 0.0f};
    frame.environment = s.environment;
    frame.reflectance = &reflectance_table();
    frame.shadowed = -1;
    pbr_pixels_t p{};
    p.normal = normal;
    p.color = color;
    alignas(32) uint32_t out[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(out), pbr_shade(frame, {&s.surface, nullptr, nullptr}, p));
    // all lanes are the same pixel. a color without alpha is wrong everywhere
    return std::all_of(out, out + 8, [&out](const uint32_t c) { return c == out[0]; }) ? out[0] : 0;
}

void test_against_reference() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> random(0.0, 1.0);
    int worst = 0, off = 0, bright = 0;
    constexpr int CASES = 20000;
    for (int i = 0; i < CASES; ++i) {
        scene_t s;
        s.environment = &environment_studio();
        s.view = random_direction(rng);
        // most normals point towards the viewer, some a bit away like at the outline of a smooth mesh
        vec3d_t n = random_direction(rng);
        if (dot(n, s.view) < -0.1) n = n * -1.0;
        s.normal = n * (0.5 + random(rng));
        s.color = {random(rng), random(rng), random(rng)};
        s.surface.metallic = static_cast<float>(i % 3 == 0 ? 0.0 : i % 3 == 1 ? 1.0 : random(rng));
        s.surface.roughness = static_cast<float>(i % 11 == 0 ? 0.0 : i % 11 == 1 ? 1.0 : random(rng));
        if (i % 5 == 0) s.surface.emissive = to_float({random(rng), random(rng), random(rng)});
        s.frame.environment_brightness = static_cast<float>(random(rng));
        s.frame.exposure = static_cast<float>(0.5 + random(rng));
        s.frame.light_count = i % (MAX_LIGHTS + 1);
        for (int l = 0; l < s.frame.light_count; ++l) {
            s.frame.lights[l] = {to_float(random_direction(rng)), to_float(vec3d_t{random(rng), random(rng), random(rng)} * 2.0)};
        }
        const uint32_t got = shade(s), expected = to_pixel(reference_light(s));
        const int difference = color_difference(got, expected);
        worst = std::max(worst, difference);
        off += difference > 0;
        bright += channel(expected, 8) > 40;
    }
    // the curves are up to 0.06 of 255 off, so a few colors round the other way
    CHECK(worst <= 1 && off < CASES / 10 && bright > CASES / 2, "pbr: %d of %d colors differ from the reference, by up to %d of 255 (%d are bright)", off, CASES, worst,
          bright);
}

/**
 * @brief a white surface in white surroundings is invisible, however rough and whether metal or not: all light it gets
 *        comes back. other colors can't give back more than they get
 */
void test_white_furnace() {
    const environment_t white = environment_build([](vec3f_t) { return vec3f_t{0.5f, 0.5f, 0.5f}; }, 64);
    std::mt19937 rng(4);
    std::uniform_real_distribution<double> random(0.0, 1.0);
    const uint32_t expected = to_pixel({0.5, 0.5, 0.5});
    int worst = 0, too_bright = 0;
    for (int i = 0; i < 3000; ++i) {
        scene_t s;
        s.environment = &white;
        s.view = random_direction(rng);
        s.normal = random_direction(rng);
        if (dot(s.normal, s.view) < 0.0) s.normal = s.normal * -1.0;
        s.color = {1.0, 1.0, 1.0};
        s.surface.metallic = static_cast<float>(i % 2);
        s.surface.roughness = static_cast<float>(random(rng));
        s.frame.environment_brightness = s.frame.exposure = 1.0f;
        worst = std::max(worst, color_difference(shade(s), expected));

        s.color = {random(rng), random(rng), random(rng)};
        s.surface.metallic = static_cast<float>(random(rng));
        const uint32_t colored = shade(s);
        // the tone mapping is made for all three channels at once, without it they can be compared
        const vec3d_t light = reference_light(s);
        too_bright += std::max({light.x, light.y, light.z}) > 0.5005 || color_difference(colored, to_pixel(light)) > 1;
    }
    CHECK(worst <= 1, "white furnace: a white surface is off by %d of 255", worst);
    CHECK(too_bright == 0, "white furnace: %d colored surfaces give back more light than they get", too_bright);
}

// ---- whole pictures ----

constexpr uint32_t W = 160;
constexpr uint32_t H = 120;
constexpr color_t BACKGROUND = 0xFF123456u;

/**
 * @brief a uv sphere with radius 1, with texture coordinates and vertex normals
 */
mesh_t make_sphere(const material_library_t *library) {
    constexpr int RINGS = 32, SEGMENTS = 64;
    std::string text;
    char line[256];
    for (int r = 0; r <= RINGS; ++r) {
        for (int s = 0; s <= SEGMENTS; ++s) {
            const double theta = PI * r / RINGS, phi = 2.0 * PI * s / SEGMENTS;
            const double x = std::sin(theta) * std::cos(phi), y = std::cos(theta), z = -std::sin(theta) * std::sin(phi);
            snprintf(line, sizeof(line), "v %f %f %f\nvn %f %f %f\nvt %f %f\n", x, y, z, x, y, z, static_cast<double>(s) / SEGMENTS, 1.0 - static_cast<double>(r) / RINGS);
            text += line;
        }
    }
    if (library) text += "usemtl m\n";
    for (int r = 0; r < RINGS; ++r) {
        for (int s = 0; s < SEGMENTS; ++s) {
            const int a = r * (SEGMENTS + 1) + s + 1, b = a + SEGMENTS + 1;
            snprintf(line, sizeof(line), "f %d/%d/%d %d/%d/%d %d/%d/%d %d/%d/%d\n", a, a, a, b, b, b, b + 1, b + 1, b + 1, a + 1, a + 1, a + 1);
            text += line;
        }
    }
    obj_model model{};
    CHECK(load_obj_text(text.c_str(), &model), "pbr sphere: parse failed");
    mesh_t mesh;
    CHECK(mesh_build(&model, library, MESH_DEFAULT_CREASE_ANGLE, &mesh), "pbr sphere: build failed");
    obj_free(&model);
    return mesh;
}

image_t solid_image(const uint32_t color) {
    image_t image;
    image.width = image.height = 4;
    image.pixels.assign(16, color);
    return image;
}

struct picture_t {
    std::vector<uint32_t> color;
    std::vector<float> depth;
};

picture_t render(renderer_t &renderer, const mesh_t &mesh, const camera_t &camera, const render_settings_t &settings) {
    buffers_t buf(W, H);
    const mat4f_t model = mat4f_identity();
    renderer.render_mesh(buf.fb, buf.db, &mesh, &model, &camera, &settings, &BACKGROUND);
    const size_t pixels = static_cast<size_t>(W) * H;
    return {std::vector<uint32_t>(buf.fb->buffer, buf.fb->buffer + pixels), std::vector<float>(buf.db->buffer, buf.db->buffer + pixels)};
}

/**
 * @return the biggest difference between two pictures, 256 when something is drawn in only one of them
 */
int picture_difference(const picture_t &a, const picture_t &b) {
    int worst = 0;
    for (size_t p = 0; p < a.color.size(); ++p) {
        if ((a.depth[p] == INFINITY) != (b.depth[p] == INFINITY)) return 256;
        worst = std::max(worst, color_difference(a.color[p], b.color[p]));
    }
    return worst;
}

camera_t test_camera() {
    camera_t camera;
    camera.distance = 3.2f;
    camera.yaw = 0.7f;
    camera.pitch = 0.4f;
    return camera;
}

render_settings_t pbr_settings() {
    render_settings_t settings;
    settings.shade = SHADE_PBR;
    settings.lighting.count = 0;
    return settings;
}

/**
 * @brief a quad that is turned, moved and scaled in front of a camera that looks somewhere else, every pixel against the
 *        reference: tells whether the directions to the camera, of the normal and of the lights are right. polished it
 *        mirrors an environment that has another color in every direction, dull it shows two lights, one moves with the
 *        camera. in the small picture half a pixel makes a difference
 * @param turn of the environment, the lights stay where they are
 */
void test_directions(const uint32_t width, const uint32_t height, const unsigned threads, const double turn) {
    const auto radiance = [](const vec3d_t d) -> vec3d_t { return {0.35 + 0.25 * d.x, 0.35 + 0.25 * d.y, 0.35 + 0.25 * d.z}; };
    const environment_t environment = environment_build([&](const vec3f_t d) { return to_float(radiance(to_double(d))); });
    mesh_t quad;
    quad.positions = {{-1.5f, -1.0f, 0.0f}, {1.5f, -1.0f, 0.0f}, {1.5f, 1.0f, 0.0f}, {-1.5f, 1.0f, 0.0f}};
    quad.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    quad.colors = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    quad.indexes = {0, 1, 2, 0, 2, 3};
    quad.face_normals = {{0, 0, 1}, {0, 0, 1}};
    quad.face_colors = {{1, 1, 1}, {1, 1, 1}};

    mat4f_t model = mat4f_identity();
    const float c = std::cos(0.4f), s = std::sin(0.4f);
    model.m[0][0] = 0.8f * c, model.m[0][2] = 0.8f * s, model.m[2][0] = -0.8f * s, model.m[2][2] = 0.8f * c, model.m[1][1] = 0.8f;
    model.m[0][3] = 0.2f, model.m[1][3] = -0.1f, model.m[2][3] = 0.3f;
    const vec3d_t normal = {std::sin(0.4), 0.0, std::cos(0.4)}, point = {0.2, -0.1, 0.3};
    camera_t camera = test_camera();
    camera.target = {0.1f, 0.2f, -0.1f};

    // where the camera is and what every pixel sees. the reference is in the space of the environment
    const view_t view(camera, width, height);
    const vec3d_t eye = view.eye();

    scene_t scene;
    scene.normal = turned(normal, -turn);
    scene.color = {1.0, 1.0, 1.0};
    scene.environment = &environment;
    scene.frame.exposure = 1.0f;
    scene.frame.environment_brightness = 0.25f;
    scene.frame.light_count = 2;
    scene.surface.roughness = 0.35f;
    render_settings_t dull = pbr_settings();
    dull.environment = &environment;
    dull.environment_brightness = scene.frame.environment_brightness;
    dull.environment_turn = static_cast<float>(turn);
    dull.lighting.count = 2;
    dull.lighting.lights[0] = {{0.5f, 0.3f, 0.6f}, {0.5f, 0.2f, 0.1f}, {0.0f, 0.0f, 0.0f}, false};
    dull.lighting.lights[1] = {{-0.4f, 0.5f, 0.8f}, {0.1f, 0.3f, 0.5f}, {0.0f, 0.0f, 0.0f}, true};
    for (int l = 0; l < 2; ++l) {
        const directional_light_t &light = dull.lighting.lights[l];
        const vec3d_t direction = to_double(light.direction);
        scene.frame.lights[l] = {to_float(turned(unit(light.follow_camera ? view.to_world(direction) : direction), -turn)), light.diffuse};
    }
    render_settings_t polished = pbr_settings();
    polished.environment = &environment;
    polished.environment_turn = static_cast<float>(turn);

    renderer_t renderer(threads);
    for (const bool mirror : {true, false}) {
        quad.surfaces = {mirror ? surface_t{1.0f, 0.0f, {0.0f, 0.0f, 0.0f}, -1, -1} : surface_t{0.0f, scene.surface.roughness, {0.0f, 0.0f, 0.0f}, -1, -1}};
        buffers_t buf(width, height);
        renderer.render_mesh(buf.fb, buf.db, &quad, &model, &camera, mirror ? &polished : &dull, &BACKGROUND);
        size_t drawn = 0;
        int wrong = 0, worst = 0;
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const size_t p = static_cast<size_t>(y) * width + x;
                if (buf.db->buffer[p] == INFINITY) continue;
                const vec3d_t ray = view.ray(x, y);
                // the pixel really sees the quad there
                const vec3d_t hit = eye + ray * (dot(point - eye, normal) / dot(ray, normal)) - point;
                if (std::fabs(dot(hit, {std::cos(0.4), 0.0, -std::sin(0.4)})) > 1.22 || std::fabs(hit.y) > 0.82) ++wrong;
                scene.view = turned(ray * -1.0, -turn);
                const vec3d_t expected = mirror ? radiance(turned(ray - normal * (2.0 * dot(ray, normal)), -turn)) : reference_light(scene);
                worst = std::max(worst, color_difference(buf.fb->buffer[p], to_pixel(expected)));
                ++drawn;
            }
        }
        CHECK(drawn > static_cast<size_t>(width) * height / 12 && wrong == 0 && worst <= 1,
              "%s quad, %ux%u, %u threads, turned by %.1f: %zu pixels, %d don't see it, up to %d of 255 off", mirror ? "polished" : "dull", width, height, threads, turn,
              drawn, wrong, worst);
    }
}

/**
 * @brief a normal map that is flat, a white texture, one color in all vertices and a map of the surface with one value
 *        have to look like a mesh without them
 */
void test_same_picture() {
    renderer_t renderer(2);
    const camera_t camera = test_camera();
    mesh_t plain = make_sphere(nullptr);
    const vec3f_t color = {0.8f, 0.45f, 0.2f};
    const auto paint = [&color](mesh_t &mesh) {
        std::fill(mesh.colors.begin(), mesh.colors.end(), color);
        std::fill(mesh.face_colors.begin(), mesh.face_colors.end(), color);
        mesh.uniform_color = true;
        mesh.uniform_rgb = color;
    };
    paint(plain);
    plain.surfaces = {surface_t{0.4f, 0.3f, {0.05f, 0.02f, 0.0f}, -1, -1}};
    render_settings_t settings = pbr_settings();
    settings.lighting = lighting_preset(LIGHTING_STUDIO);
    const picture_t expected = render(renderer, plain, camera, settings);
    int drawn = 0;
    for (const float z : expected.depth) drawn += z != INFINITY;
    CHECK(drawn > 3000, "pbr: only %d pixels of the sphere", drawn);

    mesh_t vertex_colors = plain;
    vertex_colors.uniform_color = false;
    CHECK(picture_difference(render(renderer, vertex_colors, camera, settings), expected) <= 1, "pbr: vertex colors that are all the same change the picture");

    // a surface per triangle, all the same
    mesh_t per_triangle = plain;
    per_triangle.surfaces.push_back(plain.surfaces[0]);
    per_triangle.surfaces[0].metallic = 1.0f;
    per_triangle.triangle_surfaces.assign(plain.triangle_count(), 1);
    CHECK(picture_difference(render(renderer, per_triangle, camera, settings), expected) == 0, "pbr: triangle_surfaces isn't used");

    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.materials[0].normal_image = 1;
    library.images.push_back(solid_image(0xFFFFFFFFu));
    library.images.push_back(solid_image(0xFF8080FFu));
    library.images.push_back(solid_image(0xFF804080u)); // surface: 0.5 around, 0.25 rough, 0.5 metallic
    library.images.push_back(solid_image(0xFFFF8000u)); // light
    mesh_t textured = make_sphere(&library);
    paint(textured);
    CHECK(textured.textured() && textured.normal_mapped(), "pbr: the sphere has no texture or normal map");
    textured.surfaces = plain.surfaces;
    textured.triangle_surfaces.clear();
    for (int filter = 0; filter < FILTER_COUNT; ++filter) {
        settings.filter = static_cast<texture_filter_t>(filter);
        for (const bool normal_maps : {false, true}) {
            settings.normal_maps = normal_maps;
            const int difference = picture_difference(render(renderer, textured, camera, settings), expected);
            CHECK(difference <= 1, "pbr: a white texture%s changes the picture by %d, %s filter", normal_maps ? " and a flat normal map" : "", difference,
                  texture_filter_name(settings.filter));
        }
    }

    // the maps: what they say times what the surface says. textures[0] is white, those of the library follow
    mesh_t mapped = textured;
    mapped.surfaces = {surface_t{0.8f, 0.9f, {0.6f, 0.5f, 0.4f}, 3, 4}};
    mesh_t values = textured;
    values.surfaces = {surface_t{0.8f * 128.0f / 255.0f, 0.9f * 64.0f / 255.0f, {0.6f, 0.5f * static_cast<float>(srgb_decode(128.0 / 255.0)), 0.0f}, -1, -1}};
    render_settings_t dimmed = settings;
    dimmed.environment_brightness = 128.0f / 255.0f;
    const int difference = picture_difference(render(renderer, mapped, camera, settings), render(renderer, values, camera, dimmed));
    CHECK(difference <= 1, "pbr: maps of the surface and of its light give another picture than their values, %d off", difference);
    CHECK(picture_difference(render(renderer, mapped, camera, settings), expected) > 20, "pbr: the maps of the surface change nothing");
}

/**
 * @brief a normal map that is the same slant everywhere has to look like a mesh whose vertex normals have that slant, also
 *        where the texture is mirrored and from the back
 */
void test_normal_map() {
    renderer_t renderer(2);
    const camera_t camera = test_camera();
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].normal_image = 0;
    library.images.push_back(solid_image(0xFFC05AD0u));
    const double x = (0xC0 - 128) / 127.0, y = (0x5A - 128) / 127.0, z = (0xD0 - 128) / 127.0;
    for (const float mirrored : {1.0f, -1.0f}) {
        for (const bool from_behind : {false, true}) {
            library.materials[0].uv_scale = {mirrored, 1.0f};
            mesh_t mapped = make_sphere(&library);
            CHECK(mapped.normal_mapped(), "pbr normal map: the sphere has none");
            if (from_behind) {
                for (size_t t = 0; t < mapped.triangle_count(); ++t) std::swap(mapped.indexes[t * 3 + 1], mapped.indexes[t * 3 + 2]);
            }
            mesh_t slanted = mapped;
            slanted.tangents.clear();
            slanted.triangle_normal_maps.clear();
            for (size_t v = 0; v < mapped.normals.size(); ++v) {
                const vec3d_t n = to_double(mapped.normals[v]);
                const vec4f_t t = mapped.tangents[v];
                const vec3d_t tangent = {t.x, t.y, t.z}, bitangent = cross(n, tangent) * static_cast<double>(t.w);
                slanted.normals[v] = to_float(unit(tangent * x + bitangent * y + n * z));
            }
            render_settings_t settings = pbr_settings();
            settings.lighting = lighting_preset(LIGHTING_SUN);
            const picture_t a = render(renderer, mapped, camera, settings), b = render(renderer, slanted, camera, settings);
            settings.normal_maps = false;
            const picture_t without = render(renderer, mapped, camera, settings);
            size_t off = 0;
            for (size_t p = 0; p < a.color.size(); ++p) off += color_difference(a.color[p], b.color[p]) > 3;
            // at the poles the texture coordinates of the sphere meet, the tangents turn there from corner to corner
            CHECK(off < 40 && picture_difference(a, without) > 40, "pbr normal map: %zu pixels off, mirrored %d, from behind %d", off, mirrored < 0.0f, from_behind);
        }
    }
}

/**
 * @brief light adds up: the pictures with every light alone and with the environment alone, turned back to light, have
 *        to give the one with all of them. dark enough that the tone mapping only takes its offset
 */
void test_lights_add_up() {
    renderer_t renderer(2);
    const camera_t camera = test_camera();
    mesh_t sphere = make_sphere(nullptr);
    sphere.surfaces = {surface_t{0.0f, 0.6f, {0.0f, 0.0f, 0.0f}, -1, -1}};
    sphere.uniform_rgb = {0.6f, 0.6f, 0.6f};

    render_settings_t all = pbr_settings();
    all.lighting = lighting_preset(LIGHTING_STUDIO);
    all.lighting.lights[1].direction = {0.0f, 0.0f, 0.0f}; // has no direction, it gets left out
    all.environment_brightness = 0.4f;
    const int count = all.lighting.count;
    CHECK(count >= 3, "pbr: the studio has %d lights", count);
    const auto light_of = [](const uint32_t pixel, const int shift) {
        // the inverse of the tone mapping for gray light up to 0.8
        const double v = srgb_decode(channel(pixel, shift) / 255.0);
        return v >= 0.04 ? v + 0.04 : std::sqrt(v * 0.16);
    };

    const picture_t together = render(renderer, sphere, camera, all);
    std::vector<picture_t> parts;
    for (int i = -1; i < count; ++i) {
        render_settings_t one = all;
        one.environment_brightness = i < 0 ? all.environment_brightness : 0.0f;
        for (int l = 0; l < count; ++l) {
            if (l != i) one.lighting.lights[l].diffuse = {0.0f, 0.0f, 0.0f};
        }
        parts.push_back(render(renderer, sphere, camera, one));
    }
    double worst = 0.0;
    int compared = 0;
    for (size_t p = 0; p < together.color.size(); ++p) {
        if (together.depth[p] == INFINITY || channel(together.color[p], 8) > 200) continue;
        double sum = 0.0;
        for (const picture_t &part : parts) sum += light_of(part.color[p], 8);
        worst = std::max(worst, std::fabs(sum - light_of(together.color[p], 8)));
        ++compared;
    }
    CHECK(compared > 2000 && worst < 0.03, "pbr: the light of all lights is %.4f off their sum in %d pixels", worst, compared);
}

/**
 * @brief a light with a shadow map: where the map blocks it, the picture is the one without this light, elsewhere the
 *        one without shadows
 */
void test_shadow() {
    // a floor and a small square above it that throws its shadow onto it
    mesh_t scene;
    const auto add_square = [&scene](const float size, const float y) {
        const uint32_t first_vertex = static_cast<uint32_t>(scene.positions.size());
        for (const vec3f_t p : {vec3f_t{-size, y, size}, vec3f_t{size, y, size}, vec3f_t{size, y, -size}, vec3f_t{-size, y, -size}}) {
            scene.positions.push_back(p);
            scene.normals.push_back({0.0f, 1.0f, 0.0f});
            scene.colors.push_back({0.7f, 0.7f, 0.7f});
        }
        for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) scene.indexes.push_back(first_vertex + i);
        for (int i = 0; i < 2; ++i) {
            scene.face_normals.push_back({0.0f, 1.0f, 0.0f});
            scene.face_colors.push_back({0.7f, 0.7f, 0.7f});
        }
    };
    add_square(2.0f, 0.0f);
    add_square(0.5f, 0.8f);
    scene.uniform_rgb = {0.7f, 0.7f, 0.7f};

    render_settings_t settings = pbr_settings();
    settings.environment_brightness = 0.3f;
    settings.lighting.count = 4;
    settings.lighting.lights[0] = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}, false}; // gets left out
    settings.lighting.lights[1] = {{0.5f, 0.6f, 0.9f}, {0.1f, 0.2f, 0.1f}, {0.0f, 0.0f, 0.0f}, false};
    settings.lighting.lights[2] = {{-0.6f, 0.7f, 0.3f}, {0.2f, 0.1f, 0.2f}, {0.0f, 0.0f, 0.0f}, true};
    settings.lighting.lights[3] = {{0.3f, 1.0f, 0.1f}, {0.6f, 0.5f, 0.4f}, {0.0f, 0.0f, 0.0f}, false}; // has the shadow
    camera_t camera = test_camera();
    camera.pitch = 0.9f;
    camera.distance = 4.0f;

    renderer_t renderer(2);
    shadow_map_t map;
    const mat4f_t model = mat4f_identity();
    CHECK(shadow_map_aim(&map, settings.lighting, 3, camera, {0.0f, 0.4f, 0.0f}, 3.0f, 1024), "pbr shadow: no map");
    renderer.render_shadow_map(&map, &scene, &model);

    const picture_t bright = render(renderer, scene, camera, settings);
    render_settings_t dark = settings;
    dark.lighting.lights[3].diffuse = {0.0f, 0.0f, 0.0f};
    const picture_t without = render(renderer, scene, camera, dark);
    settings.shadows = &map;
    const picture_t shadowed = render(renderer, scene, camera, settings);
    // the floor looks straight up and mirrors next to nothing, so it looks the same when the environment turns. the light and
    // its shadow stay where they are
    settings.environment_turn = 1.1f;
    CHECK(picture_difference(render(renderer, scene, camera, settings), shadowed) <= 1, "pbr shadow: it changes when the environment turns");
    int in_light = 0, in_shadow = 0, between = 0, wrong = 0;
    for (size_t p = 0; p < shadowed.color.size(); ++p) {
        if (shadowed.depth[p] == INFINITY) continue;
        if (shadowed.color[p] == bright.color[p]) {
            ++in_light;
        } else if (shadowed.color[p] == without.color[p]) {
            ++in_shadow;
        } else {
            ++between;
            for (const int shift : {0, 8, 16}) wrong += channel(shadowed.color[p], shift) > channel(bright.color[p], shift) || channel(shadowed.color[p], shift) < channel(without.color[p], shift);
        }
    }
    CHECK(in_light > 2000 && in_shadow > 150 && between < in_shadow && wrong == 0, "pbr shadow: %d pixels in the light, %d in the shadow, %d in between, %d wrong", in_light,
          in_shadow, between, wrong);
}

/**
 * @brief both sides of a surface are lit alike, exposure brightens, msaa leaves the inside of triangles as it is, and
 *        surfaces out of range don't break anything
 */
void test_settings() {
    renderer_t renderer(2);
    camera_t camera = test_camera();
    mesh_t sphere = make_sphere(nullptr);
    sphere.uniform_rgb = {0.5f, 0.5f, 0.5f};
    render_settings_t settings = pbr_settings();
    const picture_t normal = render(renderer, sphere, camera, settings);

    // wound the other way round and with normals that point in, it is seen from its back side
    mesh_t inside_out = sphere;
    for (size_t t = 0; t < inside_out.triangle_count(); ++t) std::swap(inside_out.indexes[t * 3 + 1], inside_out.indexes[t * 3 + 2]);
    for (vec3f_t &n : inside_out.normals) n = {-n.x, -n.y, -n.z};
    CHECK(picture_difference(render(renderer, inside_out, camera, settings), normal) <= 1, "pbr: the back side is lit differently");

    settings.exposure = 0.5f;
    const picture_t dark = render(renderer, sphere, camera, settings);
    settings.exposure = 1.0f;
    settings.environment_brightness = 0.5f;
    CHECK(picture_difference(render(renderer, sphere, camera, settings), dark) == 0, "pbr: half the exposure isn't like half the light");
    size_t brighter = 0;
    for (size_t p = 0; p < dark.color.size(); ++p) brighter += channel(dark.color[p], 8) > channel(normal.color[p], 8);
    CHECK(brighter == 0 && picture_difference(dark, normal) > 30, "pbr: %zu pixels got brighter with less exposure", brighter);
    settings.environment_brightness = 1.0f;

    // msaa: pixels that are covered completely keep their color
    settings.msaa = 4;
    const picture_t smooth = render(renderer, sphere, camera, settings);
    int inside = 0, changed = 0;
    for (uint32_t y = 1; y + 1 < H; ++y) {
        for (uint32_t x = 1; x + 1 < W; ++x) {
            bool covered = true;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) covered = covered && normal.depth[(y + static_cast<uint32_t>(dy)) * W + x + static_cast<uint32_t>(dx)] != INFINITY;
            }
            if (!covered) continue;
            ++inside;
            changed += color_difference(smooth.color[static_cast<size_t>(y) * W + x], normal.color[static_cast<size_t>(y) * W + x]) > 2;
        }
    }
    CHECK(inside > 3000 && changed == 0, "pbr: msaa changes %d of %d pixels inside of the sphere", changed, inside);
    settings.msaa = 1;

    // numbers no surface has: they count as the closest one that makes sense, textures that aren't there as none
    const float nan = std::numeric_limits<float>::quiet_NaN();
    mesh_t limits = sphere, broken = sphere;
    limits.surfaces = {surface_t{0.0f, 1.0f, {0.0f, 0.0f, 0.0f}, -1, -1}};
    broken.surfaces = {surface_t{nan, 7.0f, {0.0f, 0.0f, 0.0f}, 5, 99}};
    CHECK(picture_difference(render(renderer, broken, camera, settings), render(renderer, limits, camera, settings)) == 0, "pbr: a broken surface isn't clamped");
    for (const bool uniform : {true, false}) {
        limits.uniform_color = broken.uniform_color = uniform;
        limits.uniform_rgb = {1.0f, 0.0f, 0.0f};
        broken.uniform_rgb = {30.0f, -2.0f, nan};
        std::fill(limits.colors.begin(), limits.colors.end(), limits.uniform_rgb);
        std::fill(broken.colors.begin(), broken.colors.end(), broken.uniform_rgb);
        CHECK(picture_difference(render(renderer, broken, camera, settings), render(renderer, limits, camera, settings)) == 0,
              "pbr: a color no surface has isn't clamped, uniform %d", uniform);
    }
    broken.uniform_color = true;
    broken.uniform_rgb = sphere.uniform_rgb;
    broken.surfaces.clear();
    broken.triangle_surfaces.assign(broken.triangle_count(), 1000000);
    CHECK(picture_difference(render(renderer, broken, camera, settings), normal) == 0, "pbr: a mesh without surfaces should have the default one");
    const environment_t empty;
    settings.environment = &empty;
    CHECK(picture_difference(render(renderer, sphere, camera, settings), normal) == 0, "pbr: an empty environment should count as none");
}

// ---- pixels that wait for others ----

/**
 * @brief lanes come out in the order they went in, 8 at a time, and those that aren't there yet repeat others
 */
void test_lane_collector() {
    std::mt19937 rng(11);
    openrast::simd::lane_collector_t<2> collector;
    std::vector<float> in, out;
    size_t wrong = 0, strange = 0;
    float next = 1.0f;
    const auto take = [&](const int count) {
        alignas(32) float lanes[2][8];
        for (int i = 0; i < 2; ++i) _mm256_store_ps(lanes[i], collector.lanes[i]);
        for (int k = 0; k < 8; ++k) {
            // the second number always belongs to the first one
            strange += lanes[1][k] != -lanes[0][k] || std::find(in.begin(), in.end(), lanes[0][k]) == in.end();
            if (k < count) out.push_back(lanes[0][k]);
        }
    };
    for (uint32_t i = 0; i < 2000; ++i) {
        // every mask at least once, the others at random
        const uint32_t mask = i < 255 ? i + 1 : 1 + static_cast<uint32_t>(rng() % 255);
        alignas(32) float v[8];
        for (int k = 0; k < 8; ++k) {
            v[k] = next++;
            if (mask >> k & 1) in.push_back(v[k]);
        }
        const __m256 numbers = _mm256_load_ps(v);
        const __m256 both[2] = {numbers, _mm256_sub_ps(_mm256_setzero_ps(), numbers)};
        collector.add(both, mask);
        if (collector.count >= 8) {
            take(8);
            collector.next();
        }
        wrong += static_cast<size_t>(collector.count) != in.size() - out.size() || collector.count >= 8;
    }
    take(collector.count);
    CHECK(wrong == 0 && in == out, "lane collector: %zu of %zu numbers came out, the count was wrong %zu times", out.size(), in.size(), wrong);
    CHECK(strange == 0, "lane collector: %zu lanes hold what never went in", strange);
}

/**
 * @brief small triangles next to and on top of each other look the same whether they are drawn together, where their pixels
 *        get shaded with those of others, or one after the other
 */
void test_small_triangles() {
    material_library_t library;
    library.materials.resize(1);
    library.materials[0].image = 0;
    library.materials[0].normal_image = 1;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> random(0.0f, 1.0f);
    const auto noise = [&](const uint32_t least, const uint32_t range, const uint32_t alpha) {
        image_t image;
        image.width = image.height = 16;
        for (int i = 0; i < 256; ++i) {
            const auto one = [&](const uint32_t from, const uint32_t values) { return from + static_cast<uint32_t>(rng() % values); };
            const uint32_t red = one(least, range), green = one(least, range), blue = one(least, range);
            image.pixels.push_back(one(alpha, 256 - alpha) << 24 | red << 16 | green << 8 | blue);
        }
        return image;
    };
    library.images.push_back(noise(40, 200, 0));
    library.images.push_back(noise(100, 56, 255));
    mesh_t mesh = make_sphere(&library);
    CHECK(mesh.textured() && mesh.normal_mapped() && mesh.textures.size() >= 3, "small triangles: the sphere has no texture or normal map");
    // a cloud of them, with three different materials. always 4 small ones and a big one are at the same place, each a bit
    // closer to the camera: the same pixel waits twice, or gets covered while it does. for that the big one begins, at its
    // upper edge, where the small ones are
    const camera_t camera = test_camera();
    const vec3f_t eye = to_float(view_t(camera, W, H).eye());
    const size_t count = 1200;
    vec3f_t middle = {0.0f, 0.0f, 0.0f};
    mesh.positions.clear(), mesh.normals.clear(), mesh.uvs.clear(), mesh.colors.clear(), mesh.tangents.clear(), mesh.indexes.clear();
    mesh.face_normals.clear(), mesh.face_colors.clear(), mesh.triangle_textures.clear(), mesh.triangle_normal_maps.clear(), mesh.triangle_surfaces.clear();
    for (size_t t = 0; t < count; ++t) {
        const float size = 0.02f + 0.2f * std::pow(random(rng), 4.0f);
        const auto around = [&](const float r) -> vec3f_t { return {r * (2.0f * random(rng) - 1.0f), r * (2.0f * random(rng) - 1.0f), r * (2.0f * random(rng) - 1.0f)}; };
        const vec3f_t closer = vec3f_normalize(vec3f_sub(eye, middle));
        middle = t % 5 == 0 ? around(0.9f) : vec3f_add(middle, {0.05f * closer.x, 0.05f * closer.y, 0.05f * closer.z});
        vec3f_t c[3] = {vec3f_add(middle, around(size)), vec3f_add(middle, around(size)), vec3f_add(middle, around(size))};
        if (t % 5 == 4) {
            const vec3f_t right = vec3f_normalize(vec3f_cross({0.0f, 1.0f, 0.0f}, closer)), up = vec3f_cross(closer, right);
            for (int k = 0; k < 3; ++k) {
                const float x = 0.25f * static_cast<float>(k - 1), y = k == 1 ? -0.3f : 0.01f;
                c[k] = vec3f_add(middle, {x * right.x + y * up.x, x * right.y + y * up.y, x * right.z + y * up.z});
            }
        }
        for (const vec3f_t &p : c) {
            const vec3f_t normal = vec3f_normalize(vec3f_add(vec3f_normalize(vec3f_cross(vec3f_sub(c[1], c[0]), vec3f_sub(c[2], c[0]))), around(0.4f)));
            const vec3f_t along = vec3f_normalize(vec3f_cross(normal, {0.3f, 0.9f, 0.2f}));
            mesh.positions.push_back(p);
            mesh.normals.push_back(normal);
            mesh.tangents.push_back({along.x, along.y, along.z, random(rng) < 0.5f ? -1.0f : 1.0f});
            mesh.uvs.push_back({3.0f * random(rng), 3.0f * random(rng)});
            mesh.colors.push_back({random(rng), random(rng), random(rng)});
            mesh.indexes.push_back(static_cast<uint32_t>(mesh.indexes.size()));
        }
        // the three corners need the same handedness
        for (size_t k = 0; k < 2; ++k) mesh.tangents[t * 3 + k].w = mesh.tangents[t * 3 + 2].w;
        mesh.face_normals.push_back(vec3f_normalize(vec3f_cross(vec3f_sub(c[1], c[0]), vec3f_sub(c[2], c[0]))));
        mesh.face_colors.push_back({1.0f, 1.0f, 1.0f});
        const bool other = t % 5 == 0 || rng() % 8 == 0;
        mesh.triangle_textures.push_back(other ? static_cast<uint32_t>(rng() % 2) : mesh.triangle_textures.back());
        mesh.triangle_normal_maps.push_back(2);
        mesh.triangle_surfaces.push_back(other ? static_cast<uint32_t>(rng() % 3) : mesh.triangle_surfaces.back());
    }
    mesh.uniform_color = false;
    mesh.surfaces = {surface_t{0.0f, 0.4f, {0.0f, 0.0f, 0.0f}, -1, -1}, surface_t{1.0f, 0.2f, {0.0f, 0.0f, 0.0f}, -1, -1}, surface_t{0.5f, 0.8f, {0.2f, 0.1f, 0.0f}, 1, -1}};

    renderer_t renderer(3), alone(1);
    render_settings_t settings = pbr_settings();
    settings.lighting = lighting_preset(LIGHTING_STUDIO);
    for (const bool textures : {true, false}) {
        for (const bool colors : {true, false}) {
            for (const uint8_t msaa : {uint8_t{1}, uint8_t{4}}) {
                mesh_t drawn = mesh;
                if (textures) {
                    drawn.textures[1].alpha_cutoff = 0.3f; // with holes
                } else {
                    drawn.uvs.clear(), drawn.tangents.clear(), drawn.triangle_textures.clear(), drawn.triangle_normal_maps.clear(), drawn.textures.clear();
                    drawn.surfaces[2].surface_map = -1;
                }
                drawn.uniform_color = !colors;
                drawn.uniform_rgb = {0.9f, 0.5f, 0.3f};
                settings.msaa = msaa;
                const picture_t together = render(renderer, drawn, camera, settings), same = render(alone, drawn, camera, settings);

                buffers_t buf(W, H);
                const mat4f_t model = mat4f_identity();
                mesh_t one = drawn;
                for (size_t t = 0; t < count; ++t) {
                    // the same corners, but only one of the triangles
                    one.indexes.assign(drawn.indexes.begin() + static_cast<ptrdiff_t>(t) * 3, drawn.indexes.begin() + static_cast<ptrdiff_t>(t) * 3 + 3);
                    one.face_normals = {drawn.face_normals[t]};
                    one.face_colors = {drawn.face_colors[t]};
                    one.triangle_surfaces = {drawn.triangle_surfaces[t]};
                    if (textures) one.triangle_textures = {drawn.triangle_textures[t]}, one.triangle_normal_maps = {drawn.triangle_normal_maps[t]};
                    alone.render_mesh(buf.fb, buf.db, &one, &model, &camera, &settings, t == 0 ? &BACKGROUND : nullptr);
                }
                size_t covered = 0, other = 0, threads = 0;
                for (size_t p = 0; p < size_t{W} * H; ++p) {
                    covered += buf.fb->buffer[p] != BACKGROUND;
                    other += buf.fb->buffer[p] != together.color[p];
                    threads += same.color[p] != together.color[p];
                }
                CHECK(covered > 3500 && other == 0 && threads == 0, "small triangles, %s, %s, msaa %d: of %zu pixels %zu look different on their own, %zu with one thread",
                      textures ? "textures" : "no textures", colors ? "vertex colors" : "one color", msaa, covered, other, threads);
            }
        }
    }
}

} // namespace

void run_pbr_tests() {
    test_srgb();
    test_tone_map();
    test_reflectance();
    test_against_reference();
    test_white_furnace();
    test_directions(W, H, 1, 0.0);
    test_directions(W, H, 4, 0.0);
    test_directions(23, 17, 1, 0.0);
    test_directions(W, H, 2, 2.3);
    test_directions(23, 17, 1, -0.8);
    test_same_picture();
    test_normal_map();
    test_lights_add_up();
    test_shadow();
    test_settings();
    test_lane_collector();
    test_small_triangles();
}
