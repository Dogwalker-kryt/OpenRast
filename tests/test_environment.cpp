/**
 * Tests for the light that comes from all around: the RGB9E5 colors, looking up directions in octahedral maps (also
 * across their edges), the blurred reflections and the light on dull surfaces against integrals in double, panoramas,
 * and the decoder for Radiance .hdr files.
 */

#include "../src/render/environment.hpp"
#include "../src/render/environment_sample.hpp"
#include "test_common.hpp"
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;

struct vec3d_t {
    double x, y, z;
};

vec3d_t operator+(const vec3d_t a, const vec3d_t b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
vec3d_t operator*(const vec3d_t a, const double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(const vec3d_t a, const vec3d_t b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
vec3d_t cross(const vec3d_t a, const vec3d_t b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
vec3d_t unit(const vec3d_t a) { return a * (1.0 / std::sqrt(dot(a, a))); }
vec3f_t to_float(const vec3d_t a) { return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)}; }
vec3d_t to_double(const vec3f_t a) { return {a.x, a.y, a.z}; }

/**
 * @brief the biggest difference of a channel
 */
double difference(const vec3d_t a, const vec3d_t b) {
    return std::max({std::fabs(a.x - b.x), std::fabs(a.y - b.y), std::fabs(a.z - b.z)});
}

vec3d_t random_direction(std::mt19937 &rng) {
    std::normal_distribution<double> normal;
    vec3d_t d;
    do {
        d = {normal(rng), normal(rng), normal(rng)};
    } while (dot(d, d) < 1e-6);
    return unit(d);
}

vec3d_t lane(const rgb8_t &c, const int i) {
    alignas(32) float r[8], g[8], b[8];
    _mm256_store_ps(r, c.r);
    _mm256_store_ps(g, c.g);
    _mm256_store_ps(b, c.b);
    return {r[i], g[i], b[i]};
}

vec3d_t reflection(const environment_t &environment, const vec3d_t d, const double roughness) {
    const vec3f_t f = to_float(d);
    return lane(environment_reflection(environment, _mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z),
                                       _mm256_set1_ps(static_cast<float>(roughness))), 5);
}

vec3d_t irradiance(const environment_t &environment, const vec3d_t n) {
    const vec3f_t f = to_float(n);
    return lane(environment_irradiance(environment, _mm256_set1_ps(f.x), _mm256_set1_ps(f.y), _mm256_set1_ps(f.z)), 2);
}

/**
 * @brief light that changes evenly from one side of the sphere to the other, which can be integrated on paper
 */
vec3f_t linear_radiance(const vec3f_t d) {
    return {1.0f + 0.5f * d.x, 1.0f + 0.5f * d.y, 1.0f + 0.5f * d.z};
}

void test_rgb9e5() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> exponent(-20.0f, 15.9f), share(0.0f, 1.0f);
    float worst = 0.0f;
    bool lanes_match = true;
    for (int i = 0; i < 20000; ++i) {
        const float biggest = std::exp2(exponent(rng));
        const vec3f_t c = {biggest, biggest * share(rng), biggest * share(rng)};
        const uint32_t packed = rgb9e5_pack(c);
        const vec3f_t back = rgb9e5_unpack(packed);
        // tiny colors have fewer bits left, the smallest step is 2^-24
        const float step = std::max(biggest / 512.0f, std::ldexp(1.0f, -25));
        worst = std::max({worst, std::fabs(back.x - c.x) / step, std::fabs(back.y - c.y) / step, std::fabs(back.z - c.z) / step});

        const vec3d_t eight = lane(rgb9e5_unpack8(_mm256_set1_epi32(static_cast<int>(packed))), i & 7);
        lanes_match &= eight.x == back.x && eight.y == back.y && eight.z == back.z;
    }
    CHECK(worst <= 1.0f, "rgb9e5: a channel is off by %.3f of half a step", worst);
    CHECK(lanes_match, "rgb9e5: 8 at a time unpack to other colors");

    // exactly what a texel holds comes back exactly
    for (const vec3f_t c : {vec3f_t{1.0f, 0.5f, 0.25f}, vec3f_t{511.0f, 1.0f, 0.0f}, vec3f_t{65408.0f, 128.0f, 0.0f}, vec3f_t{0.0f, 0.0f, 0.0f}}) {
        const vec3f_t back = rgb9e5_unpack(rgb9e5_pack(c));
        CHECK(back.x == c.x && back.y == c.y && back.z == c.z, "rgb9e5: %g %g %g became %g %g %g", c.x, c.y, c.z, back.x, back.y, back.z);
    }
    // the next bigger power of 2, the biggest channel rounds up to it
    const vec3f_t rounded = rgb9e5_unpack(rgb9e5_pack({1.9999f, 0.0f, 0.0f}));
    CHECK(rounded.x == 2.0f, "rgb9e5: 1.9999 became %g", rounded.x);

    const vec3f_t clamped = rgb9e5_unpack(rgb9e5_pack({INFINITY, -1.0f, NAN}));
    CHECK(clamped.x == 65408.0f && clamped.y == 0.0f && clamped.z == 0.0f, "rgb9e5: infinite, negative and nan became %g %g %g",
          clamped.x, clamped.y, clamped.z);
}

/**
 * @brief every direction finds its own color, also where the square's edges meet and at both poles
 */
void test_octahedral_lookup() {
    const environment_t environment = environment_build(linear_radiance);
    CHECK(environment.reflections.levels == ENVIRONMENT_LEVELS && environment.irradiance.levels == 1, "environment: %d and %d levels",
          environment.reflections.levels, environment.irradiance.levels);

    std::mt19937 rng(12);
    std::vector<vec3d_t> directions = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int i = 0; i < 4000; ++i) {
        vec3d_t d = random_direction(rng);
        directions.push_back(d);
        // the edges of the square are the 4 quarter circles from the equator down to y = -1
        d.y = -std::fabs(d.y);
        directions.push_back(unit({d.x, d.y, 0.0}));
        directions.push_back(unit({0.0, d.y, d.z}));
        // right next to the lower pole, where all of the corners meet
        directions.push_back(unit({d.x * 0.01, -1.0, d.z * 0.01}));
    }

    double worst_sharp = 0.0, worst_dull = 0.0;
    vec3d_t at{};
    for (const vec3d_t d : directions) {
        const double error = difference(reflection(environment, d, 0.0), to_double(linear_radiance(to_float(d))));
        if (error > worst_sharp) {
            worst_sharp = error;
            at = d;
        }
        // the light on a dull surface: the cosine lobe has 2/3 of its weight times the cosine in its middle
        const vec3d_t dull = vec3d_t{1, 1, 1} + d * (0.5 * 2.0 / 3.0);
        worst_dull = std::max(worst_dull, difference(irradiance(environment, d), dull));
    }
    // a texel is 1/128 of the way from the middle to an edge, the colors have steps of 1/256
    CHECK(worst_sharp < 0.004, "environment: a direction finds a color off by %.5f, at %.4f %.4f %.4f", worst_sharp, at.x, at.y, at.z);
    CHECK(worst_dull < 0.008, "environment: the light on a dull surface is off by %.5f", worst_dull);

    // the lanes don't mix
    alignas(32) float x[8], y[8], z[8], roughness[8];
    vec3d_t d[8];
    for (int i = 0; i < 8; ++i) {
        d[i] = random_direction(rng);
        x[i] = static_cast<float>(d[i].x);
        y[i] = static_cast<float>(d[i].y);
        z[i] = static_cast<float>(d[i].z);
        roughness[i] = static_cast<float>(i) / 7.0f;
    }
    const rgb8_t eight = environment_reflection(environment, _mm256_load_ps(x), _mm256_load_ps(y), _mm256_load_ps(z), _mm256_load_ps(roughness));
    double worst_lane = 0.0;
    for (int i = 0; i < 8; ++i) worst_lane = std::max(worst_lane, difference(lane(eight, i), reflection(environment, d[i], roughness[i])));
    CHECK(worst_lane == 0.0, "environment: 8 directions at once give other colors, off by %g", worst_lane);

    // the length doesn't matter, and nothing that isn't a direction reads outside the map
    const vec3d_t some = unit({0.3, -0.5, 0.8});
    CHECK(difference(reflection(environment, some * 1e-3, 0.3), reflection(environment, some, 0.3)) < 1e-4, "environment: a short direction finds another color");
    for (const vec3d_t broken : {vec3d_t{0, 0, 0}, vec3d_t{NAN, 1, 0}, vec3d_t{0, NAN, 0}, vec3d_t{INFINITY, 0, 1}, vec3d_t{NAN, NAN, NAN}}) {
        for (const double rough : {0.0, 0.5, 1.0, 7.0, -1.0, static_cast<double>(NAN)}) {
            const vec3d_t c = reflection(environment, broken, rough) + irradiance(environment, broken);
            CHECK(c.x >= 0.0 && c.x <= 3.1, "environment: a direction that is none found %g", c.x);
        }
    }
}

/**
 * @brief light from all around that is the same everywhere stays the same however it is blurred, at every size
 */
void test_constant_environment() {
    std::mt19937 rng(13);
    for (const int size : {1, 16, 64, 100, 512}) {
        const environment_t environment = environment_build([](vec3f_t) { return vec3f_t{0.75f, 3.0f, 0.0f}; }, size);
        int expected = 16;
        while (expected * 2 <= size) expected *= 2;
        CHECK(environment.reflections.level_size[0] == expected, "environment: size %d gave %d texels", size, environment.reflections.level_size[0]);
        double worst = 0.0;
        for (int i = 0; i < 500; ++i) {
            const vec3d_t d = random_direction(rng);
            for (const double roughness : {0.0, 0.1, 0.35, 0.7, 1.0}) {
                worst = std::max(worst, difference(reflection(environment, d, roughness), {0.75, 3.0, 0.0}));
            }
            worst = std::max(worst, difference(irradiance(environment, d), {0.75, 3.0, 0.0}));
        }
        // 3.0 is 384 steps of 1/128
        CHECK(worst <= 0.5 / 128.0, "environment: the same light from everywhere comes back off by %.5f at size %d", worst, size);
    }
}

/**
 * @brief what a surface of this roughness reflects when it is seen straight on: the light around n weighted with the
 *        GGX distribution of its microfacets, integrated in many small steps
 */
vec3d_t reference_reflection(const vec3d_t n, const double roughness, const int steps) {
    const vec3d_t t = unit(std::fabs(n.y) < 0.9 ? vec3d_t{n.z, 0, -n.x} : vec3d_t{0, -n.z, n.y});
    const vec3d_t b = cross(n, t);
    const double a2 = std::pow(roughness, 4.0);
    vec3d_t sum = {0, 0, 0};
    double total = 0.0;
    for (int i = 0; i < steps; ++i) {
        // steps that all have the same share of the microfacets
        const double u = (i + 0.5) / steps;
        const double cos2 = (1.0 - u) / (1.0 + (a2 - 1.0) * u);
        const double up = 2.0 * cos2 - 1.0;
        if (up <= 0.0) continue;
        const double out = std::sqrt(1.0 - up * up);
        for (int j = 0; j < steps; ++j) {
            const double turn = 2.0 * PI * (j + 0.5) / steps;
            const vec3d_t d = t * (out * std::cos(turn)) + b * (out * std::sin(turn)) + n * up;
            sum = sum + to_double(environment_studio_radiance(to_float(d))) * up;
            total += up;
        }
    }
    return sum * (1.0 / total);
}

vec3d_t reference_irradiance(const vec3d_t n, const int steps) {
    const vec3d_t t = unit(std::fabs(n.y) < 0.9 ? vec3d_t{n.z, 0, -n.x} : vec3d_t{0, -n.z, n.y});
    const vec3d_t b = cross(n, t);
    vec3d_t sum = {0, 0, 0};
    for (int i = 0; i < steps; ++i) {
        const double u = (i + 0.5) / steps, out = std::sqrt(u), up = std::sqrt(1.0 - u);
        for (int j = 0; j < steps; ++j) {
            const double turn = 2.0 * PI * (j + 0.5) / steps;
            sum = sum + to_double(environment_studio_radiance(to_float(t * (out * std::cos(turn)) + b * (out * std::sin(turn)) + n * up)));
        }
    }
    return sum * (1.0 / (static_cast<double>(steps) * steps));
}

/**
 * @brief the built-in studio, with its lights and their edges, against the integrals
 */
void test_studio() {
    const environment_t &studio = environment_studio();
    CHECK(!studio.empty() && &studio == &environment_studio(), "studio: it should be there, and only once");
    CHECK(environment_t{}.empty(), "an environment nobody built should be empty");

    std::mt19937 rng(14);
    std::vector<vec3d_t> directions;
    for (int i = 0; i < 24; ++i) directions.push_back(random_direction(rng));
    // into the lights, where it is brightest
    directions.push_back(unit({-0.75, 0.75, 0.65}));
    directions.push_back(unit({1.0, 0.25, 0.45}));
    directions.push_back(unit({0.35, 0.45, -1.0}));
    directions.push_back({0, -1, 0});

    for (int k = 1; k < ENVIRONMENT_LEVELS; ++k) {
        const double roughness = static_cast<double>(k) / (ENVIRONMENT_LEVELS - 1);
        double worst = 0.0, sum = 0.0;
        for (const vec3d_t d : directions) {
            // the lamps are 8 times as bright as white, there it is the share of the light that matters
            const vec3d_t expected = reference_reflection(d, roughness, 200);
            const double error = difference(reflection(studio, d, roughness), expected) / std::max({1.0, expected.x, expected.y, expected.z});
            worst = std::max(worst, error);
            sum += error;
        }
        CHECK(worst < 0.03 && sum / static_cast<double>(directions.size()) < 0.01, "studio: reflections at roughness %.1f are off by %.4f, %.4f on average",
              roughness, worst, sum / static_cast<double>(directions.size()));
    }

    double worst = 0.0;
    for (const vec3d_t d : directions) worst = std::max(worst, difference(irradiance(studio, d), reference_irradiance(d, 200)));
    CHECK(worst < 0.01, "studio: the light on a dull surface is off by %.4f", worst);
}

/**
 * @brief packs a color into an RGBE pixel, like the files have it
 */
uint32_t rgbe(const float r, const float g, const float b) {
    const float biggest = std::max({r, g, b});
    if (biggest < 1e-30f) return 0;
    int exponent;
    const float scale = std::frexp(biggest, &exponent) * 256.0f / biggest;
    return (static_cast<uint32_t>(r * scale) << 24) | (static_cast<uint32_t>(g * scale) << 16) | (static_cast<uint32_t>(b * scale) << 8) |
           static_cast<uint32_t>(exponent + 128);
}

/**
 * @brief a panorama whose colors say which direction they are: what is ahead, on the right and above ends up there
 */
void test_panorama() {
    hdr_image_t panorama;
    panorama.width = 256;
    panorama.height = 128;
    for (uint32_t y = 0; y < panorama.height; ++y) {
        for (uint32_t x = 0; x < panorama.width; ++x) {
            // the middle is ahead (-z), a quarter further right is on the right (+x), the top row is up
            const double turn = ((x + 0.5) / panorama.width - 0.5) * 2.0 * PI, down = (y + 0.5) / panorama.height * PI;
            const vec3f_t d = to_float({std::sin(down) * std::sin(turn), std::cos(down), -std::sin(down) * std::cos(turn)});
            const vec3f_t c = linear_radiance(d);
            panorama.pixels.push_back(rgbe(c.x, c.y, c.z));
        }
    }
    const environment_t environment = environment_from_panorama(panorama, 128);
    std::mt19937 rng(15);
    double worst = 0.0;
    for (int i = 0; i < 4000; ++i) {
        vec3d_t d = random_direction(rng);
        // half of them where its left and right edge meet
        if (i & 1) d = unit({d.x * 0.02, d.y, std::fabs(d.z)});
        // the pixels only have 8 bits, cut off: they are up to 1/128 darker, half of that on average
        const vec3d_t darker = reflection(environment, d, 0.0) + vec3d_t{1, 1, 1} * (0.5 / 128.0);
        worst = std::max(worst, difference(darker, to_double(linear_radiance(to_float(d)))));
    }
    CHECK(worst < 0.013, "panorama: a direction finds a color off by %.5f", worst);

    // a single bright pixel, a small sun, still counts in the light on a dull surface: brightness times solid angle
    hdr_image_t sun;
    sun.width = 1024;
    sun.height = 512;
    sun.pixels.assign(static_cast<size_t>(sun.width) * sun.height, 0);
    sun.pixels[static_cast<size_t>(160) * sun.width + 300] = rgbe(65000.0f, 65000.0f, 65000.0f);
    const environment_t sunny = environment_from_panorama(sun, 256);
    const double turn = (300.5 / 1024.0 - 0.5) * 2.0 * PI, down = 160.5 / 512.0 * PI;
    const vec3d_t to_sun = {std::sin(down) * std::sin(turn), std::cos(down), -std::sin(down) * std::cos(turn)};
    const double solid_angle = 2.0 * PI / 1024.0 * PI / 512.0 * std::sin(down);
    const double expected = 65000.0 * solid_angle / PI;
    const double facing = irradiance(sunny, to_sun).x;
    const double behind = irradiance(sunny, to_sun * -1.0).x;
    CHECK(std::fabs(facing / expected - 1.0) < 0.05, "panorama: a sun of one pixel gives %.4f, expected %.4f", facing, expected);
    CHECK(behind < 0.002 * expected, "panorama: a surface gets %.4f from a sun behind it", behind);
}

void append(std::vector<uint8_t> *bytes, const std::string &text) {
    bytes->insert(bytes->end(), text.begin(), text.end());
}

void append_pixel(std::vector<uint8_t> *bytes, const uint32_t p) {
    for (int shift = 24; shift >= 0; shift -= 8) bytes->push_back(static_cast<uint8_t>(p >> shift));
}

enum hdr_coding_t { HDR_RAW, HDR_OLD_RUNS, HDR_NEW_RUNS };

/**
 * @brief writes the pixels as a .hdr file
 * @param resolution "-Y" or "+Y" with "+X" or "-X", which way the rows and the pixels in them go
 */
std::vector<uint8_t> write_hdr(const hdr_image_t &image, const hdr_coding_t coding, const char *y_axis, const char *x_axis) {
    std::vector<uint8_t> out;
    append(&out, "#?RADIANCE\n# made by a test\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n");
    append(&out, std::string(y_axis) + " " + std::to_string(image.height) + " " + x_axis + " " + std::to_string(image.width) + "\n");
    for (uint32_t row = 0; row < image.height; ++row) {
        std::vector<uint32_t> pixels(image.width);
        const uint32_t y = y_axis[0] == '-' ? row : image.height - 1 - row;
        for (uint32_t x = 0; x < image.width; ++x) pixels[x] = image.pixels[static_cast<size_t>(y) * image.width + (x_axis[0] == '+' ? x : image.width - 1 - x)];

        if (coding == HDR_RAW) {
            for (const uint32_t p : pixels) append_pixel(&out, p);
        } else if (coding == HDR_OLD_RUNS) {
            for (uint32_t x = 0; x < image.width;) {
                append_pixel(&out, pixels[x]);
                uint32_t same = 1;
                while (x + same < image.width && pixels[x + same] == pixels[x]) ++same;
                // how often the pixel comes again, its lowest byte first
                for (uint32_t again = same - 1; again > 0; again >>= 8) append_pixel(&out, 0x01010100u | (again & 0xFF));
                x += same;
            }
        } else {
            for (const uint32_t header : {2u, 2u, image.width >> 8, image.width & 0xFF}) out.push_back(static_cast<uint8_t>(header));
            for (int shift = 24; shift >= 0; shift -= 8) {
                const auto byte = [&](const uint32_t x) { return static_cast<uint8_t>(pixels[x] >> shift); };
                for (uint32_t x = 0; x < image.width;) {
                    uint32_t same = 1;
                    while (same < 127 && x + same < image.width && byte(x + same) == byte(x)) ++same;
                    if (same >= 3) {
                        out.push_back(static_cast<uint8_t>(128 + same));
                        out.push_back(byte(x));
                        x += same;
                        continue;
                    }
                    const uint32_t count = std::min(image.width - x, 5u);
                    out.push_back(static_cast<uint8_t>(count));
                    for (uint32_t i = 0; i < count; ++i) out.push_back(byte(x + i));
                    x += count;
                }
            }
        }
    }
    return out;
}

/**
 * @brief a picture with noise and long runs of one color
 */
hdr_image_t runs_and_noise(const uint32_t width, const uint32_t height, const uint32_t seed) {
    std::mt19937 rng(seed);
    hdr_image_t image;
    image.width = width;
    image.height = height;
    while (image.pixels.size() < static_cast<size_t>(width) * height) {
        // the first byte is never 0 to 3, so no pixel looks like a run or like the start of a row
        const uint32_t color = static_cast<uint32_t>(rng()) | 0x80000000u;
        const size_t run = (rng() & 3) == 0 ? rng() % 700 : 1;
        for (size_t i = 0; i < run && image.pixels.size() < static_cast<size_t>(width) * height; ++i) image.pixels.push_back(color);
    }
    return image;
}

void test_hdr_decode() {
    std::string error;
    hdr_image_t decoded;
    for (const uint32_t width : {1u, 7u, 8u, 300u, 2000u}) {
        const hdr_image_t image = runs_and_noise(width, 9, width);
        for (const hdr_coding_t coding : {HDR_RAW, HDR_OLD_RUNS, HDR_NEW_RUNS}) {
            if (coding == HDR_NEW_RUNS && width < 8) continue; // too narrow for it
            for (const char *y_axis : {"-Y", "+Y"}) {
                for (const char *x_axis : {"+X", "-X"}) {
                    const std::vector<uint8_t> file = write_hdr(image, coding, y_axis, x_axis);
                    error.clear();
                    const bool ok = hdr_decode(file.data(), file.size(), &decoded, &error);
                    CHECK(ok && decoded.width == image.width && decoded.height == image.height && decoded.pixels == image.pixels,
                          "hdr: %u wide, coding %d, %s %s: %s", width, coding, y_axis, x_axis, ok ? "wrong pixels" : error.c_str());
                }
            }
        }
    }

    // cut off anywhere it is an error, and never reads past its end (the sanitizers would tell)
    const hdr_image_t image = runs_and_noise(40, 4, 99);
    for (const hdr_coding_t coding : {HDR_RAW, HDR_OLD_RUNS, HDR_NEW_RUNS}) {
        const std::vector<uint8_t> file = write_hdr(image, coding, "-Y", "+X");
        int accepted = 0;
        for (size_t size = 0; size < file.size(); ++size) {
            const std::vector<uint8_t> part(file.begin(), file.begin() + static_cast<ptrdiff_t>(size));
            accepted += hdr_decode(part.data(), part.size(), &decoded, &error);
        }
        CHECK(accepted == 0, "hdr: coding %d, %d files that were cut off got decoded", coding, accepted);
    }

    const auto rejects = [&](const std::string &text, const char *why) {
        error.clear();
        const std::vector<uint8_t> bytes(text.begin(), text.end());
        CHECK(!hdr_decode(bytes.data(), bytes.size(), &decoded, &error) && error.find(why) != std::string::npos, "hdr: expected \"%s\", got \"%s\"",
              why, error.c_str());
    };
    const std::string head = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n";
    const std::string pixels(400, '\x40');
    rejects("P6\n1 1\n255\nabc", "not a Radiance");
    rejects("#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n" + pixels, "other colors");
    rejects("#?RADIANCE\n\n-Y 1 +X 1\n" + pixels, "FORMAT");
    rejects(head + "+X 1 -Y 1\n" + pixels, "columns");
    rejects(head + "-Y 1 -Y 1\n" + pixels, "columns");
    rejects(head + "-Y 0 +X 1\n" + pixels, "empty or too big");
    rejects(head + "-Y 20000 +X 1\n" + pixels, "too big");
    rejects(head + "-Y 99999999999999999999 +X 1\n" + pixels, "resolution");
    rejects(head + "-Y +X 1\n" + pixels, "resolution");
    rejects(head + "-Y 16384 +X 16384\n" + pixels, "too big");
    rejects(head + "-Y 1000 +X 8000\n" + pixels, "truncated");
    // a run before the first pixel, one that is too long, a row of another width
    rejects(head + "-Y 1 +X 8\n" + std::string("\1\1\1\5", 4) + pixels, "broken");
    rejects(head + "-Y 1 +X 8\n" + std::string("\x40\x40\x40\x80\1\1\1\x20", 8) + pixels, "broken");
    rejects(head + "-Y 1 +X 8\n" + std::string("\2\2\0\x9", 4) + pixels, "another width");
    rejects(head + "-Y 1 +X 8\n" + std::string("\2\2\0\x8\xFF\x40", 6) + pixels, "broken");
    rejects(head + "-Y 1 +X 8\n" + std::string("\2\2\0\x8\0", 5) + pixels, "broken");

    // windows line ends, and no error text wanted
    const std::string windows = "#?RGBE\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n-Y 1 +X 2\r\nabcdefgh";
    CHECK(hdr_decode(reinterpret_cast<const uint8_t *>(windows.data()), windows.size(), &decoded, nullptr) && decoded.pixels.size() == 2 &&
              decoded.pixels[1] == 0x65666768u,
          "hdr: a file with windows line ends");
    CHECK(!hdr_decode(nullptr, 0, &decoded, nullptr), "hdr: nothing at all got decoded");
}

void test_environment_load() {
    char path[] = "/tmp/openrast_test_XXXXXX";
    const int file = mkstemp(path);
    CHECK(file >= 0, "hdr: no temporary file");
    if (file < 0) return;

    // everything as bright as 0.5
    hdr_image_t gray;
    gray.width = 16;
    gray.height = 8;
    gray.pixels.assign(static_cast<size_t>(gray.width) * gray.height, rgbe(0.5f, 0.5f, 0.5f));
    const std::vector<uint8_t> bytes = write_hdr(gray, HDR_NEW_RUNS, "-Y", "+X");
    const bool written = write(file, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    close(file);
    CHECK(written, "hdr: can't write a temporary file");

    environment_t environment;
    std::string error;
    CHECK(environment_load(path, &environment, &error), "environment_load: %s", error.c_str());
    if (!environment.empty()) {
        CHECK(difference(reflection(environment, {0, 0, -1}, 0.4), {0.5, 0.5, 0.5}) < 1e-3, "environment_load: another brightness");
    }

    // what is there already stays when a file is broken
    CHECK(truncate(path, 50) == 0, "hdr: can't shorten the file");
    error.clear();
    CHECK(!environment_load(path, &environment, &error) && !error.empty() && !environment.empty(), "environment_load: a broken file");
    unlink(path);
    error.clear();
    CHECK(!environment_load(path, &environment, &error) && !error.empty(), "environment_load: a missing file");
}

} // namespace

void run_environment_tests() {
    test_rgb9e5();
    test_octahedral_lookup();
    test_constant_environment();
    test_studio();
    test_panorama();
    test_hdr_decode();
    test_environment_load();
}
