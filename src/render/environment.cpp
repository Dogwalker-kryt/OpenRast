/**
 * @file
 * @brief builds environments: the octahedral maps, blurring them for every roughness, and the built-in studio
 */

#include "environment.hpp"
#include "environment_sample.hpp"
#include "material.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <new>

namespace openrast {

namespace {

constexpr float PI = 3.14159265358979f;

/**
 * @brief the direction of a place in an octahedral map, the way back from octahedral_uv()
 */
vec3f_t octahedral_direction(const float u, const float v) {
    const float px = u * 2.0f - 1.0f, pz = v * 2.0f - 1.0f;
    const float y = 1.0f - std::fabs(px) - std::fabs(pz);
    if (y >= 0.0f) return vec3f_normalize({px, y, pz});
    return vec3f_normalize({std::copysign(1.0f - std::fabs(pz), px), y, std::copysign(1.0f - std::fabs(px), pz)});
}

/**
 * @brief adds a level of size x size colors to map, with its border
 */
void add_level(octahedral_map_t *map, const std::vector<vec3f_t> &colors, const int size) {
    map->level_size[map->levels] = size;
    map->level_offset[map->levels] = static_cast<int32_t>(map->texels.size());
    ++map->levels;
    for (int j = -1; j <= size; ++j) {
        for (int i = -1; i <= size; ++i) {
            // the sphere goes on past an edge at the same edge, mirrored along it
            int x = i, y = j;
            if (x < 0 || x == size) {
                x = std::clamp(x, 0, size - 1);
                y = size - 1 - y;
            }
            if (y < 0 || y == size) {
                y = std::clamp(y, 0, size - 1);
                x = size - 1 - x;
            }
            map->texels.push_back(rgb9e5_pack(colors[static_cast<size_t>(y) * size + x]));
        }
    }
}

/**
 * @brief the solid angle of a texel in a map of size x size: they cover the more of the sphere the closer the octahedron
 *        comes to its middle there
 */
float octahedral_texel_angle(const float u, const float v, const int size) {
    const float px = std::fabs(u * 2.0f - 1.0f), pz = std::fabs(v * 2.0f - 1.0f);
    // the lower half is the upper one folded outwards
    const bool folded = px + pz > 1.0f;
    const float x = folded ? 1.0f - pz : px, z = folded ? 1.0f - px : pz;
    const float y = 1.0f - x - z;
    const float squared = x * x + y * y + z * z;
    return 4.0f / (static_cast<float>(size) * static_cast<float>(size) * squared * std::sqrt(squared));
}

/**
 * @brief the middle of texel i of size, from 0 to 1
 */
float texel_middle(const int i, const int size) {
    return (static_cast<float>(i) + 0.5f) / static_cast<float>(size);
}

/**
 * @return color(direction) for the middle of every texel of a map of size x size, the rows shared out to the threads
 */
template <typename Color>
std::vector<vec3f_t> for_directions(thread_pool_t *pool, const int size, const Color &color) {
    std::vector<vec3f_t> out(static_cast<size_t>(size) * size);
    pool->parallel_for(static_cast<size_t>(size), [&](const size_t row, unsigned) {
        const float v = texel_middle(static_cast<int>(row), size);
        for (int i = 0; i < size; ++i) out[row * size + i] = color(octahedral_direction(texel_middle(i, size), v));
    });
    return out;
}

/**
 * @return half as many texels per side as colors, each one the average of the 4 it covers, weighted by their solid angle
 */
std::vector<vec3f_t> half_size(const std::vector<vec3f_t> &colors, const int size) {
    const int half = size / 2;
    std::vector<vec3f_t> out(static_cast<size_t>(half) * half);
    for (int j = 0; j < half; ++j) {
        for (int i = 0; i < half; ++i) {
            vec3f_t sum = {0.0f, 0.0f, 0.0f};
            float total = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int x = 2 * i + (k & 1), y = 2 * j + (k >> 1);
                const float angle = octahedral_texel_angle(texel_middle(x, size), texel_middle(y, size), size);
                const vec3f_t &c = colors[static_cast<size_t>(y) * size + x];
                sum = {sum.x + c.x * angle, sum.y + c.y * angle, sum.z + c.z * angle};
                total += angle;
            }
            out[static_cast<size_t>(j) * half + i] = {sum.x / total, sum.y / total, sum.z / total};
        }
    }
    return out;
}

/**
 * @brief the sum of the 8 lanes
 */
float sum_lanes(const __m256 v) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, v);
    float sum = 0.0f;
    for (const float lane : lanes) sum += lane;
    return sum;
}

/**
 * @brief 8 texels as lights: where they are, their solid angle and their color times that
 */
struct light_texels8_t {
    __m256 x, y, z;
    __m256 angle;
    __m256 r, g, b;
};

/**
 * @param size a multiple of 8
 */
std::vector<light_texels8_t> light_texels(const std::vector<vec3f_t> &colors, const int size) {
    std::vector<light_texels8_t> out(colors.size() / 8);
    for (size_t block = 0; block < out.size(); ++block) {
        alignas(32) float lanes[7][8];
        for (size_t lane = 0; lane < 8; ++lane) {
            const size_t texel = block * 8 + lane;
            const float u = texel_middle(static_cast<int>(texel) % size, size), v = texel_middle(static_cast<int>(texel) / size, size);
            const vec3f_t d = octahedral_direction(u, v);
            const float angle = octahedral_texel_angle(u, v, size);
            const float values[7] = {d.x, d.y, d.z, angle, colors[texel].x * angle, colors[texel].y * angle, colors[texel].z * angle};
            for (int k = 0; k < 7; ++k) lanes[k][lane] = values[k];
        }
        out[block] = {_mm256_load_ps(lanes[0]), _mm256_load_ps(lanes[1]), _mm256_load_ps(lanes[2]), _mm256_load_ps(lanes[3]),
                      _mm256_load_ps(lanes[4]), _mm256_load_ps(lanes[5]), _mm256_load_ps(lanes[6])};
    }
    return out;
}

/**
 * @brief how strongly a surface of this roughness reflects light that arrives at an angle to its mirror direction, when it
 *        is seen straight on: the GGX distribution of its microfacets times the cosine, up to a factor
 */
struct ggx_weight_t {
    float a2;
    explicit ggx_weight_t(const float roughness) : a2(roughness * roughness * roughness * roughness) {}

    __always_inline __m256 operator()(const __m256 cosine) const {
        // the microfacets that do it are turned half as far, their cosine squared is (1 + cosine) / 2
        const __m256 half = _mm256_set1_ps((a2 - 1.0f) * 0.5f);
        const __m256 t = _mm256_fmadd_ps(cosine, half, _mm256_set1_ps((a2 - 1.0f) * 0.5f + 1.0f));
        return _mm256_div_ps(cosine, _mm256_mul_ps(t, t));
    }
};

/**
 * @brief light on a dull surface counts by the cosine of its angle
 */
struct cosine_weight_t {
    __always_inline __m256 operator()(const __m256 cosine) const { return cosine; }
};

/**
 * @return for each of size x size directions, the average of all lights around it by weight(cosine of the angle in between)
 */
template <typename Weight>
std::vector<vec3f_t> blur_all(thread_pool_t *pool, const std::vector<light_texels8_t> &lights, const Weight weight, const int size) {
    return for_directions(pool, size, [&](const vec3f_t n) -> vec3f_t {
        const __m256 nx = _mm256_set1_ps(n.x), ny = _mm256_set1_ps(n.y), nz = _mm256_set1_ps(n.z);
        __m256 r = _mm256_setzero_ps(), g = r, b = r, total = r;
        for (const light_texels8_t &l : lights) {
            const __m256 cosine = _mm256_max_ps(_mm256_fmadd_ps(nx, l.x, _mm256_fmadd_ps(ny, l.y, _mm256_mul_ps(nz, l.z))), _mm256_setzero_ps());
            const __m256 w = weight(cosine);
            r = _mm256_fmadd_ps(l.r, w, r);
            g = _mm256_fmadd_ps(l.g, w, g);
            b = _mm256_fmadd_ps(l.b, w, b);
            total = _mm256_fmadd_ps(l.angle, w, total);
        }
        const float share = 1.0f / sum_lanes(total);
        return {sum_lanes(r) * share, sum_lanes(g) * share, sum_lanes(b) * share};
    });
}

/**
 * @brief 8 of the directions a surface mirrors, around (0, 0, 1), and how much each counts
 */
struct lobe8_t {
    __m256 x, y, z;
    __m256 weight; // they add up to 1
    __m256 lod;    // the level whose texels are about as big as the part of the lobe the direction stands for
};

/**
 * @brief count directions that cover the lobe of ggx_weight_t, more of them where it is brighter
 * @param texel_angle the average solid angle of a texel at level 0
 */
std::vector<lobe8_t> ggx_lobe(const float roughness, const int count, const float texel_angle) {
    const float a2 = roughness * roughness * roughness * roughness;
    std::vector<vec4f_t> directions; // the weight in w
    std::vector<float> lods;
    float total = 0.0f;
    for (int i = 0; i < count; ++i) {
        // the hammersley points fill a square evenly: i / count, and the bits of i mirrored at the binary point
        float u = 0.0f;
        uint32_t bits = static_cast<uint32_t>(i);
        for (float digit = 0.5f; bits; bits >>= 1, digit *= 0.5f) u += static_cast<float>(bits & 1) * digit;
        const float turn = 2.0f * PI * (static_cast<float>(i) + 0.5f) / static_cast<float>(count);

        // the normal of a microfacet, and the view direction (0, 0, 1) mirrored at it
        const float cos2 = (1.0f - u) / (1.0f + (a2 - 1.0f) * u);
        const float slant = 2.0f * std::sqrt(cos2 * std::max(1.0f - cos2, 0.0f));
        const float up = 2.0f * cos2 - 1.0f;
        if (up <= 0.0f) continue;
        directions.push_back({slant * std::cos(turn), slant * std::sin(turn), up, up});
        total += up;
        const float t = cos2 * (a2 - 1.0f) + 1.0f;
        const float density = a2 / (4.0f * PI * t * t);
        lods.push_back(0.5f * std::log2(1.0f / (static_cast<float>(count) * density * texel_angle)));
    }

    std::vector<lobe8_t> lobe((directions.size() + 7) / 8);
    for (size_t block = 0; block < lobe.size(); ++block) {
        // the lanes past the end look straight ahead, but don't count
        alignas(32) float x[8] = {}, y[8] = {}, z[8] = {1, 1, 1, 1, 1, 1, 1, 1}, weight[8] = {}, lod[8] = {};
        for (size_t lane = 0; lane < 8 && block * 8 + lane < directions.size(); ++lane) {
            const vec4f_t &d = directions[block * 8 + lane];
            x[lane] = d.x;
            y[lane] = d.y;
            z[lane] = d.z;
            weight[lane] = d.w / total;
            lod[lane] = lods[block * 8 + lane];
        }
        lobe[block] = {_mm256_load_ps(x), _mm256_load_ps(y), _mm256_load_ps(z), _mm256_load_ps(weight), _mm256_load_ps(lod)};
    }
    return lobe;
}

/**
 * @brief blur_all() for a lobe too narrow to look at every texel: it takes the light from the directions of lobe only
 * @param source the light and smaller and smaller versions of it
 */
std::vector<vec3f_t> blur_lobe(thread_pool_t *pool, const octahedral_map_t &source, const std::vector<lobe8_t> &lobe, const int size) {
    return for_directions(pool, size, [&](const vec3f_t n) -> vec3f_t {
        // two directions at right angles to n and to each other
        const vec3f_t t = vec3f_normalize(std::fabs(n.y) < 0.9f ? vec3f_t{n.z, 0.0f, -n.x} : vec3f_t{0.0f, -n.z, n.y});
        const vec3f_t b = vec3f_cross(n, t);
        __m256 red = _mm256_setzero_ps(), green = red, blue = red;
        for (const lobe8_t &l : lobe) {
            const auto turned = [&l](const float tk, const float bk, const float nk) {
                return _mm256_fmadd_ps(l.x, _mm256_set1_ps(tk), _mm256_fmadd_ps(l.y, _mm256_set1_ps(bk), _mm256_mul_ps(l.z, _mm256_set1_ps(nk))));
            };
            const rgb8_t c = octahedral_sample(source, turned(t.x, b.x, n.x), turned(t.y, b.y, n.y), turned(t.z, b.z, n.z), l.lod);
            red = _mm256_fmadd_ps(c.r, l.weight, red);
            green = _mm256_fmadd_ps(c.g, l.weight, green);
            blue = _mm256_fmadd_ps(c.b, l.weight, blue);
        }
        return {sum_lanes(red), sum_lanes(green), sum_lanes(blue)};
    });
}

/**
 * @brief the size of the biggest level when size is wished for
 */
int round_size(const int size) {
    int rounded = 16;
    while (rounded * 2 <= std::min(size, 512)) rounded *= 2;
    return rounded;
}

/**
 * @brief the average of radiance(direction) in every texel of a map of size x size, from samples x samples places in it
 */
template <typename Radiance>
std::vector<vec3f_t> sharp_level(thread_pool_t *pool, const Radiance &radiance, const int size, const int samples) {
    std::vector<vec3f_t> out(static_cast<size_t>(size) * size);
    const float share = 1.0f / static_cast<float>(samples * samples);
    pool->parallel_for(static_cast<size_t>(size), [&](const size_t row, unsigned) {
        const int j = static_cast<int>(row);
        for (int i = 0; i < size; ++i) {
            vec3f_t sum = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < samples * samples; ++k) {
                const vec3f_t c = radiance(octahedral_direction(texel_middle(i * samples + k % samples, size * samples),
                                                                texel_middle(j * samples + k / samples, size * samples)));
                sum = {sum.x + c.x, sum.y + c.y, sum.z + c.z};
            }
            out[row * size + i] = {sum.x * share, sum.y * share, sum.z * share};
        }
    });
    return out;
}

/**
 * @brief makes the blurred versions of sharp, which has size x size texels
 */
environment_t blur_levels(thread_pool_t *pool, const std::vector<vec3f_t> &sharp, const int size) {
    // the light, smaller and smaller, and as a list at the size that is fine enough for the wide lobes
    constexpr int LIST_SIZE = 64;
    octahedral_map_t mips;
    std::vector<light_texels8_t> lights;
    std::vector<vec3f_t> level = sharp;
    for (int s = size;; s /= 2) {
        add_level(&mips, level, s);
        if (s == std::min(size, LIST_SIZE)) lights = light_texels(level, s);
        if (s == 4 || mips.levels == OCTAHEDRAL_MAX_LEVELS) break;
        level = half_size(level, s);
    }

    environment_t out;
    add_level(&out.reflections, sharp, size);
    const int blurry_size = std::min(size, 64); // enough for light that changes slowly
    for (int k = 1; k < ENVIRONMENT_LEVELS; ++k) {
        const int level_size = std::max(size >> k, blurry_size);
        const float roughness = static_cast<float>(k) / static_cast<float>(ENVIRONMENT_LEVELS - 1);
        if (k == 1) {
            const float texel_angle = 4.0f * PI / (static_cast<float>(size) * static_cast<float>(size));
            add_level(&out.reflections, blur_lobe(pool, mips, ggx_lobe(roughness, 256, texel_angle), level_size), level_size);
        } else {
            add_level(&out.reflections, blur_all(pool, lights, ggx_weight_t(roughness), level_size), level_size);
        }
    }
    add_level(&out.irradiance, blur_all(pool, lights, cosine_weight_t{}, blurry_size), blurry_size);
    return out;
}

/**
 * @brief how much of direction hits a rectangular light around center with soft edges, 0 to 1
 * @param width, height half of its size, as the tangent of the angle
 */
float soft_box(const vec3f_t direction, const vec3f_t center, const float width, const float height, const float softness) {
    const vec3f_t c = vec3f_normalize(center);
    const float ahead = vec3f_dot(direction, c);
    if (ahead <= 0.0f) return 0.0f;
    const vec3f_t right = vec3f_normalize(vec3f_cross({0.0f, 1.0f, 0.0f}, c));
    const vec3f_t up = vec3f_cross(c, right);
    const auto inside = [&](const float x, const float half) {
        const float t = std::clamp((half * (1.0f + softness) - std::fabs(x) / ahead) / (2.0f * half * softness), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    return inside(vec3f_dot(direction, right), width) * inside(vec3f_dot(direction, up), height);
}

} // namespace

uint32_t rgb9e5_pack(const vec3f_t rgb) {
    const auto clean = [](const float v) { return v > 0.0f ? std::min(v, 65408.0f) : 0.0f; };
    const float r = clean(rgb.x), g = clean(rgb.y), b = clean(rgb.z);
    const float biggest = std::max({r, g, b});
    // the exponent that leaves the biggest channel between 256 and 511, unless it is tiny
    int exponent = 0;
    std::frexp(biggest, &exponent);
    exponent = std::max(exponent + 15, 0);
    float scale = std::ldexp(1.0f, 24 - exponent);
    if (static_cast<int>(biggest * scale + 0.5f) == 512) {
        ++exponent;
        scale *= 0.5f;
    }
    const auto mantissa = [&](const float v) { return static_cast<uint32_t>(v * scale + 0.5f); };
    return mantissa(r) | (mantissa(g) << 9) | (mantissa(b) << 18) | (static_cast<uint32_t>(exponent) << 27);
}

vec3f_t rgb9e5_unpack(const uint32_t packed) {
    const float scale = std::ldexp(1.0f, static_cast<int>(packed >> 27) - 24);
    return {static_cast<float>(packed & 0x1FF) * scale, static_cast<float>((packed >> 9) & 0x1FF) * scale,
            static_cast<float>((packed >> 18) & 0x1FF) * scale};
}

environment_t environment_build(const std::function<vec3f_t(vec3f_t)> &radiance, const int size) {
    // radiance is somebody else's: it gets called from this thread only
    thread_pool_t here(1), pool(0);
    const int rounded = round_size(size);
    return blur_levels(&pool, sharp_level(&here, radiance, rounded, 2), rounded);
}

environment_t environment_from_panorama(const hdr_image_t &panorama, const int size) {
    const int width = static_cast<int>(panorama.width), height = static_cast<int>(panorama.height);
    if (width == 0 || height == 0) return {};

    // what a mantissa counts for every exponent, 0 for exponent 0
    float scale[256] = {};
    for (int exponent = 1; exponent < 256; ++exponent) scale[exponent] = std::ldexp(1.0f, exponent - 136);

    const auto radiance = [&](const vec3f_t d) -> vec3f_t {
        const float x = (0.5f + std::atan2(d.x, -d.z) / (2.0f * PI)) * static_cast<float>(width) - 0.5f;
        const float y = std::acos(std::clamp(d.y, -1.0f, 1.0f)) / PI * static_cast<float>(height) - 0.5f;
        const float x_floor = std::floor(x), y_floor = std::floor(y);
        const float fx = x - x_floor, fy = y - y_floor;
        // it goes on at the other side past its left and right edge, but ends at the top and the bottom
        const int left = (static_cast<int>(x_floor) + width) % width, right = left + 1 == width ? 0 : left + 1;
        const int top = std::clamp(static_cast<int>(y_floor), 0, height - 1), bottom = std::clamp(static_cast<int>(y_floor) + 1, 0, height - 1);

        vec3f_t sum = {0.0f, 0.0f, 0.0f};
        const auto add = [&](const int column, const int row, const float weight) {
            const uint32_t p = panorama.pixels[static_cast<size_t>(row) * panorama.width + static_cast<size_t>(column)];
            const float s = scale[p & 0xFF] * weight;
            sum = {sum.x + static_cast<float>(p >> 24) * s, sum.y + static_cast<float>((p >> 16) & 0xFF) * s,
                   sum.z + static_cast<float>((p >> 8) & 0xFF) * s};
        };
        add(left, top, (1.0f - fx) * (1.0f - fy));
        add(right, top, fx * (1.0f - fy));
        add(left, bottom, (1.0f - fx) * fy);
        add(right, bottom, fx * fy);
        return sum;
    };
    // the equator is about 2.8 size texels long. two samples per pixel meet every one of them, a sun of one pixel counts
    const int rounded = round_size(size);
    const int samples = std::clamp(static_cast<int>(std::ceil(static_cast<float>(width) / (1.4f * static_cast<float>(rounded)))), 2, 8);
    thread_pool_t pool(0);
    return blur_levels(&pool, sharp_level(&pool, radiance, rounded, samples), rounded);
}

bool environment_load(const char *path, environment_t *environment, std::string *error) try {
    std::vector<uint8_t> bytes;
    if (!read_file(path, &bytes)) {
        if (error) *error = "can't be read";
        return false;
    }
    hdr_image_t panorama;
    if (!hdr_decode(bytes.data(), bytes.size(), &panorama, error)) return false;
    *environment = environment_from_panorama(panorama);
    return true;
} catch (const std::bad_alloc &) {
    if (error) *error = "out of memory";
    return false;
}

vec3f_t environment_studio_radiance(const vec3f_t d) {
    // walls that get a bit darker towards the ceiling, a floor that gets darker below
    const float t = std::clamp(d.y * 4.0f + 0.5f, 0.0f, 1.0f);
    const float wall = 0.34f - 0.11f * std::max(d.y, 0.0f);
    const float ground = 0.16f + 0.08f * std::min(d.y, 0.0f);
    const float room = ground + (wall - ground) * t * t * (3.0f - 2.0f * t);

    // the lamps are bright enough to see their reflections in plastic, and small enough that all light together is about
    // 1 where most of it arrives: a surface there looks like its base color
    const float key = 8.0f * soft_box(d, {-0.75f, 0.75f, 0.65f}, 0.3f, 0.3f, 0.12f);
    const float fill = 2.0f * soft_box(d, {1.0f, 0.25f, 0.45f}, 0.3f, 0.75f, 0.2f);
    const float rim = 4.0f * soft_box(d, {0.35f, 0.45f, -1.0f}, 0.9f, 0.14f, 0.3f);
    return {room + key * 1.0f + fill * 0.92f + rim, room + key * 0.97f + fill * 0.97f + rim, room * 1.01f + key * 0.92f + fill * 1.05f + rim};
}

const environment_t &environment_studio() {
    static const environment_t studio = [] {
        constexpr int SIZE = 256;
        thread_pool_t pool(0);
        return blur_levels(&pool, sharp_level(&pool, environment_studio_radiance, SIZE, 2), SIZE);
    }();
    return studio;
}

} // namespace openrast
