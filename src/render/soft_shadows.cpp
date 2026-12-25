/**
 * @file
 * @brief soft shadows: picking directions where the light is, finding the places the surfaces look up, drawing the meshes as
 *        the light sees them, testing what of every direction the places see, and turning that into the grid and the squares
 *        of soft_shadows_t
 */

#include "soft_shadows.hpp"
#include "../rasterizer/simd/loads.hpp"
#include "environment_sample.hpp"
#include "renderer_detail.hpp"
#include "soft_shadows_detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace openrast {

using namespace render_detail;

void soft_shadows_work_deleter_t::operator()(soft_shadows_work_t *work) const {
    delete work;
}

namespace {

constexpr float PI = 3.14159265f;

// the grid has this many points along the longest side of the box, and a few around it: surfaces look up the points next to
// them on their side
constexpr int GRID_SIZE = 64;
constexpr int GRID_ROOM = 2;
// how far the squares of the ground go beyond the box, in longest sides of it
constexpr float SQUARE_ROOM[SOFT_SQUARES] = {0.175f, 1.5f};

// surfaces look up the grid some way off, see pbr_shade(). where the light from their front gets to is tested closer to them, at
// this part of the way: at a contact it is much darker than a step away
constexpr float CLOSER = 1.0f / 3.0f;

// surfaces that look up the same point share a place when the cosine between their normals is above this, or when only this
// part of the lookups comes from some of them
constexpr float SAME_SIDE = 0.6f;
constexpr float FEW = 0.02f;
// backs of open surfaces that look up a point lose this many times the weight that fronts have there which face the same way
constexpr float FRONTS_FIRST = 20.0f;
constexpr uint32_t BACKS = 6; // they get collected apart from the fronts, at soft_facing() + BACKS

// a depth map leaves this many texels free around the box, what lies outside of the map finds its border
constexpr float MAP_ROOM = 2.0f;
// a direction looks at its depth map this many times to find what is in the way, then again to see how much of it
constexpr int TAPS = 12;

constexpr float TILT_COS = SOFT_TILT_COS, TILT_SIN = SOFT_TILT_SIN;
constexpr size_t NORMALS = SOFT_NORMALS, PLACE_FLOATS = SOFT_PLACE_FLOATS;
constexpr size_t PLACE_SUMS = 2 * NORMALS * 8; // a group of soft_shadows_work_t::blocked: weighted by the light, then evenly

// all directions together add up to this in soft_shadows_work_t::blocked, no sum gets bigger
constexpr float WHOLE = static_cast<float>(1 << 30);

bool finite(const vec3f_t v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

/**
 * @brief how bright the light from a direction is, without the detail that is smaller than a cone
 * @param radius of the cone
 */
float brightness_from(const environment_t &environment, const vec3f_t d, const float radius) {
    const float roughness = std::min(0.85f * std::sqrt(radius), 1.0f);
    const rgb8_t c = environment_reflection(environment, _mm256_set1_ps(d.x), _mm256_set1_ps(d.y), _mm256_set1_ps(d.z), _mm256_set1_ps(roughness));
    const float gray = 0.2126f * _mm256_cvtss_f32(c.r) + 0.7152f * _mm256_cvtss_f32(c.g) + 0.0722f * _mm256_cvtss_f32(c.b);
    return gray > 0.0f ? gray : 0.0f;
}

/**
 * @brief count directions spread over the sphere, more of them where more light comes from
 * @param turn of the environment
 */
std::vector<soft_direction_t> pick_directions(const environment_t &environment, const float turn, const uint32_t count) {
    // cells of the sphere that are all of the same size: rows of the same height, from the top to the bottom
    constexpr int ROWS = 32, COLUMNS = 64;
    // this part of the directions is spread evenly, the rest follows the light
    constexpr float EVEN = 0.3f;
    const auto direction = [](const float down, const float around) -> vec3f_t {
        const float y = 1.0f - 2.0f * down, r = std::sqrt(std::max(1.0f - y * y, 0.0f)), angle = 2.0f * PI * around;
        return {r * std::cos(angle), y, r * std::sin(angle)};
    };
    std::array<float, size_t{ROWS} * COLUMNS> cells;
    float sum = 0.0f;
    for (int y = 0; y < ROWS; ++y) {
        for (int x = 0; x < COLUMNS; ++x) {
            const float light = brightness_from(environment, direction((static_cast<float>(y) + 0.5f) / ROWS, (static_cast<float>(x) + 0.5f) / COLUMNS), 0.1f);
            sum += cells[static_cast<size_t>(y * COLUMNS + x)] = light;
        }
    }
    // 1 = as many directions as if they were spread evenly
    const float to_share = sum > 0.0f && std::isfinite(sum) ? static_cast<float>(cells.size()) / sum : 0.0f;
    std::array<float, ROWS> rows;
    float all = 0.0f;
    for (size_t y = 0; y < ROWS; ++y) {
        rows[y] = 0.0f;
        for (size_t x = 0; x < COLUMNS; ++x) {
            float &cell = cells[y * COLUMNS + x];
            rows[y] += cell = to_share > 0.0f ? EVEN + (1.0f - EVEN) * cell * to_share : 1.0f;
        }
        all += rows[y];
    }

    // finds the part of parts that v (from 0 to their sum) falls into, and how far it is through it, from 0 to 1
    const auto find = [](const float *parts, const int n, float v, float *through) {
        int i = 0;
        while (i < n - 1 && v >= parts[i]) v -= parts[i++];
        *through = std::clamp(v / parts[i], 0.0f, 1.0f);
        return i;
    };
    const float turn_cos = std::cos(turn), turn_sin = std::sin(turn);
    std::vector<soft_direction_t> out(count);
    float light = 0.0f;
    for (uint32_t k = 0; k < count; ++k) {
        // the R2 sequence: points of a square that lie evenly, however many there are
        constexpr double STEP_1 = 0.75487766624669276005, STEP_2 = 0.56984029099805326591;
        const auto u = static_cast<float>(std::fmod(0.5 + (k + 1.0) * STEP_1, 1.0));
        const auto v = static_cast<float>(std::fmod(0.5 + (k + 1.0) * STEP_2, 1.0));
        float down, around;
        const int y = find(rows.data(), ROWS, u * all, &down);
        const int x = find(&cells[static_cast<size_t>(y * COLUMNS)], COLUMNS, v * rows[static_cast<size_t>(y)], &around);
        const vec3f_t d = direction((static_cast<float>(y) + down) / ROWS, (static_cast<float>(x) + around) / COLUMNS);

        soft_direction_t &o = out[k];
        o.direction = {turn_cos * d.x + turn_sin * d.z, d.y, turn_cos * d.z - turn_sin * d.x};
        o.size = 1.0f / (cells[static_cast<size_t>(y * COLUMNS + x)] * static_cast<float>(count));
        o.radius = std::sqrt(4.0f * o.size); // of a circle that covers as much of the sphere
        o.light = brightness_from(environment, d, o.radius) * o.size;
        light += o.light;
    }
    // no light at all counts as light from everywhere
    if (!(light > 0.0f) || !std::isfinite(light)) {
        for (soft_direction_t &o : out) o.light = o.size;
    }
    return out;
}

/**
 * @brief draws the triangles of a mesh without cutouts into the depth map of a direction, 8 at a time
 * @param count how many of them
 * @param to_texel world space -> texel x and y, and depth
 * @note most triangles are about as big as a texel here. those with up to SMALL x SMALL texel centers in the box around them
 *       get tested right away, only the others go through the rasterizer. nothing has to be clipped, the map shows all there is
 */
void draw_opaque(const mesh_t &mesh, const uint32_t *indexes, const size_t count, const mat4f_t &to_texel, const mat4f_t &model_matrix, float *depth) {
    constexpr float SMALL = 5.0f, SIZE = static_cast<float>(SOFT_MAP_SIZE);
    const vec3f_t *positions = mesh.positions.data();
    const __m128i three = _mm_setr_epi32(-1, -1, -1, 0);
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
    const __m256 steps = _mm256_set1_ps(openrast::simd::SUBPIXEL_STEPS), per_step = _mm256_set1_ps(1.0f / openrast::simd::SUBPIXEL_STEPS);
    const mat4f_t matrix = mat4f_mul(to_texel, model_matrix);
    __m256 m[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) m[r][c] = _mm256_set1_ps(matrix.m[r][c]);
    }
    // the front side of a triangle has a negative area, in a mirror image a positive one, see shade_and_fill()
    const __m256 mirror = _mm256_set1_ps(is_mirrored(model_matrix) ? -0.0f : 0.0f);
    const __m256 sides = mesh.closed ? _mm256_setzero_ps() : _mm256_set1_ps(INFINITY);

    for (size_t t = 0; t < count; t += 8) {
        // the last group is filled up with triangles that have the same corner 3 times, so no area
        const uint32_t *group = indexes + t * 3;
        uint32_t filled[24];
        if (count - t < 8) {
            std::fill(std::copy(group, indexes + count * 3, filled), filled + 24, group[0]);
            group = filled;
        }
        __m256 x[3], y[3], z[3];
        for (size_t k = 0; k < 3; ++k) {
            // x, y and z of two corners at a time, then all x, all y and all z
            const auto corner = [&](const size_t lane) { return _mm_maskload_ps(&positions[group[lane * 3 + k]].x, three); };
            const auto two = [&](const size_t lane) { return _mm256_insertf128_ps(_mm256_castps128_ps256(corner(lane)), corner(lane + 4), 1); };
            const __m256 c0 = two(0), c1 = two(1), c2 = two(2), c3 = two(3);
            const __m256 low01 = _mm256_unpacklo_ps(c0, c1), low23 = _mm256_unpacklo_ps(c2, c3);
            const __m256 px = _mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(1, 0, 1, 0)), py = _mm256_shuffle_ps(low01, low23, _MM_SHUFFLE(3, 2, 3, 2));
            const __m256 pz = _mm256_shuffle_ps(_mm256_unpackhi_ps(c0, c1), _mm256_unpackhi_ps(c2, c3), _MM_SHUFFLE(1, 0, 1, 0));
            const auto row = [&](const __m256 *r) { return _mm256_fmadd_ps(r[0], px, _mm256_fmadd_ps(r[1], py, _mm256_fmadd_ps(r[2], pz, r[3]))); };
            const auto snap = [&](const __m256 v) { return _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(v, steps), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), per_step); };
            x[k] = snap(row(m[0]));
            y[k] = snap(row(m[1]));
            z[k] = row(m[2]);
        }

        // the first and the last texel whose center is in the box around a triangle. what isn't a number is in no box
        const auto box = [&](const __m256 *v, __m256 *first, __m256 *last) {
            *first = _mm256_ceil_ps(_mm256_sub_ps(_mm256_min_ps(_mm256_min_ps(v[0], v[1]), v[2]), half));
            *last = _mm256_floor_ps(_mm256_sub_ps(_mm256_max_ps(_mm256_max_ps(v[0], v[1]), v[2]), half));
        };
        __m256 left, right, top, bottom;
        box(x, &left, &right);
        box(y, &top, &bottom);
        const __m256 e1x = _mm256_sub_ps(x[1], x[0]), e1y = _mm256_sub_ps(y[1], y[0]), e2x = _mm256_sub_ps(x[2], x[0]), e2y = _mm256_sub_ps(y[2], y[0]);
        const __m256 area = _mm256_fmsub_ps(e1x, e2y, _mm256_mul_ps(e1y, e2x));
        const __m256 seen = _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(area, zero, _CMP_NEQ_OQ), _mm256_cmp_ps(_mm256_xor_ps(area, mirror), sides, _CMP_LT_OQ)),
                                          _mm256_and_ps(_mm256_cmp_ps(left, right, _CMP_LE_OQ), _mm256_cmp_ps(top, bottom, _CMP_LE_OQ)));
        const int any = _mm256_movemask_ps(seen);
        if (any == 0) continue;

        const __m256 width = _mm256_sub_ps(right, left), height = _mm256_sub_ps(bottom, top);
        const __m256 in_map = _mm256_and_ps(_mm256_cmp_ps(_mm256_min_ps(left, top), zero, _CMP_GE_OQ), _mm256_cmp_ps(_mm256_max_ps(right, bottom), _mm256_set1_ps(SIZE - 1.0f), _CMP_LE_OQ));
        const __m256 small = _mm256_and_ps(_mm256_and_ps(seen, in_map), _mm256_cmp_ps(_mm256_max_ps(width, height), _mm256_set1_ps(SMALL - 1.0f), _CMP_LE_OQ));
        const int few = _mm256_movemask_ps(small);
        if (few != 0) {
            // on the 1/16 grid the edge functions of a small triangle are exact. a center on an edge counts for both sides
            const __m256 per_area = _mm256_div_ps(one, area);
            const __m256 z1 = _mm256_mul_ps(_mm256_sub_ps(z[1], z[0]), per_area), z2 = _mm256_mul_ps(_mm256_sub_ps(z[2], z[0]), per_area);
            const __m256 negative = _mm256_and_ps(area, _mm256_set1_ps(-0.0f));
            const __m256 first_x = _mm256_sub_ps(_mm256_add_ps(left, half), x[0]), first_y = _mm256_sub_ps(_mm256_add_ps(top, half), y[0]);
            const __m256 corner = _mm256_fmadd_ps(top, _mm256_set1_ps(SIZE), left);
            alignas(32) float sizes[2][8];
            _mm256_store_ps(sizes[0], _mm256_and_ps(width, small));
            _mm256_store_ps(sizes[1], _mm256_and_ps(height, small));
            const float last_column = *std::max_element(sizes[0], sizes[0] + 8), last_row = *std::max_element(sizes[1], sizes[1] + 8);
            for (float row = 0.0f; row <= last_row; row += 1.0f) {
                const __m256 dy = _mm256_add_ps(first_y, _mm256_set1_ps(row));
                for (float column = 0.0f; column <= last_column; column += 1.0f) {
                    // e01 grows from the edge between the first two corners, e20 from the one between the last and the first
                    const __m256 dx = _mm256_add_ps(first_x, _mm256_set1_ps(column));
                    const __m256 e01 = _mm256_fmsub_ps(e1x, dy, _mm256_mul_ps(e1y, dx));
                    const __m256 e20 = _mm256_fmsub_ps(e2y, dx, _mm256_mul_ps(e2x, dy));
                    const __m256 e12 = _mm256_sub_ps(_mm256_sub_ps(area, e01), e20);
                    const __m256 least = _mm256_min_ps(_mm256_min_ps(_mm256_xor_ps(e01, negative), _mm256_xor_ps(e20, negative)), _mm256_xor_ps(e12, negative));
                    int inside = _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(least, zero, _CMP_GE_OQ), small));
                    if (inside == 0) continue;
                    alignas(32) float depths[8];
                    alignas(32) int32_t texels[8];
                    _mm256_store_ps(depths, _mm256_fmadd_ps(e20, z1, _mm256_fmadd_ps(e01, z2, z[0])));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(texels), _mm256_cvttps_epi32(_mm256_add_ps(corner, _mm256_set1_ps(row * SIZE + column))));
                    for (; inside != 0; inside &= inside - 1) {
                        const int lane = __builtin_ctz(static_cast<unsigned>(inside));
                        float &stored = depth[texels[lane]];
                        if (depths[lane] < stored) stored = depths[lane];
                    }
                }
            }
        }

        int big = any & ~few;
        if (big == 0) continue;
        alignas(32) float corners[3][3][8];
        for (int k = 0; k < 3; ++k) {
            _mm256_store_ps(corners[k][0], x[k]);
            _mm256_store_ps(corners[k][1], y[k]);
            _mm256_store_ps(corners[k][2], z[k]);
        }
        for (; big != 0; big &= big - 1) {
            const int lane = __builtin_ctz(static_cast<unsigned>(big));
            raster_triangle_t<0> tri;
            for (int k = 0; k < 3; ++k) set_raster_vertex(tri, k, {corners[k][0][lane], corners[k][1][lane], corners[k][2][lane], 1.0f});
            const double exact = openrast::simd::triangle_area_exact(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2]);
            constexpr pixel_rect_t MAP = {0, 0, SOFT_MAP_SIZE - 1, SOFT_MAP_SIZE - 1};
            pixel_rect_t bounds;
            if (!(std::fabs(exact) > 0.0) || !openrast::simd::triangle_pixel_bounds(tri.x[0], tri.y[0], tri.x[1], tri.y[1], tri.x[2], tri.y[2], MAP, &bounds, 0.0f)) {
                continue;
            }
            openrast::simd::fill_triangle_shaded<1>({nullptr, depth, SOFT_MAP_SIZE, 0}, tri, static_cast<float>(exact), bounds, MAP, depth_only_shader_t{});
        }
    }
}

/**
 * @brief the cosines between a direction and the 5 normals of 8 places
 * @param cosines not negative, 0 for light from behind
 */
__always_inline void cosines_of(const __m256 *normal, const vec3f_t direction, __m256 *cosines) {
    const __m256 dx = _mm256_set1_ps(direction.x), dy = _mm256_set1_ps(direction.y), dz = _mm256_set1_ps(direction.z);
    // two directions along the surface, see soft_along()
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign = _mm256_or_ps(one, _mm256_and_ps(normal[2], _mm256_set1_ps(-0.0f)));
    const __m256 a = _mm256_div_ps(_mm256_set1_ps(-1.0f), _mm256_add_ps(sign, normal[2]));
    const __m256 b = _mm256_mul_ps(_mm256_mul_ps(normal[0], normal[1]), a);
    const __m256 sx = _mm256_mul_ps(sign, normal[0]);
    const __m256 first = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_mul_ps(sx, normal[0]), a, one), dx,
                                         _mm256_fmsub_ps(_mm256_mul_ps(sign, b), dy, _mm256_mul_ps(sx, dz)));
    const __m256 second = _mm256_fmadd_ps(b, dx, _mm256_fmsub_ps(_mm256_fmadd_ps(_mm256_mul_ps(normal[1], normal[1]), a, sign), dy, _mm256_mul_ps(normal[1], dz)));
    const __m256 along = _mm256_fmadd_ps(normal[0], dx, _mm256_fmadd_ps(normal[1], dy, _mm256_mul_ps(normal[2], dz)));

    const __m256 zero = _mm256_setzero_ps();
    const __m256 middle = _mm256_mul_ps(along, _mm256_set1_ps(TILT_COS)), tilt = _mm256_set1_ps(TILT_SIN);
    cosines[0] = _mm256_max_ps(along, zero);
    cosines[1] = _mm256_max_ps(_mm256_fmadd_ps(first, tilt, middle), zero);
    cosines[2] = _mm256_max_ps(_mm256_fnmadd_ps(first, tilt, middle), zero);
    cosines[3] = _mm256_max_ps(_mm256_fmadd_ps(second, tilt, middle), zero);
    cosines[4] = _mm256_max_ps(_mm256_fnmadd_ps(second, tilt, middle), zero);
}

/**
 * @brief the planes that the surfaces at 8 places lie in
 */
struct plane8_t {
    __m256 normal[3]; // world space, unit
    __m256 along;     // its cosine to the direction the light comes from
    __m256 above;     // how far above the plane the place is, world space
};

/**
 * @brief tests how much of the cone around one direction 8 places see
 */
struct cone_t {
    struct tap_t {
        float x, y, radius;
    };
    const float *depth;
    const float *free = nullptr; // see soft_looker_t. null = not there
    soft_view_t view;
    tap_t search[TAPS], cover[TAPS];

    /**
     * @param turn turns the pattern of taps, every direction gets another one
     */
    cone_t(const float *map, const soft_view_t &from, const float turn) : depth(map), view(from) {
        for (int i = 0; i < TAPS; ++i) {
            // a spiral that fills the circle evenly
            const float radius = std::sqrt((static_cast<float>(i) + 0.5f) / TAPS), angle = 2.3999632f * static_cast<float>(i) + turn;
            search[i] = {radius * std::cos(angle), radius * std::sin(angle), radius};
            cover[i] = {radius * std::cos(angle + 1.0f), radius * std::sin(angle + 1.0f), radius};
        }
    }

    /**
     * @tparam OnGround the places are on the ground: everything that is left in the map after keep_above_ground() can be in the
     *         way. on a mesh the surface around a place itself isn't
     * @param x, y, z world space
     * @param plane of the surface, only used on a mesh
     * @return from 0 to 1, how much of the cone is blocked
     */
    template <bool OnGround>
    __always_inline __m256 blocked(const __m256 x, const __m256 y, const __m256 z, const plane8_t &plane) const {
        const float (&to_texel)[4][4] = view.world_to_texel.m;
        const auto coordinate = [&](const float *row, const float add) {
            return _mm256_fmadd_ps(x, _mm256_set1_ps(row[0]), _mm256_fmadd_ps(y, _mm256_set1_ps(row[1]), _mm256_fmadd_ps(z, _mm256_set1_ps(row[2]), _mm256_set1_ps(row[3] + add))));
        };
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 u = coordinate(to_texel[0], 0.0f);
        const __m256 v = coordinate(to_texel[1], 0.0f);
        const __m256 front = _mm256_cmp_ps(plane.along, zero, _CMP_GT_OQ);
        const __m256 far = coordinate(to_texel[2], -view.bias);
        const __m256 spreads = _mm256_set1_ps(view.spread);
        const __m256 end = _mm256_set1_ps(static_cast<float>(SOFT_MAP_SIZE - 1));
        const auto texel = [&](const __m256 at) { return _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(at, zero), end)); }; // max(nan, 0) is 0

        // the cone is this wide where the meshes begin
        const __m256 widest = _mm256_max_ps(_mm256_mul_ps(spreads, _mm256_min_ps(_mm256_add_ps(far, one), _mm256_set1_ps(2.0f))), one);
        if (OnGround && free) {
            constexpr int SHIFT = 3, ROW = SOFT_MAP_SIZE / SOFT_FREE_SIZE;
            static_assert(1 << SHIFT == SOFT_FREE_SIZE && ROW == 32, "the shifts have to fit");
            const __m256i square = _mm256_add_epi32(_mm256_slli_epi32(_mm256_srli_epi32(texel(v), SHIFT), 5), _mm256_srli_epi32(texel(u), SHIFT));
            if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_castsi256_ps(openrast::simd::load8(free, square)), widest, _CMP_LT_OQ)) == 0) return zero;
        }

        // how high above the plane of the surface something is: h[0] * column + h[1] * row + h[2] * distance + h[3]. what is behind
        // it can't be in the way of light from its front, no matter how slanted and how close. what light from the back meets
        // counts in any case. the map is only as exact as 1/16 texel
        __m256 h[4];
        if constexpr (!OnGround) {
            const float scale = view.texel * view.texel;
            const auto per_texel = [&](const float *row) {
                const __m256 sum = _mm256_fmadd_ps(plane.normal[0], _mm256_set1_ps(row[0] * scale), _mm256_fmadd_ps(plane.normal[1], _mm256_set1_ps(row[1] * scale), _mm256_mul_ps(plane.normal[2], _mm256_set1_ps(row[2] * scale))));
                return _mm256_and_ps(front, sum);
            };
            const __m256 half = _mm256_set1_ps(0.5f);
            h[0] = per_texel(to_texel[0]);
            h[1] = per_texel(to_texel[1]);
            h[2] = _mm256_and_ps(front, _mm256_mul_ps(plane.along, _mm256_set1_ps(view.deep)));
            const __m256 at_place = _mm256_sub_ps(plane.above, _mm256_set1_ps(0.3f * view.texel));
            h[3] = _mm256_blendv_ps(one, _mm256_fnmadd_ps(h[0], _mm256_sub_ps(u, half), _mm256_fnmadd_ps(h[1], _mm256_sub_ps(v, half), at_place)), front);
        }

        // what is in the way at one tap, and how far it is from the place. there is nothing in the texels of the border
        const auto look = [&](const tap_t &tap, const __m256 radius, __m256 *distance) {
            static_assert(SOFT_MAP_SIZE == 1 << 8, "a row is 8 bits");
            const __m256i column = texel(_mm256_fmadd_ps(radius, _mm256_set1_ps(tap.x), u));
            const __m256i row = texel(_mm256_fmadd_ps(radius, _mm256_set1_ps(tap.y), v));
            *distance = _mm256_sub_ps(far, _mm256_castsi256_ps(openrast::simd::load8(depth, _mm256_add_epi32(_mm256_slli_epi32(row, 8), column))));
            const __m256 in_front = _mm256_cmp_ps(*distance, zero, _CMP_GT_OQ);
            if constexpr (OnGround) {
                return in_front;
            } else {
                const __m256 height = _mm256_fmadd_ps(h[0], _mm256_cvtepi32_ps(column), _mm256_fmadd_ps(h[1], _mm256_cvtepi32_ps(row), _mm256_fmadd_ps(h[2], *distance, h[3])));
                // only what lies in the cone at its distance (or not far beside it), else a surface the light grazes would
                // find itself in the way
                const __m256 width = _mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(spreads, *distance), _mm256_set1_ps(2.0f)), one);
                const __m256 in_cone = _mm256_cmp_ps(_mm256_mul_ps(radius, _mm256_set1_ps(tap.radius)), width, _CMP_LE_OQ);
                return _mm256_and_ps(_mm256_and_ps(in_front, in_cone), _mm256_cmp_ps(height, zero, _CMP_GT_OQ));
            }
        };

        __m256 count = zero, nearness = zero;
        const auto find = [&](const tap_t &tap) {
            __m256 distance;
            const __m256 in_way = look(tap, widest, &distance);
            count = _mm256_add_ps(count, _mm256_and_ps(in_way, one));
            nearness = _mm256_add_ps(nearness, _mm256_and_ps(in_way, _mm256_rcp_ps(_mm256_max_ps(distance, _mm256_set1_ps(1e-4f)))));
        };
        find({0.0f, 0.0f, 0.0f});
        for (const tap_t &tap : search) find(tap);
        const __m256 any = _mm256_cmp_ps(count, zero, _CMP_GT_OQ);
        if (_mm256_movemask_ps(any) == 0) return zero;
        const __m256 all = _mm256_cmp_ps(count, _mm256_set1_ps(static_cast<float>(TAPS + 1)), _CMP_EQ_OQ);
        if (_mm256_movemask_ps(_mm256_xor_ps(any, all)) == 0) return _mm256_and_ps(any, one);

        // and this wide where they are in the way. the closest ones count most, what is behind them doesn't matter
        const __m256 radius = _mm256_max_ps(_mm256_div_ps(_mm256_mul_ps(spreads, count), _mm256_max_ps(nearness, _mm256_set1_ps(1e-30f))), one);
        __m256 sum = zero;
        for (const tap_t &tap : cover) {
            __m256 distance;
            sum = _mm256_add_ps(sum, _mm256_and_ps(look(tap, radius, &distance), one));
        }
        return _mm256_and_ps(any, _mm256_mul_ps(sum, _mm256_set1_ps(1.0f / TAPS)));
    }
};

/**
 * @brief leaves only what is above the ground in a depth map, seen from there: a floor among the meshes lies just on it and is
 *        never in the way. and finds out how far it is to the next thing everywhere
 * @param place world space, somewhere on the ground
 */
void keep_above_ground(const soft_view_t &view, const vec3f_t place, soft_looker_t *looker) {
    // a step along the ground changes the texel and the depth: how much the depth changes from texel to texel follows from a
    // step along x and one along z
    const mat4f_t &m = view.world_to_texel;
    const float *u = m.m[0], *v = m.m[1], *z = m.m[2];
    const float area = u[0] * v[2] - v[0] * u[2];
    const float across = area != 0.0f ? (z[0] * v[2] - v[0] * z[2]) / area : 0.0f, down = area != 0.0f ? (u[0] * z[2] - z[0] * u[2]) / area : 0.0f;
    // the corners of what the map shows are only as exact as 1/16 texel
    const float bias = view.bias + 0.1f * (std::fabs(across) + std::fabs(down));
    const vec3f_t at = place_of(m, place);
    const float start = at.z - bias - across * (at.x - 0.5f) - down * (at.y - 0.5f); // in the middle of the first texel

    constexpr size_t SQUARES = SOFT_MAP_SIZE / SOFT_FREE_SIZE;
    std::vector<float> &free = looker->free;
    free.assign(SQUARES * SQUARES, static_cast<float>(SQUARES));
    const __m256 infinity = _mm256_set1_ps(INFINITY);
    static_assert(SOFT_FREE_SIZE == 8, "a square is 8 texels wide");
    for (size_t y = 0; y < SOFT_MAP_SIZE; ++y) {
        const __m256 row = _mm256_set1_ps(start + down * static_cast<float>(y));
        for (size_t x = 0; x < SOFT_MAP_SIZE; x += 8) {
            float *depth = &looker->depth[y * SOFT_MAP_SIZE + x];
            const __m256 columns = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
            const __m256 stored = _mm256_loadu_ps(depth);
            const __m256 above = _mm256_cmp_ps(stored, _mm256_fmadd_ps(columns, _mm256_set1_ps(across), row), _CMP_LT_OQ);
            _mm256_storeu_ps(depth, _mm256_blendv_ps(infinity, stored, above));
            if (_mm256_movemask_ps(above) != 0) free[y / 8 * SQUARES + x / 8] = 0.0f;
        }
    }

    // steps of a chess king to the next square with something in it: from the top left, then from the bottom right
    const auto look = [&free](const size_t x, const size_t y, const int dx, const int dy, float *least) {
        const size_t nx = x + static_cast<size_t>(dx), ny = y + static_cast<size_t>(dy); // -1 wraps around to a big number
        if (nx < SQUARES && ny < SQUARES) *least = std::min(*least, free[ny * SQUARES + nx] + 1.0f);
    };
    for (size_t i = 0; i < SQUARES * SQUARES; ++i) {
        const size_t x = i % SQUARES, y = i / SQUARES;
        for (int dx = -1; dx <= 1; ++dx) look(x, y, dx, -1, &free[i]);
        look(x, y, -1, 0, &free[i]);
    }
    for (size_t i = SQUARES * SQUARES; i-- > 0;) {
        const size_t x = i % SQUARES, y = i / SQUARES;
        for (int dx = -1; dx <= 1; ++dx) look(x, y, dx, 1, &free[i]);
        look(x, y, 1, 0, &free[i]);
    }
    // the next square begins right behind the border of this one, at least so many texels away
    for (float &f : free) f = std::max(f - 1.0f, 0.0f) * SOFT_FREE_SIZE;
}

__always_inline void add_to(int32_t *sums, const __m256 v) {
    __m256i *at = reinterpret_cast<__m256i *>(sums);
    _mm256_storeu_si256(at, _mm256_add_epi32(_mm256_loadu_si256(at), _mm256_cvtps_epi32(v)));
}

/**
 * @brief all the light there is for the surfaces of soft_shadows_work_t::blocked, in its units
 */
struct whole_light_t {
    float light, size; // what soft_direction_t::light and size get multiplied with
};

whole_light_t whole_light(const soft_shadows_work_t &work) {
    float light = 0.0f, size = 0.0f;
    for (const soft_direction_t &d : work.directions) {
        light += d.light;
        size += d.size;
    }
    return {WHOLE / light, WHOLE / size};
}

/**
 * @brief looks up the light the ground gives back
 */
soft_lookup_t back_lookup(const soft_shadows_t &soft) {
    soft_lookup_t lookup = soft_lookup(soft, 0.0f);
    if (!soft.work->sun.empty()) lookup.ground = soft.work->sun.data();
    return lookup;
}

/**
 * @brief the indexes of m without the triangles that lie on the ground and face up: they are a part of it, so they don't
 *        cast shadows, and what comes from below comes from them
 * @return empty when there are none
 */
std::vector<uint32_t> without_ground(const soft_shadows_t &soft, const placed_mesh_t &m) {
    const mesh_t &mesh = *m.mesh;
    const float most = 0.5f * SOFT_FLOOR_HEIGHT * soft.step;
    std::vector<bool> lies(mesh.vertex_count());
    bool any = false;
    for (size_t i = 0; i < mesh.vertex_count(); ++i) {
        if (!(std::fabs(place_of(m.model_matrix, mesh.positions[i]).y - soft.ground) < most)) continue;
        const vec3f_t n = direction_of(m.model_matrix, mesh.normals[i]);
        lies[i] = n.y > SOFT_FLOOR_UP * std::sqrt(vec3f_dot(n, n));
        any = any || lies[i];
    }
    std::vector<uint32_t> indexes;
    for (size_t t = 0; any && t < mesh.indexes.size(); t += 3) {
        if (!lies[mesh.indexes[t]] || !lies[mesh.indexes[t + 1]] || !lies[mesh.indexes[t + 2]]) continue;
        if (indexes.empty()) indexes = mesh.indexes;
        indexes[t + 1] = indexes[t + 2] = indexes[t];
    }
    return indexes;
}

/**
 * @brief cuts the triangles of the meshes into parts that take about the same time: with a few big ones or many small ones
 */
std::vector<soft_part_t> cut_parts(const soft_shadows_t &soft, thread_pool_t *pool) {
    constexpr size_t TRIANGLES = 4096, PIECES = 8192;
    const soft_shadows_work_t &work = *soft.work;
    std::vector<soft_part_t> all;
    for (size_t m = 0; m < work.meshes.size(); ++m) {
        const size_t count = work.meshes[m].mesh->triangle_count();
        for (size_t first = 0; first < count; first += TRIANGLES) all.push_back({m, first, std::min(first + TRIANGLES, count)});
    }
    std::vector<std::vector<soft_part_t>> cut(all.size());
    pool->parallel_for(all.size(), [&](const size_t i, unsigned) {
        soft_part_t part = all[i];
        const uint32_t *indexes = soft_indexes(work, part.mesh);
        size_t pieces = 0;
        for (size_t t = part.first; t < all[i].last; ++t) {
            pieces += soft_triangle_t(soft, work.meshes[part.mesh], indexes + t * 3).pieces();
            if (pieces < PIECES) continue;
            cut[i].push_back({part.mesh, part.first, t + 1});
            part.first = t + 1;
            pieces = 0;
        }
        if (part.first < part.last) cut[i].push_back(part);
    });
    std::vector<soft_part_t> parts;
    for (const std::vector<soft_part_t> &some : cut) parts.insert(parts.end(), some.begin(), some.end());
    return parts;
}

/**
 * @brief leaves the points to the fronts where backs that face the same way look them up too. most open meshes are solid things
 *        whose triangles only aren't joined everywhere, so nobody sees their backs. in a thin board the inside of the bottom looks
 *        up the same points as the top, and the middle between the two is in the dark
 */
void prefer_fronts(soft_users_t *users, const size_t count) {
    for (size_t i = 0; i < count; ++i) {
        soft_users_t &back = users[i];
        if (back.backs == 0.0f) continue;
        float fronts = 0.0f;
        for (size_t k = 0; k < count; ++k) {
            const vec3f_t a = back.normal, b = users[k].normal;
            if (users[k].backs == 0.0f && vec3f_dot(a, b) > SAME_SIDE * std::sqrt(vec3f_dot(a, a) * vec3f_dot(b, b))) fronts += users[k].weight;
        }
        if (fronts > 0.0f) back.scale(std::max(1.0f - FRONTS_FIRST * fronts / back.weight, 0.0f));
    }
}

/**
 * @brief joins the surfaces that look up a point, those that face to the most similar sides first, until every place that is
 *        left stands for a clearly different side
 * @return how many are left, up to SOFT_GROUPS
 */
size_t join_users(soft_users_t *users, size_t count) {
    float all = 0.0f;
    for (size_t i = 0; i < count; ++i) all += users[i].weight;
    for (;;) {
        // normals that cancel each other out have no direction
        for (size_t i = count; i-- > 0;) {
            const float length = std::sqrt(vec3f_dot(users[i].normal, users[i].normal));
            if (!(length > 1e-12f) || !std::isfinite(length)) users[i] = users[--count];
        }
        size_t first = 0, second = 0;
        float closest = -2.0f;
        for (size_t i = 0; i < count; ++i) {
            for (size_t k = i + 1; k < count; ++k) {
                const vec3f_t a = users[i].normal, b = users[k].normal;
                float along = vec3f_dot(a, b) / std::sqrt(vec3f_dot(a, a) * vec3f_dot(b, b));
                if (std::min(users[i].weight, users[k].weight) < FEW * all) along += 2.0f; // these go first
                if (!(along > closest)) continue;
                closest = along;
                first = i;
                second = k;
            }
        }
        if (first == second || (count <= SOFT_GROUPS && closest < SAME_SIDE)) return count;
        users[first].add(users[second]);
        users[second] = users[--count];
    }
}

/**
 * @brief the sum of what the threads counted
 */
__m256i sum_of(const std::vector<std::vector<int32_t>> &blocked, const size_t first) {
    __m256i sum = _mm256_setzero_si256();
    for (const std::vector<int32_t> &part : blocked) {
        if (!part.empty()) sum = _mm256_add_epi32(sum, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&part[first])));
    }
    return sum;
}

} // namespace

bool soft_shadows_aim(soft_shadows_t *soft, const placed_mesh_t *meshes, const size_t mesh_count, const float ground, const render_settings_t &settings,
                      const uint32_t directions, const uint32_t bounces) {
    *soft = {};
    soft->work.reset(new soft_shadows_work_t);
    soft_shadows_work_t &work = *soft->work;
    constexpr float FAR = std::numeric_limits<float>::max();
    vec3f_t low = {FAR, FAR, FAR}, high = {-FAR, -FAR, -FAR};
    for (size_t i = 0; i < mesh_count; ++i) {
        const mesh_t &mesh = *meshes[i].mesh;
        if (mesh.triangle_count() == 0) continue;
        work.meshes.push_back(meshes[i]);
        for (const vec3f_t p : mesh.positions) {
            const vec3f_t q = place_of(meshes[i].model_matrix, p);
            if (!finite(q)) continue;
            low = {std::min(low.x, q.x), std::min(low.y, q.y), std::min(low.z, q.z)};
            high = {std::max(high.x, q.x), std::max(high.y, q.y), std::max(high.z, q.z)};
        }
    }
    const float longest = std::max({high.x - low.x, high.y - low.y, high.z - low.z});
    if (!(longest > 0.0f) || !std::isfinite(longest)) {
        *soft = {};
        return false;
    }
    work.center = scaled(vec3f_add(low, high), 0.5f);
    work.half = {(high.x - low.x) * 0.5f, (high.y - low.y) * 0.5f, (high.z - low.z) * 0.5f};

    constexpr float ROOM = static_cast<float>(GRID_ROOM);
    soft->step = longest / static_cast<float>(GRID_SIZE - 1 - 2 * GRID_ROOM);
    soft->low = {low.x - ROOM * soft->step, low.y - ROOM * soft->step, low.z - ROOM * soft->step};
    const auto points = [&](const float side) { return static_cast<uint32_t>(std::ceil(side / soft->step)) + 1 + 2 * GRID_ROOM; };
    soft->size[0] = points(high.x - low.x);
    soft->size[1] = points(high.y - low.y);
    soft->size[2] = points(high.z - low.z);

    const environment_t &environment = environment_of(settings);
    const float turn = std::isfinite(settings.environment_turn) ? settings.environment_turn : 0.0f;
    work.directions = pick_directions(environment, turn, std::clamp(directions, SOFT_SHADOWS_MIN_DIRECTIONS, SOFT_SHADOWS_MAX_DIRECTIONS));
    work.from_above = work.directions.size();
    work.bounces = std::min(bounces, SOFT_SHADOWS_MAX_BOUNCES);
    if (work.bounces > 0) {
        work.environment.irradiance = environment.irradiance;
        work.brightness = settings.environment_brightness;
        work.turn = turn;
        for (int i = 0; i < std::min(settings.lighting.count, MAX_LIGHTS); ++i) {
            const directional_light_t &light = settings.lighting.lights[i];
            const float length = std::sqrt(vec3f_dot(light.direction, light.direction));
            // the surfaces can't know where the camera is going to be
            if (light.follow_camera || !(length > 0.0f) || !std::isfinite(length)) continue;
            work.lights.push_back({scaled(light.direction, 1.0f / length), light.diffuse, settings.shadows && settings.shadows->light == i});
        }
    }
    if (!std::isfinite(ground)) return true;

    soft->ground = ground;
    const auto below = std::stable_partition(work.directions.begin(), work.directions.end(), [](const soft_direction_t &d) { return d.direction.y > 0.0f; });
    work.from_above = static_cast<size_t>(below - work.directions.begin());
    // what hovers above the ground throws its shadows further
    const float reach = std::max(longest, high.y - ground);
    for (int i = 0; i < SOFT_SQUARES; ++i) {
        soft_square_t &square = soft->squares[i];
        const float half = std::max(work.half.x, work.half.z) + SQUARE_ROOM[i] * reach;
        square = {work.center.x - half, work.center.z - half, 2.0f * half / static_cast<float>(SOFT_SQUARE_SIZES[i] - 1)};
    }

    // the light from below is what level ground makes of all the light that there is for it
    const level_light_t level = light_on_level(environment, settings.environment_brightness, settings.lighting, mat4f_identity());
    const __m256 zero = _mm256_setzero_ps();
    const rgb8_t below_it = environment_irradiance(environment, zero, _mm256_set1_ps(-1.0f), zero);
    const auto color = [&](const __m256 light, const float all) {
        const float share = _mm256_cvtss_f32(light) * settings.environment_brightness / all;
        return share > 0.0f ? std::min(share, 1.0f) : 0.0f; // nan too
    };
    work.ground_color = {color(below_it.r, level.all.x), color(below_it.g, level.all.y), color(below_it.b, level.all.z)};

    // the ground gives back less light where the light with the shadow map doesn't get to
    const shadow_map_t *map = settings.shadows;
    if (!shadow_map_ready(map) || map->light >= std::min(settings.lighting.count, MAX_LIGHTS) || settings.lighting.lights[map->light].follow_camera) return true;
    const auto gray = [](const vec3f_t c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
    const float all = gray(level.all), sun = gray(level.lights[map->light]);
    if (!(sun > 0.0f) || !std::isfinite(all)) return true;
    work.sun_share = std::min(sun / all, 1.0f);
    work.around_share = std::clamp(gray(level.around) / all, 0.0f, 1.0f);
    work.sun.resize(SOFT_GROUND_VALUES);
    const shadow8_t shadow = shadow_lookup(*map, mat4f_identity(), nullptr, nullptr);
    const mat4f_t &m = map->world_to_texel;
    uint16_t *values = work.sun.data();
    for (int i = 0; i < SOFT_SQUARES; ++i) {
        const soft_square_t &square = soft->squares[i];
        const uint32_t size = SOFT_SQUARE_SIZES[i];
        for (uint32_t row = 0; row < size; ++row) {
            const float z = square.z + square.step * static_cast<float>(row);
            for (uint32_t column = 0; column < size; column += 8, values += 8) {
                const __m256 x = _mm256_fmadd_ps(_mm256_add_ps(_mm256_set1_ps(static_cast<float>(column)), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7)),
                                                 _mm256_set1_ps(square.step), _mm256_set1_ps(square.x));
                const auto coordinate = [&](const int r) { return _mm256_fmadd_ps(x, _mm256_set1_ps(m.m[r][0]), _mm256_set1_ps(m.m[r][1] * ground + m.m[r][2] * z + m.m[r][3])); };
                const __m256i lit = _mm256_cvtps_epi32(_mm256_mul_ps(shadow.lit_unprepared(coordinate(0), coordinate(1), coordinate(2), {0.0f, 1.0f, 0.0f}), _mm256_set1_ps(65535.0f)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(values), _mm_packus_epi32(_mm256_castsi256_si128(lit), _mm256_extracti128_si256(lit, 1)));
            }
        }
    }
    return true;
}

namespace render_detail {

soft_view_t soft_view(const soft_shadows_work_t &work, const vec3f_t direction, const float radius) {
    const vec3f_t z = direction;
    const vec3f_t up = std::fabs(z.y) < 0.99f ? vec3f_t{0.0f, 1.0f, 0.0f} : vec3f_t{1.0f, 0.0f, 0.0f};
    const vec3f_t x = vec3f_normalize(vec3f_cross(up, z));
    const vec3f_t y = vec3f_cross(z, x);
    const auto reach = [&work](const vec3f_t axis) { return std::fabs(axis.x) * work.half.x + std::fabs(axis.y) * work.half.y + std::fabs(axis.z) * work.half.z; };
    // a box can be flat, but not the view
    const float least = 1e-3f * std::max({work.half.x, work.half.y, work.half.z});
    constexpr float SIZE = static_cast<float>(SOFT_MAP_SIZE);
    const float side = std::max({reach(x), reach(y), least}) * (SIZE / (SIZE - 2.0f * MAP_ROOM));
    const float deep = std::max(reach(z), least) * 1.01f;

    soft_view_t view{};
    const auto row = [&work](float *out, const vec3f_t axis, const float scale) {
        out[0] = axis.x * scale;
        out[1] = axis.y * scale;
        out[2] = axis.z * scale;
        out[3] = -vec3f_dot(axis, work.center) * scale;
    };
    row(view.view_projection.m[0], x, 1.0f / side);
    row(view.view_projection.m[1], y, 1.0f / side);
    row(view.view_projection.m[2], z, -1.0f / deep);
    view.view_projection.m[3][3] = 1.0f;

    // texels as the rasterizer counts pixels: x to the right, y down
    for (int c = 0; c < 4; ++c) {
        const float one = c == 3 ? 1.0f : 0.0f;
        view.world_to_texel.m[0][c] = (view.view_projection.m[0][c] + one) * (SIZE * 0.5f);
        view.world_to_texel.m[1][c] = (one - view.view_projection.m[1][c]) * (SIZE * 0.5f);
        view.world_to_texel.m[2][c] = view.view_projection.m[2][c];
        view.world_to_texel.m[3][c] = one;
    }
    const float texel = 2.0f * side / SIZE;
    view.spread = radius * deep / texel;
    view.bias = 0.5f * texel / deep;
    view.texel = texel;
    view.deep = deep;
    return view;
}

size_t soft_find_places(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    soft_shadows_work_t &work = *soft->work;
    const size_t row = soft->size[0], layer = row * soft->size[1], count = layer * soft->size[2];
    if (work.done == 0) {
        for (const placed_mesh_t &m : work.meshes) work.indexes.push_back(std::isfinite(soft->ground) ? without_ground(*soft, m) : std::vector<uint32_t>());
        work.parts = cut_parts(*soft, pool);
        work.first_users.assign(count, SOFT_NOTHING);
    }

    // every triangle adds itself to the points that surfaces look up around a few places on it. what the parts found gets added
    // up in their order, so that the threads don't matter
    const size_t parts = std::min(most * SOFT_PARTS, work.parts.size() - work.done);
    std::vector<std::vector<soft_found_t<soft_users_t>>> found(parts);
    if (work.numbers.size() < pool->size()) work.numbers.resize(pool->size());
    pool->parallel_for(parts, [&](const size_t number, const unsigned thread) {
        const soft_part_t &part = work.parts[work.done + number];
        const int sides = soft_both_sides(*work.meshes[part.mesh].mesh) ? 2 : 1;
        std::vector<soft_found_t<soft_users_t>> &out = found[number];
        std::vector<uint32_t> &numbers = work.numbers[thread];
        if (numbers.empty()) numbers.assign(count, SOFT_NOTHING);
        soft_walk_surfaces(*soft, part, [&](const soft_piece_t &piece) {
            // as far off the surface as pbr_shade() looks
            const vec3f_t n = piece.normal;
            const float off = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z);
            for (int s = 0; s < sides; ++s) {
                const vec3f_t facing = s == 0 ? n : scaled(n, -1.0f);
                const uint32_t side = soft_facing(facing) + (s == 0 ? 0 : BACKS);
                const float q[3] = {piece.place.x + facing.x * off, piece.place.y + facing.y * off, piece.place.z + facing.z * off};
                size_t cell[3];
                float v[3], f[3];
                for (int i = 0; i < 3; ++i) {
                    v[i] = std::clamp(q[i], 0.0f, static_cast<float>(soft->size[i] - 1));
                    const float before = std::min(std::floor(v[i]), static_cast<float>(soft->size[i] - 2));
                    cell[i] = static_cast<size_t>(before);
                    f[i] = v[i] - before;
                }
                for (size_t corner = 0; corner < 8; ++corner) {
                    const float w = piece.area * (corner & 1 ? f[0] : 1.0f - f[0]) * (corner & 2 ? f[1] : 1.0f - f[1]) * (corner & 4 ? f[2] : 1.0f - f[2]);
                    const size_t point = (cell[2] + (corner >> 2)) * layer + (cell[1] + ((corner >> 1) & 1)) * row + cell[0] + (corner & 1);
                    soft_sums(&numbers, &out, static_cast<uint32_t>(point), side).add({w, scaled(facing, w), scaled(piece.flat, s == 0 ? w : -w), {v[0] * w, v[1] * w, v[2] * w}, s == 0 ? 0.0f : w});
                }
            }
        });
        for (const soft_found_t<soft_users_t> &f : out) numbers[f.number] = SOFT_NOTHING;
    });
    for (const std::vector<soft_found_t<soft_users_t>> &part : found) {
        for (const soft_found_t<soft_users_t> &f : part) soft_sums(&work.first_users, &work.users, f.number, f.facing).add(f.sums);
    }
    work.done += parts;
    if (work.done < work.parts.size()) return most;

    // when a floor and what hangs above it look up the same point, or both sides of a thin wall, each of them gets a place of
    // its own: in the middle between them there is a light that neither of them has
    size_t lane = 0;
    for (size_t i = 0; i < count; ++i) {
        std::array<soft_users_t, 2 * BACKS> users;
        size_t sides = 0;
        for (uint32_t u = work.first_users[i]; u != SOFT_NOTHING; u = work.users[u].next) users[sides++] = work.users[u].sums;
        prefer_fronts(users.data(), sides);
        sides = join_users(users.data(), sides);
        for (size_t k = 0; k < sides; ++k) {
            const soft_users_t &u = users[k];
            const float length = std::sqrt(vec3f_dot(u.normal, u.normal));
            if (lane == 0) {
                work.places.resize(work.places.size() + PLACE_FLOATS, 0.0f);
                work.place_points.resize(work.place_points.size() + 8, SOFT_NOTHING);
                work.place_weights.resize(work.place_weights.size() + 8, 0.0f);
                work.place_backs.resize(work.place_backs.size() + 8, 0.0f);
            }
            // the middle of where it is looked up. the point itself can lie behind a wall that these surfaces are in front of
            float *group = &work.places[work.places.size() - PLACE_FLOATS + lane];
            group[0] = soft->low.x + soft->step * u.place.x / u.weight;
            group[8] = soft->low.y + soft->step * u.place.y / u.weight;
            group[16] = soft->low.z + soft->step * u.place.z / u.weight;
            group[24] = u.normal.x / length;
            group[32] = u.normal.y / length;
            group[40] = u.normal.z / length;
            const vec3f_t flat = vec3f_dot(u.flat, u.normal) > 0.0f ? vec3f_normalize(u.flat) : scaled(u.normal, 1.0f / length);
            group[48] = flat.x;
            group[56] = flat.y;
            group[64] = flat.z;
            work.place_points[work.place_points.size() - 8 + lane] = static_cast<uint32_t>(i);
            work.place_weights[work.place_weights.size() - 8 + lane] = u.weight;
            work.place_backs[work.place_backs.size() - 8 + lane] = u.backs / u.weight;
            lane = (lane + 1) % 8;
        }
    }
    // what fills up the last group is just like its first place
    for (; lane != 0; lane = (lane + 1) % 8) {
        float *group = &work.places[work.places.size() - PLACE_FLOATS];
        for (size_t i = 0; i < PLACE_FLOATS; i += 8) group[i + lane] = group[i];
    }
    work.first_users = {};
    work.users = {};
    work.numbers = {};
    work.stage = SOFT_DIRECTIONS;
    work.done = 0;
    return parts / SOFT_PARTS + 1;
}

void soft_look(const soft_shadows_work_t &work, const soft_view_t &view, soft_looker_t *looker) {
    looker->depth.assign(static_cast<size_t>(SOFT_MAP_SIZE) * SOFT_MAP_SIZE, INFINITY);
    for (size_t i = 0; i < work.meshes.size(); ++i) {
        const mesh_t &mesh = *work.meshes[i].mesh;
        const uint32_t *indexes = soft_indexes(work, i);
        const bool cutouts = mesh.has_cutouts();
        // those left for the rasterizer: with holes, or what is nearly solid of something see-through
        size_t first = 0;
        if (!cutouts) {
            first = mesh.solid_triangles();
            draw_opaque(mesh, indexes, first, view.world_to_texel, work.meshes[i].model_matrix, looker->depth.data());
            while (first < mesh.triangle_count() && first < mesh.triangle_sides.size() && mesh.triangle_sides[first] & SIDE_NO_SHADOW) ++first;
            if (first == mesh.triangle_count()) continue;
        }
        render_scratch_t &scratch = looker->scratch;
        scratch.screen.resize(mesh.vertex_count());
        scratch.outcodes.resize(mesh.vertex_count());
        frame_t frame = make_depth_frame(mesh, view.view_projection, work.meshes[i].model_matrix, looker->depth.data(), SOFT_MAP_SIZE, &scratch);
        frame.indexes = indexes;
        scratch.all_outcodes = transform_vertices(frame, false, &scratch, 0, mesh.vertex_count());
        const auto draw = [&](const auto &policy) {
            direct_sink_t<std::decay_t<decltype(policy)>> sink{frame, policy, {0, 0, SOFT_MAP_SIZE - 1, SOFT_MAP_SIZE - 1}, scratch.screen.data()};
            walk_triangles(frame, policy, first, mesh.triangle_count(), sink);
        };
        if (cutouts) {
            draw(depth_cutout_policy_t{});
        } else {
            draw(depth_policy_t{});
        }
    }
}

namespace {

/**
 * @brief adds the light from one direction that doesn't get where it should
 * @param looker after soft_look(). its depth map gets changed
 * @param sums one of soft_shadows_work_t::blocked, empty = nothing was added yet. they are whole numbers, so it doesn't matter
 *        who adds what first
 */
void add_direction(const soft_shadows_t &soft, const soft_view_t &view, const soft_direction_t &direction, soft_looker_t *looker, std::vector<int32_t> *sums) {
    const soft_shadows_work_t &work = *soft.work;
    const vec3f_t d = direction.direction;
    cone_t cone(looker->depth.data(), view, direction.direction.x * 100.0f + direction.direction.z * 10.0f);
    const whole_light_t whole = whole_light(work);
    const bool has_ground = std::isfinite(soft.ground);
    const size_t groups = work.places.size() / PLACE_FLOATS;
    if (sums->empty()) sums->assign(groups * PLACE_SUMS + (has_ground ? SOFT_GROUND_VALUES : 0), 0);

    // light from below comes from the ground, which can lie in the shadow itself
    const bool from_ground = has_ground && d.y < -1e-3f;
    const soft_lookup_t given_back = from_ground ? back_lookup(soft) : soft_lookup_t{};
    const __m256 light = _mm256_set1_ps(direction.light * whole.light);
    const __m256 size = _mm256_set1_ps(direction.size * whole.size);
    const __m256 zero = _mm256_setzero_ps(), sign = _mm256_set1_ps(-0.0f);
    const float *group = work.places.data();
    int32_t *out = sums->data();
    for (size_t i = 0; i < groups; ++i, group += PLACE_FLOATS, out += PLACE_SUMS) {
        const __m256 normal[3] = {_mm256_loadu_ps(group + 24), _mm256_loadu_ps(group + 32), _mm256_loadu_ps(group + 40)};
        const __m256 along = _mm256_fmadd_ps(normal[0], _mm256_set1_ps(d.x), _mm256_fmadd_ps(normal[1], _mm256_set1_ps(d.y), _mm256_mul_ps(normal[2], _mm256_set1_ps(d.z))));
        // light from further behind doesn't reach the tilted normals either
        const __m256 reaches = _mm256_cmp_ps(along, _mm256_set1_ps(-TILT_SIN), _CMP_GT_OQ);
        if (_mm256_movemask_ps(reaches) == 0) continue;

        // where the surfaces look up the point is so far off them. the light from their front is tested closer to them
        const __m256 off = _mm256_mul_ps(_mm256_add_ps(_mm256_andnot_ps(sign, normal[0]), _mm256_add_ps(_mm256_andnot_ps(sign, normal[1]), _mm256_andnot_ps(sign, normal[2]))), _mm256_set1_ps(soft.step));
        plane8_t plane;
        for (size_t c = 0; c < 3; ++c) plane.normal[c] = _mm256_loadu_ps(group + 48 + c * 8);
        const auto on_plane = [&plane](const __m256 v0, const __m256 v1, const __m256 v2) { return _mm256_fmadd_ps(plane.normal[0], v0, _mm256_fmadd_ps(plane.normal[1], v1, _mm256_mul_ps(plane.normal[2], v2))); };
        plane.along = on_plane(_mm256_set1_ps(d.x), _mm256_set1_ps(d.y), _mm256_set1_ps(d.z));
        const __m256 back = _mm256_and_ps(_mm256_cmp_ps(plane.along, zero, _CMP_GT_OQ), _mm256_mul_ps(off, _mm256_set1_ps(1.0f - CLOSER)));
        plane.above = _mm256_mul_ps(on_plane(normal[0], normal[1], normal[2]), _mm256_sub_ps(off, back));
        const __m256 x = _mm256_fnmadd_ps(back, normal[0], _mm256_loadu_ps(group)), y = _mm256_fnmadd_ps(back, normal[1], _mm256_loadu_ps(group + 8)),
                     z = _mm256_fnmadd_ps(back, normal[2], _mm256_loadu_ps(group + 16));
        __m256 blocked = cone.blocked<false>(x, y, z, plane);
        if (from_ground) {
            // where the direction meets the ground. a place below it is looked up by surfaces that face down right above it
            const __m256 above = _mm256_max_ps(_mm256_sub_ps(y, _mm256_set1_ps(soft.ground)), zero);
            const __m256 distance = _mm256_mul_ps(above, _mm256_set1_ps(-1.0f / d.y));
            const auto to_points = [&](const __m256 v, const float along_axis, const float low) {
                return _mm256_mul_ps(_mm256_sub_ps(_mm256_fmadd_ps(distance, _mm256_set1_ps(along_axis), v), _mm256_set1_ps(low)), _mm256_set1_ps(1.0f / soft.step));
            };
            const __m256 given = soft_shadows_on_ground(given_back, given_back.ground, to_points(x, d.x, soft.low.x), to_points(z, d.z, soft.low.z));
            const __m256 dimmed = _mm256_sub_ps(_mm256_set1_ps(1.0f), given);
            // 1 - (1 - blocked) * (1 - dimmed)
            blocked = _mm256_fnmadd_ps(blocked, dimmed, _mm256_add_ps(blocked, dimmed));
        }
        if (_mm256_movemask_ps(_mm256_and_ps(reaches, _mm256_cmp_ps(blocked, zero, _CMP_GT_OQ))) == 0) continue;

        __m256 cosines[NORMALS];
        cosines_of(normal, d, cosines);
        for (size_t n = 0; n < NORMALS; ++n) {
            const __m256 missing = _mm256_mul_ps(blocked, cosines[n]);
            add_to(out + n * 8, _mm256_mul_ps(missing, light));
            add_to(out + (NORMALS + n) * 8, _mm256_mul_ps(missing, size));
        }
    }
    if (!has_ground || !(d.y > 0.0f)) return;

    // the box throws its shadow onto this part of the ground, and a bit further where the cone gets wide
    const float low_y = std::max(work.center.y - work.half.y - soft.ground, 0.0f), high_y = std::max(work.center.y + work.half.y - soft.ground, 0.0f);
    if (!(high_y > 0.0f)) return;
    keep_above_ground(view, {work.center.x, soft.ground, work.center.z}, looker);
    cone.free = looker->free.data();
    const float wide = 2.0f * direction.radius * high_y / (d.y * d.y);
    // the first and the last value of a square along an axis
    const auto range = [&](const float center, const float half, const float along_axis, const float start, const float step, const uint32_t size_of, uint32_t *first, uint32_t *last) {
        const float a = -along_axis / d.y * low_y, b = -along_axis / d.y * high_y;
        const float from = (center - half + std::min(a, b) - wide - start) / step - 1.0f, to = (center + half + std::max(a, b) + wide - start) / step + 1.0f;
        const float end = static_cast<float>(size_of - 1);
        *first = static_cast<uint32_t>(std::clamp(from, 0.0f, end));
        *last = static_cast<uint32_t>(std::clamp(to, 0.0f, end));
        return to >= 0.0f && from <= end;
    };
    const __m256 on_ground = _mm256_set1_ps(direction.light * d.y * whole.light);
    const __m256 ground = _mm256_set1_ps(soft.ground);
    const plane8_t level = {{zero, _mm256_set1_ps(1.0f), zero}, _mm256_set1_ps(d.y), zero};
    int32_t *values = sums->data() + groups * PLACE_SUMS;
    for (int i = 0; i < SOFT_SQUARES; ++i) {
        const soft_square_t &square = soft.squares[i];
        const uint32_t count = SOFT_SQUARE_SIZES[i];
        uint32_t first_x, last_x, first_z, last_z;
        if (range(work.center.x, work.half.x, d.x, square.x, square.step, count, &first_x, &last_x) && range(work.center.z, work.half.z, d.z, square.z, square.step, count, &first_z, &last_z)) {
            for (uint32_t row = first_z; row <= last_z; ++row) {
                const __m256 z = _mm256_set1_ps(square.z + square.step * static_cast<float>(row));
                for (uint32_t column = first_x / 8 * 8; column <= last_x; column += 8) {
                    const __m256 x = _mm256_fmadd_ps(_mm256_add_ps(_mm256_set1_ps(static_cast<float>(column)), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7)),
                                                     _mm256_set1_ps(square.step), _mm256_set1_ps(square.x));
                    const __m256 blocked = cone.blocked<true>(x, ground, z, level);
                    if (_mm256_movemask_ps(_mm256_cmp_ps(blocked, zero, _CMP_GT_OQ)) != 0) add_to(values + static_cast<size_t>(row) * count + column, _mm256_mul_ps(blocked, on_ground));
                }
            }
        }
        values += static_cast<size_t>(count) * count;
    }
}

/**
 * @brief the light on the ground when there is one, once all directions from above are added
 */
void finish_ground(soft_shadows_t *soft) {
    if (!std::isfinite(soft->ground)) return;
    soft_shadows_work_t &work = *soft->work;
    const float whole = whole_light(work).light;
    double all = 0.0;
    for (size_t i = 0; i < work.from_above; ++i) all += static_cast<double>(work.directions[i].light * work.directions[i].direction.y * whole);
    const float to_share = all > 0.0 ? static_cast<float>(1.0 / all) : 0.0f;

    const size_t first = work.places.size() / PLACE_FLOATS * PLACE_SUMS;
    std::vector<float> light(SOFT_GROUND_VALUES);
    for (size_t i = 0; i < SOFT_GROUND_VALUES; i += 8) {
        const __m256 missing = _mm256_mul_ps(_mm256_cvtepi32_ps(sum_of(work.blocked, first + i)), _mm256_set1_ps(to_share));
        _mm256_storeu_ps(&light[i], _mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), missing), _mm256_setzero_ps()));
    }

    // towards the border the wide square fades into the ground beyond, which has all the light, and the fine one into the wide
    // one, so nobody sees where they end
    const auto fade = [](const uint32_t x, const uint32_t z, const uint32_t size, const float values) {
        const uint32_t to_border = std::min(std::min(x, size - 1 - x), std::min(z, size - 1 - z));
        const float t = std::min(static_cast<float>(to_border) / values, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    constexpr uint32_t FINE = SOFT_SQUARE_SIZES[0], WIDE = SOFT_SQUARE_SIZES[1];
    float *wide = light.data() + size_t{FINE} * FINE;
    for (uint32_t z = 0; z < WIDE; ++z) {
        for (uint32_t x = 0; x < WIDE; ++x) {
            float &v = wide[static_cast<size_t>(z) * WIDE + x];
            v = 1.0f - (1.0f - v) * fade(x, z, WIDE, 0.1f * WIDE);
        }
    }
    const soft_square_t &fine_square = soft->squares[0], &wide_square = soft->squares[1];
    const auto wide_at = [&](const float x, const float z) {
        const float u = std::clamp((x - wide_square.x) / wide_square.step, 0.0f, static_cast<float>(WIDE - 1));
        const float v = std::clamp((z - wide_square.z) / wide_square.step, 0.0f, static_cast<float>(WIDE - 1));
        const uint32_t i = std::min(static_cast<uint32_t>(u), WIDE - 2), j = std::min(static_cast<uint32_t>(v), WIDE - 2);
        const float fx = u - static_cast<float>(i), fz = v - static_cast<float>(j);
        const float *p = wide + static_cast<size_t>(j) * WIDE + i;
        const float top = p[0] + (p[1] - p[0]) * fx, bottom = p[WIDE] + (p[WIDE + 1] - p[WIDE]) * fx;
        return top + (bottom - top) * fz;
    };
    for (uint32_t z = 0; z < FINE; ++z) {
        for (uint32_t x = 0; x < FINE; ++x) {
            const float share = fade(x, z, FINE, 0.05f * FINE);
            if (share >= 1.0f) continue;
            float &v = light[static_cast<size_t>(z) * FINE + x];
            const float around = wide_at(fine_square.x + fine_square.step * static_cast<float>(x), fine_square.z + fine_square.step * static_cast<float>(z));
            v = around + (v - around) * share;
        }
    }

    const auto pack = [](const float v) { return static_cast<uint16_t>(std::clamp(v, 0.0f, 1.0f) * 65535.0f + 0.5f); };
    soft->ground_light.resize(SOFT_GROUND_VALUES);
    for (size_t i = 0; i < SOFT_GROUND_VALUES; ++i) soft->ground_light[i] = pack(light[i]);
    // what it gives back also lacks the light with the shadow map
    for (size_t i = 0; i < work.sun.size(); ++i) {
        work.sun[i] = pack(1.0f - work.around_share * (1.0f - light[i]) - work.sun_share * (1.0f - static_cast<float>(work.sun[i]) * (1.0f / 65535.0f)));
    }
}

/**
 * @brief the points of the grid, once all directions are added
 */
void finish_points(soft_shadows_t *soft, thread_pool_t *pool) {
    soft_shadows_work_t &work = *soft->work;
    const whole_light_t whole = whole_light(work);
    const size_t groups = work.places.size() / PLACE_FLOATS;
    soft->points.assign(size_t{soft->size[0]} * soft->size[1] * soft->size[2] * SOFT_POINT_NUMBERS, 0.0f);
    for (size_t i = 0; i < soft->points.size(); i += 4) soft->points[i] = 1.0f; // all the light
    if (work.bounces > 0) work.shares.resize(groups * NORMALS * 8);
    std::vector<soft_fit_t> fits(2 * groups * 8); // of all places by the light, then evenly

    constexpr size_t BLOCK = 64;
    pool->parallel_for((groups + BLOCK - 1) / BLOCK, [&](const size_t block, unsigned) {
        for (size_t g = block * BLOCK; g < std::min((block + 1) * BLOCK, groups); ++g) {
            const float *group = &work.places[g * PLACE_FLOATS];
            const __m256 normal[3] = {_mm256_loadu_ps(group + 24), _mm256_loadu_ps(group + 32), _mm256_loadu_ps(group + 40)};
            // all the light the 5 normals would get, with nothing in the way
            __m256 all[2][NORMALS];
            for (auto &part : all) std::fill(std::begin(part), std::end(part), _mm256_setzero_ps());
            for (const soft_direction_t &d : work.directions) {
                __m256 cosines[NORMALS];
                cosines_of(normal, d.direction, cosines);
                for (size_t n = 0; n < NORMALS; ++n) {
                    all[0][n] = _mm256_fmadd_ps(cosines[n], _mm256_set1_ps(d.light * whole.light), all[0][n]);
                    all[1][n] = _mm256_fmadd_ps(cosines[n], _mm256_set1_ps(d.size * whole.size), all[1][n]);
                }
            }

            alignas(32) float share[2][NORMALS][8];
            for (size_t part = 0; part < 2; ++part) {
                for (size_t n = 0; n < NORMALS; ++n) {
                    const __m256 blocked = _mm256_cvtepi32_ps(sum_of(work.blocked, g * PLACE_SUMS + (part * NORMALS + n) * 8));
                    const __m256 missing = _mm256_div_ps(blocked, _mm256_max_ps(all[part][n], _mm256_set1_ps(1.0f)));
                    _mm256_store_ps(share[part][n], _mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), missing), _mm256_setzero_ps()));
                }
            }
            if (work.bounces > 0) {
                for (size_t n = 0; n < NORMALS; ++n) {
                    for (size_t lane = 0; lane < 8; ++lane) work.shares[(g * NORMALS + n) * 8 + lane] = 1.0f - share[1][n][lane];
                }
            }
            for (size_t lane = 0; lane < 8; ++lane) {
                const size_t place = g * 8 + lane;
                if (work.place_points[place] == SOFT_NOTHING) continue;
                for (size_t part = 0; part < 2; ++part) {
                    float v[NORMALS];
                    for (size_t n = 0; n < NORMALS; ++n) v[n] = share[part][n][lane];
                    fits[part * groups * 8 + place] = soft_fit(soft_normal(work, place), v, -1.0f, std::min(v[0] + 0.2f, 1.0f));
                }
            }
        }
    });
    soft_for_points(work, pool, [&](const size_t first, const size_t count) {
        vec3f_t normals[SOFT_GROUPS];
        for (size_t i = 0; i < count; ++i) normals[i] = soft_normal(work, first + i);
        for (size_t part = 0; part < 2; ++part) {
            const soft_fit_t *some = &fits[part * groups * 8 + first];
            const soft_fit_t fit = soft_join(some, normals, &work.place_weights[first], count);
            float least = 1.0f;
            for (size_t i = 0; i < count; ++i) least = std::min(least, some[i].start + vec3f_dot(some[i].slope, normals[i]));
            // where nothing is in the way surfaces that face a few degrees elsewhere have to keep all the light too
            const float start = fit.start + (least < 0.99999f ? 0.0f : 0.01f * std::sqrt(vec3f_dot(fit.slope, fit.slope)));
            const float numbers[4] = {start, fit.slope.x, fit.slope.y, fit.slope.z};
            std::copy(numbers, numbers + 4, &soft->points[work.place_points[first] * SOFT_POINT_NUMBERS + part * 4]);
        }
    });

    soft_fill_points<SOFT_POINT_NUMBERS>(*soft, &soft->points, pool);
}

} // namespace

size_t soft_add_directions(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    soft_shadows_work_t &work = *soft->work;
    if (work.lookers.size() < pool->size()) work.lookers.resize(pool->size());
    if (work.blocked.size() < pool->size()) work.blocked.resize(pool->size());
    // the light from below comes from the ground, which has to be done for that
    if (work.done == work.from_above) finish_ground(soft);
    const size_t count = std::min(most, (work.done < work.from_above ? work.from_above : work.directions.size()) - work.done);
    pool->parallel_for(count, [&](const size_t item, const unsigned thread) {
        const soft_direction_t &direction = work.directions[work.done + item];
        const soft_view_t view = soft_view(work, direction.direction, direction.radius);
        soft_look(work, view, &work.lookers[thread]);
        add_direction(*soft, view, direction, &work.lookers[thread], &work.blocked[thread]);
    });
    work.done += count;
    if (work.done < work.directions.size()) return count;

    if (work.done == work.from_above) finish_ground(soft);
    finish_points(soft, pool);
    work.lookers = {};
    work.blocked = {};
    work.stage = work.bounces > 0 ? SOFT_SIDES : SOFT_DONE;
    work.done = 0;
    return count;
}

void soft_go_on(soft_shadows_t *soft, thread_pool_t *pool, const size_t most) {
    for (size_t left = std::max<size_t>(most, 1); left > 0 && soft->work;) {
        size_t did = 0;
        switch (soft->work->stage) {
        case SOFT_PLACES: did = soft_find_places(soft, pool, left); break;
        case SOFT_DIRECTIONS: did = soft_add_directions(soft, pool, left); break;
        case SOFT_SIDES: did = soft_find_sides(soft, pool, left); break;
        case SOFT_HITS: did = soft_find_hits(soft, pool, left); break;
        case SOFT_BOUNCES: did = soft_bounce(soft, pool); break;
        case SOFT_DONE: break;
        }
        if (soft->work->stage == SOFT_DONE) {
            soft->work.reset();
            soft->ready = true;
        }
        left -= std::min(did, left);
    }
}

level_light_t light_on_level(const environment_t &environment, const float brightness, const lighting_t &lighting, const mat4f_t &rotation) {
    const __m256 zero = _mm256_setzero_ps();
    const rgb8_t around = environment_irradiance(environment, zero, _mm256_set1_ps(1.0f), zero);
    level_light_t out{};
    out.around = {_mm256_cvtss_f32(around.r) * brightness, _mm256_cvtss_f32(around.g) * brightness, _mm256_cvtss_f32(around.b) * brightness};
    out.all = out.around;
    for (int i = 0; i < std::clamp(lighting.count, 0, MAX_LIGHTS); ++i) {
        const directional_light_t &light = lighting.lights[i];
        const vec3f_t d = light.follow_camera ? turn_back(rotation, light.direction) : light.direction;
        const float length = std::sqrt(vec3f_dot(d, d));
        if (!(length > 0.0f) || !(d.y > 0.0f)) continue;
        out.lights[i] = {light.diffuse.x * d.y / length, light.diffuse.y * d.y / length, light.diffuse.z * d.y / length};
        out.all = vec3f_add(out.all, out.lights[i]);
    }
    return out;
}

bool soft_shadows_ready(const soft_shadows_t &soft) {
    const size_t points = static_cast<size_t>(soft.size[0]) * soft.size[1] * soft.size[2];
    return soft.ready && soft.step > 0.0f && std::min({soft.size[0], soft.size[1], soft.size[2]}) >= 2 && soft.points.size() == points * SOFT_POINT_NUMBERS &&
           (soft.ground_light.empty() || soft.ground_light.size() == SOFT_GROUND_VALUES);
}

soft_lookup_t soft_lookup(const soft_shadows_t &soft, const float turn) {
    soft_lookup_t out;
    if (!soft.points.empty()) out.points = soft.points.data();
    if (!soft.points.empty() && soft.bounced.size() == soft.points.size() / SOFT_POINT_NUMBERS * SOFT_BOUNCED_NUMBERS) out.bounced = soft.bounced.data();
    out.turn_cos = std::cos(turn);
    out.turn_sin = std::sin(turn);
    out.last = {static_cast<float>(soft.size[0] - 1), static_cast<float>(soft.size[1] - 1), static_cast<float>(soft.size[2] - 1)};
    out.row = static_cast<int>(soft.size[0]);
    out.layer = static_cast<int>(soft.size[0] * soft.size[1]);
    if (soft.ground_light.empty()) return out;
    out.ground = soft.ground_light.data();
    if (out.bounced && soft.ground_bounced.size() == size_t{SOFT_GROUND_BOUNCED_SIZE} * SOFT_GROUND_BOUNCED_SIZE * 4) out.ground_bounced = soft.ground_bounced.data();
    out.height = (soft.ground - soft.low.y) / soft.step;
    for (int i = 0; i < SOFT_SQUARES; ++i) {
        const soft_square_t &square = soft.squares[i];
        out.squares[i] = {soft.step / square.step, (soft.low.x - square.x) / square.step, (soft.low.z - square.z) / square.step};
    }
    for (int i = 0; i < 2; ++i) {
        // some more steps than the grid has, so that the light changes slowly where the values get farther apart
        const float half = 0.5f * (i == 0 ? out.last.x : out.last.z), near = half + 2.0f;
        out.spread[i] = {std::floor(half + 0.5f), near, 0.5f * static_cast<float>(SOFT_GROUND_BOUNCED_SIZE - 1) - near};
    }
    return out;
}

} // namespace render_detail

} // namespace openrast
