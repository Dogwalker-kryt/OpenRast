/**
 * @file
 * @brief the soft shadows on the ground: what a direction sees of the meshes gets blurred into their shadow, which is added to the
 *        values of the ground, and in the end those become how much light is left
 */

#include "../rasterizer/simd/loads.hpp"
#include "soft_shadows_detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace openrast {

using namespace render_detail;

namespace {

/**
 * @brief some cells next to each other
 */
struct cells_t {
    int first, last; // both belong to them
};

/**
 * @brief the shadow of a direction is a sum of pictures. each has half as many cells along both axes as the one before, and those
 *        of the first one are as big as the texels of the depth map
 */
struct pictures_t {
    static constexpr int MOST = 7;
    int room;                // they all go this many texels further than the map on every side
    int size;                // cells per side of the first one
    int last;                // the number of the last one, which has 8 x 8 cells: 8 of them get added at a time
    size_t starts[MOST + 2]; // where they begin in soft_looker_t::shadow, and where one more would begin and end

    /**
     * @param map_size soft_shadows_work_t::map_size
     */
    explicit pictures_t(const int map_size) : room(map_size / 2), size(map_size * 2), last(__builtin_ctz(static_cast<unsigned>(size)) - 3), starts{} {
        for (int i = 0; i <= last + 1; ++i) starts[i + 1] = starts[i] + static_cast<size_t>(size >> i) * static_cast<size_t>(size >> i);
    }
};

/**
 * @brief adds a picture to the one before it, which has twice as many cells along both axes, without any edges between its cells
 * @param size cells of from along both axes, a multiple of 8
 * @param rows, columns the cells of from that can have something. those next to them are 0, a row and two columns on every side.
 *        what is in the others doesn't matter
 */
void add_smoothly(const float *from, const int size, const cells_t rows, const cells_t columns, float *to) {
    // the middle of a cell is a quarter of a big cell away from the middle of the one it is in
    const __m256 most = _mm256_set1_ps(0.75f), rest = _mm256_set1_ps(0.25f);
    const auto mix = [&](const __m256 near, const __m256 next) { return _mm256_fmadd_ps(near, most, _mm256_mul_ps(next, rest)); };
    const int first = (columns.first - 1) / 8 * 8;
    for (int y = rows.first * 2 - 1; y <= rows.last * 2 + 2; ++y) {
        const float *near = from + static_cast<ptrdiff_t>(y / 2) * size, *next = near + (y % 2 == 0 ? -size : size);
        float *out = to + static_cast<ptrdiff_t>(y) * 2 * size;
        const auto at = [&](const int x) { return mix(_mm256_loadu_ps(near + x), _mm256_loadu_ps(next + x)); };
        for (int x = first; x <= columns.last + 1; x += 8) {
            const __m256 middle = at(x), left = mix(middle, at(x - 1)), right = mix(middle, at(x + 1));
            const __m256 low = _mm256_unpacklo_ps(left, right), high = _mm256_unpackhi_ps(left, right);
            _mm256_storeu_ps(out + x * 2, _mm256_add_ps(_mm256_loadu_ps(out + x * 2), _mm256_permute2f128_ps(low, high, 0x20)));
            _mm256_storeu_ps(out + x * 2 + 8, _mm256_add_ps(_mm256_loadu_ps(out + x * 2 + 8), _mm256_permute2f128_ps(low, high, 0x31)));
        }
    }
}

/**
 * @brief how much of the light from a direction doesn't get to the ground
 */
struct ground_shadow_t {
    const float *cells;    // size * size, row by row. it is a sum, so it can get bigger than 1
    int size, room;        // see pictures_t
    cells_t rows, columns; // those that can have something. the ones next to them are 0
};

/**
 * @brief blurs what is in the way of the light: the higher above the ground it is the more of the ground gets a part of its shadow
 * @param ground a place on it, world space
 * @param looker after soft_look()
 */
ground_shadow_t throw_shadow(const soft_view_t &view, const vec3f_t ground, soft_looker_t *looker) {
    // a step along the ground changes the texel and the depth. a step along x and one along z say how much the depth of the ground
    // changes from texel to texel
    const mat4f_t &m = view.world_to_texel;
    const float *u = m.m[0], *v = m.m[1], *z = m.m[2];
    const float area = u[0] * v[2] - v[0] * u[2];
    const float across = area != 0.0f ? (z[0] * v[2] - v[0] * z[2]) / area : 0.0f, down = area != 0.0f ? (u[0] * z[2] - z[0] * u[2]) / area : 0.0f;
    // what lies on the ground isn't in the way. the corners of what the map shows are only as exact as 1/16 texel
    const float bias = view.bias + 0.1f * (std::fabs(across) + std::fabs(down));
    const vec3f_t at = place_of(m, ground);
    const float start = at.z - across * (at.x - 0.5f) - down * (at.y - 0.5f); // the depth of the ground in the middle of the first texel

    // the cells of every picture that can have something: what gets drawn there, and what comes from the next picture. those around
    // them get empty too, all others still have what is left from another direction
    const pictures_t pictures(view.size);
    const int last = pictures.last, room = pictures.room, size = pictures.size;
    const auto seen = [&view](const float reach) -> cells_t {
        const float half = 0.5f * static_cast<float>(view.size);
        return {std::max(static_cast<int>(half - reach), 0), std::min(static_cast<int>(half + reach), view.size - 1)};
    };
    const cells_t map_rows = seen(view.reach_y), map_columns = seen(view.reach_x);
    std::array<cells_t, pictures_t::MOST> rows, columns;
    looker->shadow.resize(pictures.starts[last + 2]);
    for (int i = last; i >= 0; --i) {
        const auto cells = [i, last, room](const cells_t map, std::array<cells_t, pictures_t::MOST> *all) {
            const size_t p = static_cast<size_t>(i);
            cells_t &out = (*all)[p];
            out = {(map.first + room) >> i, (map.last + room) >> i};
            if (i < last) out = {std::min(out.first, (*all)[p + 1].first * 2 - 1), std::max(out.last, (*all)[p + 1].last * 2 + 2)};
            return out;
        };
        const cells_t r = cells(map_rows, &rows), c = cells(map_columns, &columns);
        float *picture = &looker->shadow[pictures.starts[i]];
        for (int y = r.first - 1; y <= r.last + 1; ++y) {
            float *row = picture + static_cast<ptrdiff_t>(y) * (size >> i);
            std::fill(row + c.first - 2, row + c.last + 3, 0.0f);
        }
    }

    // what gets drawn into a picture whose cells have s * s texels ends up as blurred as in a circle with the radius
    // 2 * sqrt((s * s - 1) / 3), by all the steps from picture to picture. so every texel goes to the two pictures between which
    // 1 + 3 / 4 * radius * radius lies, the closer one gets more of it
    const __m256 per_square = _mm256_set1_ps(0.75f * view.spread * view.spread);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    for (int y = map_rows.first; y <= map_rows.last; ++y) {
        const __m256 row = _mm256_set1_ps(start + down * static_cast<float>(y));
        const float *depth = &looker->depth[static_cast<size_t>(y) * static_cast<size_t>(view.size)];
        std::array<float *, pictures_t::MOST + 1> cells; // the row in every picture, and in one more that nobody looks at
        for (int i = 0; i <= last + 1; ++i) cells[static_cast<size_t>(i)] = &looker->shadow[pictures.starts[i] + static_cast<size_t>((y + room) >> i) * static_cast<size_t>(size >> i)];
        for (int x = map_columns.first / 8 * 8; x <= map_columns.last; x += 8) {
            const __m256 column = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
            const __m256 distance = _mm256_sub_ps(_mm256_fmadd_ps(column, _mm256_set1_ps(across), row), _mm256_loadu_ps(depth + x));
            int above = _mm256_movemask_ps(_mm256_cmp_ps(distance, _mm256_set1_ps(bias), _CMP_GT_OQ));
            if (above == 0) continue;

            const __m256 texels = _mm256_fmadd_ps(_mm256_mul_ps(distance, distance), per_square, one);
            // a cell of the picture i has 4^i texels, and i is half of the exponent of that
            const __m256i exponent = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(texels), 23), _mm256_set1_epi32(127));
            const __m256i picture = _mm256_min_epi32(_mm256_srli_epi32(exponent, 1), _mm256_set1_epi32(last));
            const __m256 per_cell = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), _mm256_slli_epi32(picture, 1)), 23));
            const __m256 to_next = _mm256_mul_ps(_mm256_fmsub_ps(texels, per_cell, one), _mm256_set1_ps(1.0f / 3.0f));
            // nothing is blurred more than in the last one
            const __m256 is_last = _mm256_castsi256_ps(_mm256_cmpeq_epi32(picture, _mm256_set1_epi32(last)));
            const __m256 share = _mm256_andnot_ps(is_last, _mm256_min_ps(_mm256_max_ps(to_next, zero), one));
            alignas(32) int32_t numbers[8];
            alignas(32) float here[8], next[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(numbers), picture);
            _mm256_store_ps(here, _mm256_mul_ps(_mm256_sub_ps(one, share), per_cell));
            _mm256_store_ps(next, _mm256_mul_ps(_mm256_mul_ps(share, per_cell), _mm256_set1_ps(0.25f)));
            for (; above != 0; above &= above - 1) {
                const int lane = __builtin_ctz(static_cast<unsigned>(above)), at_column = x + lane + room;
                const int32_t i = numbers[lane];
                cells[static_cast<size_t>(i)][at_column >> i] += here[lane];
                cells[static_cast<size_t>(i) + 1][at_column >> (i + 1)] += next[lane];
            }
        }
    }
    for (int i = last; i > 0; --i) {
        const size_t p = static_cast<size_t>(i);
        add_smoothly(&looker->shadow[pictures.starts[i]], size >> i, rows[p], columns[p], &looker->shadow[pictures.starts[i - 1]]);
    }
    return {looker->shadow.data(), size, room, rows[0], columns[0]};
}

/**
 * @brief 8 places in a shadow, blended between the cells
 * @param u, v where they are, in cells from the middle of the first one
 * @return from 0 to 1. places beyond ground_shadow_t::rows and columns count as next to them, where it is 0
 */
__always_inline __m256 look_up(const ground_shadow_t &shadow, const __m256 u, const __m256 v) {
    const auto between = [](const __m256 at, const cells_t cells, __m256 *first) {
        const __m256 inside = _mm256_min_ps(_mm256_max_ps(at, _mm256_set1_ps(static_cast<float>(cells.first - 1))), _mm256_set1_ps(static_cast<float>(cells.last + 1)));
        *first = _mm256_min_ps(_mm256_floor_ps(inside), _mm256_set1_ps(static_cast<float>(cells.last)));
        return _mm256_sub_ps(inside, *first);
    };
    __m256 column, row;
    const __m256 fx = between(u, shadow.columns, &column), fy = between(v, shadow.rows, &row);
    const __m256i first = _mm256_cvttps_epi32(_mm256_fmadd_ps(row, _mm256_set1_ps(static_cast<float>(shadow.size)), column));
    const auto mix = [&fx](const openrast::simd::two8_t cells) {
        const __m256 a = _mm256_castsi256_ps(cells.first);
        return _mm256_fmadd_ps(_mm256_sub_ps(_mm256_castsi256_ps(cells.second), a), fx, a);
    };
    const __m256 above = mix(openrast::simd::load8_twice(shadow.cells, first)), below = mix(openrast::simd::load8_twice(shadow.cells + shadow.size, first));
    return _mm256_min_ps(_mm256_fmadd_ps(_mm256_sub_ps(below, above), fy, above), _mm256_set1_ps(1.0f));
}

} // namespace

namespace render_detail {

void soft_shade_ground(const soft_shadows_t &soft, const soft_view_t &view, const soft_direction_t &direction, soft_looker_t *looker, int32_t *values) {
    const soft_shadows_work_t &work = *soft.work;
    if (!std::isfinite(soft.ground) || !(direction.direction.y > 0.0f) || !(work.center.y + work.half.y > soft.ground)) return;
    const ground_shadow_t shadow = throw_shadow(view, {work.center.x, soft.ground, work.center.z}, looker);
    const float (&to_texel)[4][4] = view.world_to_texel.m;
    const soft_whole_t whole = soft_whole(work);
    const __m256 light = _mm256_set1_ps(direction.light * direction.direction.y * whole.light), size_of_it = _mm256_set1_ps(direction.size * direction.direction.y * whole.size);
    const size_t evenly = soft_ground_values(soft);
    for (const soft_square_t &square : soft.squares) {
        const uint32_t size = square.size;
        // from value to value along a row the place in the shadow moves by this much
        const float right = to_texel[0][0] * square.step, down = to_texel[1][0] * square.step;
        for (uint32_t row = 0; row < size; ++row, values += size) {
            const float z = square.z + square.step * static_cast<float>(row);
            const auto start = [&](const float *r) { return r[0] * square.x + r[1] * soft.ground + r[2] * z + r[3] + static_cast<float>(shadow.room) - 0.5f; };
            const float u = start(to_texel[0]), v = start(to_texel[1]);
            // only the values of the row that the shadow can reach
            float from = 0.0f, to = static_cast<float>(size - 1);
            const auto keep = [&](const float at, const float step, const cells_t cells) {
                const float before = static_cast<float>(cells.first - 1) - at, behind = static_cast<float>(cells.last + 1) - at;
                if (step == 0.0f) {
                    if (before > 0.0f || behind < 0.0f) to = -1.0f;
                    return;
                }
                from = std::max(from, std::min(before / step, behind / step));
                to = std::min(to, std::max(before / step, behind / step));
            };
            keep(u, right, shadow.columns);
            keep(v, down, shadow.rows);
            if (!(from <= to)) continue;
            for (uint32_t column = static_cast<uint32_t>(from) / 8 * 8; column <= static_cast<uint32_t>(to); column += 8) {
                const __m256 along = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(column)), _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
                const __m256 blocked = look_up(shadow, _mm256_fmadd_ps(along, _mm256_set1_ps(right), _mm256_set1_ps(u)), _mm256_fmadd_ps(along, _mm256_set1_ps(down), _mm256_set1_ps(v)));
                soft_add(values + column, _mm256_mul_ps(blocked, light));
                if (work.guess) soft_add(values + column + evenly, _mm256_mul_ps(blocked, size_of_it));
            }
        }
    }
}

void soft_finish_ground(soft_shadows_t *soft) {
    if (!std::isfinite(soft->ground)) return;
    soft_shadows_work_t &work = *soft->work;
    const size_t count = soft_ground_values(*soft);
    // from the sums to how much is left
    const auto left = [&](const size_t first, const float soft_direction_t::*amount, const float whole) {
        double all = 0.0;
        for (size_t i = 0; i < work.from_above; ++i) all += static_cast<double>(work.directions[i].*amount * work.directions[i].direction.y * whole);
        const float to_share = all > 0.0 ? static_cast<float>(1.0 / all) : 0.0f;
        std::vector<float> out(count);
        for (size_t i = 0; i < count; i += 8) {
            const __m256 missing = _mm256_mul_ps(_mm256_cvtepi32_ps(soft_sum(work.blocked, first + i)), _mm256_set1_ps(to_share));
            _mm256_storeu_ps(&out[i], _mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), missing), _mm256_setzero_ps()));
        }
        return out;
    };
    const auto pack = [](const float v) { return static_cast<uint16_t>(std::clamp(v, 0.0f, 1.0f) * 65535.0f + 0.5f); };
    const size_t first = soft_place_sums(work);
    std::vector<float> light = left(first, &soft_direction_t::light, soft_whole(work).light);
    if (work.guess) {
        const std::vector<float> open = left(first + count, &soft_direction_t::size, soft_whole(work).size);
        work.ground_open.resize(count);
        for (size_t i = 0; i < count; ++i) work.ground_open[i] = pack(open[i]);
    }

    // towards the border the wide square fades into the ground beyond, which has all the light, and the fine one into the wide
    // one, so nobody sees where they end
    const auto fade = [](const uint32_t x, const uint32_t z, const uint32_t size, const float values) {
        const uint32_t to_border = std::min(std::min(x, size - 1 - x), std::min(z, size - 1 - z));
        const float t = std::min(static_cast<float>(to_border) / values, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    const soft_square_t &fine = soft->squares[0], &wide = soft->squares[1];
    float *wide_light = light.data() + size_t{fine.size} * fine.size;
    for (uint32_t z = 0; z < wide.size; ++z) {
        for (uint32_t x = 0; x < wide.size; ++x) {
            float &v = wide_light[static_cast<size_t>(z) * wide.size + x];
            v = 1.0f - (1.0f - v) * fade(x, z, wide.size, 0.1f * static_cast<float>(wide.size));
        }
    }
    const auto wide_at = [&](const float x, const float z) {
        const float end = static_cast<float>(wide.size - 1);
        const float u = std::clamp((x - wide.x) / wide.step, 0.0f, end), v = std::clamp((z - wide.z) / wide.step, 0.0f, end);
        const uint32_t i = std::min(static_cast<uint32_t>(u), wide.size - 2), j = std::min(static_cast<uint32_t>(v), wide.size - 2);
        const float fx = u - static_cast<float>(i), fz = v - static_cast<float>(j);
        const float *p = wide_light + static_cast<size_t>(j) * wide.size + i, *next = p + wide.size;
        const float top = p[0] + (p[1] - p[0]) * fx, bottom = next[0] + (next[1] - next[0]) * fx;
        return top + (bottom - top) * fz;
    };
    for (uint32_t z = 0; z < fine.size; ++z) {
        for (uint32_t x = 0; x < fine.size; ++x) {
            const float share = fade(x, z, fine.size, 0.05f * static_cast<float>(fine.size));
            if (share >= 1.0f) continue;
            float &v = light[static_cast<size_t>(z) * fine.size + x];
            const float around = wide_at(fine.x + fine.step * static_cast<float>(x), fine.z + fine.step * static_cast<float>(z));
            v = around + (v - around) * share;
        }
    }

    soft->ground_light.resize(light.size());
    for (size_t i = 0; i < light.size(); ++i) soft->ground_light[i] = pack(light[i]);
    // what it gives back also lacks the light with the shadow map
    for (size_t i = 0; i < work.sun.size(); ++i) {
        work.sun[i] = pack(1.0f - work.around_share * (1.0f - light[i]) - work.sun_share * (1.0f - static_cast<float>(work.sun[i]) * (1.0f / 65535.0f)));
    }
}

} // namespace render_detail

} // namespace openrast
