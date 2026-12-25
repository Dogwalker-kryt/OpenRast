/**
 * @file
 * @brief the edges of shadows, and the tables that say where there are none
 */

#include "shadow_filter.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>

namespace openrast {

namespace {

constexpr int COPIES = shadow_search_t::COPIES;
constexpr int TABLES = shadow_search_t::TABLES;
// a surface isn't looked at as steeper than this seen from the light, texels of depth per texel
constexpr float STEEPEST = 1000.0f;
// and what is steeper than this between the texels in the middle of a cell isn't a surface but the edge of one
constexpr float STEEPEST_PLANE = 20.0f;
// the smallest circle around a place covers a bit of the texels whose middles are less than this far away: sqrt(r^2 + r)
constexpr float LEAST_REACH = 1.9365f;
static_assert(LEAST_REACH * LEAST_REACH >= SHADOW_LEAST_RADIUS * (SHADOW_LEAST_RADIUS + 1.0f) && LEAST_REACH < SHADOW_NORMAL_OFFSET);

constexpr auto SMALLER = [](const __m256 a, const __m256 b) { return _mm256_min_ps(a, b); };
constexpr auto BIGGER = [](const __m256 a, const __m256 b) { return _mm256_max_ps(a, b); };

/**
 * @return op of the 4 values in the lower half of each v[k] in lane k, and of those in its upper half in lane k + 4
 */
template <typename Op>
__always_inline __m256 over_columns(const __m256 *v, const Op op) {
    const __m256 a = op(_mm256_unpacklo_ps(v[0], v[1]), _mm256_unpackhi_ps(v[0], v[1]));
    const __m256 b = op(_mm256_unpacklo_ps(v[2], v[3]), _mm256_unpackhi_ps(v[2], v[3]));
    return op(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 2, 3, 2)));
}

// a circle covers a texel with weight() of how far away its middle is. its radius is at least 1: the texels around the edge count
// in part then, so that nothing jumps when the place moves, and the weights of all texels add up to about the area of the circle
__always_inline __m256 weight(const __m256 squared_distance, const __m256 radius, const __m256 per_radius) {
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 inside = _mm256_fmadd_ps(half, _mm256_fnmadd_ps(squared_distance, per_radius, radius), half);
    return _mm256_max_ps(_mm256_min_ps(inside, _mm256_set1_ps(1.0f)), _mm256_setzero_ps());
}

// ------------------------------------------------------------------ the copies

/**
 * @brief where in its cell of the map the texel of a copy is
 */
struct spreads_t {
    // the texel that row n, and column n, of a copy takes
    uint32_t texel[COPIES][1 << (COPIES - 1)];
    // its middle, as a share of the cell. they repeat, so that 16 in a row can be loaded from everywhere
    float middle[COPIES][(1 << (COPIES - 1)) + 16];
};

constexpr spreads_t make_spreads() {
    spreads_t out{};
    for (int copy = 0; copy < COPIES; ++copy) {
        const uint32_t count = 1u << copy;
        for (uint32_t n = 0; n < count; ++n) {
            // the bits the other way round: neighbours are far apart, and together they take every texel
            uint32_t turned = 0;
            for (int bit = 0; bit < copy; ++bit) turned |= ((n >> bit) & 1u) << (copy - 1 - bit);
            out.texel[copy][n] = turned;
        }
        for (uint32_t n = 0; n < (1u << (COPIES - 1)) + 16; ++n) {
            out.middle[copy][n] = (static_cast<float>(out.texel[copy][n % count]) + 0.5f) / static_cast<float>(count);
        }
    }
    return out;
}

constexpr spreads_t SPREADS = make_spreads();

/**
 * @brief the texels of a copy that a circle can cover, and where they are
 */
struct window_t {
    int copy;
    const float *texels;
    ptrdiff_t stride;
    int rows;
    __m256 x[2]; // of the columns from the place, 8 each, without the part every row has for itself
    __m256 y[2];
    const float *middle;
    int first_row;

    /**
     * @brief how far the middles of 8 texels are from the place
     */
    __always_inline void distances(const int row, const int half, __m256 *dx, __m256 *dy) const {
        const int period = (1 << (COPIES - 1)) - 1;
        *dx = _mm256_add_ps(x[half], _mm256_set1_ps(middle[(first_row + row) & period]));
        *dy = _mm256_add_ps(y[half], _mm256_set1_ps(static_cast<float>(row)));
    }
};

/**
 * @brief some texels at the edge of the map, or of a copy, infinitely far away where they are outside
 * @param left, top the first one. nothing is inside when they are too big for an int
 */
void copy_texels(const float *texels, const int size, const float left, const float top, const int columns, const int rows, float *out) {
    const auto far_out = static_cast<float>(size) + 1024.0f;
    const int first_column = static_cast<int>(std::min(std::max(-1024.0f, left), far_out)), first_row = static_cast<int>(std::min(std::max(-1024.0f, top), far_out));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < columns; ++c) {
            const int x = first_column + c, y = first_row + r;
            const bool inside = x >= 0 && y >= 0 && x < size && y < size;
            out[r * columns + c] = inside ? texels[static_cast<size_t>(y) * static_cast<size_t>(size) + static_cast<size_t>(x)] : INFINITY;
        }
    }
}

/**
 * @param copy which one, 0 is the map
 * @param u, v the place in texels of the copy
 * @param reach how far from there the middles of texels count, 3.5 for 8 columns and 7.5 for 16
 * @param room for 16 x 16 texels, when some of them are outside of the map
 */
__always_inline window_t window_of(const shadow8_t &shadow, const int copy, const float u, const float v, const float reach, const int columns, float *room) {
    const float left = std::floor(u - reach), top = std::floor(v - reach);
    const int first_column = static_cast<int>(left);
    window_t out;
    out.copy = copy;
    out.first_row = static_cast<int>(top);
    out.rows = static_cast<int>(std::ceil(v + reach)) - out.first_row;
    out.middle = SPREADS.middle[copy];
    const float *in_cells = out.middle + (first_column & ((1 << (COPIES - 1)) - 1));
    const __m256 lane = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
    out.x[0] = _mm256_add_ps(lane, _mm256_set1_ps(left - u));
    out.x[1] = _mm256_add_ps(lane, _mm256_set1_ps(left - u + 8.0f));
    out.y[0] = _mm256_add_ps(_mm256_loadu_ps(in_cells), _mm256_set1_ps(top - v));
    out.y[1] = _mm256_add_ps(_mm256_loadu_ps(in_cells + 8), _mm256_set1_ps(top - v));

    const shadow_search_t &search = *shadow.search;
    const float *texels = copy == 0 ? shadow.depth : search.copies.data() + search.copy_begin[copy];
    const int size = search.copy_size[copy];
    if (first_column >= 0 && out.first_row >= 0 && first_column + columns <= size && out.first_row + out.rows <= size) {
        out.texels = texels + static_cast<size_t>(out.first_row) * static_cast<size_t>(size) + first_column;
        out.stride = size;
        return out;
    }
    copy_texels(texels, size, left, top, columns, out.rows, room);
    out.texels = room;
    out.stride = columns;
    return out;
}

// the first look at a big circle is for its average only, and gets along with fewer texels
constexpr float FIRST_LOOK_RADIUS = 3.0f;

/**
 * @return the first copy in whose texels a circle isn't bigger than most
 */
__always_inline int copy_for(const float radius, const float per_most) {
    const float times = std::max(radius * per_most, 1.0f);
    uint32_t bits;
    __builtin_memcpy(&bits, &times, sizeof(bits));
    return std::min(static_cast<int>((bits - 1) >> 23) - 126, COPIES - 1);
}

__always_inline float sum_of(const __m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));
}

// ------------------------------------------------------------------ one place

/**
 * @brief a place that is looked up, with something far away around it
 */
struct place_t {
    float u, v, z;
    float du, dv;  // how much deeper the surface gets per texel to the right and down
    float steep;   // and in the direction in which it gets deeper the fastest
    float biggest; // the radius that the nearest thing to the light around would get
};

/**
 * @brief what is in the smallest circle around a place
 */
struct close_by_t {
    float past;    // how much light gets past the things in it that aren't far away
    float nearest; // the depth closest to the light in the 4 x 4 texels around the place
};

/**
 * @param from the first of the 4 x 4 texels around the place
 * @param stride from one row of them to the next
 * @param fx, fy from the middle of the texel in column 1, row 1 to the place, 0 to 1
 */
__always_inline close_by_t look_close_by(const shadow8_t &shadow, const float *from, const ptrdiff_t stride, const float fx, const float fy, const float z) {
    const __m128 a = _mm_loadu_ps(from), b = _mm_loadu_ps(from + stride), c = _mm_loadu_ps(from + 2 * stride), d = _mm_loadu_ps(from + 3 * stride);
    // what is nearer to the light is in the way, and far away. infinity minus infinity is nan, std::max takes the other one then
    const float reference = z - shadow.bias, until = std::max(-INFINITY, z - shadow.wide);
    // mostly all of the texels are in the way or none, and all of those are far away or none. that takes the nearest one and minus
    // the farthest one
    const __m128 low = _mm_min_ps(_mm_min_ps(a, b), _mm_min_ps(c, d));
    const __m128 high = _mm_xor_ps(_mm_max_ps(_mm_max_ps(a, b), _mm_max_ps(c, d)), _mm_set1_ps(-0.0f));
    const __m128 two = _mm_min_ps(_mm_unpacklo_ps(low, high), _mm_unpackhi_ps(low, high));
    const __m128 ends = _mm_min_ps(two, _mm_movehl_ps(two, two));
    const int some = _mm_movemask_ps(_mm_cmple_ps(_mm_movelh_ps(ends, ends), _mm_setr_ps(reference, -reference, until, -until)));
    const float nearest = _mm_cvtss_f32(ends);
    if ((some & 1) == 0 || (some & 8) == 0) return {1.0f, nearest}; // none is in the way, or all are far away
    if ((some & 6) == 0) return {0.0f, nearest};                    // all are in the way, and none is far away

    // weight() is r / 2 + 1 / 2 - d^2 / (2 r) before it gets cut off. two rows of texels at once
    constexpr float PER_SQUARE = 0.5f / SHADOW_LEAST_RADIUS;
    const __m128 steps = _mm_setr_ps(-1.0f, 0.0f, 1.0f, 2.0f), per_square = _mm_set1_ps(PER_SQUARE);
    const __m128 dx = _mm_sub_ps(steps, _mm_set1_ps(fx)), dy = _mm_sub_ps(steps, _mm_set1_ps(fy));
    const __m256 of_column = _mm256_set_m128(_mm_mul_ps(_mm_mul_ps(dx, dx), per_square), _mm_mul_ps(_mm_mul_ps(dx, dx), per_square));
    const __m128 of_row = _mm_fnmadd_ps(_mm_mul_ps(dy, dy), per_square, _mm_set1_ps(0.5f * SHADOW_LEAST_RADIUS + 0.5f));
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    __m256 all = zero, blocked = zero;
    const auto add_rows = [&](const __m256 texels, const __m256 of_rows) {
        const __m256 share = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(of_rows, of_column), one), zero);
        const __m256 in_the_way = _mm256_and_ps(_mm256_cmp_ps(texels, _mm256_set1_ps(reference), _CMP_LT_OQ), _mm256_cmp_ps(texels, _mm256_set1_ps(until), _CMP_GE_OQ));
        all = _mm256_add_ps(all, share);
        blocked = _mm256_add_ps(blocked, _mm256_and_ps(share, in_the_way));
    };
    add_rows(_mm256_set_m128(b, a), _mm256_set_m128(_mm_permute_ps(of_row, _MM_SHUFFLE(1, 1, 1, 1)), _mm_permute_ps(of_row, _MM_SHUFFLE(0, 0, 0, 0))));
    add_rows(_mm256_set_m128(d, c), _mm256_set_m128(_mm_permute_ps(of_row, _MM_SHUFFLE(3, 3, 3, 3)), _mm_permute_ps(of_row, _MM_SHUFFLE(2, 2, 2, 2))));
    return {1.0f - sum_of(blocked) / sum_of(all), nearest};
}

/**
 * @brief what is in the smallest circle around a place
 */
__always_inline close_by_t look_close_by(const shadow8_t &shadow, const float u, const float v, const float z) {
    // the 4 x 4 texels around it. texel i has its middle at i + 0.5
    const float x = u - 0.5f, y = v - 0.5f, x0 = std::floor(x), y0 = std::floor(y);
    const float left = x0 - 1.0f, top = y0 - 1.0f;
    if (std::min(left, top) >= 0.0f && std::max(left, top) <= static_cast<float>(shadow.size - 4)) {
        const float *from = shadow.depth + static_cast<size_t>(static_cast<int>(top)) * static_cast<size_t>(shadow.size) + static_cast<size_t>(static_cast<int>(left));
        // the pixels next to these are soon looked up too, and rows are too far apart for the CPU to guess that
        const auto bytes = reinterpret_cast<uintptr_t>(from), row = static_cast<uintptr_t>(shadow.size) * sizeof(float);
        _mm_prefetch(reinterpret_cast<const char *>(bytes - row), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(bytes + 4 * row), _MM_HINT_T0);
        return look_close_by(shadow, from, shadow.size, x - x0, y - y0, z);
    }
    alignas(16) float texels[16];
    copy_texels(shadow.depth, shadow.size, left, top, 4, 4, texels);
    return look_close_by(shadow, texels, 4, x - x0, y - y0, z);
}

enum found_t { NOTHING_FAR, ALL_BLOCKED, SOME_FAR };

/**
 * @brief whether it takes any work to find out how much light gets past the things that are far away: mostly there are none in the
 *        biggest circle after all, or all of it is in the way
 * @param window the biggest circle in the map itself, a copy could miss something that another one has
 */
__always_inline found_t look_around(const shadow8_t &shadow, const place_t &p, const window_t &window) {
    const float reach = p.biggest + 0.5f;
    const int halves = reach > 3.5f ? 2 : 1;
    const __m256 z = _mm256_set1_ps(p.z), dark_from = _mm256_set1_ps(shadow.bias + p.steep * reach);
    int far = 0, open = 0;
    for (int half = 0; half < halves; ++half) {
        __m256 nearest = _mm256_loadu_ps(window.texels + half * 8), farthest = nearest;
        for (int row = 1; row < window.rows; ++row) {
            const __m256 depth = _mm256_loadu_ps(window.texels + row * window.stride + half * 8);
            nearest = _mm256_min_ps(nearest, depth);
            farthest = _mm256_max_ps(farthest, depth);
        }
        const __m256 columns = _mm256_cmp_ps(window.x[half], _mm256_set1_ps(reach), _CMP_LT_OQ); // the others are too far to the right
        far |= _mm256_movemask_ps(_mm256_and_ps(columns, _mm256_cmp_ps(_mm256_sub_ps(z, nearest), _mm256_set1_ps(shadow.wide), _CMP_GT_OQ)));
        open |= _mm256_movemask_ps(_mm256_andnot_ps(_mm256_cmp_ps(_mm256_sub_ps(z, farthest), dark_from, _CMP_GT_OQ), columns));
    }
    return far == 0 ? NOTHING_FAR : open == 0 ? ALL_BLOCKED : SOME_FAR;
}

/**
 * @param close what look_close_by() found, some light has to get past that
 * @param around the biggest circle, in the map itself or another copy
 * @param room for the texels of other windows, those of around aren't needed later
 * @return how much light gets past the things that are far away
 */
__always_inline float past_far_things(const shadow8_t &shadow, const place_t &p, const close_by_t close, const window_t &around, float *room) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    const __m256 z = _mm256_set1_ps(p.z), wide = _mm256_set1_ps(shadow.wide);
    // how far away are they, on average? the ones count that the light's cone meets: a texel does when it is in the circle that
    // something as far away as its depth gets, and for the more the smaller that is
    float part, radius;
    {
        const int copy = copy_for(p.biggest, 1.0f / FIRST_LOOK_RADIUS);
        const float shrink = 1.0f / static_cast<float>(1 << copy);
        const window_t w = copy == around.copy ? around : window_of(shadow, copy, p.u * shrink, p.v * shrink, p.biggest * shrink + 0.5f, 8, room);
        const __m256 spread = _mm256_set1_ps(shadow.spread * shrink), biggest = _mm256_set1_ps(p.biggest * shrink);
        __m256 parts = zero, depths = zero;
        for (int row = 0; row < w.rows; ++row) {
            __m256 dx, dy;
            w.distances(row, 0, &dx, &dy);
            const __m256 squared = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
            const __m256 away = _mm256_sub_ps(z, _mm256_loadu_ps(w.texels + row * w.stride));
            const __m256 own = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(away, spread), biggest), one);
            const __m256 per_own = _mm256_div_ps(one, own);
            const __m256 covered = _mm256_mul_ps(_mm256_mul_ps(weight(squared, own, per_own), per_own), per_own);
            const __m256 counts = _mm256_and_ps(covered, _mm256_cmp_ps(away, wide, _CMP_GT_OQ));
            parts = _mm256_add_ps(parts, counts);
            depths = _mm256_fmadd_ps(counts, _mm256_max_ps(away, zero), depths);
        }
        const float sum = sum_of(parts);
        float away = sum_of(depths) / sum;
        if (!(sum > 0.0f)) {
            // a copy has only some of the texels, and thin things may be between them. the place can still be right behind one
            away = p.z - close.nearest;
            if (!(away > shadow.wide)) return 1.0f;
        }
        constexpr float PER_AREA = 0.318309886f; // of a circle with radius 1
        part = sum * PER_AREA;
        // in this order nan gets the smallest one
        radius = std::min(std::max(SHADOW_LEAST_RADIUS, shadow.spread * away), p.biggest);
    }

    // the share of the circle for that which they don't cover. nobody knows what is behind a near thing: its texels are left out.
    // so are those of far ones whose own circle doesn't reach the place, unless there is a lot in the way. where the surface goes
    // on behind the place, things have to be nearer to the light than the surface there
    const int copy = copy_for(radius, 1.0f / SHADOW_COPY_RADIUS);
    const auto times = static_cast<float>(1 << copy);
    const float shrink = 1.0f / times, r = radius * shrink;
    const float reach = r + 0.5f;
    const int halves = reach > 3.5f ? 2 : 1;
    const window_t w = window_of(shadow, copy, p.u * shrink, p.v * shrink, reach, halves * 8, room);
    const __m256 all_r = _mm256_set1_ps(r), per_r = _mm256_set1_ps(1.0f / r), per_two_r = _mm256_set1_ps(0.5f / r);
    const __m256 spread = _mm256_set1_ps(shadow.spread * shrink), at_least = _mm256_set1_ps(std::min(2.0f * part / close.past, 1.0f));
    const __m256 minus_bias = _mm256_set1_ps(-shadow.bias), du = _mm256_set1_ps(-p.du * times), dv = _mm256_set1_ps(-p.dv * times);
    __m256 open = zero, blocked = zero;
    for (int row = 0; row < w.rows; ++row) {
        for (int half = 0; half < halves; ++half) {
            __m256 dx, dy;
            w.distances(row, half, &dx, &dy);
            const __m256 squared = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
            const __m256 share = weight(squared, all_r, per_r);
            const __m256 away = _mm256_sub_ps(z, _mm256_loadu_ps(w.texels + row * w.stride + half * 8));
            const __m256 nearer = _mm256_max_ps(_mm256_fmadd_ps(dx, du, _mm256_mul_ps(dy, dv)), zero);
            const __m256 in_the_way = _mm256_cmp_ps(_mm256_add_ps(away, minus_bias), nearer, _CMP_GT_OQ);
            const __m256 far = _mm256_and_ps(in_the_way, _mm256_cmp_ps(away, wide, _CMP_GT_OQ));
            const __m256 own = _mm256_fmadd_ps(away, spread, one);
            const __m256 reaches = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_fmsub_ps(own, own, squared), per_two_r), at_least), one);
            open = _mm256_add_ps(open, _mm256_andnot_ps(in_the_way, share));
            blocked = _mm256_add_ps(blocked, _mm256_and_ps(_mm256_mul_ps(share, reaches), far));
        }
    }
    const float in_the_way = sum_of(blocked), past = sum_of(open);
    // nothing far away is in the way. but when no texel is open either all of them are near things, and the place is at a gap between
    // those that the copy doesn't have. then it is dark when there is something far away behind that gap
    if (!(in_the_way > 0.0f)) return past > 0.0f || !(p.z - close.nearest > shadow.wide) ? 1.0f : 0.0f;
    return past / (past + in_the_way);
}

} // namespace

__m256 shadow_close_by(const shadow8_t &shadow, const __m256 u, const __m256 v, const __m256 z, const __m256 rest) {
    alignas(32) float us[8], vs[8], zs[8], light[8];
    _mm256_store_ps(us, u);
    _mm256_store_ps(vs, v);
    _mm256_store_ps(zs, z);
    // nan is in shadow
    const int lanes = _mm256_movemask_ps(_mm256_and_ps(rest, _mm256_cmp_ps(z, z, _CMP_ORD_Q)));
    for (int i = 0; i < 8; ++i) light[i] = ((lanes >> i) & 1) != 0 ? look_close_by(shadow, us[i], vs[i], zs[i]).past : 0.0f;
    return _mm256_load_ps(light);
}

__m256 shadow_at_edges(const shadow8_t &shadow, const shadow_places_t &places) {
    const auto all = [](const float f) { return _mm256_set1_ps(f); };
    const auto lanes_of = [](const __m256 mask) { return static_cast<uint32_t>(_mm256_movemask_ps(mask)); };
    const shadow_search_t &search = *shadow.search;
    const __m256 z = places.z, reference = _mm256_sub_ps(z, all(shadow.bias)), one = all(1.0f);
    __m256 lit = places.lit;
    // lanes with nothing far away around, and those that may have something there. nan is in shadow
    __m256 near = _mm256_and_ps(places.rest, places.near);
    __m256 far = _mm256_and_ps(_mm256_andnot_ps(places.near, places.rest), _mm256_cmp_ps(z, z, _CMP_ORD_Q));
    alignas(32) float du[8], dv[8], steep[8], biggest[8]; // of the far ones, see place_t
    if (!_mm256_testz_ps(far, far)) {
        // the cells know what is around for the biggest circle there can be. a place that is close to the light has a smaller one,
        // so there is a table that looks less far around: that with the smallest cells that it can't reach across
        const __m256 reach = shadow8_t::reach_of(shadow.biggest_circle(z));
        const __m256i power = _mm256_srli_epi32(_mm256_sub_epi32(_mm256_castps_si256(reach), _mm256_set1_epi32(1)), 23);
        const __m256i cell_bits = _mm256_sub_epi32(power, _mm256_set1_epi32(126)); // 2 to 8
        const auto of_table = [cell_bits](const int32_t *numbers) { return _mm256_permutevar8x32_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(numbers)), cell_bits); };
        const __m256i last = of_table(search.table_last);
        // what is too big for an int gets the smallest one, that is outside of the map too
        const auto cell = [&](const __m256 place) {
            const __m256i number = _mm256_srav_epi32(_mm256_cvttps_epi32(_mm256_floor_ps(place)), cell_bits);
            return _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(number, _mm256_set1_epi32(2)), _mm256_setzero_si256()), last);
        };
        const __m256i row = _mm256_add_epi32(_mm256_mullo_epi32(cell(places.v), of_table(search.table_stride)), of_table(search.table_begin));
        const openrast::simd::two8_t around = openrast::simd::load8_twice(search.table.data(), _mm256_slli_epi32(_mm256_add_epi32(row, cell(places.u)), 1));
        const __m256 nearest = _mm256_castsi256_ps(around.first), farthest = _mm256_castsi256_ps(around.second);

        // like in lit(), and nothing around can be in the way or everything
        const __m256 some_far = _mm256_cmp_ps(nearest, _mm256_sub_ps(z, all(shadow.wide)), _CMP_LT_OQ);
        const __m256 open = _mm256_or_ps(_mm256_cmp_ps(nearest, reference, _CMP_GE_OQ), _mm256_andnot_ps(some_far, places.open));
        const __m256 blocked = _mm256_or_ps(_mm256_cmp_ps(farthest, reference, _CMP_LT_OQ), places.blocked);
        const __m256 hidden = _mm256_cmp_ps(_mm256_mul_ps(_mm256_sub_ps(reference, farthest), places.facing), _mm256_mul_ps(reach, all(shadow.texel)), _CMP_GT_OQ);
        lit = _mm256_or_ps(lit, _mm256_and_ps(_mm256_and_ps(open, far), one));
        const __m256 left = _mm256_andnot_ps(_mm256_or_ps(open, _mm256_blendv_ps(blocked, hidden, some_far)), far);
        near = _mm256_or_ps(near, _mm256_andnot_ps(some_far, left));
        far = _mm256_and_ps(left, some_far);
        if (!_mm256_testz_ps(far, far)) {
            // how much deeper the surface gets from texel to texel. a step to the right goes away from the light where the normal
            // leans to the right, one down where it leans up
            const auto along = [&places, &all](const vec3f_t axis) {
                return _mm256_fmadd_ps(places.normal[0], all(axis.x), _mm256_fmadd_ps(places.normal[1], all(axis.y), _mm256_mul_ps(places.normal[2], all(axis.z))));
            };
            const auto slope = [&](const __m256 leans) {
                const __m256 per_texel = _mm256_max_ps(_mm256_min_ps(_mm256_div_ps(leans, places.facing), all(STEEPEST)), all(-STEEPEST));
                return _mm256_mul_ps(per_texel, all(shadow.texel));
            };
            const __m256 right = slope(along(shadow.right)), down = slope(_mm256_xor_ps(along(shadow.up), all(-0.0f)));
            _mm256_store_ps(du, right);
            _mm256_store_ps(dv, down);
            _mm256_store_ps(steep, _mm256_sqrt_ps(_mm256_fmadd_ps(right, right, _mm256_mul_ps(down, down))));
            // the biggest circle that something around can have
            const __m256 radius = _mm256_mul_ps(_mm256_sub_ps(z, nearest), all(shadow.spread));
            _mm256_store_ps(biggest, _mm256_min_ps(_mm256_max_ps(radius, all(SHADOW_LEAST_RADIUS)), all(SHADOW_MOST_RADIUS)));
        }
    }

    // where nothing is far away the 4 x 4 texels around a place decide. mostly none of them is in the way, or all are
    const auto first = [&all](const __m256 place) { return _mm256_sub_ps(_mm256_floor_ps(_mm256_sub_ps(place, all(0.5f))), all(1.0f)); };
    const __m256 left = first(places.u), top = first(places.v);
    const __m256 on_map = _mm256_and_ps(_mm256_cmp_ps(_mm256_min_ps(left, top), _mm256_setzero_ps(), _CMP_GE_OQ),
                                        _mm256_cmp_ps(_mm256_max_ps(left, top), all(static_cast<float>(shadow.size - 4)), _CMP_LE_OQ));
    const __m256 looked_up = _mm256_and_ps(near, on_map);
    if (!_mm256_testz_ps(looked_up, looked_up)) { // so the map has 4 x 4 texels
        const __m256i index = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvttps_epi32(top), _mm256_set1_epi32(shadow.size)), _mm256_cvttps_epi32(left));
        openrast::simd::indexes8_t from; // the other lanes look at the first texels of the map
        openrast::simd::store_indexes(_mm256_and_si256(index, _mm256_castps_si256(looked_up)), &from);
        __m256 low[4], high[4];
        for (size_t i = 0; i < 4; ++i) {
            const float *a = shadow.depth + from.at[i], *b = shadow.depth + from.at[i + 4];
            const auto row = [&](const size_t r) {
                const size_t skip = r * static_cast<size_t>(shadow.size);
                return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + skip)), _mm_loadu_ps(b + skip), 1);
            };
            const __m256 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
            low[i] = SMALLER(SMALLER(r0, r1), SMALLER(r2, r3));
            high[i] = BIGGER(BIGGER(r0, r1), BIGGER(r2, r3));
        }
        const __m256 open = _mm256_and_ps(looked_up, _mm256_cmp_ps(over_columns(low, SMALLER), reference, _CMP_GE_OQ));
        const __m256 blocked = _mm256_and_ps(looked_up, _mm256_cmp_ps(over_columns(high, BIGGER), reference, _CMP_LT_OQ));
        lit = _mm256_or_ps(lit, _mm256_and_ps(open, one));
        near = _mm256_andnot_ps(_mm256_or_ps(open, blocked), near);
    }

    // and the rest one place after the other
    const uint32_t some_far = lanes_of(far);
    const auto lane = [](const __m256 &of, const int i) { return reinterpret_cast<const float *>(&of)[i]; };
    alignas(32) float room[16 * 16];
    for (uint32_t lanes = some_far | lanes_of(near); lanes != 0; lanes &= lanes - 1) {
        const int i = __builtin_ctz(lanes);
        const float u = lane(places.u, i), v = lane(places.v, i), depth = lane(z, i);
        float part = 0.0f;
        if (((some_far >> i) & 1u) == 0) {
            part = look_close_by(shadow, u, v, depth).past;
        } else {
            const place_t p = {u, v, depth, du[i], dv[i], steep[i], biggest[i]};
            const bool whole = p.biggest <= SHADOW_COPY_RADIUS;
            const int copy = whole ? 0 : copy_for(p.biggest, 1.0f / FIRST_LOOK_RADIUS);
            const float shrink = 1.0f / static_cast<float>(1 << copy), reach = p.biggest * shrink + 0.5f;
            const window_t around = window_of(shadow, copy, u * shrink, v * shrink, reach, reach > 3.5f ? 16 : 8, room);
            const found_t found = whole ? look_around(shadow, p, around) : SOME_FAR;
            if (found == ALL_BLOCKED) continue;
            const close_by_t close = look_close_by(shadow, u, v, depth);
            part = found == SOME_FAR && close.past > 0.0f ? close.past * past_far_things(shadow, p, close, around, room) : close.past;
        }
        const __m256i here = _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(i));
        lit = _mm256_or_ps(lit, _mm256_and_ps(all(part), _mm256_castsi256_ps(here)));
    }
    return lit;
}

// ------------------------------------------------------------------ the tables

namespace {

// cells outside of the map around the ones of a table before they get joined: 2 for those of the table and one for their neighbours
constexpr uint32_t BORDER = 3;
// rows of texels that one thread takes at a time, a cell of the last copy
constexpr uint32_t BAND = 1u << (COPIES - 1);

/**
 * @brief the nearest and the farthest texel of every cell of 4 x 4, for one row of them
 * @param y the first of their rows of texels
 */
void smallest_cells(const float *depth, const uint32_t size, const uint32_t y, float *nearest, float *farthest) {
    uint32_t x = 0;
    if (y + 4 <= size) {
        const float *row[4];
        for (uint32_t i = 0; i < 4; ++i) row[i] = depth + static_cast<size_t>(y + i) * size;
        for (; x + 32 <= size; x += 32) {
            __m256 low[4], high[4];
            for (uint32_t i = 0; i < 4; ++i) {
                const __m256 a = _mm256_loadu_ps(row[0] + x + i * 8), b = _mm256_loadu_ps(row[1] + x + i * 8);
                const __m256 c = _mm256_loadu_ps(row[2] + x + i * 8), d = _mm256_loadu_ps(row[3] + x + i * 8);
                low[i] = SMALLER(SMALLER(a, b), SMALLER(c, d));
                high[i] = BIGGER(BIGGER(a, b), BIGGER(c, d));
            }
            const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            _mm256_storeu_ps(nearest + x / 4, _mm256_permutevar8x32_ps(over_columns(low, SMALLER), order));
            _mm256_storeu_ps(farthest + x / 4, _mm256_permutevar8x32_ps(over_columns(high, BIGGER), order));
        }
    }
    for (; x < size; x += 4) {
        float low = INFINITY, high = -INFINITY;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t tx = x + i % 4, ty = y + i / 4;
            const float d = tx < size && ty < size ? depth[static_cast<size_t>(ty) * size + tx] : INFINITY;
            low = std::min(low, d);
            high = std::max(high, d);
        }
        nearest[x / 4] = low;
        farthest[x / 4] = high;
    }
}

/**
 * @brief one row of a copy with fewer texels
 */
void thinned_out(const float *depth, const uint32_t size, const int copy, const uint32_t row, float *to) {
    const uint32_t *spread = SPREADS.texel[copy];
    const uint32_t count = 1u << copy, columns = (size + count - 1) >> copy;
    // where the map ends some texels are missing in the last cells
    const uint32_t shift = spread[row & (count - 1)], inside = (size + count - 1 - shift) >> copy;
    if (inside < columns || ((row + 1) << copy) > size) std::fill(to, to + columns, INFINITY);
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t y = (row << copy) + spread[k];
        if (y >= size) continue;
        const float *from = depth + static_cast<size_t>(y) * size + shift;
        for (uint32_t i = k; i < inside; i += count) to[i] = from[static_cast<size_t>(i) << copy];
    }
}

/**
 * @brief op of each of 8 cells in a row and the 8 cells around it
 * @param cells the one above and to the left of the first of them
 */
template <typename Op>
__always_inline __m256 with_neighbours(const float *cells, const size_t stride, const Op op) {
    const auto row = [&](const float *from) { return op(op(_mm256_loadu_ps(from), _mm256_loadu_ps(from + 1)), _mm256_loadu_ps(from + 2)); };
    return op(op(row(cells), row(cells + stride)), row(cells + 2 * stride));
}

/**
 * @brief makes every value op of itself and the next ones
 * @param step from one to the next, 1 along the rows of a grid
 * @param length how many values together
 * @note the last length * step + 8 aren't complete
 */
template <typename Op>
void with_next(std::vector<float> &values, const size_t step, const size_t length, const Op op) {
    for (size_t have = 1; have < length;) {
        const size_t more = std::min(have, length - have), shift = more * step;
        for (size_t i = 0; i + shift + 8 <= values.size(); i += 8) {
            _mm256_storeu_ps(&values[i], op(_mm256_loadu_ps(&values[i]), _mm256_loadu_ps(&values[i + shift])));
        }
        have += more;
    }
}

/**
 * @brief the planes for one cell
 */
shadow_search_t::cell_t plane_of(const float *depth, const int size, const int column, const int row) {
    constexpr int CELL = 1 << shadow_search_t::CELL_BITS;
    static_assert(CELL == 8);
    // the smallest circles of places in the cell reach 2 texels beyond it
    const int x = column * CELL - 2, y = row * CELL - 2;
    const float *from = depth + static_cast<ptrdiff_t>(y) * size + x;
    ptrdiff_t stride = size;
    float room[12 * 12];
    if (x < 0 || y < 0 || x + 12 > size || y + 12 > size) {
        copy_texels(depth, size, static_cast<float>(x), static_cast<float>(y), 12, 12, room);
        from = room;
        stride = 12;
    }

    // as steep as in the middle of the cell, or flat
    const float *middle = from + 5 * stride + 5;
    const float a = middle[0], b = middle[1], c = middle[stride], d = middle[stride + 1];
    float to_right = 0.5f * ((b - a) + (d - c)), down = 0.5f * ((c - a) + (d - b));
    const float steepest = STEEPEST_PLANE * 2.0f / static_cast<float>(size);
    if (!(std::max(std::fabs(to_right), std::fabs(down)) < steepest)) to_right = down = 0.0f;

    // columns 0 to 7 and 4 to 11, from the middles of the texels
    const __m256 lane = _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f), per_column = _mm256_set1_ps(to_right);
    const __m256 left = _mm256_mul_ps(lane, per_column), right = _mm256_mul_ps(_mm256_add_ps(lane, _mm256_set1_ps(4.0f)), per_column);
    __m256 low = _mm256_set1_ps(INFINITY), high = _mm256_set1_ps(-INFINITY);
    for (int r = 0; r < 12; ++r) {
        const __m256 of_row = _mm256_set1_ps(down * (static_cast<float>(r) + 0.5f));
        const __m256 one = _mm256_sub_ps(_mm256_loadu_ps(from + r * stride), _mm256_add_ps(of_row, left));
        const __m256 other = _mm256_sub_ps(_mm256_loadu_ps(from + r * stride + 4), _mm256_add_ps(of_row, right));
        low = SMALLER(low, SMALLER(one, other));
        high = BIGGER(high, BIGGER(one, other));
    }
    const __m128 lowest = _mm_min_ps(_mm256_castps256_ps128(low), _mm256_extractf128_ps(low, 1)), highest = _mm_max_ps(_mm256_castps256_ps128(high), _mm256_extractf128_ps(high, 1));
    const __m128 minus = _mm_xor_ps(highest, _mm_set1_ps(-0.0f));
    const __m128 two = _mm_min_ps(_mm_unpacklo_ps(lowest, minus), _mm_unpackhi_ps(lowest, minus));
    const __m128 ends = _mm_min_ps(two, _mm_movehl_ps(two, two)); // the lowest and minus the highest

    // a circle goes this far beyond the place. and a bit more, so that rounding makes nothing known that isn't
    const float steps = std::fabs(to_right) + std::fabs(down);
    const float slack = LEAST_REACH * std::sqrt(to_right * to_right + down * down) + (steps * static_cast<float>(size) + 1.0f) * 0x1p-20f;
    const float at_corner = to_right * static_cast<float>(x) + down * static_cast<float>(y);
    return {to_right, down, _mm_cvtss_f32(ends) - at_corner - slack, -_mm_cvtss_f32(_mm_movehdup_ps(ends)) - at_corner + slack, 0.0f, 0.0f};
}

} // namespace

void shadow_search_t::build(const float *depth, const uint32_t size, const float least_most, const uint64_t drawing, thread_pool_t *pool) {
    // as many of the cells with 8 x 8 texels have to be around one as the circle can reach across, and a bit more for rounding. they
    // are enough for a somewhat bigger one then
    constexpr float CELL = 1 << CELL_BITS, SPARE = 0.01f, PER_RADIUS = 1.0f + 1.0f / SHADOW_COPY_RADIUS;
    const float around = std::ceil((least_most * PER_RADIUS + 0.5f + SPARE) / CELL), enough_for = (around * CELL - 0.5f - SPARE) / PER_RADIUS;
    if (drawing != 0 && drawing == drawing_ && size == size_ && enough_for == most) return;
    drawing_ = 0;
    most = enough_for;

    // where everything goes
    size_t pairs = 0, texels = 0, smaller = 0, rows = 0;
    size_t cells_begin[TABLES], first_row[TABLES];
    uint32_t count[TABLES];
    size_t table_from[TABLES];
    for (int t = 0; t < TABLES; ++t) {
        const int bits = FIRST_CELL_BITS + t;
        count[t] = (size + (1u << bits) - 1) >> bits;
        table_from[t] = pairs * 2;
        table_begin[bits & 7] = static_cast<int32_t>(pairs);
        table_stride[bits & 7] = static_cast<int32_t>(count[t] + 4);
        table_last[bits & 7] = static_cast<int32_t>(count[t] + 3);
        pairs += static_cast<size_t>(count[t] + 4) * (count[t] + 4);
        cells_begin[t] = smaller;
        smaller += static_cast<size_t>(count[t] + 2 * BORDER) * (count[t] + 2 * BORDER);
        first_row[t] = rows;
        rows += count[t] + 4;
    }
    copy_size[0] = static_cast<int32_t>(size);
    for (int c = 1; c < COPIES; ++c) {
        const uint32_t n = (size + (1u << c) - 1) >> c;
        copy_begin[c] = texels;
        copy_size[c] = static_cast<int32_t>(n);
        texels += static_cast<size_t>(n) * n;
    }
    cells_per_row = static_cast<int32_t>(((size + (1u << CELL_BITS) - 1) >> CELL_BITS) + 2);
    if (size != size_) {
        // some more than needed, for the loads and stores of 8
        table.assign(pairs * 2, INFINITY);
        nearest_.assign(smaller + 8, INFINITY);
        farthest_.assign(smaller + 8, INFINITY);
        copies.assign(texels, INFINITY);
        cells.resize(static_cast<size_t>(cells_per_row) * static_cast<size_t>(cells_per_row));
        size_ = size;
    }

    // the smallest cells and the copies, both from the same rows of the map
    pool->parallel_for((size + BAND - 1) / BAND, [&](const size_t band, unsigned) {
        const auto first = static_cast<uint32_t>(band) * BAND, end = std::min(first + BAND, size);
        for (uint32_t y = first; y < end; y += 4) {
            const size_t row = cells_begin[0] + static_cast<size_t>(y / 4 + BORDER) * (count[0] + 2 * BORDER) + BORDER;
            smallest_cells(depth, size, y, &nearest_[row], &farthest_[row]);
        }
        for (int c = 1; c < COPIES; ++c) {
            for (uint32_t j = first >> c; j < (end + (1u << c) - 1) >> c; ++j) {
                thinned_out(depth, size, c, j, copies.data() + copy_begin[c] + static_cast<size_t>(j) * static_cast<size_t>(copy_size[c]));
            }
        }
    });

    // bigger cells from the smaller ones
    for (int t = 1; t < TABLES; ++t) {
        const uint32_t from_stride = count[t - 1] + 2 * BORDER, to_stride = count[t] + 2 * BORDER;
        for (uint32_t y = 0; y < count[t]; ++y) {
            for (uint32_t x = 0; x < count[t]; ++x) {
                // the ones outside of the map are there too
                const size_t from = cells_begin[t - 1] + static_cast<size_t>(2 * y + BORDER) * from_stride + 2 * x + BORDER;
                const size_t to = cells_begin[t] + static_cast<size_t>(y + BORDER) * to_stride + x + BORDER;
                nearest_[to] = std::min(std::min(nearest_[from], nearest_[from + 1]), std::min(nearest_[from + from_stride], nearest_[from + from_stride + 1]));
                farthest_[to] = std::max(std::max(farthest_[from], farthest_[from + 1]), std::max(farthest_[from + from_stride], farthest_[from + from_stride + 1]));
            }
        }
    }

    // and every cell with its 8 neighbours
    constexpr size_t ROWS = 16;
    pool->parallel_for((rows + ROWS - 1) / ROWS, [&](const size_t item, unsigned) {
        int t = 0;
        for (size_t r = item * ROWS; r < std::min(rows, (item + 1) * ROWS); ++r) {
            while (t + 1 < TABLES && r >= first_row[t + 1]) ++t;
            const size_t y = r - first_row[t], stride = count[t] + 2 * BORDER, columns = count[t] + 4;
            const float *near = &nearest_[cells_begin[t] + y * stride], *far = &farthest_[cells_begin[t] + y * stride];
            float *to = &table[table_from[t] + y * columns * 2];
            for (size_t x = 0; x < columns; x += 8) {
                const __m256 low = with_neighbours(near + x, stride, SMALLER), high = with_neighbours(far + x, stride, BIGGER);
                const __m256 a = _mm256_unpacklo_ps(low, high), b = _mm256_unpackhi_ps(low, high);
                alignas(32) float both[16];
                _mm256_store_ps(both, _mm256_permute2f128_ps(a, b, 0x20));
                _mm256_store_ps(both + 8, _mm256_permute2f128_ps(a, b, 0x31));
                std::copy_n(both, 2 * std::min<size_t>(8, columns - x), to + 2 * x);
            }
        }
    });

    // how near and how far away things are around the cells of 8 x 8 texels. outside of the map there is nothing
    constexpr int SAME = CELL_BITS - FIRST_CELL_BITS;
    const auto border = static_cast<size_t>(around), per_row = static_cast<size_t>(cells_per_row), side = per_row + 2 * border;
    pool->parallel_for(2, [&](const size_t which, unsigned) {
        std::vector<float> &grid = around_[which];
        const std::vector<float> &from = which == 0 ? nearest_ : farthest_;
        grid.assign(side * side + 8, INFINITY);
        for (size_t row = 0; row < count[SAME]; ++row) {
            std::copy_n(&from[cells_begin[SAME] + (row + BORDER) * (count[SAME] + 2 * BORDER) + BORDER], count[SAME], &grid[(row + 1 + border) * side + 1 + border]);
        }
        for (const size_t step : {size_t{1}, side}) {
            if (which == 0) {
                with_next(grid, step, 2 * border + 1, SMALLER);
            } else {
                with_next(grid, step, 2 * border + 1, BIGGER);
            }
        }
    });

    pool->parallel_for(per_row, [&](const size_t row, unsigned) {
        const float *near = &around_[0][row * side], *far = &around_[1][row * side];
        cell_t *to = &cells[row * per_row];
        for (size_t column = 0; column < per_row; ++column) {
            to[column] = near[column] == INFINITY ? cell_t{0.0f, 0.0f, INFINITY, INFINITY, 0.0f, 0.0f}
                                                  : plane_of(depth, static_cast<int>(size), static_cast<int>(column) - 1, static_cast<int>(row) - 1);
            to[column].nearest = near[column];
            to[column].farthest = far[column];
        }
    });
    drawing_ = drawing;
}

} // namespace openrast
