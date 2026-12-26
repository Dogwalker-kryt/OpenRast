/**
 * @file
 * @brief what is behind the meshes: some points of every block of pixels, and all of them where these don't see enough
 */

#include "background.hpp"
#include "glow.hpp"
#include "panorama_sample.hpp"
#include "rays.hpp"
#include "shading.hpp"
#include "tone.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace openrast {

namespace {

/**
 * @brief where 8 pixels look
 */
struct look8_t {
    __m256 x, y;      // the middles of the pixels, or any other points of the picture
    __m256 view[3];   // the direction, any length
    __m256 on_ground; // which of them look at the ground
    __m256 far;       // these see it at camera + view * far. close to the horizon that is far away, but never infinitely far
};

__always_inline look8_t look_at(const background_frame_t &frame, const __m256 x, const __m256 y) {
    look8_t look;
    look.x = x;
    look.y = y;
    at_pixels(frame.view, x, y, look.view);
    look.on_ground = look.far = _mm256_setzero_ps();
    if (frame.ground) {
        look.on_ground = _mm256_cmp_ps(look.view[1], _mm256_setzero_ps(), _CMP_LT_OQ);
        const __m256 down = _mm256_max_ps(_mm256_xor_ps(look.view[1], _mm256_set1_ps(-0.0f)), _mm256_set1_ps(1e-6f));
        look.far = _mm256_div_ps(_mm256_set1_ps(frame.above), down);
    }
    return look;
}

/**
 * @brief where 8 pixels look in the panorama, see panorama_place(). without one that is the same for all of them
 */
__always_inline void find_in_panorama(const background_frame_t &frame, const look8_t &look, __m256 (&place)[2]) {
    if (!frame.panorama) {
        place[0] = place[1] = _mm256_setzero_ps();
        return;
    }
    __m256 to[3] = {look.view[0], look.view[1], look.view[2]};
    if (frame.ground && frame.eye > 0.0f) {
        to[0] = _mm256_blendv_ps(to[0], _mm256_fmadd_ps(to[0], look.far, _mm256_set1_ps(frame.camera.x)), look.on_ground);
        to[1] = _mm256_blendv_ps(to[1], _mm256_set1_ps(-frame.eye), look.on_ground);
        to[2] = _mm256_blendv_ps(to[2], _mm256_fmadd_ps(to[2], look.far, _mm256_set1_ps(frame.camera.z)), look.on_ground);
    }
    panorama_place(*frame.panorama, to[0], to[1], to[2], place);
}

/**
 * @brief the light that comes from there
 */
__always_inline rgb8_t light_at(const background_frame_t &frame, const __m256 (&place)[2]) {
    if (!frame.panorama) return {_mm256_set1_ps(frame.plain.x), _mm256_set1_ps(frame.plain.y), _mm256_set1_ps(frame.plain.z)};
    return panorama_at(*frame.panorama, place);
}

/**
 * @brief where 8 places on the ground are in the shadow map: texel x and y, and the depth
 */
__always_inline void find_in_shadow_map(const background_frame_t &frame, const look8_t &look, __m256 (&place)[3]) {
    at_pixels(frame.shadow_view, look.x, look.y, place);
    place[0] = _mm256_fmadd_ps(place[0], look.far, _mm256_set1_ps(frame.shadow_camera.x));
    place[1] = _mm256_fmadd_ps(place[1], look.far, _mm256_set1_ps(frame.shadow_camera.y));
    place[2] = _mm256_fmadd_ps(place[2], look.far, _mm256_set1_ps(frame.shadow_camera.z));
}

/**
 * @brief how much of the light that casts shadows is missing where 8 pixels look
 * @note there has to be a ground and a shadow map
 */
__always_inline __m256 missing_at(const background_frame_t &frame, const look8_t &look) {
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    __m256 at[3];
    find_in_shadow_map(frame, look, at);
    // only a small part of the ground is on the map
    const __m256 looked_up = _mm256_and_ps(look.on_ground, frame.shadow.on_map(at[0], at[1], at[2]));
    if (_mm256_movemask_ps(looked_up) == 0) return zero;
    return _mm256_and_ps(_mm256_sub_ps(one, frame.shadow.lit(at[0], at[1], at[2], zero, one, zero, looked_up)), looked_up);
}

/**
 * @brief where 8 places on the ground are on the grid of the soft shadows, along x and z
 */
__always_inline void find_on_grid(const background_frame_t &frame, const look8_t &look, __m256 (&place)[2]) {
    __m256 back[3];
    at_pixels(frame.soft.view, look.x, look.y, back);
    place[0] = _mm256_fnmadd_ps(back[0], look.far, _mm256_set1_ps(frame.soft.camera.x));
    place[1] = _mm256_fnmadd_ps(back[2], look.far, _mm256_set1_ps(frame.soft.camera.z));
}

/**
 * @brief what soft shadows leave of the light where 8 pixels look, together with what surfaces around there add to it: 1 is all of it
 */
__always_inline rgb8_t share_at(const background_frame_t &frame, const look8_t &look) {
    const __m256 one = _mm256_set1_ps(1.0f);
    if (!frame.ground || !frame.soft.ground) return {one, one, one};
    __m256 at[2];
    find_on_grid(frame, look, at);
    const __m256 missing = _mm256_and_ps(_mm256_sub_ps(one, soft_shadows_on_ground(frame.soft, frame.soft.ground, at[0], at[1])), look.on_ground);
    rgb8_t bounced = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    if (frame.soft.ground_bounced) bounced = soft_bounced_on_ground(frame.soft, at[0], at[1]);
    const auto share = [&](const float around, const __m256 more, const float per_light) {
        return _mm256_fmadd_ps(_mm256_and_ps(more, look.on_ground), _mm256_set1_ps(per_light), _mm256_fnmadd_ps(missing, _mm256_set1_ps(around), one));
    };
    return {share(frame.around_share.x, bounced.r, frame.per_light.x), share(frame.around_share.y, bounced.g, frame.per_light.y), share(frame.around_share.z, bounced.b, frame.per_light.z)};
}

/**
 * @brief what 8 pixels show without the discs, linear
 * @param light of the panorama
 * @param share see share_at()
 * @param missing see missing_at()
 */
__always_inline rgb8_t light_up(const background_frame_t &frame, const rgb8_t &light, const rgb8_t &share, const __m256 missing) {
    const auto channel = [&](const __m256 c, const __m256 left, const float in_shadow) {
        return _mm256_mul_ps(_mm256_mul_ps(c, _mm256_fnmadd_ps(missing, _mm256_set1_ps(in_shadow), left)), _mm256_set1_ps(frame.brightness));
    };
    return {channel(light.r, share.r, frame.shadow_share.x), channel(light.g, share.g, frame.shadow_share.y), channel(light.b, share.b, frame.shadow_share.z)};
}

__always_inline void add_discs(const background_frame_t &frame, const look8_t &look, rgb8_t *light) {
    __m256 view[3] = {look.view[0], look.view[1], look.view[2]};
    normalize(view);
    for (int i = 0; i < frame.disc_count; ++i) {
        const auto &d = frame.discs[i];
        const __m256 middle[3] = {_mm256_set1_ps(d.direction.x), _mm256_set1_ps(d.direction.y), _mm256_set1_ps(d.direction.z)};
        const __m256 inside = _mm256_mul_ps(_mm256_sub_ps(dot(view, middle), _mm256_set1_ps(d.edge)), _mm256_set1_ps(d.slope));
        const __m256 share = _mm256_andnot_ps(look.on_ground, _mm256_min_ps(_mm256_max_ps(inside, _mm256_setzero_ps()), _mm256_set1_ps(1.0f)));
        light->r = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.x), light->r);
        light->g = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.y), light->g);
        light->b = _mm256_fmadd_ps(share, _mm256_set1_ps(d.color.z), light->b);
    }
}

/**
 * @brief light as the screen shows it
 */
__always_inline developed8_t on_screen(const background_frame_t &frame, const rgb8_t &light) {
    if (frame.panorama) return develop<false>(light, frame.exposure);
    const auto color = [](const __m256 c) { return linear_to_srgb(_mm256_min_ps(_mm256_max_ps(c, _mm256_setzero_ps()), _mm256_set1_ps(1.0f))); };
    return {{color(light.r), color(light.g), color(light.b)}, _mm256_setzero_ps()};
}

/**
 * @return packed ARGB
 */
__always_inline __m256i show(const background_frame_t &frame, const rgb8_t &light) {
    const developed8_t shown = on_screen(frame, light);
    return keep_brightness(pack_rgb(shown.colors.r, shown.colors.g, shown.colors.b), shown.peak, frame.glow);
}

/**
 * @brief the colors of the 8 pixels from x on in a row
 */
__attribute__((noinline)) __m256i row_of_8(const background_frame_t &frame, const int32_t x, const int32_t y) {
    const look8_t look = look_at(frame, pixel_middles_x(x), pixel_middles_y(y));
    __m256 place[2];
    find_in_panorama(frame, look, place);
    const __m256 missing = frame.ground && frame.shadow.depth ? missing_at(frame, look) : _mm256_setzero_ps();
    rgb8_t light = light_up(frame, light_at(frame, place), share_at(frame, look), missing);
    if (frame.disc_count > 0) add_discs(frame, look, &light);
    return show(frame, light);
}

// ---- whole blocks, where only some points are computed and lines between them do for the pixels ----

// a block has 4 x 4 points, the outer ones are pixels at its edges. they are in two registers, each with two rows
constexpr int POINTS = 4;

template <int SIZE>
constexpr float APART = static_cast<float>(SIZE - 1) / (POINTS - 1); // from one point to the next, pixels

static_assert(BACKGROUND_REACH > 0.7072f * APART<BACKGROUND_BLOCK>, "the middle between 4 points is farther away from them");

// of every number between them one of them has to see so much. then the lines miss little of those that they don't bend for
constexpr float LEAST_SEEN = 0.25f;

// a number beside the points can still reach between two of them, with at most an eighth of it. so no pixel of the panorama around
// them can be this many times as bright as what they see
constexpr float MOST_BRIGHTER = 1.25f;

// how much a line through three of them can bend at the middle one. between the points nothing is farther away from the lines than
// they bend, and where everything is smooth it is at most a quarter of that
constexpr float MOST_BEND = 0.5f;                // of a color, in steps of 8 bits
constexpr float MOST_SHARE_BEND = 1.0f / 256.0f; // of share_at()
constexpr float MOST_PLACE_BEND = 1.0f / 32.0f;  // of a place in the panorama, in its pixels

__always_inline __m256i magnitude(const __m256 v) { return _mm256_castps_si256(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v)); }
__always_inline __m256i bigger(const __m256i a, const __m256i b) { return _mm256_max_epi32(a, b); }

/**
 * @brief the biggest of 8 numbers that aren't negative. infinity is bigger than all others, and nan than that
 */
__always_inline float biggest(const __m256i bits) {
    const __m128i four = _mm_max_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
    const __m128i two = _mm_max_epi32(four, _mm_shuffle_epi32(four, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(_mm_castsi128_ps(_mm_max_epi32(two, _mm_shuffle_epi32(two, _MM_SHUFFLE(2, 3, 0, 1)))));
}

/**
 * @brief a number at every point
 */
struct points_t {
    __m256 upper, lower; // the rows 0 and 1, and the rows 2 and 3

    // the steps from every point to the next one: to the right in both registers (0 for the last ones), and down
    struct steps_t {
        __m256 right[2];
        __m256 down[2]; // from the rows 0 and 1, then from 1 and 2
    };
    __always_inline steps_t steps() const {
        const auto next = [](const __m256 v) { return _mm256_permute_ps(v, _MM_SHUFFLE(3, 3, 2, 1)); };
        const __m256 between = _mm256_permute2f128_ps(upper, lower, 0x21); // the rows 1 and 2
        return {{_mm256_sub_ps(next(upper), upper), _mm256_sub_ps(next(lower), lower)}, {_mm256_sub_ps(between, upper), _mm256_sub_ps(lower, between)}};
    }

    /**
     * @brief how much a step differs from the one before it, biggest() of it is one number
     */
    __always_inline __m256i bend() const {
        const steps_t s = steps();
        // the last step to the right isn't one
        const auto change = [](const __m256 v) { return magnitude(_mm256_sub_ps(_mm256_permute_ps(v, _MM_SHUFFLE(3, 2, 2, 1)), v)); };
        return bigger(bigger(change(s.right[0]), change(s.right[1])), magnitude(_mm256_sub_ps(s.down[1], s.down[0])));
    }

    struct range_t {
        float low, high;
    };
    __always_inline range_t range() const {
        const __m256 low = _mm256_min_ps(upper, lower), high = _mm256_max_ps(upper, lower);
        __m128 a = _mm_min_ps(_mm256_castps256_ps128(low), _mm256_extractf128_ps(low, 1)), b = _mm_max_ps(_mm256_castps256_ps128(high), _mm256_extractf128_ps(high, 1));
        a = _mm_min_ps(a, _mm_movehl_ps(a, a));
        b = _mm_max_ps(b, _mm_movehl_ps(b, b));
        return {_mm_cvtss_f32(_mm_min_ss(a, _mm_movehdup_ps(a))), _mm_cvtss_f32(_mm_max_ss(b, _mm_movehdup_ps(b)))};
    }
};

/**
 * @brief whether the points see enough of numbers that lie 1 / scale apart from each other along x and y, with lines between them
 * @param x, y where the points are among these. they can lie there at any angle
 */
__always_inline bool see_enough(const points_t &x, const points_t &y, const float scale) {
    const points_t::steps_t across = x.steps(), along = y.steps();
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 least = one;
    for (int i = 0; i < 2; ++i) {
        // the middle of 4 points is the farthest away from them, by half of a diagonal
        const auto share = [&](const __m256 diagonal) {
            return _mm256_max_ps(_mm256_fnmadd_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), diagonal), _mm256_set1_ps(0.5f * scale), one), _mm256_setzero_ps());
        };
        const __m256 one_way = _mm256_mul_ps(share(_mm256_add_ps(across.right[i], across.down[i])), share(_mm256_add_ps(along.right[i], along.down[i])));
        const __m256 other = _mm256_mul_ps(share(_mm256_sub_ps(across.right[i], across.down[i])), share(_mm256_sub_ps(along.right[i], along.down[i])));
        least = _mm256_min_ps(least, _mm256_max_ps(one_way, other));
    }
    return _mm256_movemask_ps(_mm256_cmp_ps(least, _mm256_set1_ps(LEAST_SEEN), _CMP_GE_OQ)) == 0xFF;
}

/**
 * @brief the brightest channel of all pixels of the panorama around the points
 * @param x, y see panorama_place()
 * @return infinity at its left and right edge, and where it would take too long
 */
__always_inline float brightest_around(const hdr_image_t &panorama, const points_t &x, const points_t &y) {
    const points_t::range_t across = x.range(), down = y.range();
    const auto before = [](const float v) { return static_cast<int>(std::floor(v)); };
    const int left = before(across.low), right = before(across.high) + 1, top = std::max(before(down.low), 0), bottom = std::min(before(down.high) + 1, static_cast<int>(panorama.height) - 1);
    if (left < 0 || right >= static_cast<int>(panorama.width) || right - left >= 8) return INFINITY;
    const __m256i inside = _mm256_cmpgt_epi32(_mm256_set1_epi32(right - left + 1), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    const uint32_t *pixels = panorama.pixels.data() + left;
    __m256i most = _mm256_setzero_si256();
    for (int row = top; row <= bottom; ++row) {
        const __m256i p = _mm256_maskload_epi32(reinterpret_cast<const int32_t *>(pixels + static_cast<size_t>(row) * panorama.width), inside);
        // rgbe: the biggest of the three to the highest byte. it is at least 128, so its bits only have to be put behind the exponent
        const __m256i mantissa = _mm256_max_epu8(_mm256_max_epu8(p, _mm256_slli_epi32(p, 8)), _mm256_slli_epi32(p, 16));
        const __m256i exponent = _mm256_sub_epi32(_mm256_and_si256(p, _mm256_set1_epi32(0xFF)), _mm256_set1_epi32(3));
        most = bigger(most, _mm256_add_epi32(_mm256_slli_epi32(exponent, 23), _mm256_and_si256(_mm256_srli_epi32(mantissa, 8), _mm256_set1_epi32(0xFF0000))));
    }
    return biggest(most);
}

/**
 * @brief where a pixel of a block with SIZE x SIZE of them is: the last point before it, and how far it is from there to the next
 */
template <int SIZE>
struct between_t {
    alignas(32) int32_t point[SIZE];
    alignas(32) float share[SIZE];
};

template <int SIZE>
constexpr between_t<SIZE> make_between() {
    between_t<SIZE> b{};
    for (int i = 0; i < SIZE; ++i) {
        const int before = i == SIZE - 1 ? POINTS - 2 : i * (POINTS - 1) / (SIZE - 1);
        b.point[i] = before;
        b.share[i] = static_cast<float>(i * (POINTS - 1) - before * (SIZE - 1)) / static_cast<float>(SIZE - 1);
    }
    return b;
}

template <int SIZE>
constexpr between_t<SIZE> BETWEEN = make_between<SIZE>();

/**
 * @brief up to MOST numbers at every pixel of a block, on lines between those at the points
 */
template <int SIZE, int MOST>
struct lines_t {
    __m256 at_points[MOST][POINTS], to_next[MOST][POINTS]; // every row of points twice next to each other, and the steps to the right
    __m256 in_row[MOST], in_row_to_next[MOST];             // the same for one row of pixels

    __always_inline void set(const int i, const points_t &p) {
        for (int r = 0; r < POINTS; ++r) {
            const __m256 two = r / 2 == 0 ? p.upper : p.lower;
            const __m256 v = r % 2 == 0 ? _mm256_permute2f128_ps(two, two, 0x00) : _mm256_permute2f128_ps(two, two, 0x11);
            at_points[i][r] = v;
            to_next[i][r] = _mm256_sub_ps(_mm256_permute_ps(v, _MM_SHUFFLE(3, 3, 2, 1)), v);
        }
    }

    /**
     * @brief has to come before at()
     * @param count of the numbers
     */
    __always_inline void go_to_row(const int row, const int count) {
        const int above = BETWEEN<SIZE>.point[row];
        const __m256 share = _mm256_set1_ps(BETWEEN<SIZE>.share[row]);
        // equal numbers stay exactly what they are
        const auto between = [&](const __m256 *v) { return _mm256_fmadd_ps(share, _mm256_sub_ps(v[above + 1], v[above]), v[above]); };
        for (int i = 0; i < count; ++i) {
            in_row[i] = between(at_points[i]);
            in_row_to_next[i] = between(to_next[i]);
        }
    }

    /**
     * @param eight which 8 pixels of the row
     */
    __always_inline __m256 at(const int i, const int eight) const {
        const __m256i point = _mm256_load_si256(reinterpret_cast<const __m256i *>(BETWEEN<SIZE>.point + static_cast<ptrdiff_t>(eight) * 8));
        const __m256 share = _mm256_load_ps(BETWEEN<SIZE>.share + static_cast<ptrdiff_t>(eight) * 8);
        return _mm256_fmadd_ps(share, _mm256_permutevar_ps(in_row_to_next[i], point), _mm256_permutevar_ps(in_row[i], point));
    }
};

/**
 * @brief goes through the pixels of a block that are wanted, 8 at a time
 * @param wanted see background_block(), with SIZE / 8 bits for every row
 * @param eight gets the number of the row and that of the 8 pixels in it
 * @param row gets every row that has some before that
 */
template <int SIZE, typename Eight, typename Row>
__always_inline void for_wanted(const uint32_t wanted, const Eight &eight, const Row &row) {
    constexpr int EIGHTS = SIZE / 8;
    for (int r = 0; r < SIZE; ++r) {
        const uint32_t here = (wanted >> (r * EIGHTS)) & ((1u << EIGHTS) - 1);
        if (here == 0) continue;
        row(r);
        for (int e = 0; e < EIGHTS; ++e) {
            if (((here >> e) & 1u) != 0) eight(r, e);
        }
    }
}
template <int SIZE, typename Eight>
__always_inline void for_wanted(const uint32_t wanted, const Eight &eight) {
    for_wanted<SIZE>(wanted, eight, [](int) {});
}
__always_inline __m256i *eight_of(uint32_t *pixels, const int row, const int eight) {
    return reinterpret_cast<__m256i *>(pixels + static_cast<ptrdiff_t>(row) * BACKGROUND_BLOCK + static_cast<ptrdiff_t>(eight) * 8);
}

/**
 * @brief whether a disc is so close to the points that pixels between them can show something of it
 */
__always_inline bool near_disc(const background_frame_t &frame, const look8_t (&points)[2]) {
    __m256 views[2][3];
    for (int i = 0; i < 2; ++i) {
        for (int c = 0; c < 3; ++c) views[i][c] = points[i].view[c];
        normalize(views[i]);
    }
    for (int i = 0; i < frame.disc_count; ++i) {
        const auto &d = frame.discs[i];
        const __m256 middle[3] = {_mm256_set1_ps(d.direction.x), _mm256_set1_ps(d.direction.y), _mm256_set1_ps(d.direction.z)};
        const __m256 closest = _mm256_max_ps(dot(views[0], middle), dot(views[1], middle));
        if (_mm256_movemask_ps(_mm256_cmp_ps(closest, _mm256_set1_ps(d.close), _CMP_NLT_UQ)) != 0) return true;
    }
    return false;
}

/**
 * @brief whether the points see everything that the soft shadows on the ground have there
 */
__always_inline bool sees_soft_shadows(const background_frame_t &frame, const look8_t (&points)[2]) {
    const soft_lookup_t &soft = frame.soft;
    __m256 at[2][2];
    for (int i = 0; i < 2; ++i) find_on_grid(frame, points[i], at[i]);
    const points_t x = {at[0][0], at[1][0]}, z = {at[0][1], at[1][1]};
    const points_t::range_t across = x.range(), along = z.range();
    // whether some of a block can be on a square, and whether all of it is
    struct on_square_t {
        bool some, all;
    };
    const auto on = [&](const auto &square) -> on_square_t {
        const float left = across.low * square.scale + square.x, right = across.high * square.scale + square.x;
        const float top = along.low * square.scale + square.z, bottom = along.high * square.scale + square.z, last = square.size - 1.0f;
        return {right >= 0.0f && bottom >= 0.0f && left <= last && top <= last, left >= 0.0f && top >= 0.0f && right <= last && bottom <= last};
    };
    const on_square_t fine = on(soft.squares[0]), wide = on(soft.squares[1]);
    // the wide one can have other values than the fine one at its border, and nothing changes beyond itself
    if (fine.some && !fine.all) return false;
    if ((fine.all || wide.some) && !see_enough(x, z, soft.squares[fine.all ? 0 : 1].scale)) return false;
    if (!soft.ground_bounced || see_enough(x, z, 1.0f)) return true;
    const auto spread = [&soft](const int axis, const points_t &p) { return points_t{soft_spread_at(soft.spread[axis], p.upper), soft_spread_at(soft.spread[axis], p.lower)}; };
    return see_enough(spread(0, x), spread(1, z), 1.0f);
}

/**
 * @brief missing_at() for the pixels of a block. shadows can be smaller than what is between the points, so every pixel looks for
 *        itself, but mostly all of them get the same
 */
template <int SIZE>
struct missing_t {
    bool same = true;
    __m256 all = _mm256_setzero_ps();         // what they get then
    alignas(32) float of_pixels[SIZE * SIZE]; // otherwise

    /**
     * @param points all on the ground
     * @param x, y, wanted see block_from_points()
     */
    __always_inline void look_up(const background_frame_t &frame, const look8_t (&points)[2], const int32_t x, const int32_t y, const uint32_t wanted) {
        __m256 at[2][3];
        for (int i = 0; i < 2; ++i) find_in_shadow_map(frame, points[i], at[i]);
        const points_t::range_t across = points_t{at[0][0], at[1][0]}.range(), down = points_t{at[0][1], at[1][1]}.range();
        if (!frame.shadow.touches_map({across.low, down.low}, {across.high, down.high}, points_t{at[0][2], at[1][2]}.range().high)) return;
        __m256 least = _mm256_set1_ps(1.0f), most = _mm256_setzero_ps();
        for_wanted<SIZE>(wanted, [&](const int r, const int e) __attribute__((always_inline)) {
            const __m256 missing = missing_at(frame, look_at(frame, pixel_middles_x(x + e * 8), pixel_middles_y(y + r)));
            _mm256_store_ps(of_pixels + static_cast<ptrdiff_t>(r) * SIZE + static_cast<ptrdiff_t>(e) * 8, missing);
            least = _mm256_min_ps(least, missing);
            most = _mm256_max_ps(most, missing);
        });
        const float first = points_t{least, least}.range().low;
        same = points_t{most, most}.range().high == first;
        all = _mm256_set1_ps(first);
    }

    __always_inline __m256 at(const int r, const int e) const { return same ? all : _mm256_load_ps(of_pixels + static_cast<ptrdiff_t>(r) * SIZE + static_cast<ptrdiff_t>(e) * 8); }
};

/**
 * @brief draws the lines between the colors of the points
 * @param light what they show, linear
 * @param wanted, out see block_from_points()
 * @return false when they bend too much. then there are no pixels
 */
template <int SIZE>
__always_inline bool connect_colors(const background_frame_t &frame, const rgb8_t (&light)[2], const uint32_t wanted, uint32_t *out) {
    // from 0 to 255, and how much brighter than the screen they are
    points_t channels[4];
    for (int i = 0; i < 2; ++i) {
        const developed8_t d = on_screen(frame, light[i]);
        const auto scaled = [](const __m256 c) { return _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(c, _mm256_setzero_ps()), _mm256_set1_ps(1.0f)), _mm256_set1_ps(255.0f)); };
        const __m256 values[4] = {scaled(d.colors.r), scaled(d.colors.g), scaled(d.colors.b), _mm256_and_ps(brightness_steps(d.peak), _mm256_castsi256_ps(frame.glow))};
        for (int c = 0; c < 4; ++c) (i == 0 ? channels[c].upper : channels[c].lower) = values[c];
    }
    const bool bright = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_or_ps(channels[3].upper, channels[3].lower), _mm256_setzero_ps(), _CMP_NEQ_UQ)) != 0;
    const int count = bright ? 4 : 3;
    __m256i bend = channels[0].bend();
    for (int c = 1; c < count; ++c) bend = bigger(bend, channels[c].bend());
    if (!(biggest(bend) <= MOST_BEND)) return false;

    lines_t<SIZE, 4> lines;
    for (int c = 0; c < count; ++c) lines.set(c, channels[c]);
    const auto draw = [&](const int r, const int e) __attribute__((always_inline)) {
        // like pack_rgb() and keep_brightness()
        const __m256i red = _mm256_cvtps_epi32(lines.at(0, e)), green = _mm256_cvtps_epi32(lines.at(1, e)), blue = _mm256_cvtps_epi32(lines.at(2, e));
        __m256i pixels = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(red, 16), _mm256_slli_epi32(green, 8)), _mm256_or_si256(blue, _mm256_set1_epi32(static_cast<int>(0xFF000000u))));
        if (bright) pixels = _mm256_xor_si256(pixels, _mm256_slli_epi32(_mm256_cvttps_epi32(lines.at(3, e)), 24));
        _mm256_store_si256(eight_of(out, r, e), pixels);
    };
    for_wanted<SIZE>(wanted, draw, [&](const int r) __attribute__((always_inline)) { lines.go_to_row(r, count); });
    return true;
}

/**
 * @brief computes a block of SIZE x SIZE pixels from its points, where they see enough of it
 * @param x, y its first pixel
 * @param wanted, out see background_block(), with SIZE / 8 bits for every row
 * @return false when they don't. then there are no pixels
 */
template <int SIZE>
__attribute__((noinline)) bool block_from_points(const background_frame_t &frame, const int32_t x, const int32_t y, const uint32_t wanted, uint32_t *out) {
    const auto along = [](const __m256 number, const int32_t first) { return _mm256_fmadd_ps(number, _mm256_set1_ps(APART<SIZE>), _mm256_set1_ps(static_cast<float>(first) + 0.5f)); };
    const __m256 columns = along(_mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 1.0f, 2.0f, 3.0f), x);
    const look8_t points[2] = {look_at(frame, columns, along(_mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f), y)),
                               look_at(frame, columns, along(_mm256_setr_ps(2.0f, 2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f, 3.0f), y))};
    const int on_ground = _mm256_movemask_ps(points[0].on_ground) | (_mm256_movemask_ps(points[1].on_ground) << 8);
    const bool ground = on_ground == 0xFFFF;
    if (!ground && on_ground != 0) return false; // the horizon is there
    if (!ground && frame.disc_count > 0 && near_disc(frame, points)) return false;
    __m256 at[2][2];
    for (int i = 0; i < 2; ++i) find_in_panorama(frame, points[i], at[i]);
    const points_t places[2] = {{at[0][0], at[1][0]}, {at[0][1], at[1][1]}};
    if (!(biggest(bigger(places[0].bend(), places[1].bend())) <= MOST_PLACE_BEND)) return false;

    // on the ground there can be more to see
    const bool soft = ground && frame.soft.ground, sees_soft = !soft || sees_soft_shadows(frame, points);
    if (!sees_soft && SIZE > 8) return false; // the points of smaller blocks are closer together
    missing_t<SIZE> missing;
    if (ground && frame.shadow.depth) missing.look_up(frame, points, x, y, wanted);

    // mostly the colors of the points are enough
    const rgb8_t shares[2] = {share_at(frame, points[0]), share_at(frame, points[1])};
    if (sees_soft && missing.same && see_enough(places[0], places[1], 1.0f)) {
        const rgb8_t seen[2] = {light_at(frame, at[0]), light_at(frame, at[1])};
        const auto most = [&seen](const int i) { return _mm256_max_ps(_mm256_max_ps(seen[i].r, seen[i].g), seen[i].b); };
        if (!frame.panorama || brightest_around(*frame.panorama, places[0], places[1]) <= MOST_BRIGHTER * points_t{most(0), most(1)}.range().high) {
            const rgb8_t light[2] = {light_up(frame, seen[0], shares[0], missing.all), light_up(frame, seen[1], shares[1], missing.all)};
            if (connect_colors<SIZE>(frame, light, wanted, out)) return true;
        }
    }

    // otherwise every pixel looks for itself. its place in the panorama is on the lines, that takes the longest
    lines_t<SIZE, 5> lines;
    lines.set(0, places[0]);
    lines.set(1, places[1]);
    const points_t red = {shares[0].r, shares[1].r}, green = {shares[0].g, shares[1].g}, blue = {shares[0].b, shares[1].b};
    const bool share_on_lines = soft && sees_soft && biggest(bigger(red.bend(), bigger(green.bend(), blue.bend()))) <= MOST_SHARE_BEND;
    if (share_on_lines) {
        lines.set(2, red);
        lines.set(3, green);
        lines.set(4, blue);
    }
    const auto draw = [&](const int r, const int e) __attribute__((always_inline)) {
        const __m256 place[2] = {lines.at(0, e), lines.at(1, e)};
        rgb8_t share = shares[0];
        if (share_on_lines) share = {lines.at(2, e), lines.at(3, e), lines.at(4, e)};
        else if (soft) share = share_at(frame, look_at(frame, pixel_middles_x(x + e * 8), pixel_middles_y(y + r)));
        _mm256_store_si256(eight_of(out, r, e), show(frame, light_up(frame, light_at(frame, place), share, missing.at(r, e))));
    };
    for_wanted<SIZE>(wanted, draw, [&](const int r) __attribute__((always_inline)) { lines.go_to_row(r, share_on_lines ? 5 : 2); });
    return true;
}

/**
 * @brief background_block() without the fading
 */
void compute_block(const background_frame_t &frame, const int32_t x, const int32_t y, const uint32_t wanted, background_block_t *out) {
    constexpr int WORTH_IT = 3; // the points take as long as 2 times 8 pixels
    if (__builtin_popcount(wanted) >= WORTH_IT && block_from_points<BACKGROUND_BLOCK>(frame, x, y, wanted, out->pixels)) return;
    for (int part = 0; part < 4; ++part) {
        // the left or right 8 pixels of the upper or lower 8 rows
        const int left = (part % 2) * 8, top = (part / 2) * 8;
        uint32_t rows = 0;
        for (int r = 0; r < 8; ++r) rows |= ((wanted >> (2 * (top + r) + part % 2)) & 1u) << r;
        uint32_t *pixels = out->pixels + static_cast<ptrdiff_t>(top) * BACKGROUND_BLOCK + left;
        if (__builtin_popcount(rows) >= WORTH_IT && block_from_points<8>(frame, x + left, y + top, rows, pixels)) continue;
        for (; rows != 0; rows &= rows - 1) {
            const int r = __builtin_ctz(rows);
            _mm256_store_si256(eight_of(pixels, r, 0), row_of_8(frame, x + left, y + top + r));
        }
    }
}

/**
 * @brief how much of the ground is left so many pixels away from two borders across from each other: 0 there and 1 where it begins to
 *        fade, without a corner in between
 */
__always_inline __m256 left_between(const __m256 from_first, const float size, const float fade) {
    const __m256 from_closer = _mm256_min_ps(from_first, _mm256_sub_ps(_mm256_set1_ps(size), from_first));
    const __m256 t = _mm256_min_ps(_mm256_mul_ps(from_closer, _mm256_set1_ps(1.0f / fade)), _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(_mm256_mul_ps(t, t), _mm256_fnmadd_ps(_mm256_set1_ps(2.0f), t, _mm256_set1_ps(3.0f)));
}

/**
 * @brief lets the pixels of a block fade into the color of the page. it happens in the colors of the screen, like browsers do it with
 *        an alpha
 */
void fade_out(const background_frame_t &frame, const int32_t x, const int32_t y, const uint32_t wanted, background_block_t *out) {
    const auto left = static_cast<float>(x), top = static_cast<float>(y);
    constexpr float SIZE = BACKGROUND_BLOCK;
    if (left >= frame.fade && top >= frame.fade && left + SIZE <= frame.width - frame.fade && top + SIZE <= frame.height - frame.fade) return;
    const __m256i page = _mm256_set1_epi32(static_cast<int>(frame.page)), byte = _mm256_set1_epi32(0xFF);
    __m256 along_y = _mm256_setzero_ps();
    const auto fade = [&](const int r, const int e) __attribute__((always_inline)) {
        const __m256 share = _mm256_mul_ps(left_between(pixel_middles_x(x + e * 8), frame.width, frame.fade), along_y);
        __m256i *pixels = eight_of(out->pixels, r, e);
        const __m256i now = _mm256_load_si256(pixels);
        const auto channel = [&](const int shift) __attribute__((always_inline)) {
            const __m128i count = _mm_cvtsi32_si128(shift);
            const __m256 from = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srl_epi32(page, count), byte)), to = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srl_epi32(now, count), byte));
            return _mm256_sll_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(to, from), share, from)), count);
        };
        const __m256i alpha = _mm256_and_si256(now, _mm256_set1_epi32(static_cast<int>(0xFF000000u)));
        _mm256_store_si256(pixels, _mm256_or_si256(_mm256_or_si256(channel(16), channel(8)), _mm256_or_si256(channel(0), alpha)));
    };
    for_wanted<BACKGROUND_BLOCK>(wanted, fade, [&](const int r) __attribute__((always_inline)) { along_y = left_between(pixel_middles_y(y + r), frame.height, frame.fade); });
}

} // namespace

void background_block(const background_frame_t &frame, const int32_t x, const int32_t y, const uint32_t wanted, background_block_t *out) {
    compute_block(frame, x, y, wanted, out);
    if (frame.fade > 0.0f) fade_out(frame, x, y, wanted, out);
}

} // namespace openrast
