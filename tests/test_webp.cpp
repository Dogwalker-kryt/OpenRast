/**
 * Tests for writing webps: what comes back out of them, how big they are and how good they look, and what is around the pixels.
 * The decoder has tests of its own in test_image.cpp, against pixels from libwebp.
 */

#include "animated_webp.hpp"
#include "test_common.hpp"
#include "../src/image/image.hpp"
#include "../src/image/webp.hpp"
#include "../src/render/thread_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

struct picture_t {
    std::string name;
    uint32_t width = 0, height = 0;
    std::vector<uint32_t> pixels;
};

/**
 * @param color of the pixel at x and y. it is asked row by row
 */
picture_t make_picture(const std::string &name, const uint32_t width, const uint32_t height, const std::function<uint32_t(uint32_t, uint32_t)> &color) {
    picture_t out{name, width, height, {}};
    out.pixels.reserve(size_t{width} * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) out.pixels.push_back(color(x, y));
    }
    return out;
}

uint32_t to_color(const double r, const double g, const double b) {
    uint32_t out = 0xFF;
    for (const double v : {r, g, b}) out = out << 8 | static_cast<uint32_t>(std::lround(std::clamp(v, 0.0, 255.0)));
    return out;
}

/**
 * @brief a bit of everything that rendered pictures have: a smooth sky, a floor with tiles that get smaller, a shiny ball, its soft
 *        shadow, and a wall with a rough surface
 */
picture_t make_scene(const uint32_t width, const uint32_t height) {
    std::mt19937 rng(5);
    const double w = width, h = height;
    return make_picture("scene", width, height, [&](const uint32_t px, const uint32_t py) {
        const double x = (px + 0.5 - 0.45 * w) / h, y = (py + 0.5) / h, rough = static_cast<double>(rng() >> 16) / 65536.0;
        // the ball
        const double dx = x / 0.32, dy = (y - 0.55) / 0.32, inside = 1.0 - dx * dx - dy * dy;
        if (inside > 0.0) {
            const double dz = std::sqrt(inside), light = std::max(0.0, -0.5 * dx - 0.6 * dy + 0.62 * dz), shine = light * light * light * light;
            return to_color(20.0 + 190.0 * light + 90.0 * shine * shine * shine, 25.0 + 70.0 * light + 160.0 * shine * shine * shine, 40.0 + 40.0 * light + 170.0 * shine * shine * shine);
        }
        if (y > 0.6) {
            // the floor
            const double depth = 1.0 / (y - 0.5), across = x * depth + 40.0;
            const bool dark = (static_cast<int>(depth * 2.0) + static_cast<int>(across * 2.0)) % 2 != 0;
            const double sx = x - 0.12, sy = (y - 0.88) * 4.0, shadow = 1.0 - 0.7 / (1.0 + 30.0 * (sx * sx + sy * sy) * (sx * sx + sy * sy));
            return dark ? to_color(90.0 * shadow, 70.0 * shadow, 60.0 * shadow) : to_color(215.0 * shadow, 205.0 * shadow, 190.0 * shadow);
        }
        if (x > 0.62) return to_color(120.0 + 45.0 * rough, 110.0 + 45.0 * rough, 90.0 + 45.0 * rough);
        return to_color(60.0 + 150.0 * y, 110.0 + 140.0 * y, 205.0 + 60.0 * y);
    });
}

/**
 * @brief how alike two pictures are in decibels, only of pixels that can be seen. 99 = the same
 */
double likeness(const picture_t &picture, const std::vector<uint32_t> &got) {
    double sum = 0.0, seen = 0.0;
    for (size_t i = 0; i < picture.pixels.size(); ++i) {
        const uint32_t a = picture.pixels[i], b = got[i];
        const double alpha = (a >> 24) / 255.0;
        for (const int shift : {0, 8, 16}) {
            const double d = static_cast<double>(static_cast<int>(a >> shift & 0xFF) - static_cast<int>(b >> shift & 0xFF)) * alpha;
            sum += d * d;
        }
        seen += a >> 24 != 0 ? 3.0 : 0.0;
    }
    return sum == 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 * seen / sum);
}

/**
 * @brief the chunks a file has, "VP8X+ALPH+VP8 " for example
 */
std::string kind_of(const std::vector<uint8_t> &webp) {
    std::vector<webp_chunk_t> chunks;
    std::string out, why;
    if (!webp_file_chunks(webp, &chunks, &why)) return why;
    for (const webp_chunk_t &chunk : chunks) out += (out.empty() ? "" : "+") + chunk.name;
    return out;
}

/**
 * @brief encodes and decodes a picture
 * @return whether both worked
 */
bool round_trip(const picture_t &picture, const float quality, const image_alpha_t alpha, std::vector<uint8_t> *webp, std::vector<uint32_t> *got) {
    std::string error;
    image_t image;
    const bool ok = webp_encode(picture.pixels.data(), picture.width, picture.height, quality, webp, &error, alpha) && webp_decode(webp->data(), webp->size(), &image, &error);
    CHECK(ok && image.width == picture.width && image.height == picture.height, "webp: %s with quality %g: %s", picture.name.c_str(), static_cast<double>(quality), error.c_str());
    *got = std::move(image.pixels);
    got->resize(picture.pixels.size());
    return ok;
}

/**
 * @brief pixels that aren't what they were
 */
size_t count_wrong(const picture_t &picture, const std::vector<uint32_t> &got, const image_alpha_t alpha) {
    size_t wrong = 0;
    const uint32_t opaque = alpha == IMAGE_WITH_ALPHA ? 0u : 0xFF000000u;
    for (size_t i = 0; i < picture.pixels.size(); ++i) wrong += got[i] != (picture.pixels[i] | opaque);
    return wrong;
}

/**
 * @brief a picture for lossless files, and how big those get, without alpha and with it
 */
struct sample_t {
    picture_t picture;
    std::array<size_t, 2> bytes;
};

std::vector<sample_t> make_samples() {
    std::mt19937 rng(12);
    const auto noise = [&rng](uint32_t, uint32_t) { return static_cast<uint32_t>(rng()); };
    std::vector<sample_t> out;
    out.push_back({make_picture("noise", 64, 48, noise), {9384, 12472}});
    out.push_back({make_picture("one color", 300, 200, [](uint32_t, uint32_t) { return 0x80C08040u; }), {44, 44}});

    // numbers with 1, 2, 4 and 8 bits instead of the colors, and one color too many for that
    std::vector<uint32_t> colors;
    for (int i = 0; i < 257; ++i) colors.push_back(static_cast<uint32_t>(rng()));
    struct numbers_t {
        uint32_t colors;
        std::array<size_t, 2> bytes;
    };
    for (const numbers_t &n : std::initializer_list<numbers_t>{{2, {1254, 1254}}, {3, {1928, 1934}}, {4, {2408, 2416}}, {5, {2792, 2800}}, {16, {4764, 4788}}, {17, {4904, 4924}}, {256, {9930, 10198}}, {257, {11398, 11684}}}) {
        out.push_back({make_picture(std::to_string(n.colors) + " colors", 131, 70, [&](uint32_t, uint32_t) { return colors[rng() % n.colors]; }), n.bytes});
        for (uint32_t i = 0; i < n.colors; ++i) out.back().picture.pixels[size_t{131} * 5 + i] = colors[i]; // all of them are there
    }

    // pixels that can be guessed from the ones next to them
    out.push_back({make_picture("ramps", 200, 120, [](const uint32_t x, const uint32_t y) { return (x + y / 2) << 24 | (x + 3) << 16 | (y * 2) << 8 | (255 - (x + y) / 2); }), {82, 100}});
    const auto slope = [&rng](const uint32_t x, const uint32_t y) {
        const uint32_t v = (x * 3 + y * 2) / 4 + rng() % 3;
        const uint32_t red = v + rng() % 2;
        return v << 24 | red << 16 | (v + 20) << 8 | (240 - v);
    };
    out.push_back({make_picture("slope", 160, 100, slope), {10972, 13764}});

    // things that are there several times: next to each other, in rows that move to the side, long ones, and some from as far away as
    // possible with a big page between them
    picture_t tiles = make_picture("tiles", 200, 150, noise);
    for (size_t i = 0; i < tiles.pixels.size(); ++i) tiles.pixels[i] = tiles.pixels[i / 200 % 24 * 200 + i % 200 % 24];
    out.push_back({tiles, {1986, 2610}});
    picture_t slanted = make_picture("slanted", 150, 90, noise);
    for (size_t i = 150; i < slanted.pixels.size(); ++i) {
        if (i % 150 > 1) slanted.pixels[i] = slanted.pixels[i - 152];
    }
    out.push_back({slanted, {1276, 1644}});
    uint32_t left = 0, color = 0;
    const auto runs = [&](uint32_t, uint32_t) {
        if (left-- == 0) {
            left = rng() % 6000;
            color = static_cast<uint32_t>(rng());
        }
        return color;
    };
    out.push_back({make_picture("runs", 300, 250, runs), {228, 264}});
    picture_t far = make_picture("far", 1100, 1000, [](uint32_t, uint32_t) { return 0xFFFFFFFFu; });
    for (size_t i = 0; i < size_t{1100} * 8; ++i) far.pixels[i] = far.pixels[i + size_t{1100} * 953 - 120] = far.pixels[i + size_t{1100} * 973 - 119] = static_cast<uint32_t>(rng());
    out.push_back({far, {27136, 35960}});

    out.push_back({make_scene(220, 160), {12110, 12110}});
    return out;
}

/**
 * @brief with quality 100 every pixel stays as it is, and everything that makes files small works
 */
void test_lossless() {
    std::vector<uint8_t> webp;
    std::vector<uint32_t> got;
    for (const sample_t &sample : make_samples()) {
        for (const image_alpha_t alpha : {IMAGE_WITHOUT_ALPHA, IMAGE_WITH_ALPHA}) {
            if (!round_trip(sample.picture, 100.0f, alpha, &webp, &got)) continue;
            const char *with = alpha == IMAGE_WITH_ALPHA ? " with alpha" : "";
            const size_t wrong = count_wrong(sample.picture, got, alpha), expected = sample.bytes[alpha];
            CHECK(wrong == 0, "webp: %zu pixels of %s%s are different", wrong, sample.picture.name.c_str(), with);
            CHECK(kind_of(webp) == "VP8L", "webp: a lossless one has %s", kind_of(webp).c_str());
            CHECK(webp.size() * 100 <= expected * 101 + 200, "webp: %s%s has %zu bytes, it was %zu", sample.picture.name.c_str(), with, webp.size(), expected);
        }
    }

    // all kinds of small and narrow pictures
    std::mt19937 rng(77);
    std::vector<uint32_t> pixels;
    for (int i = 0; i < 300; ++i) {
        uint32_t width = 1 + rng() % 40, height = 1 + rng() % 40;
        if (i % 10 == 0) width = 1 + rng() % 3;
        if (i % 10 == 1) height = 1 + rng() % 3;
        if (i == 50) width = WEBP_MAX_SIDE, height = 1;
        if (i == 51) width = 2, height = WEBP_MAX_SIDE;
        // colors that differ a lot or a little, from all neighbours or only from some of them
        const auto mask = static_cast<uint32_t>(rng() & rng() & rng()), few = 1 + static_cast<uint32_t>(rng() % 5), base = static_cast<uint32_t>(rng());
        const picture_t picture = make_picture("a small one", width, height, [&](const uint32_t x, const uint32_t y) {
            const auto n = static_cast<uint32_t>(rng());
            return (base + x * 0x01020103u + y * 0x02010201u) ^ (n >> 28 < few ? n & mask : 0u);
        });
        const image_alpha_t alpha = i % 3 == 0 ? IMAGE_WITH_ALPHA : IMAGE_WITHOUT_ALPHA;
        if (!round_trip(picture, 100.0f, alpha, &webp, &got)) continue;
        const size_t wrong = count_wrong(picture, got, alpha);
        CHECK(wrong == 0, "webp: %zu pixels of small picture %d with %u x %u pixels are different", wrong, i, width, height);
    }
}

/**
 * @brief how big the steps of a lossy picture are. the beginning of its data is a list of yes and no, coded with arithmetic
 */
uint32_t level_in(const std::vector<uint8_t> &vp8) {
    size_t at = 12;
    uint32_t value = static_cast<uint32_t>(vp8[10]) << 8 | vp8[11], range = 255;
    int shifted = 0;
    const auto number = [&](const int bits) {
        uint32_t out = 0;
        for (int i = 0; i < bits; ++i) {
            const uint32_t split = 1 + ((range - 1) * 128 >> 8), wide = split << 8;
            const bool yes = value >= wide;
            value -= yes ? wide : 0;
            range = yes ? range - split : split;
            for (; range < 128; range <<= 1) {
                value <<= 1;
                if (++shifted == 8) {
                    shifted = 0;
                    value |= at < vp8.size() ? vp8[at] : 0u;
                    ++at;
                }
            }
            out = out << 1 | (yes ? 1u : 0u);
        }
        return out;
    };
    number(1 + 1 + 1 + 1 + 6 + 3 + 1 + 2); // kind of colors, parts with other steps, how it is smoothed, how many parts
    return number(7);
}

const webp_chunk_t *find_chunk(const std::vector<webp_chunk_t> &chunks, const char *name) {
    const auto found = std::find_if(chunks.begin(), chunks.end(), [name](const webp_chunk_t &chunk) { return chunk.name == name; });
    return found == chunks.end() ? nullptr : &*found;
}

/**
 * @brief how good a picture looks and how big the file is for some qualities, and that they mean the same as in libwebp
 */
void test_lossy() {
    const picture_t scene = make_scene(300, 200);
    std::vector<uint8_t> webp;
    std::vector<uint32_t> got;
    struct quality_t {
        float quality;
        uint32_t level;
        size_t bytes;
        double likeness;
    };
    for (const quality_t &q : std::initializer_list<quality_t>{{0.0f, 127, 1050, 24.26}, {10.0f, 75, 2376, 29.71}, {30.0f, 52, 4002, 32.89}, {50.0f, 38, 4908, 34.65}, {75.0f, 26, 6072, 36.24}, {85.0f, 14, 7808, 37.83},
                                                               {92.0f, 7, 9862, 38.61}, {97.0f, 2, 12562, 39.04}, {99.9f, 0, 14844, 39.24}}) {
        if (!round_trip(scene, q.quality, IMAGE_WITHOUT_ALPHA, &webp, &got)) continue;
        std::vector<webp_chunk_t> chunks;
        std::string error;
        CHECK(webp_file_chunks(webp, &chunks, &error) && kind_of(webp) == "VP8 ", "webp: a lossy one has %s: %s", kind_of(webp).c_str(), error.c_str());
        const webp_chunk_t *vp8 = find_chunk(chunks, "VP8 ");
        const uint32_t level = vp8 ? level_in(vp8->data) : 0;
        CHECK(level == q.level, "webp: quality %g has the steps %u instead of %u", static_cast<double>(q.quality), level, q.level);
        const double alike = likeness(scene, got);
        CHECK(alike > q.likeness - 0.05 && webp.size() * 100 <= q.bytes * 101, "webp: with quality %g %zu bytes and %.2f dB, it was %zu bytes and %.2f dB", static_cast<double>(q.quality), webp.size(), alike,
              q.bytes, q.likeness);
    }
}

/**
 * @brief things in front of nothing: soft edges, holes, and colors where nobody sees them
 */
picture_t make_cutout(const uint32_t width, const uint32_t height) {
    std::mt19937 rng(8);
    picture_t out = make_scene(width, height);
    out.name = "cutout";
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const double dx = (x + 0.5) / width - 0.5, dy = (y + 0.5) / height - 0.5, r = std::sqrt(dx * dx + dy * dy);
            const double alpha = std::clamp((0.42 - r) * 20.0, 0.0, 1.0) * std::clamp((r - 0.1) * 6.0, 0.0, 1.0);
            uint32_t &pixel = out.pixels[size_t{y} * width + x];
            const auto a = static_cast<uint32_t>(std::lround(alpha * 255.0));
            pixel = a << 24 | (a == 0 ? static_cast<uint32_t>(rng()) & 0xFFFFFFu : pixel & 0xFFFFFFu);
        }
    }
    return out;
}

/**
 * @brief alpha stays exactly as it is with every quality, and where it is 0 the colors take no place
 */
void test_alpha() {
    const picture_t cutout = make_cutout(300, 200);
    std::vector<uint8_t> webp, alone;
    std::vector<uint32_t> got;
    std::vector<webp_chunk_t> chunks;
    std::string error;
    struct quality_t {
        float quality;
        size_t bytes;
        double likeness;
    };
    for (const quality_t &q : std::initializer_list<quality_t>{{10.0f, 6464, 31.06}, {75.0f, 8270, 36.54}, {95.0f, 11104, 38.39}}) {
        if (!round_trip(cutout, q.quality, IMAGE_WITH_ALPHA, &webp, &got)) continue;
        CHECK(kind_of(webp) == "VP8X+ALPH+VP8 " && webp_file_chunks(webp, &chunks, &error), "webp: a lossy one with alpha has %s", kind_of(webp).c_str());
        const webp_chunk_t *features = find_chunk(chunks, "VP8X");
        CHECK(features && features->data.size() == 10 && webp_number(features->data, 0, 4) == 0x10 && webp_number(features->data, 4, 3) == 299 && webp_number(features->data, 7, 3) == 199,
              "webp: a lossy one with alpha says something else about itself");
        size_t wrong = 0;
        for (size_t i = 0; i < got.size(); ++i) wrong += got[i] >> 24 != cutout.pixels[i] >> 24;
        const double alike = likeness(cutout, got);
        CHECK(wrong == 0 && alike > q.likeness - 0.05 && webp.size() * 100 <= q.bytes * 101, "webp: with alpha and quality %g %zu of its values are different, %zu bytes and %.2f dB, it was %zu bytes and %.2f dB",
              static_cast<double>(q.quality), wrong, webp.size(), alike, q.bytes, q.likeness);
    }

    // without alpha, or when all is visible, there's no chunk for it. what is in A doesn't matter then
    picture_t scene = make_scene(100, 80);
    round_trip(scene, 60.0f, IMAGE_WITH_ALPHA, &alone, &got);
    CHECK(kind_of(alone) == "VP8 ", "webp: everything is visible, but there is %s", kind_of(alone).c_str());
    for (size_t i = 0; i < scene.pixels.size(); ++i) scene.pixels[i] = (scene.pixels[i] & 0xFFFFFFu) | static_cast<uint32_t>(i) << 24;
    for (const float quality : {60.0f, 100.0f}) {
        std::vector<uint8_t> visible;
        picture_t opaque = scene;
        for (uint32_t &p : opaque.pixels) p |= 0xFF000000u;
        round_trip(scene, quality, IMAGE_WITHOUT_ALPHA, &webp, &got);
        round_trip(opaque, quality, IMAGE_WITHOUT_ALPHA, &visible, &got);
        CHECK(webp == visible && (quality == 100.0f || webp == alone), "webp: with quality %g A makes a difference without alpha", static_cast<double>(quality));
    }
}

/**
 * @brief pictures with few colors are exact with every quality when that is smaller, and pictures of every size work
 */
void test_small_ones() {
    std::vector<uint8_t> webp, exact;
    std::vector<uint32_t> got;
    std::mt19937 rng(31);
    const auto stripes = [&](const uint32_t colors, const uint32_t alpha) {
        return make_picture("stripes", 128, 90, [=](const uint32_t x, const uint32_t y) { return alpha << 24 | (y * 128 + x) % colors * 0x010307u; });
    };
    struct few_t {
        uint32_t colors, alpha;
        float quality;
        const char *kind;
    };
    for (const few_t &few : std::initializer_list<few_t>{{3, 0xFF, 75.0f, "VP8L"}, {1024, 0xFF, 75.0f, "VP8L"}, {1025, 0xFF, 75.0f, "VP8 "}, {3, 0x40, 75.0f, "VP8L"}, {1025, 0x40, 75.0f, "VP8X+ALPH+VP8 "}}) {
        const picture_t picture = stripes(few.colors, few.alpha);
        if (!round_trip(picture, few.quality, IMAGE_WITH_ALPHA, &webp, &got)) continue;
        const std::string kind = kind_of(webp);
        CHECK(kind == few.kind && (kind != "VP8L" || count_wrong(picture, got, IMAGE_WITH_ALPHA) == 0), "webp: with %u colors and alpha %u there is %s", few.colors, few.alpha, kind.c_str());
        round_trip(picture, 100.0f, IMAGE_WITH_ALPHA, &exact, &got);
        CHECK(kind != "VP8L" || webp == exact, "webp: with %u colors it isn't the lossless one", few.colors);
    }
    // few colors, but a mess: a smaller file is worth more. with alpha it is the whole file that counts
    const picture_t mess = make_picture("a mess", 128, 90, [&rng](uint32_t, uint32_t) { return 0xFF000000u | (static_cast<uint32_t>(rng()) & 0x0F0F0Fu) * 9u; });
    round_trip(mess, 20.0f, IMAGE_WITHOUT_ALPHA, &webp, &got);
    CHECK(kind_of(webp) == "VP8 ", "webp: noise with quality 20 has %s", kind_of(webp).c_str());

    for (int i = 0; i < 200; ++i) {
        uint32_t width = 1 + rng() % 50, height = 1 + rng() % 50;
        if (i < 34) width = 1 + static_cast<uint32_t>(i), height = 1;
        if (i == 60) width = WEBP_MAX_SIDE;
        if (i == 61) height = WEBP_MAX_SIDE;
        const auto red = static_cast<uint32_t>(rng()), step = static_cast<uint32_t>(rng()) & 0x03030303u;
        // the smoother they are the closer they are to the original
        const uint32_t rough = i % 4 == 0 ? 0u : 0x07070707u;
        const picture_t picture = make_picture("one of any size", width, height, [&](const uint32_t x, const uint32_t y) {
            uint32_t out = 0;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t value = (red >> 8 * c & 0xFF) + (step >> 8 * c & 0xFF) * (x + 2 * y) + (static_cast<uint32_t>(rng()) & rough & 0xFF);
                out = out << 8 | (value % 512 < 256 ? value % 256 : 255 - value % 256);
            }
            return out;
        });
        const float quality = i % 5 == 0 ? 95.0f : static_cast<float>(20 + rng() % 70);
        const image_alpha_t alpha = i % 3 == 0 ? IMAGE_WITH_ALPHA : IMAGE_WITHOUT_ALPHA;
        if (!round_trip(picture, quality, alpha, &webp, &got)) continue;
        picture_t seen = picture;
        for (uint32_t &p : seen.pixels) p |= alpha == IMAGE_WITH_ALPHA ? 0u : 0xFF000000u;
        const double alike = likeness(seen, got);
        CHECK(alike > (quality > 80.0f ? 30.0 : 22.0), "webp: picture %d with %u x %u pixels and quality %g is only %.1f dB like it was", i, width, height, static_cast<double>(quality), alike);
    }
}

/**
 * @brief the encoder has to know exactly what the decoder makes out of a file: every macroblock begins with what the ones before look
 *        like, so a difference would grow and grow. gray noise shows that best, it has nothing that gets lost with the colors
 */
void test_no_drift() {
    std::mt19937 rng(3);
    std::vector<uint8_t> webp;
    std::vector<uint32_t> got;
    const picture_t noise = make_picture("gray noise", 400, 300, [&rng](uint32_t, uint32_t) { return 0xFF000000u | (16u + static_cast<uint32_t>(rng()) % 220u) * 0x010101u; });
    struct steps_t {
        float quality;
        double least;
    };
    for (const steps_t &s : std::initializer_list<steps_t>{{99.9f, 49.10}, {92.0f, 43.16}, {75.0f, 35.04}, {30.0f, 29.60}}) {
        if (!round_trip(noise, s.quality, IMAGE_WITHOUT_ALPHA, &webp, &got)) continue;
        // the last corner is as good as all of it
        picture_t corner = make_picture("corner", 80, 60, [&](const uint32_t x, const uint32_t y) { return noise.pixels[size_t{y + 240} * 400 + x + 320]; });
        std::vector<uint32_t> last;
        for (uint32_t y = 240; y < 300; ++y) last.insert(last.end(), got.begin() + y * 400 + 320, got.begin() + y * 400 + 400);
        const double alike = likeness(noise, got), at_end = likeness(corner, last);
        CHECK(alike > s.least - 0.05 && at_end > s.least - 0.5, "webp: gray noise with quality %g is %.2f dB like it was, %.2f dB at the end", static_cast<double>(s.quality), alike, at_end);
    }
}

/**
 * @brief how many macroblocks are described in the first part of a lossy picture isn't limited, but its size is. then all of them get
 *        the short description
 */
void test_first_part() {
    std::mt19937 rng(4);
    picture_t noise = make_scene(320, 240);
    for (uint32_t &p : noise.pixels) p ^= static_cast<uint32_t>(rng()) & 0x1F1F1Fu;
    std::vector<uint8_t> normal, limited, huge;
    const auto first_part = [](const std::vector<uint8_t> &vp8) { return webp_number(vp8, 0, 3) >> 5; };
    webp::lossy_encode(noise.pixels.data(), 320, 320, 240, false, 10, &normal);
    webp::lossy_encode(noise.pixels.data(), 320, 320, 240, false, 10, &huge, first_part(normal));
    webp::lossy_encode(noise.pixels.data(), 320, 320, 240, false, 10, &limited, first_part(normal) - 1);
    CHECK(huge == normal && limited != normal, "webp: the size of the first part counts too early or too late");
    const size_t macroblocks = 20 * 15;
    CHECK(first_part(limited) * 8 < macroblocks * 9 + 3000, "webp: %u bytes for the short description, %u normally", first_part(limited), first_part(normal));
    image_t image;
    std::string error;
    for (const std::vector<uint8_t> *vp8 : {&normal, &limited}) {
        const bool read = webp::lossy_decode(vp8->data(), vp8->size(), &image, &error);
        image.pixels.resize(noise.pixels.size());
        const double alike = likeness(noise, image.pixels);
        CHECK(read && alike > 29.1, "webp: with %u bytes in the first part %.2f dB: %s", first_part(*vp8), alike, error.c_str());
    }
}

/**
 * @brief the frames of an animated webp are the ones that went into it, for the time they should be seen, and only what changed is in the
 *        file. png_animation_t has the same code for waiting frames and for finding changes, test_image.cpp has more about those
 */
void test_animation() {
    constexpr uint32_t WIDE = 53, HIGH = 37;
    char directory[] = "/tmp/openrast_webp_XXXXXX";
    CHECK(mkdtemp(directory) != nullptr, "webp animation: no temporary directory");
    const std::string path = std::string(directory) + "/frames.webp";
    std::mt19937 rng(7);

    // parts begin at even places
    struct part_t {
        uint32_t x, y, width, height;
    };
    std::vector<part_t> changed = {{0, 0, WIDE, HIGH}};
    std::vector<std::vector<uint32_t>> frames(1);
    for (uint32_t i = 0; i < WIDE * HIGH; ++i) frames[0].push_back(static_cast<uint32_t>(rng()));
    const auto change = [&](const part_t part, const uint32_t bits, const part_t in_file) {
        frames.push_back(frames.back());
        for (uint32_t y = part.y; y < part.y + part.height; ++y) {
            for (uint32_t x = part.x; x < part.x + part.width; ++x) frames.back()[size_t{y} * WIDE + x] ^= bits;
        }
        changed.push_back(in_file);
    };
    change({5, 9, 20, 11}, 0x00010000u, {4, 8, 21, 12});
    change({6, 10, 3, 2}, 0x00000100u, {6, 10, 3, 2});
    change({WIDE - 1, HIGH - 1, 1, 1}, 0x00800000u, {WIDE - 1, HIGH - 1, 1, 1});
    change({WIDE - 2, HIGH - 2, 1, 1}, 0x00800000u, {WIDE - 3, HIGH - 3, 2, 2});
    change({0, 0, 0, 0}, 0, {0, 0, 1, 1}); // a frame can't be empty
    const size_t only_alpha = frames.size();
    change({30, 3, 3, 30}, 0x80000000u, {30, 2, 3, 31});
    change({0, 0, WIDE, HIGH}, 0x00FFFFFFu, {0, 0, WIDE, HIGH});

    std::string error;
    webp_animation_t webp;
    animated_webp_t got;
    struct speed_t {
        uint32_t per_second;
        std::array<uint32_t, 4> milliseconds; // of the first frames
        uint32_t of_all;
    };
    const speed_t speeds[] = {{25, {40, 40, 40, 40}, 320}, {24, {42, 41, 42, 42}, 333}, {60, {17, 16, 17, 17}, 133}, {1000, {1, 1, 1, 1}, 8}, {1, {1000, 1000, 1000, 1000}, 8000}};
    for (const speed_t &speed : speeds) {
        const image_alpha_t alpha = speed.per_second % 2 == 0 ? IMAGE_WITH_ALPHA : IMAGE_WITHOUT_ALPHA;
        const uint32_t opaque = alpha == IMAGE_WITH_ALPHA ? 0u : 0xFF000000u;
        bool ok = webp.open(path.c_str(), WIDE, HIGH, speed.per_second, 100.0f, &error, alpha);
        for (const std::vector<uint32_t> &pixels : frames) ok = ok && webp.add(pixels.data(), &error);
        ok = ok && webp.close(&error);
        const std::vector<uint8_t> bytes = bytes_of(path);
        CHECK(ok && webp.size() == bytes.size() && animated_webp_read(bytes, &got, &error), "webp animation: %zu bytes, %llu written: %s", bytes.size(), static_cast<unsigned long long>(webp.size()), error.c_str());
        CHECK(got.width == WIDE && got.height == HIGH && got.plays == 0 && got.alpha == (alpha == IMAGE_WITH_ALPHA) && got.frames.size() == frames.size(),
              "webp animation: %u x %u, %zu frames, played %u times, alpha %d", got.width, got.height, got.frames.size(), got.plays, got.alpha);
        uint32_t sum = 0;
        for (size_t i = 0; i < got.frames.size(); ++i) {
            const shown_frame_t &frame = got.frames[i];
            size_t wrong = 0;
            for (size_t p = 0; p < frame.pixels.size(); ++p) wrong += frame.pixels[p] != (frames[i][p] | opaque);
            CHECK(wrong == 0 && got.kinds[i] == "VP8L", "webp animation: %zu pixels of frame %zu are different, it has %s", wrong, i, got.kinds[i].c_str());
            const part_t part = i == only_alpha && alpha == IMAGE_WITHOUT_ALPHA ? part_t{0, 0, 1, 1} : changed[i];
            CHECK(frame.x == part.x && frame.y == part.y && frame.width == part.width && frame.height == part.height, "webp animation: frame %zu has %u x %u pixels at %u %u in the file", i, frame.width,
                  frame.height, frame.x, frame.y);
            CHECK(i >= 4 || got.durations[i] == speed.milliseconds[i], "webp animation: with %u frames per second frame %zu takes %u ms", speed.per_second, i, got.durations[i]);
            sum += got.durations[i];
        }
        CHECK(sum == speed.of_all, "webp animation: with %u frames per second all frames take %u ms", speed.per_second, sum);
    }

    // lossy ones, where parts of frames have alpha and others don't
    const picture_t scene = make_scene(120, 90), cutout = make_cutout(120, 90);
    picture_t both = scene;
    for (uint32_t y = 20; y < 71; ++y) std::copy_n(cutout.pixels.begin() + y * 120 + 7, 100, both.pixels.begin() + y * 120 + 7);
    const picture_t *const shown[] = {&scene, &cutout, &scene, &both};
    for (const float quality : {40.0f, 90.0f}) {
        bool ok = webp.open(path.c_str(), 120, 90, 30, quality, &error, IMAGE_WITH_ALPHA);
        for (const picture_t *picture : shown) ok = ok && webp.add(picture->pixels.data(), &error);
        ok = ok && webp.close(&error) && animated_webp_read(bytes_of(path), &got, &error);
        CHECK(ok && got.frames.size() == 4 && got.kinds == std::vector<std::string>({"VP8 ", "ALPH+VP8 ", "VP8 ", "ALPH+VP8 "}), "webp animation: lossy: %zu frames: %s", got.frames.size(), error.c_str());
        for (size_t i = 0; i < got.frames.size(); ++i) {
            size_t wrong = 0;
            for (size_t p = 0; p < got.frames[i].pixels.size(); ++p) wrong += got.frames[i].pixels[p] >> 24 != shown[i]->pixels[p] >> 24;
            const double alike = likeness(*shown[i], got.frames[i].pixels);
            CHECK(wrong == 0 && alike > (quality > 80.0f ? 34.0 : 30.0), "webp animation: frame %zu with quality %g is %.2f dB like it was, %zu alphas are different", i, static_cast<double>(quality), alike, wrong);
        }
        const shown_frame_t &last = got.frames.back();
        CHECK(last.x == 6 && last.y == 20 && last.width == 101 && last.height == 51, "webp animation: the last frame has %u x %u pixels at %u %u in the file", last.width, last.height, last.x, last.y);
    }

    // what can't work says why
    const auto fails = [&error](const bool ok, const char *reason) { return !ok && error.find(reason) != std::string::npos; };
    const uint32_t *pixels = scene.pixels.data();
    CHECK(fails(webp.add(pixels, &error), "no animated webp is open") && fails(webp.close(&error), "no animated webp is open"), "webp animation: a closed one: %s", error.c_str());
    CHECK(fails(webp.open(nullptr, 2, 2, 25, 75.0f, &error), "no webp file name"), "webp animation: no file: %s", error.c_str());
    CHECK(fails(webp.open(path.c_str(), 0, 2, 25, 75.0f, &error), "width") && fails(webp.open(path.c_str(), 2, WEBP_MAX_SIDE + 1, 25, 75.0f, &error), "width"), "webp animation: a wrong size: %s", error.c_str());
    CHECK(fails(webp.open(path.c_str(), 2, 2, 0, 75.0f, &error), "per second") && fails(webp.open(path.c_str(), 2, 2, 1001, 75.0f, &error), "per second"), "webp animation: a wrong speed: %s", error.c_str());
    CHECK(fails(webp.open(path.c_str(), 2, 2, 25, 100.5f, &error), "quality"), "webp animation: a wrong quality: %s", error.c_str());
    // the one that is open goes on as it was
    CHECK(webp.open(path.c_str(), 120, 90, 25, 100.0f, &error) && fails(webp.open(path.c_str(), 2, 2, 25, 10.0f, &error), "the webp before isn't closed"), "webp animation: two at once: %s", error.c_str());
    CHECK(fails(webp.close(&error), "an animated webp needs a frame") && webp.add(pixels, &error) && webp.close(&error) && animated_webp_read(bytes_of(path), &got, &error) && got.frames.size() == 1 &&
              got.frames[0].pixels == scene.pixels,
          "webp animation: after a second one: %s", error.c_str());
    if (webp.open("/dev/full", 120, 90, 25, 100.0f, &error)) {
        bool ok = true;
        for (unsigned i = 0; i < 2 * thread_pool_t::physical_cores() && ok; ++i) ok = webp.add(shown[i % 2]->pixels.data(), &error);
        ok = ok && webp.close(&error);
        CHECK(fails(ok, "could not write /dev/full"), "webp animation: a full disk: %s", error.c_str());
    }
    unlink(path.c_str());
    rmdir(directory);
}

/**
 * @brief files, and what can't be written
 */
void test_errors() {
    const picture_t scene = make_scene(60, 40);
    const uint32_t *pixels = scene.pixels.data();
    std::vector<uint8_t> webp = {1, 2, 3};
    std::string error;
    const auto fails = [&error](const bool ok, const char *reason) { return !ok && error.find(reason) != std::string::npos; };
    CHECK(fails(webp_encode(nullptr, 4, 4, 75.0f, &webp, &error), "no pixels") && fails(webp_encode(pixels, 4, 4, 75.0f, nullptr, &error), "no pixels"), "webp: no pixels: %s", error.c_str());
    CHECK(fails(webp_encode(pixels, 0, 4, 75.0f, &webp, &error), "from 1 to 16383") && fails(webp_encode(pixels, 4, 0, 75.0f, &webp, &error), "from 1 to 16383"), "webp: an empty one: %s", error.c_str());
    CHECK(fails(webp_encode(pixels, WEBP_MAX_SIDE + 1, 1, 75.0f, &webp, &error), "from 1 to 16383") && fails(webp_encode(pixels, 1, WEBP_MAX_SIDE + 1, 75.0f, &webp, &error), "from 1 to 16383"),
          "webp: one that is too big: %s", error.c_str());
    CHECK(fails(webp_encode(pixels, WEBP_MAX_SIDE, 4097, 75.0f, &webp, &error), "67108864 pixels"), "webp: one with too many pixels: %s", error.c_str());
    for (const float quality : {-0.1f, 100.1f, NAN, INFINITY}) CHECK(fails(webp_encode(pixels, 4, 4, quality, &webp, &error), "from 0 to 100"), "webp: quality %g: %s", static_cast<double>(quality), error.c_str());
    CHECK(webp == std::vector<uint8_t>({1, 2, 3}), "webp: something in it after an error");
    CHECK(!webp_encode(pixels, 0, 0, 75.0f, &webp, nullptr), "webp: nobody wants to know why");

    char directory[] = "/tmp/openrast_webp_XXXXXX";
    CHECK(mkdtemp(directory) != nullptr, "webp: no temporary directory");
    const std::string path = std::string(directory) + "/picture.webp";
    for (const image_alpha_t alpha : {IMAGE_WITHOUT_ALPHA, IMAGE_WITH_ALPHA}) {
        const picture_t cutout = make_cutout(60, 40);
        image_t image;
        const bool ok = webp_write(path.c_str(), cutout.pixels.data(), 60, 40, 80.0f, &error, alpha) && webp_encode(cutout.pixels.data(), 60, 40, 80.0f, &webp, &error, alpha);
        CHECK(ok && bytes_of(path) == webp && image_load(path.c_str(), &image, &error) && image.width == 60 && image.height == 40, "webp: a file: %s", error.c_str());
        CHECK(image.pixels[0] >> 24 == (alpha == IMAGE_WITH_ALPHA ? 0u : 255u), "webp: a file with the wrong alpha");
    }
    CHECK(fails(webp_write(nullptr, pixels, 60, 40, 75.0f, &error), "no webp file name"), "webp: no file: %s", error.c_str());
    CHECK(fails(webp_write((std::string(directory) + "/gone/picture.webp").c_str(), pixels, 60, 40, 75.0f, &error), "could not create"), "webp: a missing directory: %s", error.c_str());
    if (access("/dev/full", W_OK) == 0) CHECK(fails(webp_write("/dev/full", pixels, 60, 40, 75.0f, &error), "could not write /dev/full"), "webp: a full disk: %s", error.c_str());
    unlink(path.c_str());
    rmdir(directory);
}

} // namespace

void run_webp_tests() {
    test_lossless();
    test_lossy();
    test_alpha();
    test_small_ones();
    test_no_drift();
    test_first_part();
    test_animation();
    test_errors();
}
