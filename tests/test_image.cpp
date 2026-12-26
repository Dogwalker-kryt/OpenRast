/**
 * Image decoder tests: the fixtures in tests/data/images come from scripts/gen_image_fixtures.py,
 * which also wrote the pixels every one of them has to decode to. And tests for the png encoder, for animated pngs and for
 * pictures with alpha.
 */

#include "animated_png.hpp"
#include "test_common.hpp"
#include "../src/image/alpha.hpp"
#include "../src/image/deflate.hpp"
#include "../src/image/image.hpp"
#include "../src/image/inflate.hpp"
#include "../src/render/thread_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

static std::string fixture_dir() {
    return std::string(OPENRAST_TEST_DATA_DIR) + "/images/";
}

static std::vector<uint8_t> read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

static int channel_difference(const uint32_t a, const uint32_t b) {
    int worst = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        worst = std::max(worst, std::abs(static_cast<int>((a >> shift) & 0xFF) - static_cast<int>((b >> shift) & 0xFF)));
    }
    return worst;
}

/**
 * @brief every fixture decodes to exactly the pixels the generator wrote next to it
 */
static void test_fixtures() {
    std::ifstream manifest(fixture_dir() + "manifest.txt");
    CHECK(manifest.good(), "images: no manifest.txt in %s, run scripts/gen_image_fixtures.py", fixture_dir().c_str());

    std::string name;
    uint32_t width, height;
    int tolerance;
    int files = 0;
    while (manifest >> name >> width >> height >> tolerance) {
        ++files;
        const std::string path = fixture_dir() + name;

        image_t image;
        std::string error;
        const bool decoded = image_load(path.c_str(), &image, &error);
        CHECK(decoded, "%s: %s", name.c_str(), error.c_str());
        if (!decoded) continue;

        CHECK(image.width == width && image.height == height, "%s: decoded as %ux%u, expected %ux%u",
              name.c_str(), image.width, image.height, width, height);
        if (image.width != width || image.height != height) continue;

        const std::vector<uint8_t> expected_bytes = read_file(path.substr(0, path.rfind('.')) + ".argb");
        CHECK(expected_bytes.size() == image.pixels.size() * 4, "%s: .argb file has the wrong size", name.c_str());
        if (expected_bytes.size() != image.pixels.size() * 4) continue;

        int worst = 0;
        size_t worst_at = 0;
        for (size_t i = 0; i < image.pixels.size(); ++i) {
            uint32_t expected;
            std::memcpy(&expected, &expected_bytes[i * 4], 4);
            const int d = channel_difference(expected, image.pixels[i]);
            if (d > worst) {
                worst = d;
                worst_at = i;
            }
        }
        CHECK(worst <= tolerance, "%s: pixel (%zu, %zu) is off by %d", name.c_str(), worst_at % width, worst_at / width, worst);
    }
    CHECK(files >= 145, "images: only %d fixtures in the manifest", files);
}

/**
 * @brief cut off and corrupted files: decoding has to fail cleanly or give a consistent image, never crash
 *        or read out of bounds (the asan build checks that part)
 */
static void test_corrupt_files() {
    const char *names[] = {"rgb8_dynamic_n.png", "rgb8_fixed_i.png", "palette4_i.png", "rgba16_i.png", "big_rgb.png",
                           "rgb24_rle_bottom.tga", "rgba32_rle.tga", "mapped8.tga", "color_ascii.ppm", "color16.ppm",
                           "jpeg_sub420.jpg", "jpeg_restart1.jpg", "jpeg_progressive.jpg", "jpeg_progressive_refine.jpg",
                           "jpeg_ycck.jpg", "jpeg_submixed.jpg",
                           "webp_q85.webp", "webp_alpha.webp", "webp_alpha_raw_2.webp", "webp_random_4.webp", "webp_random_6.webp",
                           "webp_lossless.webp", "webp_palette4.webp", "webp_built_1.webp", "webp_built_3.webp", "webp_built_6.webp",
                           "webp_animation.webp"};
    std::mt19937 rng(12345);
    int decoded = 0;
    int failed = 0;
    int inconsistent = 0;

    const auto try_decode = [&](const std::vector<uint8_t> &bytes, const char *name) {
        image_t image;
        std::string error;
        if (image_decode(bytes.data(), bytes.size(), name, &image, &error)) {
            ++decoded;
            const bool sane = image.width > 0 && image.height > 0 && image.width <= IMAGE_MAX_SIDE && image.height <= IMAGE_MAX_SIDE &&
                              image.pixels.size() == static_cast<size_t>(image.width) * image.height;
            inconsistent += !sane;
        } else {
            ++failed;
            inconsistent += error.empty(); // a failure always says why
        }
    };

    for (const char *name : names) {
        const std::vector<uint8_t> data = read_file(fixture_dir() + name);
        CHECK(!data.empty(), "corrupt: could not read %s", name);
        if (data.empty()) continue;

        const size_t step = std::max<size_t>(1, data.size() / 61);
        for (size_t length = 0; length < data.size(); length += step) {
            try_decode(std::vector<uint8_t>(data.begin(), data.begin() + static_cast<long>(length)), name);
        }

        std::uniform_int_distribution<size_t> position(0, data.size() - 1);
        std::uniform_int_distribution<int> bits(1, 255);
        for (int i = 0; i < 150; ++i) {
            std::vector<uint8_t> broken = data;
            for (int k = 0; k < 1 + i % 3; ++k) broken[position(rng)] ^= static_cast<uint8_t>(bits(rng));
            try_decode(broken, name);
        }
    }

    CHECK(inconsistent == 0, "corrupt: %d decodes gave an inconsistent image or failed without a reason", inconsistent);
    CHECK(failed > 500, "corrupt: only %d of %d broken files were rejected, the checks are too loose", failed, failed + decoded);
}

/**
 * @brief offset of the body of the first segment with this marker before the scan data, 0 if there is none
 */
static size_t jpeg_segment(const std::vector<uint8_t> &data, const uint8_t marker) {
    size_t at = 2;
    while (at + 4 <= data.size() && data[at] == 0xFF) {
        if (data[at + 1] == marker) return at + 4;
        if (data[at + 1] == 0xDA) break;
        at += 2 + (static_cast<size_t>(data[at + 2]) << 8 | data[at + 3]);
    }
    return 0;
}

/**
 * @brief well formed jpegs with one thing changed the decoder does not support or that is invalid: each has
 *        to fail, with the right reason
 */
static void test_jpeg_rejects() {
    const std::vector<uint8_t> baseline = read_file(fixture_dir() + "jpeg_sub420.jpg");
    const std::vector<uint8_t> full = read_file(fixture_dir() + "jpeg_sub444.jpg");
    const size_t frame = jpeg_segment(baseline, 0xC0);
    const size_t full_frame = jpeg_segment(full, 0xC0);
    const size_t huffman = jpeg_segment(baseline, 0xC4);
    CHECK(frame && full_frame && huffman, "jpeg rejects: the fixtures have no baseline frame or huffman table");
    if (!frame || !full_frame || !huffman) return;

    image_t image;
    std::string error;
    CHECK(image_decode(baseline.data(), baseline.size(), "unpatched.jpg", &image, &error), "jpeg rejects: unpatched: %s", error.c_str());

    const auto rejects = [&](const char *what, const std::vector<uint8_t> &bytes, const char *reason) {
        error.clear();
        const bool decoded = image_decode(bytes.data(), bytes.size(), what, &image, &error);
        CHECK(!decoded, "jpeg rejects: %s decoded", what);
        CHECK(error.find(reason) != std::string::npos, "jpeg rejects: %s failed with \"%s\", expected \"%s\"", what, error.c_str(), reason);
    };

    std::vector<uint8_t> b = baseline;
    b[frame - 3] = 0xC9;
    rejects("SOF9", b, "arithmetic coded jpeg is not supported");

    b = baseline;
    b[frame - 3] = 0xC3;
    rejects("SOF3", b, "lossless jpeg is not supported");

    b = baseline;
    b[frame - 3] = 0xC5;
    rejects("SOF5", b, "hierarchical jpeg is not supported");

    b = baseline;
    b[frame] = 12;
    rejects("12 bit precision", b, "only 8 bit jpeg is supported");

    b = baseline;
    b[frame + 5] = 2;
    rejects("2 components", b, "jpeg needs 1, 3 or 4 color components");

    b = baseline;
    b[frame + 1] = b[frame + 2] = 0;
    rejects("height 0", b, "height in a DNL marker");

    b = baseline;
    b[frame + 3] = b[frame + 4] = 0;
    rejects("width 0", b, "jpeg image has no pixels");

    b = baseline; // y 2x2, cb 3x1: 2 is not a multiple of 3
    b[frame + 6 + 3 + 1] = 0x31;
    rejects("fractional subsampling", b, "fractional chroma subsampling");

    b = baseline;
    b[frame + 6 + 1] = 0x55;
    rejects("sampling factor 5", b, "bad jpeg frame header");

    b = full; // y 4x3 and two 1x1 chroma components make 14 blocks per mcu, at most 10 are allowed
    b[full_frame + 6 + 1] = 0x43;
    rejects("14 blocks per mcu", b, "bad jpeg scan header");

    b = baseline; // the first table gets 3 codes of length 1, the counts still add up to the same total
    uint8_t *counts = &b[huffman + 1];
    for (int moved = 0, length = 15; moved < 3 - counts[0] && length > 0; --length) {
        const int take = std::min<int>(counts[length], 3 - counts[0] - moved);
        counts[length] = static_cast<uint8_t>(counts[length] - take);
        moved += take;
        if (moved == 3 - counts[0]) {
            counts[0] = 3;
            break;
        }
    }
    CHECK(counts[0] == 3, "jpeg rejects: could not build an over-subscribed huffman table");
    rejects("over-subscribed huffman table", b, "bad jpeg huffman table");

    b = baseline;
    b[huffman] = 0x24;
    rejects("huffman table class 2", b, "bad jpeg huffman table");

    b = baseline;
    b.erase(b.begin(), b.begin() + 2);
    rejects("no SOI", b, "unknown image format");

    b = std::vector<uint8_t>(baseline.begin(), baseline.begin() + static_cast<long>(huffman));
    rejects("cut off before the scan", b, "jpeg");
}

/**
 * @brief where the bytes of a chunk begin in a webp file, 0 when there is none with this name
 */
static size_t webp_chunk(const std::vector<uint8_t> &data, const char *name, const size_t from = 12) {
    for (size_t at = from; at + 8 <= data.size();) {
        if (std::memcmp(&data[at], name, 4) == 0) return at + 8;
        const size_t size = static_cast<size_t>(data[at + 4]) | static_cast<size_t>(data[at + 5]) << 8 | static_cast<size_t>(data[at + 6]) << 16;
        at += 8 + size + (size & 1);
    }
    return 0;
}

/**
 * @brief webp files with one thing changed that isn't allowed or not supported: each has to fail, with the right reason
 */
static void test_webp_rejects() {
    const std::vector<uint8_t> lossy = read_file(fixture_dir() + "webp_q85.webp"), lossless = read_file(fixture_dir() + "webp_built_8.webp");
    const std::vector<uint8_t> alpha = read_file(fixture_dir() + "webp_alpha_raw_0.webp"), animation = read_file(fixture_dir() + "webp_animation.webp");
    const size_t frame = webp_chunk(lossy, "VP8 "), exact = webp_chunk(lossless, "VP8L"), opacity = webp_chunk(alpha, "ALPH");
    const size_t first = webp_chunk(animation, "ANMF");
    CHECK(frame && exact && opacity && first, "webp rejects: a fixture lacks a chunk");
    if (!frame || !exact || !opacity || !first) return;

    image_t image;
    std::string error;
    const auto rejects = [&](const char *what, const std::vector<uint8_t> &bytes, const char *reason) {
        error.clear();
        const bool decoded = image_decode(bytes.data(), bytes.size(), what, &image, &error);
        CHECK(!decoded, "webp rejects: %s decoded", what);
        CHECK(error == reason, "webp rejects: %s failed with \"%s\", expected \"%s\"", what, error.c_str(), reason);
    };
    const auto with = [](std::vector<uint8_t> bytes, const size_t at, const int value) {
        bytes[at] = static_cast<uint8_t>(value);
        return bytes;
    };
    const auto end = [](const std::vector<uint8_t> &bytes, const size_t size) { return std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<long>(size)); };

    // the container
    rejects("another RIFF file", with(lossy, 8, 'A'), "unknown image format, supported are png, jpeg, webp, tga and pnm");
    rejects("only a header", end(lossy, 12), "webp file has no image");
    rejects("no image", with(lossy, frame - 8, 'W'), "webp file has no image");
    rejects("cut off", end(lossy, lossy.size() - 2), "webp image is cut off");
    rejects("cut off before the pixels", end(alpha, opacity + 20), "webp file has no image");
    rejects("a frame outside of the animation", with(animation, first, 10), "bad webp animation");
    rejects("a frame below the animation", with(animation, first + 3, 9), "bad webp animation");
    rejects("a frame in a frame", with(with(with(with(animation, first + 16, 'A'), first + 17, 'N'), first + 18, 'M'), first + 19, 'F'), "bad webp animation");

    // lossy frames
    rejects("not a key frame", with(lossy, frame, lossy[frame] | 1), "bad webp frame header");
    rejects("a frame that isn't shown", with(lossy, frame, lossy[frame] & ~0x10), "bad webp frame header");
    rejects("version 4", with(lossy, frame, (lossy[frame] & ~0x0E) | 4 << 1), "bad webp frame header");
    for (size_t i = 3; i < 6; ++i) rejects("another start code", with(lossy, frame + i, lossy[frame + i] ^ 1), "bad webp frame header");
    rejects("no width", with(with(lossy, frame + 6, 0), frame + 7, 0xC0), "webp image has no pixels");
    rejects("no height", with(with(lossy, frame + 8, 0), frame + 9, 0xC0), "webp image has no pixels");
    rejects("16383 x 16383", with(with(with(with(lossy, frame + 6, 0xFF), frame + 7, 0x3F), frame + 8, 0xFF), frame + 9, 0x3F), "webp image is too big");
    rejects("a first part longer than the file", with(lossy, frame + 2, 0xFF), "webp image is cut off");

    // the numbers in four parts. the last one is as short as it can be
    const std::vector<uint8_t> parts = read_file(fixture_dir() + "webp_random_3.webp");
    const size_t many = webp_chunk(parts, "VP8 ");
    CHECK(many == 20 && image_decode(parts.data(), parts.size(), nullptr, &image, &error), "webp: four parts: %s", error.c_str());
    if (many != 20) return;
    const auto with_size = [](std::vector<uint8_t> bytes) { // of the only chunk
        for (int i = 0; i < 4; ++i) bytes[16 + static_cast<size_t>(i)] = static_cast<uint8_t>((bytes.size() - 20) >> 8 * i);
        return bytes;
    };
    const size_t size = parts[16] | static_cast<size_t>(parts[17]) << 8;
    rejects("numbers that end too early", with_size(end(parts, many + size - 1)), "webp image is cut off");
    // a longer first part has something after its numbers that nobody reads
    const std::vector<uint32_t> pixels = image.pixels;
    const size_t sizes = many + 10 + ((parts[many] | static_cast<size_t>(parts[many + 1]) << 8 | static_cast<size_t>(parts[many + 2]) << 16) >> 5);
    const size_t length = (parts[sizes] | static_cast<size_t>(parts[sizes + 1]) << 8) + 70000;
    std::vector<uint8_t> longer = parts;
    longer.insert(longer.begin() + static_cast<long>(sizes + 9 + length - 70000), 70000, 0xAA);
    for (int i = 0; i < 3; ++i) longer[sizes + static_cast<size_t>(i)] = static_cast<uint8_t>(length >> 8 * i);
    longer = with_size(longer);
    CHECK(image_decode(longer.data(), longer.size(), nullptr, &image, &error) && image.pixels == pixels, "webp: a part of more than 65536 bytes: %s", error.c_str());

    // alpha
    rejects("alpha compressed in another way", with(alpha, opacity, 2), "bad webp alpha");
    rejects("alpha prepared in another way", with(alpha, opacity, 2 << 4), "bad webp alpha");
    rejects("alpha with the reserved bits", with(alpha, opacity, 1 << 6), "bad webp alpha");
    std::vector<uint8_t> b = alpha; // a chunk that says it is shorter, what follows it isn't one then
    b[opacity - 4] = static_cast<uint8_t>(b[opacity - 4] - 2);
    b.erase(b.begin() + static_cast<long>(opacity) + 1, b.begin() + static_cast<long>(opacity) + 3);
    rejects("too little alpha", b, "webp image is cut off");

    // lossless ones, bit by bit after the header
    rejects("another signature", with(lossless, exact, 0x2E), "bad webp frame header");
    rejects("version 1", with(lossless, exact + 4, lossless[exact + 4] | 1 << 5), "bad webp frame header");
    rejects("16384 x 16384", with(with(with(with(lossless, exact + 1, 0xFF), exact + 2, 0xFF), exact + 3, 0xFF), exact + 4, 0x1F), "webp image is too big");
    struct field_t {
        uint32_t value;
        int bits;
    };
    const auto built = [](const uint32_t width, const uint32_t height, const std::vector<field_t> &fields) {
        std::vector<uint8_t> bytes = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', 'L', 0, 0, 0, 0, 0x2F};
        uint64_t bits = 0;
        int count = 0;
        const auto put = [&](const field_t &field) {
            bits |= uint64_t{field.value} << count;
            for (count += field.bits; count >= 8; count -= 8, bits >>= 8) bytes.push_back(static_cast<uint8_t>(bits));
        };
        put({width - 1, 14});
        put({height - 1, 14});
        put({0, 4}); // no alpha, version 0
        for (const field_t &field : fields) put(field);
        put({0, 7});
        bytes[16] = static_cast<uint8_t>(bytes.size() - 20);
        return bytes;
    };
    // a code with one symbol: the short way, one symbol, 8 bits for it
    const auto one = [](const uint32_t symbol) { return std::vector<field_t>{{1, 1}, {0, 1}, {1, 1}, {symbol, 8}}; };
    const auto joined = [](const std::vector<std::vector<field_t>> &parts) {
        std::vector<field_t> all;
        for (const std::vector<field_t> &part : parts) all.insert(all.end(), part.begin(), part.end());
        return all;
    };
    const std::vector<field_t> start = {{0, 1}, {0, 1}, {0, 1}}; // no transforms, no cache, one group of codes
    const std::vector<uint8_t> one_color = built(2, 1, joined({start, one(30), one(200), one(90), one(255), one(0)}));
    CHECK(image_decode(one_color.data(), one_color.size(), nullptr, &image, &error) && image.pixels == std::vector<uint32_t>(2, 0xFFC81E5Au),
          "webp: a picture of one color without any bits for the pixels: %s", error.c_str());
    rejects("the same transform twice", built(2, 1, {{1, 1}, {2, 2}, {1, 1}, {2, 2}}), "webp image has the same transform twice");
    rejects("a cache of no bits", built(2, 1, {{0, 1}, {1, 1}, {0, 4}}), "bad webp color cache");
    rejects("a cache of 12 bits", built(2, 1, {{0, 1}, {1, 1}, {12, 4}}), "bad webp color cache");
    // the long way: 4 lengths of 3 bits for the lengths 17, 18, 0 and 1. the first makes 3 to 10 zeros
    rejects("a code without symbols", built(2, 1, joined({start, {{0, 1}, {0, 4}, {0, 3}, {0, 3}, {0, 3}, {0, 3}}})), "bad webp huffman code");
    rejects("a code that isn't full", built(2, 1, joined({start, {{0, 1}, {0, 4}, {0, 3}, {2, 3}, {1, 3}, {0, 3}}})), "bad webp huffman code");
    rejects("a code that is too full", built(2, 1, joined({start, {{0, 1}, {0, 4}, {1, 3}, {1, 3}, {1, 3}, {0, 3}}})), "bad webp huffman code");
    // every length is 18, up to 138 zeros: three times that is more than there are greens, 280
    const std::vector<field_t> zeros = {{0, 1}, {0, 4}, {0, 3}, {1, 3}, {0, 3}, {0, 3}, {0, 1}, {127, 7}, {127, 7}, {127, 7}};
    rejects("more lengths than symbols", built(2, 1, joined({start, zeros})), "bad webp huffman code");
    // lengths 1 and 18 have one bit: two greens and then too many zeros
    const std::vector<field_t> full = {{0, 1}, {0, 4}, {0, 3}, {1, 3}, {0, 3}, {1, 3}, {0, 1}, {0, 2}, {1, 1}, {127, 7}, {1, 1}, {127, 7}, {1, 1}, {127, 7}};
    rejects("more lengths than symbols after a full code", built(2, 1, joined({start, full, one(200), one(90), one(255), one(0)})), "bad webp huffman code");
    // 2 + 1022 lengths
    rejects("a number of lengths past the end", built(2, 1, joined({start, {{0, 1}, {0, 4}, {0, 3}, {1, 3}, {0, 3}, {0, 3}, {1, 1}, {4, 3}, {1022, 10}}})), "bad webp huffman code");
    rejects("a distance that isn't one", built(2, 1, joined({start, one(30), one(200), one(90), one(255), one(40)})), "bad webp huffman code");
    // the only green is the 257th, a copy of one pixel, and there is nothing before the first: 138 + 118 zeros, a one and 23 zeros
    const std::vector<field_t> copies = {{0, 1}, {0, 4}, {0, 3}, {1, 3}, {0, 3}, {1, 3}, {0, 1}, {1, 1}, {127, 7}, {1, 1}, {107, 7}, {0, 1}, {1, 1}, {12, 7}};
    rejects("a copy of nothing", built(2, 1, joined({start, copies, one(0), one(0), one(255), one(0)})), "bad webp distance");
    rejects("no pixels", built(40, 40, joined({start, {{1, 1}, {1, 1}, {1, 1}, {30, 8}, {31, 8}}, one(200), one(90), one(255), one(0)})), "webp image is cut off");
    rejects("no codes", built(40, 40, start), "webp image is cut off");
}

/**
 * @brief zlib wrapper details that well formed fixtures never hit
 */
static void test_zlib_edge_cases() {
    const uint8_t wikipedia[] = {'W', 'i', 'k', 'i', 'p', 'e', 'd', 'i', 'a'};
    CHECK(adler32(wikipedia, sizeof(wikipedia)) == 0x11E60398u, "zlib: adler32 of \"Wikipedia\" is %08x", adler32(wikipedia, sizeof(wikipedia)));

    // a zlib stream with one stored block, built by hand
    const uint8_t payload[] = {1, 2, 3, 250, 251, 0, 7};
    std::vector<uint8_t> stream = {0x78, 0x01, 0x01, sizeof(payload), 0x00, static_cast<uint8_t>(~sizeof(payload)), 0xFF};
    stream.insert(stream.end(), payload, payload + sizeof(payload));
    const uint32_t sum = adler32(payload, sizeof(payload));
    for (int shift = 24; shift >= 0; shift -= 8) stream.push_back(static_cast<uint8_t>(sum >> shift));

    uint8_t out[16];
    size_t written = 0;
    std::string error;
    CHECK(zlib_decompress(stream.data(), stream.size(), out, sizeof(out), &written, &error) && written == sizeof(payload) &&
          std::memcmp(out, payload, sizeof(payload)) == 0, "zlib: stored block: %s", error.c_str());

    CHECK(!zlib_decompress(stream.data(), stream.size(), out, sizeof(payload) - 1, &written, &error),
          "zlib: output bigger than the buffer has to fail");

    std::vector<uint8_t> wrong_sum = stream;
    wrong_sum.back() ^= 1;
    CHECK(!zlib_decompress(wrong_sum.data(), wrong_sum.size(), out, sizeof(out), &written, &error), "zlib: a wrong adler32 has to fail");

    std::vector<uint8_t> no_sum(stream.begin(), stream.end() - 4);
    CHECK(zlib_decompress(no_sum.data(), no_sum.size(), out, sizeof(out), &written, &error) && written == sizeof(payload),
          "zlib: a missing adler32 is accepted: %s", error.c_str());

    std::vector<uint8_t> bad_nlen = stream;
    bad_nlen[5] ^= 0x10;
    CHECK(!zlib_decompress(bad_nlen.data(), bad_nlen.size(), out, sizeof(out), &written, &error), "zlib: LEN and NLEN have to match");

    // a fixed huffman block whose first code is a back reference, nothing to copy from yet
    // bits: final 1, type 01, then length code 257 (0000001) and distance code 0 (00000)
    const uint8_t far_back[] = {0x78, 0x01, 0x03, 0x02, 0x00, 0x00};
    CHECK(!zlib_decompress(far_back, sizeof(far_back), out, sizeof(out), &written, &error), "zlib: a distance before the start has to fail");
}


/**
 * @brief zlib_compress output comes back exactly through zlib_decompress, for data that takes every path of the
 *        compressor: nothing to match, long runs, matches at the far end of the window, stored block limits, blocks
 *        of different kinds after each other
 */
static void test_deflate() {
    const uint8_t check[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    CHECK(crc32(check, sizeof(check)) == 0xCBF43926u, "crc32 of \"123456789\" is %08x", crc32(check, sizeof(check)));
    CHECK(crc32(check + 4, 5, crc32(check, 4)) == 0xCBF43926u, "crc32 doesn't go on from an earlier crc");
    CHECK(crc32(nullptr, 0) == 0, "crc32 of nothing is %08x", crc32(nullptr, 0));

    // the same bytes zlib itself makes of nothing: a fixed code block with only its end in it
    const std::vector<uint8_t> nothing = zlib_compress(nullptr, 0);
    CHECK(nothing == std::vector<uint8_t>({0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01}), "deflate: nothing compresses to %zu bytes",
          nothing.size());

    std::mt19937 rng(1234);
    const auto random_bytes = [&rng](const size_t n) {
        std::vector<uint8_t> v(n);
        for (uint8_t &b : v) b = static_cast<uint8_t>(rng());
        return v;
    };
    struct input_t {
        std::string name;
        std::vector<uint8_t> data;
        size_t at_most; // compressed bytes
    };
    std::vector<input_t> inputs;
    inputs.push_back({"one byte", {42}, 9});
    inputs.push_back({"zeros", std::vector<uint8_t>(200000, 0), 300});
    // next to nothing to find: stored blocks, which hold up to 65535 bytes and cost 5 bytes more; a few short matches
    // that random data has make it two now and then
    for (const size_t n : {65535, 65536, 65537, 150000}) {
        inputs.push_back({"random " + std::to_string(n), random_bytes(n), n + 10 * (n / 65535 + 1) + 6});
    }
    // repeats, up to the farthest distance there is (32768) and past it, where nothing matches any more
    for (const size_t period : {1, 2, 3, 258, 259, 32767, 32768, 32769, 40000}) {
        const std::vector<uint8_t> pattern = random_bytes(period);
        std::vector<uint8_t> v(100000);
        for (size_t i = 0; i < v.size(); ++i) v[i] = pattern[i % period];
        const size_t at_most = period <= 32768 ? period + period / 50 + 1500 : v.size() + 50;
        inputs.push_back({"period " + std::to_string(period), v, at_most});
    }
    // a fibonacci word: long matches everywhere and hash chains full of near misses
    std::string a = "a";
    std::string b = "ab";
    while (b.size() < 200000) {
        std::string c = b + a;
        a = std::move(b);
        b = std::move(c);
    }
    inputs.push_back({"fibonacci", std::vector<uint8_t>(b.begin(), b.end()), b.size() / 2});
    // random parts, runs and copies in turn: blocks of every kind after each other
    std::vector<uint8_t> mixed;
    for (int part = 0; part < 12; ++part) {
        const std::vector<uint8_t> chunk = random_bytes(5000 + rng() % 20000);
        mixed.insert(mixed.end(), chunk.begin(), chunk.end());
        if (part % 3 == 0) mixed.insert(mixed.end(), 30000, static_cast<uint8_t>(part));
        if (part % 3 == 1) mixed.insert(mixed.end(), chunk.begin(), chunk.end());
    }
    inputs.push_back({"mixed", mixed, mixed.size()});
    // words from a small vocabulary, like text
    const char *words[] = {"the ", "rasterizer ", "draws ", "triangles ", "into ", "tiles ", "and ", "a ", "frame ", "buffer\n"};
    std::string text;
    while (text.size() < 100000) text += words[rng() % 10];
    inputs.push_back({"text", std::vector<uint8_t>(text.begin(), text.end()), text.size() / 3});

    for (const input_t &input : inputs) {
        const std::vector<uint8_t> z = zlib_compress(input.data.data(), input.data.size());
        std::vector<uint8_t> back(input.data.size() + 1);
        size_t written = 0;
        std::string error;
        const bool header = z.size() >= 6 && z[0] == 0x78 && (z[0] * 256 + z[1]) % 31 == 0;
        const bool decompressed = header && zlib_decompress(z.data(), z.size(), back.data(), back.size(), &written, &error);
        CHECK(decompressed && written == input.data.size() && std::equal(input.data.begin(), input.data.end(), back.begin()),
              "deflate: %s doesn't come back: %s", input.name.c_str(), error.c_str());
        CHECK(z.size() <= input.at_most, "deflate: %s compresses to %zu bytes, expected at most %zu", input.name.c_str(), z.size(),
              input.at_most);
    }
}

/**
 * @brief the filter types of an encoded 8 bit RGB or RGBA png, after checking that its chunks are well formed
 * @return false if they aren't, the reason is in why
 */
static bool png_filters(const std::vector<uint8_t> &png, const uint32_t width, const uint32_t height, const image_alpha_t alpha,
                        std::vector<uint8_t> *filters, std::string *why) {
    const auto u32 = [&png](const size_t at) {
        return static_cast<uint32_t>(png[at]) << 24 | static_cast<uint32_t>(png[at + 1]) << 16 | static_cast<uint32_t>(png[at + 2]) << 8 | png[at + 3];
    };
    const uint8_t signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (png.size() < 8 || std::memcmp(png.data(), signature, 8) != 0) return *why = "no png signature", false;
    std::vector<uint8_t> idat;
    std::vector<std::string> types;
    size_t at = 8;
    while (at + 12 <= png.size()) {
        const uint32_t length = u32(at);
        if (length > png.size() - at - 12) return *why = "a chunk runs past the end", false;
        types.emplace_back(reinterpret_cast<const char *>(png.data() + at + 4), 4);
        if (crc32(png.data() + at + 4, length + 4) != u32(at + 8 + length)) return *why = types.back() + " has a wrong crc", false;
        if (types.back() == "IHDR") {
            // 8 bits, RGB or RGBA, deflate, the five filters, not interlaced
            const uint8_t expected[5] = {8, static_cast<uint8_t>(alpha == IMAGE_WITH_ALPHA ? 6 : 2), 0, 0, 0};
            if (length != 13 || u32(at + 8) != width || u32(at + 12) != height || std::memcmp(png.data() + at + 16, expected, 5) != 0) {
                return *why = "unexpected IHDR", false;
            }
        }
        if (types.back() == "IDAT") idat.insert(idat.end(), png.begin() + static_cast<long>(at + 8), png.begin() + static_cast<long>(at + 8 + length));
        at += 12 + length;
    }
    if (at != png.size()) return *why = "bytes after the last chunk", false;
    if (types.size() < 3 || types.front() != "IHDR" || types.back() != "IEND") return *why = "not IHDR first and IEND last", false;
    const size_t row = 1 + size_t{alpha == IMAGE_WITH_ALPHA ? 4u : 3u} * width;
    std::vector<uint8_t> rows(row * height);
    size_t written = 0;
    if (!zlib_decompress(idat.data(), idat.size(), rows.data(), rows.size(), &written, why) || written != rows.size()) {
        return *why = "IDAT doesn't decompress to the rows: " + *why, false;
    }
    for (uint32_t y = 0; y < height; ++y) filters->push_back(rows[y * row]);
    return true;
}

/**
 * @brief png_encode output decodes to the same pixels, without alpha to opaque ones, has well formed chunks, and between the
 *        images each of the five filters gets picked
 */
static void test_png_encode() {
    std::mt19937 rng(99);
    struct sample_t {
        std::string name;
        uint32_t width;
        uint32_t height;
        std::vector<uint32_t> pixels;
    };
    std::vector<sample_t> samples;
    // the same function of x and y for red, green, blue and alpha, each with its own offset
    const auto add = [&samples](const std::string &name, const uint32_t w, const uint32_t h, const auto &value) {
        sample_t s{name, w, h, std::vector<uint32_t>(size_t{w} * h)};
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                uint32_t pixel = 0;
                for (uint32_t channel = 0; channel < 3; ++channel) pixel = pixel << 8 | (value(x, y, channel) & 0xFF);
                s.pixels[size_t{y} * w + x] = pixel | value(x, y, 3) << 24;
            }
        }
        samples.push_back(std::move(s));
    };
    add("black", 40, 20, [](uint32_t, uint32_t, uint32_t) { return 0u; });                       // none
    add("ramps", 64, 32, [](uint32_t x, uint32_t y, uint32_t c) { return y * 101 + c * 50 + x * 7; }); // sub
    std::vector<uint32_t> column(64);
    for (uint32_t &v : column) v = static_cast<uint32_t>(rng());
    add("columns", 64, 32, [&column](uint32_t x, uint32_t, uint32_t c) { return column[x] >> (8 * c); }); // up
    // every value the average of its left and upper neighbour, random along the top and left edge
    std::vector<uint32_t> averaged(48 * 48 * 4);
    for (uint32_t y = 0; y < 48; ++y) {
        for (uint32_t x = 0; x < 48; ++x) {
            for (uint32_t c = 0; c < 4; ++c) {
                uint32_t &v = averaged[(y * 48 + x) * 4 + c];
                v = x == 0 || y == 0 ? rng() & 0xFF : (averaged[(y * 48 + x - 1) * 4 + c] + averaged[((y - 1) * 48 + x) * 4 + c]) >> 1;
            }
        }
    }
    add("averages", 48, 48, [&averaged](uint32_t x, uint32_t y, uint32_t c) { return averaged[(y * 48 + x) * 4 + c]; }); // average
    std::vector<uint32_t> row_offset(40);
    std::vector<uint32_t> column_offset(40);
    for (uint32_t &v : row_offset) v = rng() & 0x7F7F7F7F;
    for (uint32_t &v : column_offset) v = rng() & 0x7F7F7F7F;
    add("planes", 40, 40, [&](uint32_t x, uint32_t y, uint32_t c) { return (row_offset[y] >> (8 * c)) + (column_offset[x] >> (8 * c)); }); // paeth
    add("noise", 33, 17, [&rng](uint32_t, uint32_t, uint32_t) { return static_cast<uint32_t>(rng()); });
    add("one pixel", 1, 1, [](uint32_t, uint32_t, uint32_t c) { return 60 * c + 1; });
    add("one column", 1, 300, [](uint32_t, uint32_t y, uint32_t c) { return y * (c + 1); });
    add("one row", 500, 1, [](uint32_t x, uint32_t, uint32_t c) { return x ^ (c << 6); });
    add("big gradient", 700, 300, [](uint32_t x, uint32_t y, uint32_t c) { return c == 0 ? x * 255 / 699 : (c == 1 ? y * 255 / 299 : (x + y) / 4); });

    for (const image_alpha_t alpha : {IMAGE_WITHOUT_ALPHA, IMAGE_WITH_ALPHA}) {
        const char *kind = alpha == IMAGE_WITH_ALPHA ? "rgba" : "rgb";
        const uint32_t opaque = alpha == IMAGE_WITH_ALPHA ? 0u : 0xFF000000u;
        bool used[5] = {};
        for (const sample_t &s : samples) {
            std::vector<uint8_t> png;
            std::string error;
            const bool encoded = png_encode(s.pixels.data(), s.width, s.height, &png, &error, alpha);
            CHECK(encoded, "png encode: %s %s: %s", kind, s.name.c_str(), error.c_str());
            if (!encoded) continue;

            std::vector<uint8_t> filters;
            CHECK(png_filters(png, s.width, s.height, alpha, &filters, &error), "png encode: %s %s: %s", kind, s.name.c_str(), error.c_str());
            for (const uint8_t f : filters) {
                CHECK(f < 5, "png encode: %s %s: filter type %d", kind, s.name.c_str(), f);
                if (f < 5) used[f] = true;
            }

            image_t image;
            const bool decoded = png_decode(png.data(), png.size(), &image, &error);
            CHECK(decoded && image.width == s.width && image.height == s.height, "png encode: %s %s doesn't decode: %s", kind, s.name.c_str(), error.c_str());
            if (!decoded) continue;
            size_t wrong = 0;
            for (size_t i = 0; i < s.pixels.size(); ++i) wrong += image.pixels[i] != (s.pixels[i] | opaque);
            CHECK(wrong == 0, "png encode: %s %s: %zu pixels came back different", kind, s.name.c_str(), wrong);
        }
        CHECK(used[0] && used[1] && used[2] && used[3] && used[4], "png encode: %s filters used: none %d sub %d up %d average %d paeth %d", kind, used[0], used[1], used[2],
              used[3], used[4]);
    }

    std::vector<uint8_t> png;
    std::string error;
    const uint32_t pixel = 0;
    CHECK(!png_encode(nullptr, 4, 4, &png, &error) && !error.empty(), "png encode: no pixels has to fail");
    CHECK(!png_encode(&pixel, 0, 1, &png, &error) && !png_encode(&pixel, 1, 0, &png, &error), "png encode: an empty image has to fail");
    CHECK(!png_encode(&pixel, 1, IMAGE_MAX_SIDE + 1, &png, &error), "png encode: a side over %u has to fail", IMAGE_MAX_SIDE);

    // through a file and image_load
    char directory[] = "/tmp/openrast_png_XXXXXX";
    CHECK(mkdtemp(directory) != nullptr, "png write: no temporary directory");
    const std::string path = std::string(directory) + "/frame.png";
    const sample_t &planes = samples[4];
    CHECK(png_write(path.c_str(), planes.pixels.data(), planes.width, planes.height, &error), "png write: %s", error.c_str());
    image_t loaded;
    CHECK(image_load(path.c_str(), &loaded, &error) && loaded.width == planes.width && loaded.pixels.size() == planes.pixels.size() &&
              loaded.pixels[77] == (planes.pixels[77] | 0xFF000000u),
          "png write: the file doesn't load back: %s", error.c_str());
    CHECK(png_write(path.c_str(), planes.pixels.data(), planes.width, planes.height, &error, IMAGE_WITH_ALPHA) && image_load(path.c_str(), &loaded, &error) && loaded.pixels == planes.pixels,
          "png write: the file with alpha doesn't load back: %s", error.c_str());
    unlink(path.c_str());
    rmdir(directory);
    error.clear();
    CHECK(!png_write((std::string(directory) + "/gone/frame.png").c_str(), planes.pixels.data(), planes.width, planes.height, &error) &&
              error.find("could not create") != std::string::npos,
          "png write: a missing directory has to fail with a reason, got \"%s\"", error.c_str());
}

/**
 * @brief the frames of an animated png are the ones that went into it, no matter how many and on how many threads, and only what
 *        changed is in the file
 */
static void test_png_animation() {
    constexpr uint32_t WIDE = 53, HIGH = 37;
    char directory[] = "/tmp/openrast_animation_XXXXXX";
    CHECK(mkdtemp(directory) != nullptr, "png animation: no temporary directory");
    const std::string path = std::string(directory) + "/frames.png";
    std::mt19937 rng(7);

    // every frame changes a part of the one before: anything, one pixel in a corner, nothing, only A, everything
    struct part_t {
        uint32_t x, y, width, height;
    };
    std::vector<part_t> changed = {{0, 0, WIDE, HIGH}};
    std::vector<std::vector<uint32_t>> frames(1, std::vector<uint32_t>(size_t{WIDE} * HIGH));
    for (uint32_t &p : frames[0]) p = static_cast<uint32_t>(rng());
    const auto change = [&](const part_t part, const uint32_t bits) {
        frames.push_back(frames.back());
        for (uint32_t y = part.y; y < part.y + part.height; ++y) {
            for (uint32_t x = part.x; x < part.x + part.width; ++x) frames.back()[size_t{y} * WIDE + x] ^= bits;
        }
        changed.push_back(part);
    };
    change({5, 9, 20, 11}, 0x00010000u);
    change({0, 0, 1, 1}, 0x00000001u);
    change({WIDE - 1, 0, 1, 1}, 0x00000100u);
    change({0, HIGH - 1, 1, 1}, 0x00000080u);
    change({WIDE - 1, HIGH - 1, 1, 1}, 0x00800000u);
    const size_t same = frames.size();
    frames.push_back(frames.back());
    changed.push_back({0, 0, 1, 1}); // a frame can't be empty
    const size_t only_alpha = frames.size();
    change({30, 2, 3, 30}, 0x80000000u);
    change({0, 0, WIDE, HIGH}, 0x00FFFFFFu);
    // two pixels far apart are in the same part
    change({3, 30, 1, 1}, 0x00000001u);
    frames.back()[size_t{4} * WIDE + 50] ^= 1;
    changed.back() = {3, 4, 48, 27};
    change({3, 4, 1, 1}, 0x00000001u);
    frames.back()[size_t{30} * WIDE + 50] ^= 1;
    changed.back() = {3, 4, 48, 27};

    for (const image_alpha_t alpha : {IMAGE_WITHOUT_ALPHA, IMAGE_WITH_ALPHA}) {
        const char *kind = alpha == IMAGE_WITH_ALPHA ? "rgba" : "rgb";
        const uint32_t opaque = alpha == IMAGE_WITH_ALPHA ? 0u : 0xFF000000u;
        // it writes some frames together, so any number of them can be left at the end
        for (size_t count = 1; count <= frames.size(); ++count) {
            std::string error;
            png_animation_t png;
            bool ok = png.open(path.c_str(), WIDE, HIGH, 24, &error, alpha);
            for (size_t i = 0; i < count && ok; ++i) {
                std::vector<uint32_t> pixels = frames[i];
                ok = png.add(pixels.data(), &error);
                std::fill(pixels.begin(), pixels.end(), 0x12345678u); // it doesn't need them anymore
            }
            ok = ok && png.close(&error);
            const std::vector<uint8_t> bytes = bytes_of(path);
            animated_png_t got;
            CHECK(ok && png.size() == bytes.size() && animated_png_read(bytes, &got, &error), "png animation: %zu %s frames, %zu bytes: %s", count, kind, bytes.size(), error.c_str());
            CHECK(got.width == WIDE && got.height == HIGH && got.plays == 0 && got.frames_per_second == 24 && got.frames.size() == count,
                  "png animation: %u x %u, %zu frames, %u per second, played %u times", got.width, got.height, got.frames.size(), got.frames_per_second, got.plays);
            for (size_t i = 0; i < got.frames.size(); ++i) {
                const shown_frame_t &frame = got.frames[i];
                size_t wrong = 0;
                for (size_t p = 0; p < frame.pixels.size(); ++p) wrong += frame.pixels[p] != (frames[i][p] | opaque);
                CHECK(wrong == 0, "png animation: %zu pixels of %s frame %zu of %zu are different", wrong, kind, i, count);
                const part_t part = i == same || (i == only_alpha && alpha == IMAGE_WITHOUT_ALPHA) ? part_t{0, 0, 1, 1} : changed[i];
                CHECK(frame.x == part.x && frame.y == part.y && frame.width == part.width && frame.height == part.height,
                      "png animation: %s frame %zu has %u x %u pixels at %u %u in the file", kind, i, frame.width, frame.height, frame.x, frame.y);
            }
            // programs that don't know about animations show the first one
            image_t first;
            CHECK(png_decode(bytes.data(), bytes.size(), &first, &error) && !got.frames.empty() && first.pixels == got.frames[0].pixels, "png animation: the first frame isn't the picture: %s",
                  error.c_str());
        }
    }

    // the data of big frames is in several chunks, and the same object can write another file. one that is there gets replaced
    std::string error;
    std::vector<uint32_t> big[2];
    png_animation_t png;
    CHECK(png.open(path.c_str(), 1100, 400, 60, &error), "png animation: %s", error.c_str());
    for (std::vector<uint32_t> &pixels : big) {
        for (int i = 0; i < 1100 * 400; ++i) pixels.push_back(static_cast<uint32_t>(rng()) | 0xFF000000u);
        CHECK(png.add(pixels.data(), &error), "png animation: %s", error.c_str());
    }
    CHECK(png.close(&error), "png animation: %s", error.c_str());
    animated_png_t got;
    CHECK(animated_png_read(bytes_of(path), &got, &error) && got.frames.size() == 2 && got.frames[0].pixels == big[0] && got.frames[1].pixels == big[1] && got.frames[0].chunks == 2 &&
              got.frames[1].chunks == 2,
          "png animation: big frames, %zu of them, with %u chunks: %s", got.frames.size(), got.frames.empty() ? 0 : got.frames[0].chunks, error.c_str());
    CHECK(png.open(path.c_str(), 2, 1, 65535, &error) && png.add(big[0].data(), &error) && png.close(&error) && animated_png_read(bytes_of(path), &got, &error) && got.frames.size() == 1 &&
              got.frames_per_second == 65535 && png.size() == bytes_of(path).size(),
          "png animation: a second file: %s", error.c_str());

    // what can't work says why
    const auto fails = [&error](const bool ok, const char *reason) { return !ok && error.find(reason) != std::string::npos; };
    const uint32_t *pixels = big[0].data();
    CHECK(fails(png.add(pixels, &error), "is open") && fails(png.close(&error), "is open"), "png animation: a closed one: %s", error.c_str());
    CHECK(fails(png.open(nullptr, 2, 2, 25, &error), "file name"), "png animation: no file: %s", error.c_str());
    CHECK(fails(png.open(path.c_str(), 0, 2, 25, &error), "width") && fails(png.open(path.c_str(), 2, IMAGE_MAX_SIDE + 1, 25, &error), "width"), "png animation: a wrong size: %s", error.c_str());
    CHECK(fails(png.open(path.c_str(), 2, 2, 0, &error), "per second") && fails(png.open(path.c_str(), 2, 2, 65536, &error), "per second"), "png animation: a wrong speed: %s", error.c_str());
    CHECK(fails(png.open((std::string(directory) + "/gone/frames.png").c_str(), 2, 2, 25, &error), "could not create"), "png animation: a missing directory: %s", error.c_str());
    CHECK(png.open(path.c_str(), 2, 2, 25, &error) && fails(png.open(path.c_str(), 2, 2, 25, &error), "isn't closed"), "png animation: two at once: %s", error.c_str());
    CHECK(fails(png.close(&error), "needs a frame") && fails(png.add(nullptr, &error), "no pixels"), "png animation: no frames: %s", error.c_str());
    CHECK(png.add(pixels, &error) && png.close(&error), "png animation: a frame after that: %s", error.c_str());
    // a disk that is full is noticed as soon as something has to be written, and then nothing goes on. the next file is a new one
    if (png.open("/dev/full", 200, 200, 25, &error)) {
        bool ok = true;
        for (unsigned i = 0; i < 2 * thread_pool_t::physical_cores() && ok; ++i) ok = png.add(big[i % 2].data(), &error);
        CHECK(fails(ok, "could not write /dev/full"), "png animation: a full disk: %s", error.c_str());
        CHECK(!png.add(pixels, &error) && !png.close(&error), "png animation: goes on after an error");
        CHECK(png.open(path.c_str(), 200, 200, 25, &error) && png.add(big[1].data(), &error) && png.close(&error) && animated_png_read(bytes_of(path), &got, &error) && got.frames.size() == 1 &&
                  std::equal(got.frames[0].pixels.begin(), got.frames[0].pixels.end(), big[1].begin()),
              "png animation: a file after an error, with %zu frames: %s", got.frames.size(), error.c_str());
        // little gets written at the end only
        CHECK(png.open("/dev/full", 2, 2, 25, &error) && png.add(pixels, &error) && fails(png.close(&error), "could not write /dev/full"), "png animation: a full disk at the end: %s", error.c_str());
    }
    unlink(path.c_str());
    rmdir(directory);
}

// ---- pictures with alpha ----

using channels_t = std::array<double, 3>; // from 0 to 255

static uint32_t to_pixel(const channels_t &c) {
    uint32_t pixel = 0xFF;
    for (const double v : c) pixel = pixel << 8 | static_cast<uint32_t>(std::lround(std::clamp(v, 0.0, 255.0)));
    return pixel;
}

/**
 * @brief what a page looks like with a pixel on it, like browsers and everything else show it
 */
static uint32_t on_page(const uint32_t pixel, const channels_t &page) {
    const double alpha = (pixel >> 24) / 255.0;
    channels_t c;
    for (int i = 0; i < 3; ++i) c[i] = (pixel >> (16 - 8 * i) & 0xFF) * alpha + page[i] * (1.0 - alpha);
    return to_pixel(c);
}

/**
 * @brief things cover some part of a pixel in front of a page: the picture with alpha has to look like that on every page, and on
 *        a white one with shadows on it
 */
static void test_alpha_of_edges() {
    std::mt19937 rng(100);
    const auto number = [&rng](const double high) { return static_cast<double>(rng()) / 4294967295.0 * high; };
    const auto any_color = [&] {
        const double r = number(255.0), g = number(255.0), b = number(255.0);
        return channels_t{std::round(r), std::round(g), std::round(b)};
    };
    const auto mixed = [](const channels_t &color, const double share, const channels_t &page) {
        return channels_t{color[0] * share + page[0] * (1.0 - share), color[1] * share + page[1] * (1.0 - share), color[2] * share + page[2] * (1.0 - share)};
    };
    constexpr channels_t DARK = {0.0, 0.0, 0.0}, LIGHT = {255.0, 255.0, 255.0};
    int worst = 0, worst_gray = 0, worst_white = 0, not_solid = 0, not_empty = 0;
    double brighter = 0.0;
    for (int i = 0; i < 20000; ++i) {
        const channels_t color = any_color(), page = any_color(), ground = any_color();
        const double share = i % 4 == 0 ? static_cast<double>(i / 4 % 5) / 4.0 : number(1.0);
        const uint32_t black = to_pixel(mixed(color, share, DARK)), white = to_pixel(mixed(color, share, LIGHT));
        alpha_pictures_t pictures;
        pictures.on_black = &black;
        pictures.on_white = &white;
        uint32_t got = 1;
        picture_with_alpha(pictures, 1, &got);
        const uint32_t shown = on_page(got, page), expected = to_pixel(mixed(color, share, page));
        worst = std::max(worst, channel_difference(shown, expected));
        for (const int shift : {0, 8, 16}) brighter += (static_cast<int>(shown >> shift & 0xFF) - static_cast<int>(expected >> shift & 0xFF)) / 60000.0;
        not_solid += share == 1.0 && got != to_pixel(color);
        not_empty += share == 0.0 && got != 0;

        // a gray shadow on the page behind it
        const double left = std::round(number(255.0));
        const uint32_t shadow = to_pixel({left, left, left});
        pictures.shadows = &shadow;
        picture_with_alpha(pictures, 1, &got);
        const channels_t darker = {page[0] * left / 255.0, page[1] * left / 255.0, page[2] * left / 255.0};
        worst_gray = std::max(worst_gray, channel_difference(on_page(got, page), to_pixel(mixed(color, share, darker))));
        // and one of any color on a white page
        const uint32_t colored = to_pixel(ground);
        pictures.shadows = &colored;
        picture_with_alpha(pictures, 1, &got);
        worst_white = std::max(worst_white, channel_difference(on_page(got, LIGHT), to_pixel(mixed(color, share, ground))));
        not_solid += share == 1.0 && got != to_pixel(color);
    }
    CHECK(worst <= 2 && worst_gray <= 2 && worst_white <= 2, "alpha: on pages up to %d of 255 off, with gray shadows %d, with others on white %d", worst, worst_gray, worst_white);
    CHECK(std::abs(brighter) < 0.02, "alpha: %.3f brighter than they should be on average", brighter);
    CHECK(not_solid == 0 && not_empty == 0, "alpha: %d solid pixels and %d empty ones aren't", not_solid, not_empty);
}

/**
 * @brief a glow looks right on a black page, and hides as much of others as it is bright. light that shines through something in other
 *        colors is between what it has to be in front of black and white, and garbage gives some picture
 */
static void test_alpha_of_light() {
    std::mt19937 rng(101);
    const auto channels = [](const uint32_t p) { return std::array<int, 3>{static_cast<int>(p >> 16 & 0xFF), static_cast<int>(p >> 8 & 0xFF), static_cast<int>(p & 0xFF)}; };
    int worst = 0, wrong_alpha = 0, solid = 0, lopsided = 0, apart = 0;
    for (int i = 0; i < 20000; ++i) {
        const uint32_t black = 0xFF000000u | static_cast<uint32_t>(rng() & rng());
        uint32_t white = 0xFF, glowing = 0xFF;
        for (const int c : channels(black)) {
            white = white << 8 | static_cast<uint32_t>(c + static_cast<int>(rng() % static_cast<uint32_t>(256 - c)));
            glowing = glowing << 8 | static_cast<uint32_t>(c + static_cast<int>(rng() % static_cast<uint32_t>(256 - c)));
        }
        alpha_pictures_t pictures;
        pictures.on_black = &black;
        pictures.on_white = &white;
        uint32_t without = 0, with = 0;
        picture_with_alpha(pictures, 1, &without);
        pictures.glowing = &glowing;
        picture_with_alpha(pictures, 1, &with);
        double through = 0.0, glow = 0.0, brightest = 0.0;
        for (int c = 0; c < 3; ++c) through += (channels(white)[c] - channels(black)[c]) / 3.0;
        wrong_alpha += std::abs(255.0 - through - (without >> 24)) > 0.51;
        for (int c = 0; c < 3; ++c) {
            glow = std::max(glow, static_cast<double>(channels(glowing)[c] - channels(black)[c]));
            brightest = std::max(brightest, static_cast<double>(channels(on_page(without, {0.0, 0.0, 0.0}))[c] + channels(glowing)[c] - channels(black)[c]));
        }
        wrong_alpha += std::abs(std::min(std::max(255.0 - through * (1.0 - glow / 255.0), brightest), 255.0) - (with >> 24)) > 1.01;
        // the glow comes on top of how it looks on black without it
        const auto before = channels(on_page(without, {0.0, 0.0, 0.0})), after = channels(on_page(with, {0.0, 0.0, 0.0})), from = channels(black), to = channels(glowing);
        for (int c = 0; c < 3; ++c) worst = std::max(worst, std::abs(after[c] - std::min(before[c] + to[c] - from[c], 255)));
        // without it the errors in front of black and white are equally big, in opposite directions. a color can't be brighter than its
        // alpha or darker than black, those that would have to be are left out
        const auto light = channels(on_page(without, {255.0, 255.0, 255.0})), page = channels(white), color = channels(without);
        for (int c = 0; c < 3; ++c) {
            if (color[c] == 0 || color[c] == 255) continue;
            lopsided += std::abs((before[c] - from[c]) + (light[c] - page[c])) > 3;
            ++apart;
        }

        // something solid that glows is just that
        pictures.on_white = &black;
        picture_with_alpha(pictures, 1, &with);
        solid += with != glowing;
        const uint32_t dimmer = 0xFF000000u | (black >> 1 & 0x7F7F7F);
        pictures.glowing = &dimmer;
        picture_with_alpha(pictures, 1, &with);
        solid += with != dimmer;
    }
    CHECK(worst <= 2 && wrong_alpha == 0 && solid == 0, "alpha: a glow is up to %d of 255 off on black, %d pixels hide too much or too little, %d solid ones are wrong", worst, wrong_alpha, solid);
    CHECK(lopsided == 0 && apart > 10000, "alpha: %d of %d channels aren't between what fits black and what fits white", lopsided, apart);

    // nothing gets darker when the page behind it gets brighter, but if it does it is solid. A never counts
    const uint32_t bright = 0xFFC0C0C0u, dark = 0x00404040u, black_page = 0x00000000u, white_page = 0x00FFFFFFu;
    alpha_pictures_t strange;
    uint32_t got = 0;
    strange.on_black = &bright;
    strange.on_white = &dark;
    picture_with_alpha(strange, 1, &got);
    CHECK(got == 0xFF808080u, "alpha: %08x for something that is darker in front of white", got);
    strange.on_black = &black_page;
    strange.on_white = &white_page;
    picture_with_alpha(strange, 1, &got);
    CHECK(got == 0, "alpha: %08x where nothing is", got);

    // it can write over its pictures
    std::vector<uint32_t> noise[4];
    for (std::vector<uint32_t> &n : noise) {
        for (int i = 0; i < 1000; ++i) n.push_back(static_cast<uint32_t>(rng()));
    }
    const alpha_pictures_t all = {noise[0].data(), noise[1].data(), noise[2].data(), noise[3].data()};
    std::vector<uint32_t> expected(1000);
    picture_with_alpha(all, 1000, expected.data());
    for (std::vector<uint32_t> &n : noise) {
        const std::vector<uint32_t> kept = n;
        picture_with_alpha(all, 1000, n.data());
        CHECK(n == expected, "alpha: other pixels when they go into one of the pictures");
        n = kept;
    }
}

void run_image_tests() {
    test_fixtures();
    test_corrupt_files();
    test_jpeg_rejects();
    test_webp_rejects();
    test_zlib_edge_cases();
    test_deflate();
    test_png_encode();
    test_png_animation();
    test_alpha_of_edges();
    test_alpha_of_light();
}
