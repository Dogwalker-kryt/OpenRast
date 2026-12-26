/**
 * @file
 * @brief writes webp files: what is around the pixels, single pictures and animations. see webp_lossy_write.cpp and
 *        webp_lossless_write.cpp for the pixels
 */

#include "image_file.hpp"
#include "webp.hpp"
#include <cmath>
#include <new>

namespace openrast {

namespace {

constexpr uint8_t MOVES = 0x02, HAS_ALPHA = 0x10; // in the first byte of VP8X
constexpr uint32_t MOST_FRAMES_PER_SECOND = 1000; // the time of a frame is a whole number of milliseconds
constexpr uint64_t MOST_BYTES = 0xFFFFFFFE;       // of a file: its size is a number with 32 bits
constexpr size_t FEW_COLORS = 1024;               // with so few of them a picture can be smaller when they stay as they are

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

bool can_be_written(const uint32_t width, const uint32_t height, const float quality, std::string *error) {
    static_assert(WEBP_MAX_SIDE == 16383 && IMAGE_MAX_PIXELS == 67108864, "the messages below name the limits");
    if (width == 0 || height == 0 || width > WEBP_MAX_SIDE || height > WEBP_MAX_SIDE) return fail(error, "webp width and height have to be from 1 to 16383");
    if (uint64_t{width} * height > IMAGE_MAX_PIXELS) return fail(error, "a webp can have at most 67108864 pixels");
    if (!(quality >= 0.0f && quality <= 100.0f)) return fail(error, "webp quality has to be from 0 to 100");
    return true;
}

/**
 * @brief how big the steps are for a quality, from 0 to 127. the same as in libwebp, so a quality means the same as in other programs
 */
int level_of(const float quality) {
    const float share = quality / 100.0f;
    const float linear = share < 0.75f ? share * (2.0f / 3.0f) : 2.0f * share - 1.0f;
    return static_cast<int>(127.0f * (1.0f - std::cbrt(linear)));
}

/**
 * @brief the lowest byte comes first
 */
void put(std::vector<uint8_t> *out, const uint64_t value, const int bytes) {
    for (int i = 0; i < bytes; ++i) out->push_back(static_cast<uint8_t>(value >> 8 * i));
}

/**
 * @brief name, size and data. chunks begin at even places, so there can be a zero after it that isn't part of its size
 */
void put_chunk(std::vector<uint8_t> *out, const char *name, const std::vector<uint8_t> &data) {
    out->insert(out->end(), name, name + 4);
    put(out, data.size(), 4);
    out->insert(out->end(), data.begin(), data.end());
    if (data.size() % 2 != 0) out->push_back(0);
}

/**
 * @brief the beginning of a file
 * @param size of what comes after it
 */
std::vector<uint8_t> begin_webp(const uint64_t size) {
    std::vector<uint8_t> out = {'R', 'I', 'F', 'F'};
    put(&out, size + 4, 4); // from the next byte on
    out.insert(out.end(), {'W', 'E', 'B', 'P'});
    return out;
}

/**
 * @brief a file with more than one VP8 or VP8L chunk says before what there is
 */
void put_features(std::vector<uint8_t> *out, const uint8_t features, const uint32_t width, const uint32_t height) {
    std::vector<uint8_t> data;
    put(&data, features, 4);
    put(&data, width - 1, 3);
    put(&data, height - 1, 3);
    put_chunk(out, "VP8X", data);
}

/**
 * @return whether there are at most FEW_COLORS
 * @param alpha whether the A of the pixels counts
 */
bool has_few_colors(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const bool alpha) {
    constexpr int BITS = 12;
    static_assert(FEW_COLORS < 1 << BITS, "there is always an empty slot");
    std::vector<uint32_t> colors(1 << BITS);
    std::vector<uint8_t> used(1 << BITS, 0);
    size_t count = 0;
    const uint32_t without = alpha ? 0 : 0xFF000000u;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t color = pixels[y * stride + x] | without;
            if (x > 0 && color == (pixels[y * stride + x - 1] | without)) continue;
            uint32_t slot = color * 0x9E3779B1u >> (32 - BITS);
            while (used[slot] && colors[slot] != color) slot = (slot + 1) % (1 << BITS);
            if (used[slot]) continue;
            if (++count > FEW_COLORS) return false;
            used[slot] = 1;
            colors[slot] = color;
        }
    }
    return true;
}

/**
 * @brief the chunks with the pixels, of a picture or of a frame
 * @param stride from a row to the next one, in pixels
 */
std::vector<uint8_t> compress_pixels(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const float quality, const image_alpha_t alpha) {
    bool see_through = false;
    if (alpha == IMAGE_WITH_ALPHA) {
        uint32_t all = 0xFFFFFFFFu;
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) all &= pixels[y * stride + x];
        }
        see_through = all >> 24 != 0xFF;
    }
    std::vector<uint8_t> exact, lossy, data;
    if (quality == 100.0f || has_few_colors(pixels, stride, width, height, see_through)) {
        webp::lossless_encode(pixels, stride, width, height, see_through, &data);
        put_chunk(&exact, "VP8L", data);
        if (quality == 100.0f) return exact;
    }
    const int level = level_of(quality);
    if (see_through) {
        webp::alpha_encode(pixels, stride, width, height, std::min((level + 10) / 15, 3), &data); // nobody sees that: 0 from quality 95 on, 1 for 85
        put_chunk(&lossy, "ALPH", data);
    }
    webp::lossy_encode(pixels, stride, width, height, see_through, level, &data);
    put_chunk(&lossy, "VP8 ", data);
    return exact.empty() || lossy.size() < exact.size() ? lossy : exact;
}

} // namespace

bool webp_encode(const uint32_t *pixels, const uint32_t width, const uint32_t height, const float quality, std::vector<uint8_t> *out, std::string *error, const image_alpha_t alpha) try {
    if (pixels == nullptr || out == nullptr) return fail(error, "no pixels to encode");
    if (!can_be_written(width, height, quality, error)) return false;
    std::vector<uint8_t> chunks;
    const std::vector<uint8_t> compressed = compress_pixels(pixels, width, width, height, quality, alpha);
    if (compressed[0] == 'A') put_features(&chunks, HAS_ALPHA, width, height); // there are two of them
    chunks.insert(chunks.end(), compressed.begin(), compressed.end());
    std::vector<uint8_t> webp = begin_webp(chunks.size());
    webp.insert(webp.end(), chunks.begin(), chunks.end());
    *out = std::move(webp);
    return true;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while encoding webp");
}

bool webp_write(const char *path, const uint32_t *pixels, const uint32_t width, const uint32_t height, const float quality, std::string *error, const image_alpha_t alpha) {
    if (path == nullptr) return fail(error, "no webp file name");
    std::vector<uint8_t> webp;
    return webp_encode(pixels, width, height, quality, &webp, error, alpha) && image_file_write(path, webp, error);
}

// ---- animations ----

webp_animation_t::webp_animation_t() : animated_image_t("webp", 2, MOST_BYTES) {}

bool webp_animation_t::open(const char *path, const uint32_t width, const uint32_t height, const uint32_t frames_per_second, const float quality, std::string *error, const image_alpha_t alpha) {
    if (!can_be_written(width, height, quality, error)) return false;
    static_assert(MOST_FRAMES_PER_SECOND == 1000, "the message below names the limit");
    if (frames_per_second == 0 || frames_per_second > MOST_FRAMES_PER_SECOND) return fail(error, "an animated webp needs 1 to 1000 frames per second");
    if (!open_file(path, width, height, frames_per_second, alpha, error)) return false;
    quality_ = quality;
    return true;
}

std::vector<uint8_t> webp_animation_t::header() const {
    std::vector<uint8_t> chunks;
    put_features(&chunks, alpha_ == IMAGE_WITH_ALPHA ? MOVES | HAS_ALPHA : MOVES, width_, height_);
    put_chunk(&chunks, "ANIM", std::vector<uint8_t>(6, 0)); // the color of the page, and how often it plays, 0 = on and on
    std::vector<uint8_t> out = begin_webp(0);
    if (size_ > 0) out = begin_webp(size_ - out.size());
    out.insert(out.end(), chunks.begin(), chunks.end());
    return out;
}

std::vector<uint8_t> webp_animation_t::compress(const uint32_t *pixels, const part_t &part) const {
    return compress_pixels(pixels, width_, part.width, part.height, quality_, alpha_);
}

std::vector<uint8_t> webp_animation_t::frame(const part_t &part, const std::vector<uint8_t> &compressed) {
    // in milliseconds from the beginning. rounded each time, so the error doesn't grow
    const auto begins = [this](const uint64_t frame) { return (2000 * frame + frames_per_second_) / (2 * uint64_t{frames_per_second_}); };
    std::vector<uint8_t> data;
    put(&data, part.x / 2, 3);
    put(&data, part.y / 2, 3);
    put(&data, part.width - 1, 3);
    put(&data, part.height - 1, 3);
    put(&data, begins(uint64_t{frames_} + 1) - begins(frames_), 3);
    put(&data, 2, 1); // it replaces what was there, and stays there for the next one
    data.insert(data.end(), compressed.begin(), compressed.end());
    std::vector<uint8_t> out;
    put_chunk(&out, "ANMF", data);
    return out;
}

} // namespace openrast
