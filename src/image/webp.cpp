/**
 * @file
 * @brief webp files: which chunks they have. what is in them gets decoded in webp_lossy.cpp and webp_lossless.cpp
 */

#include "webp.hpp"
#include <algorithm>
#include <cstring>

namespace openrast {

namespace {

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

uint32_t read_u24(const uint8_t *p) { return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16; }
uint32_t read_u32(const uint8_t *p) { return read_u24(p) | static_cast<uint32_t>(p[3]) << 24; }

struct chunk_t {
    const uint8_t *data = nullptr;
    size_t size = 0;
};

/**
 * @brief what there is of a picture: one of the first two, and alpha for the first
 */
struct picture_t {
    chunk_t lossy, lossless, alpha;
};

/**
 * @brief goes through chunks up to the one with the pixels
 * @param frame called with an animation's first frame
 */
template <typename frame_t>
bool find_picture(const uint8_t *data, size_t size, picture_t *out, const frame_t &frame, std::string *error) {
    while (size >= 8) {
        const size_t wanted = read_u32(data + 4);
        // chunks begin at even places. what is between them may still belong to the pixels, libwebp reads on there too
        const chunk_t chunk = {data + 8, std::min(wanted + (wanted & 1), size - 8)};
        const auto is = [data](const char *name) { return std::memcmp(data, name, 4) == 0; };
        const bool whole = wanted <= size - 8;
        if (is("VP8 ") || is("VP8L") || is("ANMF")) {
            if (!whole) return fail(error, "webp image is cut off");
            if (is("ANMF")) return frame(chunk);
            (is("VP8 ") ? out->lossy : out->lossless) = chunk;
            return true;
        }
        if (!whole) break;
        if (is("ALPH") && !out->alpha.data) out->alpha = {chunk.data, wanted};
        const size_t step = 8 + wanted + (wanted & 1);
        if (step >= size) break;
        data += step;
        size -= step;
    }
    return fail(error, "webp file has no image");
}

} // namespace

bool webp_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) {
    if (size < 12 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WEBP", 4) != 0) return fail(error, "not a webp file");
    const uint8_t *chunks = data + 12;
    size_t left = size - 12;

    // the size of an animation is only in its first chunk, the frames can be smaller
    uint32_t width = 0, height = 0;
    if (left >= 18 && std::memcmp(chunks, "VP8X", 4) == 0 && read_u32(chunks + 4) >= 10) {
        width = read_u24(chunks + 12) + 1;
        height = read_u24(chunks + 15) + 1;
    }

    picture_t picture;
    uint32_t frame_x = 0, frame_y = 0;
    bool animated = false;
    const auto no_frame = [&](const chunk_t &) { return fail(error, "bad webp animation"); };
    const auto first_frame = [&](const chunk_t &chunk) {
        constexpr size_t FRAME_HEADER = 16;
        if (chunk.size < FRAME_HEADER) return fail(error, "bad webp animation");
        animated = true;
        frame_x = 2 * read_u24(chunk.data);
        frame_y = 2 * read_u24(chunk.data + 3);
        return find_picture(chunk.data + FRAME_HEADER, chunk.size - FRAME_HEADER, &picture, no_frame, error);
    };
    if (!find_picture(chunks, left, &picture, first_frame, error)) return false;

    image_t image;
    const bool lossy = picture.lossy.data != nullptr;
    if (lossy ? !webp::lossy_decode(picture.lossy.data, picture.lossy.size, &image, error) : !webp::lossless_decode(picture.lossless.data, picture.lossless.size, &image, error)) return false;
    if (lossy && picture.alpha.data && !webp::alpha_decode(picture.alpha.data, picture.alpha.size, &image, error)) return false;

    if (animated && (image.width != width || image.height != height)) {
        // the rest is transparent
        if (width > IMAGE_MAX_SIDE || height > IMAGE_MAX_SIDE || uint64_t{width} * height > IMAGE_MAX_PIXELS) return fail(error, "webp image is too big");
        if (uint64_t{frame_x} + image.width > width || uint64_t{frame_y} + image.height > height) return fail(error, "bad webp animation");
        image_t whole;
        whole.width = width;
        whole.height = height;
        whole.pixels.assign(size_t{width} * height, 0);
        for (uint32_t y = 0; y < image.height; ++y) {
            std::memcpy(&whole.pixels[size_t{frame_y + y} * width + frame_x], &image.pixels[size_t{y} * image.width], image.width * sizeof(uint32_t));
        }
        image = std::move(whole);
    }
    *out = std::move(image);
    return true;
}

} // namespace openrast
