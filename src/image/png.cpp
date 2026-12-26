/**
 * @file
 * @brief png decoder: every color type and bit depth, all five filters and adam7 interlacing; and the encoder
 *        for 8 bit RGB and RGBA, single pictures and animated ones
 */

#include "../render/thread_pool.hpp"
#include "deflate.hpp"
#include "image.hpp"
#include "inflate.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace openrast {

namespace {

constexpr uint8_t SIGNATURE[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

enum color_type_t : uint8_t {
    PNG_GRAY = 0,
    PNG_RGB = 2,
    PNG_PALETTE = 3,
    PNG_GRAY_ALPHA = 4,
    PNG_RGBA = 6,
};

struct pass_t {
    uint32_t x0, y0, dx, dy;
};

// adam7: 7 passes, each a sparser grid of the image
constexpr pass_t ADAM7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
constexpr pass_t NOT_INTERLACED = {0, 0, 1, 1};

struct header_t {
    uint32_t width;
    uint32_t height;
    uint8_t depth;
    uint8_t color_type;
    bool interlaced;

    uint32_t channels() const {
        switch (color_type) {
            case PNG_RGB: return 3;
            case PNG_GRAY_ALPHA: return 2;
            case PNG_RGBA: return 4;
            default: return 1;
        }
    }
    uint32_t bits_per_pixel() const { return channels() * depth; }

    // the filters work on whole bytes: the byte this many to the left belongs to the previous pixel
    size_t filter_stride() const { return bits_per_pixel() >= 8 ? bits_per_pixel() / 8 : 1; }

    size_t row_bytes(const uint32_t pixels) const { return (static_cast<size_t>(pixels) * bits_per_pixel() + 7) / 8; }
};

struct transparency_t {
    uint8_t palette_alpha[256];
    uint32_t palette_alpha_count = 0;
    bool has_key = false;
    uint16_t key[3] = {}; // gray in key[0], or rgb, compared against the full 16 bit samples
};

uint32_t read_u32(const uint8_t *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) | (static_cast<uint32_t>(p[2]) << 8) | p[3];
}

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

bool valid_depth(const uint8_t color_type, const uint8_t depth) {
    switch (color_type) {
        case PNG_GRAY: return depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16;
        case PNG_PALETTE: return depth == 1 || depth == 2 || depth == 4 || depth == 8;
        case PNG_RGB:
        case PNG_GRAY_ALPHA:
        case PNG_RGBA: return depth == 8 || depth == 16;
        default: return false;
    }
}

uint32_t pass_width(const header_t &h, const pass_t &p) { return h.width > p.x0 ? (h.width - p.x0 + p.dx - 1) / p.dx : 0; }
uint32_t pass_height(const header_t &h, const pass_t &p) { return h.height > p.y0 ? (h.height - p.y0 + p.dy - 1) / p.dy : 0; }

/**
 * @brief bytes of filtered data the pass takes, 0 when it has no pixels at all
 */
size_t pass_bytes(const header_t &h, const pass_t &p) {
    const uint32_t w = pass_width(h, p);
    const uint32_t rows = pass_height(h, p);
    if (w == 0 || rows == 0) return 0;
    return static_cast<size_t>(rows) * (1 + h.row_bytes(w));
}

uint8_t paeth(const int a, const int b, const int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

/**
 * @brief undoes the filter of one row in place
 * @param prior the unfiltered row above, all zeros for the first row of a pass
 */
bool unfilter_row(const uint8_t filter, uint8_t *row, const uint8_t *prior, const size_t length, const size_t stride) {
    switch (filter) {
        case 0:
            return true;
        case 1: // sub
            for (size_t i = stride; i < length; ++i) row[i] = static_cast<uint8_t>(row[i] + row[i - stride]);
            return true;
        case 2: // up
            for (size_t i = 0; i < length; ++i) row[i] = static_cast<uint8_t>(row[i] + prior[i]);
            return true;
        case 3: // average
            for (size_t i = 0; i < stride && i < length; ++i) row[i] = static_cast<uint8_t>(row[i] + (prior[i] >> 1));
            for (size_t i = stride; i < length; ++i) row[i] = static_cast<uint8_t>(row[i] + ((row[i - stride] + prior[i]) >> 1));
            return true;
        case 4: // paeth
            for (size_t i = 0; i < stride && i < length; ++i) row[i] = static_cast<uint8_t>(row[i] + paeth(0, prior[i], 0));
            for (size_t i = stride; i < length; ++i) {
                row[i] = static_cast<uint8_t>(row[i] + paeth(row[i - stride], prior[i], prior[i - stride]));
            }
            return true;
        default:
            return false;
    }
}

/**
 * @brief sample number index of the row, for depths below 8 several samples share a byte, first one in the high bits
 */
uint32_t sample(const uint8_t *row, const size_t index, const uint8_t depth) {
    switch (depth) {
        case 16: return (static_cast<uint32_t>(row[index * 2]) << 8) | row[index * 2 + 1];
        case 8: return row[index];
        default: {
            const size_t bit = index * depth;
            const uint32_t shift = 8 - depth - static_cast<uint32_t>(bit & 7);
            return (row[bit >> 3] >> shift) & ((1u << depth) - 1);
        }
    }
}

/**
 * @brief scales a sample of the given depth to 8 bits, rounded like libpng does
 */
uint32_t to_8bit(const uint32_t value, const uint8_t depth) {
    switch (depth) {
        case 1: return value * 255;
        case 2: return value * 85;
        case 4: return value * 17;
        case 16: return (value * 255 + 32767) / 65535;
        default: return value;
    }
}

/**
 * @brief turns one unfiltered row of a pass into ARGB pixels at their place in the image
 */
bool convert_row(const header_t &h, const uint8_t *row, const uint32_t w, const uint32_t *palette, const uint32_t palette_size,
                 const transparency_t &trns, uint32_t *dst, const uint32_t step) {
    const uint8_t d = h.depth;

    for (uint32_t x = 0; x < w; ++x) {
        uint32_t a = 255;
        uint32_t r, g, b;

        switch (h.color_type) {
            case PNG_GRAY: {
                const uint32_t v = sample(row, x, d);
                r = g = b = to_8bit(v, d);
                if (trns.has_key && v == trns.key[0]) a = 0;
                break;
            }
            case PNG_RGB: {
                const uint32_t sr = sample(row, x * 3, d);
                const uint32_t sg = sample(row, x * 3 + 1, d);
                const uint32_t sb = sample(row, x * 3 + 2, d);
                r = to_8bit(sr, d);
                g = to_8bit(sg, d);
                b = to_8bit(sb, d);
                if (trns.has_key && sr == trns.key[0] && sg == trns.key[1] && sb == trns.key[2]) a = 0;
                break;
            }
            case PNG_PALETTE: {
                const uint32_t index = sample(row, x, d);
                if (index >= palette_size) return false;
                dst[static_cast<size_t>(x) * step] = (palette[index] & 0x00FFFFFFu) |
                    (static_cast<uint32_t>(index < trns.palette_alpha_count ? trns.palette_alpha[index] : 255) << 24);
                continue;
            }
            case PNG_GRAY_ALPHA:
                r = g = b = to_8bit(sample(row, x * 2, d), d);
                a = to_8bit(sample(row, x * 2 + 1, d), d);
                break;
            default: // rgba
                r = to_8bit(sample(row, x * 4, d), d);
                g = to_8bit(sample(row, x * 4 + 1, d), d);
                b = to_8bit(sample(row, x * 4 + 2, d), d);
                a = to_8bit(sample(row, x * 4 + 3, d), d);
                break;
        }

        dst[static_cast<size_t>(x) * step] = (a << 24) | (r << 16) | (g << 8) | b;
    }
    return true;
}

} // namespace

bool png_decode(const uint8_t *data, const size_t size, image_t *out, std::string *error) try {
    if (size < 8 || std::memcmp(data, SIGNATURE, 8) != 0) return fail(error, "not a png file");

    header_t h{};
    bool have_header = false;
    bool have_end = false;
    uint32_t palette[256];
    uint32_t palette_size = 0;
    transparency_t trns;
    std::vector<uint8_t> compressed;

    size_t at = 8;
    while (!have_end) {
        if (size - at < 12) return fail(error, "truncated png file");
        const uint32_t length = read_u32(data + at);
        const uint8_t *type = data + at + 4;
        const uint8_t *body = data + at + 8;
        if (length > size - at - 12) return fail(error, "truncated png file");
        at += 12 + static_cast<size_t>(length);

        if (!have_header && std::memcmp(type, "IHDR", 4) != 0) return fail(error, "png file does not start with IHDR");

        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (have_header || length != 13) return fail(error, "bad png header");
            h.width = read_u32(body);
            h.height = read_u32(body + 4);
            h.depth = body[8];
            h.color_type = body[9];
            if (body[10] != 0 || body[11] != 0 || body[12] > 1) return fail(error, "unknown png compression, filter or interlace method");
            h.interlaced = body[12] == 1;
            if (!valid_depth(h.color_type, h.depth)) return fail(error, "bad png color type or bit depth");
            if (h.width == 0 || h.height == 0) return fail(error, "png image has no pixels");
            if (h.width > IMAGE_MAX_SIDE || h.height > IMAGE_MAX_SIDE ||
                static_cast<uint64_t>(h.width) * h.height > IMAGE_MAX_PIXELS) {
                return fail(error, "png image is too big");
            }
            have_header = true;
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            if (length % 3 != 0 || length / 3 > 256 || length == 0) return fail(error, "bad png palette");
            palette_size = length / 3;
            for (uint32_t i = 0; i < palette_size; ++i) {
                palette[i] = 0xFF000000u | (static_cast<uint32_t>(body[i * 3]) << 16) | (static_cast<uint32_t>(body[i * 3 + 1]) << 8) | body[i * 3 + 2];
            }
        } else if (std::memcmp(type, "tRNS", 4) == 0) {
            if (h.color_type == PNG_PALETTE) {
                trns.palette_alpha_count = length < 256 ? length : 256;
                std::memcpy(trns.palette_alpha, body, trns.palette_alpha_count);
            } else if (h.color_type == PNG_GRAY && length >= 2) {
                trns.has_key = true;
                trns.key[0] = static_cast<uint16_t>((body[0] << 8) | body[1]);
            } else if (h.color_type == PNG_RGB && length >= 6) {
                trns.has_key = true;
                for (int c = 0; c < 3; ++c) trns.key[c] = static_cast<uint16_t>((body[c * 2] << 8) | body[c * 2 + 1]);
            }
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            compressed.insert(compressed.end(), body, body + length);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            have_end = true;
        } else if (!(type[0] & 0x20)) {
            // lower case first letter = ancillary and safe to skip, upper case = needed to show the image
            return fail(error, "png file has an unknown critical chunk");
        }
    }

    if (h.color_type == PNG_PALETTE && palette_size == 0) return fail(error, "png palette image without palette");
    if (compressed.empty()) return fail(error, "png file has no image data");

    // the decompressed data is every pass, row by row, each row with a leading filter byte
    size_t expected = 0;
    if (h.interlaced) {
        for (const pass_t &p : ADAM7) expected += pass_bytes(h, p);
    } else {
        expected = pass_bytes(h, NOT_INTERLACED);
    }

    std::vector<uint8_t> raw(expected);
    size_t written = 0;
    std::string reason;
    if (!zlib_decompress(compressed.data(), compressed.size(), raw.data(), raw.size(), &written, &reason)) {
        if (error) *error = "bad png image data: " + reason;
        return false;
    }
    if (written != expected) return fail(error, "png image data is too short");

    image_t image;
    image.width = h.width;
    image.height = h.height;
    image.pixels.assign(static_cast<size_t>(h.width) * h.height, 0);

    const size_t stride = h.filter_stride();
    std::vector<uint8_t> zeros(h.row_bytes(h.width), 0);
    uint8_t *cursor = raw.data();

    const int pass_count = h.interlaced ? 7 : 1;
    for (int pass_index = 0; pass_index < pass_count; ++pass_index) {
        const pass_t &p = h.interlaced ? ADAM7[pass_index] : NOT_INTERLACED;
        const uint32_t w = pass_width(h, p);
        const uint32_t rows = pass_height(h, p);
        if (w == 0 || rows == 0) continue;

        const size_t length = h.row_bytes(w);
        const uint8_t *prior = zeros.data();
        for (uint32_t y = 0; y < rows; ++y) {
            const uint8_t filter = cursor[0];
            uint8_t *row = cursor + 1;
            if (!unfilter_row(filter, row, prior, length, stride)) return fail(error, "bad png row filter");

            uint32_t *dst = &image.pixels[static_cast<size_t>(p.y0 + y * p.dy) * h.width + p.x0];
            if (!convert_row(h, row, w, palette, palette_size, trns, dst, p.dx)) return fail(error, "png palette index out of range");

            prior = row;
            cursor += 1 + length;
        }
    }

    *out = std::move(image);
    return true;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while decoding png");
}

namespace {

constexpr size_t IDAT_BYTES = size_t{1} << 20; // the compressed data goes into chunks of at most this

void put_u32(uint8_t *p, const uint32_t v) {
    p[0] = static_cast<uint8_t>(v >> 24);
    p[1] = static_cast<uint8_t>(v >> 16);
    p[2] = static_cast<uint8_t>(v >> 8);
    p[3] = static_cast<uint8_t>(v);
}

void put_chunk(std::vector<uint8_t> *png, const char *type, const uint8_t *data, const size_t size) {
    uint8_t length[4];
    put_u32(length, static_cast<uint32_t>(size));
    png->insert(png->end(), length, length + 4);
    const size_t start = png->size();
    png->insert(png->end(), type, type + 4);
    if (size != 0) png->insert(png->end(), data, data + size);
    uint8_t crc[4];
    put_u32(crc, crc32(png->data() + start, size + 4)); // over the type and the data
    png->insert(png->end(), crc, crc + 4);
}

// the sum of the bytes read as signed values, what the filter choice compares
uint32_t signed_sum(const uint8_t *bytes, const size_t length) {
    uint32_t sum = 0;
    for (size_t i = 0; i < length; ++i) sum += static_cast<uint32_t>(std::abs(static_cast<int>(static_cast<int8_t>(bytes[i]))));
    return sum;
}

/**
 * @brief filters one row with each of the five png filters and keeps the one whose bytes, read as signed values,
 *        add up to the least: the heuristic libpng uses, small values compress best
 * @tparam BYTES of a pixel
 * @param candidates room for 4 rows, the filter "none" is the row itself
 * @return the filter type, the filtered row is in out
 */
template <size_t BYTES>
uint8_t filter_row(const uint8_t *row, const uint8_t *prior, const size_t length, uint8_t *candidates, uint8_t *out) {
    uint8_t *const sub = candidates;
    uint8_t *const up = candidates + length;
    uint8_t *const average = candidates + 2 * length;
    uint8_t *const paeth_row = candidates + 3 * length;
    // the first pixel has nothing on its left, a and c are 0 there and paeth picks b
    const size_t first = std::min(BYTES, length);
    for (size_t i = 0; i < first; ++i) {
        sub[i] = row[i];
        up[i] = static_cast<uint8_t>(row[i] - prior[i]);
        average[i] = static_cast<uint8_t>(row[i] - (prior[i] >> 1));
        paeth_row[i] = static_cast<uint8_t>(row[i] - prior[i]);
    }
    // no branches, so that the compiler can vectorize it
    for (size_t i = first; i < length; ++i) {
        const int a = row[i - BYTES];
        const int b = prior[i];
        const int c = prior[i - BYTES];
        sub[i] = static_cast<uint8_t>(row[i] - a);
        up[i] = static_cast<uint8_t>(row[i] - b);
        average[i] = static_cast<uint8_t>(row[i] - ((a + b) >> 1));
        const int pa = std::abs(b - c);
        const int pb = std::abs(a - c);
        const int pc = std::abs(a + b - 2 * c);
        const int predicted = ((pa <= pb) & (pa <= pc)) ? a : (pb <= pc ? b : c);
        paeth_row[i] = static_cast<uint8_t>(row[i] - predicted);
    }

    const uint8_t *const filtered[5] = {row, sub, up, average, paeth_row};
    uint8_t best = 0;
    uint32_t best_sum = signed_sum(row, length);
    for (uint8_t filter = 1; filter < 5; ++filter) {
        const uint32_t sum = signed_sum(filtered[filter], length);
        if (sum < best_sum) {
            best_sum = sum;
            best = filter;
        }
    }
    std::memcpy(out, filtered[best], length);
    return best;
}

/**
 * @brief every row as a filter type byte and its filtered bytes, compressed: what is in the IDAT chunks
 * @tparam BYTES of a pixel, 3 for RGB or 4 for RGBA
 * @param stride from a row to the next one, in pixels
 */
template <size_t BYTES>
std::vector<uint8_t> compress_rows(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height) {
    const size_t length = static_cast<size_t>(width) * BYTES;
    std::vector<uint8_t> filtered((length + 1) * height);
    std::vector<uint8_t> row(length);
    std::vector<uint8_t> prior(length, 0); // the row before, without a filter
    std::vector<uint8_t> candidates(4 * length);
    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t *source = pixels + y * stride;
        for (uint32_t x = 0; x < width; ++x) {
            row[BYTES * x] = static_cast<uint8_t>(source[x] >> 16);
            row[BYTES * x + 1] = static_cast<uint8_t>(source[x] >> 8);
            row[BYTES * x + 2] = static_cast<uint8_t>(source[x]);
            if constexpr (BYTES == 4) row[BYTES * x + 3] = static_cast<uint8_t>(source[x] >> 24);
        }
        uint8_t *target = filtered.data() + static_cast<size_t>(y) * (length + 1);
        target[0] = filter_row<BYTES>(row.data(), prior.data(), length, candidates.data(), target + 1);
        std::swap(row, prior);
    }
    return zlib_compress(filtered.data(), filtered.size());
}

std::vector<uint8_t> compress_rows(const uint32_t *pixels, const size_t stride, const uint32_t width, const uint32_t height, const png_alpha_t alpha) {
    return alpha == PNG_WITH_ALPHA ? compress_rows<4>(pixels, stride, width, height) : compress_rows<3>(pixels, stride, width, height);
}

bool size_fits(const uint32_t width, const uint32_t height, std::string *error) {
    static_assert(IMAGE_MAX_SIDE == 16384, "the message below names the limit");
    if (width == 0 || height == 0 || width > IMAGE_MAX_SIDE || height > IMAGE_MAX_SIDE) {
        return fail(error, "png width and height have to be from 1 to 16384");
    }
    return true;
}

/**
 * @return the signature and the IHDR chunk, what every png begins with
 */
std::vector<uint8_t> begin_png(const uint32_t width, const uint32_t height, const png_alpha_t alpha) {
    std::vector<uint8_t> png(SIGNATURE, SIGNATURE + 8);
    uint8_t header[13] = {};
    put_u32(header, width);
    put_u32(header + 4, height);
    header[8] = 8;      // bits per sample
    header[9] = alpha == PNG_WITH_ALPHA ? PNG_RGBA : PNG_RGB;
    // compression, filter method and interlacing stay 0: deflate, the five filters, no interlacing
    put_chunk(&png, "IHDR", header, sizeof(header));
    return png;
}

} // namespace

bool png_encode(const uint32_t *pixels, const uint32_t width, const uint32_t height, std::vector<uint8_t> *out, std::string *error, const png_alpha_t alpha) try {
    if (pixels == nullptr || out == nullptr) return fail(error, "no pixels to encode");
    if (!size_fits(width, height, error)) return false;

    const std::vector<uint8_t> compressed = compress_rows(pixels, width, width, height, alpha);
    std::vector<uint8_t> png = begin_png(width, height, alpha);
    png.reserve(png.size() + compressed.size() + 64);
    for (size_t pos = 0; pos < compressed.size(); pos += IDAT_BYTES) {
        put_chunk(&png, "IDAT", compressed.data() + pos, std::min(IDAT_BYTES, compressed.size() - pos));
    }
    put_chunk(&png, "IEND", nullptr, 0);
    *out = std::move(png);
    return true;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while encoding png");
}

bool png_write(const char *path, const uint32_t *pixels, const uint32_t width, const uint32_t height, std::string *error, const png_alpha_t alpha) {
    if (path == nullptr) return fail(error, "no png file name");
    std::vector<uint8_t> png;
    if (!png_encode(pixels, width, height, &png, error, alpha)) return false;
    FILE *file = std::fopen(path, "wb");
    if (file == nullptr) {
        if (error) *error = std::string("could not create ") + path + ": " + std::strerror(errno);
        return false;
    }
    const bool written = std::fwrite(png.data(), 1, png.size(), file) == png.size();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed) {
        if (error) *error = std::string("could not write ") + path;
        return false;
    }
    return true;
}

// ---- animated pngs ----

namespace {

/**
 * @brief a part of a frame
 */
struct part_t {
    uint32_t x, y, width, height;
};

/**
 * @brief the smallest part of a frame that has everything in it that isn't like in the one before
 */
part_t find_changes(const std::vector<uint32_t> &before, const std::vector<uint32_t> &now, const uint32_t width, const uint32_t height, const png_alpha_t alpha) {
    const uint32_t counts = alpha == PNG_WITH_ALPHA ? 0xFFFFFFFFu : 0xFFFFFFu;
    uint32_t left = width, right = 0, top = height, bottom = 0;
    for (uint32_t y = 0; y < height; ++y) {
        const size_t row = static_cast<size_t>(y) * width;
        const auto same = [&](const uint32_t x) { return ((before[row + x] ^ now[row + x]) & counts) == 0; };
        uint32_t first = 0, last = width - 1;
        while (first < width && same(first)) ++first;
        if (first == width) continue;
        while (same(last)) --last;
        left = std::min(left, first);
        right = std::max(right, last);
        top = std::min(top, y);
        bottom = y;
    }
    if (top == height) return {0, 0, 1, 1}; // it needs at least one pixel
    return {left, top, right - left + 1, bottom - top + 1};
}

std::vector<uint8_t> animation_control(const uint32_t frames) {
    std::vector<uint8_t> chunk;
    uint8_t data[8] = {};
    put_u32(data, frames);
    // the other number is how often it plays, 0 = on and on
    put_chunk(&chunk, "acTL", data, sizeof(data));
    return chunk;
}

} // namespace

png_animation_t::~png_animation_t() {
    if (file_) std::fclose(file_);
}

bool png_animation_t::open(const char *path, const uint32_t width, const uint32_t height, const uint32_t frames_per_second, std::string *error, const png_alpha_t alpha) {
    if (path == nullptr) return fail(error, "no png file name");
    if (file_) return fail(error, "the png before isn't closed");
    if (!size_fits(width, height, error)) return false;
    if (frames_per_second == 0 || frames_per_second > 65535) return fail(error, "an animated png needs 1 to 65535 frames per second");
    file_ = std::fopen(path, "wb");
    if (file_ == nullptr) {
        if (error) *error = std::string("could not create ") + path + ": " + std::strerror(errno);
        return false;
    }
    path_ = path;
    size_ = 0;
    width_ = width;
    height_ = height;
    frames_per_second_ = frames_per_second;
    alpha_ = alpha;
    frames_ = sequence_ = 0;
    threads_ = thread_pool_t::physical_cores();
    waiting_.clear();
    // close() writes the number of frames
    return write(begin_png(width, height, alpha), error) && write(animation_control(0), error);
}

bool png_animation_t::write(const std::vector<uint8_t> &bytes, std::string *error) {
    if (file_ == nullptr) return fail(error, "no animated png is open");
    size_ += bytes.size();
    if (std::fwrite(bytes.data(), 1, bytes.size(), file_) == bytes.size()) return true;
    // nothing more can come after a hole
    std::fclose(file_);
    file_ = nullptr;
    if (error) *error = "could not write " + path_;
    return false;
}

bool png_animation_t::add(const uint32_t *pixels, std::string *error) try {
    if (file_ == nullptr) return fail(error, "no animated png is open");
    if (pixels == nullptr) return fail(error, "no pixels to encode");
    waiting_.emplace_back(pixels, pixels + static_cast<size_t>(width_) * height_);
    const size_t written = frames_ > 0 ? 1 : 0;
    return waiting_.size() - written < threads_ || write_waiting(error);

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while encoding png");
}

bool png_animation_t::write_waiting(std::string *error) {
    const size_t written = frames_ > 0 ? 1 : 0;
    const size_t count = waiting_.size() - written;
    std::vector<part_t> parts(count);
    std::vector<std::vector<uint8_t>> compressed(count);
    parallel_for(count, threads_, [&](const size_t i) {
        const size_t frame = i + written;
        const std::vector<uint32_t> &pixels = waiting_[frame];
        parts[i] = frame > 0 ? find_changes(waiting_[frame - 1], pixels, width_, height_, alpha_) : part_t{0, 0, width_, height_};
        compressed[i] = compress_rows(pixels.data() + static_cast<size_t>(parts[i].y) * width_ + parts[i].x, width_, parts[i].width, parts[i].height, alpha_);
    });
    for (size_t i = 0; i < count; ++i) {
        std::vector<uint8_t> chunks;
        chunks.reserve(compressed[i].size() + 64);
        uint8_t control[26] = {};
        put_u32(control, sequence_++);
        put_u32(control + 4, parts[i].width);
        put_u32(control + 8, parts[i].height);
        put_u32(control + 12, parts[i].x);
        put_u32(control + 16, parts[i].y);
        control[21] = 1; // it is shown for 1 / frames_per_second
        control[22] = static_cast<uint8_t>(frames_per_second_ >> 8);
        control[23] = static_cast<uint8_t>(frames_per_second_);
        // the last two stay 0: it stays there for the next one, and replaces what was there
        put_chunk(&chunks, "fcTL", control, sizeof(control));
        for (size_t pos = 0; pos < compressed[i].size(); pos += IDAT_BYTES) {
            const uint8_t *data = compressed[i].data() + pos;
            const size_t size = std::min(IDAT_BYTES, compressed[i].size() - pos);
            if (frames_ == 0) {
                put_chunk(&chunks, "IDAT", data, size);
                continue;
            }
            std::vector<uint8_t> numbered(4 + size);
            put_u32(numbered.data(), sequence_++);
            std::copy_n(data, size, numbered.data() + 4);
            put_chunk(&chunks, "fdAT", numbered.data(), numbered.size());
        }
        if (!write(chunks, error)) return false;
        ++frames_;
    }
    // the next ones are compared with the last one
    waiting_.erase(waiting_.begin(), waiting_.end() - 1);
    return true;
}

bool png_animation_t::close(std::string *error) try {
    if (file_ == nullptr) return fail(error, "no animated png is open");
    if (waiting_.empty()) return fail(error, "an animated png needs a frame");
    if (!write_waiting(error)) return false;
    waiting_.clear();
    std::vector<uint8_t> end;
    put_chunk(&end, "IEND", nullptr, 0);
    if (!write(end, error)) return false;
    const std::vector<uint8_t> control = animation_control(frames_);
    const long after_header = static_cast<long>(begin_png(width_, height_, alpha_).size());
    const bool counted = std::fseek(file_, after_header, SEEK_SET) == 0 && std::fwrite(control.data(), 1, control.size(), file_) == control.size();
    const bool closed = std::fclose(file_) == 0;
    file_ = nullptr;
    if (counted && closed) return true;
    if (error) *error = "could not write " + path_;
    return false;

} catch (const std::bad_alloc &) {
    return fail(error, "out of memory while encoding png");
}

} // namespace openrast
