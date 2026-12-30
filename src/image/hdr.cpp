/**
 * @file
 * @brief decoder for Radiance .hdr pictures
 */

#include "image.hpp"
#include <cstring>
#include <new>

namespace openrast {

namespace {

bool fail(std::string *error, const char *reason) {
    if (error) *error = reason;
    return false;
}

/**
 * @brief the bytes of the file that weren't read yet
 */
struct hdr_reader_t {
    const uint8_t *at;
    const uint8_t *end;

    size_t left() const { return static_cast<size_t>(end - at); }

    /**
     * @brief reads up to the next line feed, a carriage return in front of it is left out
     * @return false when there is none
     */
    bool line(std::string *out) {
        const uint8_t *stop = static_cast<const uint8_t *>(left() > 0 ? std::memchr(at, '\n', left()) : nullptr);
        if (!stop) return false;
        out->assign(reinterpret_cast<const char *>(at), static_cast<size_t>(stop - at));
        if (!out->empty() && out->back() == '\r') out->pop_back();
        at = stop + 1;
        return true;
    }
};

/**
 * @brief reads "<sign><axis> <number>" of the resolution line
 */
bool parse_axis(const char **text, char *sign, char *axis, uint32_t *length) {
    const char *t = *text;
    while (*t == ' ') ++t;
    if ((t[0] != '+' && t[0] != '-') || (t[1] != 'X' && t[1] != 'Y') || t[2] != ' ') return false;
    *sign = t[0];
    *axis = t[1];
    t += 3;
    if (*t < '0' || *t > '9') return false;
    uint32_t value = 0;
    for (; *t >= '0' && *t <= '9'; ++t) {
        if (value > IMAGE_MAX_SIDE) return false;
        value = value * 10 + static_cast<uint32_t>(*t - '0');
    }
    *length = value;
    *text = t;
    return true;
}

/**
 * @brief a row where every channel has runs of its own: a length and as many bytes, or 128 + length and the byte
 *        they all are
 */
bool read_new_row(hdr_reader_t *reader, const uint32_t width, uint32_t *row) {
    std::memset(row, 0, width * sizeof(uint32_t));
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t x = 0; x < width;) {
            if (reader->left() < 2) return false;
            const uint32_t code = *reader->at++;
            const bool same = code > 128;
            const uint32_t count = same ? code - 128 : code;
            if (count == 0 || count > width - x || reader->left() < (same ? 1 : count)) return false;
            for (uint32_t i = 0; i < count; ++i) row[x++] |= static_cast<uint32_t>(reader->at[same ? 0 : i]) << shift;
            reader->at += same ? 1 : count;
        }
    }
    return true;
}

/**
 * @brief a row of whole pixels. a pixel with the mantissas 1, 1, 1 repeats the one before it as often as its exponent
 *        says, several of them in a row are the bytes of a bigger number
 */
bool read_old_row(hdr_reader_t *reader, const uint32_t width, uint32_t *row) {
    int shift = 0;
    for (uint32_t x = 0; x < width;) {
        if (reader->left() < 4) return false;
        const uint8_t *p = reader->at;
        reader->at += 4;
        if (p[0] == 1 && p[1] == 1 && p[2] == 1) {
            if (x == 0 || shift > 16) return false;
            const uint32_t count = static_cast<uint32_t>(p[3]) << shift;
            if (count > width - x) return false;
            for (uint32_t i = 0; i < count; ++i, ++x) row[x] = row[x - 1];
            shift += 8;
        } else {
            row[x++] = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) | (static_cast<uint32_t>(p[2]) << 8) | p[3];
            shift = 0;
        }
    }
    return true;
}

} // namespace

bool hdr_decode(const uint8_t *data, const size_t size, hdr_image_t *out, std::string *error) try {
    hdr_reader_t reader{data, data + size};
    std::string line;
    if (size < 2 || data[0] != '#' || data[1] != '?' || !reader.line(&line)) return fail(error, "not a Radiance hdr file");

    // the header, up to an empty line
    bool rgbe = false;
    for (;;) {
        if (!reader.line(&line)) return fail(error, "truncated hdr file");
        if (line.empty()) break;
        if (line.compare(0, 7, "FORMAT=") == 0) {
            rgbe = line == "FORMAT=32-bit_rle_rgbe";
            if (!rgbe) return fail(error, "hdr files with other colors than RGBE are not supported");
        }
    }
    if (!rgbe) return fail(error, "hdr file without a FORMAT line");

    if (!reader.line(&line)) return fail(error, "truncated hdr file");
    const char *text = line.c_str();
    char signs[2], axes[2];
    uint32_t lengths[2];
    if (!parse_axis(&text, &signs[0], &axes[0], &lengths[0]) || !parse_axis(&text, &signs[1], &axes[1], &lengths[1])) {
        return fail(error, "bad hdr resolution line");
    }
    if (axes[0] != 'Y' || axes[1] != 'X') return fail(error, "hdr files stored in columns are not supported");
    const uint32_t width = lengths[1], height = lengths[0];
    if (width == 0 || height == 0 || width > IMAGE_MAX_SIDE || height > IMAGE_MAX_SIDE || uint64_t{width} * height > IMAGE_MAX_PIXELS) {
        return fail(error, "hdr picture is empty or too big");
    }
    // no row takes less than one pixel
    if (reader.left() / 4 < height) return fail(error, "truncated hdr file");

    std::vector<uint32_t> pixels(static_cast<size_t>(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        // -Y: the first row is the top one
        uint32_t *row = &pixels[static_cast<size_t>(signs[0] == '-' ? y : height - 1 - y) * width];
        // rows encoded the new way start with 2, 2 and their width, which no pixel that makes sense does
        const uint8_t *p = reader.at;
        bool ok;
        if (width >= 8 && width < 32768 && reader.left() >= 4 && p[0] == 2 && p[1] == 2 && p[2] < 128) {
            if (((static_cast<uint32_t>(p[2]) << 8) | p[3]) != width) return fail(error, "hdr row of another width than the picture");
            reader.at += 4;
            ok = read_new_row(&reader, width, row);
        } else {
            ok = read_old_row(&reader, width, row);
        }
        if (!ok) return fail(error, "truncated or broken hdr row");
        if (signs[1] == '-') {
            for (uint32_t x = 0; x < width / 2; ++x) std::swap(row[x], row[width - 1 - x]);
        }
    }

    out->width = width;
    out->height = height;
    out->pixels = std::move(pixels);
    return true;
} catch (const std::bad_alloc &) {
    return fail(error, "out of memory");
}

} // namespace openrast
