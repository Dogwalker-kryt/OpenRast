#pragma once

/**
 * @file
 * @brief decoded images, the png, jpeg, webp, tga, pnm and Radiance hdr decoders and the encoders for png and webp, all written
 *        from scratch
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace openrast {

/**
 * @brief decoded image, rows from the top, packed ARGB like the framebuffer
 */
struct image_t {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;
};

// a broken or hostile file must not make the decoders allocate gigabytes
constexpr uint32_t IMAGE_MAX_SIDE = 16384;
constexpr uint64_t IMAGE_MAX_PIXELS = uint64_t{1} << 26; // 8192 x 8192

/**
 * @brief png: every color type and bit depth, interlaced or not. 16 bit samples get rounded to 8 bits,
 *        gamma and color profiles are ignored
 */
bool png_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief tga: true color (16, 24, 32 bit), gray and color mapped, raw or run length encoded, either origin
 */
bool tga_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief netpbm gray and color, binary and ascii: P2, P3, P5, P6, any maxval
 */
bool pnm_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief huffman coded baseline, extended and progressive jpeg: gray, ycbcr, rgb, cmyk and ycck, any whole
 *        number chroma subsampling. pixels come out like libjpeg-turbo's defaults (islow idct, fancy upsampling)
 *        give them; not supported: arithmetic coding, lossless, hierarchical, 12 bit
 */
bool jpeg_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief webp: lossy, lossless and lossy with alpha. pixels come out like libwebp's defaults (fancy upsampling) give them.
 *        of an animation it reads the first frame, color profiles are ignored
 */
bool webp_decode(const uint8_t *data, size_t size, image_t *out, std::string *error);

/**
 * @brief picks the decoder from the first bytes, tga has no signature and is the fallback when name ends in .tga
 * @param name only used to recognize tga, can be null
 */
bool image_decode(const uint8_t *data, size_t size, const char *name, image_t *out, std::string *error);

/**
 * @brief reads the whole file and decodes it
 */
bool image_load(const char *path, image_t *out, std::string *error);

/**
 * @brief a picture whose colors aren't limited to what a screen can show, for environment_from_panorama() and
 *        renderer_t::render_background(): rows from the top, RGBE pixels with red, green, blue and the exponent they
 *        share from the highest byte to the lowest. a channel is byte * 2^(exponent - 136), linear light, all 0 when the
 *        exponent is 0
 */
struct hdr_image_t {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint32_t> pixels;
};

/**
 * @brief Radiance .hdr (.pic): RGBE, run length encoded the new or the old way or not at all, rows from the top or
 *        from the bottom. EXPOSURE lines are ignored; not supported: XYZE colors, pictures stored in columns
 */
bool hdr_decode(const uint8_t *data, size_t size, hdr_image_t *out, std::string *error);

/**
 * @brief reads the whole file and decodes it with hdr_decode()
 */
bool hdr_load(const char *path, hdr_image_t *out, std::string *error);

/**
 * @brief whether the A of the pixels counts when a picture gets written
 */
enum image_alpha_t : uint8_t {
    IMAGE_WITHOUT_ALPHA, // everything is visible. the renderer keeps other things in the A of its pixels, see render_settings_t::glow
    IMAGE_WITH_ALPHA,    // the colors aren't multiplied with it
};

/**
 * @brief encodes ARGB pixels, rows from the top like the framebuffer and image_t, as an 8 bit png. every row gets the png
 *        filter that suits it best, then the rows are deflate compressed
 * @param width, height from 1 to IMAGE_MAX_SIDE
 */
bool png_encode(const uint32_t *pixels, uint32_t width, uint32_t height, std::vector<uint8_t> *out, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

/**
 * @brief png_encode() into a file, for example png_write("frame.png", fb->buffer, fb->width, fb->height, &error)
 */
bool png_write(const char *path, const uint32_t *pixels, uint32_t width, uint32_t height, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

constexpr uint32_t WEBP_MAX_SIDE = 16383; // the format has no more bits for it

/**
 * @brief encodes ARGB pixels, rows from the top like the framebuffer and image_t, as webp
 * @param width, height from 1 to WEBP_MAX_SIDE, and at most IMAGE_MAX_PIXELS pixels
 * @param quality from 0 to 100, with the same steps as in libwebp. 75 looks good and is small, from 90 on it is hard to see a difference.
 *        100 is lossless. with less the colors change a bit, but only when that makes the file smaller. alpha is exact from 95 on,
 *        else it can be off by 1 of 255, by 2 below 80 and by 3 below 57. but what is invisible or solid stays so
 */
bool webp_encode(const uint32_t *pixels, uint32_t width, uint32_t height, float quality, std::vector<uint8_t> *out, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

/**
 * @brief webp_encode() into a file, for example webp_write("frame.webp", fb->buffer, fb->width, fb->height, 75, &error)
 */
bool webp_write(const char *path, const uint32_t *pixels, uint32_t width, uint32_t height, float quality, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

/**
 * @brief a picture that moves gets written into a file, frame by frame: see png_animation_t and webp_animation_t
 */
class animated_image_t {
public:
    virtual ~animated_image_t(); // without close() before that the file isn't complete
    animated_image_t(const animated_image_t &) = delete;
    animated_image_t &operator=(const animated_image_t &) = delete;

    /**
     * @brief the next frame, pixels like for png_encode(). they are copied, and compressed on all threads when there is one frame for
     *        each of them
     * @return false when a frame couldn't be written, this one or one before
     */
    bool add(const uint32_t *pixels, std::string *error);

    /**
     * @brief writes the frames that are left and the end of the file
     */
    bool close(std::string *error);

    /**
     * @return bytes in the file so far
     */
    uint64_t size() const { return size_; }

protected:
    /**
     * @brief a part of a frame
     */
    struct part_t {
        uint32_t x, y, width, height;
    };

    /**
     * @param format "png" or "webp", for the errors
     * @param part_step a part of a frame can only begin at multiples of this
     * @param most_bytes how big a file can get
     */
    explicit animated_image_t(const char *format, uint32_t part_step = 1, uint64_t most_bytes = UINT64_MAX)
        : format_(format), part_step_(part_step), most_bytes_(most_bytes) {}

    bool open_file(const char *path, uint32_t width, uint32_t height, uint32_t frames_per_second, image_alpha_t alpha, std::string *error);

    /**
     * @brief what is in the file before the first frame. it is written twice, the first time without knowing how much will come: both have
     *        to be equally long
     */
    virtual std::vector<uint8_t> header() const = 0;

    /**
     * @brief makes a part of a frame small. this runs on several threads, for one frame each
     * @param pixels the first one of the part, the next row is width_ pixels away
     */
    virtual std::vector<uint8_t> compress(const uint32_t *pixels, const part_t &part) const = 0;

    /**
     * @brief what goes into the file for the frame with the number frames_. called for one after the other
     */
    virtual std::vector<uint8_t> frame(const part_t &part, const std::vector<uint8_t> &compressed) = 0;

    /**
     * @brief what comes after the last frame
     */
    virtual std::vector<uint8_t> end() const { return {}; }

    uint64_t size_ = 0;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t frames_per_second_ = 0;
    image_alpha_t alpha_ = IMAGE_WITHOUT_ALPHA;
    uint32_t frames_ = 0; // in the file

private:
    bool write_waiting(std::string *error); // all that aren't in the file yet, there can be none
    bool write(const std::vector<uint8_t> &bytes, std::string *error);
    part_t find_changes(const std::vector<uint32_t> &before, const std::vector<uint32_t> &now) const;

    const char *format_;
    const uint32_t part_step_;
    const uint64_t most_bytes_;
    std::string path_;
    std::FILE *file_ = nullptr;
    unsigned threads_ = 1;
    std::vector<std::vector<uint32_t>> waiting_; // frames that aren't written yet. the first one is, when there is one: the others may
                                                 // only have what changed since then
};

/**
 * @brief writes an animated png. every browser plays it on and on, programs that only know single pictures show the first frame
 */
class png_animation_t final : public animated_image_t {
public:
    png_animation_t() : animated_image_t("png") {}

    /**
     * @brief begins a new file
     * @param width, height of all frames, from 1 to IMAGE_MAX_SIDE
     * @param frames_per_second from 1 to 65535
     */
    bool open(const char *path, uint32_t width, uint32_t height, uint32_t frames_per_second, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

private:
    std::vector<uint8_t> header() const override;
    std::vector<uint8_t> compress(const uint32_t *pixels, const part_t &part) const override;
    std::vector<uint8_t> frame(const part_t &part, const std::vector<uint8_t> &compressed) override;
    std::vector<uint8_t> end() const override;

    uint32_t sequence_ = 0; // the number of the next chunk that belongs to the animation
};

/**
 * @brief writes an animated webp, which is much smaller than an animated png. every browser plays it on and on
 */
class webp_animation_t final : public animated_image_t {
public:
    webp_animation_t();

    /**
     * @brief begins a new file
     * @param width, height of all frames, like for webp_encode()
     * @param frames_per_second from 1 to 1000. frames begin at whole milliseconds, so not all of them take equally long
     * @param quality from 0 to 100, see webp_encode()
     */
    bool open(const char *path, uint32_t width, uint32_t height, uint32_t frames_per_second, float quality, std::string *error, image_alpha_t alpha = IMAGE_WITHOUT_ALPHA);

private:
    std::vector<uint8_t> header() const override;
    std::vector<uint8_t> compress(const uint32_t *pixels, const part_t &part) const override;
    std::vector<uint8_t> frame(const part_t &part, const std::vector<uint8_t> &compressed) override;

    float quality_ = 0.0f;
};

} // namespace openrast
