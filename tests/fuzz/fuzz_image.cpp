/**
 * libFuzzer target: the image decoders, then mipmaps of what they decode and a trip through the encoders for png and webp and
 * back; the decoder for .hdr pictures; and deflate, which has to give back whatever the bytes are. The first byte
 * picks the decoder and how the webp gets written, the rest is the file. Build and run with `make fuzz`, see the README.
 */
#include "../../src/image/deflate.hpp"
#include "../../src/image/image.hpp"
#include "../../src/image/inflate.hpp"
#include "../../src/render/texture.hpp"
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace openrast;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    std::string error;

    // room for one byte more than the input, so a stream that decompresses to too much shows up
    const std::vector<uint8_t> compressed = zlib_compress(data + 1, size - 1);
    std::vector<uint8_t> back(size);
    size_t written = 0;
    if (!zlib_decompress(compressed.data(), compressed.size(), back.data(), back.size(), &written, &error) || written != size - 1 ||
        std::memcmp(back.data(), data + 1, size - 1) != 0) {
        abort();
    }

    if ((data[0] & 7) == 4) {
        hdr_image_t hdr;
        if (!hdr_decode(data + 1, size - 1, &hdr, &error)) {
            if (error.empty()) abort();
        } else if (hdr.width == 0 || hdr.height == 0 || hdr.width > IMAGE_MAX_SIDE || hdr.height > IMAGE_MAX_SIDE ||
                   hdr.pixels.size() != static_cast<size_t>(hdr.width) * hdr.height) {
            abort();
        }
        return 0;
    }

    image_t image;
    bool ok = false;
    switch (data[0] & 7) {
        case 0: ok = png_decode(data + 1, size - 1, &image, &error); break;
        case 1: ok = jpeg_decode(data + 1, size - 1, &image, &error); break;
        case 5: ok = webp_decode(data + 1, size - 1, &image, &error); break;
        case 2:
        case 6: ok = tga_decode(data + 1, size - 1, &image, &error); break;
        default: ok = pnm_decode(data + 1, size - 1, &image, &error); break;
    }
    if (!ok) {
        if (error.empty()) abort(); // every failure says why
        return 0;
    }
    if (image.width == 0 || image.height == 0 || image.width > IMAGE_MAX_SIDE || image.height > IMAGE_MAX_SIDE ||
        image.pixels.size() != static_cast<size_t>(image.width) * image.height) abort();
    if (image.pixels.size() > (1u << 18)) return 0;
    (void)texture_build(image);

    // the encoder keeps red, green and blue, the alpha comes back opaque
    std::vector<uint8_t> png;
    image_t again;
    if (!png_encode(image.pixels.data(), image.width, image.height, &png, &error) || !png_decode(png.data(), png.size(), &again, &error) ||
        again.width != image.width || again.height != image.height) {
        abort();
    }
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        if (again.pixels[i] != (image.pixels[i] | 0xFF000000u)) abort();
    }

    // a webp has the same colors when it is lossless, and always the same alpha
    if (image.pixels.size() > (1u << 14)) return 0;
    const float quality = static_cast<float>(data[0] >> 4) / 15.0f * 100.0f;
    const bool alpha = (data[0] & 8) != 0;
    std::vector<uint8_t> webp;
    if (!webp_encode(image.pixels.data(), image.width, image.height, quality, &webp, &error, alpha ? IMAGE_WITH_ALPHA : IMAGE_WITHOUT_ALPHA) ||
        !webp_decode(webp.data(), webp.size(), &again, &error) || again.width != image.width || again.height != image.height) {
        abort();
    }
    const uint32_t same = quality == 100.0f ? 0xFFFFFFFFu : 0xFF000000u;
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        if (((again.pixels[i] ^ (alpha ? image.pixels[i] : image.pixels[i] | 0xFF000000u)) & same) != 0) abort();
    }
    return 0;
}
