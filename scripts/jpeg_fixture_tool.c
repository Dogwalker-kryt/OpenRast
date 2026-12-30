/*
 * Encodes and decodes jpeg files with the system's libjpeg-turbo, for scripts/gen_image_fixtures.py.
 * The encoder can write what the image libraries in python can't: any sampling factors, component ids and
 * color spaces, scan scripts, restart intervals, arithmetic coding, files without a JFIF or Adobe marker.
 * Not part of the build, the script compiles it: cc jpeg_fixture_tool.c -ljpeg
 *
 *   jpeg_fixture_tool encode <raw> <width> <height> <components> <out.jpg> [key=value ...]
 *       raw holds width * height * components bytes: gray, rgb or cmyk
 *       quality=N            1 to 100, default 75
 *       space=S              color space in the file: ycc, rgb, gray, cmyk or ycck
 *       sampling=HxV,...     sampling factors per component
 *       ids=N,...            component ids
 *       tables=N,...         quantization table per component
 *       q16=1                quantization tables with values above 255, 16 bit in the file
 *       progressive=1        libjpeg's standard progressive scans
 *       scans=S;S;...        scan script, S = c,c,..:ss-se:ah:al with c the component numbers
 *       restart=N            restart interval in MCUs, restart_rows=N in MCU rows
 *       optimize=1           huffman tables made for the image
 *       arithmetic=1         arithmetic coding
 *       jfif=0|1 adobe=0|1   write the marker or not
 *
 *   jpeg_fixture_tool decode <in.jpg> <raw>
 *       writes width, height and components as little endian uint32, then the samples. libjpeg's defaults:
 *       islow dct, fancy upsampling, gray for 1 component, rgb for 3, cmyk as stored for 4
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <jpeglib.h>

#ifndef LIBJPEG_TURBO_VERSION
#error "the expected pixels are those of libjpeg-turbo, other libjpegs round differently"
#endif

static void die(const char *message, const char *detail) {
    fprintf(stderr, "jpeg_fixture_tool: %s %s\n", message, detail ? detail : "");
    exit(1);
}

/* splits "a,b,c" into at most max numbers, returns how many */
static int parse_list(const char *text, int *out, const int max) {
    int count = 0;
    while (*text && count < max) {
        char *end;
        out[count++] = (int)strtol(text, &end, 10);
        if (end == text) die("bad number list", text);
        text = *end == ',' ? end + 1 : end;
    }
    return count;
}

static jpeg_scan_info scans[64];

/* "0,1,2:0-0:0:1;0:1-5:0:2" */
static int parse_scans(const char *text) {
    int count = 0;
    while (*text) {
        if (count == 64) die("too many scans", text);
        jpeg_scan_info *scan = &scans[count++];
        memset(scan, 0, sizeof(*scan));
        char *end;
        do {
            if (scan->comps_in_scan == MAX_COMPS_IN_SCAN) die("too many components in a scan", text);
            scan->component_index[scan->comps_in_scan++] = (int)strtol(text, &end, 10);
            text = end + 1;
        } while (*end == ',');
        if (*end != ':' || sscanf(text, "%d-%d:%d:%d", &scan->Ss, &scan->Se, &scan->Ah, &scan->Al) != 4) die("bad scan", text);
        const char *next = strchr(text, ';');
        text = next ? next + 1 : text + strlen(text);
    }
    return count;
}

static int encode(const int argc, char **argv) {
    if (argc < 7) die("encode needs <raw> <width> <height> <components> <out.jpg>", NULL);
    const int width = atoi(argv[3]);
    const int height = atoi(argv[4]);
    const int components = atoi(argv[5]);
    const size_t size = (size_t)width * height * components;
    unsigned char *pixels = malloc(size);
    FILE *in = fopen(argv[2], "rb");
    if (!pixels || !in || fread(pixels, 1, size, in) != size) die("can't read", argv[2]);
    fclose(in);

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    FILE *out = fopen(argv[6], "wb");
    if (!out) die("can't write", argv[6]);
    jpeg_stdio_dest(&cinfo, out);

    cinfo.image_width = (JDIMENSION)width;
    cinfo.image_height = (JDIMENSION)height;
    cinfo.input_components = components;
    cinfo.in_color_space = components == 1 ? JCS_GRAYSCALE : components == 3 ? JCS_RGB : JCS_CMYK;
    jpeg_set_defaults(&cinfo);

    /* options that reset others first: color space, then quality and tables */
    int quality = 75;
    for (int i = 7; i < argc; ++i) {
        if (strncmp(argv[i], "quality=", 8) == 0) quality = atoi(argv[i] + 8);
        if (strncmp(argv[i], "space=", 6) == 0) {
            const char *s = argv[i] + 6;
            const J_COLOR_SPACE space = strcmp(s, "ycc") == 0    ? JCS_YCbCr
                                        : strcmp(s, "rgb") == 0  ? JCS_RGB
                                        : strcmp(s, "gray") == 0 ? JCS_GRAYSCALE
                                        : strcmp(s, "cmyk") == 0 ? JCS_CMYK
                                        : strcmp(s, "ycck") == 0 ? JCS_YCCK
                                                                 : JCS_UNKNOWN;
            if (space == JCS_UNKNOWN) die("unknown color space", s);
            jpeg_set_colorspace(&cinfo, space);
        }
    }
    jpeg_set_quality(&cinfo, quality, TRUE);

    for (int i = 7; i < argc; ++i) {
        const char *arg = argv[i];
        const char *value = strchr(arg, '=');
        if (!value) die("options are key=value:", arg);
        ++value;
        int list[MAX_COMPONENTS];
        if (strncmp(arg, "quality=", 8) == 0 || strncmp(arg, "space=", 6) == 0) {
            continue;
        } else if (strncmp(arg, "q16=", 4) == 0) {
            unsigned int luma[DCTSIZE2], chroma[DCTSIZE2];
            for (int k = 0; k < DCTSIZE2; ++k) {
                luma[k] = (unsigned int)(200 + 37 * k);
                chroma[k] = (unsigned int)(300 + 61 * k);
            }
            jpeg_add_quant_table(&cinfo, 0, luma, 100, FALSE);
            jpeg_add_quant_table(&cinfo, 1, chroma, 100, FALSE);
        } else if (strncmp(arg, "sampling=", 9) == 0) {
            int n = 0;
            for (const char *s = value; *s && n < cinfo.num_components; ++n) {
                if (sscanf(s, "%dx%d", &cinfo.comp_info[n].h_samp_factor, &cinfo.comp_info[n].v_samp_factor) != 2) die("bad sampling", s);
                const char *comma = strchr(s, ',');
                s = comma ? comma + 1 : s + strlen(s);
            }
        } else if (strncmp(arg, "ids=", 4) == 0) {
            const int n = parse_list(value, list, MAX_COMPONENTS);
            for (int k = 0; k < n && k < cinfo.num_components; ++k) cinfo.comp_info[k].component_id = list[k];
        } else if (strncmp(arg, "tables=", 7) == 0) {
            const int n = parse_list(value, list, MAX_COMPONENTS);
            for (int k = 0; k < n && k < cinfo.num_components; ++k) cinfo.comp_info[k].quant_tbl_no = list[k];
        } else if (strncmp(arg, "progressive=", 12) == 0) {
            if (atoi(value)) jpeg_simple_progression(&cinfo);
        } else if (strncmp(arg, "scans=", 6) == 0) {
            cinfo.num_scans = parse_scans(value);
            cinfo.scan_info = scans;
        } else if (strncmp(arg, "restart=", 8) == 0) {
            cinfo.restart_interval = (unsigned int)atoi(value);
        } else if (strncmp(arg, "restart_rows=", 13) == 0) {
            cinfo.restart_in_rows = atoi(value);
        } else if (strncmp(arg, "optimize=", 9) == 0) {
            cinfo.optimize_coding = atoi(value) != 0;
        } else if (strncmp(arg, "arithmetic=", 11) == 0) {
            cinfo.arith_code = atoi(value) != 0;
        } else if (strncmp(arg, "jfif=", 5) == 0) {
            cinfo.write_JFIF_header = atoi(value) != 0;
        } else if (strncmp(arg, "adobe=", 6) == 0) {
            cinfo.write_Adobe_marker = atoi(value) != 0;
        } else {
            die("unknown option", arg);
        }
    }

    jpeg_start_compress(&cinfo, TRUE);
    while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW row = pixels + (size_t)cinfo.next_scanline * width * components;
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    fclose(out);
    free(pixels);
    return 0;
}

static void put_u32(FILE *f, const uint32_t v) {
    const unsigned char bytes[4] = {(unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    fwrite(bytes, 1, 4, f);
}

static int decode(const int argc, char **argv) {
    if (argc < 4) die("decode needs <in.jpg> <raw>", NULL);
    FILE *in = fopen(argv[2], "rb");
    if (!in) die("can't read", argv[2]);

    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, in);
    jpeg_read_header(&cinfo, TRUE);
    jpeg_start_decompress(&cinfo);

    FILE *out = fopen(argv[3], "wb");
    if (!out) die("can't write", argv[3]);
    put_u32(out, cinfo.output_width);
    put_u32(out, cinfo.output_height);
    put_u32(out, (uint32_t)cinfo.output_components);
    const size_t row_size = (size_t)cinfo.output_width * cinfo.output_components;
    unsigned char *row = malloc(row_size);
    while (cinfo.output_scanline < cinfo.output_height) {
        jpeg_read_scanlines(&cinfo, &row, 1);
        fwrite(row, 1, row_size, out);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    fclose(out);
    fclose(in);
    free(row);
    return 0;
}

int main(const int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "encode") == 0) return encode(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "decode") == 0) return decode(argc, argv);
    die("usage: jpeg_fixture_tool encode <raw> <width> <height> <components> <out.jpg> [key=value ...] | decode <in.jpg> <raw>", NULL);
    return 1;
}
