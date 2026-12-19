/**
 * @file
 * @brief OpenRast used as a library: renders a model with its materials into a PNG or PPM image
 *
 *     render_obj model.obj image.png [width height]       (or model.gltf, model.glb)
 *
 * built with the project (OPENRAST_BUILD_EXAMPLES, on by default) or against an installed OpenRast, see
 * examples/consumer/CMakeLists.txt and the README
 */

#include <openrast.hpp>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

/**
 * @return 0 when text isn't a size from 1 to 16384
 */
uint32_t parse_size(const char *text) {
    char *end = nullptr;
    const long value = std::strtol(text, &end, 10);
    return *end == '\0' && value >= 1 && value <= 16384 ? static_cast<uint32_t>(value) : 0;
}

bool ends_with(const std::string &text, const std::string &end) {
    return text.size() >= end.size() && text.compare(text.size() - end.size(), end.size(), end) == 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: %s model.obj|.gltf|.glb image.png [width height]\n", argv[0]);
        return 2;
    }
    const uint32_t width = argc == 5 ? parse_size(argv[3]) : 960;
    const uint32_t height = argc == 5 ? parse_size(argv[4]) : 540;
    if (width == 0 || height == 0) {
        std::fprintf(stderr, "width and height have to be from 1 to 16384\n");
        return 2;
    }

    // the model, its materials and textures: obj, or glTF for names ending in .gltf or .glb
    openrast::mesh_t mesh;
    std::vector<std::string> warnings;
    std::string error;
    if (!openrast::mesh_load(argv[1], &mesh, &warnings, &error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    for (const std::string &warning : warnings) std::fprintf(stderr, "warning: %s\n", warning.c_str());

    // scaled into a unit sphere at the origin, the camera far enough back to see all of it
    const mat4f_t model_matrix = openrast::fit_model_matrix(&mesh);
    openrast::camera_t camera;
    camera.distance = openrast::fit_camera_distance(&camera, static_cast<float>(width) / static_cast<float>(height));

    openrast::FB2 *fb = openrast::create_FB2(width, height);
    openrast::DB *db = openrast::create_DB(width, height);

    openrast::renderer_t renderer(0); // one thread per physical core
    openrast::render_settings_t settings;
    settings.msaa = 4; // smooth edges
    const color_t background = 0xFF202830;
    renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);

    // a .ppm name gets a ppm, anything else a png
    const bool written = ends_with(argv[2], ".ppm") ? openrast::write_ppm_FB2(fb, argv[2])
                                                    : openrast::png_write(argv[2], fb->buffer, fb->width, fb->height, &error);
    openrast::destroy_DB(db);
    openrast::destroy_FB2(fb);
    if (!written) {
        if (error.empty()) error = std::string("could not write ") + argv[2]; // write_ppm_FB2 gives no reason
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    std::printf("OpenRast %s: %zu triangles, %u x %u, wrote %s\n", OPENRAST_VERSION_STRING, mesh.triangle_count(), width, height, argv[2]);
    return 0;
}
