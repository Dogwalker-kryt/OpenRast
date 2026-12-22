/**
 * libFuzzer target: a flag byte, then a .gltf or .glb file. It goes through gltf_parse() with a limit of 1 << 16
 * triangles, the mesh through mesh_build(), and fuzz_render() draws it as fuzz_model draws an obj model. Files the
 * glTF names are looked for in a directory that doesn't exist, so only what is inside the input counts: data uris,
 * the binary chunk of a .glb and the images in it. Start it with -dict=tests/fuzz/gltf.dict (make fuzz does).
 * Build and run with `make fuzz FUZZER=gltf`, see the README.
 */
#include "../../src/gltf/gltf.hpp"
#include "../../src/render/mesh.hpp"
#include "fuzz_render.hpp"
#include <string>
#include <vector>

using namespace openrast;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    const uint8_t flags = data[0];

    obj_model model{};
    material_library_t library;
    std::vector<std::string> warnings;
    std::string error;
    const bool parsed = gltf_parse(data + 1, size - 1, "/nonexistent-openrast-fuzz/", &model, &library, &warnings, &error, size_t(1) << 16);
    if (!parsed) {
        obj_free(&model);
        return 0;
    }

    mesh_t mesh;
    const bool built = mesh_build(&model, &library, (flags & 128) ? 0.0f : MESH_DEFAULT_CREASE_ANGLE, &mesh);
    obj_free(&model);
    if (built) fuzz_render(mesh, flags);
    return 0;
}
