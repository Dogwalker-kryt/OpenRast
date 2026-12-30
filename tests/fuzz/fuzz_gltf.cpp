/**
 * libFuzzer target: a flag byte, then a .gltf or .glb file. It goes through gltf_parse() with a limit of 1 << 16
 * triangles, the mesh through mesh_build(), and fuzz_render() draws it as fuzz_model draws an obj model. What moves
 * is drawn at some moment of its clips, with a quarter of the flag bytes it is loaded as if nothing could. Files the
 * glTF names are looked for in a directory that doesn't exist, so only what is inside the input counts: data uris,
 * the binary chunk of a .glb and the images in it. Start it with -dict=tests/fuzz/gltf.dict (make fuzz does).
 * Build and run with `make fuzz FUZZER=gltf`, see the README.
 */
#include "../../src/gltf/gltf.hpp"
#include "../../src/render/animation.hpp"
#include "../../src/render/mesh.hpp"
#include "fuzz_render.hpp"
#include <cstdlib>
#include <string>
#include <vector>

using namespace openrast;

/**
 * @brief puts the mesh where its clips have it at some moment, on two threads and on one: that has to be the same
 */
static void move(const animation_t &animation, const uint8_t flags, mesh_t *mesh) {
    static renderer_t renderer(2);
    pose_t pose = animation_rest(animation);
    for (const size_t clip : animation_together(animation)) {
        animation_sample(animation, clip, animation.clips[clip].duration * static_cast<float>(flags >> 3) / 24.0f, &pose);
    }
    if (flags & 16) pose_mix(&pose, animation_rest(animation), 0.25f);
    mesh_t alone = *mesh;
    renderer.pose_mesh(animation, pose, mesh);
    mesh_pose(animation, pose, &alone);
    if (alone.indexes != mesh->indexes) std::abort();
    for (const uint32_t v : mesh->indexes) {
        if (v >= mesh->positions.size()) std::abort();
    }
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    const uint8_t flags = data[0];

    obj_model model{};
    material_library_t library;
    animation_t animation;
    animation_t *moving = flags % 4 != 0 ? &animation : nullptr;
    std::vector<std::string> warnings;
    std::string error;
    const bool parsed = gltf_parse(data + 1, size - 1, "/nonexistent-openrast-fuzz/", &model, &library, &warnings, &error, size_t(1) << 16, moving);
    if (!parsed) {
        obj_free(&model);
        return 0;
    }

    mesh_t mesh;
    const bool built = mesh_build(&model, &library, (flags & 128) ? 0.0f : MESH_DEFAULT_CREASE_ANGLE, &mesh, moving);
    obj_free(&model);
    if (built && !animation.empty()) move(animation, flags, &mesh);
    if (built) fuzz_render(mesh, flags);
    return 0;
}
