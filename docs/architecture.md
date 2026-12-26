# How OpenRast works

This document follows a model from the `.obj` or glTF file to the finished image: what happens once when it is loaded,
what happens every frame, which file does what and why it is done that way. It is meant for reading the code
alongside; function and file names are given so they can be searched for. The generated API reference
(`make docs`, see the [README](../README.md#documentation)) lists every type and function with its comment.

## Overview

```mermaid
flowchart TD
    subgraph load["Once, when the model is loaded"]
        obj["obj_load()<br/>obj_parser/obj_parser.c"] --> mtl["materials_load()<br/>render/material.cpp"]
        mtl --> img["image_load()<br/>image/*.cpp: PNG, JPEG, WebP, TGA, PNM"]
        img --> mesh["mesh_build()<br/>render/mesh.cpp"]
        obj --> mesh
        gltf["or gltf_load()<br/>gltf/gltf.cpp, gltf/json.cpp"] --> img
        gltf --> mesh
        mesh --> tex["texture_build()<br/>render/texture.cpp: mip levels"]
        tex --> fit["fit_model_matrix(), fit_camera_distance()<br/>render/camera.hpp"]
        pano["hdr_load() or sky_build(): a panorama<br/>image/hdr.cpp, render/sky.cpp"] --> env["environment_from_panorama()<br/>render/environment.cpp: blurred for every roughness"]
        fit --> soft["renderer_t::render_soft_shadows(), again when the light moves<br/>render/soft_*.cpp"]
        env --> soft
    end

    subgraph frame["renderer_t::render_mesh(), every frame: first what is solid, after the background what is see-through"]
        smap["render_shadow_map(): depth seen from the light<br/>same pipeline, depth only"] -.->|shadows| setup
        setup["frame setup: MVP, normal matrix, lights<br/>render/renderer.cpp, renderer_detail.hpp"] --> vtx["vertex stage, 8 at a time<br/>transform_vertices()"]
        vtx --> walk["triangle walk, 8 at a time<br/>walk_triangles(): facing, culling, bounds, clip_triangle()"]
        walk -->|1 thread, few layers| direct["direct_sink_t: draw right away"]
        walk -->|n threads, msaa or many layers| bin["bin_sink_t: sort into 32 / 64 px tiles"]
        bin --> tiles["draw_tile(): every thread its part of the picture"]
        direct --> fill["shade_and_fill(): varyings, shader"]
        tiles --> fill
        tiles -.->|many layers| visible["find_visible(): which triangle can be seen where<br/>render/visible_first.cpp"]
        visible -.-> raster
        fill --> raster["fill_triangle_shaded()<br/>rasterizer/simd/triangle_shaded_avx2.hpp"]
        raster --> shade["shaders<br/>render/shading.hpp, pbr.cpp, texture_sample.hpp"]
        shade -.->|see-through| layers["tile_layers_t: all layers of every pixel<br/>mix_layers(): from the farthest to the nearest<br/>render/layers.hpp, blended.cpp"]
        layers -.-> samples
        shade -.->|msaa| samples[("4 color + depth samples per pixel<br/>msaa_buffers_t")]
        samples -.-> resolve["resolve_samples(): average color, closest depth"]
    end

    fit --> setup
    env -.->|pbr| shade
    soft -.->|pbr| shade
    shade --> fb[("FB2 framebuffer + DB depth buffer<br/>rasterizer/Framebuffer/Framebuffer.hpp")]
    layers -.-> fb
    resolve -.-> fb
    pano -.->|background| behind["renderer_t::render_background()<br/>where no mesh is"]
    soft -.-> behind
    behind -.-> fb
    fb <-.->|pbr| shine["renderer_t::render_glow()<br/>the last step, render/glow.cpp"]
    fb --> png["-png: png_write(), -webp: webp_write()<br/>image/png.cpp, webp_*write.cpp"]
    fb --> ppm["-ppm: write_ppm_FB2()"]
    fb --> gtk["-gtk: cairo draws the buffer<br/>gtkui/ui.cpp"]
    fb --> bench["-bench: run_benchmark()<br/>application.hpp"]
```

## Where things are

| Path | Role |
| --- | --- |
| `src/openrast.hpp` | The header a program that uses the library includes; the library is everything below except `src/main.cpp`, `src/cpu_check.cpp`, `src/application.hpp` and `src/gtkui/` |
| `src/main.cpp` | Command line parsing, creates the buffers and the renderer, starts the window or renders once |
| `src/cpu_check.cpp` | Stops the program with a message on a CPU without AVX2 or FMA, before anything else of it runs. It is compiled for any x86-64 CPU |
| `src/application.hpp` | Application state, `load_model()`, `open_files()`, `rasterize_frame()`, `run_benchmark()` |
| `src/obj_parser/` | Wavefront OBJ parser, written in C |
| `src/gltf/` | glTF 2.0 loader: `.gltf` and `.glb`, their buffers, the node tree and materials, into what the OBJ path gives; skins, morph targets and animations (`gltf_animation.*`); and its JSON parser |
| `src/render/material.*` | MTL parsing, finding texture files on disk, loading them |
| `src/render/image_jobs.hpp` | Decodes and converts the images of a model side by side, for both loaders |
| `src/image/` | Image decoders written from scratch: PNG with its own inflate, JPEG, WebP (`webp_lossy.cpp` for its VP8 frames, `webp_lossless.cpp` for the others and for alpha), TGA, PNM, Radiance `.hdr`; the encoders for PNG with its own deflate and for WebP (`webp_write.cpp`, `webp_lossy_write.cpp` and `webp_lossless_write.cpp`); animated pictures (`image_file.*`); and pictures with alpha (`alpha.*`) |
| `src/render/texture.*`, `texture_sample.hpp` | Mipmapped textures and the AVX2 samplers |
| `src/render/mesh.*` | Turns the parsed model into a render mesh; `mesh_load()` picks the loader by extension |
| `src/render/animation.*`, `animation_detail.hpp` | Models that move: poses from clips, and the mesh in a pose |
| `src/render/camera.hpp` | Orbit camera, view and projection matrices, fitting the model into view |
| `src/render/renderer.*` | `renderer_t`: sets up a frame and picks the policy of the shade mode |
| `src/render/renderer_detail.hpp` | The frame: vertex stage, clipping, binning, tiles, threads, the policies |
| `src/render/renderer_textured*.cpp` | Compile the textured draws, without and with shadows, in parallel with `renderer.cpp` |
| `src/render/lighting.*` | Ambient light, directional lights and the lighting presets |
| `src/render/normal_map.*` | Bump maps (heights) and normal map files into the normal maps the shaders read |
| `src/render/surface_map.*` | Metallic, roughness and occlusion maps into the one image the pbr shader reads; converts specular/glossiness materials |
| `src/render/environment.*`, `environment_sample.hpp` | The light from all around for pbr shading: made from a panorama or a function, blurred for every roughness, and looked up for 8 directions at a time |
| `src/render/panorama.*`, `panorama_sample.hpp` | Panoramas, the pictures of everything around that environments are made from and backgrounds show: computing one, taking the sun out, and looking up 8 directions at a time |
| `src/render/sky.*` | The computed sky, its ground and its sun |
| `src/render/background.*` | What is behind the meshes, in blocks of pixels: the panorama or a color, the ground with the shadows on it, the discs of lights |
| `src/render/pbr.*` | The physically based shader and its table of how much microfacets reflect |
| `src/render/tone.hpp` | Tone mapping: light of any brightness into colors of the screen, and back |
| `src/render/renderer_pbr.cpp` | Compiles the pbr draws, in parallel with `renderer.cpp` |
| `src/render/visible_first.*` | Finds out which triangle can be seen at every pixel of a tile before any of them gets its color |
| `src/render/blended.*`, `layers.hpp` | Glass, smoke and everything else that is see-through: collects the layers of every pixel of a tile, sorts and mixes them |
| `src/render/renderer_blended*.cpp` | Compile the draws of what is see-through, in parallel with `renderer.cpp` |
| `src/render/glow.*` | How bright a pixel really is, kept in its alpha, and the glow around what is too bright for the screen |
| `src/render/srgb.hpp`, `lanes.hpp`, `rays.hpp` | Small AVX2 helpers: screen colors to linear light and back, masks for the last lanes, where pixels look |
| `src/render/shadow_map.*` | Shadow maps: aiming one at the scene from a light |
| `src/render/shadow_filter.*` | Looking a shadow map up for 8 pixels at a time, with edges that get softer the farther away what casts them is |
| `src/render/soft_shadows.*`, `soft_directions.cpp`, `soft_ground.cpp`, `soft_bounces.cpp`, `soft_shadows_detail.hpp` | Soft shadows in the light from all around: on the meshes, where to look at them from, on the ground; and the light that surfaces give each other |
| `src/render/soft_shadows_sample.hpp` | Looking both up for 8 pixels at a time |
| `src/render/shading.hpp` | Lights in view space, Blinn-Phong and the per-pixel shaders |
| `src/render/thread_pool.*` | Persistent worker threads |
| `src/render/tile_shares.*` | Which thread draws which tiles |
| `src/render/cpus.*` | How many CPUs and cores the process may use |
| `src/rasterizer/simd/triangle_shaded_avx2.hpp` | The rasterizer: exact edge functions, depth test, interpolation |
| `src/rasterizer/simd/triangles8.hpp`, `vectors8.hpp` | Facing and pixel bounds of 8 triangles at once, and 8 vectors in and out of the registers |
| `src/rasterizer/simd/lane_collector.hpp` | Putting pixels from several triangles next to each other |
| `src/rasterizer/Framebuffer/` | `FB2` color buffer, `DB` depth buffer, PPM output |
| `src/gtkui/` | The GTK4 window |
| `src/rasterizer/openrast_rasterizer.hpp`, `simd/triangle_avx2.hpp` | The older flat-color path, used for the demo triangles without a model |
| `examples/render_obj.cpp` | The smallest program that renders a model with the library |
| `cmake/` | Templates for the installed CMake package, the pkg-config file and `openrast_version.h` |

## Conventions

| Space | Meaning |
| --- | --- |
| Model space | Coordinates as in the file |
| World space | After the model matrix: `fit_model_matrix()` moves the model's center to the origin and scales it into a sphere of radius 1 |
| View space | Right-handed, the camera looks down −z. Lights that follow the camera are defined here, the others in world space |
| Clip space | After the projection, OpenGL style (`mat4f_perspective()`) |
| NDC | x, y, z in [−1, 1] after dividing by w; z = −1 is the near plane |
| Screen space | Pixels, origin top left, y down. Pixel (x, y) has its center at (x + 0.5, y + 0.5) |
| Texture space | u, v from (0, 0) at the top left of the image to (1, 1) at the bottom right. Beyond that a texture repeats, unless its sampler says something else |

- **Colors** are `uint32_t` in ARGB order (`0xAARRGGBB`), the same layout as Cairo's `ARGB32`, so the window can show the
  framebuffer without converting it. Decoded images use it too.
- **Matrices** (`mat4f_t`) are row major with column vectors: `m[row][col]`, translation in the last column.
- **Depth** is NDC z, stored as float. The depth buffer is cleared to +infinity and a pixel is drawn when it is closer.
- **Front faces** are counter-clockwise in NDC, as in OpenGL.

## Loading a model

This happens in `load_model()`, at the start of the program and whenever a file is dropped onto the window. `open_model()` lets
it work on a state of its own then and only takes over what comes out when nothing went wrong, so a file that can't be read
leaves the model that is there alone. Numbers are always read with a `.` as the decimal point: GTK switches the process to the
system locale, where `strtof` would read `1.5` as 1 with a German one, so the parsers switch their own thread to the C locale
while they run (`uselocale()`).

1. **`obj_load()`** reads positions, texture coordinates, normals, vertex colors (`v x y z r g b`), faces with any
   number of corners and negative indices, `mtllib` and `usemtl`. Invalid or non-finite numbers are rejected. It reads
   the file in blocks of 64 KiB, and numbers like `-12.375` or `1.5e-05` without `strtof()`: up to 2^53 as digits and
   a power of ten up to 10^22 are exact doubles, so one division rounds correctly, and only a double that lands exactly
   halfway between two floats goes to `strtof()`, which also gets everything longer. The corners of all faces end up
   in one array, `obj_model.corners`.
2. **`materials_load()`** parses the MTL files the OBJ names: the diffuse color `Kd`, the texture `map_Kd` (with its
   `-s` and `-o` options), the alpha map `map_d`, the bump or normal map (`norm`, `map_Bump`, `bump`, with `-bm`) and,
   for [pbr shading](#physically-based-shading), what says how metallic and rough the material is and what light it
   gives off. A bump map becomes a normal map right away: a gray one holds heights, and `normal_map_from_heights()`
   takes the slopes between neighbouring texels; a colored one, and any `norm`, is a normal map already and
   `normal_map_from_normals()` only applies `-bm`. `map_d` makes the material a cutout: its image goes into the alpha
   of the texture of `map_Kd` (a white one without `map_Kd`), resized to it by nearest texel, from the channel
   `-imfchan` names, else from the image's own alpha when it has one and from its brightness when it hasn't. Each
   pair of color and alpha image is built once. A `d` below 1, or without a `d` a `Tr` above 0, makes it
   [see-through](#glass-and-smoke) instead (`material_t::blended`), `map_d` then says texel by texel how much. Some programs
   write 1 into `Tr` for solid things, so that alone doesn't make them vanish. Paths written on Windows still resolve: backslashes become slashes
   and every path component is matched without regard to case (`find_file()`). Each texture is decoded by
   `image_load()`, which picks the decoder from the file's first bytes; TGA has no signature and is chosen by the
   `.tga` ending. Images with more than `IMAGE_MAX_PIXELS` pixels (as many as 8192 × 8192) or a side longer than 16384
   are rejected when the header is read, before the pixels are allocated.

   How a material reflects light ends up in its `surface_t`. `Pm` and `Pr` say how metallic and rough it is, but most
   files don't have them. Then the roughness is guessed from the highlight of the older model: a material without one
   (`Ks 0 0 0`, or `illum` 0 or 1) is dull, otherwise the exponent `Ns` gives the roughness whose highlight is about as
   wide, `(2 / (Ns + 2))^(1/4)`; without `Ns` it is 0.5. Blender writes its roughness into `Ns` with a formula of its
   own, so files whose first line names a version of Blender get it back. `map_Pr` and `map_Pm` are put into one image by
   `surface_map_build()`, laid out as in glTF: roughness in green, metallic in blue, and red for occlusion. `Ke` and
   `map_Ke` are the light it gives off.

   The images are the slow part of loading, so they are made last and all side by side: the loader goes through the
   materials, reserves a place in the library for every image it will need (`image_jobs_t`), and then decodes and
   converts them on all threads. Their order, and so the mesh, doesn't depend on the threads. The conversions go
   through 8 texels at a time.

   **glTF files** (`.gltf`, `.glb`) take the place of steps 1 and 2: **`gltf_load()`** fills the same `obj_model` and
   material library, so everything after it works the same for both formats.
   - `json_parse()` (`gltf/json.cpp`) reads the JSON by recursive descent, at most 128 levels deep, with `strtod()` in
     the C locale for the numbers. Objects keep their members sorted by name, so a lookup takes log n steps even in an
     object with a million members; of members with the same name the last one counts. A `.glb` is a header and
     chunks: the JSON, then the binary chunk that buffer 0 without a uri stands for.
   - Buffers come from the binary chunk, a base64 data URI or a file next to the model (percent escapes decoded, found
     with `find_file()` like textures). Before an accessor is read, its offset, count, stride and component type are
     checked against its buffer view and the view against its buffer, so the reads that follow can't leave them;
     sparse accessors replace their elements afterwards, and an accessor without a buffer view is zeros.
   - The nodes of the scene (the one the file names, else the first; without scenes the nodes nobody has as a child;
     without nodes every mesh) are walked with a stack, their transforms multiplied in double. glTF gives every node
     one place in the tree: a node listed again, also one that would close a cycle, is left out there, so the walk
     visits each node once. `EXT_mesh_gpu_instancing` places a mesh once per instance.
   - Every triangle primitive (lists, strips and fans; points and lines are left out) adds its vertices moved into the
     scene: positions by the node's transform, normals by its inverse transpose, which is the cofactor matrix. A
     transform that mirrors turns the triangles inside out, so their corners get swapped. A primitive without normals
     gets one flat normal per triangle, as the glTF specification says; the crease angle doesn't apply to glTF.
   - Texture coordinates get the material's `KHR_texture_transform` (offset, rotation and scale) applied, from the
     set its texture names (`TEXCOORD_n`), then their `v` is flipped to OBJ's, which counts from the bottom.
   - Materials keep their base color (glTF's linear factor turned into the sRGB value the shaders use), its texture
     and the normal map, which `normal_map_from_normals()` gets with its `scale`; for pbr shading also the metallic and
     roughness factors with their texture, occlusion, and the emissive color times `KHR_materials_emissive_strength`.
     Files usually keep occlusion in the red channel of the roughness texture; that image is used as it is then,
     otherwise `surface_map_build()` puts the two together. Each image is decoded once. A material that only has
     `KHR_materials_pbrSpecularGlossiness`, the model of older files, is converted by `metallic_from_specular()`, texel
     by texel when it has textures.
   - `KHR_materials_unlit` makes a material [unlit](#shading). Then its base color is all it has. The rest is there for
     programs that don't know the extension, so those images don't even get decoded.
   - `alphaMode` `MASK` makes a cutout. glTF compares the factor's alpha times the texture's with `alphaCutoff`; the
     shaders only look at the texture, so the factor moves into the cutoff the texture gets (`alphaCutoff / alpha`).
     A material whose factor alone is below the cutoff is see-through everywhere, and its primitives are left out.
   - `alphaMode` `BLEND` makes it [see-through](#glass-and-smoke): how much of what is behind it a place hides is the alpha of
     the factor times that of the texture and that of the vertex color. With a factor of 0 the primitives are left out.
   - Skins, morph targets and animations make the model [move](#models-that-move). A program that doesn't ask for them gets the
     model in the pose the file has it in.
   - The file can't make the loader take more than it may: more than `GLTF_MAX_TRIANGLES` triangles (2^25), three
     times as many vertices, or as many placements of primitives that add none, fail with a reason, since nodes and
     instances can place one mesh again and again.
3. **`mesh_build()`** turns the parsed model into what the renderer draws:
   - Polygons are fan-triangulated.
   - Triangles whose winding disagrees with their neighbours get flipped (`orient_consistently()`): it walks connected pieces
     through shared edges, and every piece keeps the side that most of its area already had. The neighbour across each
     edge is found once for all triangles (`find_neighbours()`): at the smaller end of every edge, the edges there are
     sorted by their other end, and two triangles with the same edge are neighbours; an edge of three or more triangles
     connects none of them.
   - Every corner gets a normal: the one from the file, or the area-weighted average of the faces around it that are
     within the crease angle (60°) of its own face. A cube keeps hard edges, a sphere gets smooth. Where every face
     around a position is within the crease angle of every other one, all corners there share one sum, computed once.
   - Triangles that face away from their normals are then turned around (`turn_to_normals()`), so that back-face culling
     and two-sided lighting agree with the shading. Neighbours whose normals agree at the edge between them are turned
     together or not at all, as is better for most of their area: normals from a file are averages, and where a smooth
     surface has a small fold, a few triangles bend away from them. Turned around on their own they would be lit from
     the wrong side.
   - It finds out which sides of the triangles can be seen at all (`triangle_side_t`). A connected piece is closed when every
     edge belongs to two triangles that run along it in opposite directions and the volume inside is positive, so that the
     front faces point out (`find_closed_pieces()`). When all of them are, the mesh is (`mesh_t::closed`). When only some
     are, or when some materials are one-sided (those of glTF are, unless they say `doubleSided`), every triangle gets its
     own bits in `mesh_t::triangle_sides`. What is the front of a one-sided triangle is what the file says, so the bit
     changes sides with a triangle that was turned around.
   - Corners with the same position, normal, texture coordinate and material are merged into one render vertex.
     Vertices on hard edges, texture seams and material borders are split. With normal maps also where a texture is
     mirrored: there the two sides have tangent frames of opposite handedness, which can't be averaged.
   - What is see-through goes to the end of the triangles (`mesh_t::blended_triangles` says how many they are), so solid
     triangles and these can be drawn separately, and every vertex gets an alpha (`mesh_t::alphas`). A blended material only
     counts when its alpha, a texel of its image or one of its vertices isn't solid: some programs call all materials blended.
     These triangles never count as closed, their back faces show, and the ones that hide less than half of what is behind them
     get `SIDE_NO_SHADOW`.
   - With normal maps every vertex gets a **tangent**: the direction in which u grows, averaged over its triangles by
     area and made perpendicular to its normal, plus the handedness in w. The bitangent, where v grows, is
     `w · cross(normal, tangent)` and is computed per pixel instead of stored.
   - `v` is flipped, because OBJ counts it from the bottom and images are stored from the top row down (the glTF
     loader flipped glTF's to OBJ's before).
   - Per triangle it stores a face normal, a face color, a texture index and which surface it has
     (`triangle_surfaces`, left out when all have the same); per mesh it notes whether every vertex has the same color
     (`uniform_color`), so the shaders can skip interpolating it.
   - If at least one triangle has a texture or a normal map, every image becomes a texture with **`texture_build()`**,
     plus a 1 × 1 white one at index 0 for the triangles without a texture and, with normal maps, a flat 1 × 1 normal
     map at the end for the triangles without one. A texture carries the alpha cutoff of the material that uses it and
     its sampler (`texture_sampler_t`: what it shows past its edges, and whether its texels are squares up close). An
     image that materials use in different ways gets a copy for each of them, and a normal map has no cutoff. Averaging
     thins out the alpha of thin things, so in the smaller levels of a cutout less and less would be solid (smoke has to get
     thinner that way, and keeps it);
     `texture_keep_coverage()` counts the solid texels of level 0 and scales the alpha of every other level so that about
     the same share of it reaches the cutoff, as texture tools do with their "preserve alpha coverage" option.
     Texels that can't be seen have a color too, often black or white, and averages and filters mix it into their neighbours:
     leaves get a dark or a bright fringe that grows with the distance. So where the alpha counts, **`texture_keep_colors()`**
     averages the smaller levels again with every color weighted by its alpha, and then goes back from the smallest level to
     level 0 and gives each texel with an alpha of 0 the color that is next to it in the level below, filtered and
     weighted by alpha as well. Coloring only the next texel would do for bilinear filtering, but the samples of anisotropic
     filtering lie up to 8 texels away from the middle of a pixel. Exact would be to filter colors that are multiplied by their
     alphas and to divide in the shader, which costs every pixel something. Leaves with 12 texels per pixel are 2.5 steps of
     255 away from the truth on average with trilinear filtering, before it was 32 where what can't be seen is black and
     53 where it is white. Maps of what glows and of the surface only get these colors when they are the image of the
     color too, and textures whose alpha nobody looks at keep every bit.
     `texture_build()` builds the mip levels down to 1 × 1 (at most 16) with a 2 × 2 box filter. All levels live in one
     array; `level_offset`, `level_width` and `level_height` hold 16 entries each, so the sampler can look up the level
     of 8 pixels with two AVX2 registers.
4. **`fit_model_matrix()`** and **`fit_camera_distance()`** put the model in a unit sphere at the origin and move the
   camera back until that sphere fits the view.

For programs that use the library, `mesh_load()` does steps 1 to 3 in one call, for either format by the file's
extension; `mesh_load_obj()` reads OBJ whatever the name.

## Models that move

A glTF file can say how its model moves. Clips turn, move and scale the nodes of its tree, and everything below them goes along.
The vertices of a **skin** follow several nodes, its bones, each vertex some of them and more or less. **Morph targets** say
where vertices go when something bends the shape, and by how much of each target is a number that clips change too.

The renderer knows nothing about all this. A mesh is always in one pose, and `renderer_t::pose_mesh()` puts it into another one:

```mermaid
flowchart LR
    file["glTF file"] -- "mesh_load()" --> mesh["mesh_t"] & animation["animation_t"]
    animation -- "animation_rest(),<br>animation_sample()" --> pose["pose_t"]
    pose -- "pose_mesh()" --> mesh
    mesh -- "render_mesh()" --> picture["frame"]
```

**Loading.** With an `animation_t` to fill, `mesh_load()` leaves every vertex where the file has it instead of moving it into the
scene. `mesh_build()` does its work there: which triangles belong together, which way they face, normals and tangents don't depend
on the pose. Then `animation_bind()` keeps the unbent positions, normals and tangents, and ties them to what moves them. Every
primitive a node places is a **part** (`animation_part_t`) with a node, a skin or morph targets. A part has one material, so its
vertices and its triangles stay next to each other in the mesh, also when see-through ones go to the end.
- The nodes are sorted so that parents come before their children. One pass from the first to the last finds where all of them are.
- A vertex keeps its 8 strongest bones (files can name 16), in as few numbers as the part needs: 1, 2, 3, 4 or 8 for each vertex.
  Their weights add up to 1.
- Of a morph target only the vertices that it moves are stored, sorted by their number. A face with 50 expressions costs little
  that way, each of them only moves a few places.
- Something wrong with a skin, a target or a clip only costs the movement. A warning says what is left out, and the model still
  shows.
- When nothing in the file can move, `animation_t` stays empty and the vertices go where they belong, as without asking for it.

**A pose** (`pose_t`) has the translation, rotation and scale of every node and the weights of the morph targets.
`animation_sample()` looks up where a clip has them at some moment. Between two keys values change at once (`STEP`), in a straight
line (`LINEAR`; rotations at an even speed the shorter way around) or along a curve (`CUBICSPLINE`). Several clips can play at
once when they move different things, `animation_together()` says which do. `pose_mix()` gives a pose between two others, from
walking to running for example, and a program can also turn a head or open a door itself.

**The mesh in a pose** (`posing_t`). First the matrices, in double from the top of the tree down, then the vertices and after them
the triangles, 1024 at a time on all threads:
- What only moves with a node gets one matrix. What has bones gets the average of their matrices, by how much the vertex follows
  each of them, computed two columns at a time. Before that the morph targets with a weight other than 0 move its vertices.
- Normals turn with the cofactors of the matrix, here simply the cross products of its columns. They stay at right angles to the
  surface that way, also where bones squeeze or stretch it, and there is no matrix to invert.
- Tangents move like directions in the surface and are made perpendicular to their normal again.
- Face normals of what bends come from the corners where they are now. When the file has no normals the surface is flat, and
  they are also the normals of its vertices. For that every triangle of such a part has three vertices of its own.
- A node or bones that mirror turn a part inside out. Its triangles are wound the other way round then, so that their front is
  still their outside. For a skin the majority of its bones decides.
- What only moves stays as closed as it was, and its back faces can be [left out](#facing-and-culling). What bends can turn inside
  out here and there, so its back faces count as visible, unless the material is one-sided.

The same pose gives the same bits with any number of threads, and the pose at rest gives back exactly the mesh that was loaded.
It takes 0.25 ms on one thread and 0.1 ms on four for the 34,000 vertices of a robot with 18 bones (BrainStem of the glTF
sample models).

**In the program** a model plays its animation in the window, and `-time` picks a moment of it for a picture. The camera and the
floor fit to all of the movement: `fit_model()` looks at up to 64 moments. The shadow map is drawn again for every pose. Soft
shadows take longer than a frame, so there are none while the model moves, and they come back when it stands still.

## A frame

Everything below is `renderer_t::render_mesh()` in `src/render/renderer.cpp`, which uses the parts in
`src/render/renderer_detail.hpp`.

### Setup

`frame_t` collects what the triangle stage needs: the model-view-projection matrix, the normal matrix, the lights
turned into view space (`lights_in_view()`) and half the viewport size; with shadows also the matrices from model space
into the shadow map. The model matrix only scales uniformly and the view only rotates and translates, so the normal
matrix is the upper 3 × 3 of the model-view matrix with the scale divided out; normals stay unit length without a
matrix inverse. A model matrix can also mirror. Then front faces go around the other way on the screen, which
`frame_t::mirrored` remembers, and so does the handedness of the tangents.

### Vertex stage

`transform_vertices()` runs once per vertex, not per triangle corner, 8 vertices at a time, and stores its results in
`render_scratch_t`, which is kept between frames so a frame doesn't allocate:

- An **outcode** from the clip coordinates: one bit for each frustum plane the vertex is outside of, and one for each
  side of the **guard band**, which is four times as far from the center as the screen edges (NDC x, y in [−4, 4]).
- **Screen coordinates**: x and y in pixels, **snapped to 1/16 pixel** (`snap_to_subpixel()`), NDC z for the depth test and
  1 / w for perspective correction. Behind the near plane or outside the guard band x is infinite instead, which tells the next
  step that this triangle has to be clipped.
- **View-space normals**, when the shading mode needs them, and **view-space tangents** for normal maps.
- **Shadow map coordinates**, with shadows: texel x, y and depth as the light sees the vertex (see [Shadows](#shadows)).

With several threads the vertices are transformed in blocks of 4096. Clipping needs the clip coordinates of a few corners once
more and computes them again, one by one, so both ways have to do the same steps in the same order to get the same numbers to
the bit.

### Rejecting and clipping

`walk_triangles()` goes through the triangles in mesh order, 8 at a time (`look8_t`). It loads their 24 corners and finds out for
all of them at once which side is seen, whether that is hidden and which pixels they can cover, see
[below](#facing-and-culling). In a model with many triangles most of them end here: they show their back, or they are so small
that they lie between the centers of the pixels. The others go on one by one.

When one of the 8 has a corner at infinity, or when some vertex of the mesh is beyond the far plane, their outcodes are looked at
one triangle after the other (`walk_one_by_one()`), as are those that are left over at the end:

- If all three vertices are outside the same frustum plane, the triangle can't be visible and is skipped.
- If any vertex is behind the near plane or outside the guard band, `clip_triangle()` clips it in clip space with
  Sutherland-Hodgman against just those planes, carrying the varyings along, and fans the clipped polygon out into
  triangles. It always interpolates from the inside to the outside vertex, so two triangles sharing an edge get
  exactly the same new point and no crack opens between them. It is marked `cold`: only a few triangles per frame get
  there.
- Every other triangle goes straight to the rasterizer, also when it reaches past the screen edge. The rasterizer only
  visits pixels inside the screen anyway, so clipping such triangles would cost time and buy nothing. The guard band
  keeps the coordinates small enough for the exact edge math below; only triangles reaching far outside the screen pay
  for clipping.

Triangles crossing the far plane are not clipped, only those completely beyond it are skipped; the parts beyond it
are drawn. The far plane is at 100 and the model fits in a unit sphere, so this only shows when zooming far out.

### Facing and culling

The area of a triangle says which side is seen. `visible_bounds()` computes it from the snapped corners in double
(`triangle_area_exact()`). On the 1/16 grid that is exact, so the facing is never wrong, even for slivers. For 8 triangles at
once there is only room for floats (`triangle_areas()`), and the product of two of them doesn't always fit into a float. But what
is missing does, and a fused multiply-add gives it exactly. With that added to the difference of the two products the sign is
right however close they are. An area that is off in its last bits says so, and is computed in double when its triangle gets
drawn.

Triangles without area are dropped, and so are those whose side is hidden (`is_hidden()`). In `shade_and_fill()` `facing` is then
+1 or −1 and multiplies the normals, which gives two-sided lighting: an open model seen from inside is lit on the side you see.
It is a multiplication and not a branch because the facing is random from one triangle to the next and a branch would mispredict.

Which sides are hidden is decided once per call (`hide_sides()`). With `CULLING_AUTO` these are the sides one-sided
materials don't have, and the back faces of closed pieces without cutouts, as long as no vertex is in front of the near
plane: then the camera is outside and nothing is cut open. That leaves out about half of the triangles of a closed model
and never opens a pixel. A closed surface covers every pixel as often with front faces as with back faces, and since both
use the same snapped corners and exact edge functions, that holds for every pixel center and every sample too. A few
pixels at outlines do change: where a front and a back face meet, snapping moves the corners a little and their depths
with them, so the back could win. Those single pixels in the wrong color are gone. With `CULLING_ON` every back face
is dropped, whatever is known about it.

`triangle_pixel_bounds()`, or `pixel_bounds8()` for 8 triangles, then finds the pixels whose centers can be inside the triangle,
clamped to the screen or the tile. Tiny triangles often cover no pixel center at all and end here. With MSAA it looks for pixels
with any sample inside, which reach up to 6/16 pixel further.

### Rasterizing

`fill_triangle_shaded()` in `src/rasterizer/simd/triangle_shaded_avx2.hpp` decides for each pixel center whether it
is inside, depth tests it and runs the shader, always for 8 pixels of a row at once.

**Exact edge functions.** A pixel is inside when it is on the inner side of all three edges. The edge function of an
edge from a to b at point p is `(p.x − a.x)·(b.y − a.y) − (p.y − a.y)·(b.x − a.x)` up to sign. With corners snapped to
1/16 pixel and pixel centers at half pixels, every value is a multiple of 1/256, and OpenRast computes it exactly: in
float with one fused multiply-add for triangles up to 255 pixels (the comment on `EXACT_FLOAT_EXTENT` has the
argument), in double for larger ones. Because nothing is rounded, the sign is always right.

**Top-left rule.** A pixel center exactly on an edge belongs to the triangle only if that edge is a top or a left edge
(`setup_edges()`). With exact values this gives every pixel to exactly one of the triangles sharing an edge or a
vertex: no gaps, no pixel drawn twice. That is what "watertight" means in the README, and `tests/test_main.cpp`
checks it on jittered grids and fans around shared vertices.

**Depth first.** Rows are walked in blocks of 8 × 8 pixels. For each row of 8 the coverage mask comes from the three
edge values; then z is interpolated (NDC z is linear in screen space) and compared with the depth buffer. Only pixels
that pass the depth test are shaded.

**Whole blocks.** About half of the box around a big triangle is empty, and most of the rest is far away from its edges. So
for triangles from 48 px, or 16 px with MSAA, `classify_block()` first looks at the four corners of a block of 8 × 8 pixels.
An edge function is linear, so that says on which side of an edge the whole block is, and in double it is exact. A block on
the outer side of an edge is skipped at once. One on the inner side of all three doesn't need the test for every row, which
saves something where edge values are computed in double or for every sample. Frames of boxes, walls and floors take 5 to 19 %
less time that way, together with the tiles such triangles are [left out of](#threads).

**Writing 8 pixels.** Few triangles cover all 8 pixels of a row, the others must stay as they are. AVX2 has stores with
a mask for that, but AMD's CPUs take 12 cycles for one (Zen 3 and Zen 4), Intel's a single one. So `store_lanes()` in
`src/rasterizer/simd/stores.hpp` loads the 8 pixels, exchanges those that passed and writes all of them. That only works
when no other thread uses the pixels next to the triangle, so `fill_triangle_shaded()` gets told which ones belong to
this thread: the tile, or the whole picture. Where the last block of a row would reach out of it, all blocks of the
triangle start further left. Only tiles less than 8 pixels wide, at the right edge of a picture, still need the masks.

**Cutouts.** A shader that declares `CUTOUT` can leave out pixels after the depth test: for a triangle whose texture
is a cutout, `fill_triangle_shaded()` runs its own copy of the pixel loop (`fill_triangle_core()` with `Cut`), which
interpolates the varyings first and asks the shader's `cover()` whether the texture's alpha, filtered like its color
(`alpha_cover()`), reaches the cutoff. Only the pixels it keeps write their depth and get shaded, so a hole leaves the
depth of what is behind it and a surface drawn later still shows through. (With MSAA the test is made
[for every sample](#anti-aliasing-msaa).) The copy is a template, so every other
triangle runs the loop without the test, and a mesh without cutouts runs exactly the code it ran before. Other
triangles get one loop per kind of edge values; a cutout gets a single one for every size (`any_size_edges_t` picks
the fast or the double edge values with a branch per row), which keeps the build from getting much slower. All of
them are exact, so the pixels are the same either way.

**Perspective-correct varyings.** Normals, colors and texture coordinates are linear in 3D, not on the screen. The
rasterizer interpolates 1 / w linearly in screen space, weights every corner by its own 1 / w and divides by the
interpolated value: the same result a GPU gets.

**Exact derivatives.** A texture needs to know how fast its coordinates change from pixel to pixel to pick a mip
level. A GPU takes differences between neighbouring pixels in 2 × 2 quads. OpenRast differentiates the perspective
interpolation analytically instead: each edge value changes by a constant per pixel step, which gives exact
derivatives for every pixel, also at triangle edges and for single pixels. Only shaders that declare `DERIVATIVES`
pay for them.

**Independent of the rectangle.** What a pixel gets never depends on the bounds the triangle was clamped to. That is
why drawing tile by tile gives the same image as drawing the whole screen at once.

### Anti-aliasing (MSAA)

Without anti-aliasing a pixel is either covered or not, depending only on its center, and edges become stairs. With
`render_settings_t::msaa = 4` (`-msaa 4`) the rasterizer instantiates its pixel loop for 4 samples per pixel
(`fill_triangle_shaded<MSAA_SAMPLES>()`), and each sample has its own coverage, depth and color; the pixel gets their
average.

**Sample positions.** `MSAA_SAMPLE_X` / `MSAA_SAMPLE_Y` are the usual rotated grid, (−2, −6), (6, −2), (−6, 2), (2, 6)
in 1/16 pixel from the center: four different rows and columns, so near-horizontal and near-vertical edges both get
four steps. They are on the same 1/16 grid as the snapped corners, so a sample's edge values are multiples of 1/256
just like a pixel center's and are computed exactly the same way. The top-left rule therefore works for every sample
on its own: **watertight per sample**. The float path stays exact because samples reach at most 6/16 pixel past the
center (see the comment on `EXACT_FLOAT_EXTENT`).

**Cheaper edge values.** Up to `OFFSET_EDGES_EXTENT` (160 px) every edge value fits a float exactly, so
`center_offset_edges_t` evaluates the edges once at the pixel center and adds the exact change to each sample; bigger
triangles evaluate each sample on its own (`per_sample_edges_t`). And `classify_block()` takes the corners of the rectangle
around all samples of an 8 × 8 block, so one that is entirely inside needs no per-sample edge values at all. Depth is
interpolated at the pixel center plus a constant per sample, so a sample's depth doesn't depend on which of these ways was
taken. The center can be outside of a triangle, and when that is as thin as a hair the depth there is a huge number of which
rounding leaves little; so a sample is never taken to be nearer than the nearest corner.

**Shaded once per pixel.** Like MSAA on a GPU, the shader runs once for the 8 pixels and its color is stored in every
sample that passed the depth test. It runs at the pixel center when the triangle covers it, so the inside of a triangle
looks exactly like without MSAA, otherwise at the first sample it covers. A GPU would extrapolate to the center
there; for a thin triangle seen at a steep angle, perspective division makes such extrapolated values run off far
outside the triangle's range. Whether that sample is hidden behind something doesn't matter: the color a triangle gives
a pixel is the same whatever has been drawn before.

**Smooth edges of holes.** The holes of a cutout aren't edges of triangles, so coverage per sample says nothing about
them. Testing the texture's alpha once per pixel would keep or drop all 4 samples together and leave the holes with
stairs, and sampling the texture at all 4 made a frame full of cutouts take 1.7 times as long. Instead the texture is
sampled once, at the shading point, but the sampler also gives the slope of the alpha it filtered (`alpha_slope8_t`:
bilinear filtering knows it from the same 4 texels, and mip levels and anisotropic samples blend it like the alpha).
With the derivatives of the texture coordinates that becomes the change of the alpha per pixel on the screen
(`alpha_cover_slope()`), and the rasterizer moves the alpha along it to each sample and compares that with the cutoff.
This costs about 5 % of such a frame. The shading point itself is tested with exactly the alpha it has without MSAA.
With `nearest` filtering the alpha has no slope: texels keep their hard edges.

**Sample planes.** The samples live in `msaa_buffers_t`: 4 color and 4 depth planes indexed like the framebuffer
(32 bytes per pixel), kept by the renderer from call to call. MSAA always draws tile by tile, also with one thread,
because the planes are managed per tile (`tile_samples_t`): a clear only marks every tile as cleared, and switching
from another framebuffer or from drawing without MSAA marks them as copies of fb and db. A tile's planes are written
only when the first triangle reaches it, and only then is it resolved: `resolve_samples()` averages the 4 colors per
channel (rounded to nearest) into fb and writes the closest sample depth into db, for the pixels the tile's triangles
could reach (the whole tile after a clear). Tiles nothing is drawn into never touch their samples, and a tile's
samples stay in the cache from the first triangle to the resolve. Because the
samples are kept, a later call without a clear color draws on top of them, so the edges between meshes drawn in
separate calls are anti-aliased too.

### Shading

A *policy* in `renderer_detail.hpp` (`flat_policy_t`, `smooth_policy_t`, `textured_flat_policy_t`, `textured_smooth_policy_t`,
`normals_policy_t`, `pbr_policy_t`) says which varyings a mode needs per vertex and builds the shader for a triangle. The
shaders are in `src/render/shading.hpp`, the [physically based one](#physically-based-shading) in `src/render/pbr.cpp`. The rasterizer is a template over the shader, so every mode compiles into its own
pixel loop without virtual calls.

- **Lights** (`lighting_t` in `src/render/lighting.hpp`): ambient light plus up to 4 directional lights, each with a
  diffuse and a specular color per channel. A surface gets ambient · color + Σ diffuse · max(n·l, 0) · color +
  Σ specular · max(n·h, 0)^32. The viewer counts as infinitely far away, so the half vector h of a light is the same
  for every pixel. A light either follows the camera (its direction is in view space) or stays in the world; every
  frame `lights_in_view()` turns all of them into view space. The default is one white light from the upper right
  that follows the camera, ambient 0.15, diffuse 0.85, specular 0.35. `light8_t` computes the light for 8 pixels: the
  default case, one light with the same value in every channel, is inlined; any other gets its own loop over the
  lights and channels, kept out of line so it doesn't slow the fill loop of the default case.
- **Flat**: lit once per triangle with the face normal and face color; the shader returns a constant.
- **Smooth**: Blinn-Phong per pixel with the interpolated normal. Instead of normalizing the normal, the two dot
  products are scaled by its inverse length (`_mm256_rsqrt_ps`).
- **Textured**: the texture times the surface color (`Kd`, or the vertex color), lit per triangle or per pixel.
  `texture_sample_trilinear()` takes the mip level from the derivatives: log2 of how many texels one pixel step covers,
  along the screen axis where that is more. It samples the two levels around it bilinearly and blends them. Nearest
  and bilinear filtering are there for comparison. The 8 pixels are next to each other, so nearly always they need the same
  two levels, and none of their texels lies past an edge. Then the size of a level is one number instead of eight, nothing has
  to wrap around, and the texels of the lower row are just one row further on than those of the upper one
  (`blend_in_level()`). All other places go to `blend_around()`, which is right everywhere and gives the same bits.
- **Anisotropic filtering**: a pixel covers an ellipse of the texture, long and thin where the surface is seen at a
  grazing angle. Trilinear picks its level for the long axis and so blurs along the short one too.
  `texture_anisotropy()` measures both axes from the same derivatives and gives the long one N = long / short
  samples, rounded up and at most 16, each from the level of one part of the axis but not smaller than the short
  axis. `texture_sample_anisotropic()` takes N trilinear samples spread evenly along the long axis and averages them.
  The 8 lanes loop as often as the lane with the most samples needs, the others give their extra samples no weight;
  where every lane needs one sample it is the same as trilinear, bit for bit.
- **Samplers**: `texture_sample()` is what the shaders call. Nearly all textures repeat, and for them it is one of the
  functions above, inlined. The others go to `sample_moved()`, out of line: `move_coordinate()` clamps a coordinate or
  folds it back like a mirror, and past the edge texels bilinear filtering takes the same ones again instead of those at
  the other edge. With mirrored coordinates the slope of the alpha changes its sign, so the edges of holes stay smooth.
  Blocky textures move a coordinate to the center of its texel, except on the one pixel around the border to the next
  texel, where it goes from center to center: squares whose edges are as smooth as if every pixel took many samples. Where
  a pixel is wider than a texel nothing moves and it is ordinary filtering.
- **Normal maps** (textured smooth with `NormalMap`, and pbr): the normal map is sampled with the same filter as the texture,
  each channel read as `(value − 128) / 127`, so a flat texel (128, 128, 255) is exactly (0, 0, 1). The new normal is
  `x · tangent + y · bitangent + z · normal` with the interpolated vectors as they are, unnormalized, which is what
  bakers following MikkTSpace expect; the light divides by the length anyway. `x · tangent` comes first and
  `z · normal` last, so a flat texel gives back the interpolated normal bit for bit and the image is the same as
  without the normal map. Seen from behind, the normal, the tangent and the handedness all flip with the facing.
- **Normals**: the view-space normal as a color, without normal maps. For a mesh with cutouts
  `normals_cutout_policy_t` carries the texture coordinates as well, to cut the same holes.
- **Unlit surfaces** (`surface_t::unlit`) look like their base color, with every kind of shading but the normals: pictures
  that have their light already, as those of scans, labels, painted shadows. They run through the same pixel loops as the
  others, only their light is another one: 1 from everywhere, and no lamps (`plain_light()`). Which one it is gets decided
  once per triangle, and only in meshes that have such surfaces (`frame_t::unlit`). In flat shading a mesh without textures
  has one color per triangle, so an unlit one has that too.

`pack_rgb()` clamps the result to [0, 1] and turns NaN into 0 before converting it to bytes, since converting NaN to
an integer is undefined behavior.

### Physically based shading

With `SHADE_PBR` a surface is described by its color, how metallic and how rough it is (`surface_t`, the model of glTF)
and what light it gets by its surroundings. `pbr_policy_t` interpolates the same varyings as smooth shading, but turns the
normals and tangents into the space of the surroundings, which is world space unless `render_settings_t::environment_turn`
turns them around the model, and `pbr_shade()` (`src/render/pbr.cpp`) does the rest for 8 pixels: first from screen colors
to linear light (`srgb.hpp`), at the end back. It is a single function that the pixel loops call, too big to be worth a copy
in each of them. Unlike in smooth shading the viewer isn't infinitely far away, since what a surface mirrors depends on where
exactly it is seen from: the direction to the camera is computed from the position of the pixel.

A triangle of a detailed model covers only one or two of the 8 pixels in a row that the rasterizer looks at, and shading takes
as long for them as for 8. So `pbr_shader_t` doesn't shade them right away. A `pbr_collector_t` puts what is known about them
next to the pixels of the triangles before (`lane_collector_t`), and when it has 8 with the same material, it shades them
together. It writes their colors in the order they came, so where two of them are the same pixel the later one stays, the
closer one. Rows of 8 that a triangle covers completely are still shaded on the spot. Every tile has a collector of its own,
which is empty again before anybody looks at the colors. The picture is the same to the bit, and the 100k triangle knot takes
a bit more than half the time.

- **The material**: what isn't a metal scatters light in its base color and mirrors 4 % of what comes from straight
  ahead, in white. A metal scatters none and mirrors in its base color. Toward grazing angles everything mirrors more,
  up to all of it (Schlick's approximation of Fresnel's formulas). Values between 0 and 1 blend the two.
- **Microfacets**: a rough surface is a landscape of tiny mirrors. How many of them point where is the GGX distribution
  with the width roughness², how many are hidden behind others is Smith's masking function. Light that hits a second one
  on its way out isn't lost; the reflection is scaled up by what the formulas leave out, so a white metal gives back all
  light at any roughness. And what is mirrored can't be scattered as well. Together, no surface gives back more light
  than it gets. How much of evenly bright surroundings a surface mirrors has no closed form: `reflectance_table()` has it
  for 16 view angles times 16 roughnesses, summed up when it is needed for the first time.
- **The environment** (`environment_t`): light comes from all around, and adding it up for every pixel would take
  thousands of directions. That is done once instead. `reflections` has 6 versions of the surroundings, blurred the way
  surfaces with roughness 0, 0.2, 0.4 ... 1 do it when they are seen straight on, and `irradiance` the light that arrives on a
  dull surface for every direction it can face. A pixel then takes the direction its view is mirrored to, reads the two
  versions around its roughness, and once the irradiance for its normal. Multiplying that by the number from the table
  instead of adding up both together is the split sum approximation, which games use too: reflections at grazing angles
  aren't stretched as much as they are in reality.
- **Octahedral maps** (`octahedral_map_t`): both are stored as squares onto which the sphere is folded, up in the middle and
  down in the corners. Finding the texel of a direction takes some additions and one division, no trigonometry and no choice
  between the six sides of a cube. A border of one texel around each version has the texels from across its edges, so
  bilinear filtering works there as everywhere. Texels take 4 bytes: 9 bits per channel and an exponent for all three
  (RGB9E5), enough for the sun and for shadows. Without a map for its roughness a material needs the same versions for all
  pixels, and only one when its roughness is exactly that of a version, as with 0 and 1.
- **Where it comes from**: `environment_studio()` computes three lamps and a room from formulas,
  `environment_from_panorama()` takes a picture of everything around, from a file (`hdr_load()`) or computed (`sky_build()`,
  see [the sky](#the-sky)). The sharp version takes at least 2 × 2 samples per texel, more for big panoramas, so that a sun
  one pixel wide counts too. For the blurred ones every texel adds up 64 × 64 texels of the surroundings, weighted by the
  microfacets; only the narrow lobe of roughness 0.2 takes 256 directions chosen where it is brightest instead, each from a
  smaller version of the light that fits the distance to the next one.
- **Lights**: the directional lights come on top, with the same formulas for one direction, and one can have a shadow. Their
  `diffuse` is linear here: 1 makes a white dull surface that faces them white. They get a roughness of at least 0.045, the
  highlight of a perfect mirror would be a point.
- **Occlusion** maps dim only the light from all around, a lamp is either blocked or not. So do
  [soft shadows](#soft-shadows-and-bounced-light), which are computed instead of painted. Such a map has the small folds and
  soft shadows the big ones, and often both have the same, so the darker one of them counts. What a surface **gives off** is
  added at the end, and lights the surfaces around it as bounced light.
- **Tone mapping**: light has no upper end, a screen has. After the exposure `tone_map()` leaves colors up to about 0.8 as
  they are, so a base color looks like it was chosen, and squeezes everything brighter into what is left, with less and
  less color. It is the PBR neutral tone mapper of the Khronos group.
- **Unlit surfaces** leave all of that out, also the exposure and the tone mapping: the texture times the color, in linear
  light as glTF wants it, and straight to the screen. A texel that isn't filtered comes out as the same byte. They are never
  brighter than the screen, so white ones don't glow, and `-metallic` and `-roughness` don't change them. A mesh that has
  some is drawn with `pbr_shade_some_unlit()`, which asks each time and calls `pbr_shade()` for the others. All other meshes
  go to `pbr_shade()` directly (`pbr_frame_t::shade`).

A white surface in white surroundings has to vanish, whatever its roughness and whether it is a metal or not; the tests check
that along with a second version of the shader in double precision, written from the formulas.

### The sky

`sky_build()` (`src/render/sky.cpp`) computes a clear sky for a direction of the sun: a panorama of the sky and the ground
below it, and the sun as a directional light. The sun isn't in the panorama, only the glow around it, so that it can cast
shadows. The sky is light that the air sends to the eye on the way it went through it, and the way is long: 80 km straight
up, 1000 km at the horizon.

- **What is in the air**: molecules scatter blue light 6 times as much as red. Haze, dust and small drops, scatters all colors
  alike and most of it nearly straight on, which makes the glow around the sun. Ozone, 10 to 40 km up, scatters nothing
  but swallows some green and red, which keeps the sky blue above a sunset. Molecules and haze get thinner with the
  height, and the earth is round, or a low sun would have to come through an endless layer. How much air is between a
  place and the sun has a closed form (`way_out()`, the Chapman function); the ozone is cut into 8 thin layers.
- **Light that is scattered once**: `go()` walks from the eye through the air in up to 32 steps that get longer. At each one
  arrives what the air left of the sunlight, some of it is scattered toward the eye, and some of that gets lost on the rest
  of the way. All pixels of a row look through the air at the same angle and share these steps (`make_ring()`), only the
  side they look to changes how far they are from the sun. The sum is stored for 33 sides, separately for what each
  formula of the scattering angle gets multiplied with, and that one is computed for every pixel: so the glow stays sharp.
- **Light that is scattered more often** is most of what comes from near the horizon, and all that is left after sunset. It
  counts as coming evenly from everywhere, and only depends on the height. `fill_scattered()` works out how much of the
  light at each of 16 heights, and on the ground, gets to each of the others. That is a matrix of 17 × 17, and applying it
  again and again adds up the light that was scattered twice, three times and so on.
- **Haze that lets light pass**: haze turns most light so little that it may as well have gone straight on. About 60 % of
  what it scatters counts as not scattered at all, and the rest as scattered more evenly (delta scaling). Close to the
  horizon, and with a low sun, less of it passes, since a small turn is enough there to leave the haze or hit the ground.
- **Brightness**: from noon to dusk the real sky gets darker by a factor of many thousands, and a camera adapts. A small
  panorama of 64 × 32 comes first, to scale everything so that a white surface facing the sun is exactly 1. The sky after
  sunset gets the same treatment until it is really dark.

The numbers are those of the real atmosphere, none is there to make the colors nicer. The tests compare the result with a
table made by following 400,000 random light paths for each entry through the same air, where nothing is simplified. Without
haze it is 1 % off on average, with the haze of a clear day 2 to 6 %, more the lower the sun is. After sunset it gets worse,
8 % with the sun 1° below the horizon and 23 % at 6°, because then the light isn't the same from everywhere anymore.

### Shadows

A shadow map is the depth of the scene as one directional light sees it. `shadow_map_aim()`
(`src/render/shadow_map.cpp`) points an orthographic view along the light at a sphere that holds everything that
casts shadows (the viewer uses the unit sphere the model is fitted into) and stores the matrix from world space to
texels. `renderer_t::render_shadow_map()` draws meshes into it with the same vertex stage, clipping, binning, threads
and rasterizer as a frame, but with a shader that has no color (`depth_only_shader_t`): the fill loop stops after
the depth test and store. Where several surfaces lie behind each other the nearest come first, see
[Every pixel once](#every-pixel-once). It skips the back faces of closed pieces, unless the near plane of the map cuts through the
mesh. That changes no shadow: a ray from the light enters a closed surface through a front face before it can reach a
back face, so the nearest depth always belongs to a front face. Pieces with cutouts are drawn with both sides, since the
light can come in through a hole, and with `depth_cutout_policy_t`, which cuts the holes into the map (always
trilinear). One-sided materials cast shadows with both sides: what isn't drawn from behind is still in the way of the
light. A depth map only knows light and shadow, nothing in between, so what is see-through casts a full shadow where it hides at
least half of what is behind it, and none elsewhere: its texture has a cutoff for that too.

When `render_settings_t::shadows` is set, the vertex stage gives every vertex 3 more varyings, its texel x, y and
depth in the map. They are affine in world space, so with perspective-correct interpolation they are exact at every
pixel. How much of the light gets to that place is what `shadow8_t` finds out (`src/render/shadow_filter.*`).

The sun is a disc, half a degree wide. Near the edge of a shadow one part of it looks past the thing that casts the
shadow and the rest is hidden, and the farther away that thing is the wider this edge gets: the shadow of a pole is sharp at
its foot and soft at its top. Seen from a pixel the disc (`shadow_map_t::disc`) is the end of a narrow cone. In the map the
cone covers a circle of texels, a small one for things nearby and a big one for those far away. Every texel in it hides the
light or doesn't, and the share of those that don't is the share of the light that arrives (percentage-closer filtering).
Finding the right circle takes two steps:

1. How far away is what hides the light? Every texel in the way gets a circle as big as the cone is at its depth. Those
   whose circle reaches the pixel are counted, the smaller the circle the more, for an average distance.
2. The cone at that distance has one circle for all of them, and in there the open and the blocked texels are counted. Where
   the surface itself comes nearer to the light within the circle, only what is in front of that is in the way.

No circle gets smaller than 1.5 texels, or edges would show the texels as stairs, and texels at its rim count in part, so that
nothing jumps when a pixel moves. Things so close that their circle would be smaller are kept apart from the others: their
share is counted in a circle of exactly that size, the wide circle leaves them out, since nobody knows what is behind them, and
the two results are multiplied. So the foot of a wall stays sharp in the soft shadow of a roof high above it. Without a disc only
that smallest circle is left, and all edges are equally sharp.

Compared with the average of 64 sharp shadows from all over the disc, the light at the edges of the shadow that a knot throws onto
the ground is off by 0.02 on average, where 1 is all of the light. A single circle for everything that is far away is too simple
where things at very different distances hide the light together: for a torus full of holes it is 0.02 to 0.06.

A circle can have a radius of 192 texels, that is more than 100,000 of them. So there are six copies of the map, each with a
quarter of the texels of the one before, and a circle is looked up in the first one in which its radius is at most 7. A
texel of a copy is one of the map and not an average, because halfway between a near and a far thing there is nothing that could
hide any light. Which one it is changes from cell to cell, and together they take every row and every column of the map equally
often, so that a thin wire doesn't fall between them.

**Most pixels aren't near any edge**, and `shadow_search_t` tells them so. It knows for every cell of 8 × 8 texels what is around
it: the nearest and the farthest depth in all circles that a pixel there could have, and two parallel planes with everything
between them that the smallest circle can see. A surface that is tilted against the light is deep, but close to such a plane.
One look at that is enough for about 9 of 10 pixels: nothing is in the way, or everything. `shadow_at_edges()` gets the others.
Most of them only need a look at smaller or bigger cells or at the 4 × 4 texels around them, for all 8 at once, and in the picture
of a knot on a floor 1 of 150 pixels takes the two steps above. All of this is made anew when the map gets another drawing
(`shadow_map_t::drawing`), for 1024 × 1024 texels in about 0.3 ms with 4 threads.

The map stores flat steps where the surface is tilted, so a surface would shadow itself in stripes (shadow acne). Two things
prevent that: the place that is looked up lies 2 texels off the surface, along its normal and on the side that is seen, and the
comparison allows one texel of depth. The texels of the smallest circle are less than 2 texels away, so a flat surface is never in
its own way, however little the light grazes it. A depth bias alone would have to be so large there that shadows come loose from
the objects that cast them (peter panning). Surfaces that are turned away from the light are dark without a look at the map.

The shadow only blocks the light the map was made for: the shaders keep that light apart from the others and
multiply its diffuse and specular terms by how lit the pixel is. In pbr shading only that light is dimmed, what comes
from all around still arrives; the program makes it half as bright beside lights, or shadows could hardly be seen. With
flat shading a triangle's color is computed with and without that light, and each pixel blends between the two. The
policies are templates over whether there are shadows, so a frame without them runs the same code as before.

### Soft shadows and bounced light

A shadow map knows about the light from one direction. The light of the environment comes from all of them, and most
places don't see all of it: not the inside of a fold, not the ground below the model. What they see instead is another
surface, which sends some light of its own color. Both stay the same however the camera moves, so `soft_shadows_t` has
them for the whole scene, and they are only computed again when a mesh or the light moves. `soft_shadows_aim()` prepares
that, `renderer_t::render_soft_shadows()` does it, all at once or a part per frame: while the sun of the viewer moves, the
pictures keep coming, with the soft shadows of a moment ago. A model that moves gets [quick ones](#quick-soft-shadows) for every
frame, and fine ones when it stops.

Five stages (`soft_stage_t`) come one after the other. The first two are in `src/render/soft_shadows.cpp`, with the
directions in `soft_directions.cpp` and the ground in `soft_ground.cpp`, those for the bounced light in `soft_bounces.cpp`:

1. **Places** (`soft_find_places()`). What is stored are the points of a grid, 64 along the longest side of the scene. Only
   those count that a surface looks up, 25,000 for a knot, and each stands for the middle of the places that do, with the
   average of their normals. When surfaces that face different ways look up the same point, a floor and what hangs above it or
   the sides of a corner, up to three groups of them get a place each: in the middle between them there is a light that
   none of them has. Sides of triangles that never get drawn don't look up anything (`hide_sides()`): the backs of glTF's
   one-sided materials and those of closed parts. Other backs come last (`prefer_fronts()`): most models are solid things
   whose triangles only aren't joined everywhere, and in a thin board the inside of the bottom looks up the same points as
   the top. The threads take parts of the triangles and add their pieces up by cells of the grid (`find_users()`), then they
   put together what the parts found, one layer of points each and always in the order of the parts.
2. **Directions** (`soft_add_directions()`). 128 of them, close together where the environment is bright and further apart
   where it is dark. `soft_pick_directions()` cuts the sphere in two where that brings its light closest to the middles of
   both parts, then the part where another cut helps the most, and so on. A direction is the middle of the light in its part
   and stands for all of it, so together they give a surface what the environment does. The sphere consists of rows of cells
   around a slanted axis: around an upright one a whole row of directions would get past the edge of a table at the same time.
   For each direction the scene is drawn into a depth map of 256 × 256 texels, as for a shadow map, and every place looks up
   what is between it and the light. That stands for a cone, not for a ray: 7 looks into the depth map find out how far away
   the things in the way are, which says how wide the cone is there, and 6 more how much of it they cover. So 128 directions
   look like thousands. Depth maps this coarse could make a surface seem to be in its own way, so only what lies above its
   plane counts for the light from its front. Most triangles are smaller than a texel here, `draw_opaque()` tests 8 of them at
   a time.
3. **Sides** (`soft_find_sides()`): what the surfaces in every cell of the grid look like, separately for the six sides they
   can face: a piece of a plane with the average of their colors, the light they give off, and the light of the lamps. The
   triangles are cut exactly at the borders of the cells (`walk_cells()`). The plane ends where the surfaces do, and where
   they only cover a part of it, that share of the rays meets it (`covered_by()`). So a tube that is thinner than a cell
   gives as much light as a thin tube, not as much as the cells it runs through. Unlit surfaces count as dull ones in their
   base color: they give back what light they get, or everything next to them would be too dark. But they give off none,
   though they are as bright in a dark room as in the sun, or a white label would light up the room.
4. **Hits** (`soft_find_hits()`): 64 rays from every place, from cell to cell until they meet a side. Each is followed once,
   the bounces only need to know where it ended. The places of a cube of 3 × 3 × 3 have different rays. A point of the grid
   that sees the back of a surface mostly lies in something, so backs count a tenth of what fronts do. For a place that is
   looked up from behind a surface, as in a lampshade or a pipe, it is the other way around (`counts_for()`).
5. **Bounces** (`soft_bounce()`): every side gives back its color times the light it gets, the places add up what their rays
   bring, and that light goes into the next round. By default there are 4 rounds. Each of them brings about the same share of
   what the one before it brought, so the last one gets multiplied by what an endless row of them would add up to.
   It also takes the average with its neighbors, which have other rays, but not with those inside of a wall. That removes the
   noise that is left of 64 rays, less so where something bright is close.

What is stored of a place isn't one number, since a wall next to it takes light from the surfaces that face it and none from
those that face away. It is the share of the light that gets there for any normal n as `a + b · n`, 4 numbers, fitted to the
average normal and 4 that are tilted by 40° (`soft_fit()`). Several places at one point are joined to 4 numbers that are
right for the normal of each of them (`soft_join()`). That is there twice: weighted by how much light comes from where, which
is right for dull surfaces, and as if it came evenly from everywhere, for what surfaces mirror, where the light from one side
matters. Bounced light has such 4 numbers for red, green and blue. A pixel blends the numbers of the 8 points around it
(`soft_blend()`) and puts its normal in at the end. That gives the same as blending the light at each of the points, so a point
that is bright for surfaces facing up doesn't light up the wall next to it.

- **Looking it up**: `pbr_shade()` knows where in the world a pixel lies, and looks a step of the grid in front of the
  surface, so that points behind it don't count. The other ways of shading have no light from all around, and no use for it.
- **The ground** has two squares of values instead, a fine one around the scene and a wide one with the far ends of the
  shadow, which fade into each other and into the open ground. They don't look around in the depth maps, each value is one look
  into a picture of the whole shadow. In it every texel of the depth map throws a shadow as wide as the cone is where it meets
  the ground (`throw_shadow()`): it goes into one of 7 pictures, each with half as many cells along both axes as the one before,
  or partly into the next one, and then each of them gets added to the finer one before it, blended between its cells. So a
  wide shadow takes no longer than a sharp one, and it has no noise. `render_background()` takes the values away from the ground
  of a panorama. A floor that is a mesh finds them too: triangles that lie on the ground and face up are a part of it, whichever
  mesh they are in. It can lie a bit lower than that, as the program's own does: corners are rounded to 1/16 pixel, so two
  surfaces at the same height would show through each other. Light that comes from below comes from the ground, so there is
  less of it above its shadow. That is why the directions from above come first.
- **Light on the ground** comes from the same sides. 128 × 128 places on it send out rays, and only to the part of what is
  above them that the box around the scene covers: 128 each below the grid, 64 around it. They lie a step of the grid apart
  below the scene and further and further apart beyond that, the last ones infinitely far away, so there is no border to be
  seen.
  Each place takes the average with the 8 around it, which have other rays, and then with those 2 steps away. That takes the
  noise out of the light of thin tubes and small lamps, which only few of the rays hit. In the first one the middle counts
  twice along both axes: then a row of places counts 1 2 2 2 2 2 1 in both together, instead of 1 1 2 1 2 1 1, which would
  leave stripes one place wide. Two things must not get lost in the averages.
  Right next to a lamp the light is another one a step further, so the first average only takes places that are closer than
  what gives the light. And things that stand on the ground have a shadow at their foot, so the second one only takes places
  that are closer than half of the distance to everything they see. Far away the light falls off with the 4th power of the
  distance, and the average of places far apart would be too bright, so it is the average of the light without that falloff.
  A place under a box that stands on the ground only sees the backs of its walls, and counts next to nothing there, so the
  ground is as bright right next to a wall as a step away from it.
  These rays start between the points of the grid and go anywhere, so the cells on their way aren't known beforehand. But
  they all go up, in one of four directions. For each of these every cell knows how far it is free, as the biggest cube
  without a surface that begins there (`soft_free_ways()`), and 8 rays at a time jump from cube to cube (`look_up()`).
- **Light from the ground**: it gives back what it gets from the sides too, from the place a ray meets: as large a part of
  it as the light from the lower half of the environment is of all the light on level ground. The ground of a panorama gets
  as much brighter as it gets more light.
- **The same bits**: threads add up whole numbers, and lists of what they found are put together in the order of the
  triangles. So the result doesn't depend on how many threads there are and how the work is split over frames.

It is not exact. Compared with a path tracer, which follows hundreds of random light paths from every pixel, the light from
around is up to 1.5 % off on average for models that stand in the open, what surfaces give each other about 2 % in rooms with
colored walls and 6 % with a small lamp right below the ceiling, and what they give the ground up to 5 %. The light of a tube
that is only half as wide as a cell can be a fifth too bright there. Folds much smaller than the cells of the grid get no soft
shadow, that is what occlusion maps are for. Where walls without any thickness meet, a little light gets around their edges,
because the light is tested some way off the surface. Deep in a building, where less than a hundredth of the light gets to,
that can be half as much again. A floor on the ground gives back light in the color of the ground, not in its own.

#### Quick soft shadows

What a model needs for every frame of its animation may only take some milliseconds. With `SOFT_SHADOWS_QUICK` the grid has 40
points along the longest side of the scene instead of 64, the depth maps have 128 × 128 texels, the squares of the ground a quarter
of the values, and 32 directions are enough. The parts of the meshes that the threads take in the first stage are smaller, so that
none of them has to wait for another one.

Following the bounced light would take longer than everything else, so there is a guess instead (`soft_guess_bounces()`). It
doesn't ask which surface is in the way at a place, only how much of the view surfaces fill there, which the second stage finds out
on its way. About 1024 pieces, spread evenly over all surfaces, stand for the whole model: their colors, the lamps among them and
the light they get. A surface sees all others as much as they see it, so the average of the light the pieces give back, weighted by
their area and by how much of their view others fill, is what a surface in the way gives on average. The share of it that goes on to
the next bounce is an average of the same kind. Then the light at a place is that average times what is in the way there. The ground
gets the light of the pieces that face down, where they are in its way.

In a closed room whose walls all look the same this is exact. Elsewhere it is about as bright as it should be in folds and below
things, but the light has the same color everywhere. All in all the light on the surfaces of animated models is 7 % off then instead
of 5 %, and that on the ground 2 % instead of 0.8 % (the root of the mean square, compared with rays).

The window and the benchmark compute them for every new pose (`update_soft_shadows()` in `src/application.hpp`). A model that has
stopped keeps the quick ones until the fine ones are done, over several frames. When they take longer than 33 ms for 5 frames in a
row, the window leaves them out as long as the model moves: an animation that stutters would be worse.

### The background

`renderer_t::render_background()` puts a panorama behind the meshes. It comes last and only fills the pixels whose depth
is still infinity, so what is behind a mesh costs nothing. The same tiles and threads draw it. With MSAA a pixel gets one
color for all samples no mesh covers, and is resolved again, so the outlines of the meshes stay smooth.

The direction a pixel looks in grows evenly along a row. `panorama_place()` turns it into two angles, with a polynomial
instead of `atan2()`, and `panorama_at()` blends the 4 pixels of the panorama around that place, 8 pixels of the picture at a
time. Then come the exposure and the tone mapping of pbr shading, without the small step that subtracts the 4 % every surface
mirrors: the sky isn't a surface.

But a sky, or a photo out of focus, hardly changes from one pixel to the next. So `background_block()` (`src/render/background.cpp`)
does blocks of 16 × 16 pixels, and computes only 4 × 4 points of each at first, the outer ones at its edges. Straight lines
between their colors do for the rest, as long as nothing gets lost:

- **The lines fit.** Where the color of a point is more than half a step of the screen's 256 off the line through its
  neighbours, they don't.
- **The points see everything.** They can't lie much farther apart than the pixels of the panorama, and none of the pixels
  around them may be more than a quarter brighter than what they see. Otherwise a lamp could hide between two of them. The
  values of the soft shadows on the ground may not lie closer together than the points either.
- **All pixels get the same from the shadow map.** Shadows can be thinner than a pixel, so every pixel looks for itself there.
- **No edge is close:** neither the horizon nor the disc of a light.

If the colors can't be on lines, the pixels look the panorama up themselves. But their places in it still are, when these
bend by less than 1/32 of its pixels, and that saves the angles. Straight up and down, where all of its columns meet, they
bend more. Then the block gets split into four of 8 × 8, and what doesn't work that way either is done pixel by pixel, like
blocks where a mesh covers nearly everything. Frames with a sky, a studio or a photo behind the model take a quarter less
time than with all pixels computed, and no pixel of the test pictures is more than 1 of 255 off, except for a few at the
edges of lamps a thousand times as bright as what is next to them.

- **The sun** and other lights that have a size (`directional_light_t::disc`) are drawn as discs on top, faded out over one
  pixel at their edge. A disc of 0.5° that gives as much light as the sun does is some 40,000 times as bright as white, and
  tone mapping would turn it white at any time of the day. So it gets no brighter than 8, and a low sun is orange.
- **The ground** (`ground_t`): below the horizon a pixel shows the level ground. Where the view hits it is known, so the
  shadow map can tell whether that place lies in a shadow. How much darker it is there follows from the lights: the part of
  the light on level ground that comes from the one with the shadow is missing (`light_on_level()`), and of the light from
  around the part that [soft shadows](#soft-shadows-and-bounced-light) take. The light of the surfaces around it comes on top
  of that in the same way, so there is a pool of light under a lamp. The panorama itself is infinitely far away at first, its
  ground slides along under the model when the camera moves. With `ground_t::eye`, how high above the ground it was taken, a
  pixel shows what the panorama has in the direction of the place it hits, seen from there, and the ground stays under the
  model. What stands upright in the picture gets laid flat on that ground, which can only be seen close by.
- **A sun in a photo** is a few pixels in the panorama. As a part of the light from all around it lights the model but
  can't cast a shadow, so `panorama_take_sun()` (`src/render/panorama.cpp`) looks for it: it adds up the light of the
  panorama in 18,000 parts about 1.5° wide, takes the strongest, and finds the middle of the light in the circle of 3°
  around it. What is brighter there than the surroundings, the ring around that circle, becomes a directional light, and
  the panorama gets as dark there as the ring. It only counts as a sun when it is small and gives a surface that faces it
  at least a fifth of its light. An overcast sky or a room with big windows has none.
- **Blurred**: `panorama_blur()` makes every pixel the average of a circle, like a lens that is focused on the model,
  with the octahedral maps of the environments. The sun would become a disc still a thousand times as bright as white
  then, with an edge like a staircase, so lights get dimmed to 64 times the average beforehand.
- **A color** instead of a panorama is what `render_plain_background()` draws, for a picture on a page. Where nothing changes the
  light on the ground a pixel gets exactly that color, there is no tone mapping. Shadows are as dark as on any other ground, for
  that only counts what part of the light is missing. Light that surfaces give the ground gets compared with the light that is there
  too, and at night a small lamp would make the page many times as bright. But nobody can tell from a page that it is night. So
  it counts as if there was at least as much light as it takes to make a white thing look white.
  Toward the borders of the picture the shadows can fade away (`ground_t::fade`, `fade_out()`), because the page around it has none:
  soft ones reach far, and even 2 % darker is a line across a white page.

### Glass and smoke

What is behind glass has to be there before the glass can be drawn on top of it. So the program draws a frame in this order:
everything solid (`PARTS_SOLID`), the background, everything see-through (`PARTS_BLENDED`), and the glow. Other programs
have the same choice in `render_settings_t::parts`.

That leaves the see-through things among themselves. Mixing isn't like the depth test, the order matters: smoke in front of
a flame looks different from smoke behind it. The usual way is to sort the triangles, which costs time in every frame and
still goes wrong where they pass through each other. Here every pixel sorts what it has:

1. **Collecting.** The triangles of a tile come in mesh order. Their pixels get the same colors as if they were solid, but
   nothing gets drawn: `tile_layers_t` (`src/render/layers.hpp`) keeps for every pixel each surface as a layer, with its
   color, its alpha and how far away it is, with MSAA for every sample. What is behind something solid isn't even looked at,
   the depth test of the rasterizer is still there. There is only one such buffer per thread, for the tile it is working on,
   so it stays small: room for 8 layers at first, more when a pixel needs them, up to 255. Beyond that the farthest ones are
   left out.
2. **Solid places.** Leaves whose texture only fades at the edges are solid nearly everywhere. Where the alpha is above
   0.999 a pixel writes its depth like solid triangles do, and what comes later and is behind it needs no color and no
   layer. The picture is the same without.
3. **Mixing.** When all triangles of the tile are done, `mix_layers()` sorts the layers of 8 pixels at a time from the
   farthest to the nearest, by exchanging neighbours: there are only a few, and mostly they are in order already. Then each
   one covers what is behind it by its alpha. Of two that are exactly as far away the later one in the mesh is on top.

So triangles can come in any order, also when they cut through each other or are inside of each other, and the picture is
the same with any number of threads.

**Mixing light.** Glass in front of a lamp has to let its light through before the tone mapping: when half of a light 10
times as bright as white gets through, that is still white, not gray. With physically based shading the layers keep how
bright they are in their alpha byte, like pixels do for the [glow](#the-glow), and so do the pixels behind them.
`mix_layers()` turns all colors back into light (`tone_map_back()`), mixes that, and applies the tone mapping once more at
the end. The other shading modes mix the colors of the screen, as they do everything. Some pixels need care:

- Without the glow the pixels behind don't say how bright they are. Then they count as no brighter than white.
- At the edge of a lamp a pixel is the average of the lamp and what is next to it. It says how much light that is, but it is
  darker than something so bright looks. From that comes what share of the pixel the lamp has, and both parts get the glass
  in front of them on their own.
- Pure red, or a white background, isn't what the tone mapping makes of any light. What is left over is added again at the
  end, as much of it as gets through. So a layer that can hardly be seen hardly changes a pixel, whatever color it has.
- A pixel that has nothing see-through in front of it is never touched, and where the nearest layer turns out to be solid
  its color comes out exactly as it went in.
- An unlit layer has a color but no light: white that hides 99 % of what is behind it has to be nearly white, and the tone
  mapping would leave 240 of 255. Its alpha byte is 0, which no other layer of the mesh has then, and what can be seen of it
  is added after the tone mapping, like what is left over of the pixels behind.

**With MSAA** each sample has its own layers, since at an edge some of them are covered and others aren't. Away from the
edges they are all alike, and then the pixel is mixed once for all 4.

**What it isn't**: real glass bends the light, colors it by how thick it is, and mirrors as strongly as if it was solid. An
alpha fades all of a surface evenly, its highlights too. That is what glTF says about `BLEND`, and what most models are made
for.

### The glow

Tone mapping makes light of any brightness fit into a pixel, but then a lamp looks like white paper in the sun. In a camera or
an eye the light of a lamp also gets scattered a bit, and that glow around it is how one sees how bright it is.
`renderer_t::render_glow()` adds it at the end of a frame, to what pbr shading and the background have drawn
(`src/render/glow.cpp`).

- **How bright a pixel is** has to survive until then. The alpha of a pixel is free, so it is 255 as long as the screen can show
  the light, and every step below that means 2^(1/64) times as much light in the brightest channel (`keep_brightness()`). The
  last one is 16 times as bright as white. More doesn't count, or small highlights would flicker when they move. With MSAA a
  pixel gets the average of the light of its samples, not of these bytes, which are logarithms.
- **Which light glows**: all that is above white, in the color the pixel had before the tone mapping (`tone_map_back()`). A
  pixel at the edge of a lamp is a mix of the lamp and what is behind it, so it is darker than a lamp that bright would look.
  By how much says what share of the pixel the lamp has, and with that which color it is.
- **Its shape** is a sum of bell curves, from 0.3 to 12 % of the height of the picture wide, each twice as wide as the one before
  and with two thirds of its light. Wide ones would take forever pixel by pixel. So the light is gathered in a picture with a
  quarter of the width and height, which is halved again and again. On the way back up every size gives its share to the next
  larger one. Each step is a small smooth filter, and many of those after each other are close to a bell curve: there
  are no squares to be seen, and the glow of a lamp hardly changes when it moves by a pixel.
- **Adding it** happens before the tone mapping, as if the light had been there all along: the colors go back to light, get the
  glow, and through the tone mapping again. So a red lamp has a red glow, and only the brightest part of it becomes white.
  Pixels no light gets to aren't touched, and when nothing is too bright, which looking at all pixels tells in 0.2 ms,
  nothing else happens.
- **Threads** share the picture in strips of 32 rows. Some of the light of a strip belongs to a row of texels of the next one.
  It waits in a row of its own until both are done, so all sums come in the same order with any number of threads.

### Pictures with alpha

`-background transparent` writes a PNG or WebP that can be put on any page. No shader knows about it. The program draws the model in
front of black and once more in front of white, and `picture_with_alpha()` (`src/image/alpha.cpp`) looks at the difference: a
pixel that looks the same both times hides the page, and where one is black and the other white there is nothing. In between, at
smooth edges and behind glass, it says how much of the page gets through. So this works for everything the renderer can draw, and
costs a second picture.

- **One alpha for three channels**: red glass lets red light through and no other, but a picture file can't say that. The alpha is
  the average of the three then, and the color is too bright in front of black by as much as it is too dark in front of white.
- **Shadows** on the ground can't be seen in front of black. They come from a third picture, the ground in front of white without the
  model, and count as much as gets through the model there. A gray shadow is black with an alpha. Where surfaces color the
  ground around them, that is light on top of it. On a white page it looks exactly as if it had been drawn there. Browsers mix the
  colors of the screen, not light, so on others the darkest shadows can be up to 25 of 255 brighter or darker.
- **The glow** is light on top of whatever there is, and a file can't say that either. It comes from the picture in front of black
  and is exactly right on a black page. On a white one a real glow couldn't be seen, here it looks like colored mist.

### Threads

`thread_pool_t` keeps its workers alive between frames. The calling thread works as thread 0, and after a job the
workers spin for about 50 to 100 µs before they sleep, because a frame starts several jobs right after each other and
waking a sleeping thread costs tens of microseconds. `parallel_for()` gives every thread an equal share of the items to
begin with, and one that is done goes on with those of the others, so items may take very different time. A single item runs
right away on the calling thread, which saves waking the others and waiting for them. When a job throws, the first
exception is thrown again on the calling thread once all others are done.

With `-threads 0` there is one thread per physical core the process may use (`count_cpus()`): only the CPUs in its
affinity mask count (`taskset`, `docker --cpuset-cpus`), the two threads of a core once, and no more than the CPU time
its control groups allow (`docker --cpus`, `CPUQuota=` of systemd). That last one matters more than it looks: with time
for 2 CPUs and a thread on each of 4, the time is used up after half of every tenth of a second, and then all threads
stand still for the other half. A limit of 2.5 counts as 2 for the same reason.

With one thread and without MSAA, `direct_sink_t` draws every triangle as soon as the walk reaches it, unless
[many of them lie behind each other](#one-thread-with-or-without-tiles). With more threads, or with MSAA:

1. **Vertex stage** in blocks of 4096 vertices on all threads.
2. **Binning**: the triangles are split into consecutive ranges, at least 1024 triangles and at most 4 per thread.
   Each range is walked by one thread, which rejects, clips, leaves out hidden sides and computes bounds as above and then appends the
   triangle's index to the list of every tile it reaches (`bin_sink_t`). For small triangles that is a single one, and its number
   comes from the bounds of 8 triangles at once. Others get into those their bounds touch, without the ones in the corners of a
   big box, which `classify_block()` finds on the outer side of an edge. Clipped triangles are stored with their corners and
   varyings. Tiles are 64 × 64 pixels, or 32 × 32 when several threads would get fewer than 256 of them.
3. **Sharing**: every thread gets a part of the tiles, see [below](#tiles-stay-with-their-thread). Each range remembers
   which tiles it used, so a small mesh costs nothing for the empty ones.
4. **Drawing**: each thread goes through its tiles, clears each one when the call clears, and draws its triangles range by
   range, which is mesh order, and again looks for the pixels of 8 of them at once, now those in the tile. Tiles side by side that
   only have to be cleared are cleared in one go. With MSAA it then
   resolves the tile. When all tiles together got at most 64 triangles (`INLINE_TILE_ENTRIES`), the calling thread
   draws them alone.

So a small mesh in a call of its own, like one object of a scene, doesn't wake the other threads at all: its vertex
stage and its binning are a single item each, and its tiles get drawn by the caller. That keeps the cost of a
`render_mesh()` call for a small mesh about as low as with one thread.

Every pixel ends up as if it had seen the same triangles in the same order as with one thread, and pixels don't depend on the
tile bounds, so the image is bit-for-bit the same with any number of threads. The tests check that for color and depth.
The compiler mustn't spoil it either: from `a * b + c * d` it can make two different fused multiply-adds, and it does so
separately in every copy of a loop, such as those for one thread and for several. So the library is built with
`-ffp-contract=off` and only has the ones that are written down. That costs no time that could be measured.

### Tiles stay with their thread

What a core writes stays in its cache. When another core writes there next, the memory has to come from that cache first, 16
pixels at a time, and waiting for them takes longer than clearing them. In a picture of a simple model there is little more
to do than that. So it matters who draws a tile: `tile_shares_t` gives every thread tiles that follow each other row by row,
and in the next frame the same ones for the most part.

How many it gets depends on how long every tile took in the frame before (`took()`, in cycles of the CPU's clock, all calls
since the last clear together). When a call clears, which is how a frame begins, the shares are made anew so that all of them
take equally long. A model that moves a bit from frame to frame moves them a bit too. They needn't be exact, because a thread
that is done goes on with tiles of the others (`parallel_shares()`). Calls without a clear leave the shares as they are; their
tiles go to the threads that have them, the heaviest first, as there may be only a few. For the first frame, and for programs
that clear on their own, the number of triangles has to do instead of the time.

Before, every tile went to the next free thread, heaviest first. That was just as fair, but three of four tiles had been drawn
by another thread in the frame before, and with 4 threads frames of simple models took up to twice as long.

### Every pixel once

The depth test keeps a triangle from getting colors where something nearer has been drawn before, but not where something
nearer comes later. In the middle of a building most pixels are covered several times, and when the triangles come in any
order a pixel changes its color about twice. The colors are most of the work, with physically based shading above all, but
textures alone take longer than everything else too. So `draw_tile_visible_first()` draws a tile in two steps:

1. **Which triangle can be seen where** (`find_visible()` in `src/render/visible_first.cpp`). It is the pixel loop from
   above with a shader that writes the number of its triangle instead of a color (`tile_owners_t`), for every sample with
   MSAA, and the holes of cutouts are left out here. The triangles come roughly from near to far: `depth_order_t` sorts them
   into 64 ranges by their nearest corners. Then most of those behind others needn't be drawn at all, because `tile_depth_t`
   knows how far away the farthest pixel of every 8 × 8 pixels is, and what is behind that everywhere it could be is left
   out before anything about it is computed. When the tile is full and all that is left lies behind it, it is done.
2. **The colors**, once for every pixel. The triangles that were drawn somewhere come once more, in mesh order, which keeps
   those with the same material together, and each one gets the pixels with its number (`owned_shader_t`).

The picture is the same to the bit as when the triangles are drawn in mesh order, which takes some care:

- Where two triangles are exactly as far away the first one in the mesh has to win, in whatever order they come
  (`wins_tie()`), and what was there before the mesh wins against both.
- Rounding can make a pixel a tiny bit nearer than the nearest corner of its triangle, up to `DEPTH_ERROR`. A triangle only
  counts as hidden when it is behind by more than that.
- With MSAA the color of a triangle in a pixel can't depend on which of its samples are hidden, see
  [there](#anti-aliasing-msaa).

Looking at triangles twice costs something too. A tile that is covered by a single layer takes 1 to 5 % longer that way when its
triangles are big and up to 40 % longer when they are smaller than a pixel. So every tile decides for itself: while the
triangles are sorted into the tiles their areas get added up (`tile_list_t::area`; a triangle that reaches several tiles
covers those that lie inside of it completely, and as large a share of the others as of its bounding box), and when that is
more than 1.2 times the area of the tile and a quarter of a pixel for every triangle, it is drawn in two steps. The numbers
are from the times of single tiles in 22 scenes. They are for physically based shading and textures. Colors that are cheaper
have to be saved more often before that pays: without textures it takes 1.6 times the area of the tile, and 2.2 times when
every triangle has only one color and there are no shadows (`VISIBLE_FIRST` of the policies). Most of all it saves inside of
a building where everything has textures: such a frame of Sponza takes 4 instead of 11 ms with 4 threads.

A [shadow map](#shadows) needs no second step, and the nearest depth is the same in whatever order the triangles come. So its
tiles follow the same rule, but there the triangles just get drawn from near to far (`draw_depth_near_to_far()`), and of most of
those that are hidden not a single pixel gets looked at. That saves the most with cutouts, whose textures have to be read at
every pixel to know whether there is a hole: the shadow map of a building with plants and curtains takes 40 % less time with
4 threads.

### One thread, with or without tiles

Several threads need tiles to share the work. One thread doesn't, and where every pixel is covered once they only cost time: a
knot of many small triangles takes 10 to 20 % longer with them, and its shadow map 30 %. But without tiles there is no telling
what can be seen before all triangles have been drawn, and inside of Sponza a frame takes 2.5 times as long that way. So one thread
guesses which way is quicker before it draws a mesh, for the picture and for every shadow map (`tiles_pay_off()`).

For that a mesh has up to 256 of its triangles as samples, each with the number of triangles it stands for (`mesh_sample()`, part
of `mesh_build()`). Half of them are chosen by area and half by number: only by number they would miss the few large walls and
floors of a building, only by area the thousands of small triangles, which take most of the time in the tiles. A triangle with
more than a sample's share is a sample that only stands for itself. The others take turns in the order of the mesh, at irregular
distances. A model made by a program repeats itself every so many triangles, and every 16th might always lie at the same place of
its rings.

For a frame the samples go the same way as all triangles, with vertices that have been transformed already, and get added to
places of 64 × 64 pixels or more (`guess_sink_t`). One that stands for others doesn't know where they are, only that they are
nearby, so it spreads over a square of 4 times their area. Then the rule from above says for every place how many pixels wouldn't
be shaded in tiles, and that is compared with what the tiles cost: as long as 0.1 pixels for every pixel of a tile, and as long as
1.2 pixels for every triangle, or as 8 in a shadow map, whose pixels are nothing but a depth. These numbers come from the times of
147 pictures and shadow maps of 15 models. The rule gets 98 % of what there is to win in them, and where it takes tiles for nothing
they are at most 4 % slower. The guess takes 2 to 35 µs, and up to 100 µs for Sponza, at most 1.5 % of the time that drawing takes.

Inside of Sponza a frame with smooth shading takes 40 instead of 117 ms at 1920 × 1080, and one with physically based shading and
shadows 53 instead of 129 ms at 1280 × 720. For single models it is 9 to 23 % less where parts of them lie behind others, and
nothing where they don't. Meshes put together without `mesh_build()` have no samples and are drawn right away, until somebody calls
`mesh_sample()` for them.

## Showing the result

- **`-png`** and **`-webp`**: `png_write()` and `webp_write()` encode the framebuffer, see [Image encoders](#image-encoders) below, with
  alpha after `-background transparent`.
- **`-turntable`**: `write_turntable()` draws the frames of an animated picture for `png_animation_t` and `webp_animation_t`. The camera goes around the model, not
  the model around itself: so the light, the shadow map and the soft shadows stay the same, and one frame takes a few milliseconds.
  The frame after the last one would be the first again. For that the animation plays a whole number of times, a bit faster or slower
  when it doesn't fit otherwise.
- **`-ppm`**: `write_ppm_FB2()` writes a binary P6 file.
- **`-gtk`**: `realtime_tick()` runs once per monitor refresh. It turns the camera while the model spins, renders
  when something changed and updates the statistics in the title twice a second. `draw()` wraps the framebuffer in a
  Cairo image surface without copying it, since both use ARGB32. The key `p` writes the frame the window shows with
  `png_write()`.
- **`-bench`**: `run_benchmark()` renders 5 warmup frames and then N frames during one full camera turn and prints
  the frame times. `bench/compare_llvmpipe.cpp` uses the same loop to compare OpenRast with Mesa's llvmpipe, see
  [bench/RESULTS.md](../bench/RESULTS.md).

## Image decoders

All of them are written from scratch and return an `image_t` in ARGB, rows from the top. Errors come back as text,
and running out of memory is caught and reported instead of crashing.

- **PNG** (`png.cpp`, `inflate.cpp`): every color type and bit depth, interlacing, all filters, an own inflate with
  table-driven Huffman decoding. 16 bit samples are rounded to 8.
- **JPEG** (`jpeg.cpp`): baseline, extended and progressive Huffman-coded files; gray, YCbCr, RGB, CMYK and YCCK; any
  whole-number chroma subsampling; restart markers. It produces exactly the pixels libjpeg-turbo does (the tests
  compare 29 files at tolerance 0): the same integer inverse DCT (`islow`), the same "fancy" upsampling and the same
  color conversion tables. The inverse DCT runs in 32 bit AVX2 lanes; `scripts/idct_bound.py` computes the input sizes
  up to which no intermediate value can overflow, and blocks above them take the exact 64 bit path.
- **WebP** (`webp.cpp`): `webp_lossy.cpp` reads key frames of VP8 with every setting they can have, `webp_lossless.cpp` the lossless
  format, which is the alpha of lossy pictures too. The pixels are exactly those of libwebp with its default settings, and it
  refuses the same broken files. The inverse transform, the smoothing at the edges of blocks and the way to RGB use AVX2. Of an
  animation it reads the first frame.
- **TGA** (`image.cpp`): true color, gray and color mapped, raw or run-length encoded, either origin.
- **PNM** (`image.cpp`): P2, P3, P5 and P6 with any maxval.
- **Radiance `.hdr`** (`hdr.cpp`), for environments: a byte for each channel and an exponent they share, run-length encoded
  in the new or the old way or not at all. It becomes an `hdr_image_t`, which keeps that format.

The tests feed them truncated and corrupted files, and the libFuzzer targets (`tests/fuzz/`) feed them random input
under AddressSanitizer and UBSan.

## Image encoders

### PNG

`png_encode()` (`png.cpp`) writes 8 bit RGB, or RGBA with `IMAGE_WITH_ALPHA`. The alpha of the framebuffer normally isn't one, it
says how bright a pixel is, so it is left out unless somebody asks for it. Every row gets the filter
(none, sub, up, average or paeth) whose bytes, read as signed numbers, add up to the least, the heuristic libpng uses:
small numbers compress best. The filter loop has no branches, so the compiler vectorizes it.

`zlib_compress()` (`deflate.cpp`) is a deflate compressor written for it:

- **Matches**: hash chains over 3 bytes, at most 128 candidates per position, 8 bytes compared at a time. One step
  of lazy matching: a match shorter than 32 bytes waits to see whether the next byte starts a longer one. A 3 byte
  match from more than 4096 bytes back is dropped, as zlib does: it costs about as much as three literals.
- **Blocks**: the symbols of up to 64 KiB are cut into blocks where that makes the output smaller. A part is
  either one block or its two halves, each cut the same way, down to 2048 symbols; the cost of a block comes exactly
  from its symbol counts. Image data changes from part to part, and a block's codes can follow it.
- **Codes**: each block gets whichever is smallest of its own Huffman code (lengths limited to 15 bits the way
  miniz does it), the fixed code and storing the bytes.

On rendered frames the files come out about the same size as with libpng and zlib's default level, and
encoding takes about as long. The tests check the output with the decoder of this project, and when it was written it
was checked with Python's zlib and Pillow too.

### WebP, lossy

`lossy_encode()` (`webp_lossy_write.cpp`) writes one key frame of VP8. That format guesses a block of pixels from the ones above and on
the left, and stores what is left as rounded numbers of cosine waves. There are 4 guesses for 16 × 16 pixels, 10 for each 4 × 4 of
them and 4 for the colors, and the encoder decides which are taken and how everything is rounded. The files are so small because it
tries them out:

- **Error plus bits**: every choice costs an error and a number of bits, and one bit is worth an error that grows with the size of the
  steps for the quality. The way with the least sum wins. The bits come from the same odds the file will have. Those depend on what
  is in the picture, so it goes over it twice.
- **Rounding** (`round_best()`): a number isn't rounded to the closest step but looked at together with the ones after it, since a
  zero at the end of a block costs nothing and the number after a small one is cheaper. For the 16 numbers of a block it follows the
  best ways side by side (a trellis).
- **Colors**: there is only one for 2 × 2 pixels, and the decoder spreads them softly over more, so they are sharpened before by about
  what gets lost there. The average color of a block has a rounding error which all next blocks would inherit, a sky would get
  another hue. Blocks next to it make up for it instead.
- **Smoothing**: the decoder smooths the edges of blocks. How strongly is found by smoothing a part of the picture with every
  strength and looking which is closest to the original.
- **Under alpha** an error of a color only shows as much as its pixel covers the page, so it counts times alpha, and squared like all
  errors (`weights_t`): the bits go where something can be seen. What is left of hidden pixels after a guess becomes the average
  of the ones that can be seen, because an edge would take bits. A little of the error counts everywhere, since other blocks get
  guessed from there.
- **Alpha** itself is stored next to it as a lossless picture where only the green changes. But before that it moves a little
  (`move_to_guesses()`): where it is as good as what the decoder will guess, it becomes that, and nothing is left to write. As good
  means off by at most 1 of 255, 2 below quality 80 and 3 below 57, and exactly the same from 95 on. That takes a quarter to 40 %
  of its bytes away. Every tile of 8 × 8 pixels tries the 14 guesses with what each of them makes of the pixels before, all at once,
  one in every byte of a register. Rounding what is left of all pixels to bigger steps would save more, but it draws rings into
  soft shadows. What is invisible or solid stays so.

### WebP, lossless

`lossless_encode()` (`webp_lossless_write.cpp`) writes pixels, places in a cache of colors, and copies of pixels that were there before,
each with the Huffman codes of its part of the picture:

- **What to store** (`find_way()`): the pixels as they are, their difference to a guess from the ones next to them, with or without
  the green subtracted from red and blue, or numbers of colors when there are at most 256. How often every value would be in the
  file says about how many bits that takes. If no way is clearly the best, there is a quick draft of both, with copies and a cache
  of colors, and the smaller one gets written. The guesses, 14 kinds of them, are chosen for every 8 × 8 pixels, and what one
  channel says about another one for every 16 × 16.
- **Copies** (`find_copies()`, `find_tokens()`): hash chains find the longest one for every pixel. The closest pixels have short names
  in the format, so for 40 of them it is known at every pixel how long they stay the same from there on, 8 are looked at together.
  With all of these the cheapest way through the whole picture is computed from its end to its beginning. How many bits something
  costs comes from the round before.
- **Codes** (`find_groups()`): parts of 16 × 16 pixels that have similar values share a code, up to 16 of them. They are sorted into
  groups by how many bits they would take with the code of each.

On ten rendered pictures lossy files are 6 to 12 % smaller than libwebp's (1.6.0, method 4) at the same quality, depending on how
that is measured. Eleven pictures with alpha that look the same on a white page are 42 to 50 % smaller, their colors alone take
half as much. Lossless files are 2 % smaller than libwebp's and 32 % smaller than the PNGs. Every decoder shows the same pixels:
20,000 random files were read by libwebp and by the decoder here. A picture with at most 1024 colors is written both ways, and the
smaller file wins.

### Animations

`png_animation_t` and `webp_animation_t` write pictures that move, what they have in common is in `animated_image_t` (`image_file.cpp`).
Frames are pictures of their own, but of one that isn't the first only the smallest rectangle with all pixels that changed gets into
the file. It waits until there is a frame for every core and compresses them side by side. The number of frames of a PNG and the
size of a WebP are at the beginning of the file, so that is written once more at the end. A frame of a WebP takes a whole number of
milliseconds, so at 30 per second some take 33 and some 34.

## The older flat-color path

`src/rasterizer/openrast_rasterizer.hpp` and `simd/triangle_avx2.hpp` are the first rasterizer of the project: lines,
and triangles in one color, with or without a depth buffer. Without a model the program draws its four demo triangles
with it. The renderer above doesn't use it. `Framebuffer<W, H>` in `Framebuffer.hpp` is a framebuffer whose size is
fixed at compile time; the renderer uses the runtime-sized `FB2` instead.
