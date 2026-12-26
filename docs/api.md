# OpenRast API reference

OpenRast renders Wavefront OBJ and glTF 2.0 models on the CPU: one mesh with its materials and textures, a perspective
camera, clipping, a depth buffer and flat, smooth (per-pixel Blinn-Phong), physically based or normal-visualizing shading
with up to 4 colored lights, shadows and the light that surfaces give each other, in front of a computed sky or a
panorama, on all cores with AVX2. This reference lists every type and function with its comment. How they work together,
from the model file to the finished image, is described in
[docs/architecture.md](https://github.com/Dogwalker-kryt/OpenRast/blob/main/docs/architecture.md); building and
running the program in the [README](https://github.com/Dogwalker-kryt/OpenRast#readme).

## Where to start

The C++ names are in namespace `openrast`, which the tables and the text here leave out (see Conventions at the end).

| Task | Look at |
| --- | --- |
| Draw a mesh | `renderer_t` and `renderer_t::render_mesh()` in `render/renderer.hpp`, `render_settings_t` |
| Load a model | `mesh_load()` and `mesh_t` in `render/mesh.hpp`, for `.obj`, `.gltf` and `.glb`; step by step `obj_load()` in `obj_parser/obj_parser.h` and `materials_load()` in `render/material.hpp`, or `gltf_load()` in `gltf/gltf.hpp`, then `mesh_build()` |
| Models that move | `animation_t`, `pose_t`, `animation_sample()` in `render/animation.hpp`, `renderer_t::pose_mesh()` |
| Read JSON | `json_parse()` and `json_t` in `gltf/json.hpp` |
| Place the camera | `camera_t`, `fit_model_matrix()`, `fit_camera_distance()`, `camera_orbit()` in `render/camera.hpp` |
| Color and depth buffers | `FB2`, `DB`, `create_FB2()`, `write_ppm_FB2()` in `rasterizer/Framebuffer/Framebuffer.hpp` |
| Rasterize a triangle yourself | `simd::fill_triangle_shaded()` in `rasterizer/simd/triangle_shaded_avx2.hpp` |
| Lights | `lighting_t`, `directional_light_t`, `lighting_preset()` in `render/lighting.hpp`, `render_settings_t::lighting` |
| Shadows | `shadow_map_t`, `shadow_map_aim()` in `render/shadow_map.hpp`, `renderer_t::render_shadow_map()` |
| Soft shadows, light from other surfaces | `soft_shadows_t`, `soft_shadows_aim()` in `render/soft_shadows.hpp`, `renderer_t::render_soft_shadows()` |
| Physically based shading | `SHADE_PBR`, `render_settings_t::environment`, `render_settings_t::exposure`, `surface_t` in `render/material.hpp`; the shader in `render/pbr.hpp` |
| Light from all around | `environment_load()`, `environment_from_panorama()`, `environment_build()`, `environment_studio()` in `render/environment.hpp` |
| A sky with a sun | `sky_build()` and `sky_t` in `render/sky.hpp` |
| Panoramas | `hdr_load()` in `image/image.hpp`; `panorama_build()`, `panorama_take_sun()`, `panorama_add_disc()`, `panorama_blur()` in `render/panorama.hpp` |
| Something behind the meshes | `renderer_t::render_background()`, `renderer_t::render_plain_background()`, `ground_t` in `render/renderer.hpp` |
| Pictures with alpha | `picture_with_alpha()` in `image/alpha.hpp`, `IMAGE_WITH_ALPHA` |
| A glow around very bright things | `render_settings_t::glow`, `renderer_t::render_glow()` |
| Metallic and roughness maps | `surface_t::surface_map`, `surface_map_build()`, `metallic_from_specular()` in `render/surface_map.hpp` |
| Normal maps | `material_t::normal_image`, `normal_map_from_heights()`, `normal_map_from_normals()` in `render/normal_map.hpp`, `mesh_t::tangents`, `render_settings_t::normal_maps` |
| Hidden sides | `render_settings_t::culling`, `culling_t`, `mesh_t::closed`, `mesh_t::triangle_sides`, `material_t::one_sided` |
| Cutouts | `material_t::alpha_cutoff`, `texture_t::alpha_cutoff`, `texture_keep_colors()`, `texture_keep_coverage()`, `mesh_t::has_cutouts()`, `alpha8_t` from the samplers in `render/texture_sample.hpp` |
| Glass, smoke and what fades | `material_t::blended`, `material_t::alpha`, `render_settings_t::parts`, `mesh_parts_t`, `mesh_t::blended_triangles` |
| Shading | The shaders in `render/shading.hpp` |
| Textures | `texture_t`, `texture_build()` in `render/texture.hpp`, `texture_sample()` and the samplers it is made of in `render/texture_sample.hpp` |
| Past the edges of a texture, pixel art | `texture_sampler_t`: `texture_t::sampler`, and for each texture of a material `material_t::image_sampler`, `normal_sampler`, `surface_sampler` and `emissive_sampler` |
| Decode images | `image_load()`, `image_decode()` and `image_t` in `image/image.hpp`; `hdr_decode()` and `hdr_image_t` for `.hdr` files |
| Write images | `png_write()`, `png_encode()` in `image/image.hpp`; `write_ppm_FB2()` |
| Threads | `thread_pool_t` in `render/thread_pool.hpp`, `count_cpus()` in `render/cpus.hpp` |

## Rendering a model to a PNG file

This is what the program does for `openrast model.obj -w 1920 -h 1080 -png model.png`, without the logging.
`openrast.hpp` includes everything that takes:

```cpp
#include <openrast.hpp>

bool render_to_png(const char *model_path, const char *png_path, std::string *error) {
    // reading the file, its materials and textures, and mesh_build() in one call
    openrast::mesh_t mesh;
    std::vector<std::string> warnings; // textures that could not be loaded, unknown materials, ...
    if (!openrast::mesh_load(model_path, &mesh, &warnings, error)) return false;

    // the model in a unit sphere at the origin, the camera far enough back to see all of it
    const mat4f_t model_matrix = openrast::fit_model_matrix(&mesh);
    openrast::camera_t camera;
    camera.distance = openrast::fit_camera_distance(&camera, 1920.0f / 1080.0f);

    openrast::FB2 *fb = openrast::create_FB2(1920, 1080);
    openrast::DB *db = openrast::create_DB(1920, 1080);
    openrast::renderer_t renderer(0);     // one thread per physical core
    openrast::render_settings_t settings; // smooth shading, trilinear filtering
    settings.msaa = 4;                    // smooth edges
    const color_t background = openrast::BLACK;
    renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);

    const bool written = openrast::png_write(png_path, fb->buffer, fb->width, fb->height, error);
    openrast::destroy_DB(db);
    openrast::destroy_FB2(fb);
    return written;
}
```

`examples/render_obj.cpp` is the same as a complete program. To build it, link `openrast::core` in CMake (after
`add_subdirectory()`, `FetchContent` or `find_package(openrast)`) or use `pkg-config --cflags --libs openrast`; the
README's "Use as a library" shows all three. Code that includes the headers needs AVX2 and FMA (`-mavx2 -mfma`), both
ways add them. The version is in `openrast_version.h`: `OPENRAST_VERSION_MAJOR`, `OPENRAST_VERSION_MINOR`,
`OPENRAST_VERSION_PATCH` and `OPENRAST_VERSION_STRING`.

`mesh_load()` does the steps of loading a model in one call and picks the format by the file's extension:
`.gltf` and `.glb` are glTF 2.0, everything else Wavefront OBJ (`mesh_load_obj()` reads OBJ whatever the name). To
change something in between, for example the materials or the crease angle, call them yourself: for OBJ `obj_load()`
(on failure `obj_model::error` says why) and `materials_load()`, for glTF `gltf_load()`, which fills the same
`obj_model` and `material_library_t` with the triangles of the scene, then `mesh_build()` and `obj_free()`.
`gltf_parse()` reads a glTF file that is already in memory.

Several meshes go into one image with several `render_mesh()` calls: the first with a clear color, the others with
`nullptr`. A call for a small mesh costs about as much as with one thread, the other threads only start when there is
enough to draw. With MSAA the renderer keeps its samples between those calls, so the edges between the meshes are smooth too;
draw into `fb` yourself only after the last call, because the renderer can't see such changes.

## Models that move

`mesh_load()` also reads what moves in a glTF file when it gets an `animation_t`: the nodes, skins and morph targets, and the
clips the model can play. The mesh is always in one pose. `renderer_t::pose_mesh()` puts it into another one:

```cpp
openrast::mesh_t mesh;
openrast::animation_t animation;
if (!openrast::mesh_load("fox.glb", &mesh, &warnings, &error, &animation)) return false;
const size_t walk = animation.find_clip("Walk"); // animation.clips.size() when there is none

// for every frame
openrast::pose_t pose = openrast::animation_rest(animation);
if (walk < animation.clips.size()) {
    openrast::animation_sample(animation, walk, std::fmod(seconds, animation.clips[walk].duration), &pose);
}
renderer.pose_mesh(animation, pose, &mesh);
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
```

- A `pose_t` is only numbers, so a program can change them before it uses them: `pose.nodes[animation.find_node("head")].rotation`
  turns a head (`find_node()` gives `ANIMATION_NONE` when there is no such node), and `pose.weights` says how much of each morph
  target there is, from `animation_node_t::first_weight` on for the node that has them.
- `pose_mix()` goes from one pose to another, for example in half a second from walking to running: sample both clips, then
  mix with a share that grows from 0 to 1.
- Clips that move different things can be sampled into one pose one after the other. `animation_together()` lists the ones that
  don't get in each other's way.
- A model without anything that moves leaves the animation empty (`animation_t::empty()`), then `pose_mesh()` changes nothing.
- Fit the camera once, not to every pose, or the model seems to stand still while everything else moves.
  `fit_model_matrix()` takes the pose the mesh is in at that moment.
- Shadow maps and soft shadows show the pose they were made with. Do both again after `pose_mesh()`, soft shadows with
  `SOFT_SHADOWS_QUICK`, see below.
- To see a model twice in different poses, pose it, draw it, and do both again: `render_mesh()` is done with the mesh when it
  returns. A copy of the mesh works with the same `animation_t` too.

## Lights and shadows

`render_settings_t::lighting` holds the ambient light and up to `MAX_LIGHTS` (4) directional lights. A light either
follows the camera, with its direction in view space (x right, y up, z toward the viewer), or stays in the world.
`lighting_preset()` gives the viewer's presets. Shadows need a `shadow_map_t`: aim it at a sphere around everything
that casts shadows, draw those meshes into it, then hand it to `render_mesh()`:

```cpp
openrast::render_settings_t settings;
settings.lighting.ambient = {0.2f, 0.2f, 0.25f};
settings.lighting.count = 2;
settings.lighting.lights[0].direction = {0.4f, 1.0f, 0.3f};  // world space: high up, a bit to the right
settings.lighting.lights[0].follow_camera = false;
settings.lighting.lights[1].direction = {-1.0f, 0.2f, 0.5f}; // view space: from the left of the viewer
settings.lighting.lights[1].diffuse = {0.2f, 0.25f, 0.4f};   // a weak blue fill light without a highlight
settings.lighting.lights[1].specular = {0.0f, 0.0f, 0.0f};

openrast::shadow_map_t shadow_map; // keep it, it reuses its memory
if (openrast::shadow_map_aim(&shadow_map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 1024)) {
    renderer.render_shadow_map(&shadow_map, &mesh, &model_matrix); // once for every mesh that casts shadows
    settings.shadows = &shadow_map;
}
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
renderer.render_mesh(fb, db, &floor, &floor_matrix, &camera, &settings, nullptr); // receives them too
```

Only the light the map was aimed with casts shadows, in every shading mode but normals. The map can be kept between frames
while that light stays in the world and the meshes that cast shadows don't move; aim it again (which empties it) and
redraw it when they do, or when the light follows the camera and the camera moves. A map with as many texels per side
as the shorter side of the image has pixels is enough when the sphere about fills the view.

The edges of shadows get softer the farther away what casts them is when the light has a size: `directional_light_t::disc`, the
radius of its disc in the sky in radians. `SUN_DISC` is that of the sun, a lamp in a studio is more like 0.05. The map takes it
over when it is aimed, and `shadow_map_t::disc` can be changed at any time after that without drawing the map again. With 0, the
default, all edges are equally sharp:

```cpp
settings.lighting.lights[0].disc = openrast::SUN_DISC; // before shadow_map_aim()
```

The renderer keeps some tables about the map and makes them again when `render_shadow_map()` has drawn into it. When you write to
`shadow_map_t::depth` yourself, set `shadow_map_t::drawing` to 0.

## Physically based shading

`SHADE_PBR` lights a mesh from all around, by an `environment_t`. `render_settings_t` starts with one directional light;
turn it off when the environment is to be the only light:

```cpp
openrast::render_settings_t settings;
settings.shade = openrast::SHADE_PBR;
settings.lighting = openrast::lighting_preset(openrast::LIGHTING_NONE);

openrast::environment_t sky; // the settings point to it: it has to live as long as frames are drawn with it
std::string error;
if (openrast::environment_load("sky.hdr", &sky, &error)) settings.environment = &sky; // else a built-in photo studio
settings.exposure = 1.5f; // all light times this
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
```

Directional lights come on top of the environment. Their `diffuse` is linear light, 1 makes a white surface that faces them
white; `specular` and the ambient light aren't used. An environment as bright as the built-in one hides a light's shadow, so
make it darker next to them: the program sets `environment_brightness` to 0.5.

`environment_build()` makes an environment from any function that says how much light comes from a direction, a room with
one lamp for example:

```cpp
const openrast::environment_t room = openrast::environment_build([](const vec3f_t direction) -> vec3f_t {
    const vec3f_t lamp = {0.48f, 0.8f, 0.36f};                                 // where it is, length 1
    if (vec3f_dot(direction, lamp) > 0.95f) return {12.0f, 11.0f, 9.0f};
    if (direction.y < -0.3f) return {0.1f, 0.08f, 0.06f};                      // the floor
    return {0.3f, 0.3f, 0.3f};
});
```

What a surface is made of is in `material_t::surface`; both loaders fill it in from the file, and it can be changed or set
before `mesh_build()`:

```cpp
openrast::material_t &gold = library.materials[0];
gold.diffuse = {1.0f, 0.89f, 0.61f}; // the color of a metal is the color it mirrors
gold.surface.metallic = 1.0f;        // 0: plastic, wood, stone, ...
gold.surface.roughness = 0.2f;       // 0: polished, 1: dull
```

Textures for it go into the library like a normal map: `surface_t::surface_map` is an image whose green channel is multiplied
with the roughness, its blue one with how metallic it is, and its red one says how much light from all around gets there;
`surface_map_build()` puts one together from separate images. `surface_t::emissive_map` is a color, times `emissive`. In the
built mesh the surfaces are in `mesh_t::surfaces`, and can still be changed between frames.

`surface_t::unlit` is for pictures that have their light already, scans for example, and for labels and painted shadows. Such a
surface has exactly the colors of its texture, times `diffuse`, whatever light there is, and that with flat and smooth shading
too: no shadows on it, no highlights, no exposure and no tone mapping. It still casts shadows, and gives back light to the
surfaces around it. The glTF loader sets it for materials with `KHR_materials_unlit`.

## Soft shadows and bounced light

An environment lights every place as if nothing else was there. `soft_shadows_t` knows how much of that light gets to the
places of a scene, and how much the surfaces there give each other instead. It is computed for a list of meshes with their
matrices, and then holds for every camera, until a mesh or the light moves:

```cpp
const openrast::placed_mesh_t scene[] = {{&mesh, model_matrix}, {&floor, floor_matrix}};
openrast::soft_shadows_t soft; // the settings point to it: it has to live as long as frames are drawn with it
if (openrast::soft_shadows_aim(&soft, scene, 2, -0.6f, settings)) { // the ground is at y = -0.6
    renderer.render_soft_shadows(&soft);
    settings.soft_shadows = &soft;
}
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
renderer.render_mesh(fb, db, &floor, &floor_matrix, &camera, &settings, nullptr);
```

The settings say where the light comes from: `environment`, `environment_brightness`, `environment_turn` and `lighting`
have to be there already, and `shadows` with its map drawn, since light that is blocked can't go on to other surfaces.
What lights that follow the camera shine on gives nothing to others. The `culling` should be the one of the frames: sides of
triangles that it leaves out don't get any light of their own. The ground is the one `render_background()` draws, or a
floor among the meshes; without one it is `-INFINITY`. It gets shadows and light from the meshes, and gives light back in the
color of the ground in the environment. Two more arguments say from how many directions the scene is looked at (128), and how
often light goes on from surface to surface (4, 0 for soft shadows alone).

It takes a fraction of a second. A window can do a part of it per frame instead, `render_soft_shadows(&soft, 8)` for
example, until that returns true; before that they don't show. To keep the old ones in the meantime, aim another
`soft_shadows_t` and swap the two when it is done. Only `SHADE_PBR` and `render_background()` use them.

A model that moves can't wait that long. `SOFT_SHADOWS_QUICK` as the last argument gives it new ones for every frame, in 2 to
15 ms on 4 cores for models with up to 170,000 triangles:

```cpp
renderer.pose_mesh(animation, pose, &mesh);
renderer.render_shadow_map(&shadow_map, &mesh, &model_matrix); // aimed before
openrast::soft_shadows_aim(&soft, scene, 2, -0.6f, settings, openrast::SOFT_SHADOWS_QUICK_DIRECTIONS, openrast::SOFT_SHADOWS_BOUNCES,
                           openrast::SOFT_SHADOWS_QUICK);
renderer.render_soft_shadows(&soft);
```

The grid is coarser then, and how much light surfaces give each other is only a guess: what is in the way of the light from all
around gives back the same light everywhere, as much as all surfaces do on average. So folds are about as bright as they should
be, but a red wall doesn't make the white one next to it reddish. When the model stops, fine ones can take their place.

## Sky and background

`sky_build()` computes a clear sky with the ground below it as a panorama, and the sun as a light that goes with it. The
panorama is needed twice: the environment is made from it, and `render_background()` shows it behind the meshes, on whose
ground the model can stand:

```cpp
const openrast::sky_t sky = openrast::sky_build({0.6f, 0.4f, 0.7f}); // toward the sun, y is up
const openrast::environment_t environment = openrast::environment_from_panorama(sky.panorama, 256);

openrast::render_settings_t settings;
settings.shade = openrast::SHADE_PBR;
settings.environment = &environment;
settings.lighting.count = 1;
settings.lighting.lights[0] = sky.sun;
openrast::shadow_map_t shadow_map;
if (openrast::shadow_map_aim(&shadow_map, settings.lighting, 0, camera, {0.0f, 0.0f, 0.0f}, 1.0f, 1024)) {
    renderer.render_shadow_map(&shadow_map, &mesh, &model_matrix);
    settings.shadows = &shadow_map;
}
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);

openrast::ground_t ground;
ground.height = -0.6f; // where the lowest point of the model is
renderer.render_background(fb, db, &sky.panorama, &camera, &settings, &ground); // after the last mesh
```

Without a ground (`nullptr`) the panorama is just far away. It works behind meshes with any shading. A photo is a panorama
too when it shows everything around, 360° wide and 180° high, and is stored as a Radiance `.hdr` file. `panorama_take_sun()`
gets the sun out of it, if there is one, so that it casts shadows:

```cpp
openrast::hdr_image_t photo;
if (!openrast::hdr_load("photo.hdr", &photo, &error)) return false;
openrast::hdr_image_t surroundings = photo; // the photo keeps its sun, the light from all around must not have it twice
openrast::directional_light_t sun;
float sun_size = 0.0f;
if (openrast::panorama_take_sun(&surroundings, &sun)) {
    sun_size = sun.disc; // for the edges of its shadows: shadow_map.disc = sun_size, after shadow_map_aim()
    sun.disc = 0.0f;     // render_background() doesn't have to draw it, the photo shows it already
    settings.lighting.lights[0] = sun;
}
const openrast::environment_t environment = openrast::environment_from_panorama(surroundings);
ground.eye = 3.0f; // how far above the ground it was taken, compared to the size of the model
```

`render_settings_t::environment_turn` turns the panorama with its light around the model. A light in `lighting` doesn't
turn with it, turn its direction the same way with `mat4f_rotate_y()`. `panorama_blur()` makes a panorama look out of focus,
`panorama_add_disc()` puts the sun of a computed sky into it first, and `panorama_build()` makes one from any function, as
`environment_build()` does for the light alone.

## Glow

Lamps, the sun and what mirrors them are brighter than anything a screen can show. In a camera or an eye some of that light
gets onto what is around them in the picture. `render_glow()` does that, last in a frame, for everything `SHADE_PBR` and
`render_background()` have drawn with `render_settings_t::glow` above 0:

```cpp
settings.glow = 0.2f; // a fifth of the light that is too bright, as the program does it. 0, the default, is no glow
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
renderer.render_background(fb, db, &sky.panorama, &camera, &settings, &ground);
renderer.render_glow(fb, &settings);
```

Until then the pixels remember how bright they are in the byte that is their alpha otherwise, it isn't 255 where something is
too bright. Things that are to glow need a `surface_t::emissive` well above 1, a lamp about 4 to 10. In an MTL file that is
`Ke`, in a glTF file it takes `KHR_materials_emissive_strength`.

## Pictures for a page

With `render_plain_background()` a color takes the place of the panorama. All that can be seen of the ground then are the shadows on
it and the light of the surfaces around there, so the model stands on white paper, or on whatever color the page has:

```cpp
const color_t white = openrast::WHITE;
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &white);
renderer.render_plain_background(fb, db, white, &camera, &settings, &ground);
```

Shadows that reach the borders end there, and on a white page around the picture that can be seen. With `ground.fade = 0.15f` they
fade away on the way there, on 15 % of the picture's shorter side.

A picture for a page that isn't known yet needs alpha. The renderer has no idea of that, but it can draw the model in front of
white and in front of black: a pixel that looks the same in both hides the page, and where one is white and the other black there is
nothing. `picture_with_alpha()` makes one picture out of the two. The shadows come from another one that shows only the ground, and
the glow from the one in front of black:

```cpp
const auto copy = [&] { return std::vector<uint32_t>(fb->buffer, fb->buffer + size_t{width} * height); };
const color_t black = openrast::BLACK;
const openrast::mesh_t nothing;

renderer.render_mesh(fb, db, &nothing, &model_matrix, &camera, &settings, &white);
renderer.render_plain_background(fb, db, white, &camera, &settings, &ground);
const std::vector<uint32_t> shadows = copy();
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &white);
const std::vector<uint32_t> on_white = copy();
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &black);
const std::vector<uint32_t> on_black = copy();
renderer.render_glow(fb, &settings);

openrast::alpha_pictures_t pictures;
pictures.on_black = on_black.data();
pictures.on_white = on_white.data();
pictures.shadows = shadows.data(); // leave out what the scene doesn't have
pictures.glowing = fb->buffer;
openrast::picture_with_alpha(pictures, size_t{width} * height, fb->buffer);
if (!openrast::png_write("model.png", fb->buffer, width, height, &error, openrast::IMAGE_WITH_ALPHA)) return false;
```

`webp_write()` makes much smaller files. It wants to know how good they have to look, from 0 to 100, which is lossless:

```cpp
if (!openrast::webp_write("model.webp", fb->buffer, width, height, 85, &error, openrast::IMAGE_WITH_ALPHA)) return false;
```

### Animated ones

`webp_animation_t` writes a picture that moves, frame by frame, and browsers play it on and on. This one goes once around the model:

```cpp
openrast::webp_animation_t webp;
if (!webp.open("model.webp", width, height, 25, 85, &error)) return false; // 25 frames per second, quality 85
for (int i = 0; i < 100; ++i) {
    camera.yaw = 6.2831853f * static_cast<float>(i) / 100.0f; // the first frame fits behind the last one
    renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &white);
    if (!webp.add(fb->buffer, &error)) return false;
}
return webp.close(&error);
```

`png_animation_t` does the same with animated PNGs, only without a quality. They keep every pixel and are often 10 times as big.
Programs that only know single pictures show their first frame.

`add()` copies the pixels and compresses a few frames at once on all cores. Only the part of a frame that isn't the same as in the
one before gets into the file.

## Normal maps

Bump and normal maps come with the materials: `materials_load()` reads `norm`, `map_Bump` and `bump` and turns them
into the tangent space normal maps the shaders read (`material_t::normal_image`), and `mesh_build()` gives the mesh its
tangents. Smooth and pbr shading use them unless `render_settings_t::normal_maps` is false. To add one to a material yourself,
put the image into the library and point the material at it before `mesh_build()`:

```cpp
openrast::image_t heights; // white is high, black is low
std::string error;
if (openrast::image_load("bumps.png", &heights, &error)) {
    library.images.push_back(openrast::normal_map_from_heights(heights, 1.0f)); // the multiplier is -bm
    library.image_paths.push_back("bumps.png");
    library.materials[0].normal_image = static_cast<int>(library.images.size()) - 1;
}
openrast::mesh_build(&model, &library, openrast::MESH_DEFAULT_CREASE_ANGLE, &mesh);
```

A normal map image (`normal_map_from_normals()`) has to follow OpenGL's convention: green points up in the image,
toward where v of the OBJ file grows. Maps made for DirectX have green the other way.

## Cutouts

A cutout material has holes where the alpha of its texture is below `material_t::alpha_cutoff`, from 0 to 1 (0, the
default, ignores the alpha). `materials_load()` makes one of every material with `map_d`, and the glTF loader of every
material with `alphaMode` `MASK`, both with the cutoff 0.5 unless the file says otherwise. For a library of your own,
put the alpha into the texture's image and set the cutoff before `mesh_build()`:

```cpp
openrast::image_t leaves; // a png with an alpha channel
std::string error;
if (openrast::image_load("leaves.png", &leaves, &error)) {
    library.images.push_back(leaves);
    library.image_paths.push_back("leaves.png");
    library.materials[0].image = static_cast<int>(library.images.size()) - 1;
    library.materials[0].alpha_cutoff = 0.5f;
}
openrast::mesh_build(&model, &library, openrast::MESH_DEFAULT_CREASE_ANGLE, &mesh);
```

The cutoff goes into the mesh's texture (`texture_t::alpha_cutoff`); an image that materials use with different
cutoffs gets a texture for each. `texture_keep_colors()` takes care that the texels nobody can see don't give the others a
fringe in their color, and `texture_keep_coverage()` makes the smaller mip levels as solid as the full size one, so thin
things don't vanish in the distance (call them yourself, in this order, for a `texture_t` you build and give a cutoff; the first
one also for smoke, with `texture_t::see_through`). The renderer leaves out a pixel where the texture, filtered like its
color, is more see-through than the cutoff, before it writes the depth, so the order of the triangles doesn't matter.
`render_shadow_map()` cuts the same holes into the shadow map, and the normals view shows them too. Without MSAA a pixel
is in or out as a whole. With it each of the 4 samples is, which smooths the edges of the holes like those of the
triangles (except with `FILTER_NEAREST`, whose texels have hard edges).

## Glass and smoke

What is behind a blended material shows through it: `material_t::alpha` says how much of that it hides, from 0 to 1, times the
alpha of its texture and of the vertices. The glTF loader makes one of every material with `alphaMode` `BLEND`, and
`materials_load()` of every material with a `d` below 1. In a library of your own, set it before `mesh_build()`:

```cpp
openrast::material_t &glass = library.materials[0];
glass.blended = true;
glass.alpha = 0.25f;             // three quarters of what is behind it get through
glass.surface.roughness = 0.05f; // it mirrors its surroundings, with SHADE_PBR
```

`mesh_build()` puts these triangles behind the solid ones (`mesh_t::blended_triangles`), and `render_mesh()` draws the solid ones
first. For a single mesh that is all there is to do, its triangles can come in any order: every pixel sorts its own layers,
also where surfaces cut through each other. But everything else that should be seen through the glass, other meshes and the
background, has to be there before the glass. `render_settings_t::parts` splits a mesh for that:

```cpp
settings.parts = openrast::PARTS_SOLID;
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, &background);
renderer.render_mesh(fb, db, &floor, &floor_matrix, &camera, &settings, nullptr);
renderer.render_background(fb, db, &sky.panorama, &camera, &settings, &ground);
settings.parts = openrast::PARTS_BLENDED;
renderer.render_mesh(fb, db, &mesh, &model_matrix, &camera, &settings, nullptr);
renderer.render_glow(fb, &settings);
```

When several meshes have see-through parts, these calls have to come from the farthest mesh to the nearest. Layers are only
sorted within a call.

Shadows are all or nothing: where such a surface hides at least half of what is behind it, it casts one. It is no real glass, which
bends the light and colors it, but a surface that fades as a whole, with what it mirrors.

## Hidden sides

`render_mesh()` leaves out what can't be seen anyway: `mesh_build()` finds out which connected pieces of a mesh are closed,
and as long as the camera is outside of them their back faces are behind a front face. That is `CULLING_AUTO`, the default
of `render_settings_t::culling`, and the picture is the same as without it but for single pixels at outlines. It also leaves
out the backs of one-sided materials (`material_t::one_sided`), which glTF files have unless they say `doubleSided`.
`CULLING_OFF` draws both sides of everything, `CULLING_ON` leaves out every back face, whether something is in front of it
or not.

A mesh you put together without `mesh_build()` counts as open and is drawn with both sides, until you set `mesh_t::closed`.
Whoever cuts a hole into a mesh after `mesh_build()` should set `closed` to false and clear `triangle_sides`.
When many of its triangles lie behind each other, `mesh_sample()` lets a renderer with one thread know, which can halve the time of
a frame. `mesh_build()` calls it itself.

The matrix of a mesh may mirror it, by a negative scale for example. Its fronts stay fronts, in the light, with normal maps
and in shadows too.

## Conventions

- The C++ types, functions and constants are in namespace `openrast`. The parts written in C keep their global names:
  the vectors and matrices (`vec3f_t`, `vec3f_add()`, `mat4f_t`, ...), the OBJ parser (`obj_load()`, `obj_model`, ...),
  the triangle types of the core (`vertex_t`, `triangle_t`) and `color_t`.
- Colors are `color_t` (`uint32_t`) in ARGB order (`0xAARRGGBB`), images and framebuffers store rows from the top.
  C++ gets named colors and `COLOR(r, g, b)` as constants (`openrast::RED`), C gets them as macros.
- Matrices (`mat4f_t`) are row major with column vectors, `m[row][col]`, and follow OpenGL: the camera looks down −z,
  NDC z goes from −1 at the near plane to 1 at the far plane.
- Screen space is in pixels with the origin at the top left; pixel (x, y) has its center at (x + 0.5, y + 0.5).
- Functions that can fail return `false` and, where they take one, put the reason into a `std::string`. Running out
  of memory is reported the same way.
