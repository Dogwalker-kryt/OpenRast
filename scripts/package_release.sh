#!/usr/bin/env bash
# Builds the Linux release zip: the openrast viewer for any x86-64 CPU with AVX2 and FMA, test models, a readme
# and the license. Pushing a v* tag runs this and publishes the zip (.github/workflows/release.yml).
#
# usage: scripts/package_release.sh <version>        e.g. scripts/package_release.sh 0.1.0
#
# Environment: BUILD (default build-release), OUT (default dist). Needs cmake, ninja, the GTK 4 headers and
# python3. The program links libstdc++ statically, so it only needs glibc and GTK 4 from the system.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=${1:?usage: scripts/package_release.sh <version>}
PROJECT_VERSION=$(sed -n 's/^ *VERSION \([0-9.]*\)$/\1/p' CMakeLists.txt)
if [ "$VERSION" != "$PROJECT_VERSION" ]; then
    echo "version $VERSION, but CMakeLists.txt says $PROJECT_VERSION: change the VERSION of project() first" >&2
    exit 1
fi
BUILD=${BUILD:-build-release}
OUT=${OUT:-dist}
NAME=openrast-$VERSION-linux-x86_64
STAGE=$OUT/$NAME

cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPENRAST_ARCH=x86-64-v3 \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" >/dev/null
cmake --build "$BUILD" --target openrast openrast_tests
# without the GTK 4 headers CMake leaves the window out with only a warning
if ! readelf -d "$BUILD/openrast" | grep 'libgtk-4' >/dev/null; then
    echo "openrast was built without the GTK 4 window: install the GTK 4 headers (libgtk-4-dev)" >&2
    exit 1
fi

rm -rf "$STAGE" "$OUT/$NAME.zip"
mkdir -p "$STAGE/models"
for model in torus cube knot_100k textured_torus checker_plane bumpy_torus lattice_torus material_spheres room neon_knot glass_balls; do
    python3 scripts/gen_test_models.py "$STAGE/models/$model.obj" >/dev/null
done
python3 scripts/gen_test_models.py "$STAGE/models/jellyfish.glb" >/dev/null

# the tests and a render with the program that goes into the zip
"$BUILD/openrast_tests" >/dev/null
"$BUILD/openrast" -model "$STAGE/models/bumpy_torus.obj" -w 320 -h 240 -lights sun -shadows -floor \
    -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" -model "$STAGE/models/material_spheres.obj" -w 320 -h 240 -shade pbr -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" -model "$STAGE/models/lattice_torus.obj" -w 320 -h 240 -sun 10 -shadows -floor -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" -model "$STAGE/models/room.obj" -w 320 -h 240 -sun 57 -envturn 75 -shadows -yaw 0 -pitch 3 -zoom 0.6 \
    -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" "$STAGE/models/neon_knot.obj" -w 320 -h 240 -sun -9 -shadows -floor -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" "$STAGE/models/glass_balls.obj" -w 320 -h 240 -sun -6 -shadows -floor -png "$BUILD/check.png" >/dev/null
"$BUILD/openrast" "$STAGE/models/jellyfish.glb" -w 320 -h 240 -env "$STAGE/models/deep_sea.hdr" -time 1.3 -png "$BUILD/check.png" >/dev/null

cp "$BUILD/openrast" "$STAGE/"
strip "$STAGE/openrast"
cp LICENSE "$STAGE/LICENSE.txt"

cat > "$STAGE/README.txt" <<EOF
OpenRast $VERSION for Linux x86-64
https://github.com/Dogwalker-kryt/OpenRast

OpenRast is a software rasterizer written from scratch in C++17: it draws 3D models on the CPU, with AVX2 on all
cores. This zip has the viewer and renderer, openrast, and a few test models.

Needs
  - an x86-64 CPU with AVX2 and FMA, which most CPUs from Intel since 2013 and from AMD since 2015 have.
    Without them openrast says so and stops.
  - glibc 2.38 or newer and GTK 4, which current desktop distributions have:
      Ubuntu 24.04 or newer, Debian 13, Fedora 39 or newer, Arch, openSUSE Tumbleweed
    if GTK 4 is missing: sudo apt install libgtk-4-1   /   sudo dnf install gtk4   /   sudo pacman -S gtk4

Try it
  ./openrast models/jellyfish.glb -env models/deep_sea.hdr -msaa 4 -zoom 0.5       jellyfish that swim
  ./openrast models/neon_knot.obj -sun -9 -envturn 180 -shadows -floor -msaa 4     a knot that glows after sunset
  ./openrast models/glass_balls.obj -sun -6 -envturn 180 -shadows -floor -msaa 4   glass with lamps in it
  ./openrast models/lattice_torus.obj -env sky -shadows -floor -msaa 4             up and down move the sun
  ./openrast models/material_spheres.obj -shade pbr -msaa 4                        gold, copper and plastic
  ./openrast models/bumpy_torus.obj -lights sun -shadows -floor                    tiles and studded steel
  ./openrast models/room.obj -sun 57 -shadows -yaw 0 -pitch 3 -zoom 0.6            space stops the turning, left and
                                                                                   right move the sun around the room
  ./openrast models/knot_100k.obj                                                  102,400 triangles
  ./openrast models/textured_torus.obj -w 1920 -h 1080 -msaa 4 -png torus.png      render into an image
  ./openrast models/knot_100k.obj -bench 200                                       benchmark
  ./openrast -help lists all options.

In the window
  left drag     orbit                       1 2 3 4  flat, smooth, normals or physically based shading
  right drag    pan                         t        texture filter
  scroll        zoom                        a        4x MSAA
  space         spin on or off              n        normal maps
  r             reset the camera            l        lights: camera, sun, studio (4: also none)
  p             save a screenshot (png)     s        shadows
  q, Esc        quit                        f        floor
                                            c        culling: auto, off, on
With 4, physically based shading, also
  e             environment: studio, sky    b        show it behind the model: off, sharp, blurred
  left right    turn it                     up down  the sun of the sky
  + -           exposure                    o        soft shadows
  i             light that bounces off other surfaces
With a glTF model that moves
  k             stop it or go on            , .      a step back or forward
  x             the next animation

Your own .obj, .gltf and .glb models work too, with their materials and PNG, JPEG, TGA or PNM textures, and your own
surroundings: -env photo.hdr -shadows -floor puts the model into a panorama (https://polyhaven.com/hdris has free ones).

If openrast doesn't start (an older distribution, another CPU), build it from source:
  git clone https://github.com/Dogwalker-kryt/OpenRast.git && cd OpenRast && make
  then build/openrast

License: GPL-3.0, see LICENSE.txt
EOF

(cd "$OUT" && python3 -m zipfile -c "$NAME.zip" "$NAME")
echo "wrote $OUT/$NAME.zip ($(du -k "$OUT/$NAME.zip" | cut -f1) KiB)"
