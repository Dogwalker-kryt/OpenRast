#!/usr/bin/env bash
# Renders the animations and pictures in docs/media that the README shows, with OpenRast itself.
#
# usage: scripts/make_readme_media.sh        (make media also draws the benchmark chart)
#
# Needs build/openrast (make), ffmpeg with drawtext and python3 for the test models.
# Environment: BIN (default build/openrast), OUT (default docs/media), ONLY (some of sea, neon, sky, room, glass, page, knot,
# panorama, materials, pbr, shading, filtering, msaa, viewer, separated by spaces, to make only those; default all), PANORAMA (an .hdr
# file for the panorama picture, which is skipped without it. The README's is san_giuseppe_bridge_2k.hdr from
# https://polyhaven.com/a/san_giuseppe_bridge, CC0), QUALITY (of the animations, as libwebp counts it, default 80).
#
# The pictures are one and a half times to twice as large as the README shows them, so that they are sharp on screens with small
# pixels too, and nothing is scaled here: these are OpenRast's own pixels. The animations are WebP files, which have all
# colors. A GIF only has 256, and with a quarter of the pixels it is still larger. The texture filters and MSAA are about
# single pixels, so they are PNG files and shown as large as they are.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/openrast}
OUT=${OUT:-docs/media}
ONLY=${ONLY:-sea neon sky room glass page knot panorama materials pbr shading filtering msaa viewer}
PANORAMA=${PANORAMA:-}
QUALITY=${QUALITY:-80}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

for tool in ffmpeg python3 awk; do
    command -v "$tool" >/dev/null || { echo "make_readme_media: $tool is missing" >&2; exit 1; }
done
[ -x "$BIN" ] || { echo "make_readme_media: $BIN not found, run make first" >&2; exit 1; }

# wanted <part>: whether ONLY asks for it
wanted() {
    [[ " $ONLY " == *" $1 "* ]]
}

for model in torus knot_100k knot_400k checker_plane bumpy_torus lattice_torus material_spheres room neon_knot glass_balls; do
    [ -f "models/$model.obj" ] || python3 scripts/gen_test_models.py "models/$model.obj"
done
[ -f models/jellyfish.glb ] || python3 scripts/gen_test_models.py models/jellyfish.glb
mkdir -p "$OUT"

FONT=$(fc-match -f '%{file}' 'Inter:semibold' 2>/dev/null || true)
[ -f "$FONT" ] || FONT=$(fc-match -f '%{file}' 'sans:bold' 2>/dev/null || true)

# label <text> <size>: an ffmpeg filter that writes text into the top left corner
label() {
    printf "drawtext=fontfile='%s':text='%s':fontsize=%d:fontcolor=white@0.9:shadowcolor=black@0.4:shadowx=1:shadowy=1:x=%d:y=%d" \
        "$FONT" "$1" "$2" $(($2 * 7 / 8)) $(($2 * 3 / 4))
}

# wrote <file>: says so
wrote() {
    echo "wrote $OUT/$1 ($(du -k "$OUT/$1" | cut -f1) KiB)"
}

# frame <dir> <number> [openrast options]: renders one picture of an animation
frame() {
    local file
    file=$(printf '%s/%s/%03d.ppm' "$WORK" "$1" "$2")
    mkdir -p "$WORK/$1"
    shift 2
    "$BIN" "$@" -msaa 4 -ppm "$file" >/dev/null
}

# calc <awk expression>: prints it with 3 decimals. PI and rad() are there
calc() {
    awk "function rad(a) { return a * 3.14159265 / 180 } BEGIN { PI = 3.14159265; printf \"%.3f\", $1 }"
}

# turntable <dir> <model> <width> <height> <frames> <pitch> <nod> [openrast options]
# One full turn around the model in <frames> frames. The camera also nods up and down by <nod> degrees around <pitch>, so
# that round models don't look like they stand still.
turntable() {
    local dir=$1 model=$2 w=$3 h=$4 frames=$5 pitch=$6 nod=$7
    shift 7
    for ((i = 0; i < frames; i++)); do
        frame "$dir" "$i" -model "models/$model.obj" -w "$w" -h "$h" -yaw "$(calc "34.4 + 360 * $i / $frames")" \
            -pitch "$(calc "$pitch + $nod * sin(2 * PI * $i / $frames)")" "$@"
    done
}

# animation <out> <fps> <dir>[:<label>] ...
# Puts the frame sequences side by side, with a thin line between them. CROP=<width>:<height> only takes the middle of the frames.
animation() {
    local out=$1 fps=$2
    shift 2
    local inputs=() graph="" stack="" n=$# k=0
    for spec in "$@"; do
        local dir=${spec%%:*} filters=${CROP:+crop=$CROP}
        filters=${filters:-null}
        inputs+=(-framerate "$fps" -i "$WORK/$dir/%03d.ppm")
        [[ $spec == *:* ]] && filters+=",$(label "${spec#*:}" 24)"
        [ $((k + 1)) -lt "$n" ] && filters+=",pad=iw+4:ih:0:0:0x2a2a2a"
        graph+="[$k:v]$filters[p$k];"
        stack+="[p$k]"
        k=$((k + 1))
    done
    if [ "$n" -gt 1 ]; then graph+="${stack}hstack=inputs=$n"; else graph+="[p0]null"; fi
    # every frame is a picture of its own. libwebp_anim only stores what changes, but leaves dots behind where it skips too much
    ffmpeg -v error -y "${inputs[@]}" -filter_complex "$graph" -c:v libwebp -quality "$QUALITY" -compression_level 6 -loop 0 "$OUT/$out"
    for spec in "$@"; do rm -r "${WORK:?}/${spec%%:*}"; done
    wrote "$out"
}

if wanted sea; then
    # jellyfish swim through the deep sea. after 5 seconds they are where they were
    echo "rendering the title ..."
    frames=80
    for ((i = 0; i < frames; i++)); do
        frame sea "$i" -model models/jellyfish.glb -time "$(calc "5 * $i / $frames")" -env models/deep_sea.hdr -glow 0.35 \
            -yaw "$(calc "3 * sin(2 * PI * $i / $frames)")" -pitch "$(calc "-13 + 1.5 * cos(2 * PI * $i / $frames)")" -zoom 0.42 -w 1200 -h 600
    done
    # all the tentacles are many bytes. with a little less quality they look the same
    QUALITY=$((QUALITY - 10)) animation sea.webp 16 sea
fi

if wanted neon; then
    # some time after sunset. the camera swings to and fro, so that the last light stays behind the knot
    echo "rendering the neon knot ..."
    frames=96
    for ((i = 0; i < frames; i++)); do
        frame neon "$i" -model models/neon_knot.obj -sun -9 -envturn 180 -shadows -floor -yaw "$(calc "34 * sin(2 * PI * $i / $frames)")" \
            -pitch "$(calc "12 + 3 * cos(2 * PI * $i / $frames)")" -zoom 0.72 -w 1440 -h 720
    done
    animation neon.webp 20 neon
fi

if wanted sky; then
    # the sun goes down to 4 degrees below the horizon and comes up again, slower the lower it is
    echo "rendering the sky ..."
    frames=96
    for ((i = 0; i < frames; i++)); do
        frame sky "$i" -model models/lattice_torus.obj -sun "$(calc "-4 + 44 * ((1 + cos(2 * PI * $i / $frames)) / 2) ^ 1.6")" \
            -shadows -floor -yaw 143 -pitch 9 -zoom 1.1 -exposure 0.7 -w 1200 -h 640
    done
    animation sky.webp 20 sky
fi

if wanted room; then
    # a day in a room with a hole in its roof: the sun wanders over the floor and the walls. then the sky turns on through the
    # night, so that the last picture is like the first one
    echo "rendering the room ..."
    day=84 night=12
    for ((i = 0; i < day + night; i++)); do
        if [ $i -lt $day ]; then
            sun=$(calc "-6 + 62 * sin(PI * $i / $day) ^ 1.1") turn=$(calc "-86 + 177 * $i / $day")
        else
            sun=-6 turn=$(calc "91 + 183 * ($i - $day) / $night")
        fi
        for light in off on; do
            frame "room_$light" "$i" -model models/room.obj -sun "$sun" -envturn "$turn" -shadows -softshadows $light \
                -yaw 0 -pitch 3 -zoom 0.55 -exposure 2.5 -w 640 -h 480
        done
    done
    animation room.webp 16 "room_off:-softshadows off" "room_on:-softshadows on"
fi

if wanted glass; then
    # once around glass balls after sunset. from further away and cut, close to a wide view they would look like eggs
    echo "rendering the glass ..."
    turntable glass glass_balls 1800 900 120 12 3 -sun -6 -envturn 180 -shadows -floor -zoom 0.95
    CROP=1200:600 animation glass.webp 20 glass
fi

if wanted page; then
    # the same balls without a background, for light and dark pages. this one openrast writes by itself. two thirds of the file
    # are only about how much of the page shines through, so the picture is smaller than the others and has fewer frames
    echo "rendering the glass on the page ..."
    "$BIN" models/glass_balls.obj -w 760 -h 520 -pitch 22 -zoom 0.84 -shade pbr -shadows -floor -msaa 4 -background transparent \
        -turntable 6 -fps 15 -webp "$OUT/page.webp" -quality $((QUALITY - 10)) >/dev/null
    wrote page.webp
fi

if wanted knot; then
    echo "rendering the knot ..."
    turntable knot knot_400k 1200 600 96 13 4 -sun 17 -roughness 0.15 -shadows -floor -zoom 0.88
    animation knot.webp 20 knot
fi

if wanted panorama; then
    if [ -f "$PANORAMA" ]; then
        echo "rendering the panorama ..."
        frame panorama 0 -model models/material_spheres.obj -env "$PANORAMA" -shadows -floor -yaw 60 -pitch 10 -zoom 0.9 -w 822 -h 556
        frame panorama 1 -model models/lattice_torus.obj -env "$PANORAMA" -shadows -floor -yaw 80 -pitch 14 -zoom 1.05 -w 822 -h 556
        ffmpeg -v error -y -i "$WORK/panorama/000.ppm" -i "$WORK/panorama/001.ppm" -filter_complex \
            "[0:v]pad=826:556:0:0:0x2a2a2a[a];[a][1:v]hstack=inputs=2" -frames:v 1 -c:v libwebp -quality 90 "$OUT/panorama.webp"
        wrote panorama.webp
    else
        echo "skipping panorama.webp: PANORAMA isn't set to an .hdr file"
    fi
fi

if wanted materials; then
    # from far away and cut, spheres near the edge of a wide view would look like eggs
    echo "rendering the materials ..."
    "$BIN" -model models/material_spheres.obj -shade pbr -yaw 0 -pitch 0 -zoom 1.3 -w 4160 -h 2773 -msaa 4 \
        -ppm "$WORK/materials.ppm" >/dev/null
    ffmpeg -v error -y -i "$WORK/materials.ppm" -vf "crop=1648:876" -frames:v 1 -c:v libwebp -quality 90 "$OUT/materials.webp"
    wrote materials.webp
fi

if wanted pbr; then
    # what makes glazed tiles and studded steel out of a smooth torus with a picture on it: normal maps, then pbr shading
    echo "rendering the steps to pbr shading ..."
    turntable steps_flat bumpy_torus 480 380 48 34 10 -shade smooth -normalmaps off -zoom 0.88
    turntable steps_bumps bumpy_torus 480 380 48 34 10 -shade smooth -zoom 0.88
    turntable steps_pbr bumpy_torus 480 380 48 34 10 -shade pbr -zoom 0.88
    animation pbr.webp 14 "steps_flat:-shade smooth -normalmaps off" "steps_bumps:-shade smooth" "steps_pbr:-shade pbr"
fi

if wanted shading; then
    echo "rendering the shading modes ..."
    for shade in flat smooth normals "pbr -roughness 0.2"; do
        # shellcheck disable=SC2086
        turntable "${shade%% *}" torus 320 274 48 38 24 -shade $shade -zoom 0.9
    done
    animation shading.webp 16 flat:flat smooth:smooth normals:normals pbr:pbr
fi

if wanted filtering; then
    echo "rendering the texture filters ..."
    inputs=()
    graph=""
    k=0
    for filter in nearest bilinear trilinear anisotropic; do
        # rendered taller and cut, so that the plane fills the picture instead of an empty sky
        "$BIN" -model models/checker_plane.obj -w 296 -h 300 -yaw 20 -pitch 12 -zoom 0.25 -filter "$filter" \
            -ppm "$WORK/$filter.ppm" >/dev/null
        inputs+=(-i "$WORK/$filter.ppm")
        pad=""
        [ "$filter" != anisotropic ] && pad=",pad=298:200:0:0:0x2a2a2a"
        graph+="[$k:v]crop=296:200:0:82,$(label "$filter" 16)$pad[p$k];"
        k=$((k + 1))
    done
    ffmpeg -v error -y "${inputs[@]}" -filter_complex "${graph}[p0][p1][p2][p3]hstack=inputs=4" -frames:v 1 "$OUT/filtering.png"
    wrote filtering.png
fi

if wanted msaa; then
    # the same crop of the knot without and with msaa, every pixel scaled to 3 x 3 so the edges can be seen
    echo "rendering msaa ..."
    for samples in 1 4; do
        "$BIN" -model models/knot_100k.obj -w 480 -h 300 -yaw 60 -pitch 25 -zoom 0.8 -msaa "$samples" \
            -ppm "$WORK/msaa$samples.ppm" >/dev/null
    done
    crop="crop=110:80:205:70,scale=330:240:flags=neighbor"
    ffmpeg -v error -y -i "$WORK/msaa1.ppm" -i "$WORK/msaa4.ppm" -filter_complex \
        "[0:v]$crop,$(label 'msaa off' 16),pad=332:240:0:0:0x2a2a2a[a];[1:v]$crop,$(label '-msaa 4' 16)[b];[a][b]hstack=inputs=2" \
        -frames:v 1 "$OUT/msaa.png"
    wrote msaa.png
fi

# The viewer animation records the real GTK window, with its frame and the live stats in the title, on a virtual X screen
# while xdotool plays the keys and the mouse. It needs xvfb-run, xdotool, openbox (the window frame) and a build with GTK, and
# is skipped without them. All of it runs at once and in real time, so nothing else should keep the CPU busy.
record_viewer() {
    local tool
    for tool in xvfb-run xdotool openbox; do
        command -v "$tool" >/dev/null || { echo "skipping viewer.webp: $tool is missing"; return; }
    done
    [[ "$("$BIN" -help)" == *-gtk* ]] || { echo "skipping viewer.webp: $BIN was built without GTK"; return; }

    cat > "$WORK/openbox.xml" <<'EOF'
<?xml version="1.0"?>
<openbox_config xmlns="http://openbox.org/3.4/rc">
  <theme><name>Onyx</name><titleLayout>NLIMC</titleLayout></theme>
  <placement><policy>Smart</policy><center>yes</center></placement>
</openbox_config>
EOF
    cat > "$WORK/viewer.sh" <<'EOF'
set -eu
openbox --config-file "$WORK/openbox.xml" >/dev/null 2>&1 &
sleep 1
"$BIN" models/knot_100k.obj -w 800 -h 420 -sun 20 -envturn 150 -roughness 0.15 -shadows -floor -pitch 14 -zoom 0.9 >/dev/null 2>&1 &
viewer=$!
window=$(xdotool search --sync --onlyvisible --name '^OpenRast' | head -1)
xdotool mousemove 999 599         # the pointer waits outside the window
sleep 2
eval "$(xdotool getwindowgeometry --shell "$window")"
# the frame is everything on the screen that isn't black
crop=$(ffmpeg -f x11grab -i "$DISPLAY" -frames:v 3 -vf cropdetect=limit=0:round=2:skip=0 -f null - 2>&1 |
       grep -o 'crop=[0-9:]*' | tail -1)
xdotool key r                     # the camera of the first picture
ffmpeg -v error -f x11grab -framerate 16 -video_size 1000x600 -i "$DISPLAY" -t 14 -vf "$crop" -c:v ffv1 -threads 1 \
    "$WORK/viewer.mkv" &
recorder=$!
sleep 1.2
for _ in $(seq 10); do xdotool key Down; sleep 0.22; done # the sun goes down
sleep 0.5
for _ in $(seq 10); do xdotool key Up; sleep 0.1; done    # and comes up again
sleep 0.3
xdotool mousemove $((X + WIDTH / 2 - 90)) $((Y + HEIGHT / 2 - 20)); sleep 0.2
xdotool mousedown 1               # orbit, this also stops the spinning
for _ in $(seq 40); do xdotool mousemove_relative -- 6 1; sleep 0.025; done
for _ in $(seq 16); do xdotool mousemove_relative -- 0 5; sleep 0.025; done
xdotool mouseup 1; sleep 0.3
for _ in $(seq 4); do xdotool click 4; sleep 0.12; done   # zoom in
sleep 0.2
xdotool mousemove 999 599
for _ in $(seq 24); do xdotool key Right; sleep 0.07; done # the sun goes around
for _ in $(seq 24); do xdotool key Left; sleep 0.04; done  # and back
sleep 0.2
xdotool key r space               # back to the start, and spin again
wait "$recorder"
kill "$viewer"
EOF
    echo "recording the viewer ..."
    WORK=$WORK BIN=$BIN xvfb-run -a -s "-screen 0 1000x600x24" bash "$WORK/viewer.sh"
    ffmpeg -v error -y -i "$WORK/viewer.mkv" -c:v libwebp -quality 75 -compression_level 6 -loop 0 "$OUT/viewer.webp"
    wrote viewer.webp
}
if wanted viewer; then record_viewer; fi
