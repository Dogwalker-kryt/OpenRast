#!/usr/bin/env bash
# Renders the animations and pictures in docs/media that the README shows, with OpenRast itself.
#
# usage: scripts/make_readme_media.sh        (make media also draws the benchmark chart)
#
# Needs build/openrast (make), ffmpeg with drawtext and python3 for the test models.
# Environment: BIN (default build/openrast), OUT (default docs/media), ONLY (some of neon, hero, shading, materials, pbr, sky,
# panorama, room, filtering, msaa, shadows, normalmaps, cutouts, viewer, separated by spaces, to make only those; default
# all), PANORAMA (an .hdr file for the panorama picture, which is skipped without it. The README's is
# san_giuseppe_bridge_2k.hdr from https://polyhaven.com/a/san_giuseppe_bridge, CC0).
#
# The pictures are twice as large as the README shows them, so that they are sharp on screens with small pixels too, and
# nothing is scaled here: these are OpenRast's own pixels. The animations are WebP files, which have all colors. A GIF only
# has 256, and with a quarter of the pixels it is still larger. The texture filters and MSAA are about single pixels, so they
# are PNG files and shown as large as they are.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/openrast}
OUT=${OUT:-docs/media}
ONLY=${ONLY:-neon hero shading materials pbr sky panorama room filtering msaa shadows normalmaps cutouts viewer}
PANORAMA=${PANORAMA:-}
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

for model in torus knot_100k knot_400k checker_plane bumpy_torus lattice_torus material_spheres room neon_knot; do
    [ -f "models/$model.obj" ] || python3 scripts/gen_test_models.py "models/$model.obj"
done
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
# Puts the frame sequences side by side, with a thin line between them.
animation() {
    local out=$1 fps=$2
    shift 2
    local inputs=() graph="" stack="" n=$# k=0
    for spec in "$@"; do
        local dir=${spec%%:*} filters=null
        inputs+=(-framerate "$fps" -i "$WORK/$dir/%03d.ppm")
        [[ $spec == *:* ]] && filters=$(label "${spec#*:}" 32)
        [ $((k + 1)) -lt "$n" ] && filters+=",pad=iw+4:ih:0:0:0x2a2a2a"
        graph+="[$k:v]$filters[p$k];"
        stack+="[p$k]"
        k=$((k + 1))
    done
    if [ "$n" -gt 1 ]; then graph+="${stack}hstack=inputs=$n"; else graph+="[p0]null"; fi
    # every frame is a picture of its own. libwebp_anim only stores what changes, but leaves dots behind where it skips too much
    ffmpeg -v error -y "${inputs[@]}" -filter_complex "$graph" -c:v libwebp -quality 80 -compression_level 6 -loop 0 "$OUT/$out"
    for spec in "$@"; do rm -r "${WORK:?}/${spec%%:*}"; done
    wrote "$out"
}

if wanted neon; then
    # half an hour after sunset. the camera swings to and fro, so that the last light stays behind the knot
    echo "rendering the glowing knot ..."
    frames=96
    for ((i = 0; i < frames; i++)); do
        frame neon "$i" -model models/neon_knot.obj -sun -8 -envturn 180 -shadows -floor -yaw "$(calc "34 * sin(2 * PI * $i / $frames)")" \
            -pitch "$(calc "12 + 3 * cos(2 * PI * $i / $frames)")" -zoom 0.72 -w 1440 -h 720
    done
    animation neon.webp 20 neon
fi

if wanted hero; then
    echo "rendering the title ..."
    turntable hero knot_400k 1440 720 96 13 4 -sun 17 -roughness 0.15 -shadows -floor -zoom 0.88
    animation hero.webp 20 hero
fi

if wanted shading; then
    echo "rendering the shading modes ..."
    for shade in flat smooth normals "pbr -roughness 0.2"; do
        # shellcheck disable=SC2086
        turntable "${shade%% *}" torus 444 380 48 38 24 -shade $shade -zoom 0.9
    done
    animation shading.webp 16 flat:flat smooth:smooth normals:normals pbr:pbr
fi

if wanted materials; then
    # from far away and cut, spheres near the edge of a wide view would look like eggs
    echo "rendering the materials ..."
    "$BIN" -model models/material_spheres.obj -shade pbr -yaw 0 -pitch 0 -zoom 1.3 -w 4648 -h 3098 -msaa 4 \
        -ppm "$WORK/materials.ppm" >/dev/null
    ffmpeg -v error -y -i "$WORK/materials.ppm" -vf "crop=1840:978" -frames:v 1 -c:v libwebp -quality 90 "$OUT/materials.webp"
    wrote materials.webp
fi

if wanted pbr; then
    # glazed tiles and metal rivets: the same material looks like paint in smooth shading
    echo "rendering smooth and pbr shading ..."
    turntable pbr_smooth bumpy_torus 880 600 60 34 10 -shade smooth -zoom 1.15
    turntable pbr_pbr bumpy_torus 880 600 60 34 10 -shade pbr -zoom 1.15
    animation pbr.webp 15 "pbr_smooth:-shade smooth" "pbr_pbr:-shade pbr"
fi

if wanted sky; then
    # the sun goes down to 4 degrees below the horizon and comes up again, slower the lower it is
    echo "rendering the sky ..."
    frames=96
    for ((i = 0; i < frames; i++)); do
        frame sky "$i" -model models/lattice_torus.obj -sun "$(calc "-4 + 44 * ((1 + cos(2 * PI * $i / $frames)) / 2) ^ 1.6")" \
            -shadows -floor -yaw 143 -pitch 9 -zoom 1.1 -w 1440 -h 800
    done
    animation sky.webp 20 sky
fi

if wanted panorama; then
    if [ -f "$PANORAMA" ]; then
        echo "rendering the panorama ..."
        frame panorama 0 -model models/material_spheres.obj -env "$PANORAMA" -shadows -floor -yaw 60 -pitch 10 -zoom 0.9 -w 918 -h 620
        frame panorama 1 -model models/lattice_torus.obj -env "$PANORAMA" -shadows -floor -yaw 80 -pitch 14 -zoom 1.05 -w 918 -h 620
        ffmpeg -v error -y -i "$WORK/panorama/000.ppm" -i "$WORK/panorama/001.ppm" -filter_complex \
            "[0:v]pad=922:620:0:0:0x2a2a2a[a];[a][1:v]hstack=inputs=2" -frames:v 1 -c:v libwebp -quality 90 "$OUT/panorama.webp"
        wrote panorama.webp
    else
        echo "skipping panorama.webp: PANORAMA isn't set to an .hdr file"
    fi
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
            frame "room_$light" "$i" -model models/room.obj -sun "$sun" -envturn "$turn" -shadows -softshadows $light -background off \
                -yaw 0 -pitch 3 -zoom 0.565 -exposure 2.5 -w 880 -h 660
        done
    done
    animation room.webp 16 "room_off:-softshadows off" "room_on:-softshadows on"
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

if wanted shadows; then
    # the sun stays put while the camera circles, so the shadow turns with the floor
    echo "rendering the shadows ..."
    turntable shadows knot_100k 1040 660 60 24 8 -lights sun -shadows -floor -zoom 1.1
    animation shadows.webp 20 shadows
fi

if wanted normalmaps; then
    # the same torus without and with its normal maps, the sun stays put while the camera circles
    echo "rendering the normal maps ..."
    turntable flat_bumps bumpy_torus 720 496 48 30 10 -lights sun -normalmaps off -zoom 0.85
    turntable bumps bumpy_torus 720 496 48 30 10 -lights sun -normalmaps on -zoom 0.85
    animation normalmaps.webp 16 "flat_bumps:-normalmaps off" "bumps:-normalmaps on"
fi

if wanted cutouts; then
    # the holes of the perforated torus show its inside and the floor, and let the sun through onto the floor
    echo "rendering the cutouts ..."
    turntable cutouts lattice_torus 1040 660 60 24 8 -lights sun -shadows -floor -zoom 1.1
    animation cutouts.webp 20 cutouts
fi

# The viewer animation records the real GTK window, with its frame and the live stats in the title, on a
# virtual X screen while xdotool plays the keys and the mouse. It needs xvfb-run, xdotool, openbox (the window
# frame) and a build with GTK, and is skipped without them.
record_viewer() {
    local tool
    for tool in xvfb-run xdotool openbox; do
        command -v "$tool" >/dev/null || { echo "skipping viewer.gif: $tool is missing"; return; }
    done
    "$BIN" -help | grep -q -- '-gtk' || { echo "skipping viewer.gif: $BIN was built without GTK"; return; }
    [ -f models/knot_100k.obj ] || python3 scripts/gen_test_models.py models/knot_100k.obj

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
"$BIN" -gtk -model models/knot_100k.obj -w 640 -h 320 >/dev/null 2>&1 &
viewer=$!
window=$(xdotool search --sync --onlyvisible --name '^OpenRast' | head -1)
xdotool mousemove 799 479         # the pointer waits outside the window
sleep 2
eval "$(xdotool getwindowgeometry --shell "$window")"
# the frame is everything on the screen that isn't black
crop=$(ffmpeg -f x11grab -i "$DISPLAY" -frames:v 3 -vf cropdetect=limit=0:round=2:skip=0 -f null - 2>&1 |
       grep -o 'crop=[0-9:]*' | tail -1)
ffmpeg -v error -f x11grab -framerate 20 -video_size 800x480 -i "$DISPLAY" -t 10.5 -vf "$crop" -c:v ffv1 \
    "$WORK/viewer.mkv" &
recorder=$!
sleep 2.5
xdotool key 3; sleep 2.2          # normals
xdotool key 2; sleep 0.8          # smooth
xdotool mousemove $((X + WIDTH / 2 - 90)) $((Y + HEIGHT / 2 - 20)); sleep 0.3
xdotool mousedown 1               # orbit, this also stops the spinning
for _ in $(seq 36); do xdotool mousemove_relative -- 5 2; sleep 0.016; done
for _ in $(seq 14); do xdotool mousemove_relative -- 0 -4; sleep 0.016; done
xdotool mouseup 1; sleep 0.3
xdotool key space                 # spin again
for _ in $(seq 5); do xdotool click 4; sleep 0.2; done    # zoom in
sleep 0.8
xdotool mousemove 799 479
xdotool key r                     # back to the start
wait "$recorder"
kill "$viewer"
EOF
    echo "recording the viewer ..."
    WORK=$WORK BIN=$BIN xvfb-run -a -s "-screen 0 800x480x24" bash "$WORK/viewer.sh"
    ffmpeg -v error -y -i "$WORK/viewer.mkv" -filter_complex \
        "fps=20,split[a][b];[a]palettegen=max_colors=256:stats_mode=full[pal];[b][pal]paletteuse=dither=sierra2_4a" \
        -loop 0 "$OUT/viewer.gif"
    echo "wrote $OUT/viewer.gif ($(du -k "$OUT/viewer.gif" | cut -f1) KiB)"
}
if wanted viewer; then record_viewer; fi
