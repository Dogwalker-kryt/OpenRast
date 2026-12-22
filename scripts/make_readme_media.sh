#!/usr/bin/env bash
# Renders the animations and pictures in docs/media that the README shows, with OpenRast itself.
#
# usage: scripts/make_readme_media.sh        (make media also draws the benchmark chart)
#
# Needs build/openrast (make), ffmpeg with drawtext and python3 for the test models.
# Environment: BIN (default build/openrast), OUT (default docs/media), ONLY (some of turntables, materials, sky,
# panorama, filtering, msaa, shadows, normalmaps, cutouts, viewer, separated by spaces, to make only those; default all),
# PANORAMA (an .hdr file for the panorama picture, which is skipped without it. The README's is
# san_giuseppe_bridge_2k.hdr from https://polyhaven.com/a/san_giuseppe_bridge, CC0).
#
# The animations are rendered at twice their size and scaled down: hard stair-stepped edges turn into
# flickering dither once a GIF squeezes them into 256 colors. The texture filter picture is not scaled, it
# shows OpenRast's own pixels, because scaling would smooth away the very aliasing it is about.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/openrast}
OUT=${OUT:-docs/media}
ONLY=${ONLY:-turntables materials sky panorama filtering msaa shadows normalmaps cutouts viewer}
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

for model in torus knot_100k knot_400k checker_plane bumpy_torus lattice_torus material_spheres; do
    [ -f "models/$model.obj" ] || python3 scripts/gen_test_models.py "models/$model.obj"
done
mkdir -p "$OUT"

FONT=$(fc-match -f '%{file}' 'Inter:semibold' 2>/dev/null || true)
[ -f "$FONT" ] || FONT=$(fc-match -f '%{file}' 'sans:bold' 2>/dev/null || true)

# label <text>: an ffmpeg filter that writes text into the top left corner
label() {
    printf "drawtext=fontfile='%s':text='%s':fontsize=16:fontcolor=white@0.9:x=14:y=12" "$FONT" "$1"
}

# turntable <dir> <model> <width> <height> <frames> <pitch> <nod> [openrast options]
# One full turn around the model in <frames> frames, rendered at twice the size. The camera also nods
# up and down by <nod> degrees around <pitch>, so that round models don't look like they stand still.
turntable() {
    local dir=$WORK/$1 model=$2 w=$3 h=$4 frames=$5 pitch=$6 nod=$7
    shift 7
    mkdir -p "$dir"
    for ((i = 0; i < frames; i++)); do
        local angles
        angles=$(awk -v i="$i" -v n="$frames" -v p="$pitch" -v a="$nod" \
            'BEGIN { t = 6.28318531 * i / n; printf "-yaw %.3f -pitch %.3f", 34.4 + 360 * i / n, p + a * sin(t) }')
        # shellcheck disable=SC2086
        "$BIN" -model "models/$model.obj" -w $((2 * w)) -h $((2 * h)) $angles "$@" \
            -ppm "$(printf '%s/%03d.ppm' "$dir" "$i")" >/dev/null
    done
}

# gif <out> <fps> <width> <height> <dir>:<label> ...
# Puts the frame sequences side by side, scaled to <width> × <height> each, with a thin line between them.
gif() {
    local out=$1 fps=$2 w=$3 h=$4
    shift 4
    local inputs=() graph="" stack="" n=$#
    for ((k = 0; k < n; k++)); do
        local spec=${1}
        shift
        inputs+=(-framerate "$fps" -i "$WORK/${spec%%:*}/%03d.ppm")
        local pad=""
        [ $((k + 1)) -lt "$n" ] && pad=",pad=$((w + 2)):$h:0:0:0x2a2a2a"
        local text=""
        [ -n "${spec#*:}" ] && [ "${spec#*:}" != "$spec" ] && text=",$(label "${spec#*:}")"
        graph+="[$k:v]scale=$w:$h:flags=area$text$pad[p$k];"
        stack+="[p$k]"
    done
    if [ "$n" -gt 1 ]; then graph+="${stack}hstack=inputs=$n[v];"; else graph+="[p0]null[v];"; fi
    graph+="[v]split[a][b];[a]palettegen=max_colors=256:stats_mode=full[pal];[b][pal]paletteuse=dither=sierra2_4a"
    ffmpeg -v error -y "${inputs[@]}" -filter_complex "$graph" -loop 0 "$OUT/$out"
    echo "wrote $OUT/$out ($(du -k "$OUT/$out" | cut -f1) KiB)"
}

# sky_gif <out> <fps> <width> <height> <dir>
# One frame sequence with the sky in it, scaled to <width> × <height>. Its colors change so much and so softly that every
# frame gets a palette of its own.
sky_gif() {
    local out=$1 fps=$2 w=$3 h=$4 dir=$5
    ffmpeg -v error -y -framerate "$fps" -i "$WORK/$dir/%03d.ppm" -filter_complex \
        "scale=$w:$h:flags=area,split[a][b];[a]palettegen=max_colors=256:stats_mode=single[pal];[b][pal]paletteuse=new=1:dither=sierra2_4a" \
        -loop 0 "$OUT/$out"
    echo "wrote $OUT/$out ($(du -k "$OUT/$out" | cut -f1) KiB)"
}

if wanted turntables; then
    echo "rendering the turntables ..."
    turntable hero knot_400k 720 360 60 13 4 -sun 17 -roughness 0.15 -shadows -floor -zoom 0.88
    sky_gif hero.gif 16 720 360 hero

    for shade in flat smooth normals "pbr -roughness 0.2"; do
        # shellcheck disable=SC2086
        turntable "${shade%% *}" torus 222 190 48 38 24 -shade $shade -zoom 0.9
    done
    gif shading.gif 16 222 190 flat:flat smooth:smooth normals:normals pbr:pbr
fi

if wanted materials; then
    # from far away and cut, spheres near the edge of a wide view would look like eggs
    echo "rendering the materials ..."
    "$BIN" -model models/material_spheres.obj -shade pbr -yaw 0 -pitch 0 -zoom 1.3 -w 3840 -h 2560 -msaa 4 \
        -ppm "$WORK/materials.ppm" >/dev/null
    ffmpeg -v error -y -i "$WORK/materials.ppm" -vf "crop=1520:808,scale=920:489:flags=area" -frames:v 1 "$OUT/materials.png"
    echo "wrote $OUT/materials.png ($(du -k "$OUT/materials.png" | cut -f1) KiB)"

    # glazed tiles and metal rivets: the same material looks like paint in smooth shading
    turntable pbr_smooth bumpy_torus 440 300 60 34 10 -shade smooth -zoom 1.15
    turntable pbr_pbr bumpy_torus 440 300 60 34 10 -shade pbr -zoom 1.15
    gif pbr.gif 15 440 300 "pbr_smooth:-shade smooth" "pbr_pbr:-shade pbr"
fi

if wanted sky; then
    # the sun goes down to 4 degrees below the horizon and comes up again, slower the lower it is
    echo "rendering the sky ..."
    mkdir -p "$WORK/sky"
    frames=64
    for ((i = 0; i < frames; i++)); do
        sun=$(awk -v i="$i" -v n="$frames" \
            'BEGIN { up = (1 + cos(6.28318531 * i / n)) / 2; printf "%.3f", -4 + 44 * up ^ 1.6 }')
        "$BIN" -model models/lattice_torus.obj -sun "$sun" -shadows -floor -yaw 143 -pitch 9 -zoom 1.1 -w 1040 -h 600 \
            -ppm "$(printf '%s/sky/%03d.ppm' "$WORK" "$i")" >/dev/null
    done
    sky_gif sky.gif 13 520 300 sky
fi

if wanted panorama; then
    if [ -f "$PANORAMA" ]; then
        echo "rendering the panorama ..."
        "$BIN" -model models/material_spheres.obj -env "$PANORAMA" -shadows -floor -yaw 60 -pitch 10 -zoom 0.9 -msaa 4 \
            -w 918 -h 620 -ppm "$WORK/panorama1.ppm" >/dev/null
        "$BIN" -model models/lattice_torus.obj -env "$PANORAMA" -shadows -floor -yaw 80 -pitch 14 -zoom 1.05 -msaa 4 \
            -w 918 -h 620 -ppm "$WORK/panorama2.ppm" >/dev/null
        ffmpeg -v error -y -i "$WORK/panorama1.ppm" -i "$WORK/panorama2.ppm" -filter_complex \
            "[0:v]pad=922:620:0:0:0x2a2a2a[a];[a][1:v]hstack=inputs=2" -frames:v 1 -q:v 3 "$OUT/panorama.jpg"
        echo "wrote $OUT/panorama.jpg ($(du -k "$OUT/panorama.jpg" | cut -f1) KiB)"
    else
        echo "skipping panorama.jpg: PANORAMA isn't set to an .hdr file"
    fi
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
        graph+="[$k:v]crop=296:200:0:82,$(label "$filter")$pad[p$k];"
        k=$((k + 1))
    done
    ffmpeg -v error -y "${inputs[@]}" -filter_complex "${graph}[p0][p1][p2][p3]hstack=inputs=4" -frames:v 1 "$OUT/filtering.png"
    echo "wrote $OUT/filtering.png ($(du -k "$OUT/filtering.png" | cut -f1) KiB)"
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
        "[0:v]$crop,$(label 'msaa off'),pad=332:240:0:0:0x2a2a2a[a];[1:v]$crop,$(label '-msaa 4')[b];[a][b]hstack=inputs=2" \
        -frames:v 1 "$OUT/msaa.png"
    echo "wrote $OUT/msaa.png ($(du -k "$OUT/msaa.png" | cut -f1) KiB)"
fi

if wanted shadows; then
    # the sun stays put while the camera circles, so the shadow turns with the floor
    echo "rendering the shadows ..."
    turntable shadows knot_100k 520 330 60 24 8 -lights sun -shadows -floor -zoom 1.1
    gif shadows.gif 20 520 330 shadows:
fi

if wanted normalmaps; then
    # the same torus without and with its normal maps, the sun stays put while the camera circles
    echo "rendering the normal maps ..."
    turntable flat_bumps bumpy_torus 360 248 48 30 10 -lights sun -normalmaps off -zoom 0.85
    turntable bumps bumpy_torus 360 248 48 30 10 -lights sun -normalmaps on -zoom 0.85
    gif normalmaps.gif 16 360 248 "flat_bumps:-normalmaps off" "bumps:-normalmaps on"
fi

if wanted cutouts; then
    # the holes of the perforated torus show its inside and the floor, and let the sun through onto the floor
    echo "rendering the cutouts ..."
    turntable cutouts lattice_torus 520 330 60 24 8 -lights sun -shadows -floor -zoom 1.1
    gif cutouts.gif 20 520 330 cutouts:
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
