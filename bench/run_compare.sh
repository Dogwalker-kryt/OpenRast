#!/usr/bin/env bash
# Checks that OpenRast and llvmpipe draw the same images, then times both on every configuration of
# bench/RESULTS.md and writes $OUT/results.txt (one line per run) and $OUT/results.md (tables).
#
#   BIN      compare_llvmpipe binary       (build-compare/compare_llvmpipe)
#   MODELS   directory of the test models  (models, missing ones get generated)
#   OUT      where the results go          (build-compare)
#   FRAMES   frames per camera turn        (100)
#   REPS     runs of every configuration   (3, the report takes the best median)
#   THREADS  thread counts to compare      ("1 <cpu cores>")
#   QUICK=1  only the 1080p rows, once
#   CHECK_ONLY=1  only the image check
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-build-compare/compare_llvmpipe}
MODELS=${MODELS:-models}
OUT=${OUT:-build-compare}
FRAMES=${FRAMES:-100}
REPS=${REPS:-3}
cores=$(nproc)
THREADS=${THREADS:-$([ "$cores" -gt 1 ] && echo "1 $cores" || echo 1)}
QUICK=${QUICK:-0}
CHECK_ONLY=${CHECK_ONLY:-0}

mkdir -p "$OUT"
needed="torus textured_torus knot_100k"
[ "$CHECK_ONLY" = 1 ] || needed="$needed knot_400k"
for model in $needed; do
    [ -f "$MODELS/$model.obj" ] || python3 "$here/../scripts/gen_test_models.py" "$MODELS/$model.obj"
done

echo "image check: one frame of each, llvmpipe is the reference"
"$BIN" check "$MODELS/torus.obj" 1000 500 | grep '^CHECK'
"$BIN" check "$MODELS/textured_torus.obj" 1000 500 | grep '^CHECK'
"$BIN" check "$MODELS/textured_torus.obj" 1920 1080 -zoom 0.5 | grep '^CHECK'
"$BIN" check "$MODELS/knot_100k.obj" 1000 500 | grep '^CHECK'
"$BIN" check "$MODELS/knot_100k.obj" 1000 500 -shade normals | grep '^CHECK'
[ "$CHECK_ONLY" = 1 ] && exit 0

# zoom|model|width height|shade
configs=()
sizes=("1000 500" "1920 1080" "3840 2160")
[ "$QUICK" = 1 ] && sizes=("1920 1080") && REPS=1
for model in torus textured_torus knot_100k knot_400k; do
    for size in "${sizes[@]}"; do configs+=("1|$model|$size|smooth"); done
done
for model in torus textured_torus knot_100k; do configs+=("0.5|$model|1920 1080|smooth"); done
[ "$QUICK" = 1 ] || configs+=("0.5|textured_torus|3840 2160|smooth")
configs+=("1|knot_100k|1920 1080|normals")

results="$OUT/results.txt"
{
    echo "# cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -n 1), $(nproc) cores"
    echo "# frames: $FRAMES per camera turn, reps: $REPS"
} > "$results"

total=$(( ${#configs[@]} * $(wc -w <<< "$THREADS") * 2 * REPS ))
done_runs=0
for rep in $(seq 1 "$REPS"); do
    for config in "${configs[@]}"; do
        IFS='|' read -r zoom model size shade <<< "$config"
        for threads in $THREADS; do
            # alternate which one goes first, so neither always gets the cooler or the warmer machine
            engines="openrast llvmpipe"
            [ $((rep % 2)) -eq 0 ] && engines="llvmpipe openrast"
            for engine in $engines; do
                # shellcheck disable=SC2086 # size is two words on purpose
                "$BIN" bench "$engine" "$MODELS/$model.obj" $size -frames "$FRAMES" -threads "$threads" \
                    -shade "$shade" -zoom "$zoom" | grep '^RESULT' | sed "s/^RESULT /rep=$rep /" >> "$results"
                done_runs=$((done_runs + 1))
                printf '\r%d / %d runs' "$done_runs" "$total"
            done
        done
    done
done
echo

python3 "$here/report.py" "$results" > "$OUT/results.md"
cat "$OUT/results.md"
