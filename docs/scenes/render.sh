#!/usr/bin/env bash
# Renders animated scenes to GIFs in docs/media/.
#
# Each scene is a page of this directory that draws itself at the instant `?t=` gives. Its
# <meta name="scene" content="WIDTH HEIGHT SECONDS FPS"> says how to film it. Chrome takes one
# screenshot per frame and ffmpeg joins them.
#
#   docs/scenes/render.sh              every scene
#   docs/scenes/render.sh turn tracking  only these
#
# Needs google-chrome (or $CHROME) and ffmpeg.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../media"
chrome="${CHROME:-google-chrome}"
jobs="${JOBS:-8}"

if [ "$#" -gt 0 ]; then
  scenes=("$@")
else
  scenes=()
  for page in "$here"/*.html; do
    if grep -q '<meta name="scene"' "$page"; then
      scenes+=("$(basename "$page" .html)")
    fi
  done
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/lune-scenes.XXXXXX")"
trap 'rm -rf "$work"' EXIT

shoot() {
  local page="$1" width="$2" height="$3" time="$4" frame="$5" profile="$6"
  "$chrome" --headless=new --no-sandbox --disable-gpu --hide-scrollbars \
    --force-device-scale-factor=1 --window-size="$width,$height" \
    --user-data-dir="$profile" --screenshot="$frame" \
    "file://$page?t=$time" > /dev/null 2>&1
}
export -f shoot
export chrome

for scene in "${scenes[@]}"; do
  page="$here/$scene.html"
  read -r width height seconds fps < <(
    sed -n 's/.*<meta name="scene" content="\([0-9]* [0-9]* [0-9.]* [0-9]*\)".*/\1/p' "$page"
  )
  frames="$(awk -v s="$seconds" -v f="$fps" 'BEGIN { printf "%d", s * f }')"
  echo "$scene: $frames frames of ${width}x${height}"
  mkdir -p "$work/$scene"
  seq 0 $((frames - 1)) | xargs -P "$jobs" -I{} bash -c '
    n="$1"; scene="$2"; page="$3"; width="$4"; height="$5"; seconds="$6"; frames="$7"; work="$8"
    time="$(awk -v n="$n" -v s="$seconds" -v f="$frames" "BEGIN { printf \"%.4f\", n * s / f }")"
    shoot "$page" "$width" "$height" "$time" "$(printf "%s/%s/frame_%04d.png" "$work" "$scene" "$n")" "$work/profile_$n"
    rm -rf "$work/profile_$n"
  ' _ {} "$scene" "$page" "$width" "$height" "$seconds" "$frames" "$work"
  ffmpeg -loglevel error -y -framerate "$fps" -i "$work/$scene/frame_%04d.png" \
    -vf "split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
    -loop 0 "$out/$scene.gif"
  echo "$scene: $(du -h "$out/$scene.gif" | cut -f1)"
done
