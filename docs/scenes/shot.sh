#!/usr/bin/env bash
# Draws one scene at one instant, to look at: shot.sh turn 5.0 out.png
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
read -r width height _ _ < <(sed -n 's/.*<meta name="scene" content="\([0-9]* [0-9]* [0-9.]* [0-9]*\)".*/\1/p' "$here/$1.html")
profile="$(mktemp -d "${TMPDIR:-/tmp}/lune-shot.XXXXXX")"
trap 'rm -rf "$profile"' EXIT
"${CHROME:-google-chrome}" --headless=new --no-sandbox --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=1 --window-size="$width,$height" --user-data-dir="$profile" \
  --screenshot="$3" "file://$here/$1.html?t=$2" > /dev/null 2>&1
