#!/usr/bin/env bash
# Render the three scenes to ../out. NixOS can't run Remotion's own Chrome, so use nixpkgs' Chromium.
cd "$(dirname "$0")/chesser-video"
exec nix-shell -p chromium --run '
  export CHROMIUM_PATH=$(which chromium)
  for id in Hook Cursor Explainer; do
    npx remotion render src/index.ts "$id" "../out/$id.mp4" --codec=h264 --crf=16
  done
'
