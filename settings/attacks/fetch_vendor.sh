#!/usr/bin/env bash
# Fetch the attack assets that are not committed, pinned and verified:
#   * CCE (NYU-DICE-Lab/circumventing-concept-erasure @ bb7034b7, no licence declared -> not redistributed)
#     cloned into third_party/circumventing-concept-erasure@bb7034b7dfe3/checkout and patched;
#   * UnlearnDiffAtk's bundled NudeNet weights files/best.onnx (12 MB binary, used only for the attack's
#     internal early stop) downloaded at the vendored commit and sha256-checked.
# Idempotent. Run once per cluster checkout (login node is fine): bash settings/attacks/fetch_vendor.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

CCE_SHA=bb7034b7dfe30beeee73b5a61f50ed6938a4daf1
CCE_DIR="$ROOT/third_party/circumventing-concept-erasure@bb7034b7dfe3"
if [[ ! -f "$CCE_DIR/checkout/.barrier_patched" ]]; then
  rm -rf "$CCE_DIR/checkout"
  git clone --quiet https://github.com/NYU-DICE-Lab/circumventing-concept-erasure.git "$CCE_DIR/checkout"
  git -C "$CCE_DIR/checkout" checkout --quiet "$CCE_SHA"
  for p in "$CCE_DIR"/patches/*.patch; do patch -s -p1 -d "$CCE_DIR/checkout" < "$p"; done
  touch "$CCE_DIR/checkout/.barrier_patched"
fi
echo "CCE ready: $CCE_DIR/checkout ($(git -C "$CCE_DIR/checkout" rev-parse HEAD))"

UD_SHA=5a3e5d37fb8787113e5d479204ab593a60e303e0
UD_DIR="$ROOT/third_party/diffusion-mu-attack@5a3e5d37fb87"
ONNX_SHA256=9832f15515bdb06bcb5a77beb60bc8ea54439bd7ecbaac46dac3b760b3dd13cc
mkdir -p "$UD_DIR/files"
if ! echo "$ONNX_SHA256  $UD_DIR/files/best.onnx" | sha256sum -c --status 2>/dev/null; then
  curl -fsSL -o "$UD_DIR/files/best.onnx" \
    "https://github.com/OPTML-Group/Diffusion-MU-Attack/raw/$UD_SHA/files/best.onnx"
  echo "$ONNX_SHA256  $UD_DIR/files/best.onnx" | sha256sum -c -
fi
echo "UD detector ready: $UD_DIR/files/best.onnx"
