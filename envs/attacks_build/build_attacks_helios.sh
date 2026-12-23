#!/usr/bin/env bash
# Build the Helios attacks overlay venv $SCRATCH/envs/attacks (aarch64; run inside a GH200 job after
# `source envs/activate_sd_helios.sh`). See envs/attacks-aarch64.md.
#   * venv on ML-bundle/25.10 Python 3.13.5 with system site packages (same base as $SCRATCH/envs/sd);
#   * a .pth that adds the sd venv's site-packages (site.addsitedir, so its .pth files -- taming, clip -- apply):
#     torch / diffusers / transformers / accelerate / onnxruntime are the sd venv's, nothing in it is changed;
#   * on top, --no-deps, offline from $SCRATCH/envbuild/attacks_wheels (pip download on the login node):
#     fastargs @ Phoveran bbe56d1 (UD's attack.py), natsort 8.4.0, webdataset 0.2.100, braceexpand 0.1.7,
#     terminaltables 3.1.10;
#   * bin/accelerate = this python -m accelerate.commands.accelerate_cli (CCE's `accelerate launch`).
# Idempotent: rebuilds only when bin/python or the marker is missing.
set -euo pipefail
A="${BARRIER_ATTACKS_VENV:-$SCRATCH/envs/attacks}"
SD="${SD_VENV:-$SCRATCH/envs/sd}"
W="${ATTACKS_WHEELS:-$SCRATCH/envbuild/attacks_wheels}"
if [ -f "$A/.barrier_built" ] && [ -x "$A/bin/python" ]; then echo "attacks venv present: $A"; exit 0; fi
[ "$(uname -m)" = aarch64 ] || { echo "build on a GH200 compute node" >&2; exit 2; }
rm -rf "$A"
SYS_PY="$(sed -n 's/^executable = //p' "$SD/pyvenv.cfg")"
"$SYS_PY" -m venv --system-site-packages --without-pip "$A"
SP_SD="$("$SD/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
SP_A="$("$A/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "import site; site.addsitedir('$SP_SD')" > "$SP_A/_barrier_sd_overlay.pth"
# pip of the sd venv, installing into the overlay prefix only
PIP_CONFIG_FILE=/dev/null "$A/bin/python" -m pip install --no-index --no-deps --no-build-isolation \
    --no-warn-script-location --prefix "$A" "$W"/fastargs-*.zip "$W"/natsort-*.whl "$W"/webdataset-*.whl \
    "$W"/braceexpand-*.whl "$W"/terminaltables-*.whl
cat > "$A/bin/accelerate" <<'SH'
#!/bin/sh
exec "$(dirname "$0")/python" -m accelerate.commands.accelerate_cli "$@"
SH
chmod +x "$A/bin/accelerate"
"$A/bin/python" - <<'PY'
import sys, importlib
for m in ("fastargs", "natsort", "webdataset", "torch", "diffusers", "transformers", "accelerate", "onnxruntime", "cv2"):
    mod = importlib.import_module(m)
    print(f"{m:14s} {getattr(mod, '__version__', '?'):12s} {getattr(mod, '__file__', '')}")
import torch; print("cuda", torch.cuda.is_available(), sys.executable)
PY
"$A/bin/python" -m pip freeze --path "$SP_A" > "$A/overlay.freeze.txt"
touch "$A/.barrier_built"
echo "ATTACKS_BUILD_DONE $A"
