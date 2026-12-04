#!/usr/bin/env bash
# Prepares this repo to run on a Jetson that is ALREADY set up and used for other work (the
# professor's): ROS 2, the ZED SDK and the ZED ROS 2 wrapper are expected to be installed.
#
#   bash setup_jetson.sh           prepare (needs internet the first time)
#   bash setup_jetson.sh --check   only report what is there and what is missing; changes nothing
#
# What it does NOT do: no sudo, no apt, no ZED SDK or wrapper installs, no changes to the power mode,
# boot services, ~/.bashrc or anything system-wide. Everything it adds stays inside this folder:
#   .venv/            Python environment for our code. It sees the Jetson's own ROS 2, TensorRT and
#                     PyTorch, and only adds what is missing (Ultralytics etc.) without replacing them.
#   .ros_ws/          only if vision_msgs is missing: built here from source, for our use only
#   yolo11s*.pt/.engine, osnet_*_msmt17.pth       model weights and the TensorRT engine
#   .vgs_config       where ROS 2 and the ZED wrapper live, which ZED this is; read by run_jetson.sh
# To undo everything: delete those files (or the whole folder).
set -eo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
VENV="${VGS_VENV:-$HERE/.venv}"
WS="$HERE/.ros_ws"
CONFIG="$HERE/.vgs_config"
MODEL="${MODEL:-yolo11s.pt}"
IMGSZ="${IMGSZ:-640}"
ULTRALYTICS="ultralytics==8.4.226"      # the version this code was tested with
TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"

CHECK=0
case "${1:-}" in
  --check) CHECK=1 ;;
  "") ;;
  *) echo "usage: bash setup_jetson.sh [--check]"; exit 2 ;;
esac

step() { echo; echo "=== $* ==="; }
ok() { printf '  ok       %s\n' "$1"; }
info() { printf '  note     %s\n' "$1"; }
missing() { printf '  MISSING  %s\n' "$1"; MISSING=1; }
die() { echo; echo "Stopped: $*" >&2; exit 1; }
MISSING=0

# ---------------------------------------------------------------- what is on this Jetson
step "This Jetson"
L4T=""
[ -f /etc/nv_tegra_release ] && L4T=$(sed -nE 's/^# R([0-9]+) \(release\), REVISION: ([0-9]+)\..*/\1.\2/p' /etc/nv_tegra_release)
if [ -n "$L4T" ]; then
  ok "Jetson, L4T $L4T ($(lsb_release -ds 2>/dev/null || echo Linux))"
elif [ "$CHECK" = 1 ]; then
  missing "not a Jetson (no /etc/nv_tegra_release)"
else
  die "this is not a Jetson. On a laptop use setup_zed.sh."
fi

# ROS 2: a native install in /opt/ros (Humble on JetPack 6).
ROS_SETUP=""
for d in humble iron jazzy; do
  [ -f "/opt/ros/$d/setup.bash" ] && { ROS_SETUP="/opt/ros/$d/setup.bash"; break; }
done
if [ -z "$ROS_SETUP" ]; then
  missing "ROS 2 in /opt/ros (if ROS 2 runs in a Docker container here, this repo has to run in that container)"
  [ "$CHECK" = 1 ] || die "no native ROS 2 found. Ask how ROS 2 is run on this Jetson."
else
  ok "ROS 2: $ROS_SETUP"
fi
DISTRO=$(basename "$(dirname "$ROS_SETUP")" 2>/dev/null || true)

ros_python() {   # ros_python "<extra setup files>" <python args>: system python3 with ROS 2 sourced
  local extra="$1"; shift
  bash -c "source '$ROS_SETUP' >/dev/null 2>&1; for f in $extra; do source \"\$f\" >/dev/null 2>&1; done; python3 $*" 2>/dev/null
}
if [ -n "$ROS_SETUP" ]; then
  if ros_python "" -c "'import rclpy'"; then ok "rclpy"; else missing "rclpy (ROS 2 Python)"; fi
  if ros_python "" -c "'import cv_bridge'"; then ok "cv_bridge"; else missing "cv_bridge: ask for ros-$DISTRO-cv-bridge to be installed"; fi
fi
if python3 -c "import tensorrt" 2>/dev/null; then
  ok "TensorRT $(python3 -c 'import tensorrt; print(tensorrt.__version__)')"
else
  info "TensorRT Python bindings not found: YOLO will run with PyTorch on the GPU (slower)"
fi

# ZED SDK (informational: the wrapper needs it, we don't call it directly).
h=/usr/local/zed/include/sl/Camera.hpp
if [ -f "$h" ]; then
  ok "ZED SDK $(sed -nE 's/^#define ZED_SDK_MAJOR_VERSION ([0-9]+).*/\1/p' $h).$(sed -nE 's/^#define ZED_SDK_MINOR_VERSION ([0-9]+).*/\1/p' $h)"
else
  info "ZED SDK not found in /usr/local/zed"
fi

# ZED ROS 2 wrapper: look in the usual colcon workspaces on this Jetson.
ZED_SETUP=""
for ws in "${ZED_WS:-}" "$HOME/zed_ws" "$HOME/ros2_ws" "$HOME/colcon_ws" "$HOME/ws" "$HOME"/*_ws /opt/zed_ws /opt/ros2_ws; do
  if [ -n "$ws" ] && [ -f "$ws/install/zed_wrapper/share/zed_wrapper/package.xml" ]; then
    ZED_SETUP="$ws/install/setup.bash"; break
  fi
done
if [ -z "$ZED_SETUP" ] && [ -n "$ROS_SETUP" ] && \
   bash -c "source '$ROS_SETUP'; ros2 pkg prefix zed_wrapper" >/dev/null 2>&1; then
  ZED_SETUP="(in the ROS 2 install)"
fi
if [ -n "$ZED_SETUP" ]; then
  ok "ZED ROS 2 wrapper: $ZED_SETUP"
else
  info "ZED ROS 2 wrapper workspace not found (set ZED_WS=/path/to/workspace if it is elsewhere)."
  info "  Without it, run_jetson.sh still works with a ZED started the usual way on this Jetson."
fi

# vision_msgs (for /perception/detections and /perception/tracks).
VISION=""
if [ -n "$ROS_SETUP" ]; then
  if ros_python "" -c "'import vision_msgs'"; then
    VISION="system"; ok "vision_msgs"
  elif [ -f "$WS/install/setup.bash" ] && ros_python "$WS/install/setup.bash" -c "'import vision_msgs'"; then
    VISION="local"; ok "vision_msgs (built in .ros_ws)"
  else
    info "vision_msgs not installed: setup builds it in .ros_ws (no sudo)"
  fi
fi

# PyTorch: the Jetson's own, if it can use the GPU.
torch_error() {   # nothing if PyTorch + torchvision work on the GPU with this python, else the error
  "$1" - <<'EOF' 2>&1 | tail -1 || true
import torch, torchvision
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
torchvision.ops.nms(torch.zeros((1, 4), device="cuda"), torch.zeros(1, device="cuda"), 0.5)
EOF
}
SYS_TORCH=$(torch_error python3)
if [ -z "$SYS_TORCH" ]; then
  ok "PyTorch with CUDA (the Jetson's own: $(python3 -c 'import torch; print(torch.__version__)'))"
else
  info "the Jetson's own PyTorch can't be used ($SYS_TORCH): setup puts a Jetson build in .venv"
fi

# Our own files.
if [ -x "$VENV/bin/python" ]; then ok "Python environment $VENV"; else missing "Python environment $VENV"; fi
if [ -f "$HERE/${MODEL%.pt}_${IMGSZ}_fp16.engine" ]; then ok "TensorRT engine ${MODEL%.pt}_${IMGSZ}_fp16.engine"
else missing "TensorRT engine for $MODEL (built by setup)"; fi
for w in osnet_ibn_x1_0 osnet_x0_5; do
  if [ -s "$HERE/${w}_msmt17.pth" ]; then ok "OSNet re-ID weights $w"; else missing "OSNet re-ID weights $w"; fi
done
if [ -f "$CONFIG" ]; then ok "settings file .vgs_config"; else missing "settings file .vgs_config"; fi
if [ -n "$ROS_SETUP" ]; then
  running=$(timeout 10 bash -c "source '$ROS_SETUP' >/dev/null 2>&1; ros2 topic list" 2>/dev/null \
    | grep -E "/(rgb/color/rect/image|rgb/image_rect_color)$" | head -1 || true)
  [ -n "$running" ] && info "a ZED is publishing right now ($running): run_jetson.sh will use it"
fi

if [ "$CHECK" = 1 ]; then
  echo
  if [ "$MISSING" = 0 ]; then echo "Ready: ./run_jetson.sh"
  else echo "Run 'bash setup_jetson.sh' to add what is missing (only inside this folder)."; fi
  exit 0
fi

# ---------------------------------------------------------------- Python environment
step "Python environment ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  # --system-site-packages: sees the Jetson's ROS 2, cv_bridge, TensorRT, OpenCV and PyTorch.
  if ! python3 -m venv --system-site-packages "$VENV" 2>/dev/null; then
    # python3-venv (ensurepip) is not installed, and we don't use sudo: a venv without pip, then pip.
    rm -rf "$VENV"
    python3 -m venv --system-site-packages --without-pip "$VENV"
    curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python" - -q
  fi
fi
PIP="$VENV/bin/python -m pip"
$PIP install -q --upgrade pip
CONSTRAINTS="$VENV/constraints.txt"
echo "numpy<2" > "$CONSTRAINTS"   # ROS 2 Humble's cv_bridge is built against NumPy 1
echo "ok"

step "PyTorch"
if [ -z "$(torch_error "$VENV/bin/python")" ]; then
  echo "ok: using PyTorch $("$VENV/bin/python" -c 'import torch; print(torch.__version__)') with CUDA"
elif "$VENV/bin/python" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  # PyTorch works but torchvision is missing: add the matching Jetson build, without touching torch.
  tv=$("$VENV/bin/python" -c "import torch; m=int(torch.__version__.split('.')[1]); print(f'0.{m + 15}')")
  $PIP install --no-deps "torchvision==$tv.*" --index-url "$TORCH_INDEX" \
    || echo "Could not install torchvision $tv from $TORCH_INDEX"
else
  $PIP install -c "$CONSTRAINTS" "torch==2.8.0" "torchvision==0.23.0" --index-url "$TORCH_INDEX" \
    || echo "Could not install PyTorch for Jetson from $TORCH_INDEX (internet?)"
fi
err=$(torch_error "$VENV/bin/python")
if [ -n "$err" ]; then
  echo "PyTorch can't use the GPU: $err"
  case "$err" in
    *libcudss*) echo "The Jetson is missing NVIDIA's cuDSS library, which an admin (sudo) has to install once:"
                echo "  https://docs.ultralytics.com/guides/nvidia-jetson/ (cuDSS step)" ;;
    *libcusparseLt*) echo "The Jetson is missing NVIDIA's cuSPARSELt library, which an admin (sudo) has to install once:"
                echo "  https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/ (prerequisites)" ;;
  esac
  die "PyTorch with CUDA is required. Nothing outside this folder was changed."
fi

step "Ultralytics and the other Python packages"
# --no-deps, then its dependencies except torch / torchvision: pip must never swap the Jetson's
# CUDA PyTorch for a CPU build from PyPI.
$PIP install -q --no-deps "$ULTRALYTICS"
deps=$("$VENV/bin/python" - <<'EOF'
import re
from importlib.metadata import requires
out = []
for r in requires("ultralytics") or []:
    if "extra ==" in r:
        continue
    name = re.split(r"[ <>=!~;\[]", r, maxsplit=1)[0].lower()
    if name in ("torch", "torchvision"):
        continue
    if name.startswith("opencv"):
        try:
            import cv2  # noqa: F401  the Jetson's own OpenCV is fine (often built with CUDA / GStreamer)
            continue
        except ImportError:
            r = "opencv-python<4.11"   # the last versions that work with NumPy 1
    out.append(r.split(";")[0].strip())
print("\n".join(out))
EOF
)
mapfile -t dep_list <<<"$deps"
$PIP install -q -c "$CONSTRAINTS" "${dep_list[@]}" "lap>=0.5.12" onnx onnxslim gdown
[ -z "$(torch_error "$VENV/bin/python")" ] || die "a package replaced PyTorch in .venv; delete .venv and run again"
bash -c "source '$ROS_SETUP' >/dev/null 2>&1; '$VENV/bin/python' -c 'import rclpy, cv_bridge, ultralytics, cv2; print(\"ok: ultralytics\", ultralytics.__version__)'"

# ---------------------------------------------------------------- vision_msgs
if [ -z "$VISION" ]; then
  step "vision_msgs (built in .ros_ws, for this repo only)"
  if bash -c "source '$ROS_SETUP'; command -v colcon" >/dev/null 2>&1; then
    mkdir -p "$WS/src"
    [ -d "$WS/src/vision_msgs" ] || git clone -q --depth 1 --branch 4.1.1 \
      https://github.com/ros-perception/vision_msgs.git "$WS/src/vision_msgs"
    if (cd "$WS" && bash -c "source '$ROS_SETUP' && colcon build --packages-select vision_msgs \
          --cmake-args -DBUILD_TESTING=OFF" > "$WS/build.log" 2>&1); then
      echo "ok: built"
      VISION="local"
    else
      echo "Could not build it (log: $WS/build.log). The node still runs; only /perception/detections"
      echo "and /perception/tracks are off until ros-$DISTRO-vision-msgs is installed."
    fi
  else
    echo "colcon is not installed, so vision_msgs can't be built here. The node still runs; only"
    echo "/perception/detections and /perception/tracks are off until ros-$DISTRO-vision-msgs is installed."
  fi
fi

# ---------------------------------------------------------------- models
step "YOLO model $MODEL and its TensorRT engine (the first build takes 5-15 minutes of GPU time)"
engine="$HERE/${MODEL%.pt}_${IMGSZ}_fp16.engine"
if [ -f "$engine" ]; then
  echo "already built: $(basename "$engine")"
elif "$VENV/bin/python" -c "import tensorrt" 2>/dev/null; then
  (cd "$HERE" && "$VENV/bin/python" -c "
from detector import export_engine
print('built', export_engine('$MODEL', $IMGSZ))
")
else
  (cd "$HERE" && "$VENV/bin/python" -c "from ultralytics import YOLO; YOLO('$MODEL')")
  echo "No TensorRT Python bindings: YOLO runs with PyTorch on the GPU instead."
fi

step "Person re-identification models (OSNet, from torchreid's model zoo on Google Drive)"
# osnet_ibn_x1_0: full size, copes better with new viewpoints and lighting; the default on the GPU.
# osnet_x0_5: small and fast; the fallback (and the default on a CPU).
for model in "osnet_ibn_x1_0 1q3Sj2ii34NlfxA4LvmHdWO_75NDRmECJ" "osnet_x0_5 1DHgmb6XV4fwG3n-CnCM0zdL9nMsZ9_RF"; do
  set -- $model
  REID_WEIGHTS="$HERE/${1}_msmt17.pth"
  if [ ! -s "$REID_WEIGHTS" ]; then
    "$VENV/bin/gdown" --quiet "https://drive.google.com/uc?id=$2" -O "$REID_WEIGHTS" || rm -f "$REID_WEIGHTS"
  fi
  if (cd "$HERE" && "$VENV/bin/python" -c "
from reidentifier import OSNetExtractor
import numpy as np
f = OSNetExtractor('$REID_WEIGHTS', device='cuda:0').extract(np.zeros((256, 128, 3), np.uint8))
assert f is not None and f.shape == (512,)
print('ok: OSNet $1 works on the GPU')
"); then :; else
    echo "Could not download or load the $1 weights. Re-identification falls back to the other OSNet"
    echo "model, or to clothing colors (less accurate). Download the $1 MSMT17 model from"
    echo "  https://drive.google.com/file/d/$2/view"
    echo "save it as $REID_WEIGHTS and run this script again."
  fi
done

# ---------------------------------------------------------------- settings
step "ZED model (only used if run_jetson.sh has to start the ZED itself)"
ZED_MODEL="${ZED_MODEL:-$(sed -nE 's/^ZED_MODEL=(.*)$/\1/p' "$CONFIG" 2>/dev/null)}"
if [ -z "$ZED_MODEL" ]; then
  guess=""
  usb=$(lsusb 2>/dev/null | grep -i "2b03:" || true)
  case "$usb" in
    *"ZED 2i"*|*"ZED-2i"*) guess=zed2i ;;
    *"ZED 2"*|*"ZED-2"*) guess=zed2 ;;
    *"ZED-M"*|*"ZED Mini"*|*"ZED M"*) guess=zedm ;;
    *ZED*) guess=zed ;;
  esac
  [ -n "$usb" ] && echo "Found on USB: $usb"
  read -r -p "Which ZED is it? (zed, zedm, zed2, zed2i, zedx, zedxm)${guess:+ [$guess]}: " ZED_MODEL
  ZED_MODEL="${ZED_MODEL:-${guess:-zed2i}}"
fi
[ "$ZED_SETUP" = "(in the ROS 2 install)" ] && ZED_SETUP=""
EXTRA_SETUP=""
[ "$VISION" = "local" ] && EXTRA_SETUP="$WS/install/setup.bash"
cat > "$CONFIG" <<EOF
# Written by setup_jetson.sh; read by run_jetson.sh. Safe to edit.
ROS_SETUP=$ROS_SETUP
ZED_SETUP=$ZED_SETUP
EXTRA_SETUP=$EXTRA_SETUP
VGS_VENV=$VENV
ZED_MODEL=$ZED_MODEL
EOF
echo "ok: saved in .vgs_config"

echo
echo "Ready. Start with:   ./run_jetson.sh"
echo "It uses the ZED if it is already running, and serves the web dashboard on port 8080."
