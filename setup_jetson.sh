#!/usr/bin/env bash
# One-time setup on the drone's Jetson Orin Nano (JetPack 6 = Ubuntu 22.04) with a ZED camera.
# Needs internet and asks for your password. Safe to re-run: every step is skipped if done already.
#
#   bash setup_jetson.sh              install everything
#   bash setup_jetson.sh --check      only report what is installed / missing
#   bash setup_jetson.sh --autostart  also start the perception stack at every boot (systemd)
#   bash setup_jetson.sh --max-power  also switch the Jetson to its fastest power mode
#
# Installs: ROS 2 Humble (base) + cv_bridge + vision_msgs + rosbag2, the ZED SDK and the ZED ROS 2
# wrapper (in ~/zed_ws, shared with the mapping team's ArnavSingh121/Proj_1 setup), PyTorch built
# for Jetson, Ultralytics, a TensorRT engine of the YOLO model, the OSNet re-ID weights, and the
# `jetson-demo` command. The ZED SDK / wrapper steps follow Proj_1's jetson/install.sh.
set -eo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
VENV="$HOME/yolo_ros2_env"
ZED_WS="${ZED_WS:-$HOME/zed_ws}"
ZED_REPO=https://github.com/stereolabs/zed-ros2-wrapper.git
MODEL="${MODEL:-yolo11s.pt}"
IMGSZ="${IMGSZ:-640}"
ULTRALYTICS="ultralytics==8.4.226"      # the version this code was tested with
TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"
APT_PKGS="ros-humble-ros-base ros-humble-cv-bridge ros-humble-vision-msgs ros-humble-rosbag2 \
  ros-humble-rosbag2-storage-default-plugins python3-colcon-common-extensions python3-rosdep \
  python3-venv python3-pip zstd git curl build-essential"

CHECK=0; AUTOSTART=0; MAXPOWER=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --autostart) AUTOSTART=1 ;;
    --max-power) MAXPOWER=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

step() { echo; echo "=== $* ==="; }
ok() { printf '  ok       %s\n' "$1"; }
missing() { printf '  MISSING  %s\n' "$1"; MISSING=1; }
die() { echo "error: $*" >&2; exit 1; }

# ZED SDK + matching wrapper release for this L4T (same table as Proj_1's install.sh).
zed_versions_for() {
  case "$1" in
    36.4) echo "5.5 v5.5.0" ;;
    36.3) echo "5.2 v5.2.2" ;;
    *) return 1 ;;
  esac
}
L4T=""
if [ -f /etc/nv_tegra_release ]; then
  L4T=$(sed -nE 's/^# R([0-9]+) \(release\), REVISION: ([0-9]+)\..*/\1.\2/p' /etc/nv_tegra_release)
fi
[ -n "$L4T" ] || die "not a Jetson (no /etc/nv_tegra_release). For a laptop use setup_zed.sh."
versions=$(zed_versions_for "$L4T") || die "L4T $L4T is not supported: needs JetPack 6 (L4T 36.3 or 36.4)."
read -r ZED_SDK ZED_TAG <<<"$versions"
ZED_URL="https://download.stereolabs.com/zedsdk/$ZED_SDK/l4t$L4T/jetsons"

installed_sdk() {
  local h=/usr/local/zed/include/sl/Camera.hpp
  [ -f "$h" ] || return 1
  printf '%s.%s\n' "$(sed -nE 's/^#define ZED_SDK_MAJOR_VERSION ([0-9]+).*/\1/p' "$h")" \
    "$(sed -nE 's/^#define ZED_SDK_MINOR_VERSION ([0-9]+).*/\1/p' "$h")"
}
wrapper_built() { [ -f "$ZED_WS/install/zed_wrapper/share/zed_wrapper/package.xml" ]; }
engine_file() { echo "$HERE/${MODEL%.pt}_${IMGSZ}_fp16.engine"; }
torch_error() {   # prints nothing if PyTorch works on the GPU, else the error
  "$VENV/bin/python" - <<'EOF' 2>&1 | tail -1 || true
import torch, torchvision
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
torchvision.ops.nms(torch.zeros((1, 4), device="cuda"), torch.zeros(1, device="cuda"), 0.5)
EOF
}

# ---------------------------------------------------------------- --check
if [ "$CHECK" = 1 ]; then
  MISSING=0
  echo "Jetson L4T $L4T -> ZED SDK $ZED_SDK, ZED ROS 2 wrapper $ZED_TAG"
  [ "$(lsb_release -rs 2>/dev/null)" = 22.04 ] && ok "Ubuntu 22.04" || missing "Ubuntu 22.04"
  [ -d /usr/local/cuda ] && ok "CUDA" || missing "CUDA (sudo apt install nvidia-jetpack)"
  for p in $APT_PKGS; do dpkg -s "$p" >/dev/null 2>&1 && ok "$p" || missing "$p"; done
  sdk=$(installed_sdk || true)
  [ "$sdk" = "$ZED_SDK" ] && ok "ZED SDK $sdk" || missing "ZED SDK $ZED_SDK (installed: ${sdk:-none})"
  wrapper_built && ok "ZED ROS 2 wrapper in $ZED_WS" || missing "ZED ROS 2 wrapper in $ZED_WS"
  [ -x "$VENV/bin/python" ] && ok "Python environment $VENV" || missing "Python environment $VENV"
  if [ -x "$VENV/bin/python" ]; then
    e=$(torch_error); [ -z "$e" ] && ok "PyTorch with CUDA" || missing "PyTorch with CUDA ($e)"
    "$VENV/bin/python" -c "import ultralytics, tensorrt" 2>/dev/null && ok "Ultralytics + TensorRT" \
      || missing "Ultralytics + TensorRT in $VENV"
  fi
  [ -f "$(engine_file)" ] && ok "TensorRT engine $(basename "$(engine_file)")" || missing "TensorRT engine $(engine_file)"
  [ -s "$HERE/osnet_x0_5_msmt17.pth" ] && ok "OSNet re-ID weights" || missing "OSNet re-ID weights"
  grep -q "^alias jetson-demo=" ~/.bashrc 2>/dev/null && ok "jetson-demo command" || missing "jetson-demo command"
  echo
  [ "$MISSING" = 0 ] && echo "Everything is installed." || { echo "Run: bash setup_jetson.sh"; exit 1; }
  exit 0
fi

[ "$(uname -m)" = aarch64 ] || die "expected an arm64 Jetson, got $(uname -m)"
[ "$(lsb_release -rs)" = 22.04 ] || die "expected Ubuntu 22.04 (JetPack 6), got $(lsb_release -ds)"
echo "Jetson L4T $L4T -> ZED SDK $ZED_SDK, ZED ROS 2 wrapper $ZED_TAG"
sudo -v

# ---------------------------------------------------------------- ZED model
step "ZED camera model"
ZED_MODEL="${ZED_MODEL:-$(sed -nE "s/^export ZED_MODEL=(.*)$/\1/p" ~/.bashrc 2>/dev/null | tail -1)}"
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
  ZED_MODEL="${ZED_MODEL:-$guess}"
fi
case "$ZED_MODEL" in zed|zedm|zed2|zed2i|zedx|zedxm|zedxonegs|zedxone4k|virtual) ;; *) die "unknown ZED model '$ZED_MODEL'";; esac
sed -i '/^export ZED_MODEL=/d' ~/.bashrc
echo "export ZED_MODEL=$ZED_MODEL" >> ~/.bashrc
echo "ok: $ZED_MODEL (change later with: jetson-demo camera_model:=<model>)"

# ---------------------------------------------------------------- ROS 2
step "ROS 2 Humble and packages"
if ! dpkg -s ros2-apt-source >/dev/null 2>&1 && [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  sudo apt-get update && sudo apt-get install -y curl software-properties-common
  sudo add-apt-repository -y universe
  ver=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
    | grep -F tag_name | awk -F'"' '{print $4}')
  curl -fL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.$(lsb_release -cs)_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi
need=()
for p in $APT_PKGS; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
if [ ${#need[@]} -gt 0 ]; then
  sudo apt-get update
  sudo apt-get install -y "${need[@]}"
fi
[ -d /usr/local/cuda ] || sudo apt-get install -y nvidia-jetpack
# TensorRT's Python bindings come with JetPack; the venv sees them via --system-site-packages.
python3 -c "import tensorrt" 2>/dev/null || sudo apt-get install -y python3-libnvinfer
[ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || sudo rosdep init
rosdep update >/dev/null
echo "ok"

# ---------------------------------------------------------------- ZED SDK + wrapper
step "ZED SDK $ZED_SDK"
# Keeps the AI module (all SDK 5 depth modes are neural) and the tools (ZED_Explorer, ZED_Diagnostic).
if [ "$(installed_sdk || true)" = "$ZED_SDK" ]; then
  echo "already installed"
else
  run="$HOME/Downloads/ZED_SDK_L4T${L4T}_v${ZED_SDK}.zstd.run"
  mkdir -p "$HOME/Downloads"
  [ -f "$run" ] || curl -fL -o "$run" "$ZED_URL"
  chmod +x "$run"
  "$run" -- silent skip_python skip_hub
fi

step "ZED ROS 2 wrapper $ZED_TAG in $ZED_WS"
mkdir -p "$ZED_WS/src"
if [ ! -d "$ZED_WS/src/zed-ros2-wrapper" ]; then
  git clone --depth 1 --branch "$ZED_TAG" "$ZED_REPO" "$ZED_WS/src/zed-ros2-wrapper"
fi
if wrapper_built; then
  echo "already built"
else
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
  (cd "$ZED_WS" && rosdep install --from-paths src --ignore-src -r -y --rosdistro humble)
  # About 3 GB of RAM per compile job: an 8 GB Orin Nano builds 2 at a time instead of running out.
  jobs=$(( $(free -g | awk '/^Mem:/{print $2}') / 3 )); [ "$jobs" -ge 1 ] || jobs=1
  (cd "$ZED_WS" && MAKEFLAGS="-j$jobs" colcon build --symlink-install --packages-up-to zed_wrapper \
    --parallel-workers 1 --cmake-args=-DCMAKE_BUILD_TYPE=Release)
fi

# ---------------------------------------------------------------- Python + PyTorch
step "Python environment ($VENV) with PyTorch for Jetson"
if [ ! -x "$VENV/bin/python" ]; then
  # --system-site-packages: sees ROS 2 (rclpy, cv_bridge) and JetPack's TensorRT.
  python3 -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
if "$VENV/bin/python" -c "import torch" 2>/dev/null && [ -z "$(torch_error)" ]; then
  echo "PyTorch with CUDA already works"
else
  # A CPU-only torch from PyPI (e.g. pulled in by ultralytics) must go first.
  "$VENV/bin/pip" uninstall -y -q torch torchvision 2>/dev/null || true
  "$VENV/bin/pip" install "torch==2.8.0" "torchvision==0.23.0" --index-url "$TORCH_INDEX"
fi
err=$(torch_error)
if [[ "$err" == *libcudss* ]]; then
  echo "Installing cuDSS (PyTorch for Jetson needs it; steps from the Ultralytics Jetson guide)"
  deb=/tmp/cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
  curl -fL -o "$deb" https://developer.download.nvidia.com/compute/cudss/0.7.1/local_installers/cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
  sudo dpkg -i "$deb"
  sudo cp /var/cudss-local-tegra-repo-ubuntu2204-0.7.1/cudss-*-keyring.gpg /usr/share/keyrings/
  sudo apt-get update && sudo apt-get -y install cudss
  err=$(torch_error)
fi
if [[ "$err" == *libcusparseLt* ]]; then
  echo "Installing cuSPARSELt (PyTorch for Jetson needs it; NVIDIA's PyTorch-for-Jetson prerequisite)"
  name=libcusparse_lt-linux-sbsa-0.5.2.1-archive
  (cd /tmp && curl -fL -O "https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/$name.tar.xz" \
     && tar xf "$name.tar.xz" && sudo cp -a "$name"/include/* /usr/local/cuda/include/ \
     && sudo cp -a "$name"/lib/* /usr/local/cuda/lib64/ && sudo ldconfig)
  err=$(torch_error)
fi
if [ -n "$err" ]; then
  echo "PyTorch does not work on the GPU: $err"
  echo "Trying the PyTorch wheels from the Ultralytics Jetson guide instead."
  "$VENV/bin/pip" uninstall -y -q torch torchvision || true
  "$VENV/bin/pip" install \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.10.0-cp310-cp310-linux_aarch64.whl \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl
  err=$(torch_error)
  [ -z "$err" ] || die "PyTorch still can't use the GPU ($err). See https://docs.ultralytics.com/guides/nvidia-jetson/"
fi
echo "ok: PyTorch $("$VENV/bin/python" -c 'import torch; print(torch.__version__)') with CUDA"

step "Ultralytics and the other Python packages"
# numpy<2: ROS 2 Humble's cv_bridge is built against NumPy 1.
"$VENV/bin/pip" install -q "$ULTRALYTICS" "numpy<2" "lap>=0.5.12" onnx onnxslim gdown
# Ultralytics must not have swapped our CUDA PyTorch for a CPU one.
[ -z "$(torch_error)" ] || die "installing Ultralytics replaced PyTorch; re-run this script"
source /opt/ros/humble/setup.bash
"$VENV/bin/python" -c "import rclpy, cv_bridge, ultralytics, tensorrt, cv2; print('ok: TensorRT', tensorrt.__version__)"

# ---------------------------------------------------------------- models
step "YOLO model $MODEL and its TensorRT engine (the first build takes 5-15 minutes)"
engine=$(engine_file)
if [ -f "$engine" ]; then
  echo "already built: $engine"
else
  (cd "$HERE" && "$VENV/bin/python" -c "
from detector import export_engine
print('built', export_engine('$MODEL', $IMGSZ))
")
fi

step "Person re-identification model (OSNet, from torchreid's model zoo on Google Drive)"
REID_WEIGHTS="$HERE/osnet_x0_5_msmt17.pth"
if [ ! -s "$REID_WEIGHTS" ]; then
  "$VENV/bin/gdown" --quiet "https://drive.google.com/uc?id=1DHgmb6XV4fwG3n-CnCM0zdL9nMsZ9_RF" -O "$REID_WEIGHTS" \
    || rm -f "$REID_WEIGHTS"
fi
if (cd "$HERE" && "$VENV/bin/python" -c "
from reidentifier import OSNetExtractor
import numpy as np
f = OSNetExtractor('$REID_WEIGHTS', device='cuda:0').extract(np.zeros((256, 128, 3), np.uint8))
assert f is not None and f.shape == (512,)
print('ok: OSNet works on the GPU')
"); then :; else
  echo "Could not download or load the OSNet weights. Re-identification will use clothing colors"
  echo "(less accurate). Download the osnet_x0_5 MSMT17 model from"
  echo "  https://drive.google.com/file/d/1DHgmb6XV4fwG3n-CnCM0zdL9nMsZ9_RF/view"
  echo "save it as $REID_WEIGHTS and run this script again."
fi

# ---------------------------------------------------------------- command + options
step "jetson-demo command"
LINE="alias jetson-demo='source /opt/ros/humble/setup.bash && source $ZED_WS/install/setup.bash && ros2 launch $HERE/jetson.launch.py'"
sed -i '/^alias jetson-demo=/d' ~/.bashrc
echo "$LINE" >> ~/.bashrc
echo "Open a new terminal and type:  jetson-demo"

if [ "$MAXPOWER" = 1 ]; then
  step "Fastest power mode"
  id=$(sed -nE 's/^< POWER_MODEL ID=([0-9]+) NAME=MAXN[^>]*>.*/\1/p' /etc/nvpmodel.conf | tail -1)
  if [ -n "$id" ]; then
    echo no | sudo nvpmodel -m "$id" || true
    echo "Power mode $(sudo nvpmodel -q | head -1). If it asks for a reboot, reboot once."
  else
    echo "No MAXN power mode found in /etc/nvpmodel.conf; leaving the power mode as it is."
  fi
fi

if [ "$AUTOSTART" = 1 ]; then
  step "Start at boot (systemd service vgs-perception)"
  sed -e "s|@USER@|$USER|g" -e "s|@HOME@|$HOME|g" -e "s|@REPO@|$HERE|g" -e "s|@ZED_MODEL@|$ZED_MODEL|g" \
      -e "s|@ZED_WS@|$ZED_WS|g" "$HERE/vgs-perception.service" | sudo tee /etc/systemd/system/vgs-perception.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable vgs-perception
  echo "Enabled. Start now: sudo systemctl start vgs-perception    Logs: journalctl -u vgs-perception -f"
fi

echo
echo "Setup done. Check anytime with: bash setup_jetson.sh --check"
echo "For speed, run 'sudo jetson_clocks' after each boot (or use --max-power once)."
