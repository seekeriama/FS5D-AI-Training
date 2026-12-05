#!/usr/bin/env bash
# One-time setup on Linux: Python virtual environment in .venv with PyTorch for the graphics card and the training
# packages. Then train with ./train.sh (same options as train.py).
#
#   ./setup_linux.sh          detect the graphics card (AMD -> ROCm, NVIDIA -> CUDA, none -> CPU)
#   ./setup_linux.sh rocm     force ROCm (AMD Radeon)
#   ./setup_linux.sh cuda     force CUDA (NVIDIA GeForce / RTX)
#   ./setup_linux.sh cpu      CPU only
#
# Tested layout: Ubuntu / Debian (apt) or Fedora (dnf). Needs sudo once for the system packages and the GPU groups.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. which backend
mode="${1:-auto}"
if [ "$mode" = auto ]; then
    # PCI vendor of each display device: 0x10de = NVIDIA, 0x1002 = AMD
    vendors="$(cat /sys/class/drm/card*/device/vendor 2>/dev/null | sort -u || true)"
    if echo "$vendors" | grep -q 0x10de; then mode=cuda
    elif echo "$vendors" | grep -q 0x1002; then mode=rocm
    else mode=cpu; fi
    command -v lspci >/dev/null && lspci | grep -Ei 'vga|3d|display' | sed 's/^/  /' || true
fi
case "$mode" in rocm|cuda|cpu) ;; *) die "unknown option '$mode' (use rocm, cuda or cpu)";; esac
say "Backend: $mode"

# ---------------------------------------------------------------- 2. system packages
say "System packages (python3, venv, pip)"
if command -v apt-get >/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3 python3-venv python3-pip pciutils curl
elif command -v dnf >/dev/null; then
    sudo dnf install -y -q python3 python3-pip pciutils curl
else
    echo "Neither apt nor dnf found: install python3 (with venv and pip), pciutils and curl yourself."
fi
py="$(command -v python3)" || die "python3 not found"
pyver="$("$py" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
echo "Python: $("$py" --version) ($py)"

# ---------------------------------------------------------------- 3. GPU driver checks
need_relogin=0
if [ "$mode" = rocm ]; then
    say "AMD GPU access"
    [ -e /dev/kfd ] || die "/dev/kfd is missing: the amdgpu kernel driver is not loaded (use a recent kernel, e.g. Ubuntu 24.04 or newer)"
    for g in render video; do
        if getent group "$g" >/dev/null && ! id -nG "$USER" | grep -qw "$g"; then
            sudo usermod -aG "$g" "$USER"; need_relogin=1; echo "added $USER to group $g"
        fi
    done
elif [ "$mode" = cuda ]; then
    say "NVIDIA driver"
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
        if command -v ubuntu-drivers >/dev/null; then
            sudo ubuntu-drivers install
            echo; echo "NVIDIA driver installed: reboot, then run ./setup_linux.sh again."; exit 0
        fi
        die "no working NVIDIA driver (nvidia-smi): install the proprietary NVIDIA driver of your distribution, reboot, run again"
    fi
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
fi

# ---------------------------------------------------------------- 4. PyTorch wheel index (newest that has this Python)
case "$mode" in
    rocm) cands="rocm7.6 rocm7.5 rocm7.4 rocm7.3 rocm7.2 rocm7.1 rocm7.0 rocm6.4" ;;
    cuda) cands="cu134 cu133 cu132 cu131 cu130 cu129 cu128" ;;
    cpu)  cands="cpu" ;;
esac
maxcu=999
if [ "$mode" = cuda ]; then
    # highest CUDA version the installed driver supports, e.g. "CUDA Version: 13.0" -> 130
    maxcu="$(nvidia-smi | grep -o 'CUDA Version: *[0-9]*\.[0-9]*' | grep -o '[0-9]*\.[0-9]*' | tr -d . || echo 999)"
    echo "Driver supports CUDA up to ${maxcu:0:-1}.${maxcu: -1}"
fi
index=""
for t in $cands; do
    [ "$mode" = cuda ] && [ "${t#cu}" -gt "$maxcu" ] && continue
    if curl -sf "https://download.pytorch.org/whl/$t/torch/" | grep -q "cp${pyver}-cp${pyver}-manylinux[^\"]*x86_64"; then
        index="https://download.pytorch.org/whl/$t"; break
    fi
done
[ -n "$index" ] || die "no PyTorch $mode build found for Python ${pyver:0:1}.${pyver:1}"
say "PyTorch from $index"

# ---------------------------------------------------------------- 5. virtual environment and packages
[ -d .venv ] && [ ! -x .venv/bin/python ] && die ".venv exists but is not a Linux environment (copied from Windows?): delete it and run again"
[ -d .venv ] || "$py" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install --index-url "$index" torch
grep -Ev '^\s*(#|torch|$)' requirements.txt > .venv/requirements-no-torch.txt
.venv/bin/python -m pip install -q -r .venv/requirements-no-torch.txt

# ---------------------------------------------------------------- 6. RDNA 2 cards other than gfx1030 (RX 6600 / 6700 ...)
# ROCm supports gfx1030 only; the other RDNA 2 chips run its code when told they are gfx1030.
rm -f .venv/gpu.env
if [ "$mode" = rocm ]; then
    for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
        v="$(awk '/gfx_target_version/ {print $2}' "$f" 2>/dev/null || true)"
        if [ -n "$v" ] && [ "$v" -ge 100300 ] && [ "$v" -lt 100400 ] && [ "$v" -ne 100300 ]; then
            echo "export HSA_OVERRIDE_GFX_VERSION=10.3.0  # RDNA 2 card gfx_target_version $v" > .venv/gpu.env
            echo "RDNA 2 card (gfx_target_version $v): train.sh sets HSA_OVERRIDE_GFX_VERSION=10.3.0"
            break
        fi
    done
fi

# ---------------------------------------------------------------- 7. check
say "Check"
check='import torch
print("torch", torch.__version__)
if torch.cuda.is_available():
    d = torch.device("cuda")
    x = torch.nn.Conv2d(6, 8, 3).to(d)(torch.randn(2, 6, 32, 32, device=d)).sum()
    x.backward() if x.requires_grad else None
    print("GPU OK:", torch.cuda.get_device_name(0), "(ROCm)" if torch.version.hip else "(CUDA)")
else:
    print("no GPU visible to PyTorch: training runs on the CPU")'
if [ "$need_relogin" = 1 ]; then
    # the new groups only apply to a new login: run the check through sg with the render group
    sg render -c "[ -f .venv/gpu.env ] && . .venv/gpu.env; .venv/bin/python -c '$check'" || true
else
    ( [ -f .venv/gpu.env ] && . .venv/gpu.env; .venv/bin/python -c "$check" ) || true
fi

chmod +x train.sh 2>/dev/null || true
echo
echo "Setup done. Put library folders under data/ and run ./train.sh (options as train.py, e.g. ./train.sh --folds 4)."
[ "$need_relogin" = 1 ] && echo "You were added to the render/video groups: log out and in once (or reboot) before training."
exit 0
