#!/usr/bin/env bash
# ==============================================================================
# Remote GPU Server Setup & Rendering Verification Script
# Proyek: Pengambilan Data Polarimetrik di MuJoCo (Franka Panda + LeRobot v3)
#
# Menyiapkan dari awal sampai verifikasi render offscreen GPU (Tahap T1):
#   1. Pemeriksaan hardware/GPU NVIDIA & EGL ICD
#   2. Paket OS headless OpenGL/EGL + FFmpeg (opsional: --skip-apt)
#   3. Environment Python 3.12 terisolasi (conda / uv / venv)
#   4. PyTorch CUDA, MuJoCo, LeRobot[dataset,training], trimesh/coacd/fast-simplification,
#      dan opsional Mitsuba 3 (untuk validasi polarisasi T5)
#   5. Variabel lingkungan rendering headless (MUJOCO_GL=egl) + file .env.gpu
#   6. Struktur folder proyek & smoke test rendering GPU lewat sim.py
#
# Pemakaian:
#   bash scripts/setup_remote_gpu.sh
#   bash scripts/setup_remote_gpu.sh --env-name pol_mujoco --cuda auto --with-mitsuba
#   bash scripts/setup_remote_gpu.sh --skip-apt --env-manager venv
#   bash scripts/setup_remote_gpu.sh --no-mitsuba --cuda cu124
# ==============================================================================

set -euo pipefail

# ----------------------------- Default Options --------------------------------
ENV_NAME="pol_mujoco"
PYTHON_VERSION="3.12"
ENV_MANAGER="auto"       # auto | conda | uv | venv
CUDA_MODE="auto"         # auto | cu128 | cu126 | cu124 | cu121 | cpu
WITH_MITSUBA=1
SKIP_APT=0
SKIP_VERIFY=0
EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<EOF
Pemakaian: bash scripts/setup_remote_gpu.sh [OPSI]

Opsi:
  --env-name NAME          Nama env conda atau folder venv (default: pol_mujoco)
  --python VER             Versi Python target (default: 3.12; direkomendasikan 3.12 untuk LeRobot + NumPy<2.3)
  --env-manager MODE       auto | conda | uv | venv (default: auto)
  --cuda TAG               auto | cu128 | cu126 | cu124 | cu121 | cpu (default: auto)
  --with-mitsuba           Pasang Mitsuba 3 untuk validasi polarisasi T5 (default)
  --no-mitsuba             Lewati instalasi Mitsuba 3
  --egl-device ID          EGL_DEVICE_ID GPU yang dipakai MuJoCo (default: 0)
  --skip-apt               Lewati instalasi paket OS via apt-get
  --skip-verify            Lewati smoke test & render GPU di akhir
  -h, --help               Tampilkan bantuan ini
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name)      ENV_NAME="$2"; shift 2 ;;
        --python)        PYTHON_VERSION="$2"; shift 2 ;;
        --env-manager)   ENV_MANAGER="$2"; shift 2 ;;
        --cuda)          CUDA_MODE="$2"; shift 2 ;;
        --with-mitsuba)  WITH_MITSUBA=1; shift ;;
        --no-mitsuba)    WITH_MITSUBA=0; shift ;;
        --egl-device)    EGL_DEVICE_ID="$2"; shift 2 ;;
        --skip-apt)      SKIP_APT=1; shift ;;
        --skip-verify)   SKIP_VERIFY=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)
            echo "[ERROR] Argumen tidak dikenal: $1" >&2
            usage
            exit 1
            ;;
    esac
done

log()  { echo -e "\n\033[1;34m==>\033[0m \033[1m$*\033[0m"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[OK]\033[0m $*"; }

# ------------------------ 1. System & GPU Inspection --------------------------
log "1/6 Memeriksa sistem, GPU NVIDIA, dan dukungan EGL"
echo "Project root : ${PROJECT_ROOT}"
echo "OS           : $(uname -srm)"
echo "CPU cores    : $(nproc 2>/dev/null || echo '?')"
df -h "${PROJECT_ROOT}" | tail -n 1 || true

DETECTED_CUDA=""
HAS_NVIDIA_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
    if nvidia-smi >/dev/null 2>&1; then
        HAS_NVIDIA_GPU=1
        echo "GPU terdeteksi:"
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
        DETECTED_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}' || true)"
        echo "Driver CUDA  : ${DETECTED_CUDA:-unknown}"
    else
        warn "nvidia-smi ditemukan tetapi gagal dijalankan (driver/container runtime bermasalah?)."
    fi
else
    warn "nvidia-smi tidak ditemukan. Mode rendering akan dicoba EGL/OSMesa dan PyTorch CPU jika --cuda auto."
fi

resolve_cuda_tag() {
    if [[ "${CUDA_MODE}" != "auto" ]]; then
        echo "${CUDA_MODE}"
        return
    fi
    if [[ "${HAS_NVIDIA_GPU}" -eq 0 ]]; then
        echo "cpu"
        return
    fi
    local major minor
    major="${DETECTED_CUDA%%.*}"
    minor="${DETECTED_CUDA#*.}"
    minor="${minor%%.*}"
    if [[ -z "${major}" || -z "${minor}" ]]; then
        echo "cu126"
        return
    fi
    if (( major > 12 || (major == 12 && minor >= 8) )); then
        echo "cu128"
    elif (( major == 12 && minor >= 6 )); then
        echo "cu126"
    elif (( major == 12 && minor >= 4 )); then
        echo "cu124"
    elif (( major == 12 && minor >= 1 )); then
        echo "cu121"
    else
        echo "cu121"
    fi
}

CUDA_TAG="$(resolve_cuda_tag)"
ok "Target PyTorch backend: ${CUDA_TAG}"

# ------------------------ 2. System Packages (apt) ----------------------------
log "2/6 Menyiapkan dependensi sistem (OpenGL/EGL headless & FFmpeg)"
if [[ "${SKIP_APT}" -eq 1 ]]; then
    echo "Melewati apt-get (--skip-apt)."
elif command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    if [[ "$(id -u)" -ne 0 ]]; then
        if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
            SUDO="sudo"
        else
            warn "Bukan root dan sudo non-interaktif tidak tersedia. Mencoba sudo (mungkin minta password) atau gunakan --skip-apt."
            SUDO="sudo"
        fi
    fi

    ${SUDO} apt-get update -y
    # Paket inti untuk MuJoCo EGL/OSMesa headless, FFmpeg (SVT-AV1/x264/x265), dan build tools
    APT_PKGS=(
        git curl wget unzip ca-certificates build-essential pkg-config
        ffmpeg rclone
        libegl1 libgl1 libgles2 libglvnd0 libosmesa6 libglfw3
        libglx-mesa0 libglu1-mesa
        libxrender1 libxext6 libsm6 libx11-6
        patchelf
    )
    # Instal paket yang tersedia tanpa gagal jika nama paket berbeda antar versi Ubuntu
    INSTALLABLE=()
    for pkg in "${APT_PKGS[@]}"; do
        if apt-cache show "${pkg}" >/dev/null 2>&1; then
            INSTALLABLE+=("${pkg}")
        else
            warn "Paket apt tidak tersedia di distro ini (dilewati): ${pkg}"
        fi
    done
    if [[ "${#INSTALLABLE[@]}" -gt 0 ]]; then
        DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y --no-install-recommends "${INSTALLABLE[@]}"
    fi
    ok "Dependensi OS terpasang."
else
    warn "apt-get tidak ditemukan (bukan Debian/Ubuntu). Pastikan libEGL, libGL, libglvnd, libosmesa, dan ffmpeg sudah terpasang."
fi

# Periksa NVIDIA EGL vendor ICD (sangat penting untuk MuJoCo MUJOCO_GL=egl pada container GPU)
EGL_VENDOR_FILE=""
for candidate in \
    /usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    /etc/glvnd/egl_vendor.d/10_nvidia.json; do
    if [[ -f "${candidate}" ]]; then
        EGL_VENDOR_FILE="${candidate}"
        break
    fi
done

if [[ "${HAS_NVIDIA_GPU}" -eq 1 ]]; then
    if [[ -n "${EGL_VENDOR_FILE}" ]]; then
        ok "NVIDIA EGL ICD ditemukan: ${EGL_VENDOR_FILE}"
    else
        warn "10_nvidia.json tidak ditemukan di /usr/share/glvnd/egl_vendor.d/."
        warn "Jika di dalam container Docker/RunPod/Vast.ai, pastikan NVIDIA_DRIVER_CAPABILITIES=all (compute,utility,graphics)."
        # Buat fallback lokal di repo jika libEGL_nvidia.so ada di sistem
        if ldconfig -p 2>/dev/null | grep -q "libEGL_nvidia.so"; then
            mkdir -p "${PROJECT_ROOT}/.egl_vendor.d"
            cat > "${PROJECT_ROOT}/.egl_vendor.d/10_nvidia.json" <<'JSON'
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0"
    }
}
JSON
            EGL_VENDOR_FILE="${PROJECT_ROOT}/.egl_vendor.d/10_nvidia.json"
            ok "Membuat fallback EGL ICD lokal di ${EGL_VENDOR_FILE}"
        fi
    fi
fi

# ------------------ 3. Create Isolated Python 3.12 Env ------------------------
log "3/6 Menyiapkan environment Python ${PYTHON_VERSION} terisolasi (${ENV_NAME})"

if [[ "${ENV_MANAGER}" == "auto" ]]; then
    if command -v conda >/dev/null 2>&1; then
        ENV_MANAGER="conda"
    elif command -v uv >/dev/null 2>&1; then
        ENV_MANAGER="uv"
    else
        ENV_MANAGER="venv"
    fi
fi
echo "Env manager  : ${ENV_MANAGER}"

PYTHON_BIN=""
PIP_CMD=()
ACTIVATE_HINT=""

case "${ENV_MANAGER}" in
    conda)
        CONDA_BASE="$(conda info --base)"
        # shellcheck source=/dev/null
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
        if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
            ok "Conda env '${ENV_NAME}' sudah ada; dipakai ulang."
        else
            conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
            ok "Conda env '${ENV_NAME}' (Python ${PYTHON_VERSION}) berhasil dibuat."
        fi
        conda activate "${ENV_NAME}"
        PYTHON_BIN="$(which python)"
        PIP_CMD=("${PYTHON_BIN}" -m pip)
        ACTIVATE_HINT="conda activate ${ENV_NAME}"

        # Simpan env var rendering otomatis saat `conda activate`
        ACT_DIR="${CONDA_PREFIX}/etc/conda/activate.d"
        DEACT_DIR="${CONDA_PREFIX}/etc/conda/deactivate.d"
        mkdir -p "${ACT_DIR}" "${DEACT_DIR}"
        cat > "${ACT_DIR}/pol_mujoco_render.sh" <<EOF
export _OLD_MUJOCO_GL="\${MUJOCO_GL:-}"
export _OLD_PYOPENGL_PLATFORM="\${PYOPENGL_PLATFORM:-}"
export _OLD_EGL_DEVICE_ID="\${EGL_DEVICE_ID:-}"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export EGL_DEVICE_ID="${EGL_DEVICE_ID}"
EOF
        if [[ -n "${EGL_VENDOR_FILE}" && "${EGL_VENDOR_FILE}" == "${PROJECT_ROOT}"* ]]; then
            echo "export __EGL_VENDOR_LIBRARY_FILENAMES=\"${EGL_VENDOR_FILE}\"" >> "${ACT_DIR}/pol_mujoco_render.sh"
        fi
        cat > "${DEACT_DIR}/pol_mujoco_render.sh" <<'EOF'
if [ -n "${_OLD_MUJOCO_GL:-}" ]; then export MUJOCO_GL="${_OLD_MUJOCO_GL}"; else unset MUJOCO_GL; fi
if [ -n "${_OLD_PYOPENGL_PLATFORM:-}" ]; then export PYOPENGL_PLATFORM="${_OLD_PYOPENGL_PLATFORM}"; else unset PYOPENGL_PLATFORM; fi
if [ -n "${_OLD_EGL_DEVICE_ID:-}" ]; then export EGL_DEVICE_ID="${_OLD_EGL_DEVICE_ID}"; else unset EGL_DEVICE_ID; fi
unset _OLD_MUJOCO_GL _OLD_PYOPENGL_PLATFORM _OLD_EGL_DEVICE_ID
EOF
        ;;

    uv)
        VENV_DIR="${PROJECT_ROOT}/.venv_${ENV_NAME}"
        if [[ ! -d "${VENV_DIR}" ]]; then
            uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
        fi
        # shellcheck source=/dev/null
        source "${VENV_DIR}/bin/activate"
        PYTHON_BIN="${VENV_DIR}/bin/python"
        PIP_CMD=(uv pip install --python "${PYTHON_BIN}")
        ACTIVATE_HINT="source ${VENV_DIR}/bin/activate && source ${PROJECT_ROOT}/.env.gpu"
        ;;

    venv)
        VENV_DIR="${PROJECT_ROOT}/.venv_${ENV_NAME}"
        PY_SYS="python${PYTHON_VERSION}"
        if ! command -v "${PY_SYS}" >/dev/null 2>&1; then
            PY_SYS="python3"
        fi
        if [[ ! -d "${VENV_DIR}" ]]; then
            "${PY_SYS}" -m venv "${VENV_DIR}"
        fi
        # shellcheck source=/dev/null
        source "${VENV_DIR}/bin/activate"
        PYTHON_BIN="${VENV_DIR}/bin/python"
        PIP_CMD=("${PYTHON_BIN}" -m pip)
        ACTIVATE_HINT="source ${VENV_DIR}/bin/activate && source ${PROJECT_ROOT}/.env.gpu"
        ;;

    *)
        echo "[ERROR] --env-manager tidak valid: ${ENV_MANAGER}" >&2
        exit 1
        ;;
esac

echo "Python aktif : ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"

# Tulis file .env.gpu yang bisa di-source di sesi SSH/tmux/SLURM mana pun
cat > "${PROJECT_ROOT}/.env.gpu" <<EOF
# Environment rendering headless GPU untuk MuJoCo + Polarimetrik Pipeline
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export EGL_DEVICE_ID=${EGL_DEVICE_ID}
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
EOF
if [[ -n "${EGL_VENDOR_FILE}" && "${EGL_VENDOR_FILE}" == "${PROJECT_ROOT}"* ]]; then
    echo "export __EGL_VENDOR_LIBRARY_FILENAMES=\"${EGL_VENDOR_FILE}\"" >> "${PROJECT_ROOT}/.env.gpu"
fi
# shellcheck source=/dev/null
source "${PROJECT_ROOT}/.env.gpu"
ok "Konfigurasi rendering tersimpan di ${PROJECT_ROOT}/.env.gpu"

# ---------------------- 4. Install Python Packages ----------------------------
log "4/6 Memasang PyTorch (${CUDA_TAG}), MuJoCo, LeRobot v3, dan pustaka geometri"

pip_install() {
    if [[ "${ENV_MANAGER}" == "uv" ]]; then
        "${PIP_CMD[@]}" "$@"
    else
        "${PIP_CMD[@]}" install "$@"
    fi
}

if [[ "${ENV_MANAGER}" != "uv" ]]; then
    "${PYTHON_BIN}" -m pip install --upgrade pip wheel setuptools
fi

# 4a. PyTorch GPU (CUDA) atau CPU terlebih dahulu agar LeRobot memakai build CUDA yang benar
if [[ "${CUDA_TAG}" == "cpu" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
else
    TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
fi
echo "Memasang torch & torchvision dari ${TORCH_INDEX} ..."
pip_install --index-url "${TORCH_INDEX}" "torch>=2.7,<2.16" "torchvision>=0.22,<0.30"

# 4b. Pin kompatibilitas NumPy (<2.3 untuk LeRobot 0.7+) + MuJoCo + LeRobot + Geometri
CONSTRAINTS_FILE="${PROJECT_ROOT}/.pip_constraints_pol.txt"
cat > "${CONSTRAINTS_FILE}" <<'EOF'
numpy>=2.0.0,<2.3.0
EOF

echo "Memasang MuJoCo, LeRobot[dataset,training,diffusion], dan paket geometri/utilitas ..."
pip_install -c "${CONSTRAINTS_FILE}" \
    "mujoco>=3.2" \
    "lerobot[dataset,training,diffusion]" \
    "trimesh" \
    "coacd" \
    "fast-simplification" \
    "scikit-image" \
    "rtree" \
    "scipy" \
    "PyYAML>=6.0" \
    "opencv-python-headless" \
    "pillow" \
    "matplotlib" \
    "tqdm" \
    "pyzmq" \
    "PyOpenGL" \
    "PyOpenGL_accelerate" || \
pip_install -c "${CONSTRAINTS_FILE}" \
    "mujoco>=3.2" \
    "lerobot[dataset,training,diffusion]" \
    "trimesh" \
    "coacd" \
    "fast-simplification" \
    "scikit-image" \
    "rtree" \
    "scipy" \
    "PyYAML>=6.0" \
    "opencv-python-headless" \
    "pillow" \
    "matplotlib" \
    "tqdm" \
    "pyzmq" \
    "PyOpenGL"

# 4c. Opsional: Mitsuba 3 untuk validasi polarisasi T5
if [[ "${WITH_MITSUBA}" -eq 1 ]]; then
    echo "Memasang Mitsuba 3 (untuk validasi polarisasi T5) ..."
    if pip_install -c "${CONSTRAINTS_FILE}" "mitsuba>=3.5"; then
        ok "Mitsuba 3 terpasang."
    else
        warn "Gagal memasang Mitsuba 3; tahap T5 dapat ditunda tanpa menghalangi tahap lain."
    fi
else
    echo "Melewati Mitsuba (--no-mitsuba)."
fi

rm -f "${CONSTRAINTS_FILE}"

# -------------------- 5. Create Project Directories ---------------------------
log "5/6 Membuat struktur direktori proyek (sim.py tidak diubah)"
mkdir -p \
    "${PROJECT_ROOT}/assets/transcg" \
    "${PROJECT_ROOT}/assets/transcg_mini" \
    "${PROJECT_ROOT}/assets/gso" \
    "${PROJECT_ROOT}/config" \
    "${PROJECT_ROOT}/data/lerobot_pol" \
    "${PROJECT_ROOT}/data/pol_sidecar" \
    "${PROJECT_ROOT}/data/labels" \
    "${PROJECT_ROOT}/reports" \
    "${PROJECT_ROOT}/tools"
ok "Struktur direktori siap."

# --------------- 6. Environment & GPU Render Verification ---------------------
log "6/6 Menjalankan verifikasi lingkungan & uji render offscreen GPU (Tahap T1)"
if [[ "${SKIP_VERIFY}" -eq 1 ]]; then
    echo "Melewati verifikasi (--skip-verify)."
else
    cd "${PROJECT_ROOT}"
    VERIFY_ARGS=(--write-report)
    if [[ "${HAS_NVIDIA_GPU}" -eq 1 && "${CUDA_TAG}" != "cpu" ]]; then
        VERIFY_ARGS+=(--require-cuda)
    fi
    "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/verify_env_and_render.py" "${VERIFY_ARGS[@]}"
fi

echo ""
echo "=============================================================================="
ok "SETUP REMOTE GPU SELESAI!"
echo "Untuk mulai bekerja di sesi terminal baru:"
echo "  cd ${PROJECT_ROOT}"
echo "  ${ACTIVATE_HINT}"
echo "  source ${PROJECT_ROOT}/.env.gpu"
echo ""
echo "Langkah berikutnya (T2 - Aset TransCG):"
echo "  1. Unduh transcg-info.zip (~149 MB) dari https://graspnet.net/transcg"
echo "     dan letakkan di: ${PROJECT_ROOT}/assets/transcg/transcg-info.zip"
echo "  2. (Opsional) Setup upload Google Drive langsung dari data collection:"
echo "     rclone config   # buat remote 'gdrive' (atau salin ~/.config/rclone/rclone.conf)"
echo "     python data_collection/collect_lerobot.py --episodes 10 --drive-dest gdrive:mujoco_datasets/run1 --drive-per-episode"
echo "  3. Jalankan verifikasi ulang kapan saja:"
echo "     python scripts/verify_env_and_render.py --write-report"
echo "=============================================================================="
