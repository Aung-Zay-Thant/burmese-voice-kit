#!/usr/bin/env bash
# One-command container setup for Codex Cloud, Claude Cloud, and Antigravity Cloud.
# Run this once during environment setup (while internet is enabled); after it finishes,
# `raj-howard` runs 100% offline using cached weights and native CPU binaries.
set -euo pipefail

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
HOME_DIR="${RAJ_HOWARD_HOME:-$HOME/.cache/raj-howard}"
BIN_DIR="${HOME_DIR}/bin"
BUILD_ROOT="${TMPDIR:-/tmp}/raj-howard-build"

QWENTTS_REV="f7e9ad57e01b2fb6a3f55785d683e09a19cc0153"
LLAMACPP_REV="cbaade73f34790b5c1df0127cb878bc1bc81e974"
RELEASE_URL="https://github.com/Aung-Zay-Thant/burmese-voice-kit/releases/download/v0.1.1"

mkdir -p "${HOME_DIR}/models" "${BIN_DIR}"

# Check model access before spending minutes compiling. Sandboxes often block Hugging Face.
MODEL_PROBE="https://huggingface.co/aungzaythant/Raj-0.6B/resolve/main/gguf/Raj-0.6B-Q8_0.gguf"
if [[ "$(find "${HOME_DIR}/models" -name '*.gguf' | wc -l)" -lt 4 ]] \
  && ! curl -fsSL --max-time 30 -r 0-0 -o /dev/null "${MODEL_PROBE}"; then
  echo "ERROR: cannot download model weights from Hugging Face." >&2
  echo "Allow these hosts in the environment's network settings, then rerun:" >&2
  echo "  huggingface.co  us.aws.cdn.hf.co  (some clouds are sent to us.gcp.cdn.hf.co instead)" >&2
  exit 1
fi

apt_install() {
  [[ "$(uname -s)" == "Linux" ]] || return 0
  if [[ "$(id -u)" == "0" ]]; then
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "$@" >/dev/null
  elif sudo -n true 2>/dev/null; then
    sudo -n apt-get update -qq
    sudo -n apt-get install -y -qq --no-install-recommends "$@" >/dev/null
  else
    echo "WARNING: not root and no passwordless sudo. Please install: $*" >&2
  fi
}
command -v ffmpeg >/dev/null 2>&1 || apt_install ffmpeg

compiles_sme() {
  echo 'int main(void) { return 0; }' | "$1" -march=armv9.2-a+sme -x c - -c -o /dev/null 2>/dev/null
}

# Download, verify and try the prebuilt runtime. Installs nothing and returns 1 if any step fails.
install_prebuilt() {
  local arch platform url tarball extracted
  arch="$(uname -m)"
  case "$(uname -s)-${arch}" in
    Linux-x86_64) platform="linux-x86_64" ;;
    Linux-aarch64 | Linux-arm64) platform="linux-arm64" ;;
    *) return 1 ;;
  esac
  url="${RAJ_HOWARD_RUNTIME_URL:-${RELEASE_URL}/raj-howard-runtime-${platform}.tar.gz}"
  rm -rf "${BUILD_ROOT}"
  mkdir -p "${BUILD_ROOT}"
  tarball="${BUILD_ROOT}/runtime.tar.gz"
  echo "  [fetch] ${url}"
  curl -fsSL "${url}" -o "${tarball}" || return 1
  curl -fsSL "${url}.sha256" -o "${tarball}.sha256" || return 1
  if [[ "$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "${tarball}")" \
    != "$(cut -d' ' -f1 "${tarball}.sha256")" ]]; then
    echo "  [fetch] Checksum mismatch, ignoring the download" >&2
    return 1
  fi
  tar -xzf "${tarball}" -C "${BUILD_ROOT}" || return 1
  extracted="${BUILD_ROOT}/raj-howard-runtime-${platform}"
  # tts-server exits 1 after printing its usage, so look for the text
  [[ "$("${extracted}/bin/tts-server" --help 2>&1 || true)" == *Usage:* ]] || return 1
  "${extracted}/bin/llama-server" --version >/dev/null 2>&1 || return 1
  cp -a "${extracted}/howard" "${extracted}/raj" "${HOME_DIR}/" || return 1
  cp -a "${extracted}/bin/." "${BIN_DIR}/" || return 1
  rm -rf "${BUILD_ROOT}"
}

echo "==> [1/4] Installing raj-howard CLI (zero external Python deps)"
python3 -m pip install --no-build-isolation --no-deps -e "${REPO_DIR}" >/dev/null 2>&1 \
  || python3 -m pip install --no-deps -e "${REPO_DIR}" >/dev/null 2>&1 \
  || echo "  Note: pip editable install skipped; use PYTHONPATH=${REPO_DIR} python3 -m raj_howard"

echo "==> [2/4] Provisioning CPU runtimes (qwentts.cpp + llama.cpp)"
if [[ -x "${BIN_DIR}/qwen-tts" && -x "${BIN_DIR}/tts-server" && -x "${BIN_DIR}/llama-server" ]]; then
  echo "  [cached] Runtimes already present in ${BIN_DIR}"
elif install_prebuilt; then
  echo "  [fetch] Installed prebuilt runtime"
else
  echo "  [build] No usable prebuilt runtime for this machine, compiling instead (10-15 minutes)"
  # Auto-install build deps on Debian/Ubuntu if running as root or with passwordless sudo
  if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    apt_install git ca-certificates cmake g++ ninja-build pkg-config libopenblas-dev
  fi

  NCPU="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  GEN_FLAG=""
  if command -v ninja >/dev/null 2>&1; then
    GEN_FLAG="-G Ninja"
  fi
  BLAS_FLAGS="-DGGML_BLAS=ON"
  if [[ "$(uname -s)" == "Linux" ]]; then
    if pkg-config --exists openblas 2>/dev/null || [[ -f /usr/include/openblas/cblas.h ]] || [[ -f /usr/include/cblas.h ]]; then
      BLAS_FLAGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"
    else
      BLAS_FLAGS="-DGGML_BLAS=OFF"
    fi
  fi

  # Containers can be cached on one CPU model and resumed on another, so build every x86/ARM
  # variant and let ggml pick at startup instead of compiling for this machine only.
  ISA_FLAGS=""
  if [[ "$(uname -s)" == "Linux" ]]; then
    ISA_FLAGS="-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON"
    # The ARM armv9.2 variant uses SME, which GCC 13 and older reject
    if [[ "$(uname -m)" =~ ^(aarch64|arm64)$ ]] && ! compiles_sme "${CC:-cc}"; then
      apt_install g++-14 || true
      if compiles_sme gcc-14; then
        export CC=gcc-14 CXX=g++-14
      else
        echo "  [build] No compiler with ARM SME support, so building for this CPU only"
        ISA_FLAGS=""
      fi
    fi
  fi

  rm -rf "${BUILD_ROOT}"
  mkdir -p "${BUILD_ROOT}" "${HOME_DIR}/howard" "${HOME_DIR}/raj"

  echo "  [build] Patched qwentts.cpp (${QWENTTS_REV:0:8}) with ${NCPU} jobs..."
  git init -q "${BUILD_ROOT}/qwentts.cpp"
  git -C "${BUILD_ROOT}/qwentts.cpp" remote add origin https://github.com/ServeurpersoCom/qwentts.cpp.git
  git -C "${BUILD_ROOT}/qwentts.cpp" fetch -q --depth 1 origin "${QWENTTS_REV}"
  git -C "${BUILD_ROOT}/qwentts.cpp" checkout -q FETCH_HEAD
  git -C "${BUILD_ROOT}/qwentts.cpp" submodule update -q --init --recursive --depth 1
  git -C "${BUILD_ROOT}/qwentts.cpp" apply "${REPO_DIR}/patches/qwentts-cpu-cloud.patch"
  # shellcheck disable=SC2086
  cmake -S "${BUILD_ROOT}/qwentts.cpp" -B "${BUILD_ROOT}/qwentts.cpp/build" ${GEN_FLAG} \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF ${ISA_FLAGS} ${BLAS_FLAGS}
  cmake --build "${BUILD_ROOT}/qwentts.cpp/build" --target qwen-tts qwen-codec tts-server -j "${NCPU}"
  cp -a "${BUILD_ROOT}/qwentts.cpp/build/qwen-tts" \
        "${BUILD_ROOT}/qwentts.cpp/build/qwen-codec" \
        "${BUILD_ROOT}/qwentts.cpp/build/tts-server" "${HOME_DIR}/howard/"
  cp -a "${BUILD_ROOT}/qwentts.cpp/build/"*.so* "${BUILD_ROOT}/qwentts.cpp/build/"*.dylib "${HOME_DIR}/howard/" 2>/dev/null || true

  echo "  [build] llama.cpp (${LLAMACPP_REV:0:8}) with ${NCPU} jobs..."
  git init -q "${BUILD_ROOT}/llama.cpp"
  git -C "${BUILD_ROOT}/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "${BUILD_ROOT}/llama.cpp" fetch -q --depth 1 origin "${LLAMACPP_REV}"
  git -C "${BUILD_ROOT}/llama.cpp" checkout -q FETCH_HEAD
  # shellcheck disable=SC2086
  cmake -S "${BUILD_ROOT}/llama.cpp" -B "${BUILD_ROOT}/llama.cpp/build" ${GEN_FLAG} \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF ${ISA_FLAGS} ${BLAS_FLAGS} \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF
  cmake --build "${BUILD_ROOT}/llama.cpp/build" --target llama-server llama-quantize llama-mtmd-cli -j "${NCPU}"
  cp -a "${BUILD_ROOT}/llama.cpp/build/bin/llama-server" \
        "${BUILD_ROOT}/llama.cpp/build/bin/llama-quantize" \
        "${BUILD_ROOT}/llama.cpp/build/bin/llama-mtmd-cli" "${HOME_DIR}/raj/"
  cp -a "${BUILD_ROOT}/llama.cpp/build/bin/"*.so* "${BUILD_ROOT}/llama.cpp/build/bin/"*.dylib "${HOME_DIR}/raj/" 2>/dev/null || true

  cat <<'EOF' > "${BIN_DIR}/_howard_wrap"
#!/bin/sh
DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../howard" && pwd)"
export LD_LIBRARY_PATH="${DIR}:${LD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="${DIR}:${DYLD_LIBRARY_PATH:-}"
exec "${DIR}/$(basename "$0")" "$@"
EOF
  cat <<'EOF' > "${BIN_DIR}/_raj_wrap"
#!/bin/sh
DIR="$(CDPATH= cd -- "$(dirname -- "$0")/../raj" && pwd)"
export LD_LIBRARY_PATH="${DIR}:${LD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="${DIR}:${DYLD_LIBRARY_PATH:-}"
exec "${DIR}/$(basename "$0")" "$@"
EOF
  chmod +x "${BIN_DIR}/_howard_wrap" "${BIN_DIR}/_raj_wrap"
  for b in qwen-tts qwen-codec tts-server; do ln -sf _howard_wrap "${BIN_DIR}/${b}"; done
  for b in llama-server llama-quantize llama-mtmd-cli; do ln -sf _raj_wrap "${BIN_DIR}/${b}"; done
  rm -rf "${BUILD_ROOT}"
fi

echo "==> [3/4] Downloading Raj-0.6B + Howard-0.6B GGUF weights for offline use"
PYTHONPATH="${REPO_DIR}" python3 -m raj_howard setup --dest "${HOME_DIR}/models"

echo "==> [4/4] Verifying setup with raj-howard doctor"
export PATH="${BIN_DIR}:${PATH}"
PYTHONPATH="${REPO_DIR}" python3 -m raj_howard doctor
