#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${REPO_ROOT}/build/lasta-aec3"
SRC_DIR="${OUT_DIR}/webrtc-audio-processing-2.1"
MESON_DIR="${OUT_DIR}/meson-build"
WEBRTC_LIB="${MESON_DIR}/webrtc/modules/audio_processing/libwebrtc-audio-processing-2.a"
FINAL_LIB="${OUT_DIR}/liblasta_aec3.a"

mkdir -p "${OUT_DIR}"

cat <<'EOF' > "${OUT_DIR}/absl_compat.h"
#pragma once
#ifdef __cplusplus
namespace absl {
template <typename T> using Nullable = T;
template <typename T> using Nonnull = T;
template <typename T> using NullabilityUnknown = T;
}
#endif
EOF

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "[aec3] Fetching webrtc-audio-processing 2.1..."
  curl -fsSL "https://freedesktop.org/software/pulseaudio/webrtc-audio-processing/webrtc-audio-processing-2.1.tar.gz" \
    -o "${OUT_DIR}/webrtc-audio-processing-2.1.tar.gz"
  tar -xzf "${OUT_DIR}/webrtc-audio-processing-2.1.tar.gz" -C "${OUT_DIR}"
fi

BREW_PREFIX="$(brew --prefix 2>/dev/null || echo /opt/homebrew)"
ABSL_PREFIX="$(brew --prefix abseil 2>/dev/null || echo "${BREW_PREFIX}/opt/abseil")"
MACOS_MIN="${LASTA_MACOS_MIN:-15.0}"

if [[ ! -f "${WEBRTC_LIB}" ]]; then
  echo "[aec3] Building libwebrtc-audio-processing-2.a (arm64 NEON static, macOS ${MACOS_MIN}+)..."
  rm -rf "${MESON_DIR}"
  PKG_CONFIG_PATH="${BREW_PREFIX}/lib/pkgconfig:${ABSL_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
  CFLAGS="-mmacosx-version-min=${MACOS_MIN}" \
  CXXFLAGS="-mmacosx-version-min=${MACOS_MIN} -include ${OUT_DIR}/absl_compat.h -Wno-deprecated-declarations" \
  LDFLAGS="-mmacosx-version-min=${MACOS_MIN}" \
  meson setup "${MESON_DIR}" "${SRC_DIR}" \
    --default-library=static --buildtype=release -Dcpp_std=c++17
  ninja -C "${MESON_DIR}" webrtc/modules/audio_processing/libwebrtc-audio-processing-2.a
fi

ABSL_INC="$(pkg-config --cflags-only-I absl_base 2>/dev/null || echo -I"${ABSL_PREFIX}/include")"
echo "[aec3] Compiling lasta_aec3_bridge.cpp (macOS ${MACOS_MIN}+)..."
clang++ -std=c++17 -O3 -DNDEBUG -mmacosx-version-min="${MACOS_MIN}" -DWEBRTC_POSIX -DWEBRTC_MAC -DWEBRTC_ARCH_ARM64 -DWEBRTC_APM_DEBUG_DUMP=0 \
  -include "${OUT_DIR}/absl_compat.h" -Wno-deprecated-declarations \
  -I"${SCRIPT_DIR}" -I"${SRC_DIR}/webrtc" ${ABSL_INC} \
  -c "${SCRIPT_DIR}/lasta_aec3_bridge.cpp" -o "${OUT_DIR}/lasta_aec3_bridge.o"

echo "[aec3] Archiving ${FINAL_LIB}..."
libtool -static -o "${FINAL_LIB}" "${WEBRTC_LIB}" "${OUT_DIR}/lasta_aec3_bridge.o"
ls -lh "${FINAL_LIB}"
