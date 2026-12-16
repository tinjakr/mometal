#!/usr/bin/env bash
set -euo pipefail

# Build a 100% native, zero-Python, self-contained macOS bundle: build/Lasta.app
# Flags:
#   --bundle-mometal   Copy build/mometal into Lasta.app/Contents/MacOS/mometal
#   --dmg              Create drag-to-Applications installer build/Lasta.dmg
#   --no-bundle-libs   Skip embedding Homebrew Abseil dylibs into Contents/Frameworks

BUNDLE_MOMETAL=0
MAKE_DMG=0
BUNDLE_LIBS=1
for arg in "$@"; do
  case "${arg}" in
    --bundle-mometal) BUNDLE_MOMETAL=1 ;;
    --dmg) MAKE_DMG=1 ;;
    --no-bundle-libs) BUNDLE_LIBS=0 ;;
    -h|--help)
      echo "Usage: $0 [--bundle-mometal] [--dmg] [--no-bundle-libs]"
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
AEC_LIB="${REPO_ROOT}/build/lasta-aec3/liblasta_aec3.a"
AEC_HDR="${SCRIPT_DIR}/lasta_aec3.h"
AEC_BRIDGE="${SCRIPT_DIR}/lasta_aec3_bridge.cpp"

APP_DIR="${REPO_ROOT}/build/Lasta.app"
MACOS_DIR="${APP_DIR}/Contents/MacOS"
FW_DIR="${APP_DIR}/Contents/Frameworks"
RES_DIR="${APP_DIR}/Contents/Resources"
BIN_PATH="${MACOS_DIR}/Lasta"
PLIST_PATH="${APP_DIR}/Contents/Info.plist"
ICON_SRC="${SCRIPT_DIR}/AppIcon.icns"

MACOS_MIN="${LASTA_MACOS_MIN:-15.0}"

if [[ ! -f "${AEC_LIB}" ]] || [[ "${AEC_BRIDGE}" -nt "${AEC_LIB}" ]] || [[ "${SCRIPT_DIR}/build_aec3.sh" -nt "${AEC_LIB}" ]]; then
  echo "[build_app] Building liblasta_aec3.a (macOS ${MACOS_MIN}+)..."
  rm -rf "${REPO_ROOT}/build/lasta-aec3/meson-build"
  LASTA_MACOS_MIN="${MACOS_MIN}" bash "${SCRIPT_DIR}/build_aec3.sh"
fi

rm -rf "${FW_DIR}" "${RES_DIR}"
mkdir -p "${MACOS_DIR}" "${FW_DIR}" "${RES_DIR}"
if [[ -f "${ICON_SRC}" ]]; then
  cp -f "${ICON_SRC}" "${RES_DIR}/AppIcon.icns"
fi

SWIFT_SOURCES=(
  "${SCRIPT_DIR}/lasta_native.swift"
  "${SCRIPT_DIR}/lasta_audio.swift"
  "${SCRIPT_DIR}/lasta_draw.swift"
  "${SCRIPT_DIR}/lasta_hud.swift"
  "${SCRIPT_DIR}/lasta_captions.swift"
  "${SCRIPT_DIR}/lasta_ptt.swift"
  "${SCRIPT_DIR}/lasta_instant.swift"
  "${SCRIPT_DIR}/lasta_safety.swift"
  "${SCRIPT_DIR}/lasta_llm.swift"
  "${SCRIPT_DIR}/lasta_actions.swift"
  "${SCRIPT_DIR}/lasta_live_audio.swift"
  "${SCRIPT_DIR}/lasta_agent.swift"
  "${SCRIPT_DIR}/lasta_standalone.swift"
)

FRAMEWORKS=(
  Accelerate
  AppKit
  AVFoundation
  Carbon
  CoreAudio
  AudioToolbox
  ScreenCaptureKit
  CoreGraphics
  CoreMedia
  CoreVideo
  ImageIO
  UniformTypeIdentifiers
  ApplicationServices
  QuartzCore
  IOKit
)

FW_FLAGS=()
for fw in "${FRAMEWORKS[@]}"; do
  FW_FLAGS+=(-framework "${fw}")
done

ABSL_PREFIX="$(brew --prefix abseil 2>/dev/null || echo /opt/homebrew/opt/abseil)"
ABSL_LIB_DIR="${ABSL_PREFIX}/lib"
if [[ ! -d "${ABSL_LIB_DIR}" ]]; then
  echo "[build_app] Error: Abseil library directory not found at ${ABSL_LIB_DIR}. Run: brew install abseil" >&2
  exit 1
fi

ABSL_FLAGS=(
  -L"${ABSL_LIB_DIR}"
  -Xlinker -rpath -Xlinker @executable_path/../Frameworks
  -labsl_strings
  -labsl_base
  -labsl_raw_logging_internal
  -labsl_throw_delegate
  -labsl_synchronization
)

echo "[build_app] Compiling 13 Swift modules (arm64-apple-macos${MACOS_MIN}) -> ${BIN_PATH}..."
swiftc -O -parse-as-library \
  -target "arm64-apple-macos${MACOS_MIN}" \
  -import-objc-header "${AEC_HDR}" \
  "${FW_FLAGS[@]}" \
  "${SWIFT_SOURCES[@]}" \
  -L "$(dirname "${AEC_LIB}")" -llasta_aec3 -lc++ \
  "${ABSL_FLAGS[@]}" \
  -o "${BIN_PATH}"

# Bundle all non-system dylibs (Abseil & transitive deps) into Contents/Frameworks so Lasta.app is 100% portable!
if [[ "${BUNDLE_LIBS}" -eq 1 ]]; then
  echo "[build_app] Bundling non-system dylibs into Contents/Frameworks..."
  python3 - "${BIN_PATH}" "${FW_DIR}" "${ABSL_LIB_DIR}" <<'PY'
import os, shutil, subprocess, sys

bin_path, fw_dir, absl_dir = sys.argv[1], sys.argv[2], sys.argv[3]

def list_deps(path: str) -> list[str]:
    out = subprocess.check_output(["otool", "-L", path], text=True)
    deps = []
    for line in out.splitlines()[1:]:
        dep = line.strip().split(" ", 1)[0]
        if not dep:
            continue
        if dep.startswith(("/System/", "/usr/lib/", "@executable_path/", "@loader_path/")):
            continue
        deps.append(dep)
    return deps

def resolve_dep(dep: str, parent_dir: str) -> str:
    if dep.startswith("@rpath/"):
        name = dep[len("@rpath/"):]
        for cand_dir in (parent_dir, absl_dir, "/opt/homebrew/lib", "/usr/local/lib"):
            cand = os.path.join(cand_dir, name)
            if os.path.exists(cand):
                return os.path.realpath(cand)
    if os.path.exists(dep):
        return os.path.realpath(dep)
    raise FileNotFoundError(f"Cannot resolve dylib dependency: {dep}")

queue = [(bin_path, os.path.dirname(bin_path), True)]
copied: dict[str, str] = {}  # basename -> dst_path

while queue:
    target, parent_dir, is_main = queue.pop(0)
    for dep in list_deps(target):
        real = resolve_dep(dep, parent_dir)
        base = os.path.basename(dep)
        dst = os.path.join(fw_dir, base)
        if base not in copied:
            shutil.copy2(real, dst)
            os.chmod(dst, 0o755)
            subprocess.check_call(["install_name_tool", "-id", f"@loader_path/{base}", dst])
            copied[base] = dst
            queue.append((dst, os.path.dirname(real), False))
        new_ref = f"@executable_path/../Frameworks/{base}" if is_main else f"@loader_path/{base}"
        if dep != new_ref:
            subprocess.check_call(["install_name_tool", "-change", dep, new_ref, target])

print(f"[build_app] Embedded {len(copied)} dylibs into {fw_dir}")
PY
fi

if [[ "${BUNDLE_MOMETAL}" -eq 1 ]]; then
  MOMETAL_BIN="${REPO_ROOT}/build/mometal"
  if [[ ! -x "${MOMETAL_BIN}" ]]; then
    echo "[build_app] Error: --bundle-mometal requested but ${MOMETAL_BIN} not found" >&2
    exit 1
  fi
  cp -f "${MOMETAL_BIN}" "${MACOS_DIR}/mometal"
  chmod +x "${MACOS_DIR}/mometal"
  # Bundle all 7 companion precompiled .metallib shader libraries in canonical Contents/Resources/shaders/
  # so QTIP-MoE, FastLmHead, ANE-Split v2, and BlockGraphModel models work standalone in /Applications/Lasta.app.
  SHADER_RES_DIR="${RES_DIR}/shaders"
  mkdir -p "${SHADER_RES_DIR}"
  COMPANION_LIBS=(
    universal_linear_m30.metallib
    universal_moe_m30.metallib
    block_gate2_m30.metallib
    ane_dyn_split_m30.metallib
    fast_lmhead_m30.metallib
    qtip_moe_m30.metallib
    smc_twist_m30.metallib
    cohere_asr_m30.metallib
  )
  COPIED_LIBS=0
  for lib in "${COMPANION_LIBS[@]}"; do
    if [[ -f "${REPO_ROOT}/build/${lib}" ]]; then
      cp -f "${REPO_ROOT}/build/${lib}" "${SHADER_RES_DIR}/${lib}"
      COPIED_LIBS=$((COPIED_LIBS + 1))
    fi
  done
  echo "[build_app] Bundled mometal + ${COPIED_LIBS}/${#COMPANION_LIBS[@]} companion .metallib shaders"
fi

cat <<'EOF' > "${PLIST_PATH}"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>com.mometal.lasta</string>
    <key>CFBundleName</key>
    <string>Lasta</string>
    <key>CFBundleDisplayName</key>
    <string>Lasta</string>
    <key>CFBundleExecutable</key>
    <string>Lasta</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0</string>
    <key>CFBundleVersion</key>
    <string>2.0</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Lasta listens to your microphone when you trigger Push-to-Talk or Hands-Free Voice.</string>
    <key>NSAudioCaptureUsageDescription</key>
    <string>Lasta captures system audio locally for acoustic echo cancellation, audio Q&amp;A, and live captions.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>Lasta captures your screen on demand when you ask it to see or interact with visible apps.</string>
</dict>
</plist>
EOF

# Sign cleanly: prefer LASTA_SIGN_IDENTITY or local Apple Development cert for stable TCC grants, else ad-hoc.
SIGN_ID="${LASTA_SIGN_IDENTITY:-}"
if [[ -z "${SIGN_ID}" ]]; then
  SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Apple Development:/{print $2; exit}' || true)"
fi

sign_item() {
  local target="$1"
  if [[ -n "${SIGN_ID}" ]]; then
    codesign --force --sign "${SIGN_ID}" "${target}" 2>/dev/null || codesign --force --sign - "${target}"
  else
    codesign --force --sign - "${target}"
  fi
}

shopt -s nullglob
for dylib in "${FW_DIR}"/*.dylib; do
  sign_item "${dylib}"
done
if [[ -x "${MACOS_DIR}/mometal" ]]; then
  sign_item "${MACOS_DIR}/mometal"
fi
shopt -u nullglob

if [[ -n "${SIGN_ID}" ]]; then
  echo "[build_app] Signing ${APP_DIR} with '${SIGN_ID}'..."
  if ! codesign --force --sign "${SIGN_ID}" "${APP_DIR}" 2>/dev/null; then
    echo "[build_app] Dev cert sign failed; falling back to ad-hoc signing..."
    codesign --force --sign - -i com.mometal.lasta "${APP_DIR}"
  fi
else
  echo "[build_app] Ad-hoc signing ${APP_DIR} (-i com.mometal.lasta)..."
  codesign --force --sign - -i com.mometal.lasta "${APP_DIR}"
fi

codesign --verify --deep --strict "${APP_DIR}"
echo "[build_app] Built ${APP_DIR} ($(du -sh "${APP_DIR}" | awk '{print $1}'))"

if [[ "${MAKE_DMG}" -eq 1 ]]; then
  DMG_PATH="${REPO_ROOT}/build/Lasta.dmg"
  STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lasta-dmg.XXXXXX")"
  trap 'rm -rf "${STAGE_DIR}"' EXIT
  cp -R "${APP_DIR}" "${STAGE_DIR}/Lasta.app"
  ln -s /Applications "${STAGE_DIR}/Applications"
  if [[ -f "${ICON_SRC}" ]]; then
    cp -f "${ICON_SRC}" "${STAGE_DIR}/.VolumeIcon.icns"
    if command -v SetFile >/dev/null 2>&1; then
      SetFile -a C "${STAGE_DIR}" 2>/dev/null || true
    fi
  fi
  rm -f "${DMG_PATH}"
  echo "[build_app] Creating ${DMG_PATH}..."
  hdiutil create -volname "Lasta" -srcfolder "${STAGE_DIR}" -ov -format UDZO "${DMG_PATH}" >/dev/null
  echo "[build_app] Built ${DMG_PATH} ($(du -sh "${DMG_PATH}" | awk '{print $1}'))"
fi
