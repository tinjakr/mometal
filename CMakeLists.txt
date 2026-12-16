cmake_minimum_required(VERSION 3.24)

# Target macOS 15.0 unless the caller chooses otherwise. Without this the host SDK's version becomes the
# minimum, which breaks older systems and folds @available guards. Must be set before project().
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment version" FORCE)
endif()

project(mometal VERSION 1.6.0 LANGUAGES C CXX OBJCXX ASM)

if(NOT APPLE)
    message(FATAL_ERROR "mometal requires macOS / Apple Silicon")
endif()

# Build-time git hash generator (updates generated/version.cpp whenever HEAD changes, without unnecessary rebuilds).
set(_MOMETAL_VER_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/gen_version.cmake")
file(WRITE "${_MOMETAL_VER_SCRIPT}"
    "execute_process(\n"
    "    COMMAND git rev-parse --short HEAD\n"
    "    WORKING_DIRECTORY \"${CMAKE_CURRENT_SOURCE_DIR}\"\n"
    "    OUTPUT_VARIABLE MOMETAL_GIT_HASH\n"
    "    OUTPUT_STRIP_TRAILING_WHITESPACE\n"
    "    ERROR_QUIET\n"
    ")\n"
    "if(NOT MOMETAL_GIT_HASH)\n"
    "    set(MOMETAL_GIT_HASH \"unknown\")\n"
    "endif()\n"
    "set(PROJECT_VERSION \"${PROJECT_VERSION}\")\n"
    "configure_file(\"${CMAKE_CURRENT_SOURCE_DIR}/src/cli/version.cpp.in\" \"${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp\" @ONLY)\n"
)
execute_process(COMMAND "${CMAKE_COMMAND}" -P "${_MOMETAL_VER_SCRIPT}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(MOMETAL_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cli
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ane
    ${CMAKE_CURRENT_SOURCE_DIR}/src/server
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models
    ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/spec
    ${CMAKE_CURRENT_SOURCE_DIR}/src/blocks
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders
)

# ------------------------------------------------------------------------------
# Strict 4-target library DAG:
#   1. mometal_host    (100% pure C++20: sampler, tokenizer, chat templates, server; zero ObjC++/Metal)
#   2. mometal_runtime (ObjC++ Apple framework bridge: Metal HAL, safetensors, vision, ANE, blocks, spec)
#   3. mometal_models  (model backends & DFlash 2 drafter)
#   4. mometal         (CLI executable)
# Plus an INTERFACE `mometal_core` alias so existing tests/tools linking `mometal_core` remain seamless.
# ------------------------------------------------------------------------------
add_library(mometal_host STATIC
    src/core/gguf.cpp
    src/core/binding_check.cpp
    src/core/options.cpp
    src/core/sampler.cpp
    src/core/stt.cpp
    src/blocks/arch_specs.cpp
    src/text/tokenizer.cpp
    src/text/chat_templates.cpp
    src/server/server.cpp
)

add_library(mometal_runtime STATIC
    src/core/safetensors.mm
    src/core/gguf_store.mm
    src/core/tile_cache.mm
    src/core/dyn_prec_moe.mm
    src/core/fast_lmhead_cache.mm
    src/core/qtip_moe_cache.mm
    src/core/smc_controller.mm
    src/core/hf_pull.mm
    src/core/metal_ctx.mm
    src/core/cohere_asr.mm
    src/core/vision.mm
    src/ane/ane_runtime.mm
    src/ane/ane_split.mm
    src/ane/ane_builder.mm
    src/spec/bitscreen_head.mm
    src/spec/logit_compact.mm
    src/blocks/linear_exec.mm
    src/blocks/gdn_exec.mm
    src/blocks/attn_exec.mm
    src/blocks/moe_exec.mm
    src/models/dflash.mm
    src/blocks/block_graph_model.mm
)

add_library(mometal_models STATIC
    src/core/runtime.mm
    src/models/model_registry.mm
    src/models/qwen4/qwen4_branches.mm
    src/models/qwen4/qwen4_load.mm
    src/models/qwen4/qwen4_forward.mm
    src/models/qwen4/qwen4_spec.mm
    src/models/qwen4/qwen4_state.mm
    src/models/qwen4/qwen4_hc.mm
    src/models/qwen4/qwen4_loop.mm
    src/models/qwen4/qwen4_moe.mm
    src/models/qwen4/qwen4_ple.mm
    src/models/qwen4/qwen4_qsa.mm
    src/models/qwen4/qwen4_ane.mm
    src/models/inkling2/inkling2.mm
)

target_include_directories(mometal_host PUBLIC ${MOMETAL_INCLUDE_DIRS})
target_include_directories(mometal_runtime PUBLIC ${MOMETAL_INCLUDE_DIRS})
target_include_directories(mometal_models PUBLIC ${MOMETAL_INCLUDE_DIRS})

# Production libraries load embedded + companion precompiled .metallib blobs (zero compile-time paths in release binary).

option(MOMETAL_ENABLE_LTO "Enable ThinLTO in Release builds (AppleClang)" ON)

# Optimization, warnings and ARC shared by every target in this file.
function(mometal_target_defaults TARGET)
    target_compile_options(${TARGET} PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release,RelWithDebInfo>:-fno-math-errno>
        -Wall
        -Wextra
        -Werror
        $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    )
    if(MOMETAL_ENABLE_LTO AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${TARGET} PRIVATE $<$<CONFIG:Release>:-flto=thin>)
        get_target_property(_type ${TARGET} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${TARGET} PRIVATE $<$<CONFIG:Release>:-flto=thin>)
        endif()
    endif()
endfunction()

mometal_target_defaults(mometal_host)
mometal_target_defaults(mometal_runtime)
mometal_target_defaults(mometal_models)

target_link_libraries(mometal_runtime PUBLIC
    mometal_host
    "-framework Foundation"
    "-framework Metal"
    "-framework CoreFoundation"
    "-framework CoreGraphics"
    "-framework ImageIO"
    "-framework CoreML"
    "-framework CoreVideo"
    "-framework IOSurface"
    "-framework Accelerate"
)
target_link_libraries(mometal_models PUBLIC mometal_runtime)

add_library(mometal_core INTERFACE)
target_link_libraries(mometal_core INTERFACE mometal_models)

add_custom_target(mometal_version_gen
    COMMAND "${CMAKE_COMMAND}" -P "${_MOMETAL_VER_SCRIPT}"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp"
)

add_executable(mometal
    src/cli/main.cpp
    src/cli/cli_eval.cpp
    src/cli/options_release.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/generated/version.cpp"
)
add_dependencies(mometal mometal_version_gen)

target_link_libraries(mometal PRIVATE mometal_core)
mometal_target_defaults(mometal)

if(APPLE)
    target_link_options(mometal PRIVATE $<$<CONFIG:Release>:-Wl,-dead_strip>)
endif()

# Precompile all Metal shaders to .metallib (requires the Xcode Metal offline toolchain; configure fails closed otherwise).
execute_process(
    COMMAND xcrun -sdk macosx metal --version
    RESULT_VARIABLE MOMETAL_HAS_METAL_RC
    OUTPUT_VARIABLE MOMETAL_METAL_VERSION_RAW
    ERROR_QUIET
)
execute_process(
    COMMAND xcrun -sdk macosx --find metallib
    RESULT_VARIABLE MOMETAL_HAS_METALLIB_RC
    OUTPUT_QUIET ERROR_QUIET
)

if(MOMETAL_HAS_METAL_RC EQUAL 0 AND MOMETAL_HAS_METALLIB_RC EQUAL 0)
    string(REGEX REPLACE "\r?\n.*" "" MOMETAL_METAL_VERSION "${MOMETAL_METAL_VERSION_RAW}")
    message(STATUS "mometal: Metal offline toolchain detected (${MOMETAL_METAL_VERSION}); precompiling .metallib shaders into ${CMAKE_CURRENT_BINARY_DIR}")

    # Find the relaxed-math and optimization flags this toolchain accepts. The kernels rely on -INFINITY and
    # isfinite(), so a flag set that assumes finite math (-ffast-math, -ffinite-math-only) must not be used.
    set(_MOMETAL_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.metal")
    set(_MOMETAL_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_flag_probe.air")
    file(WRITE "${_MOMETAL_PROBE_SRC}" "#include <metal_stdlib>\nusing namespace metal;\nkernel void _probe(device float* x [[buffer(0)]]) { x[0] = isfinite(x[0]) ? x[0] : -INFINITY; }\n")

    set(_MOMETAL_MIN_OS "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(NOT _MOMETAL_MIN_OS)
        set(_MOMETAL_MIN_OS "15.0")
    endif()
    set(_MOMETAL_MIN_OS_FLAG "-mmacosx-version-min=${_MOMETAL_MIN_OS}")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 "${_MOMETAL_MIN_OS_FLAG}" "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_MIN_OS_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(NOT _MOMETAL_MIN_OS_RC EQUAL 0)
        set(_MOMETAL_MIN_OS_FLAG "")
    endif()

    set(_MOMETAL_OPT_FLAG "-O2")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} -O3 "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_O3_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(_MOMETAL_O3_RC EQUAL 0)
        set(_MOMETAL_OPT_FLAG "-O3")
    endif()

    set(_MOMETAL_MATH_FLAGS "-fno-fast-math")
    foreach(_CAND IN ITEMS
        "-fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast"
        "-fmath-mode=relaxed -fmath-floating-point-functions=fast"
        "-fmetal-math-mode=relaxed"
        "-fmath-mode=relaxed"
        "-ffast-math -fno-finite-math-only"
    )
        separate_arguments(_CAND_ARGS UNIX_COMMAND "${_CAND}")
        execute_process(
            COMMAND xcrun -sdk macosx metal -c -std=metal3.0 ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_CAND_ARGS} "${_MOMETAL_PROBE_SRC}" -o "${_MOMETAL_PROBE_AIR}"
            RESULT_VARIABLE _CAND_RC
            OUTPUT_QUIET ERROR_QUIET
        )
        if(_CAND_RC EQUAL 0)
            set(_MOMETAL_MATH_FLAGS ${_CAND_ARGS})
            break()
        endif()
    endforeach()
    file(REMOVE "${_MOMETAL_PROBE_SRC}" "${_MOMETAL_PROBE_AIR}")
    message(STATUS "mometal: Metal offline compiler flags: ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS}")

    set(MOMETAL_METALLIBS "")
    set(MOMETAL_METALLIB_NAMES "")
    file(GLOB MOMETAL_SHADER_HEADERS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/core/*.h"
    )
    function(mometal_add_metallib TAG SRC_NAME STD_VER OUT_SUFFIX)
        set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SRC_NAME}")
        set(AIR_PATH "${CMAKE_CURRENT_BINARY_DIR}/${TAG}_${OUT_SUFFIX}.air")
        set(LIB_NAME "${TAG}_${OUT_SUFFIX}.metallib")
        set(LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/${LIB_NAME}")
        add_custom_command(
            OUTPUT "${LIB_PATH}"
            BYPRODUCTS "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metal -c -std=${STD_VER} -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS} "${SRC_PATH}" -o "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metallib "${AIR_PATH}" -o "${LIB_PATH}"
            DEPENDS "${SRC_PATH}" ${MOMETAL_SHADER_HEADERS}
            COMMENT "Precompiling Metal shader ${SRC_NAME} (${STD_VER}) -> ${LIB_NAME}"
            VERBATIM
        )
        list(APPEND MOMETAL_METALLIBS "${LIB_PATH}")
        list(APPEND MOMETAL_METALLIB_NAMES "${LIB_NAME}")
        set(MOMETAL_METALLIBS "${MOMETAL_METALLIBS}" PARENT_SCOPE)
        set(MOMETAL_METALLIB_NAMES "${MOMETAL_METALLIB_NAMES}" PARENT_SCOPE)
    endfunction()

    mometal_add_metallib("common"       "common.metal"       "metal3.0" "m30")
    mometal_add_metallib("unified_attn" "unified_attn.metal" "metal3.0" "m30")
    mometal_add_metallib("qwen38"       "qwen38.metal"       "metal3.0" "m30")
    mometal_add_metallib("dflash"       "dflash.metal"       "metal3.0" "m30")
    mometal_add_metallib("inkling2"     "inkling2.metal"     "metal3.0" "m30")
    mometal_add_metallib("block_ops"    "block_ops.metal"    "metal3.0" "m30")
    mometal_add_metallib("vision"       "vision.metal"       "metal3.0" "m30")
    mometal_add_metallib("vision"       "vision.metal"       "metal3.1" "m31")
    mometal_add_metallib("tfc_ops"      "tfc/tfc_ops.metal"  "metal3.0" "m30")
    mometal_add_metallib("tfc_head"     "tfc/tfc_head.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_loop"     "tfc/tfc_loop.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_loop"     "tfc/tfc_loop.metal" "metal3.1" "m31")
    mometal_add_metallib("tfc_qsa"      "tfc/tfc_qsa.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_hc_ple"   "tfc/tfc_hc_ple.metal" "metal3.0" "m30")
    mometal_add_metallib("tfc_moe"      "tfc/tfc_moe.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_gdn"      "tfc/tfc_gdn.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_q4dec"    "tfc/tfc_q4dec.metal"  "metal3.0" "m30")
    mometal_add_metallib("qwen4_batch"  "qwen4_batch.metal"    "metal3.0" "m30")
    mometal_add_metallib("tfc_linear"   "tfc/tfc_linear.metal" "metal3.0" "m30")
    mometal_add_metallib("dyn_prec_moe" "dyn_prec_moe.metal"   "metal3.0" "m30")

    # Probe offline Metal 4.0 support (Xcode 26+ SDK) to precompile m4_matmul_m40.metallib when available.
    set(_MOMETAL_M4_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_m4_probe.metal")
    set(_MOMETAL_M4_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_mometal_m4_probe.air")
    file(WRITE "${_MOMETAL_M4_PROBE_SRC}" "#include <metal_stdlib>\nusing namespace metal;\nkernel void _m4probe(device float* x [[buffer(0)]]) { x[0] += 1.0f; }\n")
    execute_process(
        COMMAND xcrun -sdk macosx metal -c -std=metal4.0 -mmacosx-version-min=26.0 "${_MOMETAL_M4_PROBE_SRC}" -o "${_MOMETAL_M4_PROBE_AIR}"
        RESULT_VARIABLE _MOMETAL_HAS_M4_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    file(REMOVE "${_MOMETAL_M4_PROBE_SRC}" "${_MOMETAL_M4_PROBE_AIR}")
    if(_MOMETAL_HAS_M4_RC EQUAL 0 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal")
        set(_M4_AIR "${CMAKE_CURRENT_BINARY_DIR}/m4_matmul_m40.air")
        set(_M4_LIB "${CMAKE_CURRENT_BINARY_DIR}/m4_matmul_m40.metallib")
        add_custom_command(
            OUTPUT "${_M4_LIB}"
            BYPRODUCTS "${_M4_AIR}"
            COMMAND xcrun -sdk macosx metal -c -std=metal4.0 -mmacosx-version-min=26.0 -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" ${_MOMETAL_OPT_FLAG} ${_MOMETAL_MATH_FLAGS} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal" -o "${_M4_AIR}"
            COMMAND xcrun -sdk macosx metallib "${_M4_AIR}" -o "${_M4_LIB}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/m4_matmul.metal" ${MOMETAL_SHADER_HEADERS}
            COMMENT "Precompiling Metal 4.0 NAX shader m4_matmul.metal -> m4_matmul_m40.metallib"
            VERBATIM
        )
        list(APPEND MOMETAL_METALLIBS "${_M4_LIB}")
        list(APPEND MOMETAL_METALLIB_NAMES "m4_matmul_m40.metallib")
    endif()

    # Companion (non-embedded) precompiled metallibs (keeps embedded __DATA,__const strictly under 5 MiB gate).
    set(MOMETAL_COMPANION_METALLIBS "")
    function(mometal_add_companion_metallib TAG SRC_NAME STD_VER OUT_SUFFIX)
        set(SRC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SRC_NAME}")
        set(AIR_PATH "${CMAKE_CURRENT_BINARY_DIR}/${TAG}_${OUT_SUFFIX}.air")
        set(LIB_NAME "${TAG}_${OUT_SUFFIX}.metallib")
        set(LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/${LIB_NAME}")
        set(_MATH ${_MOMETAL_MATH_FLAGS})
        if(ARGC GREATER 4 AND ARGV4 STREQUAL "SAFE_IEEE")
            set(_MATH "-fno-fast-math")
        endif()
        add_custom_command(
            OUTPUT "${LIB_PATH}"
            BYPRODUCTS "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metal -c -std=${STD_VER} -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" ${_MOMETAL_MIN_OS_FLAG} ${_MOMETAL_OPT_FLAG} ${_MATH} "${SRC_PATH}" -o "${AIR_PATH}"
            COMMAND xcrun -sdk macosx metallib "${AIR_PATH}" -o "${LIB_PATH}"
            DEPENDS "${SRC_PATH}" ${MOMETAL_SHADER_HEADERS}
            COMMENT "Precompiling companion Metal shader ${SRC_NAME} (${STD_VER}) -> ${LIB_NAME}"
            VERBATIM
        )
        list(APPEND MOMETAL_COMPANION_METALLIBS "${LIB_PATH}")
        set(MOMETAL_COMPANION_METALLIBS "${MOMETAL_COMPANION_METALLIBS}" PARENT_SCOPE)
    endfunction()

    mometal_add_companion_metallib("universal_linear" "universal_linear.metal" "metal3.0" "m30")
    mometal_add_companion_metallib("universal_moe"    "universal_moe.metal"    "metal3.0" "m30")
    mometal_add_companion_metallib("block_gate2"      "block_gate2.metal"      "metal3.0" "m30")
    mometal_add_companion_metallib("ane_dyn_split"    "ane_dyn_split.metal"    "metal3.0" "m30")
    mometal_add_companion_metallib("fast_lmhead"      "fast_lmhead.metal"      "metal3.0" "m30")
    mometal_add_companion_metallib("qtip_moe"         "qtip_moe.metal"         "metal3.0" "m30")
    mometal_add_companion_metallib("smc_twist"        "smc_twist.metal"        "metal3.0" "m30" "SAFE_IEEE")
    mometal_add_companion_metallib("cohere_asr"       "cohere_asr.metal"       "metal3.0" "m30")

    add_custom_target(mometal_shaders ALL DEPENDS ${MOMETAL_METALLIBS} ${MOMETAL_COMPANION_METALLIBS})
    add_dependencies(mometal mometal_shaders)

    # Embed all offline-compiled .metallib binaries into __DATA,__const via .incbin for standalone relocatable execution.
    set(_EMB_ASM "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_metallibs.S")
    set(_EMB_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_metallibs_table.cpp")
    set(_ASM_CONTENT "// Auto-generated by CMake: embedded offline .metallib shader blobs\n.section __DATA,__const\n")
    set(_CPP_DECLS "#include \"embedded_metallib.hpp\"\nextern \"C\" {\n")
    set(_CPP_ENTRIES "namespace mi {\nstatic const EmbeddedMetallib kEmbeddedMetallibs[] = {\n")
    list(LENGTH MOMETAL_METALLIBS _N_LIBS)
    math(EXPR _LAST_IDX "${_N_LIBS} - 1")
    foreach(_IDX RANGE 0 ${_LAST_IDX})
        list(GET MOMETAL_METALLIBS ${_IDX} _LPATH)
        list(GET MOMETAL_METALLIB_NAMES ${_IDX} _LNAME)
        string(REGEX REPLACE "[^a-zA-Z0-9]" "_" _SYM "${_LNAME}")
        string(APPEND _ASM_CONTENT
            ".balign 16\n"
            ".globl _mometal_emb_${_SYM}_start\n"
            "_mometal_emb_${_SYM}_start:\n"
            ".incbin \"${_LPATH}\"\n"
            ".globl _mometal_emb_${_SYM}_end\n"
            "_mometal_emb_${_SYM}_end:\n"
        )
        string(APPEND _CPP_DECLS
            "extern const uint8_t mometal_emb_${_SYM}_start[];\n"
            "extern const uint8_t mometal_emb_${_SYM}_end[];\n"
        )
        string(APPEND _CPP_ENTRIES
            "    {\"${_LNAME}\", mometal_emb_${_SYM}_start, static_cast<size_t>(mometal_emb_${_SYM}_end - mometal_emb_${_SYM}_start)},\n"
        )
    endforeach()
    string(APPEND _CPP_DECLS "}\n")
    string(APPEND _CPP_ENTRIES
        "};\n"
        "const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return kEmbeddedMetallibs; }\n"
        "const EmbeddedMetallib* embedded_metallibs_end() noexcept { return kEmbeddedMetallibs + (sizeof(kEmbeddedMetallibs) / sizeof(kEmbeddedMetallibs[0])); }\n"
        "} // namespace mi\n"
    )
    set(_CPP_CONTENT "${_CPP_DECLS}${_CPP_ENTRIES}")
    set(_SAME_ASM FALSE)
    if(EXISTS "${_EMB_ASM}")
        file(READ "${_EMB_ASM}" _OLD_ASM)
        string(COMPARE EQUAL "${_OLD_ASM}" "${_ASM_CONTENT}" _SAME_ASM)
    endif()
    if(NOT _SAME_ASM)
        file(WRITE "${_EMB_ASM}" "${_ASM_CONTENT}")
    endif()
    set(_SAME_CPP FALSE)
    if(EXISTS "${_EMB_CPP}")
        file(READ "${_EMB_CPP}" _OLD_CPP)
        string(COMPARE EQUAL "${_OLD_CPP}" "${_CPP_CONTENT}" _SAME_CPP)
    endif()
    if(NOT _SAME_CPP)
        file(WRITE "${_EMB_CPP}" "${_CPP_CONTENT}")
    endif()
    set_source_files_properties("${_EMB_ASM}" PROPERTIES OBJECT_DEPENDS "${MOMETAL_METALLIBS}")
    add_library(mometal_embedded_shaders STATIC "${_EMB_ASM}" "${_EMB_CPP}")
    target_include_directories(mometal_embedded_shaders PRIVATE ${MOMETAL_INCLUDE_DIRS})
    add_dependencies(mometal_embedded_shaders mometal_shaders)
    target_link_libraries(mometal_runtime PRIVATE mometal_embedded_shaders)
else()
    message(FATAL_ERROR
        "mometal: Metal offline toolchain (xcrun -sdk macosx metal & metallib) is required to configure and build. "
        "Install via 'xcodebuild -downloadComponent MetalToolchain'.")
endif()

install(TARGETS mometal RUNTIME DESTINATION bin)
# Install .metal/.h sources BEFORE companion .metallib files so installed .metallib mtime >= .metal mtime
# (embedded .metallib blobs are already linked into mometal via __DATA,__const).
install(DIRECTORY shaders/ DESTINATION share/mometal/shaders FILES_MATCHING PATTERN "*.metal" PATTERN "*.h")
install(FILES ${MOMETAL_COMPANION_METALLIBS} DESTINATION share/mometal/shaders)
install(FILES LICENSE README.md docs/GUARANTEES.md DESTINATION share/doc/mometal)

include(CTest)
if(BUILD_TESTING)
    # Host tests: headers plus the sampler. No model weights, no GPU.
    foreach(_test IN ITEMS test_host_core test_host_speculation)
        add_executable(${_test} tests/${_test}.mm src/core/sampler.cpp src/core/options.cpp)
        target_include_directories(${_test} PRIVATE ${MOMETAL_INCLUDE_DIRS})
        mometal_target_defaults(${_test})
        add_test(NAME ${_test} COMMAND ${_test})
        set_tests_properties(${_test} PROPERTIES LABELS "host")
    endforeach()

    # Phase 0 v2 pure-C++20 invariants: links ONLY mometal_host (zero ObjC++ / zero Metal).
    add_executable(test_v2_invariants tests/test_v2_invariants.cpp)
    target_link_libraries(test_v2_invariants PRIVATE mometal_host)
    target_compile_definitions(test_v2_invariants PRIVATE MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    mometal_target_defaults(test_v2_invariants)
    add_test(NAME test_v2_invariants COMMAND test_v2_invariants)
    set_tests_properties(test_v2_invariants PROPERTIES LABELS "host")

    # Host-only CONFIG-STRICT & BIND gate test binary (pure C++20, zero GPU).
    add_executable(test_config_bind tests/test_config_bind.cpp)
    target_link_libraries(test_config_bind PRIVATE mometal_host)
    mometal_target_defaults(test_config_bind)
    add_test(NAME test_config_bind COMMAND test_config_bind)
    set_tests_properties(test_config_bind PROPERTIES LABELS "host")

    # M0 SERVE-DEFAULTS gate & Defect 22 / 56 host tests (pure C++20, links only mometal_host).
    add_executable(test_serve_defaults tests/test_serve_defaults.cpp)
    target_link_libraries(test_serve_defaults PRIVATE mometal_host)
    mometal_target_defaults(test_serve_defaults)
    add_test(NAME test_serve_defaults COMMAND test_serve_defaults)
    set_tests_properties(test_serve_defaults PROPERTIES LABELS "host")

    # M1 Wave 6 host gates: JSON, TEXT-IDS, TEMPLATE-HASH, L-CHI2, SPEC-HOST (pure C++20).
    add_executable(test_wave6_host tests/test_wave6_host.cpp)
    target_link_libraries(test_wave6_host PRIVATE mometal_host)
    mometal_target_defaults(test_wave6_host)
    add_test(
        NAME test_wave6_host
        COMMAND test_wave6_host --gate all --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_wave6_host PROPERTIES LABELS "host")

    # M2 Wave 1 host gates: API-REPLAY, CONSTRAIN, INJECT, TOOL-STREAM, HOST (pure C++20).
    add_executable(test_m2_server_host tests/test_m2_server_host.cpp)
    target_link_libraries(test_m2_server_host PRIVATE mometal_host)
    mometal_target_defaults(test_m2_server_host)
    add_test(NAME test_m2_server_host COMMAND test_m2_server_host)
    set_tests_properties(test_m2_server_host PROPERTIES LABELS "host")

    # M2 Wave 2 host gates: SCHED-SIM, CACHE-HIT (pure C++20).
    add_executable(test_m2_sched_host tests/test_m2_sched_host.cpp)
    target_link_libraries(test_m2_sched_host PRIVATE mometal_host)
    mometal_target_defaults(test_m2_sched_host)
    add_test(NAME test_m2_sched_host COMMAND test_m2_sched_host)
    set_tests_properties(test_m2_sched_host PROPERTIES LABELS "host")

    # M2 Wave 3 host gates: STATE-PROP, CHAT-IDS, MEM-BUDGET, MEM-PRESSURE, DISK-FAULT (pure C++20).
    add_executable(test_m2_budget_host tests/test_m2_budget_host.cpp)
    target_link_libraries(test_m2_budget_host PRIVATE mometal_host)
    mometal_target_defaults(test_m2_budget_host)
    add_test(NAME test_m2_budget_host COMMAND test_m2_budget_host)
    set_tests_properties(test_m2_budget_host PROPERTIES LABELS "host")

    # M2 Gate FUZZ: pure-C++20 structured parser fuzzing harness.
    add_executable(test_m2_fuzz_host tests/test_m2_fuzz_host.cpp)
    target_link_libraries(test_m2_fuzz_host PRIVATE mometal_host)
    mometal_target_defaults(test_m2_fuzz_host)
    add_test(NAME test_m2_fuzz_host COMMAND test_m2_fuzz_host)
    set_tests_properties(test_m2_fuzz_host PROPERTIES LABELS "host")

    # Multi-model router over loopback TCP sockets + CLI parser hardening (pure C++20).
    add_executable(test_m5_depth_host tests/test_m5_depth_host.cpp)
    target_link_libraries(test_m5_depth_host PRIVATE mometal_host)
    mometal_target_defaults(test_m5_depth_host)
    add_test(NAME test_m5_depth_host COMMAND test_m5_depth_host)
    set_tests_properties(test_m5_depth_host PROPERTIES LABELS "host")

    # Phase 0 v2 GPU & hardware gates: archive stress, AGX occupancy, ANE policy fallback, zero-swap guard.
    add_executable(test_v2_gpu_gates tests/test_v2_gpu_gates.mm)
    target_link_libraries(test_v2_gpu_gates PRIVATE mometal_core)
    target_compile_definitions(test_v2_gpu_gates PRIVATE MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    mometal_target_defaults(test_v2_gpu_gates)
    add_dependencies(test_v2_gpu_gates mometal_shaders)
    add_test(NAME test_v2_gpu_gates COMMAND test_v2_gpu_gates "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    set_tests_properties(test_v2_gpu_gates PROPERTIES LABELS "gpu;shaders")

    # Offline TFC shader suite: embedded .metallib loading, FC specialization, shape predicates, SRAM gates.
    add_executable(test_tfc_shaders tests/test_tfc_shaders.mm)
    target_link_libraries(test_tfc_shaders PRIVATE mometal_core)
    mometal_target_defaults(test_tfc_shaders)
    add_dependencies(test_tfc_shaders mometal_shaders)
    add_test(NAME test_tfc_shaders COMMAND test_tfc_shaders)
    set_tests_properties(test_tfc_shaders PROPERTIES LABELS "gpu;shaders")

    add_executable(test_k_gates tests/test_k_gates.mm)
    target_include_directories(test_k_gates PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_k_gates PRIVATE mometal_runtime)
    mometal_target_defaults(test_k_gates)
    add_dependencies(test_k_gates mometal_shaders)
    add_test(NAME test_k_gates COMMAND test_k_gates --suite all)
    set_tests_properties(test_k_gates PROPERTIES LABELS "gpu;kernels")

    add_executable(test_wave5_gates tests/test_wave5_gates.mm)
    target_include_directories(test_wave5_gates PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_wave5_gates PRIVATE mometal_models)
    mometal_target_defaults(test_wave5_gates)
    add_dependencies(test_wave5_gates mometal_shaders)
    add_test(NAME test_wave5_gates COMMAND test_wave5_gates --gate all)
    set_tests_properties(test_wave5_gates PROPERTIES LABELS "gpu;e2e")

    # Kernel tests: compile the shaders from source and compare kernels with CPU references. No model weights.
    foreach(_test IN ITEMS test_kernels_core test_kernels_parity)
        add_executable(${_test} tests/${_test}.mm)
        target_include_directories(${_test} PRIVATE ${MOMETAL_INCLUDE_DIRS})
        target_link_libraries(${_test} PRIVATE mometal_core "-framework Metal" "-framework Foundation")
        mometal_target_defaults(${_test})
        add_test(NAME ${_test} COMMAND ${_test} "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
        set_tests_properties(${_test} PROPERTIES LABELS "gpu;kernels")
    endforeach()

    add_executable(test_dyn_prec_moe tests/test_dyn_prec_moe.mm)
    target_include_directories(test_dyn_prec_moe PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_dyn_prec_moe PRIVATE mometal_runtime "-framework Metal" "-framework Foundation")
    mometal_target_defaults(test_dyn_prec_moe)
    add_dependencies(test_dyn_prec_moe mometal_shaders)
    add_test(NAME test_dyn_prec_moe COMMAND test_dyn_prec_moe "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    set_tests_properties(test_dyn_prec_moe PROPERTIES LABELS "gpu;kernels")

    add_executable(test_fast_lmhead tests/test_fast_lmhead.mm)
    target_include_directories(test_fast_lmhead PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_fast_lmhead PRIVATE mometal_runtime "-framework Metal" "-framework Foundation" "-framework Accelerate")
    mometal_target_defaults(test_fast_lmhead)
    add_dependencies(test_fast_lmhead mometal_shaders)
    add_test(NAME test_fast_lmhead COMMAND test_fast_lmhead "${CMAKE_CURRENT_SOURCE_DIR}/shaders/fast_lmhead.metal" --synthetic-only)
    set_tests_properties(test_fast_lmhead PROPERTIES LABELS "gpu;kernels")

    add_executable(test_qtip_moe tests/test_qtip_moe.mm)
    target_include_directories(test_qtip_moe PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_qtip_moe PRIVATE mometal_runtime "-framework Metal" "-framework Foundation")
    mometal_target_defaults(test_qtip_moe)
    add_dependencies(test_qtip_moe mometal_shaders)
    add_test(NAME test_qtip_moe COMMAND test_qtip_moe "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    set_tests_properties(test_qtip_moe PROPERTIES LABELS "gpu;kernels")

    add_executable(test_smc_controller tests/test_smc_controller.mm)
    target_include_directories(test_smc_controller PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_smc_controller PRIVATE mometal_runtime "-framework Metal" "-framework Foundation")
    mometal_target_defaults(test_smc_controller)
    add_dependencies(test_smc_controller mometal_shaders)
    add_test(NAME test_smc_controller COMMAND test_smc_controller "${CMAKE_CURRENT_SOURCE_DIR}/shaders/smc_twist.metal")
    set_tests_properties(test_smc_controller PROPERTIES LABELS "gpu;kernels")

    add_executable(test_cohere_asr tests/test_cohere_asr.mm)
    target_include_directories(test_cohere_asr PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_cohere_asr PRIVATE mometal_runtime "-framework Metal" "-framework Foundation" "-framework Accelerate")
    mometal_target_defaults(test_cohere_asr)
    add_dependencies(test_cohere_asr mometal_shaders)
    add_test(NAME test_cohere_asr COMMAND test_cohere_asr)
    set_tests_properties(test_cohere_asr PROPERTIES LABELS "gpu;kernels")

    # Qwen4-35B-A3B parts against mlx-lm reference activations (single layers of the real model). They run only when
    # MOMETAL_QWEN4_REF names a directory holding refdump_f32/ and refdump/; otherwise they report Skipped. See
    # tests/qwen4_ref_test.sh for the variables.
    foreach(_test IN ITEMS test_qwen4_hc test_qwen4_ple test_qwen4_layers test_qwen4_ane test_qwen4_model)
        add_executable(${_test} tests/${_test}.mm)
        target_link_libraries(${_test} PRIVATE mometal_core)
        mometal_target_defaults(${_test})
    endforeach()
    target_compile_definitions(test_qwen4_layers PRIVATE QWEN4_TEST_LINK_PARTS)
    target_compile_definitions(test_qwen4_ane PRIVATE MOMETAL_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    add_dependencies(test_qwen4_layers mometal_shaders)
    add_dependencies(test_qwen4_ane mometal_shaders)
    add_dependencies(test_qwen4_model mometal_shaders)
    # The MoE test compiles src/models/qwen4/qwen4_moe.mm into itself to read the block's intermediate buffers.
    add_executable(test_qwen4_moe tests/test_qwen4_moe.mm src/core/safetensors.mm src/core/metal_ctx.mm src/core/dyn_prec_moe.mm)
    target_include_directories(test_qwen4_moe PRIVATE ${MOMETAL_INCLUDE_DIRS})
    target_link_libraries(test_qwen4_moe PRIVATE mometal_host mometal_embedded_shaders "-framework Metal" "-framework Foundation")
    mometal_target_defaults(test_qwen4_moe)
    foreach(_test IN ITEMS test_qwen4_hc test_qwen4_moe test_qwen4_ple test_qwen4_layers test_qwen4_ane)
        add_test(NAME ${_test}
                 COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_ref_test.sh" ${_test} $<TARGET_FILE:${_test}> "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(${_test} PROPERTIES LABELS "gpu;qwen4-ref" SKIP_REGULAR_EXPRESSION ": skipped ")
    endforeach()
    # Self-contained weight-free Qwen4 tests (run unconditionally without MOMETAL_QWEN4_REF).
    add_test(NAME test_qwen4_moe_synthetic COMMAND test_qwen4_moe --synthetic)
    set_tests_properties(test_qwen4_moe_synthetic PROPERTIES LABELS "gpu;qwen4")
    add_test(NAME test_qwen4_ane_synthetic COMMAND test_qwen4_ane)
    set_tests_properties(test_qwen4_ane_synthetic PROPERTIES LABELS "gpu;qwen4")
    add_test(NAME test_qwen4_model_synthetic COMMAND test_qwen4_model synthetic)
    set_tests_properties(test_qwen4_model_synthetic PROPERTIES LABELS "gpu;qwen4")
    add_test(NAME test_qwen4_layers_synthetic COMMAND $<TARGET_FILE:test_qwen4_layers> --synthetic)
    set_tests_properties(test_qwen4_layers_synthetic PROPERTIES LABELS "qwen4;gpu")
    add_test(NAME test_qwen4_ple_hash
             COMMAND test_qwen4_ple --hash "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/qwen4_ple_hash.txt" --no-net --no-gpu)
    set_tests_properties(test_qwen4_ple_hash PROPERTIES LABELS "qwen4;cpu;host")
    # The whole model in the default setup (ANE prefill and DFlash 2) against the GPU-only model (see tests/test_qwen4_model.mm).
    foreach(_mode IN ITEMS turns pairs abort cache)
        add_test(NAME test_qwen4_model_${_mode}
                 COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_ref_test.sh" test_qwen4_model_${_mode} $<TARGET_FILE:test_qwen4_model>
                         "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(test_qwen4_model_${_mode} PROPERTIES LABELS "gpu;qwen4-ref" SKIP_REGULAR_EXPRESSION ": skipped ")
    endforeach()

    # Qwen4 QSA indexer and sparse attention: the kernels against a CPU reference on random data (no model weights), and
    # one attention layer of the real model against mlx-lm when MOMETAL_QWEN4_QSA_REF is set (tests/qwen4_qsa_test.sh).
    add_executable(test_qwen4_qsa tests/test_qwen4_qsa.mm)
    target_link_libraries(test_qwen4_qsa PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_qsa)
    add_test(NAME test_qwen4_qsa COMMAND test_qwen4_qsa --synthetic)
    set_tests_properties(test_qwen4_qsa PROPERTIES LABELS "gpu;qwen4")
    add_test(NAME test_qwen4_qsa_layer COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_qsa_test.sh" $<TARGET_FILE:test_qwen4_qsa>)
    set_tests_properties(test_qwen4_qsa_layer PROPERTIES LABELS "gpu;qwen4-ref" SKIP_REGULAR_EXPRESSION ": skipped ")

    add_executable(test_qwen4_loop tests/test_qwen4_loop.mm)
    target_link_libraries(test_qwen4_loop PRIVATE mometal_core)
    mometal_target_defaults(test_qwen4_loop)
    add_test(NAME test_qwen4_loop COMMAND test_qwen4_loop)
    set_tests_properties(test_qwen4_loop PROPERTIES LABELS "gpu;qwen4")

    # Qwen4 end-to-end harness (not a test): prefill logits, teacher-forced and greedy decode, and perplexity on the full
    # model, written to files for comparison with mlx-lm. See the header of tests/qwen4_e2e.mm.
    add_executable(qwen4_e2e tests/qwen4_e2e.mm)
    target_link_libraries(qwen4_e2e PRIVATE mometal_core)
    mometal_target_defaults(qwen4_e2e)

    # End-to-end test: a small synthetic model through load, prefill, decode, the tokenizer and the HTTP server.
    add_executable(test_e2e_synthetic tests/test_e2e_synthetic.mm)
    target_link_libraries(test_e2e_synthetic PRIVATE mometal_core)
    mometal_target_defaults(test_e2e_synthetic)
    add_dependencies(test_e2e_synthetic mometal_shaders)
    add_test(
        NAME test_e2e_synthetic
        COMMAND test_e2e_synthetic
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_e2e_synthetic PROPERTIES LABELS "gpu;e2e")

    # Foundation GPU suite: GGUF + Dense-BF16 TileQ4Cache, ModelRegistry, and BlockGraphModel across Llama/Qwen2/Qwen3/Gemma3.
    add_executable(test_block_foundation tests/test_block_foundation.mm)
    target_link_libraries(test_block_foundation PRIVATE mometal_core)
    mometal_target_defaults(test_block_foundation)
    add_dependencies(test_block_foundation mometal_shaders)
    add_test(
        NAME test_block_foundation
        COMMAND test_block_foundation
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_block_foundation PROPERTIES LABELS "gpu;e2e")

    # Universal multi-quant linear engine suite: all 19 non-Q4 native QuantKinds, E2E BlockGraphModel, M4 Max SOL roofline.
    add_executable(test_universal_linear tests/test_universal_linear.mm)
    target_link_libraries(test_universal_linear PRIVATE mometal_core)
    mometal_target_defaults(test_universal_linear)
    add_dependencies(test_universal_linear mometal_shaders)
    add_test(
        NAME test_universal_linear
        COMMAND test_universal_linear
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_universal_linear PROPERTIES LABELS "gpu;e2e")

    # Gate 2 universal BlockGraphModel suite: Quest sparse decode, multi-quant FastLmHead, SuffixCache/Wide-DAG, Universal ANE-Split v2 + auto-calibration.
    add_executable(test_gate2_blocks tests/test_gate2_blocks.mm)
    target_link_libraries(test_gate2_blocks PRIVATE mometal_core)
    mometal_target_defaults(test_gate2_blocks)
    add_dependencies(test_gate2_blocks mometal_shaders)
    add_test(
        NAME test_gate2_blocks
        COMMAND test_gate2_blocks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_gate2_blocks PROPERTIES LABELS "gpu;e2e")

    # Gate 3 universal BlockGraphModel suite: multi-quant sparse MoE, declarative qwen38 self-parity, Vision + 3D MRoPE.
    add_executable(test_gate3_blocks tests/test_gate3_blocks.mm)
    target_link_libraries(test_gate3_blocks PRIVATE mometal_core)
    mometal_target_defaults(test_gate3_blocks)
    add_dependencies(test_gate3_blocks mometal_shaders)
    add_test(
        NAME test_gate3_blocks
        COMMAND test_gate3_blocks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_gate3_blocks PROPERTIES LABELS "gpu;e2e")

    # Gate 4 universal BlockGraphModel suite: Split-K SOL fusion, universal DFlash 2 (Q4 qwen38 + BF16 Llama), default strangler cutover.
    add_executable(test_gate4_blocks tests/test_gate4_blocks.mm)
    target_link_libraries(test_gate4_blocks PRIVATE mometal_core)
    mometal_target_defaults(test_gate4_blocks)
    add_dependencies(test_gate4_blocks mometal_shaders)
    add_test(
        NAME test_gate4_blocks
        COMMAND test_gate4_blocks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_gate4_blocks PROPERTIES LABELS "gpu;e2e")

    # Gate 5 universal BlockGraphModel suite: TFC SK-norm/ab fusion, shared GdnExec Tree-WY (BF16+FP32),
    # universal M=8 Adaptive BTV Tree + CB1/CB2 overlap (Q4 qwen38 + BF16 Llama + MLX Q4 Sparse MoE).
    add_executable(test_gate5_blocks tests/test_gate5_blocks.mm)
    target_link_libraries(test_gate5_blocks PRIVATE mometal_core)
    mometal_target_defaults(test_gate5_blocks)
    add_dependencies(test_gate5_blocks mometal_shaders)
    add_test(
        NAME test_gate5_blocks
        COMMAND test_gate5_blocks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_gate5_blocks PROPERTIES LABELS "gpu;e2e")

    # Continuous batching & shared-prefix tree decoding GPU + live HTTP server suite.
    add_executable(test_continuous_batch tests/test_continuous_batch.mm)
    target_link_libraries(test_continuous_batch PRIVATE mometal_core)
    mometal_target_defaults(test_continuous_batch)
    add_dependencies(test_continuous_batch mometal_shaders)
    add_test(
        NAME test_continuous_batch
        COMMAND test_continuous_batch
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_continuous_batch PROPERTIES LABELS "gpu;e2e")

    # Hybrid continuous batching & COW shared-prefix tree decoding suite (Qwen3.8 + Qwen4).
    add_executable(test_hybrid_batch tests/test_hybrid_batch.mm)
    target_link_libraries(test_hybrid_batch PRIVATE mometal_core)
    mometal_target_defaults(test_hybrid_batch)
    add_dependencies(test_hybrid_batch mometal_shaders)
    add_test(
        NAME test_hybrid_batch
        COMMAND test_hybrid_batch
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(test_hybrid_batch PROPERTIES LABELS "gpu;e2e")

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        file(GLOB MOMETAL_PY_FILES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/tools/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.py"
        )
        add_test(NAME python_syntax COMMAND "${Python3_EXECUTABLE}" -m py_compile ${MOMETAL_PY_FILES})
        set_tests_properties(python_syntax PROPERTIES LABELS "host;python" ENVIRONMENT "PYTHONPYCACHEPREFIX=${CMAKE_CURRENT_BINARY_DIR}/pycache")
    endif()
endif()
