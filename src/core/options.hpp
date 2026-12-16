#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace mi::options {

enum class OptionScope : uint8_t {
    Public = 0,
    Dev = 1,
    TestHook = 2,
};

enum class OptionType : uint8_t {
    Bool = 0,
    Int = 1,
    UInt64 = 2,
    Double = 3,
    String = 4,
};

// Single declarative option table.
// Every environment/runtime option in src/ is declared here with one scope and one strict parser.
#define MOMETAL_PUBLIC_OPTIONS(X) \
    X(Home,                    "HOME",                       String, Public, "", "User home directory") \
    X(TmpDir,                  "TMPDIR",                     String, Public, "", "Temporary directory") \
    X(HfHubCache,              "HF_HUB_CACHE",               String, Public, "", "Hugging Face Hub cache directory") \
    X(HfHome,                  "HF_HOME",                    String, Public, "", "Hugging Face home directory") \
    X(HfToken,                 "HF_TOKEN",                   String, Public, "", "Hugging Face bearer token for gated/private repos") \
    X(ApiKey,                  "MOMETAL_API_KEY",            String, Public, "--api-key", "Bearer/API key required by HTTP server") \
    X(TileCacheDir,            "MOMETAL_TILE_CACHE_DIR",     String, Public, "", "Directory for tile Q4 cache files") \
    X(PsoCacheDir,             "MOMETAL_PSO_CACHE_DIR",      String, Public, "", "Directory for Metal binary archive PSO cache") \
    X(AneCacheDir,             "MOMETAL_ANE_CACHE_DIR",      String, Public, "", "Directory for ANE dynamic bundle and calibration caches") \
    X(DflashCacheDir,          "MOMETAL_DFLASH_CACHE_DIR",   String, Public, "", "Directory for DFlash cache files") \
    X(AllowLocalImagePaths,    "MI_ALLOW_LOCAL_IMAGE_PATHS", Bool,   Public, "", "Allow loading local filesystem image paths") \
    X(LocalImageRoot,          "MI_LOCAL_IMAGE_ROOT",        String, Public, "", "Root directory for local image paths") \
    X(PowerSaveWait,           "MOMETAL_POWER_SAVE_WAIT",    Bool,   Public, "", "Use power-saving wait instead of spin-wait") \
    X(MaxBatchSeqs,            "MOMETAL_MAX_BATCH_SEQS",     Int,    Public, "", "Override maximum concurrent batch sequences") \
    X(DynPrec,                 "MOMETAL_DYN_PREC",           String, Public, "--dyn-prec", "Dynamic-precision decode mode (off|hq|q4|fast)") \
    X(Qwen4AneUnaligned,       "MOMETAL_QWEN4_ANE_UNALIGNED",Bool,   Public, "--ane-unaligned", "Allow Qwen4 ANE prefill on unaligned incremental turns") \
    X(Qwen4AneMin,             "MOMETAL_QWEN4_ANE_MIN",      Int,    Public, "", "Override Qwen4 ANE minimum token threshold") \
    X(VisionSock,              "MOMETAL_VISION_SOCK",        String, Public, "--vision-sock", "Local Unix domain socket path for zero-copy vision frame ingest") \
    X(SttModel,                "MOMETAL_STT",                String, Public, "--stt", "Optional speech-to-text model for serve (off|auto|<spec>)")

#define MOMETAL_DEV_OPTIONS(X) \
    X(MtlShaderValidation,     "MTL_SHADER_VALIDATION",      Bool,   Dev, "", "Metal runtime shader validation active") \
    X(Checked,                 "MOMETAL_CHECKED",            Bool,   Dev, "--checked", "Enable Checked Metal dispatch logging") \
    X(NoTileCache,             "MOMETAL_NO_TILE_CACHE",      Bool,   Dev, "", "Disable tile-interleaved Q4 weight cache") \
    X(TileCacheForce,          "MOMETAL_TILE_CACHE",         Bool,   Dev, "", "Force tile cache on low-RAM hosts") \
    X(NoBinArchive,            "MOMETAL_NO_BINARCHIVE",      Bool,   Dev, "", "Disable Metal MTLBinaryArchive caching") \
    X(NoHeapAliasing,          "MOMETAL_NO_HEAP_ALIASING",   Bool,   Dev, "", "Disable MTLHeap buffer aliasing") \
    X(ForceMetal4,             "MOMETAL_FORCE_METAL4",       Bool,   Dev, "", "Opt-in to Metal 4 NAX tensor path") \
    X(DisableMetal4,           "MOMETAL_DISABLE_METAL4",     Bool,   Dev, "", "Force-disable Metal 4 NAX tensor path") \
    X(ShaderOverrideDir,       "MOMETAL_SHADER_OVERRIDE_DIR",String, Dev, "", "Dev override directory for .metal sources") \
    X(EvalChunk,               "MOMETAL_EVAL_CHUNK",         Int,    Dev, "", "Override eval prefill chunk size") \
    X(MicacheStreamThreshold,  "MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES", UInt64, Dev, "", "Disk state cache streaming threshold in bytes") \
    X(Profile,                 "MOMETAL_PROFILE",            Bool,   Dev, "", "Enable per-layer profiling output") \
    X(BatchSpecK,              "MOMETAL_BATCH_SPEC_K",       Int,    Dev, "", "Override batched speculation lookahead K") \
    X(Qwen4Gdn512,             "MOMETAL_QWEN4_GDN_512",      Bool,   Dev, "", "Force 512-thread Qwen4 GDN kernel") \
    X(Qwen4AneProfile,         "MOMETAL_QWEN4_ANE_PROFILE",  Int,    Dev, "", "Profile Qwen4 ANE offload timings (1 or 2)") \
    X(Qwen4Chunk,              "MOMETAL_QWEN4_CHUNK",        Int,    Dev, "", "Cap Qwen4 prefill chunk size") \
    X(Qwen4Profile,            "MOMETAL_QWEN4_PROFILE",      Int,    Dev, "", "Profile Qwen4 layer timings (1 or 2)") \
    X(HcSmallMax,              "MOMETAL_HC_SMALL_MAX",       UInt64, Dev, "", "Override HyperConnection small-M threshold") \
    X(Qwen4DfHead,             "MOMETAL_QWEN4_DF_HEAD",      String, Dev, "", "Override Qwen4 DFlash head mode (q4|bs|auto)") \
    X(Qwen4DfVocab,            "MOMETAL_QWEN4_DF_VOCAB",     Int,    Dev, "", "Override Qwen4 DFlash vocab subset size") \
    X(Qwen4BkeysF32,           "MOMETAL_QWEN4_BKEYS_F32",    Bool,   Dev, "", "Keep Qwen4 branch keys in FP32") \
    X(Qwen4Tg512,              "MOMETAL_QWEN4_TG512",        Bool,   Dev, "", "Force 512-thread Qwen4 MoE/QSA kernels") \
    X(PleNoReadahead,          "MOMETAL_PLE_NO_READAHEAD",   Bool,   Dev, "", "Disable PLE weight readahead") \
    X(Qwen4MtpTrace,           "MOMETAL_QWEN4_MTP_TRACE",    Bool,   Dev, "", "Trace Qwen4 speculation steps") \
    X(NoThinkLoopBreak,        "MOMETAL_NO_THINK_LOOP_BREAK",Bool,   Dev, "", "Disable thinking-loop early stop in server") \
    X(Qwen38GdnFp32,           "MOMETAL_QWEN38_GDN_FP32",    Bool,   Dev, "", "Keep BlockGraphModel GDN recurrent state in FP32") \
    X(AneSplit,                "MOMETAL_ANE_SPLIT",          String, Dev, "--ane-split", "Horizontal Dense-ANE MLP split width (off|auto|N)") \
    X(AneSplitMono,            "MOMETAL_ANE_SPLIT_MONO",     Bool,   Dev, "", "Force monolithic W8A8 ANE-split MIL (disable multi-branch split)") \
    X(AneSplitNoFwht,          "MOMETAL_ANE_SPLIT_NO_FWHT",  Bool,   Dev, "", "Disable FWHT rotation on dynamic ANE-split") \
    X(Qwen4AneFormat,          "MOMETAL_QWEN4_ANE_FORMAT",   String, Dev, "", "Override Qwen4 ANE linear pack format (f16|i8|w8a8)") \
    X(FastLmHead,              "MOMETAL_FAST_LMHEAD",        String, Dev, "--fast-lmhead", "Two-stage zero-cal WtOnly+H lm_head (off|auto|slc_q2|slc_q4|hq_q2|hq_q4)") \
    X(QtipMoe,                 "MOMETAL_QTIP_MOE",           String, Dev, "--qtip-moe", "Qwen4 Apple9 Zero-LUT QTIP-256st MoE engine (off|fisher_c|fisher_a|fisher_e|fisher_2|fisher_16g|fisher_w3|fisher_hq|r20|r25|r30|r35)") \
    X(QtipBf16Src,             "MOMETAL_QTIP_BF16_SRC",      String, Dev, "", "Optional BF16 source safetensors directory for native BF16 -> QTIP-256st encoding") \
    X(QtipHessianPath,         "MOMETAL_QTIP_HESSIAN",       String, Dev, "", "Optional calibrated Hessian binary (MOMETAL_QTIP_H1) for shrunk Full-K LDLQ encoding") \
    X(QtipHessianSave,         "MOMETAL_QTIP_HESSIAN_SAVE",  String, Dev, "", "Optional output path to accumulate & save calibrated MoE Hessians (MOMETAL_QTIP_H1)") \
    X(SmcParticles,            "MOMETAL_SMC_PARTICLES",      Int,    Dev, "--smc-particles", "Feynman-Kac Twisted SMC parallel particle count (0=off, 2..16)") \
    X(SmcBeta,                 "MOMETAL_SMC_BETA",           Double, Dev, "--smc-beta", "Feynman-Kac SMC tempering twist exponent beta (default: 1.5)") \
    X(Qwen4NoTree,             "MOMETAL_QWEN4_NO_TREE",      Bool,   Dev, "", "Disable Qwen4 M=8 Adaptive BTV Tree (force 1D linear spec)")

#define MOMETAL_TESTHOOK_OPTIONS(X) \
    X(SimulateRamGb,           "MOMETAL_SIMULATE_RAM_GB",    Double, TestHook, "", "Test hook: simulate host RAM in GiB") \
    X(Qwen4TestThrow,          "MOMETAL_QWEN4_TEST_THROW",   Int,    TestHook, "", "Test hook: inject throw at Qwen4 layer") \
    X(Qwen4Dump,               "MOMETAL_QWEN4_DUMP",         String, TestHook, "", "Test hook: activation dump directory") \
    X(Qwen4DumpLast,           "MOMETAL_QWEN4_DUMP_LAST",    Int,    TestHook, "", "Test hook: number of last tokens to dump") \
    X(Qwen4DumpLayers,         "MOMETAL_QWEN4_DUMP_LAYERS",  String, TestHook, "", "Test hook: layer list to dump")

#define MOMETAL_OPTION_TABLE(X) \
    MOMETAL_PUBLIC_OPTIONS(X) \
    MOMETAL_DEV_OPTIONS(X) \
    MOMETAL_TESTHOOK_OPTIONS(X)

enum class OptionId : uint16_t {
#define MOMETAL_OPT_ENUM(Id, Name, Type, Scope, Flag, Doc) Id,
    MOMETAL_OPTION_TABLE(MOMETAL_OPT_ENUM)
#undef MOMETAL_OPT_ENUM
    Count
};

struct OptionSpec {
    OptionId id;
    const char* env_name;
    OptionType type;
    OptionScope scope;
    const char* cli_flag;
    const char* doc;
};

// Strict boolean parser shared by every option:
// Accepts 1/true/yes/on or 0/false/no/off (ASCII case-insensitive); throws std::invalid_argument otherwise.
bool parse_strict_bool(std::string_view val, const char* option_name);

// Look up option metadata in the single declarative table.
const OptionSpec& option_spec(OptionId id) noexcept;

// Typed option readers. All environment lookups go exclusively through src/core/options.cpp.
// TestHook options return std::nullopt / default_val in release builds.
bool is_set(OptionId id);
bool get_bool(OptionId id, bool default_val = false);
std::optional<int> get_int(OptionId id);
std::optional<uint64_t> get_u64(OptionId id);
std::optional<double> get_double(OptionId id);
std::optional<std::string> get_string(OptionId id);

} // namespace mi::options
