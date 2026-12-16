#pragma once

// Pure-C++20 Speech-to-Text (STT) engine interface, WAV decoder, and multipart helpers
// (zero ObjC++ / zero Metal headers — safe to include from src/cli, src/server, and host tests).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mi {

struct SttRequest {
    std::vector<float> pcm_16k;            // Mono 16 kHz float32 in [-1, 1]
    std::string        language = "en";    // "en", "de", "fr", ..., or "auto"
    std::string        transcript_mode = "clean"; // "clean" | "verbatim"
    int                max_tokens = 512;
};

struct SttResult {
    std::string text;
    std::string language;
    std::string model_id;
    double      audio_seconds = 0.0;
    double      frontend_ms   = 0.0;
    double      encode_ms     = 0.0;
    double      decode_ms     = 0.0;
    double      total_ms      = 0.0;
    int         tokens        = 0;
};

class SttEngine {
public:
    virtual ~SttEngine() = default;

    virtual SttResult transcribe(const SttRequest& req) = 0;
    virtual SttResult transcribe_wav_bytes(const uint8_t* data, size_t len,
                                           const std::string& language = "en",
                                           const std::string& transcript_mode = "clean",
                                           int max_tokens = 512) = 0;

    virtual const std::string& model_id() const = 0;
    virtual const std::string& arch() const = 0;
    virtual double load_time_ms() const = 0;
    virtual size_t weight_bytes() const = 0;
};

// Decodes a RIFF/WAVE file in memory (PCM16, PCM24, PCM32, IEEE Float32; any channel count & sample rate)
// into mono 16 kHz float32 samples in [-1, 1]. Pure C++20, zero external dependencies.
bool decode_wav_to_16k_mono(const uint8_t* data, size_t len,
                            std::vector<float>& out_pcm_16k,
                            std::string& err_out);

// Minimal RFC 2046 multipart/form-data parser for OpenAI POST /v1/audio/transcriptions.
struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::string_view data;
};

bool parse_multipart_form_data(std::string_view content_type_header,
                               std::string_view body,
                               std::vector<MultipartPart>& out_parts,
                               std::string& err_out);

} // namespace mi
