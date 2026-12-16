// Pure-C++20 WAV decoder and RFC 2046 multipart/form-data parser for mometal STT.
#include "stt.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace mi {

namespace {

inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline int16_t read_le_i16(const uint8_t* p) noexcept {
    return static_cast<int16_t>(read_le16(p));
}

inline int32_t read_le_i32(const uint8_t* p) noexcept {
    return static_cast<int32_t>(read_le32(p));
}

inline float read_le_f32(const uint8_t* p) noexcept {
    const uint32_t u = read_le32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string_view trim_ws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

// High-quality windowed-sinc resampler for arbitrary input sample rates to 16 kHz.
void resample_to_16k(const std::vector<float>& in, uint32_t src_rate, std::vector<float>& out) {
    constexpr uint32_t kDstRate = 16000u;
    if (in.empty()) {
        out.clear();
        return;
    }
    if (src_rate == kDstRate) {
        out = in;
        return;
    }
    const double ratio = static_cast<double>(src_rate) / static_cast<double>(kDstRate);
    const size_t out_len = static_cast<size_t>(std::llround(static_cast<double>(in.size()) / ratio));
    out.assign(out_len, 0.0f);
    if (out_len == 0) return;

    // Anti-aliased Hann-windowed sinc interpolation (16-tap half-width).
    constexpr int kHalfWidth = 16;
    constexpr double kPi = 3.14159265358979323846;
    const double cutoff = (src_rate > kDstRate) ? (static_cast<double>(kDstRate) / static_cast<double>(src_rate)) : 1.0;
    const double scale = cutoff;
    const int radius = static_cast<int>(std::ceil(static_cast<double>(kHalfWidth) / cutoff));
    const int n_in = static_cast<int>(in.size());

    for (size_t i = 0; i < out_len; ++i) {
        const double center = static_cast<double>(i) * ratio;
        const int idx0 = static_cast<int>(std::floor(center));
        const int lo = std::max(0, idx0 - radius);
        const int hi = std::min(n_in - 1, idx0 + radius);
        double acc = 0.0;
        double wsum = 0.0;
        for (int j = lo; j <= hi; ++j) {
            const double dx = static_cast<double>(j) - center;
            const double u = dx * cutoff;
            if (std::fabs(u) >= static_cast<double>(kHalfWidth)) continue;
            double sinc = 1.0;
            if (std::fabs(u) > 1e-12) {
                const double x = kPi * u;
                sinc = std::sin(x) / x;
            }
            const double win = 0.5 * (1.0 + std::cos(kPi * u / static_cast<double>(kHalfWidth)));
            const double w = sinc * win * scale;
            acc += static_cast<double>(in[static_cast<size_t>(j)]) * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-12) ? static_cast<float>(acc / wsum) : 0.0f;
    }
}

bool extract_header_param(std::string_view header_val, std::string_view key_lower, std::string& out_val) {
    out_val.clear();
    size_t pos = 0;
    while (pos < header_val.size()) {
        size_t semi = header_val.find(';', pos);
        std::string_view seg = (semi == std::string_view::npos)
            ? header_val.substr(pos)
            : header_val.substr(pos, semi - pos);
        seg = trim_ws(seg);
        size_t eq = seg.find('=');
        if (eq != std::string_view::npos) {
            std::string_view k = trim_ws(seg.substr(0, eq));
            std::string_view v = trim_ws(seg.substr(eq + 1));
            if (ascii_lower(k) == key_lower) {
                if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
                    v = v.substr(1, v.size() - 2);
                    // Unescape backslash-escaped quotes inside quoted-string
                    std::string unesc;
                    unesc.reserve(v.size());
                    for (size_t i = 0; i < v.size(); ++i) {
                        if (v[i] == '\\' && i + 1 < v.size()) {
                            unesc.push_back(v[++i]);
                        } else {
                            unesc.push_back(v[i]);
                        }
                    }
                    out_val = std::move(unesc);
                } else {
                    out_val.assign(v.data(), v.size());
                }
                return true;
            }
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
    return false;
}

} // namespace

bool decode_wav_to_16k_mono(const uint8_t* data, size_t len,
                            std::vector<float>& out_pcm_16k,
                            std::string& err_out) {
    out_pcm_16k.clear();
    err_out.clear();

    if (!data || len < 12u) {
        err_out = "WAV input too short (< 12 bytes)";
        return false;
    }
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        err_out = "Unsupported audio format: expected RIFF/WAVE header";
        return false;
    }

    bool has_fmt = false;
    bool has_data = false;
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    uint16_t block_align = 0;
    const uint8_t* pcm_ptr = nullptr;
    size_t pcm_bytes = 0;

    size_t off = 12u;
    while (off + 8u <= len) {
        const uint8_t* cid = data + off;
        const uint32_t csize = read_le32(data + off + 4u);
        off += 8u;
        const size_t avail = len - off;
        const size_t clamped_size = std::min<size_t>(static_cast<size_t>(csize), avail);

        if (std::memcmp(cid, "fmt ", 4) == 0) {
            if (clamped_size < 16u) {
                err_out = "Truncated WAV fmt chunk";
                return false;
            }
            audio_format = read_le16(data + off + 0u);
            num_channels = read_le16(data + off + 2u);
            sample_rate = read_le32(data + off + 4u);
            block_align = read_le16(data + off + 12u);
            bits_per_sample = read_le16(data + off + 14u);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID's first 16 bits
            if (audio_format == 0xFFFEu && clamped_size >= 40u) {
                audio_format = read_le16(data + off + 24u);
            }
            has_fmt = true;
        } else if (std::memcmp(cid, "data", 4) == 0) {
            pcm_ptr = data + off;
            // Some streaming WAV encoders set csize = 0xFFFFFFFF or 0; use available bytes in that case.
            pcm_bytes = (csize == 0xFFFFFFFFu || csize == 0u) ? avail : clamped_size;
            has_data = true;
            if (has_fmt) break;
        }

        const size_t advance = static_cast<size_t>(csize) + (static_cast<size_t>(csize) & 1u);
        if (advance > avail) break;
        off += advance;
    }

    if (!has_fmt || !has_data) {
        err_out = "WAV file missing fmt or data chunk";
        return false;
    }
    if (num_channels == 0u || num_channels > 16u) {
        err_out = "Unsupported WAV channel count: " + std::to_string(num_channels);
        return false;
    }
    if (sample_rate < 4000u || sample_rate > 192000u) {
        err_out = "Unsupported WAV sample rate: " + std::to_string(sample_rate);
        return false;
    }

    const bool is_pcm = (audio_format == 1u);
    const bool is_float = (audio_format == 3u);
    if (!is_pcm && !is_float) {
        err_out = "Unsupported WAV audio format tag: " + std::to_string(audio_format) + " (expected PCM=1 or IEEE Float=3)";
        return false;
    }
    if (is_pcm && bits_per_sample != 16u && bits_per_sample != 24u && bits_per_sample != 32u && bits_per_sample != 8u) {
        err_out = "Unsupported PCM bit depth: " + std::to_string(bits_per_sample);
        return false;
    }
    if (is_float && bits_per_sample != 32u) {
        err_out = "Unsupported IEEE float bit depth: " + std::to_string(bits_per_sample);
        return false;
    }

    const size_t bytes_per_sample = static_cast<size_t>(bits_per_sample) / 8u;
    const size_t min_frame_bytes = bytes_per_sample * static_cast<size_t>(num_channels);
    const size_t frame_stride = (block_align >= min_frame_bytes) ? static_cast<size_t>(block_align) : min_frame_bytes;
    if (frame_stride == 0u) {
        err_out = "Invalid WAV block_align";
        return false;
    }

    const size_t num_frames = pcm_bytes / frame_stride;
    if (num_frames == 0u) {
        return true; // Valid empty WAV
    }

    // Cap at 30 minutes @ 192kHz to prevent OOM on corrupted headers.
    constexpr size_t kMaxFrames = 30ull * 60ull * 192000ull;
    if (num_frames > kMaxFrames) {
        err_out = "WAV duration exceeds safety limit";
        return false;
    }

    std::vector<float> mono(num_frames, 0.0f);
    const float inv_ch = 1.0f / static_cast<float>(num_channels);

    for (size_t i = 0; i < num_frames; ++i) {
        const uint8_t* frame = pcm_ptr + i * frame_stride;
        float sum = 0.0f;
        for (uint16_t ch = 0; ch < num_channels; ++ch) {
            const uint8_t* sp = frame + static_cast<size_t>(ch) * bytes_per_sample;
            float v = 0.0f;
            if (is_float) {
                v = read_le_f32(sp);
                if (!std::isfinite(v)) v = 0.0f;
            } else if (bits_per_sample == 16u) {
                v = static_cast<float>(read_le_i16(sp)) / 32768.0f;
            } else if (bits_per_sample == 24u) {
                int32_t s24 = static_cast<int32_t>(sp[0]) |
                              (static_cast<int32_t>(sp[1]) << 8) |
                              (static_cast<int32_t>(sp[2]) << 16);
                if (s24 & 0x800000) s24 |= ~0xFFFFFF;
                v = static_cast<float>(s24) / 8388608.0f;
            } else if (bits_per_sample == 32u) {
                v = static_cast<float>(static_cast<double>(read_le_i32(sp)) / 2147483648.0);
            } else if (bits_per_sample == 8u) {
                v = (static_cast<float>(sp[0]) - 128.0f) / 128.0f;
            }
            sum += v;
        }
        mono[i] = sum * inv_ch;
    }

    if (sample_rate == 16000u) {
        out_pcm_16k = std::move(mono);
    } else {
        resample_to_16k(mono, sample_rate, out_pcm_16k);
    }
    return true;
}

bool parse_multipart_form_data(std::string_view content_type_header,
                               std::string_view body,
                               std::vector<MultipartPart>& out_parts,
                               std::string& err_out) {
    out_parts.clear();
    err_out.clear();

    const std::string ct_lower = ascii_lower(content_type_header);
    if (ct_lower.find("multipart/form-data") == std::string::npos) {
        err_out = "Expected Content-Type: multipart/form-data";
        return false;
    }
    std::string boundary;
    if (!extract_header_param(content_type_header, "boundary", boundary) || boundary.empty()) {
        err_out = "Missing multipart boundary parameter";
        return false;
    }

    const std::string delim = "--" + boundary;
    size_t pos = body.find(delim);
    if (pos == std::string_view::npos) {
        err_out = "Multipart boundary not found in request body";
        return false;
    }

    while (pos != std::string_view::npos) {
        pos += delim.size();
        if (pos + 2u <= body.size() && body.substr(pos, 2u) == "--") {
            break; // Closing boundary "--<boundary>--"
        }
        if (pos + 2u <= body.size() && body[pos] == '\r' && body[pos + 1u] == '\n') {
            pos += 2u;
        } else if (pos < body.size() && body[pos] == '\n') {
            pos += 1u;
        }

        // Find end of part headers
        size_t hdr_end = body.find("\r\n\r\n", pos);
        size_t sep_len = 4u;
        if (hdr_end == std::string_view::npos) {
            hdr_end = body.find("\n\n", pos);
            sep_len = 2u;
        }
        if (hdr_end == std::string_view::npos) {
            err_out = "Malformed multipart part headers";
            return false;
        }

        const std::string_view part_hdrs = body.substr(pos, hdr_end - pos);
        const size_t data_start = hdr_end + sep_len;
        const size_t next_delim = body.find(delim, data_start);
        if (next_delim == std::string_view::npos) {
            err_out = "Unterminated multipart section";
            return false;
        }

        size_t data_end = next_delim;
        if (data_end >= data_start + 2u && body[data_end - 2u] == '\r' && body[data_end - 1u] == '\n') {
            data_end -= 2u;
        } else if (data_end >= data_start + 1u && body[data_end - 1u] == '\n') {
            data_end -= 1u;
        }

        MultipartPart part;
        part.data = body.substr(data_start, data_end - data_start);

        // Parse part headers line by line
        size_t hp = 0;
        while (hp < part_hdrs.size()) {
            size_t nl = part_hdrs.find('\n', hp);
            std::string_view line = (nl == std::string_view::npos)
                ? part_hdrs.substr(hp)
                : part_hdrs.substr(hp, nl - hp);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                const std::string hname = ascii_lower(trim_ws(line.substr(0, colon)));
                const std::string_view hval = trim_ws(line.substr(colon + 1));
                if (hname == "content-disposition") {
                    extract_header_param(hval, "name", part.name);
                    extract_header_param(hval, "filename", part.filename);
                } else if (hname == "content-type") {
                    part.content_type.assign(hval.data(), hval.size());
                }
            }
            if (nl == std::string_view::npos) break;
            hp = nl + 1;
        }

        if (!part.name.empty()) {
            out_parts.push_back(std::move(part));
        }
        pos = next_delim;
    }

    if (out_parts.empty()) {
        err_out = "No valid multipart parts found";
        return false;
    }
    return true;
}

} // namespace mi
