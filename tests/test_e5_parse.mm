// e5bundle weight-container parser regression suite (CPU-only, no Metal dispatch).
//
// Exercises mi::parse_e5_weight_sections (src/ane_share.mm) against:
//   - valid containers with variable section counts (1, 5, 16)
//   - malformed / truncated artifacts (small file, bad magic, cut header)
//   - inconsistent metadata (wrong section count, payload out of bounds,
//     overlapping payload sections)
// The parser is fail-closed: every rejection must return false with a reason.
//
// Built directly to /tmp/test_e5_parse (zero external test dependencies).

#include "ane_share.mm"
#include "metal_ctx.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace mi;

namespace mi {
// Stub for the file-IO helper owned by src/safetensors.mm (not needed for this CPU test).
std::string read_file_to_string(const std::string&) { return {}; }
} // namespace mi

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_passed;
        std::printf("[PASS] %s\n", what);
    } else {
        ++g_failed;
        std::printf("[FAIL] %s\n", what);
    }
}

// Build a container: dword[0]=n_sections, 48 reserved bytes, then `n` 32-byte
// section headers at 0x40 + i*0x20, payloads placed back-to-back at 0x200.
// Header layout: [magic 0xDEADBEEF][kind u32][payload_size u32][rsvd u32]
//                [payload_file_offset u32 @ +16][3 x rsvd u32]
std::vector<uint8_t> make_container(uint32_t n, uint32_t kind = 8u, uint32_t payload_size = 4096u) {
    std::vector<uint8_t> buf(0x200 + static_cast<size_t>(payload_size) * n, 0);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
    put32(0x00, n);               // dword[0] = number of section headers
    for (uint32_t i = 0; i < n; ++i) {
        size_t h = 0x40u + static_cast<size_t>(i) * 0x20u;
        put32(h + 0x00, 0xDEADBEEFu);
        put32(h + 0x04, kind);
        put32(h + 0x08, payload_size);
        put32(h + 0x10, 0x200u + static_cast<uint32_t>(i) * payload_size);
        put32(h + 0x14, 0u);
    }
    return buf;
}

} // namespace

int main() {
    // --- Valid containers: variable section counts ---------------------------
    for (uint32_t n : {1u, 5u, 16u}) {
        auto buf = make_container(n);
        std::vector<E5Section> secs;
        std::string why;
        bool ok = parse_e5_weight_sections(buf.data(), buf.size(), secs, why);
        check(ok && secs.size() == n, "valid container parses (variable section count)");
        if (ok) {
            bool layout_ok = true;
            for (size_t i = 0; i < secs.size(); ++i) {
                if (secs[i].kind != 8u || secs[i].size != 4096u ||
                    secs[i].off != 0x200u + i * 4096u || secs[i].hdr_off != 0x40u + i * 0x20u) {
                    layout_ok = false;
                }
            }
            check(layout_ok, "section fields (kind/size/offsets) round-trip");
        }
    }

    // --- Malformed / truncated artifacts -------------------------------------
    {
        std::vector<uint8_t> tiny(0x20, 0);
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(tiny.data(), tiny.size(), secs, why) && !why.empty(),
              "truncated file (< 0x60) rejected with reason");
    }
    {
        auto buf = make_container(3);
        std::memset(buf.data() + 0x40, 0, 4); // destroy the first section magic
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "missing section header magic at 0x40 rejected");
    }
    {
        auto buf = make_container(3);
        buf.resize(0x40 + 12); // cut inside the first header
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "truncated section header rejected");
    }
    {
        auto buf = make_container(3);
        std::memset(buf.data(), 0xFF, buf.size()); // all-FF garbage (no 0x40 magic)
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "all-garbage container rejected");
    }

    // --- Inconsistent metadata ------------------------------------------------
    {
        auto buf = make_container(3);
        uint32_t bad_n = 4;
        std::memcpy(buf.data(), &bad_n, 4); // dword[0] says 4
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "section count mismatch rejected");
    }
    {
        auto buf = make_container(2);
        // Payload offset past end of file.
        uint32_t bad_off = static_cast<uint32_t>(buf.size()) + 64u;
        std::memcpy(buf.data() + 0x40 + 0x10, &bad_off, 4);
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "payload out of bounds rejected");
    }
    {
        auto buf = make_container(2);
        // Second payload overlaps the first (same offset).
        std::memcpy(buf.data() + 0x60 + 0x10, buf.data() + 0x40 + 0x10, 4);
        std::vector<E5Section> secs;
        std::string why;
        check(!parse_e5_weight_sections(buf.data(), buf.size(), secs, why),
              "overlapping payload sections rejected");
    }

    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
