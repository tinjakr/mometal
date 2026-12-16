#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace mi {

struct EmbeddedMetallib {
    const char*    name;
    const uint8_t* data;
    size_t         size;
};

// Implemented by CMake-generated embedded_metallibs_table.cpp (.incbin __DATA,__const).
const EmbeddedMetallib* embedded_metallibs_begin() noexcept;
const EmbeddedMetallib* embedded_metallibs_end() noexcept;

inline const EmbeddedMetallib* find_embedded_metallib(const std::string& filename) noexcept {
    for (const EmbeddedMetallib* it = embedded_metallibs_begin(); it != embedded_metallibs_end(); ++it) {
        if (it->name && filename == it->name && it->data != nullptr && it->size > 0) {
            return it;
        }
    }
    return nullptr;
}

inline size_t total_embedded_metallib_bytes() noexcept {
    size_t total = 0;
    for (const EmbeddedMetallib* it = embedded_metallibs_begin(); it != embedded_metallibs_end(); ++it) {
        total += it->size;
    }
    return total;
}

} // namespace mi
