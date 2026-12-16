#pragma once

// Pure-C++20 header-only safetensors binding validator (Gate BIND).
// Reads only config.json + safetensors headers / index.json (zero weight payload I/O, zero GPU)
// and verifies zero missing tensors, zero unexpected unbound tensors, and matching dtypes/shapes
// across all supported model families.

#include "json.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

struct BindingTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
};

struct BindingReport {
    bool ok = false;
    std::string arch;
    size_t expected_count = 0;
    size_t present_count = 0;
    size_t ignored_count = 0;
    std::vector<std::string> missing;
    std::vector<std::string> unbound;
    std::vector<std::string> mismatches;
};

// Reads config.json + safetensors shard headers from `model_dir` (without reading weight bytes).
BindingReport check_safetensors_binding(const std::string& model_dir);

// Validates a parsed config.json against a header-only map of tensor name -> {dtype, shape}.
// Set `check_shapes = false` when validating an index.json-only name set without shard headers.
BindingReport check_safetensors_binding_from_map(
    const Json& cfg,
    const std::unordered_map<std::string, BindingTensorMeta>& tensors,
    bool check_shapes = true);

} // namespace mi
