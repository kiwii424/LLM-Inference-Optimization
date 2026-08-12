// Python bindings for the attention kernel ladder.
// Each version is exposed under its own name so the benchmark harness can
// select rungs by string.

#include <torch/extension.h>

#include <pybind11/stl.h>

#include <string>
#include <vector>

#include "attn_api.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attn_v0", &attn_v0, "v0 naive, score matrix in HBM");
    m.def("attn_v1", &attn_v1, "v1 fused, coalesced, two-pass softmax");
    m.def("attn_v2", &attn_v2, "v2 shared-memory K/V tiling, two-pass");
    m.def("attn_v3", &attn_v3, "v3 online softmax, single pass");
    m.def("attn_v4", &attn_v4, "v4 vectorized loads, padded smem");
    m.def("attn_v4_nopad", &attn_v4_nopad, "v4 without smem padding (ablation)");
    m.def("attn_v5", &attn_v5, "v5 warp shuffles, cp.async double buffering");
    m.def("attn_v6", &attn_v6, "v6 tensor-core score GEMM (fp16, stretch)");

    m.def("versions", [] {
        return std::vector<std::string>{
            "attn_v0", "attn_v1", "attn_v2", "attn_v3",
            "attn_v4", "attn_v4_nopad", "attn_v5", "attn_v6"};
    });
}
