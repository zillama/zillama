// PLM (Protocol Language Model) graph builder (stub)
// Ported from vendor/llama.cpp/src/models/plm.cpp: `llm_build_plm`
//
// Status: Skipped (reason: PLM graph builder port is incomplete; this stub keeps
// the project building while other architectures and backends are validated.)

const llama = @import("../../../llama.zig");

const llama_model = llama.llama_model;
const llm_graph_params = llama.llm_graph_params;

pub const llm_build_plm = struct {
    pub const InitError = error{ InvalidArgument, UnsupportedArch };

    pub fn init(model: llama_model, params: llm_graph_params) InitError!llm_build_plm {
        _ = params;
        _ = model orelse return error.InvalidArgument;
        return error.UnsupportedArch;
    }
};
