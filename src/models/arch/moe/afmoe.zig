// Ported from vendor/llama.cpp/src/models/afmoe.cpp: `llm_build_afmoe`
// Refactor: moved `llm_build_afmoe` from `src/models/afmoe.zig` -> `src/models/arch/moe/afmoe.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
// AF-MoE (Attention-Free Mixture of Experts) model graph builder.
//
// NOTE: This is a placeholder/stub. The full implementation requires
// porting the AF-MoE specific attention-free architecture which uses
// expert routing and gating mechanisms.

const std = @import("std");
const llama = @import("../../../llama.zig");
const ggml = llama.ggml;
const graph = llama.graph;

// Re-export types from llama for convenience
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

/// AF-MoE model builder struct.
/// Ported from vendor/llama.cpp/src/models/afmoe.cpp: `llm_build_afmoe`
pub const llm_build_afmoe = struct {
    base: llm_graph_context,

    pub const InitError = error{
        InvalidArgument,
        InitFailed,
        MissingTensor,
    };

    /// Initialize the AF-MoE graph builder.
    /// Returns error if model or required tensors are missing.
    pub fn init(model: ?*llama_model_repr, params: llm_graph_params) InitError!llm_build_afmoe {
        // Validate model pointer
        const m = model orelse return InitError.InvalidArgument;

        // Initialize graph context from params
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        // Validate required model tensors
        if (m.tok_embd == null) return InitError.MissingTensor;
        if (m.layers == null) return InitError.MissingTensor;

        return llm_build_afmoe{
            .base = base,
        };
    }

    /// Build the forward computation graph for AF-MoE.
    /// TODO: Port the full AF-MoE architecture from vendor code.
    pub fn build(self: *llm_build_afmoe, model: *llama_model_repr) !void {
        _ = self;
        _ = model;
        // Placeholder - full implementation requires porting AF-MoE specific logic.
        // Return a runtime error so callers can handle this gracefully.
        return error.UnsupportedArch;
    }
};
