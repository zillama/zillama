const common = @import("../common.zig");

// Minimal ModelBuilder factory helper.
// Expected model module API:
// - pub const <BuilderType> = struct { pub fn init(model: common.llama_model, params: common.llm_graph_params) !<BuilderType> }
// - The BuilderType should expose a `base: common.llm_graph_context` field and perform graph construction in its `init` or helper methods.
//
// `init` should return an error union (`!BuilderType`) for recoverable failures
// (allocation, invalid args, ABI mismatch). This factory returns the same
// error union so callers can handle initialization failures uniformly.

pub fn createBuilder(comptime BuilderType: type, model: common.llama_model, params: common.llm_graph_params) !BuilderType {
    return BuilderType.init(model, params);
}

// Example usage (in a model module):
// const builder = try createBuilder(llm_build_gpt2, model, params);
// The returned `builder` can then be used according to that module's API.
