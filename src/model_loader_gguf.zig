const std = @import("std");
const gguf = @import("gguf.zig");
const llama = @import("llama.zig");

const ggml = llama.ggml;

// Ported from vendor/llama.cpp/src/llama-arch.cpp: `LLM_ARCH_NAMES`.
const ArchStringMap = std.StaticStringMap(llama.llm_arch).initComptime(.{
    .{ "clip", .LLM_ARCH_CLIP },
    .{ "llama", .LLM_ARCH_LLAMA },
    .{ "llama4", .LLM_ARCH_LLAMA4 },
    .{ "deci", .LLM_ARCH_DECI },
    .{ "falcon", .LLM_ARCH_FALCON },
    .{ "grok", .LLM_ARCH_GROK },
    .{ "gpt2", .LLM_ARCH_GPT2 },
    .{ "gptj", .LLM_ARCH_GPTJ },
    .{ "gptneox", .LLM_ARCH_GPTNEOX },
    .{ "mpt", .LLM_ARCH_MPT },
    .{ "baichuan", .LLM_ARCH_BAICHUAN },
    .{ "starcoder", .LLM_ARCH_STARCODER },
    .{ "refact", .LLM_ARCH_REFACT },
    .{ "bert", .LLM_ARCH_BERT },
    .{ "nomic-bert", .LLM_ARCH_NOMIC_BERT },
    .{ "nomic-bert-moe", .LLM_ARCH_NOMIC_BERT_MOE },
    .{ "neo-bert", .LLM_ARCH_NEO_BERT },
    .{ "jina-bert-v2", .LLM_ARCH_JINA_BERT_V2 },
    .{ "jina-bert-v3", .LLM_ARCH_JINA_BERT_V3 },
    .{ "bloom", .LLM_ARCH_BLOOM },
    .{ "stablelm", .LLM_ARCH_STABLELM },
    .{ "qwen", .LLM_ARCH_QWEN },
    .{ "qwen2", .LLM_ARCH_QWEN2 },
    .{ "qwen2moe", .LLM_ARCH_QWEN2MOE },
    .{ "qwen2vl", .LLM_ARCH_QWEN2VL },
    .{ "qwen3", .LLM_ARCH_QWEN3 },
    .{ "qwen3moe", .LLM_ARCH_QWEN3MOE },
    .{ "qwen3next", .LLM_ARCH_QWEN3NEXT },
    .{ "qwen3vl", .LLM_ARCH_QWEN3VL },
    .{ "qwen3vlmoe", .LLM_ARCH_QWEN3VLMOE },
    .{ "phi2", .LLM_ARCH_PHI2 },
    .{ "phi3", .LLM_ARCH_PHI3 },
    .{ "phimoe", .LLM_ARCH_PHIMOE },
    .{ "plamo", .LLM_ARCH_PLAMO },
    .{ "plamo2", .LLM_ARCH_PLAMO2 },
    .{ "codeshell", .LLM_ARCH_CODESHELL },
    .{ "orion", .LLM_ARCH_ORION },
    .{ "internlm2", .LLM_ARCH_INTERNLM2 },
    .{ "minicpm", .LLM_ARCH_MINICPM },
    .{ "minicpm3", .LLM_ARCH_MINICPM3 },
    .{ "gemma", .LLM_ARCH_GEMMA },
    .{ "gemma2", .LLM_ARCH_GEMMA2 },
    .{ "gemma3", .LLM_ARCH_GEMMA3 },
    .{ "gemma3n", .LLM_ARCH_GEMMA3N },
    .{ "gemma-embedding", .LLM_ARCH_GEMMA_EMBEDDING },
    .{ "starcoder2", .LLM_ARCH_STARCODER2 },
    .{ "mamba", .LLM_ARCH_MAMBA },
    .{ "mamba2", .LLM_ARCH_MAMBA2 },
    .{ "jamba", .LLM_ARCH_JAMBA },
    .{ "falcon-h1", .LLM_ARCH_FALCON_H1 },
    .{ "xverse", .LLM_ARCH_XVERSE },
    .{ "command-r", .LLM_ARCH_COMMAND_R },
    .{ "cohere2", .LLM_ARCH_COHERE2 },
    .{ "dbrx", .LLM_ARCH_DBRX },
    .{ "olmo", .LLM_ARCH_OLMO },
    .{ "olmo2", .LLM_ARCH_OLMO2 },
    .{ "olmoe", .LLM_ARCH_OLMOE },
    .{ "openelm", .LLM_ARCH_OPENELM },
    .{ "arctic", .LLM_ARCH_ARCTIC },
    .{ "deepseek", .LLM_ARCH_DEEPSEEK },
    .{ "deepseek2", .LLM_ARCH_DEEPSEEK2 },
    .{ "chatglm", .LLM_ARCH_CHATGLM },
    .{ "glm4", .LLM_ARCH_GLM4 },
    .{ "glm4moe", .LLM_ARCH_GLM4_MOE },
    .{ "bitnet", .LLM_ARCH_BITNET },
    .{ "t5", .LLM_ARCH_T5 },
    .{ "t5encoder", .LLM_ARCH_T5ENCODER },
    .{ "jais", .LLM_ARCH_JAIS },
    .{ "nemotron", .LLM_ARCH_NEMOTRON },
    .{ "nemotron_h", .LLM_ARCH_NEMOTRON_H },
    .{ "exaone", .LLM_ARCH_EXAONE },
    .{ "exaone4", .LLM_ARCH_EXAONE4 },
    .{ "rwkv6", .LLM_ARCH_RWKV6 },
    .{ "rwkv6qwen2", .LLM_ARCH_RWKV6QWEN2 },
    .{ "rwkv7", .LLM_ARCH_RWKV7 },
    .{ "arwkv7", .LLM_ARCH_ARWKV7 },
    .{ "granite", .LLM_ARCH_GRANITE },
    .{ "granitemoe", .LLM_ARCH_GRANITE_MOE },
    .{ "granitehybrid", .LLM_ARCH_GRANITE_HYBRID },
    .{ "chameleon", .LLM_ARCH_CHAMELEON },
    .{ "wavtokenizer-dec", .LLM_ARCH_WAVTOKENIZER_DEC },
    .{ "plm", .LLM_ARCH_PLM },
    .{ "bailingmoe", .LLM_ARCH_BAILINGMOE },
    .{ "bailingmoe2", .LLM_ARCH_BAILINGMOE2 },
    .{ "dots1", .LLM_ARCH_DOTS1 },
    .{ "arcee", .LLM_ARCH_ARCEE },
    .{ "afmoe", .LLM_ARCH_AFMOE },
    .{ "ernie4_5", .LLM_ARCH_ERNIE4_5 },
    .{ "ernie4_5-moe", .LLM_ARCH_ERNIE4_5_MOE },
    .{ "hunyuan-moe", .LLM_ARCH_HUNYUAN_MOE },
    .{ "hunyuan-dense", .LLM_ARCH_HUNYUAN_DENSE },
    .{ "smollm3", .LLM_ARCH_SMOLLM3 },
    .{ "gpt-oss", .LLM_ARCH_OPENAI_MOE },
    .{ "lfm2", .LLM_ARCH_LFM2 },
    .{ "lfm2moe", .LLM_ARCH_LFM2MOE },
    .{ "dream", .LLM_ARCH_DREAM },
    .{ "smallthinker", .LLM_ARCH_SMALLTHINKER },
    .{ "llada", .LLM_ARCH_LLADA },
    .{ "llada-moe", .LLM_ARCH_LLADA_MOE },
    .{ "seed_oss", .LLM_ARCH_SEED_OSS },
    .{ "grovemoe", .LLM_ARCH_GROVEMOE },
    .{ "apertus", .LLM_ARCH_APERTUS },
    .{ "minimax-m2", .LLM_ARCH_MINIMAX_M2 },
    .{ "cogvlm", .LLM_ARCH_COGVLM },
    .{ "rnd1", .LLM_ARCH_RND1 },
    .{ "pangu-embedded", .LLM_ARCH_PANGU_EMBED },
    .{ "mistral3", .LLM_ARCH_MISTRAL3 },
    .{ "(unknown)", .LLM_ARCH_UNKNOWN },
});

pub const Error = error{
    MissingRequiredTensor,
    InvalidTensorDataSize,
};

// Ported from vendor/llama.cpp/src/llama-arch.cpp: Qwen3/Qwen3Next tensor naming
// (LLM_ARCH_QWEN3, LLM_ARCH_QWEN3NEXT)
// and vendor/llama.cpp/src/llama-arch.h: `LLM_TN` naming rules.
//
// Refactor: expose a minimal Zig-side loader that maps GGUF tensor names
// directly into `llama_model_repr` fields used by the existing Zig graph builders.
// Reason: unblock a llama.cpp-like workflow without linking vendor code.
pub const LoadedGgufModel = struct {
    allocator: std.mem.Allocator,
    gguf_ctx: gguf.Context,
    tensor_ctx: *ggml.ggml_context,

    // Model representation + owned layer storage.
    model: llama.llama_model_repr,
    layers: []llama.llama_layer_struct,

    pub fn deinit(self: *LoadedGgufModel) void {
        // Deinit containers inside the model first.
        self.model.tensors_by_name.deinit(self.allocator);
        self.model.devices.deinit(self.allocator);
        self.model.gguf_kv.deinit();

        self.allocator.free(self.layers);
        ggml.ggml_free(self.tensor_ctx);
        self.gguf_ctx.deinit();
    }

    pub fn getModelPtr(self: *LoadedGgufModel) llama.llama_model {
        return &self.model;
    }
};

pub fn load(allocator: std.mem.Allocator, path: []const u8) !LoadedGgufModel {
    var gctx = try gguf.Context.open(allocator, path);
    errdefer gctx.deinit();

    _ = try gctx.validateAndComputeDataSize();

    const arch_str = gctx.kvGetString("general.architecture") catch "<unknown>";
    const arch: llama.llm_arch = archFromString(arch_str);

    var n_layer_u32: u32 = 0;
    // Prefer `<arch>.block_count`, then fall back to the generic `llama.block_count`.
    var n_layer_key_buf: [128]u8 = undefined;
    if (std.fmt.bufPrint(&n_layer_key_buf, "{s}.block_count", .{arch_str})) |n_layer_key| {
        n_layer_u32 = gctx.kvGetU32(n_layer_key) catch 0;
    } else |_| {
        n_layer_u32 = 0;
    }
    if (n_layer_u32 == 0) {
        n_layer_u32 = gctx.kvGetU32("llama.block_count") catch 0;
    }
    const n_layer: usize = @intCast(n_layer_u32);

    const tensor_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    errdefer ggml.ggml_free(tensor_ctx);

    const layers = try allocator.alloc(llama.llama_layer_struct, n_layer);
    errdefer allocator.free(layers);

    // NOTE: Zig 0.16 disallows zeroing non-nullable pointers; `llama_model_repr`
    // contains std containers, so we must initialize it field-by-field.
    for (layers) |*layer| layer.* = std.mem.zeroes(llama.llama_layer_struct);

    var model: llama.llama_model_repr = .{
        .type = 0,
        .arch = arch,
        .name = gctx.kvGetString("general.name") catch null,

        .tok_embd = null,
        .type_embd = null,
        .pos_embd = null,
        .tok_norm = null,
        .tok_norm_b = null,

        .output_norm = null,
        .output_norm_b = null,
        .output = null,
        .output_b = null,
        .output_norm_enc = null,

        .cls = null,
        .cls_b = null,
        .cls_out = null,
        .cls_out_b = null,

        .conv1d = null,
        .conv1d_b = null,

        .tok_embd_per_layer = null,
        .altup_proj = null,
        .altup_unembd_proj = null,
        .per_layer_model_proj = null,
        .per_layer_proj_norm = null,

        .layers = layers,

        .dense_2_out_layers = null,
        .dense_3_out_layers = null,

        .params = .{
            .devices = null,
            .tensor_buft_overrides = null,
            .n_gpu_layers = 0,
            .split_mode = .LLAMA_SPLIT_MODE_NONE,
            .main_gpu = 0,
            .tensor_split = null,
            .progress_callback = null,
            .progress_callback_user_data = null,
            .kv_overrides = null,
            .vocab_only = false,
            .use_mmap = false,
            .use_mlock = false,
            .check_tensors = false,
            .use_extra_bufts = false,
            .no_host = false,
        },

        .gguf_kv = std.StringHashMap([]const u8).init(allocator),
        .devices = std.ArrayList(ggml.ggml_backend_dev_t).empty,
        .tensors_by_name = std.ArrayList(llama.llama_tensor_by_name).empty,
        .classifier_labels = null,
        .vocab = null,
        .t_load_us = 0,
        .t_start_us = 0,
    };

    // Load all tensors, regardless of architecture.
    try loadAllTensors(allocator, tensor_ctx, &gctx, &model);

    // Best-effort mapping for builders that use structured fields.
    // NOTE: These are not required for load() to succeed.
    model.tok_embd = findLoadedTensor(&model, "token_embd.weight");
    model.output_norm = findLoadedTensor(&model, "output_norm.weight");
    model.output = findLoadedTensor(&model, "output.weight");

    if (model.layers) |layer_slice| {
        // Per-layer mapping for transformer decoders following llama.cpp's
        // common `blk.{i}.*` naming convention.
        //
        // Note: Not every architecture uses every field (some use packed
        // `attn_qkv`, others split `attn_q/attn_k/attn_v`), so most mappings are
        // best-effort and remain optional.
        for (layer_slice, 0..) |*layer, i| {
            var name_buf: [96]u8 = undefined;

            layer.attn_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_norm.weight", .{i});
            layer.attn_norm_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_norm.bias", .{i});

            // Attention weights: either split (q/k/v) or packed (qkv).
            layer.wqkv = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_qkv.weight", .{i});
            layer.bqkv = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_qkv.bias", .{i});

            layer.wq = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_q.weight", .{i});
            layer.bq = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_q.bias", .{i});
            layer.wk = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_k.weight", .{i});
            layer.bk = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_k.bias", .{i});
            layer.wv = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_v.weight", .{i});
            layer.bv = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_v.bias", .{i});
            layer.attn_q_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_q_norm.weight", .{i});
            layer.attn_q_norm_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_q_norm.bias", .{i});
            layer.attn_k_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_k_norm.weight", .{i});
            layer.attn_k_norm_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_k_norm.bias", .{i});
            layer.wo = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_output.weight", .{i});
            layer.bo = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_output.bias", .{i});

            layer.ffn_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_norm.weight", .{i});
            layer.ffn_norm_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_norm.bias", .{i});

            if (arch == .LLM_ARCH_QWEN3NEXT) {
                // Ported from vendor/llama.cpp/src/llama-arch.cpp: LLM_ARCH_QWEN3NEXT tensor naming.
                layer.attn_post_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.post_attention_norm.weight", .{i});

                layer.ffn_gate_inp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_inp.weight", .{i});
                layer.ffn_gate_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_exps.weight", .{i});
                layer.ffn_up_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up_exps.weight", .{i});
                layer.ffn_down_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down_exps.weight", .{i});

                layer.ffn_gate_inp_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_inp_shexp.weight", .{i});
                layer.ffn_gate_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_shexp.weight", .{i});
                layer.ffn_up_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up_shexp.weight", .{i});
                layer.ffn_down_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down_shexp.weight", .{i});

                layer.ssm_in = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_in.weight", .{i});
                layer.ssm_beta_alpha = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_ba.weight", .{i});
                layer.ssm_dt = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_dt.weight", .{i});
                layer.ssm_a = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_a.weight", .{i});
                layer.ssm_conv1d = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_conv1d.weight", .{i});
                layer.ssm_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_norm.weight", .{i});
                layer.ssm_out = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_out.weight", .{i});
            }

            layer.ffn_gate = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate.weight", .{i});
            layer.ffn_gate_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate.bias", .{i});
            layer.ffn_up = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up.weight", .{i});
            layer.ffn_up_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up.bias", .{i});
            layer.ffn_down = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down.weight", .{i});
            layer.ffn_down_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down.bias", .{i});
        }
    }

    return LoadedGgufModel{
        .allocator = allocator,
        .gguf_ctx = gctx,
        .tensor_ctx = tensor_ctx,
        .model = model,
        .layers = layers,
    };
}

fn archFromString(arch: []const u8) llama.llm_arch {
    return ArchStringMap.get(arch) orelse .LLM_ARCH_UNKNOWN;
}

test "load: maps qwen packed WQKV tensors (blk.* naming)" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const path = "minimal-qwen.gguf";
    var f = try tmp.dir.createFile(std.testing.io, path, .{});
    defer f.close(std.testing.io);

    // Write a minimal GGUF v3 file with enough tensors to validate that
    // `load()` populates packed QKV fields (`wqkv`/`bqkv`) for Qwen-like models.
    //
    // Note: the loader doesn't validate shapes here; it only maps pointers.
    var bytes = std.ArrayList(u8).empty;
    defer bytes.deinit(allocator);

    // Local writer helpers (copied from gguf.zig tests).
    const Writer = struct {
        fn appendInt(comptime T: type, allocator_: std.mem.Allocator, list: *std.ArrayList(u8), v: T) !void {
            var buf: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &buf, v, .little);
            try list.appendSlice(allocator_, &buf);
        }

        fn appendString(allocator_: std.mem.Allocator, list: *std.ArrayList(u8), s: []const u8) !void {
            try appendInt(u64, allocator_, list, @intCast(s.len));
            try list.appendSlice(allocator_, s);
        }
    };

    const alignment: u32 = 32;

    // Header.
    try bytes.appendSlice(allocator, "GGUF");
    try Writer.appendInt(u32, allocator, &bytes, gguf.GGUF_VERSION);

    const n_tensors: i64 = 12;
    const n_kv: i64 = 3;
    try Writer.appendInt(i64, allocator, &bytes, n_tensors);
    try Writer.appendInt(i64, allocator, &bytes, n_kv);

    // KV: general.alignment
    try Writer.appendString(allocator, &bytes, "general.alignment");
    try Writer.appendInt(i32, allocator, &bytes, @intFromEnum(gguf.gguf_type.UINT32));
    try Writer.appendInt(u32, allocator, &bytes, alignment);

    // KV: general.architecture = "qwen"
    try Writer.appendString(allocator, &bytes, "general.architecture");
    try Writer.appendInt(i32, allocator, &bytes, @intFromEnum(gguf.gguf_type.STRING));
    try Writer.appendString(allocator, &bytes, "qwen");

    // KV: qwen.block_count = 1
    try Writer.appendString(allocator, &bytes, "qwen.block_count");
    try Writer.appendInt(i32, allocator, &bytes, @intFromEnum(gguf.gguf_type.UINT32));
    try Writer.appendInt(u32, allocator, &bytes, 1);

    // Tensor meta helpers.
    const ggml_mod = llama.ggml;
    const TensorSpec = struct {
        name: []const u8,
        n_dims: u32,
        dims: [4]i64,
    };

    const specs = [_]TensorSpec{
        .{ .name = "token_embd.weight", .n_dims = 2, .dims = .{ 8, 16, 1, 1 } },
        .{ .name = "output_norm.weight", .n_dims = 1, .dims = .{ 8, 1, 1, 1 } },
        .{ .name = "output.weight", .n_dims = 2, .dims = .{ 8, 16, 1, 1 } },
        .{ .name = "blk.0.attn_norm.weight", .n_dims = 1, .dims = .{ 8, 1, 1, 1 } },
        .{ .name = "blk.0.attn_qkv.weight", .n_dims = 2, .dims = .{ 8, 24, 1, 1 } },
        .{ .name = "blk.0.attn_qkv.bias", .n_dims = 1, .dims = .{ 24, 1, 1, 1 } },
        .{ .name = "blk.0.attn_output.weight", .n_dims = 2, .dims = .{ 8, 8, 1, 1 } },
        .{ .name = "blk.0.ffn_norm.weight", .n_dims = 1, .dims = .{ 8, 1, 1, 1 } },
        .{ .name = "blk.0.ffn_gate.weight", .n_dims = 2, .dims = .{ 8, 32, 1, 1 } },
        .{ .name = "blk.0.ffn_up.weight", .n_dims = 2, .dims = .{ 8, 32, 1, 1 } },
        .{ .name = "blk.0.ffn_down.weight", .n_dims = 2, .dims = .{ 32, 8, 1, 1 } },
        .{ .name = "blk.0.attn_output.bias", .n_dims = 1, .dims = .{ 8, 1, 1, 1 } },
    };

    // Write tensor directory, tracking offsets into the data blob.
    var cur_off: u64 = 0;
    for (specs) |spec| {
        try Writer.appendString(allocator, &bytes, spec.name);
        try Writer.appendInt(u32, allocator, &bytes, spec.n_dims);
        var d: u32 = 0;
        while (d < spec.n_dims) : (d += 1) {
            try Writer.appendInt(i64, allocator, &bytes, spec.dims[@intCast(d)]);
        }
        try Writer.appendInt(i32, allocator, &bytes, @intFromEnum(ggml_mod.ggml_type.F32));
        try Writer.appendInt(u64, allocator, &bytes, cur_off);

        // Advance offset by tensor bytes (F32).
        var n_elem: u64 = 1;
        var dd: u32 = 0;
        while (dd < spec.n_dims) : (dd += 1) {
            n_elem *= @intCast(spec.dims[@intCast(dd)]);
        }
        cur_off += n_elem * 4;
    }

    // Pad header to alignment.
    while ((bytes.items.len % alignment) != 0) try bytes.append(allocator, 0);

    // Data blob: fill with deterministic bytes.
    try bytes.appendNTimes(allocator, 0xCD, @intCast(cur_off));
    try f.writeStreamingAll(std.testing.io, bytes.items);

    const full_path = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", tmp.sub_path[0..], path });
    defer allocator.free(full_path);

    var loaded = try load(allocator, full_path);
    defer loaded.deinit();

    try std.testing.expect(loaded.model.arch == .LLM_ARCH_QWEN);
    try std.testing.expect(loaded.model.layers != null);
    try std.testing.expect(loaded.model.layers.?.len == 1);
    const layer0 = &loaded.model.layers.?[0];
    try std.testing.expect(layer0.wqkv != null);
    try std.testing.expect(layer0.bqkv != null);
}

test "vendor arch strings are recognized" {
    const allocator = std.testing.allocator;
    const path = "vendor/llama.cpp/src/llama-arch.cpp";

    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, allocator, @enumFromInt(32 * 1024 * 1024));
    defer allocator.free(text);

    const marker = "static const std::map<llm_arch, const char *> LLM_ARCH_NAMES";
    const marker_pos = std.mem.indexOf(u8, text, marker) orelse return error.TestUnexpectedResult;

    const open_pos = std.mem.indexOfPos(u8, text, marker_pos, "{") orelse return error.TestUnexpectedResult;

    var depth: usize = 0;
    var i: usize = open_pos;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '{') depth += 1 else if (c == '}') {
            depth -= 1;
            if (depth == 0) break;
        }
    }
    if (depth != 0) return error.TestUnexpectedResult;

    const block = text[open_pos .. i + 1];

    var found_any = false;
    var p: usize = 0;
    while (p < block.len) {
        const q0 = std.mem.indexOfPos(u8, block, p, "\"") orelse break;
        const q1 = std.mem.indexOfPos(u8, block, q0 + 1, "\"") orelse return error.TestUnexpectedResult;
        const name = block[q0 + 1 .. q1];
        p = q1 + 1;

        found_any = true;

        const got = archFromString(name);
        if (std.mem.eql(u8, name, "(unknown)")) {
            try std.testing.expect(got == .LLM_ARCH_UNKNOWN);
        } else {
            try std.testing.expect(got != .LLM_ARCH_UNKNOWN);
        }
    }

    try std.testing.expect(found_any);
}

fn loadAllTensors(
    allocator: std.mem.Allocator,
    ctx: *ggml.ggml_context,
    gctx: *const gguf.Context,
    model: *llama.llama_model_repr,
) !void {
    const n_i64 = gctx.getNTensors();
    if (n_i64 <= 0) return;
    const n: usize = @intCast(n_i64);
    try model.tensors_by_name.ensureTotalCapacity(allocator, n);

    var i: usize = 0;
    while (i < n) : (i += 1) {
        const info = gctx.getTensor(i);
        const t = try mapTensorByIndex(ctx, gctx, i, info.name);
        try model.tensors_by_name.append(allocator, .{ .name = info.name, .tensor = t });
    }
}

fn findLoadedTensor(model: *const llama.llama_model_repr, name: []const u8) ?*ggml.ggml_tensor {
    for (model.tensors_by_name.items) |it| {
        if (std.mem.eql(u8, it.name, name)) return it.tensor;
    }
    return null;
}

fn findLoadedTensorFmt(model: *const llama.llama_model_repr, buf: []u8, comptime fmt: []const u8, args: anytype) ?*ggml.ggml_tensor {
    const name = std.fmt.bufPrint(buf, fmt, args) catch return null;
    return findLoadedTensor(model, name);
}

fn mapTensor(ctx: *ggml.ggml_context, gctx: *const gguf.Context, name: []const u8) !*ggml.ggml_tensor {
    const idx = gctx.findTensor(name) orelse return Error.MissingRequiredTensor;
    return mapTensorByIndex(ctx, gctx, idx, name);
}

fn mapTensorByIndex(ctx: *ggml.ggml_context, gctx: *const gguf.Context, idx: usize, name: []const u8) !*ggml.ggml_tensor {
    const info = gctx.getTensor(idx);
    const data = try gctx.tensorData(idx);
    const expected = try gctx.tensorNBytes(idx);
    if (data.len != expected) return Error.InvalidTensorDataSize;

    const t = try ctx.new_tensor_4d(info.type_, info.dims[0], info.dims[1], info.dims[2], info.dims[3]);
    setTensorName(t, name);
    t.*.data = @as(*anyopaque, @ptrCast(@constCast(data.ptr)));

    // Sanity-check ggml's computed tensor byte size matches GGUF sizing.
    if (t.nbytes() != expected) return Error.InvalidTensorDataSize;

    return t;
}

fn mapTensorFmt(ctx: *ggml.ggml_context, gctx: *const gguf.Context, buf: []u8, comptime fmt: []const u8, args: anytype) !*ggml.ggml_tensor {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return mapTensor(ctx, gctx, name);
}

fn mapTensorOptFmt(ctx: *ggml.ggml_context, gctx: *const gguf.Context, buf: []u8, comptime fmt: []const u8, args: anytype) ?*ggml.ggml_tensor {
    const name = std.fmt.bufPrint(buf, fmt, args) catch return null;
    const idx = gctx.findTensor(name) orelse return null;
    return mapTensorByIndex(ctx, gctx, idx, name) catch null;
}

fn setTensorName(t: *ggml.ggml_tensor, name: []const u8) void {
    @memset(&t.*.name, 0);
    const max = t.*.name.len;
    const n = @min(name.len, max - 1);
    @memcpy(t.*.name[0..n], name[0..n]);
    t.*.name[n] = 0;
}
