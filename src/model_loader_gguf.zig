const std = @import("std");
const gguf = @import("gguf.zig");
const llama = @import("llama.zig");

const ggml = llama.ggml;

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
    .{ "qwen4exp", .LLM_ARCH_QWEN4EXP },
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
    InvalidQwen4TensorShape,
    DuplicateGgufShard,
};

// Refactor: expose a minimal Zig-side loader that maps GGUF tensor names
// directly into `llama_model_repr` fields used by the existing Zig graph builders.
// Reason: unblock a llama.cpp-like workflow without linking vendor code.
pub const LoadedGgufModel = struct {
    allocator: std.mem.Allocator,
    gguf_ctx: gguf.Context,
    // Extra GGUF shard mappings backing tensors merged into `model`.
    gguf_extra_contexts: []gguf.Context = &.{},
    tensor_ctx: *ggml.ggml_context,

    // Model representation + owned layer storage.
    model: llama.llama_model_repr,
    layers: []llama.llama_layer_struct,
    hparams: llama.llama_hparams,

    pub fn deinit(self: *LoadedGgufModel) void {
        // Deinit containers inside the model first.
        self.model.tensors_by_name.deinit(self.allocator);
        self.model.devices.deinit(self.allocator);
        self.model.gguf_kv.deinit();

        self.allocator.free(self.layers);
        ggml.ggml_free(self.tensor_ctx);
        for (self.gguf_extra_contexts) |*ctx| ctx.deinit();
        if (self.gguf_extra_contexts.len != 0) self.allocator.free(self.gguf_extra_contexts);
        self.gguf_ctx.deinit();
    }

    pub fn getModelPtr(self: *LoadedGgufModel) llama.llama_model {
        return &self.model;
    }
};

pub fn load(allocator: std.mem.Allocator, path: []const u8) !LoadedGgufModel {
    return loadWithShards(allocator, path, &.{});
}

/// Tensor headers from every shard share one GGML context, while each mmap is
/// retained in `LoadedGgufModel` until its tensors are no longer in use.
pub fn loadWithShards(allocator: std.mem.Allocator, path: []const u8, shard_paths: []const []const u8) !LoadedGgufModel {
    var gctx = try gguf.Context.open(allocator, path);
    errdefer gctx.deinit();

    _ = try gctx.validateAndComputeDataSize();

    var extra_contexts: std.ArrayList(gguf.Context) = .empty;
    errdefer {
        for (extra_contexts.items) |*ctx| ctx.deinit();
        extra_contexts.deinit(allocator);
    }
    for (shard_paths, 0..) |shard_path, shard_i| {
        if (std.mem.eql(u8, path, shard_path)) return Error.DuplicateGgufShard;
        for (shard_paths[0..shard_i]) |previous_path| {
            if (std.mem.eql(u8, previous_path, shard_path)) return Error.DuplicateGgufShard;
        }
        {
            var shard = try gguf.Context.open(allocator, shard_path);
            errdefer shard.deinit();
            _ = try shard.validateAndComputeDataSize();
            try extra_contexts.append(allocator, shard);
        }
    }

    const arch_str = gctx.kvGetString("general.architecture") catch |err| blk: {
        if (err != error.KeyNotFound) std.log.warn("failed reading 'general.architecture': {}", .{err});
        break :blk "<unknown>";
    };
    const arch: llama.llm_arch = archFromString(arch_str);

    var n_layer_u32: u32 = 0;
    // Prefer `<arch>.block_count`, then fall back to the generic `llama.block_count`.
    var n_layer_key_buf: [128]u8 = undefined;
    if (std.fmt.bufPrint(&n_layer_key_buf, "{s}.block_count", .{arch_str})) |n_layer_key| {
        n_layer_u32 = gctx.kvGetU32(n_layer_key) catch |err| blk: {
            if (err != error.KeyNotFound) std.log.warn("failed reading '{s}': {}", .{ n_layer_key, err });
            break :blk 0;
        };
    } else |err| {
        std.log.warn("block_count metadata key truncated for arch '{s}': {}", .{ arch_str, err });
        n_layer_u32 = 0;
    }
    if (n_layer_u32 == 0) {
        n_layer_u32 = gctx.kvGetU32("llama.block_count") catch |err| blk: {
            if (err != error.KeyNotFound) std.log.warn("failed reading 'llama.block_count': {}", .{err});
            break :blk 0;
        };
    }
    var hparams = std.mem.zeroes(llama.llama_hparams);
    if (arch == .LLM_ARCH_QWEN4EXP) {
        try loadQwen4Hparams(&gctx, arch_str, n_layer_u32, &hparams);
        n_layer_u32 = hparams.qwen4exp.n_layer_all;
    } else {
        hparams.n_layer = n_layer_u32;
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
        .name = gctx.kvGetString("general.name") catch |err| blk: {
            if (err != error.KeyNotFound) std.log.warn("failed reading 'general.name': {}", .{err});
            break :blk null;
        },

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

        .qwen4exp = .{
            .hc_head_norm = null,
            .hc_head_down = null,
            .hc_head_up = null,
            .per_layer_tok_embd_scale = null,
        },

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
    for (extra_contexts.items) |*shard| try loadAllTensors(allocator, tensor_ctx, shard, &model);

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

            if (arch == .LLM_ARCH_QWEN4EXP) {
                const n_embd: i64 = @intCast(hparams.n_embd);
                const hc: i64 = @intCast(hparams.qwen4exp.dsv4_hc_mult);
                const hc_dim = std.math.mul(i64, n_embd, hc) catch return Error.InvalidQwen4TensorShape;

                layer.qwen4exp.hc_attn_norm = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_attn_norm.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.qwen4exp.hc_attn_down = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_attn_down.weight", .{i});
                layer.qwen4exp.hc_attn_up = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_attn_up.weight", .{i});
                layer.qwen4exp.hc_attn_inject = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_attn_inject.weight", .{i});
                layer.qwen4exp.hc_attn_down_inject = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_attn_down_inject.weight", .{i});
                layer.qwen4exp.hc_ffn_norm = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_ffn_norm.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.qwen4exp.hc_ffn_down = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_ffn_down.weight", .{i});
                layer.qwen4exp.hc_ffn_up = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_ffn_up.weight", .{i});
                layer.qwen4exp.hc_ffn_inject = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_ffn_inject.weight", .{i});
                layer.qwen4exp.hc_ffn_down_inject = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.hc_ffn_down_inject.weight", .{i});

                layer.qwen4exp.wqkv_z = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_qkv_gate.weight", .{i});
                layer.qwen4exp.wqkv_gate = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.attn_gate.weight", .{i});
                layer.qwen4exp.ssm_beta_alpha_cat = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_beta_alpha.weight", .{i});
                layer.qwen4exp.ssm_beta = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_beta.weight", .{i});
                layer.qwen4exp.ssm_alpha = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_alpha.weight", .{i});
                layer.ssm_conv1d = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_conv1d.weight", .{i});
                layer.ssm_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_norm.weight", .{i});
                layer.ssm_out = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_out.weight", .{i});
                layer.ssm_dt = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_dt.bias", .{i});
                layer.ssm_a = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ssm_a", .{i});

                layer.ffn_gate_inp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_inp.weight", .{i});
                layer.ffn_gate_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_exps.weight", .{i});
                layer.ffn_up_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up_exps.weight", .{i});
                layer.ffn_down_exps = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down_exps.weight", .{i});
                layer.ffn_gate_inp_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_inp_shexp.weight", .{i});
                layer.ffn_gate_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate_shexp.weight", .{i});
                layer.ffn_up_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up_shexp.weight", .{i});
                layer.ffn_down_shexp = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down_shexp.weight", .{i});

                layer.qwen4exp.index_q_proj = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.indexer.q_proj.weight", .{i});
                layer.qwen4exp.index_k_proj = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.indexer.k_proj.weight", .{i});
                layer.qwen4exp.index_q_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.indexer.q_norm.weight", .{i});
                layer.qwen4exp.index_k_norm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.indexer.k_norm.weight", .{i});

                layer.qwen4exp.ple_key = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_key.weight", .{i});
                layer.qwen4exp.ple_value = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_value.weight", .{i});
                layer.qwen4exp.ple_norm_key = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_norm_key.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.qwen4exp.ple_norm_query = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_norm_query.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.qwen4exp.ple_norm_conv = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_norm_conv.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.qwen4exp.ple_conv1d = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ple_conv1d.weight", .{i}),
                    .{ @intCast(hparams.qwen4exp.ple_conv_kernel), 1, hc_dim, 1 },
                );

                layer.nextn.eh_proj = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.eh_proj.weight", .{i});
                layer.nextn.enorm = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.enorm.weight", .{i});
                layer.nextn.hnorm = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.hnorm.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.nextn.hc_head_norm = try reshapeLoadedTensor(
                    findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.hc_head_norm.weight", .{i}),
                    .{ n_embd, hc, 1, 1 },
                );
                layer.nextn.hc_head_down = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.hc_head_down.weight", .{i});
                layer.nextn.hc_head_up = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.nextn.hc_head_up.weight", .{i});
            }

            layer.ffn_gate = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate.weight", .{i});
            layer.ffn_gate_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_gate.bias", .{i});
            layer.ffn_up = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up.weight", .{i});
            layer.ffn_up_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_up.bias", .{i});
            layer.ffn_down = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down.weight", .{i});
            layer.ffn_down_b = findLoadedTensorFmt(&model, &name_buf, "blk.{d}.ffn_down.bias", .{i});
        }
    }

    if (arch == .LLM_ARCH_QWEN4EXP) {
        model.qwen4exp.hc_head_norm = try reshapeLoadedTensor(
            findLoadedTensor(&model, "output_hc_norm.weight"),
            .{ @intCast(hparams.n_embd), @intCast(hparams.qwen4exp.dsv4_hc_mult), 1, 1 },
        );
        model.qwen4exp.hc_head_down = findLoadedTensor(&model, "output_hc_down.weight");
        model.qwen4exp.hc_head_up = findLoadedTensor(&model, "output_hc_up.weight");
        model.tok_embd_per_layer = findLoadedTensor(&model, "per_layer_token_embd.weight");
        model.qwen4exp.per_layer_tok_embd_scale = findLoadedTensor(&model, "per_layer_token_embd.scale");
        try validateQwen4PleTensors(
            &hparams,
            model.tok_embd_per_layer,
            model.qwen4exp.per_layer_tok_embd_scale,
        );
        if (model.output == null) model.output = model.tok_embd;
    }

    return LoadedGgufModel{
        .allocator = allocator,
        .gguf_ctx = gctx,
        .gguf_extra_contexts = try extra_contexts.toOwnedSlice(allocator),
        .tensor_ctx = tensor_ctx,
        .model = model,
        .layers = layers,
        .hparams = hparams,
    };
}

// Metadata is copied into fixed-size POD arrays; no returned slice points into
// the GGUF mapping, so `LoadedGgufModel.hparams` remains self-contained.
fn loadQwen4Hparams(
    ctx: *const gguf.Context,
    arch: []const u8,
    n_layer_all: u32,
    hparams: *llama.llama_hparams,
) !void {
    if (n_layer_all == 0 or n_layer_all > llama.LLAMA_MAX_LAYERS) return error.InvalidQwen4Metadata;
    const qp = &hparams.qwen4exp;
    qp.n_layer_all = n_layer_all;

    hparams.n_embd = try metadataU32(ctx, arch, "embedding_length");
    if (hparams.n_embd == 0) return error.InvalidQwen4Metadata;
    hparams.n_ctx_train = (try metadataU32Optional(ctx, arch, "context_length")) orelse 0;
    hparams.n_layer = n_layer_all;
    hparams.nextn_predict_layers = (try metadataU32Optional(ctx, arch, "nextn_predict_layers")) orelse 0;
    if (hparams.nextn_predict_layers > n_layer_all) return error.InvalidQwen4Metadata;
    hparams.n_layer -= hparams.nextn_predict_layers;

    const n_head = try metadataU32(ctx, arch, "attention.head_count");
    const n_head_kv = try metadataU32(ctx, arch, "attention.head_count_kv");
    const n_embd_head_default = if (n_head == 0) 0 else hparams.n_embd / n_head;
    if (n_head == 0 or n_head_kv == 0) return error.InvalidQwen4Metadata;
    const n_embd_head_k = (try metadataU32Optional(ctx, arch, "attention.key_length")) orelse n_embd_head_default;
    const n_embd_head_v = (try metadataU32Optional(ctx, arch, "attention.value_length")) orelse n_embd_head_default;
    if (n_embd_head_k == 0 or n_embd_head_v == 0 or n_embd_head_k != n_embd_head_v) return error.InvalidQwen4Metadata;
    const n_rot = (try metadataU32Optional(ctx, arch, "rope.dimension_count")) orelse n_embd_head_k;
    hparams.n_embd_head_k = n_embd_head_k;
    hparams.n_embd_head_v = n_embd_head_v;
    hparams.n_rot = n_rot;
    hparams.n_expert = try metadataU32(ctx, arch, "expert_count");
    hparams.n_expert_used = try metadataU32(ctx, arch, "expert_used_count");
    hparams.n_ff_shexp = (try metadataU32Optional(ctx, arch, "expert_shared_feed_forward_length")) orelse 0;
    hparams.f_norm_rms_eps = try metadataF32(ctx, arch, "attention.layer_norm_rms_epsilon");
    hparams.expert_weights_scale = (try metadataF32Optional(ctx, arch, "expert_weights_scale")) orelse 1.0;

    // Generic feed-forward metadata is optional and remains zero when a model
    // only defines expert and shared-expert widths, as Qwen4Exp checkpoints do.
    try readU32OrArray(ctx, arch, "feed_forward_length", hparams.n_ff_arr[0..n_layer_all], false);
    try readU32OrArray(ctx, arch, "expert_feed_forward_length", qp.n_ff_exp_arr[0..n_layer_all], false);
    try readU32OrArray(ctx, arch, "attention.compress_ratios", qp.dsv4_compress_ratios[0..n_layer_all], false);

    hparams.ssm_d_conv = try metadataU32(ctx, arch, "ssm.conv_kernel");
    hparams.ssm_d_inner = try metadataU32(ctx, arch, "ssm.inner_size");
    hparams.ssm_d_state = try metadataU32(ctx, arch, "ssm.state_size");
    hparams.ssm_dt_rank = try metadataU32(ctx, arch, "ssm.time_step_rank");
    hparams.ssm_n_group = try metadataU32(ctx, arch, "ssm.group_count");
    if (hparams.ssm_d_conv == 0 or hparams.ssm_d_inner == 0 or hparams.ssm_d_state == 0 or hparams.ssm_dt_rank == 0 or hparams.ssm_n_group == 0) return error.InvalidQwen4Metadata;

    qp.dsv4_hc_mult = try metadataU32(ctx, arch, "hyper_connection.count");
    qp.hc_low_rank = try metadataU32(ctx, arch, "hyper_connection.low_rank");
    if (qp.dsv4_hc_mult <= 1 or qp.hc_low_rank == 0) return error.InvalidQwen4Metadata;
    const n_embd_out = std.math.mul(u32, hparams.n_embd, qp.dsv4_hc_mult) catch return error.InvalidQwen4Metadata;
    qp.n_embd_out_impl = n_embd_out;

    qp.indexer_n_head = try metadataU32(ctx, arch, "attention.indexer.head_count");
    qp.indexer_head_size = try metadataU32(ctx, arch, "attention.indexer.key_length");
    qp.indexer_top_k = try metadataU32(ctx, arch, "attention.indexer.top_k");
    if (qp.indexer_n_head == 0 or qp.indexer_head_size == 0 or qp.indexer_top_k == 0) return error.InvalidQwen4Metadata;

    qp.indexer_kpool = 0;
    for (qp.dsv4_compress_ratios[0..n_layer_all]) |ratio| {
        if (ratio == 0) continue;
        if (qp.indexer_kpool != 0 and ratio != qp.indexer_kpool) return error.InvalidQwen4Metadata;
        qp.indexer_kpool = ratio;
    }
    if (qp.indexer_kpool == 1 or (qp.indexer_kpool > 0 and qp.indexer_top_k % qp.indexer_kpool != 0)) return error.InvalidQwen4Metadata;
    qp.indexer_kpool_row = 2;
    qp.indexer_kpool_by_order = true;
    qp.indexer_kpool_select_tail = true;

    var ple_layers_buf: [llama.LLAMA_MAX_LAYERS]u32 = undefined;
    const ple_layers = readU32ArrayInto(ctx, arch, "ple.layers", &ple_layers_buf) catch |err| blk: {
        if (err == error.KeyNotFound) break :blk null;
        return err;
    };
    if (ple_layers) |ple_layers_values| {
        if (ple_layers_values.len != 0) {
            if (ple_layers_values.len != 1 or ple_layers_values[0] >= n_layer_all) return error.InvalidQwen4Metadata;
            qp.is_ple_arr[ple_layers_values[0]] = true;
            qp.ple_ngram_size = try metadataU32(ctx, arch, "ple.ngram_size");
            qp.ple_heads_per_ngram = try metadataU32(ctx, arch, "ple.heads_per_ngram");
            qp.ple_conv_kernel = try metadataU32(ctx, arch, "ple.conv_kernel");
            qp.ple_eos_token_id = try metadataU32(ctx, arch, "ple.eos_token_id");
            qp.ple_image_token_id = (try metadataU32Optional(ctx, arch, "ple.image_token_id")) orelse 0;
            qp.n_embd_per_layer = try metadataU32(ctx, arch, "embedding_length_per_layer_input");
            if (qp.ple_ngram_size < 2 or qp.ple_ngram_size > 8 or qp.ple_conv_kernel == 0 or qp.n_embd_per_layer == 0) return error.InvalidQwen4Metadata;
            qp.ple_n_heads = std.math.mul(u32, qp.ple_ngram_size - 1, qp.ple_heads_per_ngram) catch return error.InvalidQwen4Metadata;
            if (qp.ple_n_heads == 0 or qp.ple_n_heads > 64) return error.InvalidQwen4Metadata;
            qp.ple_head_dim = qp.n_embd_per_layer;
            const ple_input_dim = std.math.mul(u32, qp.ple_head_dim, qp.ple_n_heads) catch return error.InvalidQwen4Metadata;
            if (ple_input_dim != hparams.n_embd) return error.InvalidQwen4Metadata;
            try readU64AtLeast(ctx, arch, "ple.layer_multipliers", qp.ple_layer_multipliers[0..qp.ple_ngram_size]);
            try readU64Ranges(ctx, arch, "ple.head_offsets", qp.ple_head_offsets[0..qp.ple_n_heads], null);
            try readU64Ranges(ctx, arch, "ple.head_vocab_sizes", qp.ple_head_vocab_sizes[0..qp.ple_n_heads], qp.ple_head_offsets[0..qp.ple_n_heads]);
        }
    }

    var recurrent_key_buf: [160]u8 = undefined;
    const recurrent_key = try metadataKey(&recurrent_key_buf, arch, "attention.recurrent_layers");
    readBoolArray(ctx, recurrent_key, qp.is_recurrent_arr[0..n_layer_all]) catch |err| {
        if (err != error.KeyNotFound) return err;
        const interval = (try metadataU32Optional(ctx, arch, "full_attention_interval")) orelse 4;
        if (interval == 0) return error.InvalidQwen4Metadata;
        for (qp.is_recurrent_arr[0..n_layer_all], 0..) |*is_recurrent, i| {
            is_recurrent.* = i < hparams.n_layer and ((i + 1) % interval != 0);
        }
    };
    for (qp.is_ple_arr[0..n_layer_all], 0..) |is_ple, i| {
        if (is_ple and !qp.is_recurrent_arr[i]) return error.InvalidQwen4Metadata;
    }

    for (hparams.n_head_arr[0..n_layer_all]) |*v| v.* = n_head;
    for (hparams.n_head_kv_arr[0..n_layer_all]) |*v| v.* = n_head_kv;
    hparams.rope_sections = .{ 0, 0, 0, 0 };
    try readI32Exact(ctx, arch, "rope.dimension_sections", &hparams.rope_sections);
    hparams.rope_type = .LLAMA_ROPE_TYPE_IMROPE;
}

fn metadataKey(buf: []u8, arch: []const u8, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix });
}

fn metadataU32(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8) !u32 {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    return ctx.kvGetU32(key);
}

fn metadataU32Optional(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8) !?u32 {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    return ctx.kvGetU32(key) catch |err| {
        if (err == error.KeyNotFound) return null;
        return err;
    };
}

fn metadataF32(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8) !f32 {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    return ctx.kvGetF32(key);
}

fn metadataF32Optional(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8) !?f32 {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    return ctx.kvGetF32(key) catch |err| {
        if (err == error.KeyNotFound) return null;
        return err;
    };
}

fn readU32OrArray(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8, out: []u32, required: bool) !void {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    if (ctx.kvGetU32(key)) |value| {
        @memset(out, value);
        return;
    } else |err| switch (err) {
        error.KeyNotFound, gguf.Error.InvalidType => {},
        else => return err,
    }
    if (readU32ArrayIntoKey(ctx, key, out)) |_| return else |err| {
        if (!required and err == error.KeyNotFound) return;
        return err;
    }
}

fn readU32ArrayInto(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8, out: []u32) !?[]const u32 {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    return readU32ArrayIntoKey(ctx, key, out);
}

fn readU32ArrayIntoKey(ctx: *const gguf.Context, key: []const u8, out: []u32) !?[]const u32 {
    const info = try ctx.kvGetArrayInfo(key);
    if ((info.elem != .UINT32 and info.elem != .INT32) or info.raw.len != info.len * 4 or info.len > out.len) return error.InvalidQwen4Metadata;
    for (0..@intCast(info.len)) |i| {
        const raw = info.raw[i * 4 ..][0..4];
        if (info.elem == .INT32) {
            const value = std.mem.readInt(i32, raw, .little);
            if (value < 0) return error.InvalidQwen4Metadata;
            out[i] = @intCast(value);
        } else {
            out[i] = std.mem.readInt(u32, raw, .little);
        }
    }
    return out[0..@intCast(info.len)];
}

fn readU64AtLeast(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8, out: []u64) !void {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    const info = try ctx.kvGetArrayInfo(key);
    if (info.elem != .UINT64 or info.raw.len != info.len * 8 or info.len < out.len) return error.InvalidQwen4Metadata;
    for (out, 0..) |*dst, i| dst.* = std.mem.readInt(u64, info.raw[i * 8 ..][0..8], .little);
}

fn readI32Exact(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8, out: []i32) !void {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    const info = try ctx.kvGetArrayInfo(key);
    if (info.raw.len != info.len * 4 or info.len < out.len) return error.InvalidQwen4Metadata;
    if (info.elem == .INT32) {
        for (out, 0..) |*dst, i| dst.* = std.mem.readInt(i32, info.raw[i * 4 ..][0..4], .little);
        return;
    }
    if (info.elem == .UINT32) {
        for (out, 0..) |*dst, i| {
            const value = std.mem.readInt(u32, info.raw[i * 4 ..][0..4], .little);
            if (value > std.math.maxInt(i32)) return error.InvalidQwen4Metadata;
            dst.* = @intCast(value);
        }
        return;
    }
    return error.InvalidQwen4Metadata;
}

fn readBoolArray(ctx: *const gguf.Context, key: []const u8, out: []bool) !void {
    const info = try ctx.kvGetArrayInfo(key);
    if (info.len < out.len) return error.InvalidQwen4Metadata;
    if (info.elem == .BOOL and info.raw.len == info.len) {
        for (out, 0..) |*dst, i| dst.* = info.raw[i] != 0;
        return;
    }
    if (info.elem == .UINT32 and info.raw.len == info.len * 4) {
        for (out, 0..) |*dst, i| dst.* = std.mem.readInt(u32, info.raw[i * 4 ..][0..4], .little) != 0;
        return;
    }
    return error.InvalidQwen4Metadata;
}

fn readU64Ranges(ctx: *const gguf.Context, arch: []const u8, suffix: []const u8, out: []u32, offsets: ?[]const u32) !void {
    var key_buf: [160]u8 = undefined;
    const key = try metadataKey(&key_buf, arch, suffix);
    const info = try ctx.kvGetArrayInfo(key);
    if (info.elem != .UINT64 or info.raw.len != info.len * 8 or info.len < out.len) return error.InvalidQwen4Metadata;
    for (out, 0..) |*dst, i| {
        const value = std.mem.readInt(u64, info.raw[i * 8 ..][0..8], .little);
        if (value > std.math.maxInt(i32)) return error.InvalidQwen4Metadata;
        dst.* = @intCast(value);
        if (offsets) |base| {
            if (value == 0 or @as(u64, base[i]) + value > std.math.maxInt(i32)) return error.InvalidQwen4Metadata;
        }
    }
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
    try Writer.appendInt(i32, allocator, &bytes, @backingInt(gguf.gguf_type.UINT32));
    try Writer.appendInt(u32, allocator, &bytes, alignment);

    // KV: general.architecture = "qwen"
    try Writer.appendString(allocator, &bytes, "general.architecture");
    try Writer.appendInt(i32, allocator, &bytes, @backingInt(gguf.gguf_type.STRING));
    try Writer.appendString(allocator, &bytes, "qwen");

    // KV: qwen.block_count = 1
    try Writer.appendString(allocator, &bytes, "qwen.block_count");
    try Writer.appendInt(i32, allocator, &bytes, @backingInt(gguf.gguf_type.UINT32));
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
        try Writer.appendInt(i32, allocator, &bytes, @backingInt(ggml_mod.ggml_type.F32));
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

    // The extra shard contributes a split attention tensor to the same model.
    const shard_path = "minimal-qwen-00002.gguf";
    var shard_file = try tmp.dir.createFile(std.testing.io, shard_path, .{});
    defer shard_file.close(std.testing.io);
    var shard_bytes = std.ArrayList(u8).empty;
    defer shard_bytes.deinit(allocator);
    try shard_bytes.appendSlice(allocator, "GGUF");
    try Writer.appendInt(u32, allocator, &shard_bytes, gguf.GGUF_VERSION);
    try Writer.appendInt(i64, allocator, &shard_bytes, 1);
    try Writer.appendInt(i64, allocator, &shard_bytes, 0);
    try Writer.appendString(allocator, &shard_bytes, "blk.0.attn_k.weight");
    try Writer.appendInt(u32, allocator, &shard_bytes, 2);
    try Writer.appendInt(i64, allocator, &shard_bytes, 8);
    try Writer.appendInt(i64, allocator, &shard_bytes, 8);
    try Writer.appendInt(i32, allocator, &shard_bytes, @backingInt(ggml_mod.ggml_type.F32));
    try Writer.appendInt(u64, allocator, &shard_bytes, 0);
    while ((shard_bytes.items.len % alignment) != 0) try shard_bytes.append(allocator, 0);
    try shard_bytes.appendNTimes(allocator, 0xAB, 8 * 8 * 4);
    try shard_file.writeStreamingAll(std.testing.io, shard_bytes.items);

    const full_path = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", tmp.sub_path[0..], path });
    defer allocator.free(full_path);
    const full_shard_path = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", tmp.sub_path[0..], shard_path });
    defer allocator.free(full_shard_path);

    var loaded = try loadWithShards(allocator, full_path, &.{full_shard_path});
    defer loaded.deinit();

    try std.testing.expect(loaded.model.arch == .LLM_ARCH_QWEN);
    try std.testing.expect(loaded.model.layers != null);
    try std.testing.expect(loaded.model.layers.?.len == 1);
    const layer0 = &loaded.model.layers.?[0];
    try std.testing.expect(layer0.wqkv != null);
    try std.testing.expect(layer0.bqkv != null);
    try std.testing.expect(layer0.wk != null);
    try std.testing.expectEqual(@as(usize, 1), loaded.gguf_extra_contexts.len);
}

test "vendor arch strings are recognized" {
    const allocator = std.testing.allocator;
    const path = "vendor/llama.cpp/src/llama-arch.cpp";

    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, allocator, @fromBackingInt(@intCast(32 * 1024 * 1024)));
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

test "qwen4exp architecture and metadata are recognized" {
    const allocator = std.testing.allocator;
    var bytes = std.ArrayList(u8).empty;
    defer bytes.deinit(allocator);
    try bytes.ensureTotalCapacity(allocator, 512);
    var kv = std.ArrayList(gguf.Kv).empty;
    defer kv.deinit(allocator);

    const Writer = struct {
        fn raw(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, type_: gguf.gguf_type, elem: ?gguf.gguf_type, n: u64, payload: []const u8) !void {
            const start = bytes_.items.len;
            try bytes_.appendSlice(allocator_, payload);
            try kv_.append(allocator_, .{
                .key = key,
                .type_ = type_,
                .arr_type = elem,
                .arr_len = n,
                .raw = bytes_.items[start..],
            });
        }

        fn putU32(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, value: u32) !void {
            var payload: [4]u8 = undefined;
            std.mem.writeInt(u32, &payload, value, .little);
            try raw(allocator_, bytes_, kv_, key, .UINT32, null, 0, &payload);
        }

        fn putF32(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, value: f32) !void {
            var payload: [4]u8 = undefined;
            std.mem.writeInt(u32, &payload, @bitCast(value), .little);
            try raw(allocator_, bytes_, kv_, key, .FLOAT32, null, 0, &payload);
        }

        fn u32Array(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, values: []const u32) !void {
            const start = bytes_.items.len;
            for (values) |value| {
                var payload: [4]u8 = undefined;
                std.mem.writeInt(u32, &payload, value, .little);
                try bytes_.appendSlice(allocator_, &payload);
            }
            try kv_.append(allocator_, .{ .key = key, .type_ = .ARRAY, .arr_type = .UINT32, .arr_len = values.len, .raw = bytes_.items[start..] });
        }

        fn i32Array(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, values: []const i32) !void {
            const start = bytes_.items.len;
            for (values) |value| {
                var payload: [4]u8 = undefined;
                std.mem.writeInt(i32, &payload, value, .little);
                try bytes_.appendSlice(allocator_, &payload);
            }
            try kv_.append(allocator_, .{ .key = key, .type_ = .ARRAY, .arr_type = .INT32, .arr_len = values.len, .raw = bytes_.items[start..] });
        }

        fn u64Array(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, values: []const u64) !void {
            const start = bytes_.items.len;
            for (values) |value| {
                var payload: [8]u8 = undefined;
                std.mem.writeInt(u64, &payload, value, .little);
                try bytes_.appendSlice(allocator_, &payload);
            }
            try kv_.append(allocator_, .{ .key = key, .type_ = .ARRAY, .arr_type = .UINT64, .arr_len = values.len, .raw = bytes_.items[start..] });
        }

        fn boolArray(allocator_: std.mem.Allocator, bytes_: *std.ArrayList(u8), kv_: *std.ArrayList(gguf.Kv), key: []const u8, values: []const bool) !void {
            const start = bytes_.items.len;
            for (values) |value| try bytes_.append(allocator_, @intFromBool(value));
            try kv_.append(allocator_, .{ .key = key, .type_ = .ARRAY, .arr_type = .BOOL, .arr_len = values.len, .raw = bytes_.items[start..] });
        }
    };

    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.embedding_length", 8);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.context_length", 128);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.nextn_predict_layers", 1);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.head_count", 3);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.head_count_kv", 1);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.key_length", 4);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.value_length", 4);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.expert_count", 4);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.expert_used_count", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.expert_shared_feed_forward_length", 8);
    try Writer.putF32(allocator, &bytes, &kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-5);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ssm.conv_kernel", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ssm.inner_size", 4);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ssm.state_size", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ssm.time_step_rank", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ssm.group_count", 1);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.hyper_connection.count", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.hyper_connection.low_rank", 1);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.indexer.head_count", 1);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.indexer.key_length", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.attention.indexer.top_k", 4);
    try Writer.u32Array(allocator, &bytes, &kv, "qwen4exp.expert_feed_forward_length", &.{ 8, 8 });
    try Writer.i32Array(allocator, &bytes, &kv, "qwen4exp.attention.compress_ratios", &.{ 2, 0 });
    try Writer.i32Array(allocator, &bytes, &kv, "qwen4exp.rope.dimension_sections", &.{ 2, 2, 2, 2 });
    try Writer.boolArray(allocator, &bytes, &kv, "qwen4exp.attention.recurrent_layers", &.{ true, false });
    try Writer.i32Array(allocator, &bytes, &kv, "qwen4exp.ple.layers", &.{0});
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ple.ngram_size", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ple.heads_per_ngram", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ple.conv_kernel", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.ple.eos_token_id", 2);
    try Writer.putU32(allocator, &bytes, &kv, "qwen4exp.embedding_length_per_layer_input", 4);
    try Writer.u64Array(allocator, &bytes, &kv, "qwen4exp.ple.layer_multipliers", &.{ 0x1_0000_0001, 0x1_0000_0003 });
    try Writer.u64Array(allocator, &bytes, &kv, "qwen4exp.ple.head_offsets", &.{ 0, 8 });
    try Writer.u64Array(allocator, &bytes, &kv, "qwen4exp.ple.head_vocab_sizes", &.{ 8, 8 });
    var ctx = gguf.Context{
        .allocator = allocator,
        .file = undefined,
        .map = undefined,
        .version = gguf.GGUF_VERSION,
        .n_tensors = 0,
        .n_kv = @intCast(kv.items.len),
        .kv = kv.items,
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 32,
    };

    try std.testing.expectEqual(llama.llm_arch.LLM_ARCH_QWEN4EXP, archFromString("qwen4exp"));
    var hparams = std.mem.zeroes(llama.llama_hparams);
    try loadQwen4Hparams(&ctx, "qwen4exp", 2, &hparams);
    try std.testing.expectEqual(@as(u32, 1), hparams.n_layer);
    try std.testing.expectEqual(@as(u32, 1), hparams.nextn_predict_layers);
    try std.testing.expectEqual(@as(u32, 0), hparams.n_ff_arr[0]);
    try std.testing.expectEqual(@as(u32, 4), hparams.n_embd_head_k);
    try std.testing.expectEqual(@as(u32, 4), hparams.n_embd_head_v);
    try std.testing.expectEqual(@as(u32, 2), hparams.qwen4exp.dsv4_hc_mult);
    try std.testing.expectEqual(@as(u32, 2), hparams.qwen4exp.indexer_kpool);
    try std.testing.expect(hparams.qwen4exp.isPle(0));
    try std.testing.expectEqual(@as(u32, 2), hparams.qwen4exp.ple_n_heads);
    try std.testing.expectEqual(@as(u64, 0x1_0000_0001), hparams.qwen4exp.ple_layer_multipliers[0]);
    try std.testing.expect(hparams.qwen4exp.isRecurrent(0));
    try std.testing.expect(!hparams.qwen4exp.isRecurrent(1));
}

test "qwen4 PLE tensor shapes cover every metadata row range" {
    const allocator = std.testing.allocator;
    const tensor_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(tensor_ctx);

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.qwen4exp.ple_n_heads = 2;
    hparams.qwen4exp.ple_head_dim = 4;
    hparams.qwen4exp.ple_head_offsets[0] = 0;
    hparams.qwen4exp.ple_head_vocab_sizes[0] = 8;
    hparams.qwen4exp.ple_head_offsets[1] = 8;
    hparams.qwen4exp.ple_head_vocab_sizes[1] = 8;

    const valid_table = ggml.ggml_new_tensor_2d(tensor_ctx, .F32, 4, 16);
    const scale = ggml.ggml_new_tensor_1d(tensor_ctx, .F32, 1);
    try validateQwen4PleTensors(&hparams, valid_table, scale);
    try std.testing.expectError(Error.MissingRequiredTensor, validateQwen4PleTensors(&hparams, null, scale));

    const short_table = ggml.ggml_new_tensor_2d(tensor_ctx, .F32, 4, 15);
    try std.testing.expectError(Error.InvalidQwen4TensorShape, validateQwen4PleTensors(&hparams, short_table, scale));

    const wrong_width = ggml.ggml_new_tensor_2d(tensor_ctx, .F32, 8, 16);
    try std.testing.expectError(Error.InvalidQwen4TensorShape, validateQwen4PleTensors(&hparams, wrong_width, scale));

    const wrong_scale = ggml.ggml_new_tensor_1d(tensor_ctx, .F16, 1);
    try std.testing.expectError(Error.InvalidQwen4TensorShape, validateQwen4PleTensors(&hparams, valid_table, wrong_scale));
}

test "qwen4 allow-reshape tensors match grouped graph dimensions without moving data" {
    const allocator = std.testing.allocator;
    const tensor_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 4096, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(tensor_ctx);

    var data: [16 * @sizeOf(f32)]u8 = @splat(0);
    const flat = try tensor_ctx.new_tensor_1d(.F32, 16);
    flat.*.data = @ptrCast(&data);
    const original_data = flat.*.data;
    const norm = (try reshapeLoadedTensor(flat, .{ 8, 2, 1, 1 })) orelse return error.InvalidQwen4TensorShape;
    try std.testing.expectEqualSlices(i64, &.{ 8, 2, 1, 1 }, &norm.*.dims);
    try std.testing.expectEqual(original_data, norm.*.data);
    try std.testing.expectEqual(@as(usize, 16 * @sizeOf(f32)), norm.nbytes());

    const activation = try tensor_ctx.new_tensor_3d(.F32, 8, 2, 3);
    try std.testing.expect(activation.can_repeat(norm));
    const normalized = ggml.ggml_mul(tensor_ctx, activation, norm);
    try std.testing.expectEqualSlices(i64, &.{ 8, 2, 3, 1 }, &normalized.*.dims);

    const wrong_size = try tensor_ctx.new_tensor_1d(.F32, 15);
    try std.testing.expectError(Error.InvalidQwen4TensorShape, reshapeLoadedTensor(wrong_size, .{ 8, 2, 1, 1 }));
}

test "qwen4 unsigned metadata rejects negative signed array elements" {
    const allocator = std.testing.allocator;
    var raw: [4]u8 = undefined;
    std.mem.writeInt(i32, &raw, -1, .little);
    var kv = [_]gguf.Kv{.{
        .key = "qwen4exp.attention.compress_ratios",
        .type_ = .ARRAY,
        .arr_type = .INT32,
        .arr_len = 1,
        .raw = &raw,
    }};
    const ctx = gguf.Context{
        .allocator = allocator,
        .file = undefined,
        .map = undefined,
        .version = gguf.GGUF_VERSION,
        .n_tensors = 0,
        .n_kv = 1,
        .kv = kv[0..],
        .tensors = &.{},
        .data_offset = 0,
        .alignment = 32,
    };
    var out: [1]u32 = undefined;
    try std.testing.expectError(error.InvalidQwen4Metadata, readU32ArrayIntoKey(&ctx, "qwen4exp.attention.compress_ratios", &out));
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
        if (findLoadedTensor(model, info.name) != null) {
            std.log.warn("duplicate tensor '{s}' across GGUF shards; keeping earlier mapping", .{info.name});
        }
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

fn validateQwen4PleTensors(
    hparams: *const llama.llama_hparams,
    table: ?*ggml.ggml_tensor,
    scale: ?*ggml.ggml_tensor,
) Error!void {
    const qp = hparams.qwen4exp;
    if (qp.ple_n_heads != 0) {
        const ple_table = table orelse return Error.MissingRequiredTensor;
        var required_rows: u64 = 0;
        for (0..qp.ple_n_heads) |head| {
            const end = std.math.add(
                u64,
                qp.ple_head_offsets[head],
                qp.ple_head_vocab_sizes[head],
            ) catch return Error.InvalidQwen4TensorShape;
            required_rows = @max(required_rows, end);
        }
        if (ple_table.*.dims[0] != qp.ple_head_dim or
            ple_table.*.dims[1] < 0 or @as(u64, @intCast(ple_table.*.dims[1])) < required_rows or
            ple_table.*.dims[2] != 1 or ple_table.*.dims[3] != 1)
        {
            return Error.InvalidQwen4TensorShape;
        }
    }

    if (scale) |scale_tensor| {
        if (scale_tensor.*.type_ != .F32 or scale_tensor.*.dims[0] != 1 or
            scale_tensor.*.dims[1] != 1 or scale_tensor.*.dims[2] != 1 or
            scale_tensor.*.dims[3] != 1)
        {
            return Error.InvalidQwen4TensorShape;
        }
    }
}

fn findLoadedTensorFmt(model: *const llama.llama_model_repr, buf: []u8, comptime fmt: []const u8, args: anytype) ?*ggml.ggml_tensor {
    const name = std.fmt.bufPrint(buf, fmt, args) catch |err| {
        std.log.warn("tensor name format '{s}' exceeded buffer ({} bytes): {}", .{ fmt, buf.len, err });
        return null;
    };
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

// Refactor: mirrors vendor/llama.cpp/src/llama-model-loader.cpp `create_tensor` with `TENSOR_ALLOW_RESHAPE`.
// Reason: GGUF may store these Qwen4 tensors flattened, while graph broadcasts/matmuls use canonical dimensions.
// Diff: update only the Zig tensor metadata after validating element and byte counts; the GGUF mapping still owns data.
fn reshapeLoadedTensor(tensor_opt: ?*ggml.ggml_tensor, dims: [4]i64) Error!?*ggml.ggml_tensor {
    const tensor = tensor_opt orelse return null;
    var elements: i64 = 1;
    for (dims) |dim| {
        if (dim <= 0) return Error.InvalidQwen4TensorShape;
        elements = std.math.mul(i64, elements, dim) catch return Error.InvalidQwen4TensorShape;
    }
    if (tensor.nelements() != elements) return Error.InvalidQwen4TensorShape;

    const block_size = tensor.*.type_.blck_size();
    if (block_size <= 0 or @rem(dims[0], block_size) != 0) return Error.InvalidQwen4TensorShape;
    const type_size = tensor.*.type_.type_size();
    const row_bytes = tensor.*.type_.row_size(dims[0]);
    if (type_size == 0 or row_bytes == 0) return Error.InvalidQwen4TensorShape;

    var expected_nbytes = row_bytes;
    for (dims[1..]) |dim| {
        expected_nbytes = std.math.mul(usize, expected_nbytes, @intCast(dim)) catch return Error.InvalidQwen4TensorShape;
    }
    if (tensor.nbytes() != expected_nbytes) return Error.InvalidQwen4TensorShape;

    var strides = [_]usize{ type_size, row_bytes, 0, 0 };
    strides[2] = std.math.mul(usize, strides[1], @intCast(dims[1])) catch return Error.InvalidQwen4TensorShape;
    strides[3] = std.math.mul(usize, strides[2], @intCast(dims[2])) catch return Error.InvalidQwen4TensorShape;
    tensor.*.dims = dims;
    tensor.*.strides = strides;
    return tensor;
}

fn mapTensorFmt(ctx: *ggml.ggml_context, gctx: *const gguf.Context, buf: []u8, comptime fmt: []const u8, args: anytype) !*ggml.ggml_tensor {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return mapTensor(ctx, gctx, name);
}

fn mapTensorOptFmt(ctx: *ggml.ggml_context, gctx: *const gguf.Context, buf: []u8, comptime fmt: []const u8, args: anytype) ?*ggml.ggml_tensor {
    const name = std.fmt.bufPrint(buf, fmt, args) catch |err| {
        std.log.warn("tensor name format '{s}' exceeded buffer ({} bytes): {}", .{ fmt, buf.len, err });
        return null;
    };
    const idx = gctx.findTensor(name) orelse return null;
    return mapTensorByIndex(ctx, gctx, idx, name) catch |err| {
        std.log.warn("failed to map optional tensor '{s}': {}", .{ name, err });
        return null;
    };
}

fn setTensorName(t: *ggml.ggml_tensor, name: []const u8) void {
    @memset(&t.*.name, 0);
    const max = t.*.name.len;
    const n = @min(name.len, max - 1);
    @memcpy(t.*.name[0..n], name[0..n]);
    t.*.name[n] = 0;
}
