// Ported llama/llm-related declarations extracted from `src/common.zig`.
// This module contains POD-compatible types, enums, and adapters that are
// specific to the llama model package. Keep this module focused on model
// types so `src/common.zig` can remain a small umbrella for shared bits.

pub const ggml = @import("ggml");
const std = @import("std");

// Re-export cache modules used by hybrid/recurrent builders.
pub const recurrent_cache = @import("recurrent_cache.zig");

const vk_buffer_context = @import("ggml").backends.vulkan.buffer_context;

// Import and re-export graph types for model builders
pub const graph = @import("graph.zig");
pub const llm_graph_context = graph.llm_graph_context;
pub const llm_graph_params = graph.llm_graph_params;
pub const llm_graph_result = graph.llm_graph_result;
pub const llm_graph_cb = graph.llm_graph_cb;
pub const llm_graph_input_rs = graph.llm_graph_input_rs;
pub const llm_graph_input_attn_kv = graph.llm_graph_input_attn_kv;
pub const llm_graph_context_init = graph.llm_graph_context_init;

// === llama/llm-related opaque types & enums ===
// Typed opaque handles mapped from vendor C headers.
pub const llama_model_struct = extern struct {};
pub const llama_ubatch_struct = extern struct {};

// Ported POD-compatible layer structs from vendor/llama.cpp/src/llama-model.h
pub const llama_layer_posnet_struct = struct {
    norm1: ?*ggml.ggml_tensor,
    norm1_b: ?*ggml.ggml_tensor,

    conv1: ?*ggml.ggml_tensor,
    conv1_b: ?*ggml.ggml_tensor,

    norm2: ?*ggml.ggml_tensor,
    norm2_b: ?*ggml.ggml_tensor,

    conv2: ?*ggml.ggml_tensor,
    conv2_b: ?*ggml.ggml_tensor,

    // attention
    attn_norm: ?*ggml.ggml_tensor,
    attn_norm_b: ?*ggml.ggml_tensor,

    attn_q: ?*ggml.ggml_tensor,
    attn_q_b: ?*ggml.ggml_tensor,

    attn_k: ?*ggml.ggml_tensor,
    attn_k_b: ?*ggml.ggml_tensor,

    attn_v: ?*ggml.ggml_tensor,
    attn_v_b: ?*ggml.ggml_tensor,

    attn_o: ?*ggml.ggml_tensor,
    attn_o_b: ?*ggml.ggml_tensor,

    // normalize
    norm: ?*ggml.ggml_tensor,
    norm_b: ?*ggml.ggml_tensor,
};

pub const llama_layer_convnext_struct = struct {
    dw: ?*ggml.ggml_tensor,
    dw_b: ?*ggml.ggml_tensor,

    norm: ?*ggml.ggml_tensor,
    norm_b: ?*ggml.ggml_tensor,

    pw1: ?*ggml.ggml_tensor,
    pw1_b: ?*ggml.ggml_tensor,

    pw2: ?*ggml.ggml_tensor,
    pw2_b: ?*ggml.ggml_tensor,

    gamma: ?*ggml.ggml_tensor,
};

pub const llama_layer_shortconv_struct = struct {
    in_proj: ?*ggml.ggml_tensor,
    conv: ?*ggml.ggml_tensor,
    out_proj: ?*ggml.ggml_tensor,
};

pub const llama_layer_nextn_struct = struct {
    eh_proj: ?*ggml.ggml_tensor,
    embed_tokens: ?*ggml.ggml_tensor,
    enorm: ?*ggml.ggml_tensor,
    hnorm: ?*ggml.ggml_tensor,
    shared_head_head: ?*ggml.ggml_tensor,
    shared_head_norm: ?*ggml.ggml_tensor,
    hc_head_norm: ?*ggml.ggml_tensor,
    hc_head_down: ?*ggml.ggml_tensor,
    hc_head_up: ?*ggml.ggml_tensor,
};

// These remain optional pointers because dense, recurrent, PLE, and MTP layers
// use different subsets. All tensors are owned by the model's GGML context.
pub const llama_layer_qwen4exp_struct = struct {
    hc_attn_norm: ?*ggml.ggml_tensor,
    hc_attn_down: ?*ggml.ggml_tensor,
    hc_attn_up: ?*ggml.ggml_tensor,
    hc_attn_inject: ?*ggml.ggml_tensor,
    hc_attn_down_inject: ?*ggml.ggml_tensor,
    hc_ffn_norm: ?*ggml.ggml_tensor,
    hc_ffn_down: ?*ggml.ggml_tensor,
    hc_ffn_up: ?*ggml.ggml_tensor,
    hc_ffn_inject: ?*ggml.ggml_tensor,
    hc_ffn_down_inject: ?*ggml.ggml_tensor,
    wqkv_z: ?*ggml.ggml_tensor,
    wqkv_gate: ?*ggml.ggml_tensor,
    ssm_beta_alpha_cat: ?*ggml.ggml_tensor,
    ssm_beta: ?*ggml.ggml_tensor,
    ssm_alpha: ?*ggml.ggml_tensor,
    index_q_proj: ?*ggml.ggml_tensor,
    index_k_proj: ?*ggml.ggml_tensor,
    index_q_norm: ?*ggml.ggml_tensor,
    index_k_norm: ?*ggml.ggml_tensor,
    ple_key: ?*ggml.ggml_tensor,
    ple_value: ?*ggml.ggml_tensor,
    ple_norm_key: ?*ggml.ggml_tensor,
    ple_norm_query: ?*ggml.ggml_tensor,
    ple_norm_conv: ?*ggml.ggml_tensor,
    ple_conv1d: ?*ggml.ggml_tensor,
};

// Pointer lifetime is the owning `LoadedGgufModel` / GGML context lifetime.
pub const llama_model_qwen4exp_struct = struct {
    hc_head_norm: ?*ggml.ggml_tensor,
    hc_head_down: ?*ggml.ggml_tensor,
    hc_head_up: ?*ggml.ggml_tensor,
    per_layer_tok_embd_scale: ?*ggml.ggml_tensor,
};

pub const llama_layer_struct = struct {
    // normalization
    attn_norm: ?*ggml.ggml_tensor,
    attn_norm_b: ?*ggml.ggml_tensor,
    attn_norm_2: ?*ggml.ggml_tensor,
    attn_norm_2_b: ?*ggml.ggml_tensor,
    attn_q_norm: ?*ggml.ggml_tensor,
    attn_q_norm_b: ?*ggml.ggml_tensor,
    attn_k_norm: ?*ggml.ggml_tensor,
    attn_k_norm_b: ?*ggml.ggml_tensor,
    attn_out_norm: ?*ggml.ggml_tensor,
    attn_out_norm_b: ?*ggml.ggml_tensor,
    attn_q_a_norm: ?*ggml.ggml_tensor,
    attn_kv_a_norm: ?*ggml.ggml_tensor,
    attn_sub_norm: ?*ggml.ggml_tensor,
    attn_post_norm: ?*ggml.ggml_tensor,
    ffn_sub_norm: ?*ggml.ggml_tensor,
    attn_norm_cross: ?*ggml.ggml_tensor,
    attn_norm_enc: ?*ggml.ggml_tensor,
    ssm_norm: ?*ggml.ggml_tensor,
    ssm_dt_norm: ?*ggml.ggml_tensor,
    ssm_b_norm: ?*ggml.ggml_tensor,
    ssm_c_norm: ?*ggml.ggml_tensor,

    // attention
    wq: ?*ggml.ggml_tensor,
    wk: ?*ggml.ggml_tensor,
    wv: ?*ggml.ggml_tensor,
    wo: ?*ggml.ggml_tensor,
    wqkv: ?*ggml.ggml_tensor,
    wq_a: ?*ggml.ggml_tensor,
    wq_b: ?*ggml.ggml_tensor,
    wkv_a_mqa: ?*ggml.ggml_tensor,
    wkv_b: ?*ggml.ggml_tensor,
    wk_b: ?*ggml.ggml_tensor,
    wv_b: ?*ggml.ggml_tensor,
    wq_cross: ?*ggml.ggml_tensor,
    wk_cross: ?*ggml.ggml_tensor,
    wv_cross: ?*ggml.ggml_tensor,
    wo_cross: ?*ggml.ggml_tensor,
    wq_enc: ?*ggml.ggml_tensor,
    wk_enc: ?*ggml.ggml_tensor,
    wv_enc: ?*ggml.ggml_tensor,
    wo_enc: ?*ggml.ggml_tensor,
    wqkv_gate: ?*ggml.ggml_tensor,

    // attention bias
    bq: ?*ggml.ggml_tensor,
    bk: ?*ggml.ggml_tensor,
    bv: ?*ggml.ggml_tensor,
    bo: ?*ggml.ggml_tensor,
    bqkv: ?*ggml.ggml_tensor,

    // relative position bias
    attn_rel_b: ?*ggml.ggml_tensor,
    attn_rel_b_enc: ?*ggml.ggml_tensor,
    attn_rel_b_cross: ?*ggml.ggml_tensor,

    // normalization
    ffn_norm: ?*ggml.ggml_tensor,
    ffn_norm_b: ?*ggml.ggml_tensor,
    ffn_post_norm: ?*ggml.ggml_tensor,
    layer_out_norm: ?*ggml.ggml_tensor,
    layer_out_norm_b: ?*ggml.ggml_tensor,
    ffn_norm_exps: ?*ggml.ggml_tensor,
    ffn_norm_enc: ?*ggml.ggml_tensor,

    // ff
    ffn_gate: ?*ggml.ggml_tensor,
    ffn_down: ?*ggml.ggml_tensor,
    ffn_up: ?*ggml.ggml_tensor,

    // ff MoE
    ffn_gate_inp: ?*ggml.ggml_tensor,
    ffn_gate_exps: ?*ggml.ggml_tensor,
    ffn_down_exps: ?*ggml.ggml_tensor,
    ffn_up_exps: ?*ggml.ggml_tensor,
    ffn_gate_inp_b: ?*ggml.ggml_tensor,
    ffn_gate_exps_b: ?*ggml.ggml_tensor,
    ffn_down_exps_b: ?*ggml.ggml_tensor,
    ffn_up_exps_b: ?*ggml.ggml_tensor,

    // ff shared expert (shexp)
    ffn_gate_inp_shexp: ?*ggml.ggml_tensor,
    ffn_gate_shexp: ?*ggml.ggml_tensor,
    ffn_down_shexp: ?*ggml.ggml_tensor,
    ffn_up_shexp: ?*ggml.ggml_tensor,

    // ff adjugate experts (chexps)
    ffn_gate_chexps: ?*ggml.ggml_tensor,
    ffn_down_chexps: ?*ggml.ggml_tensor,
    ffn_up_chexps: ?*ggml.ggml_tensor,

    // ff bias
    ffn_gate_b: ?*ggml.ggml_tensor,
    ffn_down_b: ?*ggml.ggml_tensor,
    ffn_up_b: ?*ggml.ggml_tensor,
    ffn_act: ?*ggml.ggml_tensor,
    ffn_exp_probs_b: ?*ggml.ggml_tensor,

    // mamba proj
    ssm_in: ?*ggml.ggml_tensor,
    ssm_x: ?*ggml.ggml_tensor,
    ssm_dt: ?*ggml.ggml_tensor,
    ssm_out: ?*ggml.ggml_tensor,

    // mamba
    ssm_conv1d: ?*ggml.ggml_tensor,
    ssm_a: ?*ggml.ggml_tensor,
    ssm_d: ?*ggml.ggml_tensor,

    // mamba bias
    ssm_conv1d_b: ?*ggml.ggml_tensor,
    ssm_dt_b: ?*ggml.ggml_tensor,

    // qwen3next
    ssm_beta_alpha: ?*ggml.ggml_tensor,

    // rwkv
    time_mix_w1: ?*ggml.ggml_tensor,
    time_mix_w2: ?*ggml.ggml_tensor,
    time_mix_lerp_x: ?*ggml.ggml_tensor,
    time_mix_lerp_w: ?*ggml.ggml_tensor,
    time_mix_lerp_k: ?*ggml.ggml_tensor,
    time_mix_lerp_v: ?*ggml.ggml_tensor,
    time_mix_lerp_r: ?*ggml.ggml_tensor,
    time_mix_lerp_g: ?*ggml.ggml_tensor,
    time_mix_lerp_fused: ?*ggml.ggml_tensor,

    time_mix_first: ?*ggml.ggml_tensor,
    time_mix_decay: ?*ggml.ggml_tensor,
    time_mix_decay_w1: ?*ggml.ggml_tensor,
    time_mix_decay_w2: ?*ggml.ggml_tensor,
    time_mix_key: ?*ggml.ggml_tensor,
    time_mix_key_b: ?*ggml.ggml_tensor,
    time_mix_value: ?*ggml.ggml_tensor,
    time_mix_value_b: ?*ggml.ggml_tensor,
    time_mix_receptance: ?*ggml.ggml_tensor,
    time_mix_receptance_b: ?*ggml.ggml_tensor,
    time_mix_gate: ?*ggml.ggml_tensor,

    // rwkv7
    time_mix_w0: ?*ggml.ggml_tensor,
    time_mix_a0: ?*ggml.ggml_tensor,
    time_mix_a1: ?*ggml.ggml_tensor,
    time_mix_a2: ?*ggml.ggml_tensor,
    time_mix_v0: ?*ggml.ggml_tensor,
    time_mix_v1: ?*ggml.ggml_tensor,
    time_mix_v2: ?*ggml.ggml_tensor,
    time_mix_g1: ?*ggml.ggml_tensor,
    time_mix_g2: ?*ggml.ggml_tensor,
    time_mix_k_k: ?*ggml.ggml_tensor,
    time_mix_k_a: ?*ggml.ggml_tensor,
    time_mix_r_k: ?*ggml.ggml_tensor,

    time_mix_ln: ?*ggml.ggml_tensor,
    time_mix_ln_b: ?*ggml.ggml_tensor,
    time_mix_output: ?*ggml.ggml_tensor,

    channel_mix_lerp_k: ?*ggml.ggml_tensor,
    channel_mix_lerp_r: ?*ggml.ggml_tensor,

    channel_mix_key: ?*ggml.ggml_tensor,
    channel_mix_receptance: ?*ggml.ggml_tensor,
    channel_mix_value: ?*ggml.ggml_tensor,

    // long rope factors
    rope_long: ?*ggml.ggml_tensor,
    rope_short: ?*ggml.ggml_tensor,
    rope_freqs: ?*ggml.ggml_tensor,

    // bitnet scale
    wq_scale: ?*ggml.ggml_tensor,
    wk_scale: ?*ggml.ggml_tensor,
    wv_scale: ?*ggml.ggml_tensor,
    wo_scale: ?*ggml.ggml_tensor,
    ffn_gate_scale: ?*ggml.ggml_tensor,
    ffn_up_scale: ?*ggml.ggml_tensor,
    ffn_down_scale: ?*ggml.ggml_tensor,

    // altup & laurel
    per_layer_inp_gate: ?*ggml.ggml_tensor,
    per_layer_proj: ?*ggml.ggml_tensor,
    per_layer_post_norm: ?*ggml.ggml_tensor,
    altup_correct_coef: ?*ggml.ggml_tensor,
    altup_correct_scale: ?*ggml.ggml_tensor,
    altup_predict_coef: ?*ggml.ggml_tensor,
    altup_router: ?*ggml.ggml_tensor,
    altup_router_norm: ?*ggml.ggml_tensor,
    laurel_l: ?*ggml.ggml_tensor,
    laurel_r: ?*ggml.ggml_tensor,
    laurel_post_norm: ?*ggml.ggml_tensor,

    // openai-moe
    attn_sinks: ?*ggml.ggml_tensor,

    // cogvlm
    visexp_attn_wqkv: ?*ggml.ggml_tensor,
    visexp_attn_wo: ?*ggml.ggml_tensor,
    visexp_ffn_gate: ?*ggml.ggml_tensor,
    visexp_ffn_down: ?*ggml.ggml_tensor,
    visexp_ffn_up: ?*ggml.ggml_tensor,

    // xIELU activation parameters for Apertus
    ffn_act_alpha_n: ?*ggml.ggml_tensor,
    ffn_act_alpha_p: ?*ggml.ggml_tensor,
    ffn_act_beta: ?*ggml.ggml_tensor,
    ffn_act_eps: ?*ggml.ggml_tensor,

    posnet: llama_layer_posnet_struct,

    convnext: llama_layer_convnext_struct,

    shortconv: llama_layer_shortconv_struct,

    nextn: llama_layer_nextn_struct,

    qwen4exp: llama_layer_qwen4exp_struct,
};

pub const llama_qwen4exp_hparams = struct {
    n_layer_all: u32 = 0,
    n_ff_exp_arr: [LLAMA_MAX_LAYERS]u32 = @splat(0),
    dsv4_hc_mult: u32 = 0,
    hc_low_rank: u32 = 0,
    n_embd_out_impl: u32 = 0,
    indexer_n_head: u32 = 0,
    indexer_head_size: u32 = 0,
    indexer_top_k: u32 = 0,
    indexer_kpool: u32 = 0,
    indexer_kpool_row: u32 = 0,
    indexer_kpool_by_order: bool = false,
    indexer_kpool_select_tail: bool = false,
    dsv4_compress_ratios: [LLAMA_MAX_LAYERS]u32 = @splat(0),
    is_recurrent_arr: [LLAMA_MAX_LAYERS]bool = @splat(false),
    is_ple_arr: [LLAMA_MAX_LAYERS]bool = @splat(false),
    ple_n_heads: u32 = 0,
    ple_ngram_size: u32 = 0,
    ple_heads_per_ngram: u32 = 0,
    ple_conv_kernel: u32 = 0,
    ple_eos_token_id: u32 = 0,
    ple_image_token_id: u32 = 0,
    ple_head_dim: u32 = 0,
    n_embd_per_layer: u32 = 0,
    // Hash multipliers are 64-bit; truncation changes PLE token-row selection.
    ple_layer_multipliers: [8]u64 = @splat(0),
    ple_head_offsets: [64]u32 = @splat(0),
    ple_head_vocab_sizes: [64]u32 = @splat(0),

    pub fn isRecurrent(self: *const llama_qwen4exp_hparams, il: u32) bool {
        std.debug.assert(il < self.n_layer_all);
        return self.is_recurrent_arr[il];
    }

    pub fn isPle(self: *const llama_qwen4exp_hparams, il: u32) bool {
        std.debug.assert(il < self.n_layer_all);
        return self.is_ple_arr[il];
    }
};

// Zig-side mirror of `struct llama_ubatch` from upstream C++.
// This is a convenience representation for Zig-only use and is NOT
// ABI-compatible with the C++ layout (which uses STL containers).
pub const llama_ubatch_repr = struct {
    pub const Ptr = ?*llama_ubatch_repr;

    b_equal_seqs: u32,
    n_tokens: u32,
    n_seq_tokens: u32,
    n_seqs: u32,
    n_seqs_unq: u32,
    n_pos: u32,

    // pointers to arrays (non-owning by default)
    token: ?*i32, // llama_token
    embd: ?*f32,
    pos: ?[*]i32, // llama_pos (array pointer)
    n_seq_id: ?*i32,
    seq_id: ?**i32, // pointer to array of pointers to llama_seq_id
    seq_id_unq: ?*i32,
    seq_idx: ?*i32,
    output: ?*i8,

    // opaque owner for owning-data case (upstream uses a shared_ptr to vector-backed data)
    data: ?*u8,
};

// Pointer alias for Zig-side ubatch mirror (non-FFI, internal use).
pub const llama_ubatch_repr_ptr = ?*llama_ubatch_repr;

// Public aliases for Zig-side use: prefer the POD mirrors instead of
// opaque extern pointers so Zig code can work with fields directly.
pub const llama_model = llama_model_repr.Ptr; // ?*llama_model_repr
pub const llama_ubatch = llama_ubatch_repr; // struct by-value (mirrors C++ copy semantics)
pub const llama_layer = ?*llama_layer_struct;

// Zig-side representation of `struct llama_model` from the upstream C++
// sources. IMPORTANT: this is NOT an `extern` struct and is NOT ABI-
// compatible with the C++ `struct llama_model` because that type embeds
// `std::string`, `std::vector` and other non-POD C++ types. Use this
// mirror inside Zig code for convenience (mirroring fields that are plain
// pointers or primitives) and do NOT pass it to C/C++ code that expects
// the real C++ layout. For FFI with vendor code keep using the opaque
// `llama_model` pointer above and add C accessor functions if you need
// to read specific fields from C++.
pub const llama_model_repr = struct {
    pub const Ptr = ?*llama_model_repr;

    // Basic identifiers
    // `type` mirrors the upstream model type enum; we store as `c_int`
    // here to avoid introducing a duplicate Zig enum for the upstream
    // `llm_type`.
    type: c_int,
    arch: llm_arch,

    // NOTE: upstream uses std::string for `name`; here we store a UTF-8
    // slice pointer for Zig-side use only.
    name: ?[]const u8,

    // Core ggml tensors used by many model builders. These map directly
    // to `ggml_tensor *` fields in the C++ struct and are safe to mirror
    // as optional pointers in Zig.
    tok_embd: ?*ggml.ggml_tensor,
    type_embd: ?*ggml.ggml_tensor,
    pos_embd: ?*ggml.ggml_tensor,
    tok_norm: ?*ggml.ggml_tensor,
    tok_norm_b: ?*ggml.ggml_tensor,

    output_norm: ?*ggml.ggml_tensor,
    output_norm_b: ?*ggml.ggml_tensor,
    output: ?*ggml.ggml_tensor,
    output_b: ?*ggml.ggml_tensor,
    output_norm_enc: ?*ggml.ggml_tensor,

    // classifier tensors
    cls: ?*ggml.ggml_tensor,
    cls_b: ?*ggml.ggml_tensor,
    cls_out: ?*ggml.ggml_tensor,
    cls_out_b: ?*ggml.ggml_tensor,

    conv1d: ?*ggml.ggml_tensor,
    conv1d_b: ?*ggml.ggml_tensor,

    // Per-layer projections / auxiliary tensors
    tok_embd_per_layer: ?*ggml.ggml_tensor,
    altup_proj: ?*ggml.ggml_tensor,
    altup_unembd_proj: ?*ggml.ggml_tensor,
    per_layer_model_proj: ?*ggml.ggml_tensor,
    per_layer_proj_norm: ?*ggml.ggml_tensor,

    qwen4exp: llama_model_qwen4exp_struct,

    // Layers: upstream uses std::vector<llama_layer>. For Zig usage we
    // expose a slice view that must be explicitly populated by copying
    // or constructing from C++ using accessor functions. This is NOT a
    // direct memory overlay of the C++ vector.
    layers: ?[]llama_layer_struct,

    // Dense linear projections for SentenceTransformers models
    dense_2_out_layers: ?*ggml.ggml_tensor,
    dense_3_out_layers: ?*ggml.ggml_tensor,

    // model construction params (mirror of vendor llama_model_params)
    params: llama_model_params,

    // gguf metadata: key -> value
    gguf_kv: std.StringHashMap([]const u8),

    // list of devices used in this model
    devices: std.ArrayList(ggml.ggml_backend_dev_t),

    // for quantize-stats only: pair<name, tensor*>
    tensors_by_name: std.ArrayList(llama_tensor_by_name),

    // classifier labels (if classifier model)
    classifier_labels: ?std.ArrayList([]const u8),

    // vocabulary (opaque pointer, upstream type contains methods)
    vocab: ?*llama_vocab_struct,

    // Timestamps and counters
    t_load_us: i64,
    t_start_us: i64,

    // Ownership/Lifetime: returned tensor pointer is non-owning and is valid as
    // long as the model's layer tensors remain alive.
    pub fn get_rope_factors(self: *const llama_model_repr, hparams: *const llama_hparams, cparams: *const llama_cparams, il: c_int) ?*ggml.ggml_tensor {
        const layer = if (self.layers) |layers| layers[@intCast(il)] else return null;

        // choose long/short freq factors based on the context size
        if (layer.rope_freqs) |rf| return rf;

        if (cparams.n_ctx_seq > hparams.n_ctx_orig_yarn) {
            return layer.rope_long;
        }

        return layer.rope_short;
    }

    pub fn get_rope_freq_base(self: *const llama_model_repr, hparams: *const llama_hparams, cparams: *const llama_cparams, il: c_int) f32 {
        _ = self;
        const ilu: u32 = @intCast(il);
        return if (hparams.is_swa(ilu)) hparams.rope_freq_base_train_swa else cparams.rope_freq_base;
    }

    pub fn get_rope_freq_scale(self: *const llama_model_repr, hparams: *const llama_hparams, cparams: *const llama_cparams, il: c_int) f32 {
        _ = self;
        const ilu: u32 = @intCast(il);
        return if (hparams.is_swa(ilu)) hparams.rope_freq_scale_train_swa else cparams.rope_freq_scale;
    }
};

// Typed opaque aliases for previously-untyped pointers. Prefer these over
// `*anyopaque` so code is clearer about intended opaque handles.
pub const llama_backend_buf_struct = extern struct {};
pub const llama_backend_buf = *llama_backend_buf_struct;

// Adapter structs (partial ports — complex STL members left as opaque pointers)
pub const llama_adapter_lora_weight = struct {
    a: *ggml.ggml_tensor,
    b: *ggml.ggml_tensor,
};

pub const llama_adapter_lora = struct {
    // See vendor/llama.cpp/src/llama-adapter.h for original layout and
    // semantics. Collections are replaced with Zig `std` containers; make
    // sure callers provide and store an allocator when constructing these.
    ab_map: std.StringHashMap(llama_adapter_lora_weight), // map name -> weight
    ctxs: std.ArrayList(ggml.ggml_context), // per-layer ggml contexts
    bufs: std.ArrayList(llama_backend_buf), // backend buffer pointers (opaque)
    alpha: f32,
    gguf_kv: std.StringHashMap([]const u8), // gguf metadata: key -> value (owned elsewhere)
    alora_invocation_tokens: std.ArrayList(i32), // llama_token
    allocator: std.mem.Allocator,
};

pub const llama_adapter_loras = std.AutoHashMap(*llama_adapter_lora, f32); // adapter ptr -> scale

pub const llama_adapter_cvec = struct {
    // Ownership: `tensors` entries are non-owning `ggml_tensor*` pointers.
    layer_start: i32,
    layer_end: i32,
    ctxs: std.ArrayList(ggml.ggml_context),
    bufs: std.ArrayList(llama_backend_buf),
    tensors: std.ArrayList(?*ggml.ggml_tensor),
    allocator: std.mem.Allocator,
};

pub const llama_tensor_by_name = struct {
    name: []const u8,
    tensor: ?*ggml.ggml_tensor,
};

// Minimal mirrors for model params and related small types from vendor headers
pub const llama_model_tensor_buft_override = extern struct {
    pattern: [*]const u8,
    buft: ggml.ggml_backend_buffer_type_t,
};

pub const llama_split_mode = enum(c_int) {
    LLAMA_SPLIT_MODE_NONE = 0,
    LLAMA_SPLIT_MODE_LAYER = 1,
    LLAMA_SPLIT_MODE_ROW = 2,
};

pub const llama_model_params = struct {
    devices: ?*ggml.ggml_backend_dev_t,
    tensor_buft_overrides: ?*llama_model_tensor_buft_override,

    n_gpu_layers: i32,
    split_mode: llama_split_mode,
    main_gpu: i32,

    tensor_split: ?*f32,

    progress_callback: ?*const fn (f32, ?*u8) bool,
    progress_callback_user_data: ?*u8,

    kv_overrides: ?*u8,

    vocab_only: bool,
    use_mmap: bool,
    use_mlock: bool,
    check_tensors: bool,
    use_extra_bufts: bool,
    no_host: bool,
};

pub const llama_vocab_struct = extern struct {};

// Helper: initialize a `llama_adapter_lora` with provided allocator.
pub fn llama_adapter_lora_init(allocator: *std.mem.Allocator) llama_adapter_lora {
    const alloc = allocator.*;
    return llama_adapter_lora{
        .ab_map = std.StringHashMap(llama_adapter_lora_weight).init(alloc),
        .ctxs = std.ArrayList(ggml.ggml_context).empty,
        .bufs = std.ArrayList(llama_backend_buf).empty,
        .alpha = 1.0,
        .gguf_kv = std.StringHashMap([]const u8).init(alloc),
        .alora_invocation_tokens = std.ArrayList(i32).empty,
        .allocator = alloc,
    };
}

pub fn llama_adapter_lora_deinit(self: *llama_adapter_lora) void {
    // Deinit in reverse order of allocation where applicable.
    self.alora_invocation_tokens.deinit(self.allocator);
    self.gguf_kv.deinit();
    self.bufs.deinit(self.allocator);
    self.ctxs.deinit(self.allocator);
    self.ab_map.deinit();
}

// Helpers for `llama_adapter_cvec`.
pub fn llama_adapter_cvec_init(allocator: *std.mem.Allocator, layer_start: i32, layer_end: i32) llama_adapter_cvec {
    const alloc = allocator.*;
    return llama_adapter_cvec{
        .layer_start = layer_start,
        .layer_end = layer_end,
        .ctxs = std.ArrayList(ggml.ggml_context).empty,
        .bufs = std.ArrayList(llama_backend_buf).empty,
        .tensors = std.ArrayList(?*ggml.ggml_tensor).empty,
        .allocator = alloc,
    };
}

pub fn llama_adapter_cvec_deinit(self: *llama_adapter_cvec) void {
    self.tensors.deinit(self.allocator);
    self.bufs.deinit(self.allocator);
    self.ctxs.deinit(self.allocator);
}

// Note: vendor uses a C++ vtable interface; we pass a tagged POD context to Zig builders.
pub const llama_memory_context_kind = enum(u32) {
    none = 0,
    kv_cache = 1,
    hybrid = 2,
};

// Refactor: replace vendor C++ interface pointer with a Zig POD tag+payload
// Reason: Zig graph builders need to access KV/RS caches without vtables/RTTI
// Diff: vendor `llama_memory_context_i*` -> Zig `llama_memory_context_i_struct{kind, kv, rs}`
/// Tagged runtime memory context passed to graph builders.
///
/// Ownership/lifetime:
/// - This struct does not own pointed-to caches.
/// - `kv` points to a KV cache (e.g. `kv_cache.KvCache`) when present.
/// - `rs` points to a recurrent RS cache (e.g. `recurrent_cache.RecurrentCache`) when present.
pub const llama_memory_context_i_struct = struct {
    kind: llama_memory_context_kind = .none,
    kv: ?*anyopaque = null,
    rs: ?*anyopaque = null,
};
pub const llama_memory_context_i = *llama_memory_context_i_struct;
pub const llama_cross_struct = extern struct {};
pub const llama_cross = *llama_cross_struct;

// Constants from the C++ headers
pub const LLAMA_MAX_LAYERS: usize = 512;
pub const LLAMA_MAX_EXPERTS: usize = 512;
pub const LLAMA_MAX_SEQ: usize = 256;

pub const llama_rope_scaling_type = enum(c_int) {
    LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
    LLAMA_ROPE_SCALING_TYPE_NONE = 0,
    LLAMA_ROPE_SCALING_TYPE_LINEAR = 1,
    LLAMA_ROPE_SCALING_TYPE_YARN = 2,
    LLAMA_ROPE_SCALING_TYPE_LONGROPE = 3,
    LLAMA_ROPE_SCALING_TYPE_MAX_VALUE = 4,
};

pub const llama_hparams_posnet = struct {
    n_embd: u32,
    n_layer: u32,
};

pub const llama_hparams_convnext = struct {
    n_embd: u32,
    n_layer: u32,
};

pub const llm_graph_type = enum(c_int) {
    LLM_GRAPH_TYPE_DEFAULT = 0,
    LLM_GRAPH_TYPE_ENCODER = 1,
    LLM_GRAPH_TYPE_DECODER = 2,
    LLM_GRAPH_TYPE_DECODER_MTP = 3,
};

pub const llama_hparams = struct {
    vocab_only: bool,
    rope_finetuned: bool,
    use_par_res: bool,
    swin_norm: bool,

    n_ctx_train: u32,
    n_embd: u32,
    n_embd_features: u32,
    n_layer: u32,
    n_layer_kv_from_start: i32,
    n_rot: u32,
    n_embd_head_k: u32,
    n_embd_head_v: u32,
    n_expert: u32,
    n_expert_used: u32,
    n_rel_attn_bkts: u32,

    n_embd_head_k_mla: u32,
    n_embd_head_v_mla: u32,

    posnet: llama_hparams_posnet,
    convnext: llama_hparams_convnext,

    n_shortconv_l_cache: u32,

    n_head_arr: [LLAMA_MAX_LAYERS]u32,
    n_head_kv_arr: [LLAMA_MAX_LAYERS]u32,
    n_ff_arr: [LLAMA_MAX_LAYERS]u32,

    n_layer_dense_lead: u32,
    n_lora_q: u32,
    n_lora_kv: u32,
    n_ff_exp: u32,
    n_ff_shexp: u32,
    n_ff_chexp: u32,
    n_expert_shared: u32,
    n_norm_groups: u32,
    n_expert_groups: u32,
    n_group_used: u32,
    n_group_experts: u32,

    expert_group_scale: f32,
    expert_weights_scale: f32,
    expert_weights_norm: bool,
    expert_gating_func: u32,
    moe_every_n_layers: u32,
    nextn_predict_layers: u32,

    f_norm_eps: f32,
    f_norm_rms_eps: f32,
    f_norm_group_eps: f32,

    f_attn_logit_softcapping: f32,
    f_router_logit_softcapping: f32,
    f_final_logit_softcapping: f32,

    rescale_every_n_layers: u32,
    time_mix_extra_dim: u32,
    time_decay_extra_dim: u32,
    wkv_head_size: u32,
    token_shift_count: u32,
    n_lora_decay: u32,
    n_lora_iclr: u32,
    n_lora_value_res_mix: u32,
    n_lora_gate: u32,

    rope_attn_factor: f32,
    rope_freq_base_train: f32,
    rope_freq_base_train_swa: f32,
    rope_freq_scale_train: f32,
    rope_freq_scale_train_swa: f32,
    n_ctx_orig_yarn: u32,
    rope_yarn_log_mul: f32,

    yarn_ext_factor: f32,
    yarn_attn_factor: f32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,

    rope_sections: [4]i32,

    swa_type: i32,
    n_swa: u32,
    swa_layers: [LLAMA_MAX_LAYERS]bool,

    ssm_d_conv: u32,
    ssm_d_inner: u32,
    ssm_d_state: u32,
    ssm_dt_rank: u32,
    ssm_n_group: u32,

    recurrent_layer_arr: [LLAMA_MAX_LAYERS]bool,

    ssm_dt_b_c_rms: bool,

    f_clamp_kqv: f32,
    f_max_alibi_bias: f32,
    f_logit_scale: f32,

    f_residual_scale: f32,
    f_embedding_scale: f32,
    f_attention_scale: f32,

    f_attn_out_scale: f32,
    attn_temp_length: u32,

    causal_attn: bool,
    use_alibi: bool,
    attn_soft_cap: bool,
    use_kq_norm: bool,

    n_cls_out: u32,

    n_moe_layer_step: u32,
    n_no_rope_layer_step: u32,
    n_attn_temp_floor_scale: u32,
    f_attn_temp_scale: f32,

    n_altup: u32,
    i_altup_act: u32,
    laurel_rank: u32,
    n_embd_altup: u32,

    dense_2_feat_in: u32,
    dense_2_feat_out: u32,
    dense_3_feat_in: u32,
    dense_3_feat_out: u32,

    xielu_alpha_n: [LLAMA_MAX_LAYERS]f32,
    xielu_alpha_p: [LLAMA_MAX_LAYERS]f32,
    xielu_beta: [LLAMA_MAX_LAYERS]f32,
    xielu_eps: [LLAMA_MAX_LAYERS]f32,

    n_deepstack_layers: u32,

    qwen4exp: llama_qwen4exp_hparams,

    dec_start_token_id: i32,
    dec_n_layer: u32,

    pooling_type: llama_pooling_type,
    rope_type: llama_rope_type,
    rope_scaling_type_train: llama_rope_scaling_type,

    pub fn is_swa(self: *const llama_hparams, il: u32) bool {
        std.debug.assert(il < self.n_layer);
        return self.swa_layers[il];
    }

    pub fn is_recurrent(self: *const llama_hparams, il: u32) bool {
        std.debug.assert(il < self.n_layer);
        return self.recurrent_layer_arr[il];
    }

    pub fn n_embd_r(self: *const llama_hparams) u32 {
        if (self.wkv_head_size != 0) {
            // for RWKV models
            return self.token_shift_count * self.n_embd;
        }

        if (self.n_shortconv_l_cache != 0) {
            // for LFM2 models
            return self.n_embd * (self.n_shortconv_l_cache - 1);
        }

        // TODO: maybe support other convolution strides than 1
        // NOTE: since the first column of the conv_state is shifted out each time, it's not actually needed
        // Corresponds to Mamba's conv_states size
        const d_conv: u32 = self.ssm_d_conv;
        if (d_conv == 0) return 0;

        return (d_conv - 1) * (self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state);
    }

    pub fn n_embd_s(self: *const llama_hparams) u32 {
        if (self.wkv_head_size != 0) {
            // corresponds to RWKV's wkv_states size
            return self.n_embd * self.wkv_head_size;
        }

        // corresponds to Mamba's ssm_states size
        return self.ssm_d_state * self.ssm_d_inner;
    }

    pub fn has_kv(self: *const llama_hparams, il: u32) bool {
        if (self.n_layer_kv_from_start >= 0) {
            if (il < @as(u32, @intCast(self.n_layer_kv_from_start))) {
                return true;
            }

            return false;
        }

        // by default, all layers have kv
        return true;
    }
};

pub const llama_cparams = struct {
    n_ctx: u32,
    n_ctx_seq: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_seq_max: u32,
    n_threads: i32,
    n_threads_batch: i32,

    rope_freq_base: f32,
    rope_freq_scale: f32,

    n_ctx_orig_yarn: u32,
    yarn_ext_factor: f32,
    yarn_attn_factor: f32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,

    embeddings: bool,
    causal_attn: bool,
    offload_kqv: bool,
    flash_attn: bool,
    no_perf: bool,
    warmup: bool,
    op_offload: bool,
    kv_unified: bool,

    pooling_type: llama_pooling_type,

    // callbacks
    cb_eval: ?*const ggml.ggml_backend_sched_eval_callback,
    cb_eval_user_data: ggml.ggml_cb_user_data,
};

// Graph input/result/params types
pub const llama_memory_recurrent_context_struct = extern struct {};
pub const llama_memory_recurrent_context = *llama_memory_recurrent_context_struct;

pub const llm_arch = @import("models/llm_arch.zig").llm_arch;

pub const llama_pooling_type = enum(c_int) {
    LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
    LLAMA_POOLING_TYPE_NONE = 0,
    LLAMA_POOLING_TYPE_MEAN = 1,
    LLAMA_POOLING_TYPE_CLS = 2,
    LLAMA_POOLING_TYPE_LAST = 3,
    LLAMA_POOLING_TYPE_RANK = 4,
};

pub const llama_rope_type = enum(c_int) {
    LLAMA_ROPE_TYPE_NONE = -1,
    LLAMA_ROPE_TYPE_NORM = 0,
    LLAMA_ROPE_TYPE_NEOX = 2,
    // These values are passed straight through to ggml rope op_params[2],
    // so they must match vendor ggml_rope_type bitmask values.
    LLAMA_ROPE_TYPE_MROPE = 8,
    LLAMA_ROPE_TYPE_IMROPE = 40,
    LLAMA_ROPE_TYPE_VISION = 24,
};

pub const llm_norm_type = enum { LLM_NORM, LLM_NORM_RMS, LLM_NORM_GROUP };
pub const llm_ffn_op_type = enum { LLM_FFN_SILU, LLM_FFN_GELU, LLM_FFN_RELU, LLM_FFN_RELU_SQR, LLM_FFN_SWIGLU, LLM_FFN_GEGLU, LLM_FFN_REGLU, LLM_FFN_SWIGLU_OAI_MOE };
pub const llm_ffn_gate_type = enum { LLM_FFN_SEQ, LLM_FFN_PAR };
pub const llama_expert_gating_func_type = enum(c_int) {
    LLAMA_EXPERT_GATING_FUNC_TYPE_NONE = 0,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX = 1,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID = 2,
    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3,
};

// === Model builders ===
// Import model-specific graph builders so they're part of the compilation.
// Using `comptime` reference to ensure these are analyzed during build.
pub const models = struct {
    // Refactor: group model builders by broad architecture type.
    pub const llama = @import("models/arch/transformer/llama.zig");
    pub const gpt2 = @import("models/arch/legacy/transformer/gpt2.zig");
    pub const gptneox = @import("models/arch/legacy/transformer/gptneox.zig");
    pub const falcon = @import("models/arch/legacy/transformer/falcon.zig");
    pub const bloom = @import("models/arch/legacy/transformer/bloom.zig");
    pub const codeshell = @import("models/arch/legacy/transformer/codeshell.zig");
    pub const stablelm = @import("models/arch/transformer/stablelm.zig");
    pub const starcoder = @import("models/arch/legacy/transformer/starcoder.zig");
    pub const starcoder2 = @import("models/arch/transformer/starcoder2.zig");
    pub const refact = @import("models/arch/legacy/transformer/refact.zig");
    pub const gemma = @import("models/arch/transformer/gemma.zig");
    pub const gemma_embedding = @import("models/arch/embedding/gemma_embedding.zig");
    pub const bert = @import("models/arch/embedding/bert.zig");
    pub const neo_bert = @import("models/arch/embedding/neo_bert.zig");
    pub const gemma2 = @import("models/arch/transformer/gemma2.zig");
    pub const gemma3 = @import("models/arch/transformer/gemma3.zig");
    pub const gemma3n = @import("models/arch/transformer/gemma3n.zig");
    pub const mpt = @import("models/arch/legacy/transformer/mpt.zig");
    pub const deepseek = @import("models/arch/moe/deepseek.zig");
    pub const deepseek2 = @import("models/arch/moe/deepseek2.zig");
    pub const qwen2 = @import("models/arch/transformer/qwen2.zig");
    pub const qwen2moe = @import("models/arch/moe/qwen2moe.zig");
    pub const qwen3 = @import("models/arch/transformer/qwen3.zig");
    pub const qwen3next = @import("models/arch/transformer/qwen3next.zig");
    pub const qwen4exp = @import("models/arch/transformer/qwen4exp.zig");
    pub const qwen3moe = @import("models/arch/moe/qwen3moe.zig");
    pub const qwen = @import("models/arch/transformer/qwen.zig");
    pub const baichuan = @import("models/arch/transformer/baichuan.zig");
    pub const xverse = @import("models/arch/transformer/xverse.zig");
    pub const cohere2 = @import("models/arch/transformer/cohere2_iswa.zig");
    // WIP / temporarily disabled model builders (do not compile or not yet parity).
    pub const glm4 = @import("models/arch/transformer/glm4.zig");
    pub const phi2 = @import("models/arch/transformer/phi2.zig");
    pub const phi3 = @import("models/arch/transformer/phi3.zig");
    pub const chatglm = @import("models/arch/transformer/chatglm.zig");
    pub const internlm2 = @import("models/arch/transformer/internlm2.zig");
    pub const mistral3 = @import("models/arch/transformer/mistral3.zig");
    pub const minicpm3 = @import("models/arch/transformer/minicpm3.zig");
    pub const olmo = @import("models/arch/transformer/olmo.zig");
    pub const olmo2 = @import("models/arch/transformer/olmo2.zig");
    pub const exaone = @import("models/arch/transformer/exaone.zig");
    pub const exaone4 = @import("models/arch/transformer/exaone4.zig");
    pub const nemotron = @import("models/arch/transformer/nemotron.zig");
    pub const t5_enc = @import("models/arch/transformer/t5_enc.zig");
    pub const t5_dec = @import("models/arch/transformer/t5_dec.zig");
    // pub const plm = @import("models/arch/transformer/plm.zig");
    pub const afmoe = @import("models/arch/moe/afmoe.zig");

    // High-priority model ports (2025-12-16)
    pub const command_r = @import("models/arch/transformer/command_r.zig");
    pub const granite = @import("models/arch/transformer/granite.zig");
    pub const olmoe = @import("models/arch/moe/olmoe.zig");
    pub const dbrx = @import("models/arch/moe/dbrx.zig");
    // Mamba builder WIP - needs tensor API alignment (.nb->.strides, ssm_scan)
    // pub const mamba = @import("models/arch/ssm/mamba.zig");
};

pub const llama_model_build_graph_error = error{
    InvalidArgument,
    UnsupportedArch,
    InitFailed,
};

fn mapBuildError(arch: llm_arch, has_res: bool, err: anyerror) llama_model_build_graph_error {
    if (has_res) {
        std.log.warn("graph build failed for {s}: {}", .{ @tagName(arch), err });
    } else {
        std.log.debug("graph build failed for {s} (no result buffer): {}", .{ @tagName(arch), err });
    }
    return error.InitFailed;
}

// Builds the forward compute graph for the given model architecture, writing
// graph nodes into `params.res.gf` and tensor handles into `params.res.*`.
//
// Note: This dispatcher only covers architectures that are currently ported in
// Zig. Unsupported architectures return `error.UnsupportedArch`.
pub fn llama_model_build_graph(model: llama_model, params: llm_graph_params) llama_model_build_graph_error!void {
    const m = model orelse return error.InvalidArgument;

    // Inform Vulkan layer-placement logic of the repeating layer count.
    // This enables weight-based `GGML_VK_LAYER_SPLIT` specs.
    //
    // Guard: some unit tests intentionally pass `params.hparams = undefined`
    // alongside `params.res = null` to ensure unsupported arches short-circuit.
    if (params.res != null) {
        vk_buffer_context.setModelLayerCount(params.hparams.n_layer);
    }

    switch (m.arch) {
        .LLM_ARCH_PHI2 => {
            _ = models.phi2.llm_build_phi2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_PHI3,
        .LLM_ARCH_PHIMOE,
        => {
            // Vendor selects ISWA variant when `hparams.swa_type != NONE`.
            // vendor/llama.cpp/src/llama-model.cpp: `llama_model::build_graph`
            if (params.hparams.swa_type == 0) {
                _ = models.phi3.llm_build_phi3.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            } else {
                _ = models.phi3.llm_build_phi3_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            }
        },
        .LLM_ARCH_OLMO => {
            _ = models.olmo.llm_build_olmo.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_CHATGLM => return error.UnsupportedArch,
        .LLM_ARCH_OLMO2 => {
            // Vendor selects ISWA variant when `hparams.swa_type != NONE`.
            // vendor/llama.cpp/src/llama-model.cpp: `llama_model::build_graph`
            if (params.hparams.swa_type == 0) {
                _ = models.olmo2.llm_build_olmo2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            } else {
                _ = models.olmo2.llm_build_olmo2_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            }
        },
        .LLM_ARCH_QWEN => {
            _ = models.qwen.llm_build_qwen.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_BERT,
        .LLM_ARCH_NOMIC_BERT,
        .LLM_ARCH_NOMIC_BERT_MOE,
        .LLM_ARCH_JINA_BERT_V2,
        .LLM_ARCH_JINA_BERT_V3,
        => {
            _ = models.bert.llm_build_bert.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_NEO_BERT => {
            _ = models.neo_bert.llm_build_neo_bert.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_FALCON => {
            _ = models.falcon.llm_build_falcon.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_BLOOM => {
            _ = models.bloom.llm_build_bloom.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_STABLELM => {
            _ = models.stablelm.llm_build_stablelm.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_CODESHELL => {
            _ = models.codeshell.llm_build_codeshell.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_STARCODER => {
            _ = models.starcoder.llm_build_starcoder.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_STARCODER2 => {
            _ = models.starcoder2.llm_build_starcoder2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_REFACT => {
            _ = models.refact.llm_build_refact.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_LLAMA => {
            _ = models.llama.llm_build_llama.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_LLAMA4 => {
            // Vendor selects ISWA builder based on `hparams.swa_type`.
            // vendor/llama.cpp/src/llama-hparams.h: `enum llama_swa_type`
            // - NONE = 0
            if (params.hparams.swa_type == 0) {
                _ = models.llama.llm_build_llama.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            } else {
                _ = models.llama.llm_build_llama_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            }
        },
        .LLM_ARCH_GPT2 => {
            var builder = models.gpt2.llm_build_gpt2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            builder.build(m) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GPTNEOX => {
            _ = models.gptneox.llm_build_gptneox.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GEMMA => {
            _ = models.gemma.llm_build_gemma.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GEMMA_EMBEDDING => {
            _ = models.gemma_embedding.llm_build_gemma_embedding.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GEMMA2 => {
            _ = models.gemma2.llm_build_gemma2_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GEMMA3 => {
            // Vendor selects ISWA variant when `hparams.swa_type != NONE`.
            if (params.hparams.swa_type == 0) {
                _ = models.gemma3.llm_build_gemma3.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            } else {
                _ = models.gemma3.llm_build_gemma3_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            }
        },
        .LLM_ARCH_GEMMA3N => {
            _ = models.gemma3n.llm_build_gemma3n_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_MPT => {
            _ = models.mpt.llm_build_mpt.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_DEEPSEEK => {
            _ = models.deepseek.llm_build_deepseek.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_DEEPSEEK2 => {
            _ = models.deepseek2.llm_build_deepseek2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_INTERNLM2 => {
            _ = models.internlm2.llm_build_internlm2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_MISTRAL3 => {
            _ = models.mistral3.llm_build_mistral3.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_MINICPM3 => {
            _ = models.minicpm3.llm_build_minicpm3.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN3 => {
            _ = models.qwen3.llm_build_qwen3.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_BAICHUAN => {
            _ = models.baichuan.llm_build_baichuan.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_XVERSE => {
            _ = models.xverse.llm_build_xverse.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_COHERE2 => {
            _ = models.cohere2.llm_build_cohere2_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_EXAONE => {
            _ = models.exaone.llm_build_exaone.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_EXAONE4 => {
            // Vendor provides ISWA and non-ISWA variants via template instantiation.
            if (params.hparams.swa_type == 0) {
                _ = models.exaone4.llm_build_exaone4.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            } else {
                _ = models.exaone4.llm_build_exaone4_iswa.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
            }
        },
        .LLM_ARCH_T5 => {
            _ = models.t5_dec.llm_build_t5_dec.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_T5ENCODER => {
            _ = models.t5_enc.llm_build_t5_enc.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_NEMOTRON => {
            _ = models.nemotron.llm_build_nemotron.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN2 => {
            _ = models.qwen2.llm_build_qwen2.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN2MOE => {
            _ = models.qwen2moe.llm_build_qwen2moe.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN3MOE => {
            _ = models.qwen3moe.llm_build_qwen3moe.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN3NEXT => {
            _ = models.qwen3next.llm_build_qwen3next.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_QWEN4EXP => {
            _ = models.qwen4exp.llm_build_qwen4exp.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        // .LLM_ARCH_PLM => {
        //     _ = models.plm.llm_build_plm.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        // },
        .LLM_ARCH_COMMAND_R => {
            _ = models.command_r.llm_build_command_r.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_GRANITE, .LLM_ARCH_GRANITE_MOE => {
            _ = models.granite.llm_build_granite.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        .LLM_ARCH_OLMOE => {
            _ = models.olmoe.llm_build_olmoe.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        // TODO: Mamba/DBRX builders need tensor.dims/strides API alignment
        .LLM_ARCH_DBRX => {
            _ = models.dbrx.llm_build_dbrx.init(m, params) catch |err| return mapBuildError(m.arch, params.res != null, err);
        },
        // Mamba (SSM) builder - WIP, tensor API alignment needed
        .LLM_ARCH_MAMBA, .LLM_ARCH_MAMBA2 => return error.UnsupportedArch,
        else => return error.UnsupportedArch,
    }
}

test "llama_model_build_graph: unsupported arches return UnsupportedArch" {
    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_AFMOE;
    model.type = 0;
    model.name = null;
    model.tok_embd = null;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = null;
    model.output_norm_b = null;
    model.output = null;
    model.output_b = null;
    model.output_norm_enc = null;
    model.layers = null;

    // Provide minimal params; unsupported arch should short-circuit without
    // touching graph context initialization.
    const params = llm_graph_params{
        .arch = model.arch,
        .hparams = undefined,
        .cparams = undefined,
        .ubatch = undefined,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = null,
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = null,
    };

    try std.testing.expectError(error.UnsupportedArch, llama_model_build_graph(&model, params));
}

test "llama_model_build_graph: supported arches are handled (not UnsupportedArch)" {
    const supported_archs = [_]llm_arch{
        .LLM_ARCH_LLAMA,
        .LLM_ARCH_LLAMA4,
        .LLM_ARCH_GPT2,
        .LLM_ARCH_GPTNEOX,
        .LLM_ARCH_FALCON,
        .LLM_ARCH_BLOOM,
        .LLM_ARCH_STABLELM,
        .LLM_ARCH_CODESHELL,
        .LLM_ARCH_STARCODER,
        .LLM_ARCH_STARCODER2,
        .LLM_ARCH_REFACT,
        .LLM_ARCH_GEMMA,
        .LLM_ARCH_GEMMA_EMBEDDING,
        .LLM_ARCH_GEMMA2,
        .LLM_ARCH_GEMMA3,
        .LLM_ARCH_GEMMA3N,
        .LLM_ARCH_MPT,
        .LLM_ARCH_DEEPSEEK,
        .LLM_ARCH_DEEPSEEK2,
        .LLM_ARCH_INTERNLM2,
        .LLM_ARCH_MISTRAL3,
        .LLM_ARCH_MINICPM3,
        .LLM_ARCH_QWEN3,
        .LLM_ARCH_EXAONE,
        .LLM_ARCH_QWEN2,
        .LLM_ARCH_QWEN2MOE,
        .LLM_ARCH_QWEN3MOE,
        .LLM_ARCH_QWEN3NEXT,
        .LLM_ARCH_QWEN4EXP,
        // New high-priority model ports (2025-12-16)
        .LLM_ARCH_COMMAND_R,
        .LLM_ARCH_GRANITE,
        .LLM_ARCH_GRANITE_MOE,
        .LLM_ARCH_OLMOE,
        .LLM_ARCH_DBRX,
        // Mamba (SSM) architectures WIP - need tensor API alignment
        // .LLM_ARCH_MAMBA,
        // .LLM_ARCH_MAMBA2,
    };

    var model: llama_model_repr = undefined;
    model.type = 0;
    model.name = null;
    model.tok_embd = null;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = null;
    model.output_norm_b = null;
    model.output = null;
    model.output_b = null;
    model.output_norm_enc = null;
    model.layers = null;

    const params = llm_graph_params{
        .arch = model.arch,
        .hparams = undefined,
        .cparams = undefined,
        .ubatch = undefined,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = null,
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = null,
    };

    var i: usize = 0;
    while (i < supported_archs.len) : (i += 1) {
        model.arch = supported_archs[i];

        var err: ?llama_model_build_graph_error = null;
        _ = (llama_model_build_graph(&model, params) catch |e| {
            err = e;
        });

        if (err == null) {
            // Success — fine.
        } else {
            try std.testing.expect(err.? != error.UnsupportedArch);
        }
    }
}

// Force compile-time analysis of model builders
comptime {
    _ = models.llama.llm_build_llama;
    _ = models.llama.llm_build_llama_iswa;
    _ = models.gpt2.llm_build_gpt2;
    _ = models.gptneox.llm_build_gptneox;
    _ = models.falcon.llm_build_falcon;
    _ = models.codeshell.llm_build_codeshell;
    _ = models.gemma.llm_build_gemma;
    _ = models.gemma_embedding.llm_build_gemma_embedding;
    _ = models.gemma2.llm_build_gemma2_iswa;
    _ = models.gemma3.llm_build_gemma3;
    _ = models.gemma3.llm_build_gemma3_iswa;
    _ = models.gemma3n.llm_build_gemma3n_iswa;
    _ = models.mpt.llm_build_mpt;
    _ = models.deepseek.llm_build_deepseek;
    _ = models.deepseek2.llm_build_deepseek2;
    _ = models.qwen.llm_build_qwen;
    _ = models.phi2.llm_build_phi2;
    _ = models.phi3.llm_build_phi3;
    _ = models.phi3.llm_build_phi3_iswa;
    _ = models.internlm2.llm_build_internlm2;
    _ = models.mistral3.llm_build_mistral3;
    _ = models.minicpm3.llm_build_minicpm3;
    _ = models.olmo.llm_build_olmo;
    _ = models.olmo2.llm_build_olmo2;
    _ = models.olmo2.llm_build_olmo2_iswa;
    _ = models.qwen2.llm_build_qwen2;
    _ = models.qwen2moe.llm_build_qwen2moe;
    _ = models.qwen3.llm_build_qwen3;
    // NOTE: These model builders are currently WIP and do not compile against
    // the current graph builder API. Keep them out of the core build until
    // they are brought back to parity.
    _ = models.baichuan.llm_build_baichuan;
    _ = models.xverse.llm_build_xverse;
    // _ = models.glm4.llm_build_glm4;
    _ = models.qwen3next.llm_build_qwen3next;
    _ = models.qwen4exp.llm_build_qwen4exp;
    _ = models.qwen3moe.llm_build_qwen3moe;
    _ = models.afmoe;
}
