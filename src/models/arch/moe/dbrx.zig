//
// Notes:
// - DBRX is a MoE model from Databricks.
// - Uses fused QKV projection via `layer.wqkv` tensor.
// - Optional clamping of QKV values via `hparams.f_clamp_kqv`.
// - Uses LayerNorm (not RMSNorm) for attention norm.
// - KV-cache wiring handled by shared `graph.build_attn_impl`.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_dbrx_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    const n_embd_gqa: i64 = @as(i64, @intCast(hparams.n_embd_head_v)) * @as(i64, @intCast(hparams.n_head_kv_arr[0]));

    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;
    if (n_embd_head != @as(i64, @intCast(hparams.n_rot))) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        // norm - DBRX uses LayerNorm (LLM_NORM = 0)
        cur = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            null,
            0, // LLM_NORM (LayerNorm)
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_norm", il_i);

        // self-attention with fused QKV
        {
            // Fused QKV projection
            const wqkv = layer.wqkv orelse return BuildError.MissingTensor;
            var qkv = try ctx0.build_lora_mm(wqkv, cur);
            base.cb(qkv, "wqkv", il_i);

            // Optional clamping
            if (hparams.f_clamp_kqv > 0.0) {
                qkv = ggml.ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
                base.cb(qkv, "wqkv_clamped", il_i);
            }

            // Split into Q, K, V views
            // Layout: [Q (n_embd) | K (n_embd_gqa) | V (n_embd_gqa)]
            const nb1: usize = @as(usize, @intCast(n_embd_head)) * @sizeOf(f32);
            const nb2: usize = qkv.*.strides[1];

            var Qcur = ggml.ggml_view_3d(
                ctx0,
                qkv,
                n_embd_head,
                base.n_head,
                base.n_tokens,
                nb1,
                nb2,
                0,
            );
            var Kcur = ggml.ggml_view_3d(
                ctx0,
                qkv,
                n_embd_head,
                base.n_head_kv,
                base.n_tokens,
                nb1,
                nb2,
                @as(usize, @intCast(base.n_embd)) * @sizeOf(f32),
            );
            const Vcur = ggml.ggml_view_3d(
                ctx0,
                qkv,
                n_embd_head,
                base.n_head_kv,
                base.n_tokens,
                nb1,
                nb2,
                @as(usize, @intCast(base.n_embd + n_embd_gqa)) * @sizeOf(f32),
            );

            Qcur = try ctx0.rope_ext(
                Qcur,
                inp_pos,
                null,
                @intCast(base.n_rot),
                @intFromEnum(base.rope_type),
                base.n_ctx_orig,
                base.freq_base,
                base.freq_scale,
                base.ext_factor,
                base.attn_factor,
                base.beta_fast,
                base.beta_slow,
            );

            Kcur = try ctx0.rope_ext(
                Kcur,
                inp_pos,
                null,
                @intCast(base.n_rot),
                @intFromEnum(base.rope_type),
                base.n_ctx_orig,
                base.freq_base,
                base.freq_scale,
                base.ext_factor,
                base.attn_factor,
                base.beta_fast,
                base.beta_slow,
            );

            base.cb(Qcur, "Qcur", il_i);
            base.cb(Kcur, "Kcur", il_i);
            base.cb(Vcur, "Vcur", il_i);

            cur = graph.build_attn_impl(
                base,
                null,
                layer.wo,
                null,
                Qcur,
                Kcur,
                Vcur,
                null,
                null,
                null,
                kq_scale,
                il_i,
            );
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // MoE branch - uses attn_out_norm
        cur = graph.build_norm_impl(
            ctx0,
            ffn_inp,
            layer.attn_out_norm,
            null,
            0, // LLM_NORM (LayerNorm)
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_out_norm", il_i);

        const gate_inp = layer.ffn_gate_inp orelse return BuildError.MissingTensor;
        const up_exps = layer.ffn_up_exps orelse return BuildError.MissingTensor;
        const gate_exps = layer.ffn_gate_exps;
        const down_exps = layer.ffn_down_exps orelse return BuildError.MissingTensor;

        cur = graph.build_moe_ffn_impl(
            base,
            cur,
            gate_inp,
            up_exps,
            gate_exps,
            down_exps,
            null,
            base.n_expert,
            base.n_expert_used,
            .LLM_FFN_SILU,
            true, // norm_w - DBRX normalizes weights
            false, // scale_w
            0.0,
            .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
            il_i,
        );
        base.cb(cur, "ffn_moe_out", il_i);

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);
        base.cb(cur, "ffn_out", il_i);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    cur = graph.build_norm_impl(
        ctx0,
        inpL,
        model.output_norm,
        null,
        0, // LLM_NORM (LayerNorm)
        -1,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    base.cb(cur, "result_norm", -1);
    base.res.*.t_embd = cur;

    // lm_head
    cur = try ctx0.build_lora_mm(model.output, cur);

    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("dbrx build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_dbrx = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_dbrx {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_dbrx{ .base = base };
        try build_dbrx_common(&self.base, m);
        return self;
    }
};

test "dbrx builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &cgraph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 512,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_eps = 1e-5;
    hparams.f_embedding_scale = 0.0;
    hparams.n_expert = 4;
    hparams.n_expert_used = 2;

    var dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined;

    const cparams = llama.llama_cparams{
        .n_ctx = 16,
        .n_ctx_seq = 16,
        .n_batch = 0,
        .n_ubatch = 0,
        .n_seq_max = 0,
        .n_threads = 0,
        .n_threads_batch = 0,
        .rope_freq_base = 10000.0,
        .rope_freq_scale = 1.0,
        .n_ctx_orig_yarn = 0,
        .yarn_ext_factor = 0.0,
        .yarn_attn_factor = 0.0,
        .yarn_beta_fast = 0.0,
        .yarn_beta_slow = 0.0,
        .embeddings = false,
        .causal_attn = true,
        .offload_kqv = false,
        .flash_attn = false,
        .no_perf = false,
        .warmup = false,
        .op_offload = false,
        .kv_unified = false,
        .pooling_type = .LLAMA_POOLING_TYPE_NONE,
        .cb_eval = null,
        .cb_eval_user_data = &dummy_cb_user_data,
    };

    var tokens = [_]i32{ 1, 2 };
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 2;
    ubatch.token = &tokens[0];

    const vocab: i64 = 8;
    const n_expert: i64 = 4;
    const ff: i64 = 16;
    const n_embd_gqa: i64 = 4 * 2; // n_embd_head * n_head_kv

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));

    // Fused QKV: [n_embd + 2*n_embd_gqa, n_embd]
    const wqkv_out: i64 = @as(i64, @intCast(hparams.n_embd)) + 2 * n_embd_gqa;
    const wqkv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), wqkv_out);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    const attn_out_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));

    // MoE tensors
    const ffn_gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), n_expert);
    const ffn_up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff, n_expert);
    const ffn_gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff, n_expert);
    const ffn_down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd), n_expert);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wqkv = wqkv;
    layer.wo = wo;
    layer.attn_norm = attn_norm;
    layer.attn_out_norm = attn_out_norm;
    layer.ffn_gate_inp = ffn_gate_inp;
    layer.ffn_up_exps = ffn_up_exps;
    layer.ffn_gate_exps = ffn_gate_exps;
    layer.ffn_down_exps = ffn_down_exps;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_DBRX;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = output_norm;
    model.output_norm_b = null;
    model.layers = layers[0..];
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = output;

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    var dummy_mctx_storage: llama.llama_memory_context_i_struct = .{};
    const dummy_mctx: llama.llama_memory_context_i = &dummy_mctx_storage;

    var dummy_cross_storage: llama.llama_cross_struct = undefined;
    const dummy_cross: llama.llama_cross = &dummy_cross_storage;

    var alloc_copy = allocator;
    var cvec = llama.llama_adapter_cvec_init(&alloc_copy, 0, 0);
    defer llama.llama_adapter_cvec_deinit(&cvec);

    var loras = llama.llama_adapter_loras.init(allocator);
    defer loras.deinit();

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_DBRX,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = &cvec,
        .loras = &loras,
        .mctx = dummy_mctx,
        .cross = dummy_cross,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llama.llama_model_build_graph(&model, params);
    try std.testing.expect(res.t_logits != null);
}
