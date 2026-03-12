// Ported from vendor/llama.cpp/src/models/bloom.cpp: `llm_build_bloom`
//
// Notes:
// - KV-cache / attention masking inputs are not yet wired in the shared Zig attention helper.

const std = @import("std");
const llama = @import("../../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_bloom_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;

    // Note: `llm_graph_context_init` currently stores `n_embd_v_gqa = n_embd_head_v`.
    // For view offsets we need the per-group dimension.
    const n_embd_gqa: i64 = n_embd_head * base.n_head_kv;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.tok_norm == null) return BuildError.MissingTensor;
    if (model.tok_norm_b == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output_norm_b == null) return BuildError.MissingTensor;

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // KV attention input (ignored by build_attn_impl currently).
    const inp_attn: ?*anyopaque = null;

    inpL = graph.build_norm_impl(
        ctx0,
        inpL,
        model.tok_norm,
        model.tok_norm_b,
        @intFromEnum(llama.llm_norm_type.LLM_NORM),
        -1,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    base.cb(inpL, "inp_norm", -1);

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var cur = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            layer.attn_norm_b,
            @intFromEnum(llama.llm_norm_type.LLM_NORM),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_norm", il_i);

        // self-attention
        {
            cur = try ctx0.build_lora_mm(layer.wqkv, cur);
            base.cb(cur, "wqkv", il_i);

            if (layer.bqkv == null) return BuildError.MissingTensor;
            cur = ggml.ggml_add(ctx0, cur, layer.bqkv.?);
            base.cb(cur, "bqkv", il_i);

            const n_embd: i64 = base.n_embd;
            const nb1: usize = @as(usize, @intCast(n_embd_head)) * @sizeOf(f32);
            const nb2: usize = cur.*.strides[1];

            const off_q: usize = 0;
            const off_k: usize = @as(usize, @intCast(n_embd)) * @sizeOf(f32);
            const off_v: usize = @as(usize, @intCast(n_embd + n_embd_gqa)) * @sizeOf(f32);

            const Qcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head, base.n_tokens, nb1, nb2, off_q);
            const Kcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_k);
            const Vcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_v);

            base.cb(Qcur, "Qcur", il_i);
            base.cb(Kcur, "Kcur", il_i);
            base.cb(Vcur, "Vcur", il_i);

            cur = graph.build_attn_impl(
                base,
                inp_attn,
                layer.wo,
                layer.bo,
                Qcur,
                Kcur,
                Vcur,
                null,
                null,
                null,
                1.0 / @sqrt(@as(f32, @floatFromInt(n_embd_head))),
                il_i,
            );
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpL = ggml.ggml_get_rows(ctx0, inpL, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpL);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // FF
        {
            cur = graph.build_norm_impl(
                ctx0,
                ffn_inp,
                layer.ffn_norm,
                layer.ffn_norm_b,
                @intFromEnum(llama.llm_norm_type.LLM_NORM),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(cur, "ffn_norm", il_i);

            cur = graph.build_ffn_impl(
                base,
                cur,
                layer.ffn_up,
                layer.ffn_up_b,
                null,
                null,
                null,
                null,
                layer.ffn_down,
                layer.ffn_down_b,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ),
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);
        }

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    var cur = graph.build_norm_impl(
        ctx0,
        inpL,
        model.output_norm,
        model.output_norm_b,
        @intFromEnum(llama.llm_norm_type.LLM_NORM),
        -1,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );

    base.cb(cur, "result_norm", -1);
    base.res.*.t_embd = cur;

    cur = try ctx0.build_lora_mm(model.output, cur);
    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch return BuildError.InitFailed;
}

// Ported from vendor/llama.cpp/src/models/bloom.cpp: `struct llm_build_bloom`
pub const llm_build_bloom = struct {
    base: llm_graph_context,

    pub const InitError = error{ InvalidArgument, InitFailed } || BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_bloom {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_bloom{ .base = base };
        try build_bloom_common(&self.base, m);
        return self;
    }
};

test "bloom builder: builds tiny graph" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 2048);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &cgraph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 2048,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 0;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;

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
    const n_embd: i64 = @intCast(hparams.n_embd);
    const n_embd_head: i64 = @intCast(hparams.n_embd_head_k);
    const n_embd_gqa: i64 = n_embd_head * @as(i64, @intCast(hparams.n_head_kv_arr[0]));
    const qkv_out: i64 = n_embd + 2 * n_embd_gqa;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const tok_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const tok_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wqkv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, qkv_out);
    const bqkv = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, qkv_out);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const bo = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_up_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);
    const ffn_down_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_norm_b = attn_norm_b;
    layer.wqkv = wqkv;
    layer.bqkv = bqkv;
    layer.wo = wo;
    layer.bo = bo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_norm_b = ffn_norm_b;
    layer.ffn_up = ffn_up;
    layer.ffn_up_b = ffn_up_b;
    layer.ffn_down = ffn_down;
    layer.ffn_down_b = ffn_down_b;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama.llama_model_repr = undefined;
    model.type = 0;
    model.arch = .LLM_ARCH_BLOOM;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = tok_norm;
    model.tok_norm_b = tok_norm_b;
    model.output_norm = output_norm;
    model.output_norm_b = output_norm_b;
    model.output = output;
    model.output_b = null;
    model.output_norm_enc = null;
    model.layers = &layers;

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_BLOOM,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = null,
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llama.llama_model_build_graph(&model, params);
    try std.testing.expect(res.t_logits != null);
    try std.testing.expect(res.t_embd != null);
}
