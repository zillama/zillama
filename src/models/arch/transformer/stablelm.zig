// Ported from vendor/llama.cpp/src/models/stablelm.cpp: `llm_build_stablelm`
//
// Notes:
// - KV-cache / attention masking inputs are not yet wired in the shared Zig attention helper.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_stablelm_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output_norm_b == null) return BuildError.MissingTensor;

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);

    // KV attention input (ignored by build_attn_impl currently).
    const inp_attn: ?*anyopaque = null;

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

        var inpSA = cur;

        // self-attention
        {
            var Qcur = try ctx0.build_lora_mm(layer.wq, cur);
            base.cb(Qcur, "Qcur", il_i);
            if (layer.bq != null) {
                Qcur = ggml.ggml_add(ctx0, Qcur, layer.bq.?);
                base.cb(Qcur, "Qcur", il_i);
            }

            var Kcur = try ctx0.build_lora_mm(layer.wk, cur);
            base.cb(Kcur, "Kcur", il_i);
            if (layer.bk != null) {
                Kcur = ggml.ggml_add(ctx0, Kcur, layer.bk.?);
                base.cb(Kcur, "Kcur", il_i);
            }

            var Vcur = try ctx0.build_lora_mm(layer.wv, cur);
            base.cb(Vcur, "Vcur", il_i);
            if (layer.bv != null) {
                Vcur = ggml.ggml_add(ctx0, Vcur, layer.bv.?);
                base.cb(Vcur, "Vcur", il_i);
            }

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            if (layer.attn_q_norm != null) {
                Qcur = graph.build_norm_impl(
                    ctx0,
                    Qcur,
                    layer.attn_q_norm,
                    null,
                    @intFromEnum(llama.llm_norm_type.LLM_NORM),
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                base.cb(Qcur, "Qcur", il_i);
            }

            if (layer.attn_k_norm != null) {
                Kcur = graph.build_norm_impl(
                    ctx0,
                    Kcur,
                    layer.attn_k_norm,
                    null,
                    @intFromEnum(llama.llm_norm_type.LLM_NORM),
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                base.cb(Kcur, "Kcur", il_i);
            }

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
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpL);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // feed-forward
        {
            if (layer.ffn_norm != null) {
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
            } else {
                // parallel residual
                cur = inpSA;
            }

            cur = graph.build_ffn_impl(
                base,
                cur,
                layer.ffn_up,
                null,
                null,
                layer.ffn_gate,
                null,
                null,
                layer.ffn_down,
                null,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SILU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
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

// Ported from vendor/llama.cpp/src/models/stablelm.cpp: `struct llm_build_stablelm`
pub const llm_build_stablelm = struct {
    base: llm_graph_context,

    pub const InitError = error{ InvalidArgument, InitFailed } || BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_stablelm {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_stablelm{ .base = base };
        try build_stablelm_common(&self.base, m);
        return self;
    }
};

test "stablelm builder: builds tiny graph" {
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
    hparams.n_rot = 4;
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

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_norm_b = attn_norm_b;
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_norm_b = ffn_norm_b;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama.llama_model_repr = undefined;
    model.type = 0;
    model.arch = .LLM_ARCH_STABLELM;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = output_norm;
    model.output_norm_b = output_norm_b;
    model.output = output;
    model.output_b = null;
    model.output_norm_enc = null;
    model.layers = &layers;

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_STABLELM,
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
