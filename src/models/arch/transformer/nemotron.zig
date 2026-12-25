// Minimal graph-construction port using `graph` helpers.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_nemotron_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);

    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_attn: ?*anyopaque = null; // KV-cache wiring not modelled here
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        // norm
        cur = graph.build_norm_impl(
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
            var Qcur = try ctx0.build_lora_mm(layer.wq orelse return BuildError.MissingTensor, cur);
            base.cb(Qcur, "Qcur", il_i);
            if (layer.bq) |bq| Qcur = ggml.ggml_add(ctx0, Qcur, bq);

            var Kcur = try ctx0.build_lora_mm(layer.wk orelse return BuildError.MissingTensor, cur);
            base.cb(Kcur, "Kcur", il_i);
            if (layer.bk) |bk| Kcur = ggml.ggml_add(ctx0, Kcur, bk);

            var Vcur = try ctx0.build_lora_mm(layer.wv orelse return BuildError.MissingTensor, cur);
            base.cb(Vcur, "Vcur", il_i);
            if (layer.bv) |bv| Vcur = ggml.ggml_add(ctx0, Vcur, bv);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            // Apply RoPE (vendor passes nullptr rope_factors)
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

            const kq_scale: f32 = if (hparams.f_attention_scale == 0.0) 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head))) else hparams.f_attention_scale;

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

        // feed-forward network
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
            @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_RELU_SQR),
            @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ),
            il_i,
        );

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);
        base.cb(cur, "ffn_out", il_i);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    cur = inpL;

    cur = graph.build_norm_impl(
        ctx0,
        cur,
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

    // lm_head
    cur = try ctx0.build_lora_mm(model.output orelse return BuildError.MissingTensor, cur);

    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("nemotron build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_nemotron = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_nemotron {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_nemotron{ .base = base };
        try build_nemotron_common(&self.base, m);
        return self;
    }
};
