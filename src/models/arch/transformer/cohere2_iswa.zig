//
// Notes:
// - Minimal graph-construction port using the common `graph.build_*` helpers.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_cohere2_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);

    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;

    const f_logit_scale: f32 = hparams.f_logit_scale;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_attn: ?*anyopaque = null; // KV-cache wiring not modelled here
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        // norm
        cur = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_norm", il_i);
        var ffn_inp = cur;

        // self-attention
        {
            // rope freq factors for large context
            const rope_factors = model.get_rope_factors(&base.hparams, &base.cparams, il_i);

            // compute Q K V and optionally RoPE them
            var Qcur = try ctx0.build_lora_mm(layer.wq, cur);
            base.cb(Qcur, "Qcur", il_i);
            if (layer.bq) |bq| Qcur = ggml.ggml_add(ctx0, Qcur, bq);

            var Kcur = try ctx0.build_lora_mm(layer.wk, cur);
            base.cb(Kcur, "Kcur", il_i);
            if (layer.bk) |bk| Kcur = ggml.ggml_add(ctx0, Kcur, bk);

            var Vcur = try ctx0.build_lora_mm(layer.wv, cur);
            base.cb(Vcur, "Vcur", il_i);
            if (layer.bv) |bv| Vcur = ggml.ggml_add(ctx0, Vcur, bv);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            // Apply RoPE only when model hparams indicate SWA for this layer
            if (hparams.is_swa(@as(u32, @intCast(il)))) {
                Qcur = try ctx0.rope_ext(
                    Qcur,
                    inp_pos,
                    rope_factors,
                    @intCast(hparams.n_rot),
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
                    rope_factors,
                    @intCast(hparams.n_rot),
                    @intFromEnum(base.rope_type),
                    base.n_ctx_orig,
                    base.freq_base,
                    base.freq_scale,
                    base.ext_factor,
                    base.attn_factor,
                    base.beta_fast,
                    base.beta_slow,
                );
            }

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
                kq_scale,
                il_i,
            );
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpL = ggml.ggml_get_rows(ctx0, inpL, inp_out_ids.?);
            ffn_inp = ggml.ggml_get_rows(ctx0, ffn_inp, inp_out_ids.?);
        }

        const attn_out = cur;

        // feed-forward network
        {
            cur = graph.build_ffn_impl(
                base,
                ffn_inp,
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

        // add together residual + FFN + self-attention
        cur = ggml.ggml_add(ctx0, cur, inpL);
        cur = ggml.ggml_add(ctx0, cur, attn_out);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        // input for next layer
        inpL = cur;
    }

    cur = inpL;

    cur = graph.build_norm_impl(
        ctx0,
        cur,
        model.output_norm,
        null,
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

    if (f_logit_scale != 0.0) {
        cur = ggml.ggml_scale(ctx0, cur, f_logit_scale);
    }

    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("cohere2_iswa build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_cohere2_iswa = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_cohere2_iswa {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_cohere2_iswa{ .base = base };
        try build_cohere2_common(&self.base, m);
        return self;
    }
};

