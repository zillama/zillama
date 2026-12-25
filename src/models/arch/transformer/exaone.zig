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

fn build_exaone_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = base.n_embd_head_v;

    if (n_embd_head != base.n_embd_head_k) return BuildError.InvalidArgument;
    if (n_embd_head != base.n_rot) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    const inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_attn: ?*anyopaque = null;
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var inpL_out = inpL;
    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL_out;

        // Normalization
        var cur = graph.build_norm_impl(
            ctx0,
            inpL_out,
            layer.attn_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );

        // self-attention
        {
            var Qcur = try ctx0.build_lora_mm(layer.wq orelse return BuildError.MissingTensor, cur);
            if (layer.bq) |bq| {
                Qcur = ggml.ggml_add(ctx0, Qcur, bq);
            }

            var Kcur = try ctx0.build_lora_mm(layer.wk orelse return BuildError.MissingTensor, cur);
            if (layer.bk) |bk| {
                Kcur = ggml.ggml_add(ctx0, Kcur, bk);
            }

            var Vcur = try ctx0.build_lora_mm(layer.wv orelse return BuildError.MissingTensor, cur);
            if (layer.bv) |bv| {
                Vcur = ggml.ggml_add(ctx0, Vcur, bv);
            }

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            Qcur = try ctx0.rope_ext(
                Qcur,
                inp_pos,
                null,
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
                null,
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

            cur = graph.build_attn_impl(
                base,
                inp_attn,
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

        // feed-forward network
        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);

        var cur_ffn = graph.build_norm_impl(
            ctx0,
            ffn_inp,
            layer.ffn_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );

        cur_ffn = graph.build_ffn_impl(
            base,
            cur_ffn,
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

        cur_ffn = ggml.ggml_add(ctx0, cur_ffn, ffn_inp);

        cur_ffn = graph.build_cvec_impl(base, cur_ffn, il_i);

        // input for next layer
        inpL_out = cur_ffn;
    }

    var cur = graph.build_norm_impl(
        ctx0,
        inpL_out,
        model.output_norm,
        null,
        @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
        -1,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );

    // lm_head
    cur = try ctx0.build_lora_mm(model.output orelse return BuildError.MissingTensor, cur);

    base.res.*.t_embd = inpL_out;
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("exaone build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_exaone = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_exaone {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_exaone{ .base = base };
        try build_exaone_common(&self.base, m);
        return self;
    }
};
