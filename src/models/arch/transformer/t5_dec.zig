// Minimal graph-only port using placeholders for encoder-cross inputs.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

// Minimal helper to create a cross encoder input placeholder when vendor helper
// isn't present. This creates an input tensor sized like [n_embd, n_tokens]
fn build_inp_cross_embd_impl(base: *llm_graph_context) *ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const n_embd: i64 = @intCast(base.hparams.n_embd);
    const n_out: i64 = @as(i64, @intCast(base.n_tokens));
    const embd = ggml.ggml_new_tensor_2d(ctx0, ggml.ggml_type.F32, n_embd, n_out);
    embd.set_input();
    return embd;
}

fn build_t5_dec_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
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

    const embd_enc = build_inp_cross_embd_impl(base);
    const n_outputs_enc: i64 = embd_enc.*.dims[1];

    const inp_attn_self: ?*anyopaque = null; // KV pipeline not modelled here
    const inp_attn_cross: ?*anyopaque = null;

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const dec_n_layer = @as(i64, @intCast(hparams.dec_n_layer));

    var il: i64 = 0;
    while (il < dec_n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        const inpSA = inpL;

        // norm
        cur = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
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

            var Kcur = try ctx0.build_lora_mm(layer.wk orelse return BuildError.MissingTensor, cur);
            base.cb(Kcur, "Kcur", il_i);

            var Vcur = try ctx0.build_lora_mm(layer.wv orelse return BuildError.MissingTensor, cur);
            base.cb(Vcur, "Vcur", il_i);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            const kq_b: ?*ggml.ggml_tensor = null; // pos-bias not implemented here

            cur = graph.build_attn_impl(
                base,
                inp_attn_self,
                layer.wo,
                layer.bo,
                Qcur,
                Kcur,
                Vcur,
                kq_b,
                null,
                null,
                1.0,
                il_i,
            );
            base.cb(cur, "kqv_out", il_i);
        }

        cur = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(cur, "cross_inp", il_i);

        var inpCA = cur;

        // norm (cross)
        cur = graph.build_norm_impl(
            ctx0,
            cur,
            layer.attn_norm_cross,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_norm_cross", il_i);

        // cross-attention
        {
            var Qcur = try ctx0.build_lora_mm(layer.wq_cross orelse return BuildError.MissingTensor, cur);
            base.cb(Qcur, "Qcur", il_i);

            var Kcur = try ctx0.build_lora_mm(layer.wk_cross orelse return BuildError.MissingTensor, embd_enc);
            base.cb(Kcur, "Kcur", il_i);

            var Vcur = try ctx0.build_lora_mm(layer.wv_cross orelse return BuildError.MissingTensor, embd_enc);
            base.cb(Vcur, "Vcur", il_i);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, n_outputs_enc);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, n_outputs_enc);

            cur = graph.build_attn_impl(
                base,
                inp_attn_cross,
                layer.wo_cross,
                null,
                Qcur,
                Kcur,
                Vcur,
                null,
                null,
                null,
                1.0,
                il_i,
            );
            base.cb(cur, "kqv_out", il_i);
        }

        if (il == dec_n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpCA = ggml.ggml_get_rows(ctx0, inpCA, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpCA);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // feed-forward
        {
            cur = graph.build_norm_impl(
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
            base.cb(cur, "ffn_norm", il_i);

            const has_gate = layer.ffn_gate != null;
            const ffn_op = if (has_gate) @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU) else @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_RELU);
            const ffn_gate = if (has_gate) @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR) else @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ);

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
                ffn_op,
                ffn_gate,
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);
        }

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);
        base.cb(cur, "ffn_out", il_i);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    cur = inpL;
    base.cb(cur, "result_embd", -1);

    cur = graph.build_norm_impl(
        ctx0,
        cur,
        model.output_norm,
        null,
        @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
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
        std.log.warn("t5_dec build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_t5_dec = struct {
    base: llm_graph_context,
    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_t5_dec {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_t5_dec{ .base = base };
        try build_t5_dec_common(&self.base, m);
        return self;
    }
};
