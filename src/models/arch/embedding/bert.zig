// Ported from vendor/llama.cpp/src/models/bert.cpp: `llm_build_bert`
//
// BERT-family graph builder (encoder-only / embeddings output).
//
// Notes:
// - This builder produces `res.t_embd` and does not produce logits.
// - Attention masking inputs are not yet wired in the shared Zig attention helper.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_bert_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = base.n_embd_head_v;
    // Note: `llm_graph_context_init` stores `n_embd_v_gqa = n_embd_head_v`.
    // For view offsets we need the per-group K/V dimension.
    const n_embd_gqa: i64 = n_embd_head * base.n_head_kv;

    if (n_embd_head != base.n_embd_head_k) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;

    var inp_pos: ?*ggml.ggml_tensor = null;
    if (model.arch != .LLM_ARCH_JINA_BERT_V2) {
        inp_pos = graph.build_inp_pos_impl(base);
    }

    // construct input embeddings (token, type, position)
    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // token types are hardcoded to zero ("Sentence A")
    if (model.type_embd) |type_embd| {
        const type_row0 = ggml.ggml_view_2d(ctx0, type_embd, base.n_embd, 1, type_embd.*.strides[1], 0);
        inpL = ggml.ggml_add(ctx0, inpL, type_row0);
    }

    if (model.arch == .LLM_ARCH_BERT) {
        const pos_embd = model.pos_embd orelse return BuildError.MissingTensor;
        const pos = inp_pos orelse return BuildError.MissingTensor;
        inpL = ggml.ggml_add(ctx0, ggml.ggml_get_rows(ctx0, pos_embd, pos), inpL);
    }

    base.cb(inpL, "inp_embd", -1);

    // embed layer norm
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

    // No-cache attention input (not currently used by build_attn_impl).
    const inp_attn: ?*anyopaque = null;

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var cur = inpL;

        // self-attention
        {
            var Qcur: *ggml.ggml_tensor = undefined;
            var Kcur: *ggml.ggml_tensor = undefined;
            var Vcur: *ggml.ggml_tensor = undefined;

            if (layer.wqkv) |wqkv| {
                cur = try ctx0.build_lora_mm(wqkv, cur);
                base.cb(cur, "wqkv", il_i);

                if (layer.bqkv) |bqkv| {
                    cur = ggml.ggml_add(ctx0, cur, bqkv);
                    base.cb(cur, "bqkv", il_i);
                }

                const n_embd: i64 = base.n_embd;
                const nb1: usize = @as(usize, @intCast(n_embd_head)) * @sizeOf(f32);
                const nb2: usize = cur.*.strides[1];

                const off_q: usize = 0;
                const off_k: usize = @as(usize, @intCast(n_embd)) * @sizeOf(f32);
                const off_v: usize = @as(usize, @intCast(n_embd + n_embd_gqa)) * @sizeOf(f32);

                Qcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head, base.n_tokens, nb1, nb2, off_q);
                Kcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_k);
                Vcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_v);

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
                base.cb(cur, "kqv_out", il_i);
            } else {
                const wq = layer.wq orelse return BuildError.MissingTensor;
                const wk = layer.wk orelse return BuildError.MissingTensor;
                const wv = layer.wv orelse return BuildError.MissingTensor;
                const wo = layer.wo orelse return BuildError.MissingTensor;

                Qcur = try ctx0.build_lora_mm(wq, cur);
                if (layer.bq) |bq| Qcur = ggml.ggml_add(ctx0, Qcur, bq);

                Kcur = try ctx0.build_lora_mm(wk, cur);
                if (layer.bk) |bk| Kcur = ggml.ggml_add(ctx0, Kcur, bk);

                var Vcur_raw = try ctx0.build_lora_mm(wv, cur);
                if (layer.bv) |bv| Vcur_raw = ggml.ggml_add(ctx0, Vcur_raw, bv);

                Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
                Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
                const Vcur3 = ggml.ggml_reshape_3d(ctx0, Vcur_raw, n_embd_head, base.n_head_kv, base.n_tokens);

                if (layer.attn_q_norm != null) {
                    Qcur = ggml.ggml_reshape_2d(ctx0, Qcur, n_embd_head * base.n_head, base.n_tokens);
                    Qcur = graph.build_norm_impl(
                        ctx0,
                        Qcur,
                        layer.attn_q_norm,
                        layer.attn_q_norm_b,
                        @intFromEnum(llama.llm_norm_type.LLM_NORM),
                        il_i,
                        hparams.n_norm_groups,
                        hparams.f_norm_group_eps,
                        hparams.f_norm_eps,
                        hparams.f_norm_rms_eps,
                    );
                    Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
                }

                if (layer.attn_k_norm != null) {
                    Kcur = ggml.ggml_reshape_2d(ctx0, Kcur, n_embd_head * base.n_head_kv, base.n_tokens);
                    Kcur = graph.build_norm_impl(
                        ctx0,
                        Kcur,
                        layer.attn_k_norm,
                        layer.attn_k_norm_b,
                        @intFromEnum(llama.llm_norm_type.LLM_NORM),
                        il_i,
                        hparams.n_norm_groups,
                        hparams.f_norm_group_eps,
                        hparams.f_norm_eps,
                        hparams.f_norm_rms_eps,
                    );
                    Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
                }

                // RoPE
                if (model.arch == .LLM_ARCH_NOMIC_BERT or model.arch == .LLM_ARCH_NOMIC_BERT_MOE or model.arch == .LLM_ARCH_JINA_BERT_V3) {
                    const pos = inp_pos orelse return BuildError.MissingTensor;

                    const freq_base_l = model.get_rope_freq_base(&hparams, &base.cparams, il_i);
                    const freq_scale_l = model.get_rope_freq_scale(&hparams, &base.cparams, il_i);

                    Qcur = try ctx0.rope_ext(
                        Qcur,
                        pos,
                        null,
                        @intCast(base.n_rot),
                        @intFromEnum(base.rope_type),
                        base.n_ctx_orig,
                        freq_base_l,
                        freq_scale_l,
                        base.ext_factor,
                        base.attn_factor,
                        base.beta_fast,
                        base.beta_slow,
                    );

                    Kcur = try ctx0.rope_ext(
                        Kcur,
                        pos,
                        null,
                        @intCast(base.n_rot),
                        @intFromEnum(base.rope_type),
                        base.n_ctx_orig,
                        freq_base_l,
                        freq_scale_l,
                        base.ext_factor,
                        base.attn_factor,
                        base.beta_fast,
                        base.beta_slow,
                    );
                }

                base.cb(Qcur, "Qcur", il_i);
                base.cb(Kcur, "Kcur", il_i);
                base.cb(Vcur3, "Vcur", il_i);

                cur = graph.build_attn_impl(
                    base,
                    inp_attn,
                    wo,
                    layer.bo,
                    Qcur,
                    Kcur,
                    Vcur3,
                    null,
                    null,
                    null,
                    1.0 / @sqrt(@as(f32, @floatFromInt(n_embd_head))),
                    il_i,
                );
                base.cb(cur, "kqv_out", il_i);
            }
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpL = ggml.ggml_get_rows(ctx0, inpL, inp_out_ids.?);
        }

        // re-add the layer input
        cur = ggml.ggml_add(ctx0, cur, inpL);

        // attention layer norm
        cur = graph.build_norm_impl(
            ctx0,
            cur,
            layer.attn_out_norm,
            layer.attn_out_norm_b,
            @intFromEnum(llama.llm_norm_type.LLM_NORM),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );

        if (layer.attn_norm_2 != null) {
            cur = ggml.ggml_add(ctx0, cur, inpL);
            cur = graph.build_norm_impl(
                ctx0,
                cur,
                layer.attn_norm_2,
                layer.attn_norm_2_b,
                @intFromEnum(llama.llm_norm_type.LLM_NORM),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
        }

        const ffn_inp = cur;
        base.cb(ffn_inp, "ffn_inp", il_i);

        // feed-forward network
        if (hparams.moe_every_n_layers > 0 and @mod(il, @as(i64, @intCast(hparams.moe_every_n_layers))) == 1) {
            const gate_inp = layer.ffn_gate_inp orelse return BuildError.MissingTensor;
            const up_exps = layer.ffn_up_exps orelse return BuildError.MissingTensor;
            const down_exps = layer.ffn_down_exps orelse return BuildError.MissingTensor;

            cur = graph.build_moe_ffn_impl(
                base,
                cur,
                gate_inp,
                up_exps,
                null,
                down_exps,
                null,
                base.n_expert,
                base.n_expert_used,
                .LLM_FFN_GELU,
                false,
                false,
                0.0,
                llama.llama_expert_gating_func_type.LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il_i,
            );
            base.cb(cur, "ffn_moe_out", il_i);
        } else if (model.arch == .LLM_ARCH_BERT or model.arch == .LLM_ARCH_NOMIC_BERT_MOE or model.arch == .LLM_ARCH_JINA_BERT_V3) {
            const ffn_up = layer.ffn_up orelse return BuildError.MissingTensor;
            const ffn_down = layer.ffn_down orelse return BuildError.MissingTensor;

            cur = graph.build_ffn_impl(
                base,
                cur,
                ffn_up,
                layer.ffn_up_b,
                null,
                null,
                null,
                null,
                ffn_down,
                layer.ffn_down_b,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ),
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);
        } else if (model.arch == .LLM_ARCH_JINA_BERT_V2) {
            const ffn_up = layer.ffn_up orelse return BuildError.MissingTensor;
            const ffn_down = layer.ffn_down orelse return BuildError.MissingTensor;

            cur = graph.build_ffn_impl(
                base,
                cur,
                ffn_up,
                null,
                null,
                layer.ffn_gate,
                null,
                null,
                ffn_down,
                layer.ffn_down_b,
                null,
                null,
                if (layer.ffn_gate != null) @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU) else @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GEGLU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);
        } else {
            const ffn_up = layer.ffn_up orelse return BuildError.MissingTensor;
            const ffn_down = layer.ffn_down orelse return BuildError.MissingTensor;

            cur = graph.build_ffn_impl(
                base,
                cur,
                ffn_up,
                null,
                null,
                layer.ffn_gate,
                null,
                null,
                ffn_down,
                null,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SILU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);
        }

        // attentions bypass the intermediate layer
        cur = ggml.ggml_add(ctx0, cur, ffn_inp);

        // output layer norm
        cur = graph.build_norm_impl(
            ctx0,
            cur,
            layer.layer_out_norm,
            layer.layer_out_norm_b,
            @intFromEnum(llama.llm_norm_type.LLM_NORM),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );

        // input for next layer
        inpL = cur;
    }

    base.cb(inpL, "result_embd", -1);
    base.res.*.t_embd = inpL;

    base.gf.build_forward_expand(inpL) catch return BuildError.InitFailed;
}

// Ported from vendor/llama.cpp/src/models/bert.cpp: `struct llm_build_bert`
pub const llm_build_bert = struct {
    base: llm_graph_context,

    pub const InitError = error{ InvalidArgument, InitFailed } || BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_bert {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_bert{ .base = base };
        try build_bert_common(&self.base, m);
        return self;
    }
};

test "bert builder: builds tiny graph" {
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
    hparams.f_norm_eps = 1e-5;
    hparams.f_attention_scale = 1.0;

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
        .embeddings = true,
        .causal_attn = false,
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

    const vocab: i64 = 16;
    const n_embd: i64 = @intCast(hparams.n_embd);

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const pos_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);

    const tok_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const tok_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const n_embd_gqa: i64 = @as(i64, @intCast(hparams.n_embd_head_v)) * @as(i64, @intCast(hparams.n_head_kv_arr[0]));
    _ = n_embd_gqa;

    const wqkv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 3 * n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wqkv = wqkv;
    layer.wo = wo;
    layer.ffn_up = ffn_up;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_BERT;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = pos_embd;
    model.tok_norm = tok_norm;
    model.tok_norm_b = tok_norm_b;
    model.output_norm = null;
    model.output_norm_b = null;
    model.output = null;
    model.output_b = null;
    model.output_norm_enc = null;
    model.layers = layers[0..];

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
        .arch = .LLM_ARCH_BERT,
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
    try std.testing.expect(res.t_embd != null);
    try std.testing.expect(res.t_logits == null);
}
