// Refactor: moved Gemma3 builders from `src/models/gemma3.zig` -> `src/models/arch/transformer/gemma3.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
// - `template <bool iswa> struct llm_build_gemma3`
//
// Notes:
// - Vendor selects ISWA builder variant when `hparams.swa_type == LLAMA_SWA_TYPE_STANDARD`.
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

fn build_gemma3_common(base: *llm_graph_context, model: *llama_model_repr, comptime iswa: bool) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_k);

    if (n_embd_head != @as(i64, @intCast(hparams.n_rot))) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // Vendor note: do not normalize weights for raw embeddings input.
    if (base.ubatch.token != null) {
        inpL = ggml.ggml_scale(ctx0, inpL, @sqrt(@as(f32, @floatFromInt(base.n_embd))));
        base.cb(inpL, "inp_scaled", -1);
    }

    const inp_pos = graph.build_inp_pos_impl(base);

    // TODO: causal == true correctness in vendor; keep the placeholder.
    const inp_attn: ?*anyopaque = null;

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        const freq_base_l: f32 = if (iswa) model.get_rope_freq_base(&hparams, &base.cparams, il_i) else base.freq_base;
        const freq_scale_l: f32 = if (iswa) model.get_rope_freq_scale(&hparams, &base.cparams, il_i) else base.freq_scale;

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
            var Qcur = try ctx0.build_lora_mm(layer.wq, cur);
            var Kcur = try ctx0.build_lora_mm(layer.wk, cur);
            const Vcur_raw = try ctx0.build_lora_mm(layer.wv, cur);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            const Vcur = ggml.ggml_reshape_3d(ctx0, Vcur_raw, n_embd_head, base.n_head_kv, base.n_tokens);

            Qcur = graph.build_norm_impl(
                ctx0,
                Qcur,
                layer.attn_q_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(Qcur, "Qcur_normed", il_i);

            Qcur = try ctx0.rope_ext(
                Qcur,
                inp_pos,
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

            Kcur = graph.build_norm_impl(
                ctx0,
                Kcur,
                layer.attn_k_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(Kcur, "Kcur_normed", il_i);

            Kcur = try ctx0.rope_ext(
                Kcur,
                inp_pos,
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

            base.cb(Qcur, "Qcur", il_i);
            base.cb(Kcur, "Kcur", il_i);
            base.cb(Vcur, "Vcur", il_i);

            Qcur = ggml.ggml_scale(ctx0, Qcur, hparams.f_attention_scale);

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
                1.0,
                il_i,
            );
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpL = ggml.ggml_get_rows(ctx0, inpL, inp_out_ids.?);
        }

        cur = graph.build_norm_impl(
            ctx0,
            cur,
            layer.attn_post_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "attn_post_norm", il_i);

        const sa_out = ggml.ggml_add(ctx0, cur, inpL);
        base.cb(sa_out, "sa_out", il_i);

        cur = graph.build_norm_impl(
            ctx0,
            sa_out,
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
            @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU),
            @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
            il_i,
        );
        base.cb(cur, "ffn_out", il_i);

        cur = graph.build_norm_impl(
            ctx0,
            cur,
            layer.ffn_post_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            -1,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(cur, "ffn_post_norm", il_i);

        cur = ggml.ggml_add(ctx0, cur, sa_out);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    cur = inpL;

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

    cur = try ctx0.build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0) {
        cur = ggml.ggml_scale(ctx0, cur, 1.0 / hparams.f_final_logit_softcapping);
        cur = ggml.ggml_tanh(ctx0, cur);
        cur = ggml.ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("gemma3 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_gemma3 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_gemma3 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_gemma3{ .base = base };
        try build_gemma3_common(&self.base, m, false);
        return self;
    }
};

pub const llm_build_gemma3_iswa = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_gemma3_iswa {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_gemma3_iswa{ .base = base };
        try build_gemma3_common(&self.base, m, true);
        return self;
    }
};

fn test_build_gemma3_variant(comptime iswa: bool) !void {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 1024);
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
        .max_nodes = 1024,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_attention_scale = 1.0;
    hparams.f_final_logit_softcapping = 1.0;

    // Vendor selection uses LLAMA_SWA_TYPE_STANDARD for ISWA.
    hparams.swa_type = if (iswa) 1 else 0;
    hparams.rope_freq_base_train_swa = 10000.0;
    hparams.rope_freq_scale_train_swa = 1.0;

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
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const out_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.attn_post_norm = attn_post_norm;
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_post_norm = ffn_post_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_GEMMA3;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = out_norm;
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
        .arch = .LLM_ARCH_GEMMA3,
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

test "gemma3 builder: builds tiny graph" {
    try test_build_gemma3_variant(false);
}

test "gemma3 iswa builder: builds tiny graph" {
    try test_build_gemma3_variant(true);
}
