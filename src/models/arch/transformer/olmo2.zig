// Ported from vendor/llama.cpp/src/models/olmo2.cpp: `llm_build_olmo2<false>` / `llm_build_olmo2<true>`
//
// Notes:
// - Vendor selects ISWA variant when `hparams.swa_type != LLAMA_SWA_TYPE_NONE`.
// - Per-layer SWA (`hparams.is_swa(il)`) switches RoPE scaling parameters.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_olmo2_common(base: *llm_graph_context, model: *llama_model_repr, comptime iswa: bool) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = base.n_embd_head_v;
    if (n_embd_head != base.n_embd_head_k) return BuildError.InvalidArgument;
    if (n_embd_head != base.n_rot) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    // ISWA vs non-ISWA attention inputs are currently not differentiated in the
    // Zig attention implementation (`graph.build_attn_impl` ignores `inp`).
    _ = iswa;
    const inp_attn: ?*anyopaque = null;

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        var cur = inpL;

        // self_attention
        {
            var Qcur = try ctx0.build_lora_mm(layer.wq orelse return BuildError.MissingTensor, cur);
            base.cb(Qcur, "Qcur", il_i);

            var Kcur = try ctx0.build_lora_mm(layer.wk orelse return BuildError.MissingTensor, cur);
            base.cb(Kcur, "Kcur", il_i);

            var Vcur = try ctx0.build_lora_mm(layer.wv orelse return BuildError.MissingTensor, cur);
            base.cb(Vcur, "Vcur", il_i);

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

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

            const is_swa_layer: bool = base.hparams.is_swa(@intCast(il));

            if (is_swa_layer) {
                Qcur = try ctx0.rope_ext(
                    Qcur,
                    inp_pos,
                    null,
                    @intCast(base.n_rot),
                    @intFromEnum(base.rope_type),
                    base.n_ctx_orig,
                    base.freq_base,
                    1.0,
                    0.0,
                    1.0,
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
                    1.0,
                    0.0,
                    1.0,
                    base.beta_fast,
                    base.beta_slow,
                );
            } else {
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
            }

            base.cb(Qcur, "Qcur", il_i);
            base.cb(Kcur, "Kcur", il_i);
            base.cb(Vcur, "Vcur", il_i);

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

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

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
        base.cb(cur, "ffn_post_norm", -1);

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);
        base.cb(cur, "ffn_out", il_i);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    var cur = inpL;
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

    cur = try ctx0.build_lora_mm(model.output.?, cur);
    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch return BuildError.InitFailed;
}

pub const llm_build_olmo2 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_olmo2 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_olmo2{ .base = base };
        try build_olmo2_common(&self.base, m, false);
        return self;
    }
};

pub const llm_build_olmo2_iswa = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_olmo2_iswa {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_olmo2_iswa{ .base = base };
        try build_olmo2_common(&self.base, m, true);
        return self;
    }
};

test "olmo2 builder: builds tiny graph" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 4096);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &cgraph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 4096,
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
    hparams.f_norm_rms_eps = 1e-6;
    hparams.swa_layers[0] = false;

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
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ffn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;

    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.attn_post_norm = attn_post_norm;

    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;
    layer.ffn_post_norm = ffn_post_norm;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_OLMO2;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = output_norm;
    model.output_norm_b = null;
    model.output_norm_enc = null;
    model.layers = layers[0..];
    model.output = output;
    model.output_b = null;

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
        .arch = .LLM_ARCH_OLMO2,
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
    try std.testing.expect(res.t_logits != null);
}
