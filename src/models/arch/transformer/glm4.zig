//
// Notes:
// - Minimal graph-construction port.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_glm4_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = base.n_embd_head_v;
    const n_embd_gqa: i64 = base.n_embd_v_gqa;

    if (n_embd_head != base.n_embd_head_k) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_attn: ?*anyopaque = null;
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var cur: *ggml.ggml_tensor = null;

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        // Pre-attention norm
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
            var Qcur: ?*ggml.ggml_tensor = null;
            var Kcur: ?*ggml.ggml_tensor = null;
            var Vcur: ?*ggml.ggml_tensor = null;

            if (layer.wqkv == null) {
                Qcur = try ctx0.build_lora_mm(layer.wq orelse return BuildError.MissingTensor, cur);
                if (layer.bq) |bq| Qcur = ggml.ggml_add(ctx0, Qcur, bq);
                Kcur = try ctx0.build_lora_mm(layer.wk orelse return BuildError.MissingTensor, cur);
                if (layer.bk) |bk| Kcur = ggml.ggml_add(ctx0, Kcur, bk);
                Vcur = try ctx0.build_lora_mm(layer.wv orelse return BuildError.MissingTensor, cur);
                if (layer.bv) |bv| Vcur = ggml.ggml_add(ctx0, Vcur, bv);
                Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
                Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
                Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);
            } else {
                cur = try ctx0.build_lora_mm(layer.wqkv orelse return BuildError.MissingTensor, cur);
                base.cb(cur, "wqkv", il_i);
                if (layer.bqkv) |bqkv| {
                    cur = ggml.ggml_add(ctx0, cur, bqkv);
                    base.cb(cur, "bqkv", il_i);
                }

                const nb1: usize = @as(usize, @intCast(n_embd_head)) * @sizeOf(f32);
                const nb2: usize = cur.*.strides[1];

                const off_q: usize = 0;
                const off_k: usize = @as(usize, @intCast(base.n_embd)) * @sizeOf(f32);
                const off_v: usize = @as(usize, @intCast(base.n_embd + n_embd_gqa)) * @sizeOf(f32);

                const Qv = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head, base.n_tokens, nb1, nb2, off_q);
                const Kv = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_k);
                const Vv = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_v);

                Qcur = Qv;
                Kcur = Kv;
                Vcur = Vv;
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
                null,
                Qcur,
                Kcur,
                Vcur,
                null,
                null,
                null,
                1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head))),
                il_i,
            );
        }
        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        // Post-attention norm (new!)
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
        base.cb(cur, "post_attn_norm", il_i);

        // Add the input (residual connection after post-attention norm)
        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // FF
        {
            // Pre-MLP norm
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

            // MLP
            cur = graph.build_ffn_impl(
                base,
                cur,
                layer.ffn_up,
                null,
                null,
                null,
                null,
                model.layers[il].ffn_gate,
                model.layers[il].ffn_down,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SWIGLU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ),
                il_i,
            );
            base.cb(cur, "ffn_out", il_i);

            // Post-MLP norm
            cur = graph.build_norm_impl(
                ctx0,
                cur,
                layer.ffn_post_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(cur, "post_mlp_norm", il_i);
        }
        // Add residual connection after post-MLP norm
        inpL = ggml.ggml_add(ctx0, cur, ffn_inp);
        base.cb(inpL, "l_out", il_i);
    }

    // Final norm
    cur = graph.build_norm_impl(
        ctx0,
        inpL,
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

    // Output projection
    cur = try ctx0.build_lora_mm(model.output.?, cur);

    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("glm4 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_glm4 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_glm4 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_glm4{ .base = base };
        try build_glm4_common(&self.base, m);
        return self;
    }
};

test "glm4 builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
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

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const post_attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const wqkv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 3 * n_embd);
    const bqkv = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 3 * n_embd);

    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_post_norm = post_attn_norm;
    layer.ffn_norm = ffn_norm;
    layer.ffn_post_norm = ffn_post_norm;

    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.wqkv = wqkv;
    layer.bqkv = bqkv;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_GLM4;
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
        .arch = .LLM_ARCH_GLM4,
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
