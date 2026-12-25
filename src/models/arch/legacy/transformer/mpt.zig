// Refactor: moved `llm_build_mpt` from `src/models/mpt.zig` -> `src/models/arch/legacy/transformer/mpt.zig`
// Reason: keep older/less common architectures grouped under legacy while preserving full support.
// Diff: moved file + updated import paths only.
//
// Notes:
// - This is a minimal, CPU-oriented graph construction port.
// - Attention masking/KV-cache wiring is handled by shared helpers and may be incomplete.
// - All pointers in `llama_model_repr` are non-owning; the caller owns the model and all
//   referenced tensors for the duration of graph construction.

const std = @import("std");
const llama = @import("../../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_mpt_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);

    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) {
        return BuildError.InvalidArgument;
    }

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // Learned positional embeddings (optional for MPT).
    if (model.pos_embd) |pos_embd| {
        const inp_pos = graph.build_inp_pos_impl(base);
        const pos = ggml.ggml_get_rows(ctx0, pos_embd, inp_pos);
        base.cb(pos, "pos_embd", -1);

        inpL = ggml.ggml_add(ctx0, inpL, pos);
        base.cb(inpL, "inpL", -1);
    }

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        // Layer norm (LLM_NORM)
        const attn_norm = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            layer.attn_norm_b,
            0,
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(attn_norm, "attn_norm", il_i);

        // Self-attention (packed WQKV)
        {
            cur = try ctx0.build_lora_mm(layer.wqkv, attn_norm);
            base.cb(cur, "wqkv", il_i);

            if (layer.bqkv) |bqkv| {
                cur = ggml.ggml_add(ctx0, cur, bqkv);
                base.cb(cur, "bqkv", il_i);
            }

            if (hparams.f_clamp_kqv > 0.0) {
                cur = ggml.ggml_clamp(ctx0, cur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
                base.cb(cur, "wqkv_clamped", il_i);
            }

            const nb1: usize = @as(usize, @intCast(n_embd_head)) * @sizeOf(f32);
            const nb2: usize = cur.*.strides[1];

            const off_q: usize = @as(usize, @intCast(base.n_embd)) * @sizeOf(f32) * 0;
            const off_k: usize = @as(usize, @intCast(base.n_embd)) * @sizeOf(f32) * 1;
            // V starts after Q + K, where K has size `n_embd_k_gqa` (== n_embd_v_gqa for MPT).
            const off_v: usize = @as(usize, @intCast(base.n_embd + base.n_embd_k_gqa)) * @sizeOf(f32);

            var Qcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head, base.n_tokens, nb1, nb2, off_q);
            var Kcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_k);
            const Vcur = ggml.ggml_view_3d(ctx0, cur, n_embd_head, base.n_head_kv, base.n_tokens, nb1, nb2, off_v);

            // Optional Q/K layer norm
            if (layer.attn_q_norm != null) {
                const q2 = ggml.ggml_reshape_2d(ctx0, Qcur, n_embd_head * base.n_head, base.n_tokens);
                const k2 = ggml.ggml_reshape_2d(ctx0, Kcur, n_embd_head * base.n_head_kv, base.n_tokens);

                const qn = graph.build_norm_impl(
                    ctx0,
                    q2,
                    layer.attn_q_norm,
                    layer.attn_q_norm_b,
                    0,
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                const kn = graph.build_norm_impl(
                    ctx0,
                    k2,
                    layer.attn_k_norm,
                    layer.attn_k_norm_b,
                    0,
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );

                Qcur = ggml.ggml_reshape_3d(ctx0, qn, n_embd_head, base.n_head, base.n_tokens);
                Kcur = ggml.ggml_reshape_3d(ctx0, kn, n_embd_head, base.n_head_kv, base.n_tokens);
            }

            base.cb(Qcur, "Qcur", il_i);
            base.cb(Kcur, "Kcur", il_i);
            base.cb(Vcur, "Vcur", il_i);

            cur = graph.build_attn_impl(
                base,
                null,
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
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpL);
        base.cb(ffn_inp, "ffn_inp", il_i);

        // Feed-forward
        cur = graph.build_norm_impl(
            ctx0,
            ffn_inp,
            layer.ffn_norm,
            layer.ffn_norm_b,
            0,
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
            layer.ffn_act,
            @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_GELU),
            @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_SEQ),
            il_i,
        );
        base.cb(cur, "ffn_out", il_i);

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    cur = graph.build_norm_impl(
        ctx0,
        inpL,
        model.output_norm,
        model.output_norm_b,
        0,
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

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("mpt build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_mpt = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_mpt {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_mpt{ .base = base };
        try build_mpt_common(&self.base, m);
        return self;
    }
};

test "mpt builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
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
        .max_nodes = 512,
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
    hparams.f_clamp_kqv = 0.0;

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
    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    const n_head_kv: i64 = @intCast(hparams.n_head_kv_arr[0]);
    const n_embd_kv: i64 = n_embd_head * n_head_kv;
    const out_qkv: i64 = n_embd + 2 * n_embd_kv;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wqkv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, out_qkv);
    const bqkv = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, out_qkv);

    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const bo = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ff: i64 = 16;
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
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
    layer.ffn_act = null;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_MPT;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;

    model.output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    model.output_norm_b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    model.layers = layers[0..];
    model.output = output;
    model.output_b = null;
    model.output_norm_enc = null;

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
        .arch = .LLM_ARCH_MPT,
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
