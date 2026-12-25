// Refactor: moved `llm_build_qwen3` from `src/models/qwen3.zig` -> `src/models/arch/transformer/qwen3.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
//
// Notes:
// - This is a minimal, CPU-oriented graph construction port.
// - KV-cache wiring is handled by `graph.build_attn_impl` when `gctx.mctx.kind` is
//   `.kv_cache`/`.hybrid` (via `SET_ROWS` updates into the per-layer cache).
// - Causal masking and RoPE `n_past`/`n_ctx` are runtime-dependent and are expected
//   to be patched by the scheduler (or by the CLI's `patchRuntimeOpParams`).

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

const kv_cache_mod = @import("../../../kv_cache.zig");

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_qwen3_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;
    if (n_embd_head != @as(i64, @intCast(hparams.n_rot))) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        cur = graph.build_norm_impl(
            ctx0,
            inpL,
            layer.attn_norm,
            null,
            1, // LLM_NORM_RMS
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
            base.cb(Qcur, "Qcur", il_i);

            var Kcur = try ctx0.build_lora_mm(layer.wk, cur);
            base.cb(Kcur, "Kcur", il_i);

            const Vcur_raw = try ctx0.build_lora_mm(layer.wv, cur);
            base.cb(Vcur_raw, "Vcur", il_i);

            Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, n_embd_head, base.n_head, base.n_tokens);
            Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
            const Vcur = ggml.ggml_reshape_3d(ctx0, Vcur_raw, n_embd_head, base.n_head_kv, base.n_tokens);

            Qcur = graph.build_norm_impl(
                ctx0,
                Qcur,
                layer.attn_q_norm,
                null,
                1, // LLM_NORM_RMS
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
                base.freq_base,
                base.freq_scale,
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
                1, // LLM_NORM_RMS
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
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

        cur = graph.build_norm_impl(
            ctx0,
            ffn_inp,
            layer.ffn_norm,
            null,
            1, // LLM_NORM_RMS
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
            layer.ffn_gate,
            layer.ffn_gate_b,
            null,
            layer.ffn_down,
            layer.ffn_down_b,
            null,
            null,
            @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SILU),
            @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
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
        null,
        1, // LLM_NORM_RMS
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
        std.log.warn("qwen3 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_qwen3 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_qwen3 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_qwen3{ .base = base };
        try build_qwen3_common(&self.base, m);
        return self;
    }
};

fn tensorHasAncestorOp(tensor_opt: ?*ggml.ggml_tensor, wanted: ggml.ggml_op, depth: usize) bool {
    const tensor = tensor_opt orelse return false;
    if (tensor.*.op == wanted) return true;
    if (depth == 0) return false;

    for (tensor.*.src[0..ggml.GGML_MAX_SRC]) |src| {
        if (tensorHasAncestorOp(src, wanted, depth - 1)) {
            return true;
        }
    }

    return false;
}

fn tensorHasAncestorUnaryOp(tensor_opt: ?*ggml.ggml_tensor, wanted: ggml.ggml_unary_op, depth: usize) bool {
    const tensor = tensor_opt orelse return false;
    if (tensor.*.op == .UNARY and tensor.*.op_params[0] == @intFromEnum(wanted)) return true;
    if (depth == 0) return false;

    for (tensor.*.src[0..ggml.GGML_MAX_SRC]) |src| {
        if (tensorHasAncestorUnaryOp(src, wanted, depth - 1)) {
            return true;
        }
    }

    return false;
}

test "qwen3 builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 4 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 256);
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
        .max_nodes = 256,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 16;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_head_arr[0] = 4;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_embedding_scale = 0.0;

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
    const n_embd_kv_gqa: i64 = @as(i64, @intCast(hparams.n_embd_head_k)) * @as(i64, @intCast(hparams.n_head_kv_arr[0]));

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd_kv_gqa);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd_kv_gqa);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;

    model.output_norm = null;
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
        .arch = .LLM_ARCH_QWEN3,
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

test "qwen3 builder: kv-cache path emits SET_ROWS" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 4 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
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
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_embedding_scale = 0.0;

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
    var pos = [_]i32{ 0, 1 };
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 2;
    ubatch.n_seq_tokens = 2;
    ubatch.n_seqs = 1;
    ubatch.token = &tokens[0];
    ubatch.pos = pos[0..].ptr;

    const vocab: i64 = 8;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd));

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = null;
    model.output_norm_b = null;
    model.layers = layers[0..];
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = output;

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    const head_dim: i64 = @intCast(hparams.n_embd_head_k);
    const n_layer: usize = @intCast(hparams.n_layer);
    const n_head_kv: i64 = @intCast(hparams.n_head_kv_arr[0]);
    const n_ctx: i64 = @intCast(cparams.n_ctx);

    var kv_cache = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, n_layer, n_ctx, head_dim, n_head_kv);
    defer kv_cache.deinit(allocator);

    var mctx_storage: llama.llama_memory_context_i_struct = .{ .kind = .kv_cache, .kv = @ptrCast(&kv_cache), .rs = null };
    const mctx: llama.llama_memory_context_i = &mctx_storage;

    var dummy_cross_storage: llama.llama_cross_struct = undefined;
    const dummy_cross: llama.llama_cross = &dummy_cross_storage;

    var alloc_copy = allocator;
    var cvec = llama.llama_adapter_cvec_init(&alloc_copy, 0, 0);
    defer llama.llama_adapter_cvec_deinit(&cvec);

    var loras = llama.llama_adapter_loras.init(allocator);
    defer loras.deinit();

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_QWEN3,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = &cvec,
        .loras = &loras,
        .mctx = mctx,
        .cross = dummy_cross,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llama.llama_model_build_graph(&model, params);
    try std.testing.expect(res.t_logits != null);

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var set_rows_count: usize = 0;
    var rope_count: usize = 0;
    var rms_norm_count: usize = 0;
    var qk_norm_mul_count: usize = 0;
    var rope_to_k_cache_count: usize = 0;
    var repeat_count: usize = 0;
    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .RMS_NORM => {
                rms_norm_count += 1;
            },
            .MUL => {
                const lhs = t.*.src[0];
                const rhs = t.*.src[1];
                const uses_q_norm = lhs == attn_q_norm or rhs == attn_q_norm;
                const uses_k_norm = lhs == attn_k_norm or rhs == attn_k_norm;
                if (uses_q_norm or uses_k_norm) {
                    qk_norm_mul_count += 1;
                }
            },
            .ROPE => {
                rope_count += 1;
            },
            .REPEAT => {
                repeat_count += 1;
            },
            .SET_ROWS => {
                set_rows_count += 1;

                if (tensorHasAncestorOp(t.*.src[0], .ROPE, 4)) {
                    rope_to_k_cache_count += 1;
                }
            },
            else => {},
        }
    }

    // One Qwen3 layer should update both K and V caches.
    try std.testing.expect(set_rows_count >= 2);
    try std.testing.expect(rope_count >= 2);
    try std.testing.expect(rms_norm_count >= 3);
    try std.testing.expect(qk_norm_mul_count >= 2);
    try std.testing.expect(rope_to_k_cache_count >= 1);
    try std.testing.expectEqual(@as(usize, 0), repeat_count);
}

test "qwen3 builder: kv-cache decode block threads cache attention into logits" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 4 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 512);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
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
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_embedding_scale = 0.0;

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

    var tokens = [_]i32{7};
    var pos = [_]i32{5};
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = 1;
    ubatch.token = &tokens[0];
    ubatch.pos = pos[0..].ptr;

    const vocab: i64 = 8;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));

    const ff: i64 = 16;
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd));
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.ffn_norm = ffn_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = output_norm;
    model.output_norm_b = null;
    model.layers = layers[0..];
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = output;

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    const head_dim: i64 = @intCast(hparams.n_embd_head_k);
    const n_layer: usize = @intCast(hparams.n_layer);
    const n_head_kv: i64 = @intCast(hparams.n_head_kv_arr[0]);
    const n_ctx: i64 = @intCast(cparams.n_ctx);

    var kv_cache = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, n_layer, n_ctx, head_dim, n_head_kv);
    defer kv_cache.deinit(allocator);

    var mctx_storage: llama.llama_memory_context_i_struct = .{ .kind = .kv_cache, .kv = @ptrCast(&kv_cache), .rs = null };
    const mctx: llama.llama_memory_context_i = &mctx_storage;

    var dummy_cross_storage: llama.llama_cross_struct = undefined;
    const dummy_cross: llama.llama_cross = &dummy_cross_storage;

    var alloc_copy = allocator;
    var cvec = llama.llama_adapter_cvec_init(&alloc_copy, 0, 0);
    defer llama.llama_adapter_cvec_deinit(&cvec);

    var loras = llama.llama_adapter_loras.init(allocator);
    defer loras.deinit();

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_QWEN3,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = &cvec,
        .loras = &loras,
        .mctx = mctx,
        .cross = dummy_cross,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llama.llama_model_build_graph(&model, params);
    try std.testing.expect(res.t_embd != null);
    try std.testing.expect(res.t_logits != null);
    try std.testing.expectEqual(@as(i64, vocab), res.t_logits.?.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 1), res.t_logits.?.*.dims[1]);

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var repeat_count: usize = 0;
    var set_rows_count: usize = 0;
    var diag_mask_count: usize = 0;
    var soft_max_count: usize = 0;
    var mul_mat_count: usize = 0;
    var rms_norm_count: usize = 0;
    var add_count: usize = 0;
    var silu_count: usize = 0;

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .REPEAT => repeat_count += 1,
            .SET_ROWS => set_rows_count += 1,
            .DIAG_MASK_INF => diag_mask_count += 1,
            .SOFT_MAX => soft_max_count += 1,
            .MUL_MAT => mul_mat_count += 1,
            .RMS_NORM => rms_norm_count += 1,
            .ADD => add_count += 1,
            .UNARY => if (t.*.op_params[0] == @intFromEnum(ggml.ggml_unary_op.SILU)) {
                silu_count += 1;
            },
            else => {},
        }
    }

    try std.testing.expectEqual(@as(usize, 0), repeat_count);
    try std.testing.expect(set_rows_count >= 2);
    try std.testing.expectEqual(@as(usize, 1), diag_mask_count);
    try std.testing.expectEqual(@as(usize, 1), soft_max_count);
    try std.testing.expect(mul_mat_count >= 7);
    try std.testing.expect(rms_norm_count >= 4);
    try std.testing.expect(add_count >= 2);
    try std.testing.expect(silu_count >= 1);

    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .SET_ROWS, 32));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .DIAG_MASK_INF, 32));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .SOFT_MAX, 32));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .RMS_NORM, 32));
    try std.testing.expect(tensorHasAncestorUnaryOp(res.t_logits, .SILU, 32));
}
