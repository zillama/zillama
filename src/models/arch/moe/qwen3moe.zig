// Refactor: moved `llm_build_qwen3moe` from `src/models/qwen3moe.zig` -> `src/models/arch/moe/qwen3moe.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
//
// Notes:
// - This is a minimal, CPU-oriented graph construction port.
// - KV-cache wiring and masking are not yet implemented in the shared helpers.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn build_qwen3moe_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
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

        const gate_inp = layer.ffn_gate_inp orelse return BuildError.MissingTensor;
        const up_exps = layer.ffn_up_exps orelse return BuildError.MissingTensor;
        const gate_exps = layer.ffn_gate_exps orelse return BuildError.MissingTensor;
        const down_exps = layer.ffn_down_exps orelse return BuildError.MissingTensor;

        cur = graph.build_moe_ffn_impl(
            base,
            cur,
            gate_inp,
            up_exps,
            gate_exps,
            down_exps,
            null,
            base.n_expert,
            base.n_expert_used,
            .LLM_FFN_SILU,
            true, // norm_w
            false, // scale_w
            0.0,
            .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
            il_i,
        );
        base.cb(cur, "ffn_moe_out", il_i);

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
        std.log.warn("qwen3moe build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_qwen3moe = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_qwen3moe {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_qwen3moe{ .base = base };
        try build_qwen3moe_common(&self.base, m);
        return self;
    }
};

test "qwen3moe builder: builds tiny graph" {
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
    hparams.n_expert = 4;
    hparams.n_expert_used = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;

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

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), @intCast(hparams.n_embd));

    const n_expert: i64 = @intCast(hparams.n_expert);
    const ff: i64 = 16;

    const gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), n_expert);

    const up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff, n_expert);
    const gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff, n_expert);
    const down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd), n_expert);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.ffn_gate_inp = gate_inp;
    layer.ffn_up_exps = up_exps;
    layer.ffn_gate_exps = gate_exps;
    layer.ffn_down_exps = down_exps;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3MOE;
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
        .arch = .LLM_ARCH_QWEN3MOE,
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
