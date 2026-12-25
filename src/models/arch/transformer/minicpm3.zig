// Notes:
// - Minimal graph-construction port.
// - Matches vendor's parameterized residual scaling and LM-head scaling.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

fn rowSize(t: ggml.ggml_type, ne0: i64) usize {
    return ggml.ggml_type.row_size(t, ne0);
}

fn build_minicpm3_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    // TODO (vendor): if the model varies, these parameters need to be read from the model
    const n_embd_base: f32 = 256.0;
    const scale_embd: f32 = 12.0;
    const scale_depth: f32 = 1.4;

    const n_embd_head_qk_rope: i64 = @intCast(hparams.n_rot);
    const n_embd_head_qk_nope: i64 = @as(i64, @intCast(hparams.n_embd_head_k)) - @as(i64, @intCast(hparams.n_rot));
    const kv_lora_rank: i64 = @intCast(hparams.n_lora_kv);

    if (kv_lora_rank <= 0) return BuildError.InvalidArgument;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output_norm == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // scale the input embeddings
    inpL = ggml.ggml_scale(ctx0, inpL, scale_embd);
    base.cb(inpL, "inp_scaled", -1);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const inp_attn: ?*anyopaque = null;

    const kq_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(@as(i64, @intCast(hparams.n_embd_head_k)))));

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        var inpSA = inpL;

        const rope_factors = model.get_rope_factors(&base.hparams, &base.cparams, il_i);

        var cur = graph.build_norm_impl(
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

        // self_attention
        {
            const wq_a = layer.wq_a orelse return BuildError.MissingTensor;
            const wq_b = layer.wq_b orelse return BuildError.MissingTensor;
            const wkv_a_mqa = layer.wkv_a_mqa orelse return BuildError.MissingTensor;
            const wkv_b = layer.wkv_b orelse return BuildError.MissingTensor;

            // q = mul_mat(wq_a, cur)
            var q = ggml.ggml_mul_mat(ctx0, wq_a, cur);
            base.cb(q, "q", il_i);

            q = graph.build_norm_impl(
                ctx0,
                q,
                layer.attn_q_a_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(q, "q", il_i);

            // q = mul_mat(wq_b, q)
            q = ggml.ggml_mul_mat(ctx0, wq_b, q);
            base.cb(q, "q", il_i);

            const q_nb1 = rowSize(q.*.type_, @intCast(hparams.n_embd_head_k));
            const q_nb2 = rowSize(q.*.type_, @as(i64, @intCast(hparams.n_embd_head_k)) * base.n_head);

            const q_nope = ggml.ggml_view_3d(
                ctx0,
                q,
                n_embd_head_qk_nope,
                base.n_head,
                base.n_tokens,
                q_nb1,
                q_nb2,
                0,
            );
            base.cb(q_nope, "q_nope", il_i);

            const q_pe = ggml.ggml_view_3d(
                ctx0,
                q,
                n_embd_head_qk_rope,
                base.n_head,
                base.n_tokens,
                q_nb1,
                q_nb2,
                rowSize(q.*.type_, n_embd_head_qk_nope),
            );
            base.cb(q_pe, "q_pe", il_i);

            // kv_pe_compresseed = mul_mat(wkv_a_mqa, cur)
            const kv_pe_compresseed = ggml.ggml_mul_mat(ctx0, wkv_a_mqa, cur);
            base.cb(kv_pe_compresseed, "kv_pe_compresseed", il_i);

            var kv_compressed = ggml.ggml_view_2d(ctx0, kv_pe_compresseed, kv_lora_rank, base.n_tokens, kv_pe_compresseed.*.strides[1], 0);
            base.cb(kv_compressed, "kv_compressed", il_i);

            var k_pe = ggml.ggml_view_3d(
                ctx0,
                kv_pe_compresseed,
                n_embd_head_qk_rope,
                1,
                base.n_tokens,
                kv_pe_compresseed.*.strides[1],
                kv_pe_compresseed.*.strides[1],
                rowSize(kv_pe_compresseed.*.type_, kv_lora_rank),
            );
            base.cb(k_pe, "k_pe", il_i);

            kv_compressed = graph.build_norm_impl(
                ctx0,
                kv_compressed,
                layer.attn_kv_a_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(kv_compressed, "kv_compressed", il_i);

            const kv = ggml.ggml_mul_mat(ctx0, wkv_b, kv_compressed);
            base.cb(kv, "kv", il_i);

            const kv_stride1 = rowSize(kv.*.type_, n_embd_head_qk_nope + @as(i64, @intCast(hparams.n_embd_head_v)));
            const kv_stride2 = rowSize(kv.*.type_, (n_embd_head_qk_nope + @as(i64, @intCast(hparams.n_embd_head_v))) * base.n_head);

            const k_nope = ggml.ggml_view_3d(ctx0, kv, n_embd_head_qk_nope, base.n_head, base.n_tokens, kv_stride1, kv_stride2, 0);
            base.cb(k_nope, "k_nope", il_i);

            var v_states = ggml.ggml_view_3d(
                ctx0,
                kv,
                @intCast(hparams.n_embd_head_v),
                base.n_head,
                base.n_tokens,
                kv_stride1,
                kv_stride2,
                rowSize(kv.*.type_, n_embd_head_qk_nope),
            );
            base.cb(v_states, "v_states", il_i);

            v_states = ggml.ggml_cont(ctx0, v_states);
            base.cb(v_states, "v_states", il_i);

            const q_pe_rope = try ctx0.rope_ext(
                q_pe,
                inp_pos,
                rope_factors,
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
            base.cb(q_pe_rope, "q_pe", il_i);

            k_pe = try ctx0.rope_ext(
                k_pe,
                inp_pos,
                rope_factors,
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
            base.cb(k_pe, "k_pe", il_i);

            const q_states = ggml.ggml_concat(ctx0, q_nope, q_pe_rope, 0);
            base.cb(q_states, "q_states", il_i);

            const k_pe_rep = ggml.ggml_repeat(ctx0, k_pe, q_pe_rope);
            const k_states = ggml.ggml_concat(ctx0, k_nope, k_pe_rep, 0);
            base.cb(k_states, "k_states", il_i);

            cur = graph.build_attn_impl(
                base,
                inp_attn,
                layer.wo,
                null,
                q_states,
                k_states,
                v_states,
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

        const scale_res: f32 = scale_depth / std.math.sqrt(@as(f32, @floatFromInt(base.n_layer)));
        cur = ggml.ggml_scale(ctx0, cur, scale_res);
        base.cb(cur, "hidden_scaled", il_i);

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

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
            @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SILU),
            @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
            il_i,
        );
        base.cb(cur, "ffn_out", il_i);

        cur = ggml.ggml_scale(ctx0, cur, scale_res);
        base.cb(cur, "hidden_scaled_ffn", il_i);

        cur = ggml.ggml_add(ctx0, cur, ffn_inp);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    var cur = graph.build_norm_impl(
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

    const scale_lmhead: f32 = n_embd_base / @as(f32, @floatFromInt(base.n_embd));
    cur = ggml.ggml_scale(ctx0, cur, scale_lmhead);
    base.cb(cur, "lmhead_scaling", -1);

    cur = try ctx0.build_lora_mm(model.output.?, cur);
    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("minicpm3 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_minicpm3 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_minicpm3 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_minicpm3{ .base = base };
        try build_minicpm3_common(&self.base, m);
        return self;
    }
};

test "minicpm3 builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 64 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 8192);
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
        .max_nodes = 8192,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 8;
    hparams.n_embd_head_v = 8;
    hparams.n_head_arr[0] = 1;
    hparams.n_head_kv_arr[0] = 1;
    hparams.f_norm_eps = 1e-5;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.n_lora_kv = 4;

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
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const attn_q_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    const attn_kv_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);

    const q_rank: i64 = 4;
    const kv_rank: i64 = 4;

    const wq_a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, q_rank);
    const wq_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, q_rank, @as(i64, @intCast(hparams.n_embd_head_k)) * @as(i64, @intCast(hparams.n_head_arr[0])));

    const wkv_a_mqa = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, kv_rank + @as(i64, @intCast(hparams.n_rot)));
    const wkv_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, kv_rank, @as(i64, @intCast(hparams.n_head_arr[0])) * (4 + @as(i64, @intCast(hparams.n_embd_head_v))));

    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, 16);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_q_a_norm = attn_q_a_norm;
    layer.attn_kv_a_norm = attn_kv_a_norm;
    layer.wq_a = wq_a;
    layer.wq_b = wq_b;
    layer.wkv_a_mqa = wkv_a_mqa;
    layer.wkv_b = wkv_b;
    layer.wo = wo;

    layer.ffn_norm = ffn_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_MINICPM3;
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
        .arch = .LLM_ARCH_MINICPM3,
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
