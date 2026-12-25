// Refactor: moved `llm_build_deepseek2` from `src/models/deepseek2.zig` -> `src/models/arch/moe/deepseek2.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
//
// Notes:
// - This is a minimal, CPU-oriented graph construction port.
// - Upstream passes `nullptr` for `rope_factors` in DeepSeek2.
// - Supports vendor attention temperature scaling input (`build_inp_attn_scale`).
// - Additionally supports per-layer RoPE factor tensors (rope_long/rope_short/rope_freqs)
//   via `llama_model_repr.get_rope_factors` even though vendor DeepSeek2 currently
//   passes `nullptr` for rope_factors.
// - All pointers in `llama_model_repr` are non-owning; the caller owns the model
//   and all referenced tensors for the duration of graph construction.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;
const kv_cache_mod = @import("../../../kv_cache.zig");

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor, Unsupported } || ggml.Error;

fn rowBytes(t: ggml.ggml_type, n: i64) usize {
    return @as(usize, @intCast(n)) * t.type_size();
}

fn build_attn_mla(
    base: *llm_graph_context,
    wo: ?*ggml.ggml_tensor,
    q_cur: *ggml.ggml_tensor,
    k_cur: *ggml.ggml_tensor,
    v_cur: *ggml.ggml_tensor,
    wv_b: ?*ggml.ggml_tensor,
    kq_scale: f32,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;

    // kq = K^T * Q
    var kq = ggml.ggml_mul_mat(ctx0, k_cur, q_cur);
    kq.mul_mat_set_prec(.F32);

    if (kq_scale != 1.0) {
        kq = ggml.ggml_scale(ctx0, kq, kq_scale);
    }

    // softmax
    kq = ggml.ggml_soft_max(ctx0, kq);

    // kqv = V * softmax(kq)
    const v_perm = ggml.ggml_permute(ctx0, v_cur, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ctx0, v_perm, kq);

    // [d, n_head, n_tokens] -> [d*n_head, n_tokens]
    var cur = ggml.ggml_permute(ctx0, kqv, 0, 2, 1, 3);
    const d = cur.*.dims[0];
    const n_tokens = cur.*.dims[1];
    const n_head = cur.*.dims[2];
    cur = ggml.ggml_cont_2d(ctx0, cur, d * n_head, n_tokens);

    // Decompress V (MLA) if provided.
    if (wv_b) |wv| {
        cur = try ctx0.build_lora_mm(wv, cur);
    }

    if (wo) |w| {
        cur = try ctx0.build_lora_mm(w, cur);
    }

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("deepseek2 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };

    return cur;
}

fn build_deepseek2_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    // lite variants include DeepSeek-V2-Lite, GigaChat3-10B-A1.8B
    const is_lite = (hparams.n_layer == 27 or hparams.n_layer == 26);
    const is_mla = (hparams.n_embd_head_k_mla != 0 and hparams.n_embd_head_v_mla != 0);

    // note: these are the actual head sizes you get when treating as MHA or after
    // "decompression" using wv_b for MLA
    const n_embd_head_k: i64 = if (is_mla) @intCast(hparams.n_embd_head_k_mla) else @intCast(hparams.n_embd_head_k);
    const n_embd_head_v: i64 = if (is_mla) @intCast(hparams.n_embd_head_v_mla) else @intCast(hparams.n_embd_head_v);

    const n_embd_head_qk_rope: i64 = @intCast(hparams.n_rot);
    const n_embd_head_qk_nope: i64 = n_embd_head_k - n_embd_head_qk_rope;

    const kv_lora_rank: i64 = @intCast(hparams.n_lora_kv);

    // We have to pre-scale kq_scale and attn_factor to make the YaRN RoPE work correctly.
    const inv_freq_scale: f32 = 1.0 / base.freq_scale;
    const log_term: f32 = @log(inv_freq_scale);

    const mscale: f32 = base.attn_factor * (1.0 + hparams.rope_yarn_log_mul * log_term);
    const kq_scale: f32 = (mscale * mscale) / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head_k)));
    const attn_factor_rope: f32 = 1.0 / (1.0 + 0.1 * log_term);

    var inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_attn_scale = graph.build_inp_attn_scale_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        const rope_factors = model.get_rope_factors(&base.hparams, &base.cparams, il_i);

        var inpSA = inpL;

        // RMS norm
        var cur = graph.build_norm_impl(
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

        // self_attention
        {
            var q: *ggml.ggml_tensor = undefined;
            if (!is_lite) {
                const wq_a = layer.wq_a orelse return BuildError.MissingTensor;
                q = ggml.ggml_mul_mat(ctx0, wq_a, cur);
                base.cb(q, "q", il_i);

                q = graph.build_norm_impl(
                    ctx0,
                    q,
                    layer.attn_q_a_norm,
                    null,
                    1, // LLM_NORM_RMS
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                base.cb(q, "q", il_i);

                const wq_b = layer.wq_b orelse return BuildError.MissingTensor;
                q = ggml.ggml_mul_mat(ctx0, wq_b, q);
                base.cb(q, "q", il_i);
            } else {
                const wq = layer.wq orelse return BuildError.MissingTensor;
                q = ggml.ggml_mul_mat(ctx0, wq, cur);
                base.cb(q, "q", il_i);
            }

            // split into {n_embd_head_qk_nope, n_head, n_tokens}
            var q_nope = ggml.ggml_view_3d(
                ctx0,
                q,
                n_embd_head_qk_nope,
                base.n_head,
                base.n_tokens,
                rowBytes(q.*.type_, n_embd_head_k),
                rowBytes(q.*.type_, n_embd_head_k) * @as(usize, @intCast(base.n_head)),
                0,
            );
            base.cb(q_nope, "q_nope", il_i);

            // and {n_embd_head_qk_rope, n_head, n_tokens}
            var q_pe = ggml.ggml_view_3d(
                ctx0,
                q,
                n_embd_head_qk_rope,
                base.n_head,
                base.n_tokens,
                rowBytes(q.*.type_, n_embd_head_k),
                rowBytes(q.*.type_, n_embd_head_k) * @as(usize, @intCast(base.n_head)),
                rowBytes(q.*.type_, n_embd_head_qk_nope),
            );
            base.cb(q_pe, "q_pe", il_i);

            const wkv_a_mqa = layer.wkv_a_mqa orelse return BuildError.MissingTensor;
            const kv_cmpr_pe = ggml.ggml_mul_mat(ctx0, wkv_a_mqa, cur);
            base.cb(kv_cmpr_pe, "kv_cmpr_pe", il_i);

            // split into {kv_lora_rank, n_tokens}
            var kv_cmpr = ggml.ggml_view_2d(
                ctx0,
                kv_cmpr_pe,
                kv_lora_rank,
                base.n_tokens,
                rowBytes(kv_cmpr_pe.*.type_, kv_lora_rank + n_embd_head_qk_rope),
                0,
            );
            base.cb(kv_cmpr, "kv_cmpr", il_i);

            // and {n_embd_head_qk_rope, 1, n_tokens}
            var k_pe = ggml.ggml_view_3d(
                ctx0,
                kv_cmpr_pe,
                n_embd_head_qk_rope,
                1,
                base.n_tokens,
                rowBytes(kv_cmpr_pe.*.type_, kv_lora_rank + n_embd_head_qk_rope),
                rowBytes(kv_cmpr_pe.*.type_, kv_lora_rank + n_embd_head_qk_rope),
                rowBytes(kv_cmpr_pe.*.type_, kv_lora_rank),
            );
            base.cb(k_pe, "k_pe", il_i);

            q_pe = try ctx0.rope_ext(
                q_pe,
                inp_pos,
                rope_factors,
                @intCast(base.n_rot),
                @intFromEnum(base.rope_type),
                base.n_ctx_orig,
                base.freq_base,
                base.freq_scale,
                base.ext_factor,
                attn_factor_rope,
                base.beta_fast,
                base.beta_slow,
            );
            base.cb(q_pe, "q_pe", il_i);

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
                attn_factor_rope,
                base.beta_fast,
                base.beta_slow,
            );
            base.cb(k_pe, "k_pe", il_i);

            kv_cmpr = graph.build_norm_impl(
                ctx0,
                kv_cmpr,
                layer.attn_kv_a_norm,
                null,
                1, // LLM_NORM_RMS
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            base.cb(kv_cmpr, "kv_cmpr", il_i);

            if (is_mla) {
                // {n_embd_head_qk_nope, n_tokens, n_head}
                q_nope = ggml.ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
                base.cb(q_nope, "q_nope_perm", il_i);

                const wk_b = layer.wk_b orelse return BuildError.MissingTensor;
                var q_nope_absorbed = ggml.ggml_mul_mat(ctx0, wk_b, q_nope);
                base.cb(q_nope_absorbed, "q_nope_absorbed", il_i);

                // {kv_lora_rank, n_head, n_tokens}
                q_nope_absorbed = ggml.ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
                base.cb(q_nope_absorbed, "q_nope_absorbed_perm", il_i);

                // {n_embd_head_qk_rope + kv_lora_rank, n_head, n_tokens}
                const Qcur = ggml.ggml_concat(ctx0, q_pe, q_nope_absorbed, 0);
                base.cb(Qcur, "Qcur", il_i);

                var Qcur_scaled = Qcur;
                if (inp_attn_scale) |s| {
                    // apply llama 4 temperature scaling
                    Qcur_scaled = ggml.ggml_mul(ctx0, Qcur_scaled, s);
                    base.cb(Qcur_scaled, "Qcur_attn_temp_scaled", il_i);
                }

                kv_cmpr = ggml.ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, base.n_tokens);
                base.cb(kv_cmpr, "kv_cmpr_reshape", il_i);

                // {n_embd_head_qk_rope + kv_lora_rank, 1, n_tokens}
                const Kcur = ggml.ggml_concat(ctx0, k_pe, kv_cmpr, 0);
                base.cb(Kcur, "Kcur", il_i);

                // {kv_lora_rank, 1, n_tokens}
                const Vcur = kv_cmpr;
                base.cb(Vcur, "Vcur", il_i);

                const wv_b = layer.wv_b orelse return BuildError.MissingTensor;

                cur = try build_attn_mla(base, layer.wo, Qcur_scaled, Kcur, Vcur, wv_b, kq_scale);
            } else {
                const wkv_b = layer.wkv_b orelse return BuildError.MissingTensor;
                const kv = ggml.ggml_mul_mat(ctx0, wkv_b, kv_cmpr);
                base.cb(kv, "kv", il_i);

                // split into {n_embd_head_qk_nope, n_head, n_tokens}
                const k_nope = ggml.ggml_view_3d(
                    ctx0,
                    kv,
                    n_embd_head_qk_nope,
                    base.n_head,
                    base.n_tokens,
                    rowBytes(kv.*.type_, n_embd_head_qk_nope + n_embd_head_v),
                    rowBytes(kv.*.type_, n_embd_head_qk_nope + n_embd_head_v) * @as(usize, @intCast(base.n_head)),
                    0,
                );
                base.cb(k_nope, "k_nope_view", il_i);

                var Vcur = ggml.ggml_view_3d(
                    ctx0,
                    kv,
                    n_embd_head_v,
                    base.n_head,
                    base.n_tokens,
                    rowBytes(kv.*.type_, n_embd_head_qk_nope + n_embd_head_v),
                    rowBytes(kv.*.type_, n_embd_head_qk_nope + n_embd_head_v) * @as(usize, @intCast(base.n_head)),
                    rowBytes(kv.*.type_, n_embd_head_qk_nope),
                );
                base.cb(Vcur, "Vcur_view", il_i);

                Vcur = ggml.ggml_cont(ctx0, Vcur);
                base.cb(Vcur, "Vcur_cont", il_i);

                const Qcur = ggml.ggml_concat(ctx0, q_pe, q_nope, 0);
                base.cb(Qcur, "Qcur", il_i);

                var Qcur_scaled = Qcur;
                if (inp_attn_scale) |s| {
                    // apply llama 4 temperature scaling
                    Qcur_scaled = ggml.ggml_mul(ctx0, Qcur_scaled, s);
                    base.cb(Qcur_scaled, "Qcur_attn_temp_scaled", il_i);
                }

                const k_pe_rep = ggml.ggml_repeat_4d(ctx0, k_pe, q_pe.*.dims[0], q_pe.*.dims[1], q_pe.*.dims[2], q_pe.*.dims[3]);
                const Kcur = ggml.ggml_concat(ctx0, k_pe_rep, k_nope, 0);
                base.cb(Kcur, "Kcur", il_i);

                cur = graph.build_attn_impl(
                    base,
                    null,
                    layer.wo,
                    null,
                    Qcur_scaled,
                    Kcur,
                    Vcur,
                    null,
                    null,
                    null,
                    kq_scale,
                    il_i,
                );
            }
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        const ffn_inp = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(ffn_inp, "ffn_inp", il_i);

        var ffn_cur = graph.build_norm_impl(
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
        base.cb(ffn_cur, "ffn_norm", il_i);

        if (@as(u32, @intCast(il)) < hparams.n_layer_dense_lead) {
            ffn_cur = graph.build_ffn_impl(
                base,
                ffn_cur,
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
            base.cb(ffn_cur, "ffn_out", il_i);
        } else {
            const gate_inp = layer.ffn_gate_inp orelse return BuildError.MissingTensor;
            const up_exps = layer.ffn_up_exps orelse return BuildError.MissingTensor;
            const gate_exps = layer.ffn_gate_exps orelse return BuildError.MissingTensor;
            const down_exps = layer.ffn_down_exps orelse return BuildError.MissingTensor;

            const moe_out = graph.build_moe_ffn_impl(
                base,
                ffn_cur,
                gate_inp,
                up_exps,
                gate_exps,
                down_exps,
                layer.ffn_exp_probs_b,
                base.n_expert,
                base.n_expert_used,
                .LLM_FFN_SILU,
                hparams.expert_weights_norm,
                true,
                hparams.expert_weights_scale,
                @enumFromInt(hparams.expert_gating_func),
                il_i,
            );
            base.cb(moe_out, "ffn_moe_out", il_i);

            const shexp_up = layer.ffn_up_shexp orelse return BuildError.MissingTensor;
            const shexp_gate = layer.ffn_gate_shexp orelse return BuildError.MissingTensor;
            const shexp_down = layer.ffn_down_shexp orelse return BuildError.MissingTensor;

            const ffn_shexp = graph.build_ffn_impl(
                base,
                ffn_cur,
                shexp_up,
                null,
                null,
                shexp_gate,
                null,
                null,
                shexp_down,
                null,
                null,
                null,
                @intFromEnum(llama.llm_ffn_op_type.LLM_FFN_SILU),
                @intFromEnum(llama.llm_ffn_gate_type.LLM_FFN_PAR),
                il_i,
            );
            base.cb(ffn_shexp, "ffn_shexp", il_i);

            ffn_cur = ggml.ggml_add(ctx0, moe_out, ffn_shexp);
            base.cb(ffn_cur, "ffn_out", il_i);
        }

        cur = ggml.ggml_add(ctx0, ffn_cur, ffn_inp);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    var out = graph.build_norm_impl(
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

    base.cb(out, "result_norm", -1);
    base.res.*.t_embd = out;

    out = ggml.ggml_mul_mat(ctx0, model.output.?, out);
    base.cb(out, "result_output", -1);
    base.res.*.t_logits = out;

    base.gf.build_forward_expand(out) catch |err| {
        std.log.warn("deepseek2 build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_deepseek2 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_deepseek2 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_deepseek2{ .base = base };
        try build_deepseek2_common(&self.base, m);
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

fn tensorUsesSource(tensor: *ggml.ggml_tensor, source: *ggml.ggml_tensor) bool {
    for (tensor.*.src[0..ggml.GGML_MAX_SRC]) |src| {
        if (src == source) {
            return true;
        }
    }

    return false;
}

test "deepseek2 builder: builds tiny graph (non-MLA)" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 4096);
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
        .max_nodes = 4096,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_layer_dense_lead = 0;
    hparams.n_rot = 2;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_embd_head_k_mla = 0;
    hparams.n_embd_head_v_mla = 0;
    hparams.n_lora_kv = 3;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.n_expert = 4;
    hparams.n_expert_used = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_attn_temp_scale = 0.0;
    hparams.rope_yarn_log_mul = 0.0;
    hparams.expert_gating_func = @intFromEnum(llama.llama_expert_gating_func_type.LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX);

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
    const n_ff: i64 = 16;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const q_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const kv_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_lora_kv));

    // q path (non-lite): wq_a -> norm -> wq_b
    const wq_a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wq_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    // kv compress + decompress
    const wkv_a_mqa = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @as(i64, @intCast(hparams.n_lora_kv)) + @as(i64, @intCast(hparams.n_rot)));
    const wkv_b = ggml.ggml_new_tensor_2d(
        ggml_ctx,
        .F32,
        @intCast(hparams.n_lora_kv),
        @as(i64, @intCast((hparams.n_embd_head_k - hparams.n_rot) + hparams.n_embd_head_v)) * @as(i64, @intCast(hparams.n_head_arr[0])),
    );

    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_expert));
    const up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_ff, n_embd, @intCast(hparams.n_expert));

    const up_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const gate_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const down_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.wq_a = wq_a;
    layer.attn_q_a_norm = q_a_norm;
    layer.wq_b = wq_b;
    layer.wkv_a_mqa = wkv_a_mqa;
    layer.attn_kv_a_norm = kv_a_norm;
    layer.wkv_b = wkv_b;
    layer.wo = wo;

    layer.ffn_norm = ffn_norm;
    layer.ffn_gate_inp = gate_inp;
    layer.ffn_up_exps = up_exps;
    layer.ffn_gate_exps = gate_exps;
    layer.ffn_down_exps = down_exps;

    layer.ffn_up_shexp = up_shexp;
    layer.ffn_gate_shexp = gate_shexp;
    layer.ffn_down_shexp = down_shexp;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_DEEPSEEK2;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;

    model.output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    model.output_norm_b = null;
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
        .arch = .LLM_ARCH_DEEPSEEK2,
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

test "deepseek2 builder: non-MLA kv-cache path repeats RoPE heads before SET_ROWS" {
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
        .t_rs_copy = null,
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
    hparams.n_layer_dense_lead = 0;
    hparams.n_rot = 2;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_embd_head_k_mla = 0;
    hparams.n_embd_head_v_mla = 0;
    hparams.n_lora_kv = 3;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.n_expert = 4;
    hparams.n_expert_used = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_attn_temp_scale = 0.0;
    hparams.rope_yarn_log_mul = 0.0;
    hparams.expert_gating_func = @intFromEnum(llama.llama_expert_gating_func_type.LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX);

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
    const n_embd: i64 = @intCast(hparams.n_embd);
    const n_ff: i64 = 16;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const q_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const kv_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_lora_kv));

    const wq_a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wq_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wkv_a_mqa = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @as(i64, @intCast(hparams.n_lora_kv)) + @as(i64, @intCast(hparams.n_rot)));
    const wkv_b = ggml.ggml_new_tensor_2d(
        ggml_ctx,
        .F32,
        @intCast(hparams.n_lora_kv),
        @as(i64, @intCast((hparams.n_embd_head_k - hparams.n_rot) + hparams.n_embd_head_v)) * @as(i64, @intCast(hparams.n_head_arr[0])),
    );
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_expert));
    const up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_ff, n_embd, @intCast(hparams.n_expert));
    const up_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const gate_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const down_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.wq_a = wq_a;
    layer.attn_q_a_norm = q_a_norm;
    layer.wq_b = wq_b;
    layer.wkv_a_mqa = wkv_a_mqa;
    layer.attn_kv_a_norm = kv_a_norm;
    layer.wkv_b = wkv_b;
    layer.wo = wo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_gate_inp = gate_inp;
    layer.ffn_up_exps = up_exps;
    layer.ffn_gate_exps = gate_exps;
    layer.ffn_down_exps = down_exps;
    layer.ffn_up_shexp = up_shexp;
    layer.ffn_gate_shexp = gate_shexp;
    layer.ffn_down_shexp = down_shexp;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_DEEPSEEK2;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    model.output_norm_b = null;
    model.layers = layers[0..];
    model.output = output;
    model.output_b = null;
    model.output_norm_enc = null;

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
        .arch = .LLM_ARCH_DEEPSEEK2,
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
    var repeat_count: usize = 0;
    var rope_to_k_cache_count: usize = 0;

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .ROPE => rope_count += 1,
            .REPEAT => repeat_count += 1,
            .SET_ROWS => {
                set_rows_count += 1;
                if (tensorHasAncestorOp(t.*.src[0], .ROPE, 5)) {
                    rope_to_k_cache_count += 1;
                }
            },
            else => {},
        }
    }

    try std.testing.expect(set_rows_count >= 2);
    try std.testing.expect(rope_count >= 2);
    try std.testing.expect(repeat_count >= 1);
    try std.testing.expect(rope_to_k_cache_count >= 1);
}

test "deepseek2 builder: MLA path uses absorbed wk_b and wv_b without repeat or SET_ROWS" {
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
        .t_rs_copy = null,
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
    hparams.n_layer_dense_lead = 0;
    hparams.n_rot = 2;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_embd_head_k_mla = 4;
    hparams.n_embd_head_v_mla = 4;
    hparams.n_lora_kv = 3;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.n_expert = 4;
    hparams.n_expert_used = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_attn_temp_scale = 0.0;
    hparams.rope_yarn_log_mul = 0.0;
    hparams.expert_gating_func = @intFromEnum(llama.llama_expert_gating_func_type.LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX);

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
    const n_embd: i64 = @intCast(hparams.n_embd);
    const n_ff: i64 = 16;
    const qk_nope_dim: i64 = @as(i64, @intCast(hparams.n_embd_head_k_mla - hparams.n_rot));
    const kv_rank: i64 = @intCast(hparams.n_lora_kv);
    const n_head: i64 = @intCast(hparams.n_head_arr[0]);
    const mla_v_dim: i64 = @as(i64, @intCast(hparams.n_embd_head_v_mla)) * n_head;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const q_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const kv_a_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, kv_rank);

    const wq_a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wq_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wkv_a_mqa = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, kv_rank + @as(i64, @intCast(hparams.n_rot)));
    const wk_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, qk_nope_dim, kv_rank);
    const wv_b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, kv_rank * n_head, mla_v_dim);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, mla_v_dim, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_expert));
    const up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_embd, n_ff, @intCast(hparams.n_expert));
    const down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, n_ff, n_embd, @intCast(hparams.n_expert));
    const up_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const gate_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_ff);
    const down_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_ff, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.wq_a = wq_a;
    layer.attn_q_a_norm = q_a_norm;
    layer.wq_b = wq_b;
    layer.wkv_a_mqa = wkv_a_mqa;
    layer.attn_kv_a_norm = kv_a_norm;
    layer.wk_b = wk_b;
    layer.wv_b = wv_b;
    layer.wo = wo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_gate_inp = gate_inp;
    layer.ffn_up_exps = up_exps;
    layer.ffn_gate_exps = gate_exps;
    layer.ffn_down_exps = down_exps;
    layer.ffn_up_shexp = up_shexp;
    layer.ffn_gate_shexp = gate_shexp;
    layer.ffn_down_shexp = down_shexp;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_DEEPSEEK2;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    model.output_norm_b = null;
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
        .arch = .LLM_ARCH_DEEPSEEK2,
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

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var set_rows_count: usize = 0;
    var rope_count: usize = 0;
    var repeat_count: usize = 0;
    var wk_b_mul_count: usize = 0;
    var wv_b_mul_count: usize = 0;

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .ROPE => rope_count += 1,
            .REPEAT => repeat_count += 1,
            .SET_ROWS => set_rows_count += 1,
            .MUL_MAT => {
                if (tensorUsesSource(t, wk_b)) {
                    wk_b_mul_count += 1;
                }
                if (tensorUsesSource(t, wv_b)) {
                    wv_b_mul_count += 1;
                }
            },
            else => {},
        }
    }

    try std.testing.expect(rope_count >= 2);
    try std.testing.expectEqual(@as(usize, 0), repeat_count);
    try std.testing.expectEqual(@as(usize, 0), set_rows_count);
    try std.testing.expect(wk_b_mul_count >= 1);
    try std.testing.expect(wv_b_mul_count >= 1);
}
