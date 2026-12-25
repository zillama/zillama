// The graph keeps Qwen4 hyper-connections, PLE, gated-delta recurrence, QSA
// selection, and the one-block MTP graph in Zig. The CLI runner supplies the
// text-only single-sequence trunk inputs; speculative MTP execution and
// multimodal/mixed-embedding input scheduling are not wired there yet.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;
const qwen3next = @import("qwen3next.zig");
const kv_cache_mod = @import("../../../kv_cache.zig");

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{
    InvalidArgument,
    InitFailed,
    MissingTensor,
    MissingMemoryContext,
    UnsupportedMtp,
} || ggml.Error || qwen3next.BuildError;

const HcMix = struct {
    cur: *ggml.ggml_tensor,
    inject: ?*ggml.ggml_tensor,
};

fn expandOrWarn(gf: *ggml.ggml_cgraph, tensor: *ggml.ggml_tensor, label: []const u8) BuildError!void {
    gf.build_forward_expand(tensor) catch |err| {
        std.log.warn("qwen4exp build_forward_expand failed for {s}: {}", .{ label, err });
        return BuildError.InitFailed;
    };
}

fn requireTensor(tensor: ?*ggml.ggml_tensor) BuildError!*ggml.ggml_tensor {
    return tensor orelse BuildError.MissingTensor;
}

fn buildHcMix(
    base: *llm_graph_context,
    x: *ggml.ggml_tensor,
    norm_w: ?*ggml.ggml_tensor,
    down_w: ?*ggml.ggml_tensor,
    up_w: ?*ggml.ggml_tensor,
    inject_w: ?*ggml.ggml_tensor,
    down_inject_w: ?*ggml.ggml_tensor,
    il: c_int,
) BuildError!HcMix {
    const ctx0 = base.ctx0;
    const hc: i64 = @intCast(base.hparams.qwen4exp.dsv4_hc_mult);
    const n_embd = base.n_embd;
    const n_tokens = x.*.dims[2];
    const hc_dim = n_embd * hc;

    var normalized = ggml.ggml_rms_norm(ctx0, x, base.hparams.f_norm_rms_eps);
    normalized = ggml.ggml_mul(ctx0, normalized, try requireTensor(norm_w));
    normalized = ggml.ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    var low_rank: *ggml.ggml_tensor = undefined;
    var inject: ?*ggml.ggml_tensor = null;
    if (down_inject_w) |merged| {
        const merged_out = try ctx0.build_lora_mm(merged, normalized);
        const n_down = merged_out.*.dims[0] - hc;
        if (n_down <= 0) return BuildError.InvalidArgument;
        const scaled = ggml.ggml_scale(ctx0, merged_out, 1.0 / @as(f32, @floatFromInt(hc)));
        low_rank = ggml.ggml_view_2d(ctx0, scaled, n_down, n_tokens, scaled.*.strides[1], 0);
        inject = ggml.ggml_view_2d(
            ctx0,
            scaled,
            hc,
            n_tokens,
            scaled.*.strides[1],
            @as(usize, @intCast(n_down)) * scaled.*.type_.type_size(),
        );
    } else {
        low_rank = try ctx0.build_lora_mm(down_w, normalized);
        low_rank = ggml.ggml_scale(ctx0, low_rank, 1.0 / @as(f32, @floatFromInt(hc)));
    }

    // Unary kernels (silu/sigmoid/etc.) operate on contiguous linear storage.
    // `low_rank` is a strided view of the merged [down|inject] projection when
    // n_tokens > 1, so materialize it before applying silu.
    low_rank = ggml.ggml_cont(ctx0, low_rank);
    low_rank = try ctx0.silu(low_rank);
    var gate = try ctx0.build_lora_mm(up_w, low_rank);
    gate = try ctx0.sigmoid(gate);
    const gated = ggml.ggml_mul(ctx0, normalized, gate);
    const streams = ggml.ggml_reshape_3d(ctx0, gated, n_embd, hc, n_tokens);

    var mixed = ggml.ggml_cont(ctx0, ggml.ggml_view_2d(ctx0, streams, n_embd, n_tokens, streams.*.strides[2], 0));
    for (1..@intCast(hc)) |stream| {
        const slice = ggml.ggml_view_2d(
            ctx0,
            streams,
            n_embd,
            n_tokens,
            streams.*.strides[2],
            @as(usize, stream) * streams.*.strides[1],
        );
        mixed = ggml.ggml_add(ctx0, mixed, slice);
    }
    mixed = ggml.ggml_scale(ctx0, mixed, 1.0 / @as(f32, @floatFromInt(hc)));

    if (inject == null) {
        if (inject_w) |w| {
            inject = try ctx0.build_lora_mm(w, normalized);
            inject = ggml.ggml_scale(ctx0, inject.?, 1.0 / @as(f32, @floatFromInt(hc)));
        }
    }
    base.cb(mixed, "hc_mixed", il);
    return .{ .cur = mixed, .inject = inject };
}

fn buildHcCombine(
    base: *llm_graph_context,
    residual: *ggml.ggml_tensor,
    block_out: *ggml.ggml_tensor,
    inject: ?*ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hc: i64 = @intCast(base.hparams.qwen4exp.dsv4_hc_mult);
    const n_embd = base.n_embd;
    const n_tokens = residual.*.dims[2];
    const inject_cont = ggml.ggml_cont(ctx0, try requireTensor(inject));
    const w = ggml.ggml_scale(ctx0, try ctx0.sigmoid(inject_cont), 2.0);
    const w3 = ggml.ggml_reshape_3d(ctx0, w, 1, hc, n_tokens);
    const block3 = ggml.ggml_reshape_3d(ctx0, block_out, n_embd, 1, n_tokens);
    const block_hc = try ctx0.repeat_4d(block3, n_embd, hc, n_tokens, 1);
    const out = ggml.ggml_add(ctx0, residual, ggml.ggml_mul(ctx0, block_hc, w3));
    base.cb(out, "hc_combine", il);
    return out;
}

fn buildRope(base: *llm_graph_context, x: *ggml.ggml_tensor, pos: *ggml.ggml_tensor) BuildError!*ggml.ggml_tensor {
    const sections = base.hparams.rope_sections;
    const n_pos: usize = if (base.rope_type == .LLAMA_ROPE_TYPE_IMROPE or base.rope_type == .LLAMA_ROPE_TYPE_MROPE) 4 else 1;
    if (n_pos == 1) {
        return base.ctx0.rope_ext(
            x,
            pos,
            null,
            @intCast(base.n_rot),
            @backingInt(base.rope_type),
            base.n_ctx_orig,
            base.freq_base,
            base.freq_scale,
            base.ext_factor,
            base.attn_factor,
            base.beta_fast,
            base.beta_slow,
        );
    }

    if (pos.*.dims[0] != x.*.dims[2] * 4) return BuildError.InvalidArgument;
    const result = try base.ctx0.dup_tensor(x);
    result.*.op = ggml.ggml_op.ROPE;
    result.*.src[0] = x;
    result.*.src[1] = pos;
    result.*.src[2] = null;
    result.*.op_params[0] = 0;
    result.*.op_params[1] = @intCast(base.n_rot);
    result.*.op_params[2] = @backingInt(base.rope_type);
    result.*.op_params[3] = 0;
    result.*.op_params[4] = base.n_ctx_orig;
    const floats = [_]f32{ base.freq_base, base.freq_scale, base.ext_factor, base.attn_factor, base.beta_fast, base.beta_slow };
    for (floats, 0..) |value, i| result.*.op_params[5 + i] = @bitCast(value);
    for (sections, 0..) |value, i| result.*.op_params[11 + i] = value;
    result.*.op_params[15] = 0;
    return result;
}

fn buildDenseAttention(
    base: *llm_graph_context,
    model: *llama_model_repr,
    cur: *ggml.ggml_tensor,
    pos: *ggml.ggml_tensor,
    qsa_mask: ?*ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const layer = &model.layers.?[@intCast(il)];
    const head_dim: i64 = @intCast(hparams.n_embd_head_k);
    const n_head = base.n_head;
    const n_head_kv = base.n_head_kv;
    const n_tokens = base.n_tokens;

    var q_gate = try ctx0.build_lora_mm(layer.wq, cur);
    q_gate = ggml.ggml_reshape_3d(ctx0, q_gate, head_dim * 2, n_head, n_tokens);
    var q = ggml.ggml_view_3d(ctx0, q_gate, head_dim, n_head, n_tokens, q_gate.*.strides[1], q_gate.*.strides[2], 0);
    q = graph.build_norm_impl(ctx0, q, layer.attn_q_norm, null, 1, il, 0, 0, 0, hparams.f_norm_rms_eps);
    const gate = ggml.ggml_cont_2d(
        ctx0,
        ggml.ggml_view_3d(ctx0, q_gate, head_dim, n_head, n_tokens, q_gate.*.strides[1], q_gate.*.strides[2], @as(usize, @intCast(head_dim)) * q_gate.*.type_.type_size()),
        head_dim * n_head,
        n_tokens,
    );

    var k = try ctx0.build_lora_mm(layer.wk, cur);
    k = ggml.ggml_reshape_3d(ctx0, k, head_dim, n_head_kv, n_tokens);
    k = graph.build_norm_impl(ctx0, k, layer.attn_k_norm, null, 1, il, 0, 0, 0, hparams.f_norm_rms_eps);
    var v = try ctx0.build_lora_mm(layer.wv, cur);
    v = ggml.ggml_reshape_3d(ctx0, v, head_dim, n_head_kv, n_tokens);

    q = try buildRope(base, q, pos);
    k = try buildRope(base, k, pos);
    const kq_scale = if (hparams.f_attention_scale == 0.0)
        1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)))
    else
        hparams.f_attention_scale;
    var attn = graph.build_attn_impl(base, null, null, null, q, k, v, qsa_mask, null, null, kq_scale, il);
    attn = ggml.ggml_mul(ctx0, attn, try ctx0.sigmoid(gate));
    return ctx0.build_lora_mm(layer.wo, attn);
}

fn buildQsaSelection(
    base: *llm_graph_context,
    model: *llama_model_repr,
    cur: *ggml.ggml_tensor,
    pos: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const qp = hparams.qwen4exp;
    const layer = &model.layers.?[@intCast(il)];
    const idx_dim: i64 = @intCast(qp.indexer_head_size);
    const n_idx_heads: i64 = @intCast(qp.indexer_n_head);
    const kpool: i64 = @intCast(qp.indexer_kpool);
    const n_ctx: i64 = @intCast(base.cparams.n_ctx);
    if (idx_dim <= 0 or n_idx_heads <= 0 or kpool <= 1 or n_ctx < kpool) return BuildError.InvalidArgument;

    const mem = @as(*const llama.llama_memory_context_i_struct, @ptrCast(base.mctx orelse return BuildError.MissingMemoryContext));
    const rs_ptr = mem.rs orelse return BuildError.MissingMemoryContext;
    const rs: *const llama.recurrent_cache.RecurrentCache = @ptrCast(@alignCast(rs_ptr));
    const index_cache = rs.get_index_k_l(@intCast(il)) orelse return BuildError.MissingMemoryContext;

    const pool_idxs = base.res.*.t_qsa_pool_idxs orelse return BuildError.MissingMemoryContext;
    const pool_mask = base.res.*.t_qsa_pool_mask orelse return BuildError.MissingMemoryContext;
    const tail_idxs = base.res.*.t_qsa_tail_idxs orelse return BuildError.MissingMemoryContext;
    const pool_pos = base.res.*.t_qsa_pool_pos orelse return BuildError.MissingMemoryContext;
    const n_pool = pool_idxs.*.dims[1];
    if (pool_idxs.*.dims[0] != kpool or pool_mask.*.dims[0] != n_pool or
        tail_idxs.*.dims[0] != kpool - 1 or pool_pos.*.dims[0] != n_pool * 4)
    {
        return BuildError.InvalidArgument;
    }

    const raw_key = try ctx0.build_lora_mm(layer.qwen4exp.index_k_proj, cur);
    if (raw_key.*.dims[0] != idx_dim or raw_key.*.type_ != .F32) return BuildError.InvalidArgument;
    const positions = base.res.*.t_pos orelse return BuildError.MissingMemoryContext;
    const cache_updated = ggml.ggml_set_rows(ctx0, index_cache, raw_key, positions);
    try expandOrWarn(base.gf, ggml.ggml_cpy(ctx0, cache_updated, index_cache), "qsa_index_k_cache");

    const pool_members = ggml.ggml_reshape_2d(ctx0, pool_idxs, kpool * n_pool, 1);
    const pooled_rows = ggml.ggml_get_rows(ctx0, cache_updated, pool_members);
    const pooled_rows_3d = ggml.ggml_reshape_3d(ctx0, pooled_rows, idx_dim, kpool, n_pool);
    var pooled: ?*ggml.ggml_tensor = null;
    for (0..@intCast(kpool)) |member| {
        const part = ggml.ggml_view_2d(
            ctx0,
            pooled_rows_3d,
            idx_dim,
            n_pool,
            pooled_rows_3d.*.strides[2],
            member * pooled_rows_3d.*.strides[1],
        );
        pooled = if (pooled) |acc| ggml.ggml_add(ctx0, acc, part) else ggml.ggml_cont(ctx0, part);
    }
    var pooled_keys = try requireTensor(pooled);
    pooled_keys = ggml.ggml_scale(ctx0, pooled_keys, 1.0 / @as(f32, @floatFromInt(kpool)));
    pooled_keys = graph.build_norm_impl(ctx0, pooled_keys, layer.qwen4exp.index_k_norm, null, 1, il, 0, 0, 0, hparams.f_norm_rms_eps);
    pooled_keys = ggml.ggml_reshape_3d(ctx0, pooled_keys, idx_dim, 1, n_pool);
    pooled_keys = try buildRope(base, pooled_keys, pool_pos);
    pooled_keys = ggml.ggml_reshape_2d(ctx0, pooled_keys, idx_dim, n_pool);

    var query = try ctx0.build_lora_mm(layer.qwen4exp.index_q_proj, cur);
    query = ggml.ggml_reshape_3d(ctx0, query, idx_dim, n_idx_heads, base.n_tokens);
    query = graph.build_norm_impl(ctx0, query, layer.qwen4exp.index_q_norm, null, 1, il, 0, 0, 0, hparams.f_norm_rms_eps);
    query = try buildRope(base, query, pos);
    var scores: ?*ggml.ggml_tensor = null;
    for (0..@intCast(n_idx_heads)) |head| {
        const q_head = ggml.ggml_view_2d(
            ctx0,
            query,
            idx_dim,
            base.n_tokens,
            query.*.strides[2],
            head * query.*.strides[1],
        );
        var head_score = ggml.ggml_mul_mat(ctx0, pooled_keys, q_head);
        head_score.mul_mat_set_prec(.F32);
        head_score = ggml.ggml_clamp(ctx0, head_score, 0.0, std.math.inf(f32));
        head_score = ggml.ggml_scale(ctx0, head_score, 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim))));
        scores = if (scores) |sum| ggml.ggml_add(ctx0, sum, head_score) else head_score;
    }
    var score = try requireTensor(scores);
    score = ggml.ggml_add(ctx0, score, pool_mask);
    const n_top = @min(n_pool, @divTrunc(@as(i64, @intCast(qp.indexer_top_k)), kpool));
    if (n_top <= 0) return BuildError.InvalidArgument;
    const top = ctx0.argsort_top_k(score, @intCast(n_top)) catch |err| {
        std.log.warn("qwen4exp argsort_top_k failed (layer {}): {}", .{ il, err });
        return BuildError.InitFailed;
    };
    const selected = try buildQsaMask(base, top, score, pool_idxs, tail_idxs, n_ctx, kpool, n_top);
    base.cb(selected, "indexer_sel", il);
    return selected;
}

fn buildQsaMask(
    base: *llm_graph_context,
    top: *ggml.ggml_tensor,
    score: *ggml.ggml_tensor,
    pool_idxs: *ggml.ggml_tensor,
    tail_idxs: *ggml.ggml_tensor,
    n_ctx: i64,
    kpool: i64,
    n_top: i64,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const n_tokens = base.n_tokens;
    const n_pool = score.*.dims[0];
    const n_selected = kpool * n_top + kpool - 1;
    // `argsort_top_k` is a strided view into per-token argsort rows when
    // n_top < n_pool; copy it before flattening, as vendor `top_k` produces
    // a contiguous [n_top, n_tokens] tensor.
    const top_cont = try ctx0.cont_2d(top, n_top, n_tokens);
    const top_flat = ggml.ggml_reshape_2d(ctx0, top_cont, n_top * n_tokens, 1);
    const selected_pools = ggml.ggml_get_rows(ctx0, pool_idxs, top_flat);
    const selected_pool_cells = ggml.ggml_reshape_2d(ctx0, selected_pools, kpool * n_top, n_tokens);

    // Top-k pads a short selection with pools whose score was -inf (pool_mask).
    // Those slots must stay masked: writing the plain 0 used for live pools
    // would unmask future/uninitialized cache cells. Resolve liveness from the
    // selected scores (live pools have a rectified score >= 0) and write a hard
    // negative penalty for dead slots. The tail scatter runs afterwards and
    // restores 0 for live tail cells that overlap the first incomplete pool.
    const score_3d = ggml.ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens);
    const top_score = ggml.ggml_get_rows(ctx0, score_3d, top_cont);
    const ones_top = ggml.ggml_fill(ctx0, ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F32, 1, n_top, n_tokens), 1.0);
    const live_top = try ctx0.clamp(ggml.ggml_add(ctx0, top_score, ones_top), 0.0, 1.0);
    const dead_top = ggml.ggml_scale(ctx0, ggml.ggml_sub(ctx0, ones_top, live_top), -1.0e30);
    const dead_slots = ggml.ggml_reshape_3d(
        ctx0,
        try ctx0.repeat_4d(dead_top, kpool, n_top, n_tokens, 1),
        1,
        kpool * n_top,
        n_tokens,
    );

    // Refactor: split `build_qsa_sel` from vendor/llama.cpp/src/models/qwen4exp.cpp
    // into dependent pool and tail mask writes.
    // Reason: masked top-k pools can overlap live tail rows, making one scatter unsafe.
    // Diff: pool writes finish before the tail write; selected cells and final mask are unchanged.
    var mask = ggml.ggml_fill(
        ctx0,
        ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F32, 1, n_ctx + n_selected, 1),
        -std.math.inf(f32),
    );
    mask = ggml.ggml_repeat_4d(ctx0, mask, 1, n_ctx + n_selected, n_tokens, 1);
    const after_pools = ggml.ggml_set_rows(ctx0, mask, dead_slots, selected_pool_cells);
    const tail_zeros = ggml.ggml_fill(
        ctx0,
        ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F32, 1, kpool - 1, n_tokens),
        0.0,
    );
    const updated = ggml.ggml_set_rows(ctx0, after_pools, tail_zeros, tail_idxs);
    return ggml.ggml_cont(ctx0, ggml.ggml_view_2d(ctx0, updated, n_ctx, n_tokens, updated.*.strides[2], 0));
}

fn buildRecurrentAttention(
    base: *llm_graph_context,
    model: *llama_model_repr,
    inp_rs: graph.llm_graph_input_rs,
    cur: *ggml.ggml_tensor,
    causal_mask: *ggml.ggml_tensor,
    identity: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const layer = &model.layers.?[@intCast(il)];
    const mem = @as(*const llama.llama_memory_context_i_struct, @ptrCast(inp_rs.mctx));
    const rs_ptr = mem.rs orelse return BuildError.MissingMemoryContext;
    const rs: *const llama.recurrent_cache.RecurrentCache = @ptrCast(@alignCast(rs_ptr));

    const d_state: i64 = @intCast(hparams.ssm_d_state);
    const n_k_heads: i64 = @intCast(hparams.ssm_n_group);
    const n_v_heads: i64 = @intCast(hparams.ssm_dt_rank);
    const n_seqs: i64 = @intCast(base.ubatch.n_seqs);
    const n_seq_tokens: i64 = @intCast(base.ubatch.n_seq_tokens);
    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    if (n_seqs <= 0 or d_state * n_v_heads != d_inner or @rem(n_v_heads, n_k_heads) != 0) return BuildError.InvalidArgument;
    if (base.ubatch.n_tokens != base.ubatch.n_seq_tokens * base.ubatch.n_seqs) return BuildError.InvalidArgument;

    const n_qkv = 2 * d_state * n_k_heads + d_state * n_v_heads;
    const n_z = d_state * n_v_heads;
    var qkv3: *ggml.ggml_tensor = undefined;
    var z: *ggml.ggml_tensor = undefined;
    if (layer.qwen4exp.wqkv_z) |merged| {
        const qkvz = try ctx0.build_lora_mm(merged, cur);
        // Keep the merged projection's per-token stride: the trailing Z gate
        // rows make the QKV view non-contiguous, so it cannot be reshaped.
        qkv3 = ggml.ggml_view_3d(
            ctx0,
            qkvz,
            n_qkv,
            n_seq_tokens,
            n_seqs,
            qkvz.*.strides[1],
            qkvz.*.strides[1] * @as(usize, @intCast(n_seq_tokens)),
            0,
        );
        z = ggml.ggml_view_2d(
            ctx0,
            qkvz,
            n_z,
            n_seq_tokens * n_seqs,
            qkvz.*.strides[1],
            @as(usize, @intCast(n_qkv)) * qkvz.*.type_.type_size(),
        );
    } else {
        const qkv = try ctx0.build_lora_mm(layer.wqkv, cur);
        qkv3 = ggml.ggml_reshape_3d(ctx0, qkv, n_qkv, n_seq_tokens, n_seqs);
        z = try ctx0.build_lora_mm(layer.qwen4exp.wqkv_gate, cur);
    }

    var beta: *ggml.ggml_tensor = undefined;
    var alpha: *ggml.ggml_tensor = undefined;
    if (layer.qwen4exp.ssm_beta_alpha_cat) |merged| {
        const ba = try ctx0.build_lora_mm(merged, cur);
        beta = ggml.ggml_view_4d(ctx0, ba, 1, n_v_heads, n_seq_tokens, n_seqs, ba.*.strides[0], ba.*.strides[1], ba.*.strides[1] * @as(usize, @intCast(n_seq_tokens)), 0);
        alpha = ggml.ggml_view_3d(ctx0, ba, n_v_heads, n_seq_tokens, n_seqs, ba.*.strides[1], ba.*.strides[1] * @as(usize, @intCast(n_seq_tokens)), @as(usize, @intCast(n_v_heads)) * ba.*.type_.type_size());
    } else {
        beta = try ctx0.build_lora_mm(layer.qwen4exp.ssm_beta, cur);
        beta = ggml.ggml_reshape_4d(ctx0, beta, 1, n_v_heads, n_seq_tokens, n_seqs);
        alpha = try ctx0.build_lora_mm(layer.qwen4exp.ssm_alpha, cur);
        alpha = ggml.ggml_reshape_3d(ctx0, alpha, n_v_heads, n_seq_tokens, n_seqs);
    }
    // `qwen3next.buildDeltaNet` performs l2-norm, the 1/sqrt(S_v) query scale,
    // and sigmoid(beta) itself; do not pre-apply them here or beta becomes
    // sigmoid(sigmoid(x)) and recurrent state updates are wrong.
    alpha = ggml.ggml_add(ctx0, alpha, try requireTensor(layer.ssm_dt));
    alpha = try ctx0.softplus(alpha);
    const gate = ggml.ggml_reshape_4d(ctx0, ggml.ggml_mul(ctx0, alpha, try requireTensor(layer.ssm_a)), 1, n_v_heads, n_seq_tokens, n_seqs);

    const conv_cache = rs.get_r_l(@intCast(il));
    const ssm_cache = rs.get_s_l(@intCast(il));
    const conv_kernel = try requireTensor(layer.ssm_conv1d);
    const conv_width = conv_kernel.*.dims[0];
    const conv_channels = 2 * d_state * n_k_heads + d_state * n_v_heads;
    if (conv_width < 2 or conv_cache.*.dims[0] < (conv_width - 1) * conv_channels * rs.size) return BuildError.InvalidArgument;
    if (n_seqs > rs.size or @as(i64, rs.head) + n_seqs > rs.size) return BuildError.InvalidArgument;

    const conv_states = graph.build_rs_impl(
        base,
        conv_cache,
        try requireTensor(inp_rs.s_copy_main),
        try requireTensor(inp_rs.s_copy_extra),
        @intCast(hparams.n_embd_r()),
        @intCast(n_seqs),
        @intCast(n_seqs),
        rs.head,
        rs.size,
        rs.rs_z,
        ggml.ggml_get_rows,
    );
    const qkv_seq = ggml.ggml_permute(ctx0, qkv3, 1, 0, 2, 3);
    const history = ggml.ggml_reshape_3d(ctx0, conv_states, conv_width - 1, conv_channels, n_seqs);
    const conv_input = ggml.ggml_concat(ctx0, history, qkv_seq, 0);

    const conv_tail = ggml.ggml_view_3d(
        ctx0,
        conv_input,
        conv_width - 1,
        conv_channels,
        n_seqs,
        conv_input.*.strides[1],
        conv_input.*.strides[2],
        @as(usize, @intCast(n_seq_tokens)) * conv_input.*.strides[0],
    );
    const state_width: i64 = @intCast(hparams.n_embd_r());
    const state_cache_dst = ggml.ggml_view_1d(
        ctx0,
        conv_cache,
        state_width * n_seqs,
        @as(usize, rs.head) * @as(usize, @intCast(state_width)) * conv_cache.*.type_.type_size(),
    );
    const conv_tail_flat = try ctx0.cont_1d(conv_tail, state_width * n_seqs);
    try expandOrWarn(base.gf, ggml.ggml_cpy(ctx0, conv_tail_flat, state_cache_dst), "conv_state_cache");

    // Refactor: replace vendor `ggml_ssm_conv` from `qwen4exp.cpp` with
    // per-tap MUL/ADD nodes while preserving its channel-wise causal window.
    // Reason: the local Vulkan dispatcher currently has no SSM_CONV pipeline.
    // Diff: each output token reads the same `conv_width` input taps and kernel
    // weights in order, producing the vendor `[channels, tokens, sequences]` shape.
    // view_3d always assumes dimension 0 is contiguous (nb[0] = type_size), so
    // materialize the transposed [channels, time, seqs] layout first. Without
    // the cont, source channel and time strides collapse to 4 bytes each.
    const conv_input_channels_first = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, conv_input));
    var conv_out: ?*ggml.ggml_tensor = null;
    for (0..@intCast(conv_width)) |tap| {
        const source = ggml.ggml_view_3d(
            ctx0,
            conv_input_channels_first,
            conv_channels,
            n_seq_tokens,
            n_seqs,
            conv_input_channels_first.*.strides[1],
            conv_input_channels_first.*.strides[2],
            @as(usize, @intCast(tap)) * conv_input_channels_first.*.strides[1],
        );
        var weight = ggml.ggml_view_2d(
            ctx0,
            conv_kernel,
            1,
            conv_channels,
            conv_kernel.*.strides[1],
            @as(usize, tap) * conv_kernel.*.type_.type_size(),
        );
        weight = ggml.ggml_permute(ctx0, weight, 1, 0, 2, 3);
        const product = ggml.ggml_mul(ctx0, source, weight);
        conv_out = if (conv_out) |sum| ggml.ggml_add(ctx0, sum, product) else product;
    }
    var conv_out_tensor = conv_out orelse return BuildError.InvalidArgument;
    conv_out_tensor = try ctx0.silu(conv_out_tensor);
    const row_stride = @as(usize, @intCast(conv_channels)) * conv_out_tensor.*.type_.type_size();
    const q_head_stride = @as(usize, @intCast(d_state)) * conv_out_tensor.*.type_.type_size();
    var q = ggml.ggml_view_4d(ctx0, conv_out_tensor, d_state, n_k_heads, n_seq_tokens, n_seqs, q_head_stride, row_stride, row_stride * @as(usize, @intCast(n_seq_tokens)), 0);
    var k = ggml.ggml_view_4d(ctx0, conv_out_tensor, d_state, n_k_heads, n_seq_tokens, n_seqs, q_head_stride, row_stride, row_stride * @as(usize, @intCast(n_seq_tokens)), @as(usize, @intCast(d_state * n_k_heads)) * conv_out_tensor.*.type_.type_size());
    const v_offset = @as(usize, @intCast(2 * d_state * n_k_heads)) * conv_out_tensor.*.type_.type_size();
    const v = ggml.ggml_view_4d(ctx0, conv_out_tensor, d_state, n_v_heads, n_seq_tokens, n_seqs, q_head_stride, row_stride, row_stride * @as(usize, @intCast(n_seq_tokens)), v_offset);

    // l2-norm is applied inside buildDeltaNet after head expansion below.

    if (n_k_heads != n_v_heads) {
        const repeat = @divExact(n_v_heads, n_k_heads);
        // q/k are strided conv slices (token stride is conv_channels, not
        // head_dim*n_k_heads); reshape_3d on the raw view would reinterpret
        // memory and scramble tokens for n_tokens > 1. Materialize first.
        q = try ctx0.cont_4d(q, d_state, n_k_heads, n_seq_tokens, n_seqs);
        k = try ctx0.cont_4d(k, d_state, n_k_heads, n_seq_tokens, n_seqs);
        // Expand heads in blocks (hv = h + n_k_heads*r), matching vendor's
        // per-value-head mapping `iv1 % n_k_heads`.
        const q_exp = ggml.ggml_reshape_4d(ctx0, q, d_state, n_k_heads, 1, n_seq_tokens * n_seqs);
        const k_exp = ggml.ggml_reshape_4d(ctx0, k, d_state, n_k_heads, 1, n_seq_tokens * n_seqs);
        const q_rep = try ctx0.repeat_4d(q_exp, d_state, n_k_heads, repeat, n_seq_tokens * n_seqs);
        const k_rep = try ctx0.repeat_4d(k_exp, d_state, n_k_heads, repeat, n_seq_tokens * n_seqs);
        q = ggml.ggml_reshape_4d(ctx0, q_rep, d_state, n_v_heads, n_seq_tokens, n_seqs);
        k = ggml.ggml_reshape_4d(ctx0, k_rep, d_state, n_v_heads, n_seq_tokens, n_seqs);
    }

    var state = graph.build_rs_impl(
        base,
        ssm_cache,
        try requireTensor(inp_rs.s_copy_main),
        try requireTensor(inp_rs.s_copy_extra),
        @intCast(hparams.n_embd_s()),
        @intCast(n_seqs),
        @intCast(n_seqs),
        rs.head,
        rs.size,
        rs.rs_z,
        ggml.ggml_get_rows,
    );
    state = ggml.ggml_reshape_4d(ctx0, state, d_state, d_state, n_v_heads, n_seqs);
    // `beta` is already [1, n_v_heads, n_seq_tokens, n_seqs]: in the merged
    // beta/alpha path it is a strided view of `ba` (token stride 64 rows), so
    // reshaping it again would reinterpret memory with contiguous strides and
    // scramble the beta rows for multi-token prefill.
    // The ggml repeat helper expects source and target tensors to have matching
    // dimensions here, so expand the recurrent masks across value heads first.
    const gdn_mask = try ctx0.repeat_4d(causal_mask, n_seq_tokens, n_seq_tokens, n_v_heads, n_seqs);
    const gdn_identity = try ctx0.repeat_4d(identity, n_seq_tokens, n_seq_tokens, n_v_heads, n_seqs);
    const delta = try qwen3next.buildDeltaNet(base, q, k, v, gate, beta, state, gdn_mask, gdn_identity, il);

    const output_width = d_state * n_v_heads * n_seq_tokens * n_seqs;
    const state_flat_width = d_state * d_state * n_v_heads * n_seqs;
    const attn_out = ggml.ggml_view_1d(ctx0, delta, output_width, 0);
    const state_out = ggml.ggml_view_1d(ctx0, delta, state_flat_width, @as(usize, @intCast(output_width)) * delta.*.type_.type_size());
    const ssm_state_dst = ggml.ggml_view_1d(
        ctx0,
        ssm_cache,
        state_flat_width,
        @as(usize, rs.head) * @as(usize, @intCast(hparams.n_embd_s())) * ssm_cache.*.type_.type_size(),
    );
    try expandOrWarn(base.gf, ggml.ggml_cpy(ctx0, state_out, ssm_state_dst), "ssm_state_cache");

    var out = ggml.ggml_reshape_4d(ctx0, attn_out, d_state, n_v_heads, n_seq_tokens, n_seqs);
    out = graph.build_norm_impl(ctx0, out, layer.ssm_norm, null, 1, il, 0, 0, 0, hparams.f_norm_rms_eps);
    // Refactor: use vendor `ggml_view_4d` for the projected Z gate, preserving
    // its per-token stride when it shares the merged QKVZ projection.
    // Reason: the merged tensor has QKV rows before Z rows, so the 2D Z view is
    // strided and cannot satisfy `ggml_reshape_4d`'s contiguous-input contract.
    // Diff: map head, token, and sequence axes directly with the source strides.
    const z4 = ggml.ggml_view_4d(
        ctx0,
        z,
        d_state,
        n_v_heads,
        n_seq_tokens,
        n_seqs,
        z.*.type_.row_size(d_state),
        z.*.strides[1],
        z.*.strides[1] * @as(usize, @intCast(n_seq_tokens)),
        0,
    );
    // Unary sigmoid reads contiguous linear storage; z4 is a strided view of
    // the merged [qkv|z] projection when n_tokens > 1.
    const z4_cont = ggml.ggml_cont(ctx0, z4);
    out = ggml.ggml_mul(ctx0, out, try ctx0.sigmoid(z4_cont));
    out = ggml.ggml_reshape_2d(ctx0, out, d_inner, n_seq_tokens * n_seqs);
    return ctx0.build_lora_mm(layer.ssm_out, out);
}

fn buildFfn(base: *llm_graph_context, model: *llama_model_repr, cur: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const layer = &model.layers.?[@intCast(il)];
    const gate_inp = try requireTensor(layer.ffn_gate_inp);
    var out = graph.build_moe_ffn_impl(
        base,
        cur,
        gate_inp,
        try requireTensor(layer.ffn_up_exps),
        layer.ffn_gate_exps,
        try requireTensor(layer.ffn_down_exps),
        null,
        base.n_expert,
        base.n_expert_used,
        .LLM_FFN_SILU,
        true,
        true,
        hparams.expert_weights_scale,
        .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
        il,
    );
    if (layer.ffn_up_shexp) |up| {
        var shared = graph.build_ffn_impl(
            base,
            cur,
            up,
            null,
            null,
            layer.ffn_gate_shexp,
            null,
            null,
            layer.ffn_down_shexp,
            null,
            null,
            null,
            @backingInt(llama.llm_ffn_op_type.LLM_FFN_SILU),
            @backingInt(llama.llm_ffn_gate_type.LLM_FFN_PAR),
            il,
        );
        var shared_gate = try ctx0.build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shared_gate = try ctx0.sigmoid(shared_gate);
        // Multiply [n_ff_shexp, T] by the per-token [1, T] gate; ggml_mul broadcasts it.
        shared = ggml.ggml_mul(ctx0, shared, shared_gate);
        out = ggml.ggml_add(ctx0, out, shared);
    }
    return out;
}

fn buildGraph(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    if (model.tok_embd == null or model.output == null or model.layers == null) return BuildError.MissingTensor;
    const hparams = base.hparams;
    const qp = hparams.qwen4exp;

    const mem_ctx_ptr = base.mctx orelse return BuildError.MissingMemoryContext;
    const mem_ctx: *const llama.llama_memory_context_i_struct = @ptrCast(mem_ctx_ptr);
    if (mem_ctx.rs == null) return BuildError.MissingMemoryContext;
    const inp_rs = graph.build_inp_rs_impl(base, mem_ctx_ptr, @intCast(base.ubatch.n_seqs));
    const pos = graph.build_inp_pos_impl(base);
    const rope_pos = if (hparams.rope_type == .LLAMA_ROPE_TYPE_IMROPE or hparams.rope_type == .LLAMA_ROPE_TYPE_MROPE) blk: {
        const t = ggml.ggml_new_tensor_1d(base.ctx0, ggml.ggml_type.I32, base.n_tokens * 4);
        t.set_input();
        base.res.*.t_rope_pos = t;
        break :blk t;
    } else pos;
    const ple_emb = if (hparams.qwen4exp.ple_n_heads != 0) try buildPleEmbedding(base) else null;
    var has_qsa = false;
    for (qp.dsv4_compress_ratios[0..qp.n_layer_all]) |ratio| has_qsa = has_qsa or ratio != 0;
    if (has_qsa) {
        const kpool: i64 = @intCast(qp.indexer_kpool);
        const n_ctx: i64 = @intCast(base.cparams.n_ctx);
        if (kpool <= 1 or n_ctx < kpool or qp.indexer_head_size == 0 or qp.indexer_n_head == 0 or qp.indexer_top_k < qp.indexer_kpool) {
            return BuildError.InvalidArgument;
        }
        const n_pool = @divTrunc(n_ctx, kpool);
        const pool_idxs = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.I32, kpool, n_pool);
        const pool_mask = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.F32, n_pool, base.n_tokens);
        const tail_idxs = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.I32, kpool - 1, base.n_tokens);
        const pool_pos = ggml.ggml_new_tensor_1d(base.ctx0, ggml.ggml_type.I32, n_pool * 4);
        pool_idxs.set_input();
        pool_mask.set_input();
        tail_idxs.set_input();
        pool_pos.set_input();
        base.res.*.t_qsa_pool_idxs = pool_idxs;
        base.res.*.t_qsa_pool_mask = pool_mask;
        base.res.*.t_qsa_tail_idxs = tail_idxs;
        base.res.*.t_qsa_pool_pos = pool_pos;
    }

    const causal_fill = ggml.ggml_fill_inplace(
        base.ctx0,
        ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.F32, @intCast(base.ubatch.n_seq_tokens), @intCast(base.ubatch.n_seq_tokens)),
        1.0,
    );
    const causal_mask = try base.ctx0.tri(causal_fill, .LOWER);
    const identity = ggml.ggml_sub(base.ctx0, try base.ctx0.tri(causal_fill, .LOWER_DIAG), causal_mask);
    try expandOrWarn(base.gf, causal_mask, "causal_mask");
    try expandOrWarn(base.gf, identity, "identity");

    var residual = try ctx0RepeatEmbedding(base, model.tok_embd.?);
    base.cb(residual, "hc_init", -1);
    try expandOrWarn(base.gf, residual, "hc_init");

    for (0..hparams.n_layer) |layer_index| {
        const il: c_int = @intCast(layer_index);
        const layer = &model.layers.?[layer_index];
        if (hparams.qwen4exp.isPle(@intCast(layer_index))) {
            residual = try buildPle(base, model, inp_rs, ple_emb orelse return BuildError.MissingTensor, residual, il);
        }
        const attn_mix = try buildHcMix(
            base,
            residual,
            layer.qwen4exp.hc_attn_norm,
            layer.qwen4exp.hc_attn_down,
            layer.qwen4exp.hc_attn_up,
            layer.qwen4exp.hc_attn_inject,
            layer.qwen4exp.hc_attn_down_inject,
            il,
        );
        try expandOrWarn(base.gf, attn_mix.cur, "attn_mix");
        const attn = if (hparams.qwen4exp.isRecurrent(@intCast(layer_index)))
            try buildRecurrentAttention(base, model, inp_rs, attn_mix.cur, causal_mask, identity, il)
        else blk: {
            const qsa_mask = if (qp.dsv4_compress_ratios[layer_index] != 0)
                try buildQsaSelection(base, model, attn_mix.cur, rope_pos, il)
            else
                null;
            break :blk try buildDenseAttention(base, model, attn_mix.cur, rope_pos, qsa_mask, il);
        };
        residual = try buildHcCombine(base, residual, attn, attn_mix.inject, il);

        const ffn_mix = try buildHcMix(
            base,
            residual,
            layer.qwen4exp.hc_ffn_norm,
            layer.qwen4exp.hc_ffn_down,
            layer.qwen4exp.hc_ffn_up,
            layer.qwen4exp.hc_ffn_inject,
            layer.qwen4exp.hc_ffn_down_inject,
            il,
        );
        const ffn = try buildFfn(base, model, ffn_mix.cur, il);
        residual = try buildHcCombine(base, residual, ffn, ffn_mix.inject, il);
        base.cb(residual, "l_last", il);
    }

    base.res.*.t_h_nextn = ggml.ggml_reshape_2d(base.ctx0, residual, base.n_embd * @as(i64, @intCast(qp.dsv4_hc_mult)), base.n_tokens);
    try expandOrWarn(base.gf, base.res.*.t_h_nextn.?, "h_nextn");

    var head = try buildHcMix(
        base,
        residual,
        model.qwen4exp.hc_head_norm,
        model.qwen4exp.hc_head_down,
        model.qwen4exp.hc_head_up,
        null,
        null,
        -1,
    );
    base.cb(head.cur, "result_norm", -1);
    base.res.*.t_embd = head.cur;
    head.cur = try base.ctx0.build_lora_mm(model.output, head.cur);
    base.res.*.t_logits = head.cur;
    base.cb(head.cur, "result_output", -1);
    try expandOrWarn(base.gf, head.cur, "result_output");
}

fn buildMtpGraph(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const hparams = base.hparams;
    const qp = hparams.qwen4exp;
    if (hparams.nextn_predict_layers != 1 or hparams.n_layer >= qp.n_layer_all) return BuildError.UnsupportedMtp;
    if (model.layers == null or model.tok_embd == null or model.output == null) return BuildError.MissingTensor;
    const il: c_int = @intCast(hparams.n_layer);
    const layer = &model.layers.?[@intCast(il)];
    if (qp.isRecurrent(@intCast(il))) return BuildError.UnsupportedMtp;
    const hc: i64 = @intCast(qp.dsv4_hc_mult);
    const n_embd = base.n_embd;
    const hc_dim = n_embd * hc;

    const token_embd = if (base.ubatch.token != null) blk: {
        const tokens = ggml.ggml_new_tensor_1d(base.ctx0, ggml.ggml_type.I32, base.n_tokens);
        tokens.set_input();
        base.res.*.t_tokens = tokens;
        break :blk ggml.ggml_get_rows(base.ctx0, model.tok_embd.?, tokens);
    } else blk: {
        const embd = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.F32, n_embd, base.n_tokens);
        embd.set_input();
        base.res.*.t_mtp_embd = embd;
        break :blk embd;
    };
    const hidden = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.F32, hc_dim, base.n_tokens);
    hidden.set_input();
    base.res.*.t_mtp_hidden = hidden;

    const h_norm = graph.build_norm_impl(
        base.ctx0,
        ggml.ggml_reshape_3d(base.ctx0, hidden, n_embd, hc, base.n_tokens),
        layer.nextn.hnorm,
        null,
        @backingInt(llama.llm_norm_type.LLM_NORM_RMS),
        il,
        0,
        0,
        0,
        hparams.f_norm_rms_eps,
    );
    var e_norm = graph.build_norm_impl(
        base.ctx0,
        token_embd,
        layer.nextn.enorm,
        null,
        @backingInt(llama.llm_norm_type.LLM_NORM_RMS),
        il,
        0,
        0,
        0,
        hparams.f_norm_rms_eps,
    );
    e_norm = try base.ctx0.repeat_4d(
        ggml.ggml_reshape_3d(base.ctx0, e_norm, n_embd, 1, base.n_tokens),
        n_embd,
        hc,
        base.n_tokens,
        1,
    );
    var residual = try base.ctx0.build_lora_mm(
        layer.nextn.eh_proj,
        ggml.ggml_concat(base.ctx0, e_norm, h_norm, 0),
    );

    const pos = graph.build_inp_pos_impl(base);
    const rope_pos = if (hparams.rope_type == .LLAMA_ROPE_TYPE_IMROPE or hparams.rope_type == .LLAMA_ROPE_TYPE_MROPE) blk: {
        const t = ggml.ggml_new_tensor_1d(base.ctx0, ggml.ggml_type.I32, base.n_tokens * 4);
        t.set_input();
        base.res.*.t_rope_pos = t;
        break :blk t;
    } else pos;

    if (qp.dsv4_compress_ratios[@intCast(il)] != 0) {
        const kpool: i64 = @intCast(qp.indexer_kpool);
        const n_ctx: i64 = @intCast(base.cparams.n_ctx);
        if (kpool <= 1 or n_ctx < kpool or qp.indexer_top_k < qp.indexer_kpool) return BuildError.InvalidArgument;
        const n_pool = @divTrunc(n_ctx, kpool);
        const pool_idxs = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.I32, kpool, n_pool);
        const pool_mask = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.F32, n_pool, base.n_tokens);
        const tail_idxs = ggml.ggml_new_tensor_2d(base.ctx0, ggml.ggml_type.I32, kpool - 1, base.n_tokens);
        const pool_pos = ggml.ggml_new_tensor_1d(base.ctx0, ggml.ggml_type.I32, n_pool * 4);
        pool_idxs.set_input();
        pool_mask.set_input();
        tail_idxs.set_input();
        pool_pos.set_input();
        base.res.*.t_qsa_pool_idxs = pool_idxs;
        base.res.*.t_qsa_pool_mask = pool_mask;
        base.res.*.t_qsa_tail_idxs = tail_idxs;
        base.res.*.t_qsa_pool_pos = pool_pos;
    }

    const attn_mix = try buildHcMix(
        base,
        residual,
        layer.qwen4exp.hc_attn_norm,
        layer.qwen4exp.hc_attn_down,
        layer.qwen4exp.hc_attn_up,
        layer.qwen4exp.hc_attn_inject,
        layer.qwen4exp.hc_attn_down_inject,
        il,
    );
    const qsa_mask = if (qp.dsv4_compress_ratios[@intCast(il)] != 0)
        try buildQsaSelection(base, model, attn_mix.cur, rope_pos, il)
    else
        null;
    const attn = try buildDenseAttention(base, model, attn_mix.cur, rope_pos, qsa_mask, il);
    residual = try buildHcCombine(base, residual, attn, attn_mix.inject, il);

    const ffn_mix = try buildHcMix(
        base,
        residual,
        layer.qwen4exp.hc_ffn_norm,
        layer.qwen4exp.hc_ffn_down,
        layer.qwen4exp.hc_ffn_up,
        layer.qwen4exp.hc_ffn_inject,
        layer.qwen4exp.hc_ffn_down_inject,
        il,
    );
    const ffn = try buildFfn(base, model, ffn_mix.cur, il);
    residual = try buildHcCombine(base, residual, ffn, ffn_mix.inject, il);
    const next_hidden = ggml.ggml_reshape_2d(base.ctx0, residual, hc_dim, base.n_tokens);
    base.res.*.t_h_nextn = next_hidden;
    try expandOrWarn(base.gf, next_hidden, "mtp_h_nextn");

    var head = try buildHcMix(
        base,
        residual,
        layer.nextn.hc_head_norm,
        layer.nextn.hc_head_down,
        layer.nextn.hc_head_up,
        null,
        null,
        il,
    );
    base.res.*.t_embd = head.cur;
    head.cur = try base.ctx0.build_lora_mm(model.output, head.cur);
    base.res.*.t_logits = head.cur;
    base.cb(head.cur, "result_output", -1);
    try expandOrWarn(base.gf, head.cur, "result_output");
}

// Refactor: moved PLE input construction from vendor/llama.cpp/src/models/qwen4exp.cpp (`build_inp_ple`) into the CLI host path.
// Reason: the external PLE table can exceed Vulkan's maximum storage-buffer range.
// Diff: consume compact F32 per-token embeddings populated from selected host-side table rows.
fn buildPleEmbedding(base: *llm_graph_context) BuildError!*ggml.ggml_tensor {
    const qp = base.hparams.qwen4exp;
    const emb = ggml.ggml_new_tensor_2d(
        base.ctx0,
        ggml.ggml_type.F32,
        @as(i64, @intCast(qp.ple_head_dim * qp.ple_n_heads)),
        base.n_tokens,
    );
    emb.set_input();
    base.res.*.t_ple_embd = emb;
    base.cb(emb, "ple_embd", -1);
    return emb;
}

fn buildPle(
    base: *llm_graph_context,
    model: *llama_model_repr,
    inp_rs: graph.llm_graph_input_rs,
    emb: *ggml.ggml_tensor,
    hidden: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const qp = hparams.qwen4exp;
    const layer = &model.layers.?[@intCast(il)];
    const hc = @as(i64, @intCast(qp.dsv4_hc_mult));
    const n_embd = base.n_embd;
    const hc_dim = n_embd * hc;
    const n_tokens = base.n_tokens;
    const n_seq_tokens: i64 = @intCast(base.ubatch.n_seq_tokens);
    const n_seqs: i64 = @intCast(base.ubatch.n_seqs);
    if (qp.ple_n_heads == 0 or n_seqs <= 0 or n_seq_tokens * n_seqs != n_tokens) return BuildError.InvalidArgument;

    const key = try ctx0.build_lora_mm(layer.qwen4exp.ple_key, emb);
    const value = try ctx0.build_lora_mm(layer.qwen4exp.ple_value, emb);
    const groupedNorm = struct {
        fn apply(c: *ggml.ggml_context, x: *ggml.ggml_tensor, w: ?*ggml.ggml_tensor, e: f32, width: i64, mult: i64, tokens: i64) BuildError!*ggml.ggml_tensor {
            var out = ggml.ggml_reshape_3d(c, x, width, mult, tokens);
            out = ggml.ggml_rms_norm(c, out, e);
            out = ggml.ggml_mul(c, out, try requireTensor(w));
            return out;
        }
    }.apply;

    const key_norm = try groupedNorm(ctx0, key, layer.qwen4exp.ple_norm_key, hparams.f_norm_rms_eps, n_embd, hc, n_tokens);
    const query_norm = try groupedNorm(ctx0, hidden, layer.qwen4exp.ple_norm_query, hparams.f_norm_rms_eps, n_embd, hc, n_tokens);
    var score = ggml.ggml_sum_rows(ctx0, ggml.ggml_mul(ctx0, key_norm, query_norm));
    score = ggml.ggml_scale(ctx0, score, 1.0 / @sqrt(@as(f32, @floatFromInt(n_embd))));
    const magnitude = ggml.ggml_sqrt(ctx0, ggml.ggml_clamp(ctx0, ggml.ggml_abs(ctx0, score), 1e-6, std.math.inf(f32)));
    const sign = ggml.ggml_div(ctx0, score, ggml.ggml_clamp(ctx0, ggml.ggml_abs(ctx0, score), 1e-30, std.math.inf(f32)));
    const gate = try ctx0.sigmoid(ggml.ggml_mul(ctx0, sign, magnitude));

    const value3 = ggml.ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    const value_hc = try ctx0.repeat_4d(value3, n_embd, hc, n_tokens, 1);
    const gated = ggml.ggml_mul(ctx0, value_hc, gate);
    var normalized = ggml.ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens);
    normalized = ggml.ggml_reshape_3d(ctx0, normalized, n_embd, hc, n_tokens);
    normalized = ggml.ggml_rms_norm(ctx0, normalized, hparams.f_norm_rms_eps);
    normalized = ggml.ggml_mul(ctx0, normalized, try requireTensor(layer.qwen4exp.ple_norm_conv));
    normalized = ggml.ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs);

    const mem = @as(*const llama.llama_memory_context_i_struct, @ptrCast(inp_rs.mctx));
    const rs_ptr = mem.rs orelse return BuildError.MissingMemoryContext;
    const rs: *const llama.recurrent_cache.RecurrentCache = @ptrCast(@alignCast(rs_ptr));
    const conv_cache = rs.get_ple_l(@intCast(il)) orelse return BuildError.MissingMemoryContext;
    const kernel = try requireTensor(layer.qwen4exp.ple_conv1d);
    const conv_width = kernel.*.dims[0];
    const dilation: i64 = @intCast(qp.ple_ngram_size);
    if (conv_width < 1 or dilation < 1) return BuildError.InvalidArgument;
    const history = (conv_width - 1) * dilation;
    const state_width = history * hc_dim;
    if (state_width == 0 or conv_cache.*.dims[0] < state_width * rs.size) return BuildError.InvalidArgument;
    if (n_seqs > rs.size or @as(i64, rs.head) + n_seqs > rs.size) return BuildError.InvalidArgument;

    const states = graph.build_rs_impl(
        base,
        conv_cache,
        try requireTensor(inp_rs.s_copy_main),
        try requireTensor(inp_rs.s_copy_extra),
        @intCast(state_width),
        @intCast(n_seqs),
        @intCast(n_seqs),
        rs.head,
        rs.size,
        rs.rs_z,
        ggml.ggml_get_rows,
    );
    const history3 = ggml.ggml_reshape_3d(ctx0, states, history, hc_dim, n_seqs);
    const conv_input = ggml.ggml_concat(ctx0, history3, ggml.ggml_transpose(ctx0, normalized), 0);
    const conv_input_channels_first = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, conv_input));
    const tail = ggml.ggml_view_3d(
        ctx0,
        conv_input,
        history,
        hc_dim,
        n_seqs,
        conv_input.*.strides[1],
        conv_input.*.strides[2],
        @as(usize, @intCast(n_seq_tokens)) * conv_input.*.strides[0],
    );
    const dst = ggml.ggml_view_1d(
        ctx0,
        conv_cache,
        state_width * n_seqs,
        @as(usize, rs.head) * @as(usize, @intCast(state_width)) * conv_cache.*.type_.type_size(),
    );
    try expandOrWarn(base.gf, ggml.ggml_cpy(ctx0, try ctx0.cont_1d(tail, state_width * n_seqs), dst), "ple_conv_cache");

    var conv_out: ?*ggml.ggml_tensor = null;
    for (0..@intCast(conv_width)) |tap| {
        const lag: i64 = (conv_width - 1 - @as(i64, @intCast(tap))) * dilation;
        const source_offset = history - lag;
        const source = ggml.ggml_view_3d(
            ctx0,
            conv_input_channels_first,
            hc_dim,
            n_seq_tokens,
            n_seqs,
            conv_input_channels_first.*.strides[1],
            conv_input_channels_first.*.strides[2],
            @as(usize, @intCast(source_offset)) * conv_input_channels_first.*.strides[1],
        );
        var weight = ggml.ggml_view_2d(
            ctx0,
            kernel,
            1,
            hc_dim,
            kernel.*.strides[2],
            @as(usize, tap) * kernel.*.type_.type_size(),
        );
        weight = ggml.ggml_permute(ctx0, weight, 1, 0, 2, 3);
        const product = ggml.ggml_mul(ctx0, source, weight);
        conv_out = if (conv_out) |acc| ggml.ggml_add(ctx0, acc, product) else product;
    }
    var out = try requireTensor(conv_out);
    out = try ctx0.silu(out);
    out = ggml.ggml_reshape_3d(ctx0, out, n_embd, hc, n_tokens);
    base.cb(out, "ple_conv_out", il);
    return ggml.ggml_add(ctx0, hidden, ggml.ggml_add(ctx0, gated, out));
}

fn ctx0RepeatEmbedding(base: *llm_graph_context, tok_embd: *ggml.ggml_tensor) BuildError!*ggml.ggml_tensor {
    const input = graph.build_inp_embd_impl(base, tok_embd);
    return base.ctx0.repeat_4d(
        ggml.ggml_reshape_3d(base.ctx0, input, base.n_embd, 1, base.n_tokens),
        base.n_embd,
        @intCast(base.hparams.qwen4exp.dsv4_hc_mult),
        base.n_tokens,
        1,
    );
}

pub const llm_build_qwen4exp = struct {
    pub fn init(model: llama_model, params: llm_graph_params) BuildError!void {
        const m = model orelse return BuildError.InvalidArgument;
        _ = params.res orelse return BuildError.InvalidArgument;
        var base = graph.llm_graph_context_init(params) orelse return BuildError.InitFailed;
        switch (params.gtype) {
            .LLM_GRAPH_TYPE_DEFAULT => try buildGraph(&base, m),
            .LLM_GRAPH_TYPE_DECODER_MTP => try buildMtpGraph(&base, m),
            else => return BuildError.UnsupportedMtp,
        }
    }
};

test "qwen4exp dense recurrent PLE QSA and MTP graphs build" {
    const allocator = std.testing.allocator;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 8 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);
    var cgraph = try ggml.ggml_cgraph.init(allocator, 2048);
    defer cgraph.deinit(allocator);

    var tokens = [_]i32{1};
    var pos = [_]i32{0};
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = 1;
    ubatch.token = &tokens[0];
    ubatch.pos = &pos;

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_ctx_train = 16;
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_expert = 2;
    hparams.n_expert_used = 1;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-5;
    hparams.f_norm_eps = 1e-5;
    hparams.rope_type = .LLAMA_ROPE_TYPE_IMROPE;
    hparams.rope_sections = .{ 1, 1, 1, 1 };
    hparams.qwen4exp.n_layer_all = 1;
    hparams.qwen4exp.dsv4_hc_mult = 2;
    hparams.qwen4exp.hc_low_rank = 2;
    hparams.ssm_d_conv = 2;
    hparams.ssm_d_inner = 4;
    hparams.ssm_d_state = 2;
    hparams.ssm_dt_rank = 2;
    hparams.ssm_n_group = 1;

    var dummy_eval_user_data: ggml.ggml_cb_user_data_struct = undefined;
    const cparams = llama.llama_cparams{
        .n_ctx = 16,
        .n_ctx_seq = 16,
        .n_batch = 1,
        .n_ubatch = 1,
        .n_seq_max = 1,
        .n_threads = 1,
        .n_threads_batch = 1,
        .rope_freq_base = 10000,
        .rope_freq_scale = 1,
        .n_ctx_orig_yarn = 0,
        .yarn_ext_factor = 0,
        .yarn_attn_factor = 0,
        .yarn_beta_fast = 0,
        .yarn_beta_slow = 0,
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
        .cb_eval_user_data = &dummy_eval_user_data,
    };

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 16);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 16);
    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.qwen4exp.hc_attn_norm = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.qwen4exp.hc_attn_down_inject = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, 4);
    layer.qwen4exp.hc_attn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 2, 16);
    layer.qwen4exp.hc_ffn_norm = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.qwen4exp.hc_ffn_down_inject = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, 4);
    layer.qwen4exp.hc_ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 2, 16);
    layer.qwen4exp.wqkv_z = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 12);
    layer.qwen4exp.ssm_beta_alpha_cat = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 4);
    layer.ssm_dt = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 2);
    layer.ssm_a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 2);
    layer.ssm_conv1d = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 2, 8);
    layer.ssm_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 2);
    layer.ssm_out = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 8);
    layer.wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 16);
    layer.wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 8);
    layer.wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 8);
    layer.wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 8);
    layer.attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    layer.attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    layer.ffn_gate_inp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.ffn_gate_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 8, 4, 2);
    layer.ffn_up_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 8, 4, 2);
    layer.ffn_down_exps = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 8, 2);
    layer.ffn_gate_inp_shexp = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 8);
    layer.ffn_gate_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 4);
    layer.ffn_up_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 4);
    layer.ffn_down_shexp = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 8);

    const hc_head_norm = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    const hc_head_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, 2);
    const hc_head_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 2, 16);
    var layers = [_]llama.llama_layer_struct{layer};
    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN4EXP;
    model.tok_embd = tok_embd;
    model.output = output;
    model.layers = &layers;
    model.qwen4exp = .{
        .hc_head_norm = hc_head_norm,
        .hc_head_down = hc_head_down,
        .hc_head_up = hc_head_up,
        .per_layer_tok_embd_scale = null,
    };

    var mem_ctx = llama.llama_memory_context_i_struct{ .kind = .none, .rs = @ptrCast(&tokens[0]) };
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
        .max_nodes = 2048,
    };
    var sched: ggml.ggml_backend_sched_struct = undefined;
    var backend: ggml.ggml_backend_struct = undefined;
    var cross: llama.llama_cross_struct = undefined;
    const params = llm_graph_params{
        .arch = .LLM_ARCH_QWEN4EXP,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = &sched,
        .backend_cpu = &backend,
        .cvec = null,
        .loras = null,
        .mctx = &mem_ctx,
        .cross = &cross,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llm_build_qwen4exp.init(&model, params);
    try std.testing.expect(res.t_logits != null);
    try std.testing.expect(res.t_rope_pos != null);
    try std.testing.expect(cgraph.graph.n_nodes > 0);

    hparams.qwen4exp.is_recurrent_arr[0] = true;
    var recurrent_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &hparams, 1, 16);
    defer recurrent_cache.deinit(allocator);
    mem_ctx.rs = @ptrCast(&recurrent_cache);

    var recurrent_graph = try ggml.ggml_cgraph.init(allocator, 4096);
    defer recurrent_graph.deinit(allocator);
    var recurrent_res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &recurrent_graph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 4096,
    };
    var recurrent_params = params;
    recurrent_params.hparams = hparams;
    recurrent_params.res = &recurrent_res;
    var recurrent_tokens = [_]i32{ 1, 2, 3 };
    var recurrent_pos = [_]i32{ 0, 1, 2 };
    var recurrent_ubatch = ubatch;
    recurrent_ubatch.n_tokens = 3;
    recurrent_ubatch.n_seq_tokens = 3;
    recurrent_ubatch.token = &recurrent_tokens[0];
    recurrent_ubatch.pos = &recurrent_pos;
    recurrent_params.ubatch = recurrent_ubatch;
    recurrent_params.cparams.n_batch = 3;
    recurrent_params.cparams.n_ubatch = 3;
    try llm_build_qwen4exp.init(&model, recurrent_params);
    try std.testing.expect(recurrent_res.t_logits != null);
    try std.testing.expect(recurrent_graph.graph.n_nodes > 0);
    for (recurrent_graph.graph.nodes[0..@intCast(recurrent_graph.graph.n_nodes)]) |node| {
        try std.testing.expect(node.*.op != .SSM_CONV);
    }

    var ple_hparams = hparams;
    ple_hparams.qwen4exp.is_recurrent_arr[0] = false;
    ple_hparams.qwen4exp.is_ple_arr[0] = true;
    ple_hparams.qwen4exp.ple_n_heads = 1;
    ple_hparams.qwen4exp.ple_ngram_size = 2;
    ple_hparams.qwen4exp.ple_heads_per_ngram = 1;
    ple_hparams.qwen4exp.ple_conv_kernel = 2;
    ple_hparams.qwen4exp.ple_head_dim = 8;
    layer.qwen4exp.ple_key = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 16);
    layer.qwen4exp.ple_value = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 8);
    layer.qwen4exp.ple_norm_key = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.qwen4exp.ple_norm_query = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.qwen4exp.ple_norm_conv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    layer.qwen4exp.ple_conv1d = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 2, 1, 16);
    layers[0] = layer;
    model.tok_embd_per_layer = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 32);

    var ple_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &ple_hparams, 1, 16);
    defer ple_cache.deinit(allocator);
    mem_ctx.rs = @ptrCast(&ple_cache);
    var ple_graph = try ggml.ggml_cgraph.init(allocator, 8192);
    defer ple_graph.deinit(allocator);
    var ple_res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &ple_graph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 8192,
    };
    var ple_params = params;
    ple_params.hparams = ple_hparams;
    ple_params.res = &ple_res;
    try llm_build_qwen4exp.init(&model, ple_params);
    try std.testing.expect(ple_res.t_ple_embd != null);
    try std.testing.expect(ple_cache.get_ple_l(0) != null);
    try std.testing.expect(ple_graph.graph.n_nodes > 0);

    var qsa_hparams = hparams;
    qsa_hparams.qwen4exp.is_recurrent_arr[0] = false;
    qsa_hparams.qwen4exp.dsv4_compress_ratios[0] = 4;
    qsa_hparams.qwen4exp.indexer_kpool = 4;
    qsa_hparams.qwen4exp.indexer_top_k = 8;
    qsa_hparams.qwen4exp.indexer_head_size = 4;
    qsa_hparams.qwen4exp.indexer_n_head = 2;
    layer.qwen4exp.index_k_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 4);
    layer.qwen4exp.index_q_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 8);
    layer.qwen4exp.index_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    layer.qwen4exp.index_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 4);
    layers[0] = layer;

    var qsa_cache = try llama.recurrent_cache.RecurrentCache.initWithIndexSize(allocator, ggml_ctx, &qsa_hparams, 1, 1, 16);
    defer qsa_cache.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 1), qsa_cache.size);
    try std.testing.expectEqual(@as(i64, 16), qsa_cache.get_index_k_l(0).?.*.dims[1]);
    var kv_cache = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, 1, 16, 4, 2);
    defer kv_cache.deinit(allocator);
    mem_ctx = .{ .kind = .hybrid, .kv = @ptrCast(&kv_cache), .rs = @ptrCast(&qsa_cache) };
    var qsa_graph = try ggml.ggml_cgraph.init(allocator, 8192);
    defer qsa_graph.deinit(allocator);
    var qsa_res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &qsa_graph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 8192,
    };
    var qsa_params = params;
    qsa_params.hparams = qsa_hparams;
    qsa_params.res = &qsa_res;
    try llm_build_qwen4exp.init(&model, qsa_params);
    try std.testing.expect(qsa_res.t_qsa_pool_idxs != null);
    try std.testing.expect(qsa_res.t_qsa_pool_mask != null);
    try std.testing.expect(qsa_res.t_qsa_tail_idxs != null);
    try std.testing.expect(qsa_cache.get_index_k_l(0) != null);
    try std.testing.expect(qsa_graph.graph.n_nodes > 0);

    var mtp_hparams = hparams;
    mtp_hparams.n_layer = 1;
    mtp_hparams.nextn_predict_layers = 1;
    mtp_hparams.qwen4exp.n_layer_all = 2;
    mtp_hparams.qwen4exp.is_recurrent_arr[0] = false;
    mtp_hparams.qwen4exp.is_recurrent_arr[1] = false;
    mtp_hparams.qwen4exp.dsv4_compress_ratios = @splat(0);
    var mtp_layer = layer;
    mtp_layer.nextn.eh_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, 8);
    mtp_layer.nextn.enorm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 8);
    mtp_layer.nextn.hnorm = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    mtp_layer.nextn.hc_head_norm = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 8, 2);
    mtp_layer.nextn.hc_head_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 16, 2);
    mtp_layer.nextn.hc_head_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 2, 16);
    var mtp_layers = [_]llama.llama_layer_struct{ layers[0], mtp_layer };
    model.layers = &mtp_layers;
    var mtp_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &mtp_hparams, 2, 16);
    defer mtp_cache.deinit(allocator);
    var mtp_kv = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, 2, 16, 4, 2);
    defer mtp_kv.deinit(allocator);
    mem_ctx = .{ .kind = .hybrid, .kv = @ptrCast(&mtp_kv), .rs = @ptrCast(&mtp_cache) };
    var mtp_graph = try ggml.ggml_cgraph.init(allocator, 8192);
    defer mtp_graph.deinit(allocator);
    var mtp_res = llama.llm_graph_result{
        .t_tokens = null,
        .t_pos = null,
        .t_rs_copy = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &mtp_graph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 8192,
    };
    var mtp_params = params;
    mtp_params.hparams = mtp_hparams;
    mtp_params.gtype = .LLM_GRAPH_TYPE_DECODER_MTP;
    mtp_params.res = &mtp_res;
    try llm_build_qwen4exp.init(&model, mtp_params);
    try std.testing.expect(mtp_res.t_mtp_hidden != null);
    try std.testing.expect(mtp_res.t_h_nextn != null);
    try std.testing.expect(mtp_res.t_logits != null);
    try std.testing.expect(mtp_graph.graph.n_nodes > 0);
}
