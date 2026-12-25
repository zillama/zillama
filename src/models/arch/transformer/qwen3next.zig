// Notes:
// - Implements Qwen3Next mixed full-attention + recurrent (delta-net) layers.
// - Recurrent state reads/writes are backed by the runtime-provided RS cache.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor, MissingMemoryContext } || ggml.Error;

const chunk_size: i64 = 64; // vendor: CHUNK_SIZE

// Qwen4Exp uses the same gated-delta recurrence equations and tensor contract.
// The caller owns recurrent-state extraction and cache writeback.
pub fn buildDeltaNet(
    base: *llm_graph_context,
    q: *ggml.ggml_tensor,
    k: *ggml.ggml_tensor,
    v: *ggml.ggml_tensor,
    g: *ggml.ggml_tensor,
    beta: *ggml.ggml_tensor,
    state: *ggml.ggml_tensor,
    causal_mask: *ggml.ggml_tensor,
    identity: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    if (q.*.dims[2] > chunk_size) {
        return build_delta_net_chunking(base, q, k, v, g, beta, state, causal_mask, identity, il);
    }
    return build_delta_net_recurrent(base, q, k, v, g, beta, state, causal_mask, identity, il);
}

fn build_norm_gated(base: *llm_graph_context, input: *ggml.ggml_tensor, weights: ?*ggml.ggml_tensor, gate: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;

    const normalized = graph.build_norm_impl(
        ctx0,
        input,
        weights,
        null,
        1, // LLM_NORM_RMS
        il,
        base.hparams.n_norm_groups,
        base.hparams.f_norm_group_eps,
        base.hparams.f_norm_eps,
        base.hparams.f_norm_rms_eps,
    );

    const gated_silu = try ctx0.silu(gate);
    return ggml.ggml_mul(ctx0, normalized, gated_silu);
}

fn build_delta_net_chunking(
    base: *llm_graph_context,
    q_in: *ggml.ggml_tensor,
    k_in: *ggml.ggml_tensor,
    v_in: *ggml.ggml_tensor,
    g_in: *ggml.ggml_tensor,
    beta_in: *ggml.ggml_tensor,
    state_in: *ggml.ggml_tensor,
    causal_mask: *ggml.ggml_tensor,
    identity: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    // Shapes follow vendor asserts (see vendor qwen3next.cpp).
    const S_k: i64 = q_in.*.dims[0];
    const H_k: i64 = q_in.*.dims[1];
    const n_tokens: i64 = q_in.*.dims[2];
    const n_seqs: i64 = q_in.*.dims[3];

    const S_v: i64 = v_in.*.dims[0];
    const H_v: i64 = v_in.*.dims[1];

    var q = q_in;
    var k = k_in;
    var v = v_in;
    var g = g_in;
    var beta = beta_in;
    var state = state_in;

    // TODO(vendor): can this ever be false?
    const use_qk_l2norm = true;
    if (use_qk_l2norm) {
        const eps_norm: f32 = hparams.f_norm_rms_eps;
        q = try ctx0.l2_norm(q, eps_norm);
        k = try ctx0.l2_norm(k, eps_norm);
    }

    const scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(S_v)));
    q = ggml.ggml_scale(ctx0, q, scale);

    beta = try ctx0.sigmoid(beta);

    const causal_diag_mask = ggml.ggml_add(ctx0, causal_mask, identity);

    base.cb(q, "q_in", il);
    base.cb(k, "k_in", il);
    base.cb(v, "v_in", il);
    base.cb(beta, "beta_in", il);
    base.cb(g, "g_in", il);

    q = try ctx0.cont_4d(ggml.ggml_permute(ctx0, q, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    k = try ctx0.cont_4d(ggml.ggml_permute(ctx0, k, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    v = try ctx0.cont_4d(ggml.ggml_permute(ctx0, v, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    // g input is [1, H, tokens, seqs]; map source axes (1,2,0,3) to get
    // [tokens, 1, H, seqs] matching the cumsum reshape/broadcast below.
    g = try ctx0.cont_4d(ggml.ggml_permute(ctx0, g, 1, 2, 0, 3), n_tokens, 1, H_k, n_seqs);

    // beta input is [1, H, tokens, seqs]; source-to-destination permute maps
    // source axes (0,2,1,3) so the result is [1, tokens, H, seqs] for broadcast
    // against v [S_v, tokens, H, seqs].
    beta = ggml.ggml_cont(ctx0, ggml.ggml_permute(ctx0, beta, 0, 2, 1, 3));
    state = ggml.ggml_reshape_4d(ctx0, state, S_v, S_v, H_v, n_seqs);

    base.cb(q, "q_perm", il);
    base.cb(k, "k_perm", il);
    base.cb(v, "v_perm", il);
    base.cb(beta, "beta_perm", il);
    base.cb(g, "g_perm", il);
    base.cb(state, "state_in", il);

    const pad: i64 = @mod(chunk_size - @mod(n_tokens, chunk_size), chunk_size);
    const n_chunks: i64 = @divExact(n_tokens + pad, chunk_size);

    const pad_i32: i32 = @intCast(pad);

    q = try ctx0.pad(q, 0, pad_i32, 0, 0);
    k = try ctx0.pad(k, 0, pad_i32, 0, 0);
    v = try ctx0.pad(v, 0, pad_i32, 0, 0);
    g = try ctx0.pad(g, pad_i32, 0, 0, 0);
    beta = try ctx0.pad(beta, 0, pad_i32, 0, 0);

    base.cb(q, "q_pad", il);
    base.cb(k, "k_pad", il);
    base.cb(v, "v_pad", il);
    base.cb(beta, "beta_pad", il);
    base.cb(g, "g_pad", il);

    if (!v.can_repeat(beta) or !k.can_repeat(beta)) return BuildError.InvalidArgument;
    const v_beta = ggml.ggml_mul(ctx0, v, beta);
    const k_beta = ggml.ggml_mul(ctx0, k, beta);

    base.cb(v_beta, "v_beta", il);
    base.cb(k_beta, "k_beta", il);

    const chunked_mask = ggml.ggml_view_4d(
        ctx0,
        causal_mask,
        chunk_size,
        chunk_size,
        causal_mask.*.dims[2],
        causal_mask.*.dims[3],
        causal_mask.*.strides[1],
        causal_mask.*.strides[2],
        causal_mask.*.strides[3],
        0,
    );

    const chunked_diag_mask = ggml.ggml_view_4d(
        ctx0,
        causal_diag_mask,
        chunk_size,
        chunk_size,
        causal_diag_mask.*.dims[2],
        causal_diag_mask.*.dims[3],
        causal_diag_mask.*.strides[1],
        causal_diag_mask.*.strides[2],
        causal_diag_mask.*.strides[3],
        0,
    );

    const chunked_identity = ggml.ggml_view_4d(
        ctx0,
        identity,
        chunk_size,
        chunk_size,
        identity.*.dims[2],
        identity.*.dims[3],
        identity.*.strides[1],
        identity.*.strides[2],
        identity.*.strides[3],
        0,
    );

    q = try ctx0.cont_4d(q, S_k, chunk_size, n_chunks, H_k * n_seqs);
    k = try ctx0.cont_4d(k, S_k, chunk_size, n_chunks, H_k * n_seqs);
    const k_beta_c = try ctx0.cont_4d(k_beta, S_k, chunk_size, n_chunks, H_k * n_seqs);
    v = try ctx0.cont_4d(v, S_v, chunk_size, n_chunks, H_v * n_seqs);
    const v_beta_c = try ctx0.cont_4d(v_beta, S_v, chunk_size, n_chunks, H_v * n_seqs);

    g = try ctx0.cont_4d(g, chunk_size, 1, n_chunks, H_k * n_seqs);
    beta = try ctx0.cont_4d(beta, 1, chunk_size, n_chunks, H_k * n_seqs);

    const g_cumsum = try ctx0.cumsum(g);
    base.cb(g_cumsum, "g_cumsum", il);

    const gcs_i = try ctx0.cont_4d(g_cumsum, chunk_size, 1, n_chunks, H_v * n_seqs);
    const gcs_j = try ctx0.cont_4d(g_cumsum, 1, chunk_size, n_chunks, H_v * n_seqs);

    const gcs_j_broadcast = try ctx0.repeat_4d(gcs_j, chunk_size, chunk_size, n_chunks, H_v * n_seqs);
    var decay_mask = ggml.ggml_sub(ctx0, gcs_j_broadcast, gcs_i);

    base.cb(decay_mask, "decay_mask", il);

    decay_mask = ggml.ggml_mul(ctx0, decay_mask, chunked_diag_mask);
    decay_mask = try ctx0.exp(decay_mask);
    decay_mask = ggml.ggml_mul(ctx0, decay_mask, chunked_diag_mask);

    const kmulkbeta = ggml.ggml_mul_mat(ctx0, k, k_beta_c);

    const k_decay = ggml.ggml_mul(ctx0, kmulkbeta, decay_mask);
    var attn = ggml.ggml_neg(ctx0, ggml.ggml_mul(ctx0, k_decay, chunked_mask));

    base.cb(attn, "attn_pre_solve", il);

    const attn_lower = ggml.ggml_mul(ctx0, attn, chunked_mask);
    if (!attn_lower.can_repeat(chunked_identity)) return BuildError.InvalidArgument;
    const repeated_chunked_identity = try ctx0.repeat_4d(chunked_identity, attn_lower.*.dims[0], attn_lower.*.dims[1], attn_lower.*.dims[2], attn_lower.*.dims[3]);
    const lhs = ggml.ggml_sub(ctx0, repeated_chunked_identity, attn_lower);

    const lin_solve = try ctx0.solve_tri(lhs, attn, true, true, false);
    attn = ggml.ggml_mul(ctx0, lin_solve, chunked_mask);
    attn = ggml.ggml_add(ctx0, attn, chunked_identity);

    base.cb(attn, "attn_solved", il);

    v = ggml.ggml_mul_mat(ctx0, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, v_beta_c)), attn);

    const g_cumsum_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, g_cumsum));
    const gexp = try ctx0.exp(g_cumsum_t);

    const kbeta_gexp = ggml.ggml_mul(ctx0, k_beta_c, gexp);
    base.cb(kbeta_gexp, "kbeta_gexp", il);

    const k_cumdecay = ggml.ggml_cont(
        ctx0,
        ggml.ggml_transpose(
            ctx0,
            ggml.ggml_mul_mat(ctx0, attn, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, kbeta_gexp))),
        ),
    );

    base.cb(k_cumdecay, "k_cumdecay", il);

    var core_attn_out: ?*ggml.ggml_tensor = null;
    var new_state = ggml.ggml_dup(ctx0, state);
    base.cb(new_state, "new_state", il);

    var chunk: i64 = 0;
    while (chunk < n_chunks) : (chunk += 1) {
        const chunk_offs: usize = @intCast(@as(i64, @intCast(k.*.strides[2])) * chunk);

        const k_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, k, k.*.dims[0], chunk_size, 1, k.*.dims[3], k.*.strides[1], k.*.strides[2], k.*.strides[3], chunk_offs));
        const q_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, q, q.*.dims[0], chunk_size, 1, q.*.dims[3], q.*.strides[1], q.*.strides[2], q.*.strides[3], chunk_offs));
        const v_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, v, v.*.dims[0], chunk_size, 1, v.*.dims[3], v.*.strides[1], v.*.strides[2], v.*.strides[3], chunk_offs));

        const g_cs_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, g_cumsum, chunk_size, g_cumsum.*.dims[1], 1, g_cumsum.*.dims[3], g_cumsum.*.strides[1], g_cumsum.*.strides[2], g_cumsum.*.strides[3], @intCast(@as(i64, @intCast(g_cumsum.*.strides[2])) * chunk)));
        const g_cs_chunk_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, g_cs_chunk));

        const decay_mask_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, decay_mask, decay_mask.*.dims[0], chunk_size, 1, decay_mask.*.dims[3], decay_mask.*.strides[1], decay_mask.*.strides[2], decay_mask.*.strides[3], chunk_offs));
        const k_cumdecay_chunk = ggml.ggml_cont(ctx0, ggml.ggml_view_4d(ctx0, k_cumdecay, k_cumdecay.*.dims[0], chunk_size, 1, k_cumdecay.*.dims[3], k_cumdecay.*.strides[1], k_cumdecay.*.strides[2], k_cumdecay.*.strides[3], chunk_offs));

        const gexp_chunk = try ctx0.exp(g_cs_chunk_t);

        // attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        attn = ggml.ggml_mul_mat(ctx0, k_chunk, q_chunk);
        attn = ggml.ggml_mul(ctx0, attn, decay_mask_chunk);
        attn = ggml.ggml_mul(ctx0, attn, ggml.ggml_add(ctx0, chunked_identity, chunked_mask));

        const state_t = try ctx0.cont_4d(ggml.ggml_permute(ctx0, new_state, 1, 0, 2, 3), S_v, S_v, 1, H_v * n_seqs);

        const v_prime = ggml.ggml_mul_mat(ctx0, state_t, k_cumdecay_chunk);

        const v_new = ggml.ggml_sub(ctx0, try ctx0.repeat(v_chunk, v_prime), v_prime);
        const v_new_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, v_new));

        const q_g_exp = ggml.ggml_mul(ctx0, q_chunk, gexp_chunk);
        const attn_inter = ggml.ggml_mul_mat(ctx0, state_t, q_g_exp);

        const v_attn = ggml.ggml_mul_mat(ctx0, v_new_t, attn);
        const core_attn_out_chunk = ggml.ggml_add(ctx0, attn_inter, v_attn);

        core_attn_out = if (core_attn_out == null)
            core_attn_out_chunk
        else
            try ctx0.concat(core_attn_out.?, core_attn_out_chunk, 1);

        const g_cum_last = ggml.ggml_cont(
            ctx0,
            ggml.ggml_view_4d(
                ctx0,
                g_cs_chunk_t,
                g_cs_chunk_t.*.dims[0],
                1,
                g_cs_chunk_t.*.dims[2],
                g_cs_chunk_t.*.dims[3],
                g_cs_chunk_t.*.strides[1],
                g_cs_chunk_t.*.strides[2],
                g_cs_chunk_t.*.strides[3],
                @intCast(@as(i64, @intCast(g_cs_chunk_t.*.strides[0])) * (g_cs_chunk_t.*.dims[1] - 1)),
            ),
        );

        const gexp_last = ggml.ggml_reshape_4d(
            ctx0,
            try ctx0.exp(g_cum_last),
            1,
            1,
            g_cum_last.*.dims[0] * g_cum_last.*.dims[2],
            g_cum_last.*.dims[3],
        );

        const g_cum_last_3d = ggml.ggml_reshape_3d(ctx0, g_cum_last, g_cum_last.*.dims[0], g_cum_last.*.dims[2], g_cum_last.*.dims[3]);
        const g_cumsum_3d = ggml.ggml_reshape_3d(ctx0, g_cs_chunk, g_cs_chunk.*.dims[0], g_cs_chunk.*.dims[2], g_cs_chunk.*.dims[3]);

        const g_diff = ggml.ggml_neg(ctx0, ggml.ggml_sub(ctx0, g_cumsum_3d, g_cum_last_3d));
        const g_diff_exp = try ctx0.exp(g_diff);

        const key_gdiff = ggml.ggml_mul(
            ctx0,
            k_chunk,
            ggml.ggml_reshape_4d(
                ctx0,
                g_diff_exp,
                1,
                g_diff_exp.*.dims[0],
                g_diff_exp.*.dims[1],
                g_diff_exp.*.dims[2] * g_diff_exp.*.dims[3],
            ),
        );

        const kgdmulvnew = ggml.ggml_mul_mat(ctx0, v_new_t, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, key_gdiff)));

        new_state = ggml.ggml_add(
            ctx0,
            ggml.ggml_mul(ctx0, new_state, ggml.ggml_reshape_4d(ctx0, gexp_last, gexp_last.*.dims[0], gexp_last.*.dims[1], H_v, n_seqs)),
            ggml.ggml_reshape_4d(ctx0, kgdmulvnew, kgdmulvnew.*.dims[0], kgdmulvnew.*.dims[1], H_v, n_seqs),
        );
    }

    const core_attn_out_c = try ctx0.cont_4d(core_attn_out.?, S_v, chunk_size * n_chunks, H_v, n_seqs);
    const output_tokens = ggml.ggml_view_4d(
        ctx0,
        core_attn_out_c,
        S_v,
        n_tokens,
        H_v,
        n_seqs,
        core_attn_out_c.*.strides[1],
        core_attn_out_c.*.strides[2],
        core_attn_out_c.*.strides[3],
        0,
    );
    base.cb(output_tokens, "output_tokens", il);

    const flat_output = try ctx0.cont_1d(ggml.ggml_permute(ctx0, output_tokens, 0, 2, 1, 3), S_v * H_v * n_tokens * n_seqs);
    const flat_state = try ctx0.cont_1d(new_state, S_v * S_v * H_v * n_seqs);

    return ctx0.concat(flat_output, flat_state, 0);
}

fn build_delta_net_recurrent(
    base: *llm_graph_context,
    q_in: *ggml.ggml_tensor,
    k_in: *ggml.ggml_tensor,
    v_in: *ggml.ggml_tensor,
    g_in: *ggml.ggml_tensor,
    beta_in: *ggml.ggml_tensor,
    state_in: *ggml.ggml_tensor,
    causal_mask: *ggml.ggml_tensor,
    identity: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const S_k: i64 = q_in.*.dims[0];
    _ = S_k;
    const H_k: i64 = q_in.*.dims[1];
    const n_tokens: i64 = q_in.*.dims[2];
    const n_seqs: i64 = q_in.*.dims[3];

    const S_v: i64 = v_in.*.dims[0];
    const H_v: i64 = v_in.*.dims[1];

    var q = q_in;
    var k = k_in;
    var v = v_in;
    var g = g_in;
    var beta = beta_in;
    var state = state_in;

    const use_qk_l2norm = true;
    if (use_qk_l2norm) {
        const eps_norm: f32 = hparams.f_norm_rms_eps;
        q = try ctx0.l2_norm(q, eps_norm);
        k = try ctx0.l2_norm(k, eps_norm);
    }

    const scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(S_v)));
    q = ggml.ggml_scale(ctx0, q, scale);

    beta = try ctx0.sigmoid(beta);

    const causal_diag_mask = ggml.ggml_add(ctx0, causal_mask, identity);

    base.cb(q, "q_in", il);
    base.cb(k, "k_in", il);
    base.cb(v, "v_in", il);
    base.cb(beta, "beta_in", il);
    base.cb(g, "g_in", il);

    q = try ctx0.cont_4d(ggml.ggml_permute(ctx0, q, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    k = try ctx0.cont_4d(ggml.ggml_permute(ctx0, k, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    v = try ctx0.cont_4d(ggml.ggml_permute(ctx0, v, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    // g input is [1, H, tokens, seqs]; map source axes (1,2,0,3) to get
    // [tokens, 1, H, seqs] matching the cumsum reshape/broadcast below.
    g = try ctx0.cont_4d(ggml.ggml_permute(ctx0, g, 1, 2, 0, 3), n_tokens, 1, H_k, n_seqs);

    beta = ggml.ggml_cont(ctx0, ggml.ggml_permute(ctx0, beta, 0, 2, 1, 3));
    state = ggml.ggml_reshape_4d(ctx0, state, S_v, S_v, H_v, n_seqs);

    base.cb(q, "q_perm", il);
    base.cb(k, "k_perm", il);
    base.cb(v, "v_perm", il);
    base.cb(beta, "beta_perm", il);
    base.cb(g, "g_perm", il);
    base.cb(state, "state_in", il);

    if (!v.can_repeat(beta) or !k.can_repeat(beta)) return BuildError.InvalidArgument;
    const v_beta = ggml.ggml_mul(ctx0, v, beta);
    const k_beta = ggml.ggml_mul(ctx0, k, beta);

    const g_cumsum = try ctx0.cumsum(g);

    base.cb(k_beta, "k_beta", il);
    base.cb(v_beta, "v_beta", il);
    base.cb(g_cumsum, "g_cumsum", il);

    const gcs_i = try ctx0.cont_4d(g_cumsum, n_tokens, 1, H_v, n_seqs);
    const gcs_j = try ctx0.cont_4d(g_cumsum, 1, n_tokens, H_v, n_seqs);

    const gcs_j_broadcast = try ctx0.repeat_4d(gcs_j, n_tokens, n_tokens, H_v, n_seqs);
    var decay_mask = ggml.ggml_sub(ctx0, gcs_j_broadcast, gcs_i);

    decay_mask = ggml.ggml_mul(ctx0, decay_mask, causal_diag_mask);
    decay_mask = try ctx0.exp(decay_mask);
    decay_mask = ggml.ggml_mul(ctx0, decay_mask, causal_diag_mask);

    base.cb(decay_mask, "decay_mask", il);

    const kmulkbeta = ggml.ggml_mul_mat(ctx0, k, k_beta);
    base.cb(kmulkbeta, "kmulkbeta", il);

    const k_decay = ggml.ggml_mul(ctx0, kmulkbeta, decay_mask);
    var attn = ggml.ggml_neg(ctx0, ggml.ggml_mul(ctx0, k_decay, causal_mask));

    base.cb(attn, "attn_pre_rec", il);

    const attn_lower = ggml.ggml_mul(ctx0, attn, causal_mask);
    if (!attn_lower.can_repeat(identity)) return BuildError.InvalidArgument;
    // Use repeat_4d directly because ggml-zig's `repeat(a, b)` asserts `a.can_repeat(b)` instead of `b.can_repeat(a)`.
    const repeated_identity = try ctx0.repeat_4d(identity, attn_lower.*.dims[0], attn_lower.*.dims[1], attn_lower.*.dims[2], attn_lower.*.dims[3]);
    const lhs = ggml.ggml_sub(ctx0, repeated_identity, attn_lower);

    const lin_solve = try ctx0.solve_tri(lhs, attn, true, true, false);
    attn = ggml.ggml_mul(ctx0, lin_solve, causal_mask);
    attn = ggml.ggml_add(ctx0, attn, identity);

    // value = attn @ v_beta
    v = ggml.ggml_mul_mat(ctx0, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, v_beta)), attn);
    base.cb(v, "value_beta", il);

    const g_cumsum_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, g_cumsum));
    const gexp = try ctx0.exp(g_cumsum_t);
    base.cb(gexp, "g_cum_exp", il);

    const kbeta_gexp = ggml.ggml_mul(ctx0, k_beta, gexp);
    base.cb(kbeta_gexp, "kbeta_gexp", il);

    const k_cumdecay = ggml.ggml_cont(
        ctx0,
        ggml.ggml_transpose(
            ctx0,
            ggml.ggml_mul_mat(ctx0, attn, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, kbeta_gexp))),
        ),
    );
    base.cb(k_cumdecay, "k_cumdecay", il);

    // attn = (q_i @ k_i.transpose(-1, -2) * decay_mask).masked_fill(mask, 0)
    attn = ggml.ggml_mul_mat(ctx0, k, q);
    attn = ggml.ggml_mul(ctx0, attn, decay_mask);
    attn = ggml.ggml_mul(ctx0, attn, ggml.ggml_add(ctx0, identity, causal_mask));
    base.cb(attn, "attn_decay_key", il);

    const state_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, state));

    const v_prime = ggml.ggml_mul_mat(ctx0, state_t, k_cumdecay);
    base.cb(v_prime, "v_prime", il);

    const v_new = ggml.ggml_sub(ctx0, try ctx0.repeat(v, v_prime), v_prime);
    const v_new_t = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, v_new));
    base.cb(v_new, "v_new", il);

    const q_g_exp = ggml.ggml_mul(ctx0, q, gexp);
    const attn_inter = ggml.ggml_mul_mat(ctx0, state_t, q_g_exp);
    base.cb(attn_inter, "attn_inter", il);

    const v_attn = ggml.ggml_mul_mat(ctx0, v_new_t, attn);
    base.cb(v_attn, "v_attn", il);

    const core_attn_out = ggml.ggml_add(ctx0, attn_inter, v_attn);
    base.cb(core_attn_out, "core_attn_out", il);

    const g_cum_last = ggml.ggml_cont(
        ctx0,
        ggml.ggml_view_4d(
            ctx0,
            g_cumsum_t,
            g_cumsum_t.*.dims[0],
            1,
            g_cumsum_t.*.dims[2],
            g_cumsum_t.*.dims[3],
            g_cumsum_t.*.strides[1],
            g_cumsum_t.*.strides[2],
            g_cumsum_t.*.strides[3],
            @intCast(@as(i64, @intCast(g_cumsum_t.*.strides[0])) * (g_cumsum_t.*.dims[1] - 1)),
        ),
    );
    base.cb(g_cum_last, "g_cum_last", il);

    const gexp_last = ggml.ggml_reshape_4d(
        ctx0,
        try ctx0.exp(g_cum_last),
        1,
        1,
        g_cum_last.*.dims[0] * g_cum_last.*.dims[2],
        g_cum_last.*.dims[3],
    );
    base.cb(gexp_last, "gexp_last", il);

    const g_cum_last_3d = ggml.ggml_reshape_3d(ctx0, g_cum_last, g_cum_last.*.dims[0], g_cum_last.*.dims[2], g_cum_last.*.dims[3]);
    base.cb(g_cum_last_3d, "g_cum_last_3d", il);

    const g_cumsum_3d = ggml.ggml_reshape_3d(ctx0, g_cumsum, g_cumsum.*.dims[0], g_cumsum.*.dims[2], g_cumsum.*.dims[3]);
    base.cb(g_cumsum_3d, "g_cumsum_3d", il);

    const g_diff = ggml.ggml_neg(ctx0, ggml.ggml_sub(ctx0, g_cumsum_3d, g_cum_last_3d));
    base.cb(g_diff, "g_diff", il);

    const g_diff_exp = try ctx0.exp(g_diff);
    base.cb(g_diff_exp, "g_diff_exp", il);

    const key_gdiff = ggml.ggml_mul(
        ctx0,
        k,
        ggml.ggml_reshape_4d(
            ctx0,
            g_diff_exp,
            1,
            g_diff_exp.*.dims[0],
            g_diff_exp.*.dims[1],
            g_diff_exp.*.dims[2] * g_diff_exp.*.dims[3],
        ),
    );
    base.cb(key_gdiff, "key_gdiff", il);

    const kgdmulvnew = ggml.ggml_mul_mat(ctx0, v_new_t, ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, key_gdiff)));
    base.cb(kgdmulvnew, "kgdmulvnew", il);

    state = ggml.ggml_add(ctx0, ggml.ggml_mul(ctx0, state, gexp_last), kgdmulvnew);
    base.cb(state, "new_state", il);

    const flat_output = try ctx0.cont_1d(ggml.ggml_permute(ctx0, core_attn_out, 0, 2, 1, 3), S_v * H_v * n_tokens * n_seqs);
    const flat_state = try ctx0.cont_1d(state, S_v * S_v * H_v * n_seqs);

    return ctx0.concat(flat_output, flat_state, 0);
}

fn build_layer_attn(
    base: *llm_graph_context,
    model: *llama_model_repr,
    cur_in: *ggml.ggml_tensor,
    inp_pos: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
    if (n_embd_head != @as(i64, @intCast(hparams.n_embd_head_k))) return BuildError.InvalidArgument;

    const layer = &model.layers.?[@intCast(il)];

    // Qwen3Next uses a single Q projection that outputs query + gate
    var Qcur_full = try ctx0.build_lora_mm(layer.wq, cur_in);
    base.cb(Qcur_full, "Qcur_full", il);

    Qcur_full = ggml.ggml_reshape_4d(ctx0, Qcur_full, n_embd_head * 2, base.n_head, base.n_tokens, 1);

    const Qcur_view = ggml.ggml_view_4d(
        ctx0,
        Qcur_full,
        n_embd_head,
        base.n_head,
        base.n_tokens,
        1,
        Qcur_full.*.strides[1],
        Qcur_full.*.strides[2],
        Qcur_full.*.strides[3],
        0,
    );

    const gate_view = ggml.ggml_view_4d(
        ctx0,
        Qcur_full,
        n_embd_head,
        base.n_head,
        base.n_tokens,
        1,
        Qcur_full.*.strides[1],
        Qcur_full.*.strides[2],
        Qcur_full.*.strides[3],
        @as(usize, @intCast(n_embd_head)) * Qcur_full.*.type_.type_size(),
    );

    base.cb(Qcur_view, "Qcur", il);
    base.cb(gate_view, "gate", il);

    var Qcur = try ctx0.cont_3d(Qcur_view, n_embd_head, base.n_head, base.n_tokens);
    base.cb(Qcur, "Qcur_reshaped", il);

    Qcur = graph.build_norm_impl(
        ctx0,
        Qcur,
        layer.attn_q_norm,
        null,
        1,
        il,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    base.cb(Qcur, "Qcur_normed", il);

    var Kcur = try ctx0.build_lora_mm(layer.wk, cur_in);
    base.cb(Kcur, "Kcur", il);

    var Vcur = try ctx0.build_lora_mm(layer.wv, cur_in);
    base.cb(Vcur, "Vcur", il);

    Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, n_embd_head, base.n_head_kv, base.n_tokens);
    Kcur = graph.build_norm_impl(
        ctx0,
        Kcur,
        layer.attn_k_norm,
        null,
        1,
        il,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    base.cb(Kcur, "Kcur_normed", il);

    const gate = ggml.ggml_cont_2d(ctx0, gate_view, n_embd_head * base.n_head, base.n_tokens);
    base.cb(gate, "gate_reshaped", il);

    Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, n_embd_head, base.n_head_kv, base.n_tokens);

    // RoPE
    Qcur = try ctx0.rope_ext(
        Qcur,
        inp_pos,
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

    Kcur = try ctx0.rope_ext(
        Kcur,
        inp_pos,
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

    base.cb(Qcur, "Qcur", il);
    base.cb(Kcur, "Kcur", il);
    base.cb(Vcur, "Vcur", il);

    const kq_scale: f32 = if (hparams.f_attention_scale == 0.0)
        1.0 / std.math.sqrt(@as(f32, @floatFromInt(n_embd_head)))
    else
        hparams.f_attention_scale;

    var attn = graph.build_attn_impl(
        base,
        null,
        null,
        null,
        Qcur,
        Kcur,
        Vcur,
        null,
        null,
        null,
        kq_scale,
        il,
    );
    base.cb(attn, "attn_pregate", il);

    const gate_sigmoid = try ctx0.sigmoid(gate);
    base.cb(gate_sigmoid, "gate_sigmoid", il);

    attn = ggml.ggml_mul(ctx0, attn, gate_sigmoid);
    base.cb(attn, "attn_gated", il);

    attn = try ctx0.build_lora_mm(layer.wo, attn);
    base.cb(attn, "attn_output", il);

    return attn;
}

fn build_layer_attn_linear(
    base: *llm_graph_context,
    model: *llama_model_repr,
    inp_rs: graph.llm_graph_input_rs,
    cur_in: *ggml.ggml_tensor,
    causal_mask: *ggml.ggml_tensor,
    identity: *ggml.ggml_tensor,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    const mem_ctx_ptr = base.mctx orelse return BuildError.MissingMemoryContext;
    const mem_ctx: *const llama.llama_memory_context_i_struct = @ptrCast(mem_ctx_ptr);
    const rs_cache_ptr = mem_ctx.rs orelse return BuildError.MissingMemoryContext;
    const rs_cache: *const llama.recurrent_cache.RecurrentCache = @ptrCast(@alignCast(rs_cache_ptr));

    const layer = &model.layers.?[@intCast(il)];

    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    const n_seqs: i64 = @intCast(base.ubatch.n_seqs);
    const head_k_dim: i64 = @intCast(hparams.ssm_d_state);
    const num_k_heads: i64 = @intCast(hparams.ssm_n_group);
    const num_v_heads: i64 = @intCast(hparams.ssm_dt_rank);
    const head_v_dim: i64 = @divExact(d_inner, num_v_heads);
    const n_seq_tokens: i64 = @intCast(base.ubatch.n_seq_tokens);

    // Input projections
    const mixed_qkvz = try ctx0.build_lora_mm(layer.ssm_in, cur_in);
    base.cb(mixed_qkvz, "linear_attn_mixed_qkvz", il);

    const mixed_ba = try ctx0.build_lora_mm(layer.ssm_beta_alpha, cur_in);
    base.cb(mixed_ba, "linear_attn_mixed_ba", il);

    const qkvz_new_dim: i64 = 2 * head_k_dim + 2 * head_v_dim * @divExact(num_v_heads, num_k_heads);
    const mixed_qkvz_reshaped = try ctx0.cont_4d(mixed_qkvz, qkvz_new_dim, num_k_heads, n_seq_tokens, n_seqs);

    const ba_new_dim: i64 = 2 * @divExact(num_v_heads, num_k_heads);
    const mixed_ba_reshaped = try ctx0.cont_4d(mixed_ba, ba_new_dim, num_k_heads, n_seq_tokens, n_seqs);

    const split_beta: i64 = @divExact(num_v_heads, num_k_heads);

    const b = ggml.ggml_view_4d(
        ctx0,
        mixed_ba_reshaped,
        split_beta,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_ba_reshaped.*.strides[1],
        mixed_ba_reshaped.*.strides[2],
        mixed_ba_reshaped.*.strides[3],
        0,
    );
    base.cb(b, "b", il);

    const a = ggml.ggml_view_4d(
        ctx0,
        mixed_ba_reshaped,
        split_beta,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_ba_reshaped.*.strides[1],
        mixed_ba_reshaped.*.strides[2],
        mixed_ba_reshaped.*.strides[3],
        @as(usize, @intCast(split_beta)) * mixed_ba_reshaped.*.type_.type_size(),
    );
    base.cb(a, "a", il);

    const alpha = try ctx0.cont_3d(a, num_v_heads, n_seq_tokens, n_seqs);

    const dt = layer.ssm_dt orelse return BuildError.MissingTensor;
    const alpha_biased = ggml.ggml_add(ctx0, alpha, dt);
    const alpha_softplus = try ctx0.softplus(alpha_biased);
    base.cb(alpha_softplus, "a_softplus", il);

    const a_scale = layer.ssm_a orelse return BuildError.MissingTensor;
    // Match `buildDeltaNet` input layout: [1, num_v_heads, n_seq_tokens, n_seqs].
    const gate = ggml.ggml_reshape_4d(ctx0, ggml.ggml_mul(ctx0, alpha_softplus, a_scale), 1, num_v_heads, n_seq_tokens, n_seqs);
    base.cb(gate, "gate", il);

    const split_q: i64 = head_k_dim;
    const split_k: i64 = head_k_dim;
    const split_v: i64 = head_v_dim * @divExact(num_v_heads, num_k_heads);
    const split_z: i64 = head_v_dim * @divExact(num_v_heads, num_k_heads);

    const query = ggml.ggml_view_4d(
        ctx0,
        mixed_qkvz_reshaped,
        split_q,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_qkvz_reshaped.*.strides[1],
        mixed_qkvz_reshaped.*.strides[2],
        mixed_qkvz_reshaped.*.strides[3],
        0,
    );
    base.cb(query, "q", il);

    const key = ggml.ggml_view_4d(
        ctx0,
        mixed_qkvz_reshaped,
        split_k,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_qkvz_reshaped.*.strides[1],
        mixed_qkvz_reshaped.*.strides[2],
        mixed_qkvz_reshaped.*.strides[3],
        @as(usize, @intCast(split_q)) * @sizeOf(f32),
    );
    base.cb(key, "k", il);

    const value = ggml.ggml_view_4d(
        ctx0,
        mixed_qkvz_reshaped,
        split_v,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_qkvz_reshaped.*.strides[1],
        mixed_qkvz_reshaped.*.strides[2],
        mixed_qkvz_reshaped.*.strides[3],
        @as(usize, @intCast(split_q + split_k)) * @sizeOf(f32),
    );
    base.cb(value, "v", il);

    const z = ggml.ggml_view_4d(
        ctx0,
        mixed_qkvz_reshaped,
        split_z,
        num_k_heads,
        n_seq_tokens,
        n_seqs,
        mixed_qkvz_reshaped.*.strides[1],
        mixed_qkvz_reshaped.*.strides[2],
        mixed_qkvz_reshaped.*.strides[3],
        @as(usize, @intCast(split_q + split_k + split_v)) * @sizeOf(f32),
    );
    base.cb(z, "z", il);

    const query_flat = try ctx0.cont_3d(query, head_k_dim * num_k_heads, n_seq_tokens, n_seqs);
    base.cb(query_flat, "query_flat", il);

    const key_flat = try ctx0.cont_3d(key, head_k_dim * num_k_heads, n_seq_tokens, n_seqs);
    base.cb(key_flat, "key_flat", il);

    const value_flat = try ctx0.cont_3d(value, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    base.cb(value_flat, "value_flat", il);

    // Get convolution states from cache
    const conv_states_all = rs_cache.get_r_l(@intCast(il));
    const ssm_states_all = rs_cache.get_s_l(@intCast(il));

    // Build the convolution states tensor
    const conv_states = graph.build_rs_impl(
        base,
        conv_states_all,
        inp_rs.s_copy_main.?,
        inp_rs.s_copy_extra.?,
        @intCast(hparams.n_embd_r()),
        @intCast(n_seqs),
        @intCast(n_seqs),
        rs_cache.head,
        rs_cache.size,
        rs_cache.rs_z,
        ggml.ggml_get_rows,
    );
    base.cb(conv_states, "conv_states", il);

    var qkv_mixed = try ctx0.concat(query_flat, key_flat, 0);
    qkv_mixed = try ctx0.concat(qkv_mixed, value_flat, 0);
    base.cb(qkv_mixed, "qkv_mixed", il);

    qkv_mixed = ggml.ggml_permute(ctx0, qkv_mixed, 1, 0, 2, 3);
    base.cb(qkv_mixed, "qkv_mixed_permuted", il);

    const qkv_dim: i64 = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    const conv_kernel = layer.ssm_conv1d orelse return BuildError.MissingTensor;
    const conv_kernel_size: i64 = conv_kernel.*.dims[0];
    const conv_channels: i64 = d_inner + 2 * @as(i64, @intCast(hparams.ssm_n_group)) * @as(i64, @intCast(hparams.ssm_d_state));

    const conv_states_reshaped = ggml.ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    base.cb(conv_states_reshaped, "conv_states_reshaped", il);

    const conv_input = try ctx0.concat(conv_states_reshaped, qkv_mixed, 0);
    base.cb(conv_input, "conv_input", il);

    // Update convolution state cache
    const last_conv_states = ggml.ggml_view_3d(
        ctx0,
        conv_input,
        conv_kernel_size - 1,
        conv_channels,
        n_seqs,
        conv_input.*.strides[1],
        conv_input.*.strides[2],
        @as(usize, @intCast(conv_input.*.dims[0] - (conv_kernel_size - 1))) * conv_input.*.type_.type_size(),
    );
    base.cb(last_conv_states, "last_conv_states", il);

    const last_conv_states_flat = ggml.ggml_view_1d(
        ctx0,
        last_conv_states,
        (conv_kernel_size - 1) * conv_channels * n_seqs,
        0,
    );

    const kv_head: u32 = rs_cache.head;
    const state_update_target = ggml.ggml_view_1d(
        ctx0,
        conv_states_all,
        (conv_kernel_size - 1) * conv_channels * n_seqs,
        @as(usize, kv_head) * @as(usize, @intCast((conv_kernel_size - 1) * conv_channels)) * conv_states_all.*.type_.type_size(),
    );
    base.cb(state_update_target, "state_update_target", il);

    base.gf.build_forward_expand(ggml.ggml_cpy(ctx0, last_conv_states_flat, state_update_target)) catch |err| {
        std.log.warn("qwen3next conv state build_forward_expand failed (layer {}): {}", .{ il, err });
        return BuildError.InitFailed;
    };
    base.cb(conv_states_all, "conv_states_updated", il);

    // Apply SSM convolution
    var conv_output_proper = try ctx0.ssm_conv(conv_input, conv_kernel);
    base.cb(conv_output_proper, "conv_output_raw", il);

    conv_output_proper = ggml.ggml_cont(ctx0, ggml.ggml_transpose(ctx0, conv_output_proper));
    base.cb(conv_output_proper, "conv_output_pre_silu", il);

    const conv_output_silu = try ctx0.silu(conv_output_proper);
    base.cb(conv_output_silu, "conv_output_silu", il);

    const conv_qkv_mix = ggml.ggml_cont_2d(ctx0, ggml.ggml_transpose(ctx0, conv_output_silu), qkv_dim, n_seq_tokens * n_seqs);
    base.cb(conv_qkv_mix, "conv_qkv_mix", il);

    var q_conv = ggml.ggml_view_2d(ctx0, conv_qkv_mix, head_k_dim * num_k_heads, n_seq_tokens * n_seqs, conv_qkv_mix.*.strides[1], 0);
    base.cb(q_conv, "q_conv", il);

    var k_conv = ggml.ggml_view_2d(
        ctx0,
        conv_qkv_mix,
        head_k_dim * num_k_heads,
        n_seq_tokens * n_seqs,
        conv_qkv_mix.*.strides[1],
        @as(usize, @intCast(head_k_dim * num_k_heads)) * conv_qkv_mix.*.type_.type_size(),
    );
    base.cb(k_conv, "k_conv", il);

    var v_conv = ggml.ggml_view_2d(
        ctx0,
        conv_qkv_mix,
        head_v_dim * num_v_heads,
        n_seq_tokens * n_seqs,
        conv_qkv_mix.*.strides[1],
        @as(usize, @intCast(2 * head_k_dim * num_k_heads)) * conv_qkv_mix.*.type_.type_size(),
    );
    base.cb(v_conv, "v_conv", il);

    q_conv = try ctx0.cont_4d(q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    k_conv = try ctx0.cont_4d(k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    v_conv = try ctx0.cont_4d(v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Match `buildDeltaNet` input layout: [1, num_v_heads, n_seq_tokens, n_seqs].
    const beta4 = try ctx0.cont_4d(b, 1, num_v_heads, n_seq_tokens, n_seqs);

    var state = graph.build_rs_impl(
        base,
        ssm_states_all,
        inp_rs.s_copy_main.?,
        inp_rs.s_copy_extra.?,
        @intCast(hparams.n_embd_s()),
        @intCast(n_seqs),
        @intCast(n_seqs),
        rs_cache.head,
        rs_cache.size,
        rs_cache.rs_z,
        ggml.ggml_get_rows,
    );
    state = ggml.ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim * num_v_heads, 1, n_seqs);
    base.cb(state, "state_predelta", il);

    if (num_k_heads != num_v_heads) {
        std.debug.assert(@mod(num_v_heads, num_k_heads) == 0);
        const repeat_factor: i64 = @divExact(num_v_heads, num_k_heads);

        const q_reshaped = ggml.ggml_reshape_3d(ctx0, q_conv, head_k_dim, 1, num_k_heads * n_seq_tokens * n_seqs);
        const k_reshaped = ggml.ggml_reshape_3d(ctx0, k_conv, head_k_dim, 1, num_k_heads * n_seq_tokens * n_seqs);

        const q_repeated = try ctx0.repeat_4d(q_reshaped, head_k_dim, repeat_factor, num_k_heads * n_seq_tokens * n_seqs, 1);
        const k_repeated = try ctx0.repeat_4d(k_reshaped, head_k_dim, repeat_factor, num_k_heads * n_seq_tokens * n_seqs, 1);

        q_conv = ggml.ggml_reshape_4d(ctx0, q_repeated, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
        k_conv = ggml.ggml_reshape_4d(ctx0, k_repeated, head_k_dim, num_k_heads * repeat_factor, n_seq_tokens, n_seqs);
    }

    base.cb(q_conv, "q_conv_predelta", il);
    base.cb(k_conv, "k_conv_predelta", il);
    base.cb(v_conv, "v_conv_predelta", il);

    const attn_out = if (n_seq_tokens > chunk_size)
        try build_delta_net_chunking(base, q_conv, k_conv, v_conv, gate, beta4, state, causal_mask, identity, il)
    else
        try build_delta_net_recurrent(base, q_conv, k_conv, v_conv, gate, beta4, state, causal_mask, identity, il);
    base.cb(attn_out, "attn_out", il);

    const output_flat_size: i64 = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
    const attn_out_1d = ggml.ggml_view_1d(ctx0, attn_out, output_flat_size, 0);
    base.cb(attn_out_1d, "attn_out_1d", il);

    const attn_out_final = try ctx0.cont_4d(attn_out_1d, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    base.cb(attn_out_final, "attn_out_reshaped", il);

    const state_flat_size: i64 = head_v_dim * head_v_dim * num_v_heads * n_seqs;
    const state_1d = ggml.ggml_view_1d(ctx0, attn_out, state_flat_size, @as(usize, @intCast(output_flat_size)) * attn_out.*.type_.type_size());
    base.cb(state_1d, "state_1d", il);

    // Update the recurrent states
    base.gf.build_forward_expand(
        ggml.ggml_cpy(
            ctx0,
            state_1d,
            ggml.ggml_view_1d(
                ctx0,
                ssm_states_all,
                @intCast(hparams.n_embd_s() * n_seqs),
                @as(usize, kv_head) * @as(usize, @intCast(hparams.n_embd_s())) * ssm_states_all.*.type_.type_size(),
            ),
        ),
    ) catch |err| {
        std.log.warn("qwen3next ssm state build_forward_expand failed (layer {}): {}", .{ il, err });
        return BuildError.InitFailed;
    };

    const attn_out_2d_final = ggml.ggml_cont_2d(ctx0, attn_out_final, head_v_dim, num_v_heads * n_seq_tokens * n_seqs);
    const z_2d = ggml.ggml_cont_2d(ctx0, z, head_v_dim, num_v_heads * n_seq_tokens * n_seqs);

    const attn_out_norm = try build_norm_gated(base, attn_out_2d_final, layer.ssm_norm, z_2d, il);

    const final_output = ggml.ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    base.cb(final_output, "final_output", il);

    var out = try ctx0.build_lora_mm(layer.ssm_out, final_output);
    base.cb(out, "linear_attn_out", il);

    out = ggml.ggml_cont_2d(ctx0, out, base.n_embd, n_seq_tokens * n_seqs);
    return out;
}

fn build_layer_ffn(base: *llm_graph_context, model: *llama_model_repr, cur: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const layer = &model.layers.?[@intCast(il)];

    if (layer.ffn_gate_inp != null) {
        const moe_out = graph.build_moe_ffn_impl(
            base,
            cur,
            layer.ffn_gate_inp.?,
            layer.ffn_up_exps.?,
            layer.ffn_gate_exps,
            layer.ffn_down_exps.?,
            null,
            @intCast(base.n_expert),
            @intCast(base.n_expert_used),
            .LLM_FFN_SILU,
            true,
            false,
            0.0,
            .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
            il,
        );
        base.cb(moe_out, "ffn_moe_out", il);

        if (layer.ffn_up_shexp != null) {
            var ffn_shexp = graph.build_ffn_impl(
                base,
                cur,
                layer.ffn_up_shexp,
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
            base.cb(ffn_shexp, "ffn_shexp", il);

            var shared_gate = try ctx0.build_lora_mm(layer.ffn_gate_inp_shexp, cur);
            base.cb(shared_gate, "shared_expert_gate", il);

            shared_gate = try ctx0.sigmoid(shared_gate);
            base.cb(shared_gate, "shared_expert_gate_sigmoid", il);

            shared_gate = try ctx0.repeat(shared_gate, ffn_shexp);
            base.cb(shared_gate, "shared_expert_gate_broadcast", il);

            ffn_shexp = ggml.ggml_mul(ctx0, ffn_shexp, shared_gate);
            base.cb(ffn_shexp, "ffn_shexp_gated", il);

            return ggml.ggml_add(ctx0, moe_out, ffn_shexp);
        }

        return moe_out;
    }

    // Dense FFN branch
    return graph.build_ffn_impl(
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
        @backingInt(llama.llm_ffn_op_type.LLM_FFN_SILU),
        @backingInt(llama.llm_ffn_gate_type.LLM_FFN_PAR),
        il,
    );
}

fn build_qwen3next_common(base: *llm_graph_context, model: *llama_model_repr) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);
    base.cb(inpL, "model.embed_tokens", -1);

    // Hybrid memory input (KV + recurrent RS).
    const mem_ctx_ptr = base.mctx orelse return BuildError.MissingMemoryContext;
    const mem_ctx: *const llama.llama_memory_context_i_struct = @ptrCast(mem_ctx_ptr);
    if (mem_ctx.rs == null) return BuildError.MissingMemoryContext;

    const inp_rs = graph.build_inp_rs_impl(base, mem_ctx_ptr, @intCast(base.ubatch.n_seqs));

    const inp_pos = graph.build_inp_pos_impl(base);
    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    const causal_fill = ggml.ggml_fill_inplace(
        ctx0,
        ggml.ggml_new_tensor_2d(ctx0, ggml.ggml_type.F32, @intCast(base.ubatch.n_seq_tokens), @intCast(base.ubatch.n_seq_tokens)),
        1.0,
    );
    const causal_mask = try ctx0.tri(causal_fill, .LOWER);
    const identity = ggml.ggml_sub(ctx0, try ctx0.tri(causal_fill, .LOWER_DIAG), causal_mask);

    base.gf.build_forward_expand(causal_mask) catch |err| {
        std.log.warn("qwen3next causal_mask build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
    base.gf.build_forward_expand(identity) catch |err| {
        std.log.warn("qwen3next identity build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };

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

        if (hparams.is_recurrent(@intCast(il))) {
            cur = try build_layer_attn_linear(base, model, inp_rs, cur, causal_mask, identity, il_i);
        } else {
            cur = try build_layer_attn(base, model, cur, inp_pos, il_i);
        }

        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpSA = ggml.ggml_get_rows(ctx0, inpSA, inp_out_ids.?);
        }

        cur = ggml.ggml_add(ctx0, cur, inpSA);
        base.cb(cur, "attn_residual", il_i);

        const ffn_residual = cur;

        const attn_post_norm = graph.build_norm_impl(
            ctx0,
            cur,
            layer.attn_post_norm,
            null,
            1,
            il_i,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        base.cb(attn_post_norm, "attn_post_norm", il_i);

        cur = try build_layer_ffn(base, model, attn_post_norm, il_i);
        base.cb(cur, "ffn_out", il_i);

        cur = ggml.ggml_add(ctx0, cur, ffn_residual);
        base.cb(cur, "post_moe", il_i);

        inpL = cur;
    }

    cur = graph.build_norm_impl(
        ctx0,
        inpL,
        model.output_norm,
        null,
        1,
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
        std.log.warn("qwen3next logits build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_qwen3next = struct {
    pub fn init(model: llama_model, params: llm_graph_params) BuildError!void {
        const m = model orelse return BuildError.InvalidArgument;
        const res = params.res orelse return BuildError.InvalidArgument;

        var gctx = graph.llm_graph_context_init(params) orelse return BuildError.InitFailed;
        try build_qwen3next_common(&gctx, m);
        _ = res;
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

test "qwen3next: minimal graph builds" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 8192);
    defer cgraph.deinit(allocator);

    // Minimal 1-layer, non-recurrent configuration.
    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_layer = 1;
    hparams.n_embd = 8;
    hparams.n_head_arr[0] = 1;
    hparams.n_head_kv_arr[0] = 1;
    hparams.n_embd_head_k = 8;
    hparams.n_embd_head_v = 8;
    hparams.n_rot = 8;
    hparams.f_norm_rms_eps = 1e-5;

    // Ensure is_recurrent returns false (default zeroed recurrent_layer_arr).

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

    var token: i32 = 1;
    var pos: i32 = 0;
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = 1;
    ubatch.token = @ptrCast(&token);
    ubatch.pos = @ptrCast(&pos);

    // Create dummy weights.
    const vocab: i64 = 32;
    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, vocab);

    // ggml_mul_mat expects weight dims[0] == input dims[0].
    // Qwen3Next wq projects to query+gate: 2 * head_dim * n_head.
    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, hparams.n_embd_head_v * 2);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, hparams.n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, hparams.n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, hparams.n_embd);

    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd_head_v);
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd_head_k);
    const attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, ff, hparams.n_embd);

    const out_norm = ggml.ggml_new_tensor_1d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd);
    const out = ggml.ggml_new_tensor_2d(ggml_ctx, ggml.ggml_type.F32, hparams.n_embd, vocab);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.attn_post_norm = attn_post_norm;
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3NEXT;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = out_norm;
    model.output_norm_b = null;
    model.layers = &layers;
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = out;

    // Provide minimal memory context with RS pointer present (even though unused).
    var rs_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &hparams, 1, 1);
    defer rs_cache.deinit(allocator);

    var mem_ctx = llama.llama_memory_context_i_struct{ .kind = .hybrid, .kv = null, .rs = @ptrCast(&rs_cache) };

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
        .max_nodes = 8192,
    };

    const params = llm_graph_params{
        .arch = model.arch,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = @ptrCast(&mem_ctx),
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llm_build_qwen3next.init(&model, params);
}

test "qwen3next builder: recurrent decode block threads rs state into logits" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 4096);
    defer cgraph.deinit(allocator);

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_layer = 1;
    hparams.n_embd = 8;
    hparams.n_head_arr[0] = 1;
    hparams.n_head_kv_arr[0] = 1;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_rot = 4;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.recurrent_layer_arr[0] = true;
    hparams.ssm_d_conv = 2;
    hparams.ssm_d_inner = 4;
    hparams.ssm_d_state = 4;
    hparams.ssm_n_group = 1;
    hparams.ssm_dt_rank = 1;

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

    var token: i32 = 3;
    var pos: i32 = 0;
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs = 1;
    ubatch.token = @ptrCast(&token);
    ubatch.pos = @ptrCast(&pos);

    const vocab: i64 = 8;
    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    const head_k_dim: i64 = @intCast(hparams.ssm_d_state);
    const num_k_heads: i64 = @intCast(hparams.ssm_n_group);
    const num_v_heads: i64 = @intCast(hparams.ssm_dt_rank);
    const head_v_dim: i64 = @divExact(d_inner, num_v_heads);
    const qkvz_dim: i64 = 2 * head_k_dim + 2 * head_v_dim * @divExact(num_v_heads, num_k_heads);
    const beta_alpha_dim: i64 = 2 * @divExact(num_v_heads, num_k_heads);
    const conv_channels: i64 = d_inner + 2 * num_k_heads * head_k_dim;
    const ff: i64 = 12;

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    const attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    const ssm_in = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), qkvz_dim * num_k_heads);
    const ssm_beta_alpha = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), beta_alpha_dim * num_k_heads);
    const ssm_dt = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, num_v_heads);
    const ssm_a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, num_v_heads);
    const ssm_conv1d = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.ssm_d_conv), conv_channels);
    const ssm_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_v_dim);
    const ssm_out = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, head_v_dim * num_v_heads, @intCast(hparams.n_embd));
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd));
    const out_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    const out = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_post_norm = attn_post_norm;
    layer.ssm_in = ssm_in;
    layer.ssm_beta_alpha = ssm_beta_alpha;
    layer.ssm_dt = ssm_dt;
    layer.ssm_a = ssm_a;
    layer.ssm_conv1d = ssm_conv1d;
    layer.ssm_norm = ssm_norm;
    layer.ssm_out = ssm_out;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3NEXT;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = out_norm;
    model.output_norm_b = null;
    model.layers = &layers;
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = out;

    var rs_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &hparams, 1, 1);
    defer rs_cache.deinit(allocator);

    var mem_ctx = llama.llama_memory_context_i_struct{ .kind = .hybrid, .kv = null, .rs = @ptrCast(&rs_cache) };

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

    const params = llm_graph_params{
        .arch = model.arch,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = @ptrCast(&mem_ctx),
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llm_build_qwen3next.init(&model, params);
    try std.testing.expect(res.t_logits != null);
    try std.testing.expect(res.t_rs_copy != null);
    try std.testing.expectEqual(@as(i64, 1), res.t_rs_copy.?.dims[0]);

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var ssm_conv_count: usize = 0;
    var cumsum_count: usize = 0;
    var solve_tri_count: usize = 0;
    var get_rows_count: usize = 0;
    var cpy_count: usize = 0;
    var rope_count: usize = 0;
    var set_rows_count: usize = 0;

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .SSM_CONV => ssm_conv_count += 1,
            .CUMSUM => cumsum_count += 1,
            .SOLVE_TRI => solve_tri_count += 1,
            .GET_ROWS => get_rows_count += 1,
            .CPY => cpy_count += 1,
            .ROPE => rope_count += 1,
            .SET_ROWS => set_rows_count += 1,
            else => {},
        }
    }

    try std.testing.expect(ssm_conv_count >= 1);
    try std.testing.expect(cumsum_count >= 1);
    try std.testing.expect(solve_tri_count >= 1);
    try std.testing.expect(get_rows_count >= 2);
    try std.testing.expect(cpy_count >= 2);
    try std.testing.expectEqual(@as(usize, 0), rope_count);
    try std.testing.expectEqual(@as(usize, 0), set_rows_count);

    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .SSM_CONV, 64));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .CUMSUM, 64));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .SOLVE_TRI, 64));
    try std.testing.expect(tensorHasAncestorOp(res.t_logits, .RMS_NORM, 64));
}

test "qwen3next builder: recurrent prefill threads multi-head gate and beta shapes" {
    const allocator = std.testing.allocator;

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 4096);
    defer cgraph.deinit(allocator);

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_layer = 1;
    hparams.n_embd = 8;
    hparams.n_head_arr[0] = 1;
    hparams.n_head_kv_arr[0] = 1;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_rot = 4;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.recurrent_layer_arr[0] = true;
    hparams.ssm_d_conv = 2;
    hparams.ssm_d_inner = 8;
    hparams.ssm_d_state = 4;
    hparams.ssm_n_group = 1;
    hparams.ssm_dt_rank = 2;

    var dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined;
    const cparams = llama.llama_cparams{
        .n_ctx = 16,
        .n_ctx_seq = 16,
        .n_batch = 3,
        .n_ubatch = 3,
        .n_seq_max = 1,
        .n_threads = 1,
        .n_threads_batch = 1,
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

    var tokens = [_]i32{ 1, 2, 3 };
    var pos = [_]i32{ 0, 1, 2 };
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 3;
    ubatch.n_seq_tokens = 3;
    ubatch.n_seqs = 1;
    ubatch.token = &tokens[0];
    ubatch.pos = &pos;

    const vocab: i64 = 8;
    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    const head_k_dim: i64 = @intCast(hparams.ssm_d_state);
    const num_k_heads: i64 = @intCast(hparams.ssm_n_group);
    const num_v_heads: i64 = @intCast(hparams.ssm_dt_rank);
    const head_v_dim: i64 = @divExact(d_inner, num_v_heads);
    const qkvz_dim: i64 = 2 * head_k_dim + 2 * head_v_dim * @divExact(num_v_heads, num_k_heads);
    const beta_alpha_dim: i64 = 2 * @divExact(num_v_heads, num_k_heads);
    const conv_channels: i64 = d_inner + 2 * num_k_heads * head_k_dim;
    const ff: i64 = 12;

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    layer.attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    layer.ssm_in = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), qkvz_dim * num_k_heads);
    layer.ssm_beta_alpha = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), beta_alpha_dim * num_k_heads);
    layer.ssm_dt = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, num_v_heads);
    layer.ssm_a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, num_v_heads);
    layer.ssm_conv1d = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.ssm_d_conv), conv_channels);
    layer.ssm_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, head_v_dim);
    layer.ssm_out = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, head_v_dim * num_v_heads, @intCast(hparams.n_embd));
    layer.ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    layer.ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), ff);
    layer.ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, @intCast(hparams.n_embd));

    var layers = [_]llama.llama_layer_struct{layer};
    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_QWEN3NEXT;
    model.type = 0;
    model.name = null;
    model.tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd));
    model.output_norm_b = null;
    model.layers = &layers;
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd), vocab);

    var rs_cache = try llama.recurrent_cache.RecurrentCache.init(allocator, ggml_ctx, &hparams, 1, 1);
    defer rs_cache.deinit(allocator);
    var mem_ctx = llama.llama_memory_context_i_struct{ .kind = .hybrid, .kv = null, .rs = @ptrCast(&rs_cache) };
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

    const params = llm_graph_params{
        .arch = model.arch,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = undefined,
        .backend_cpu = undefined,
        .cvec = null,
        .loras = null,
        .mctx = @ptrCast(&mem_ctx),
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llm_build_qwen3next.init(&model, params);
    try std.testing.expect(res.t_logits != null);
    try std.testing.expectEqual(@as(i64, 3), res.t_logits.?.dims[1]);
}
