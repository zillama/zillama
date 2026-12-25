// Notes:
// - Mamba is a State Space Model (SSM) architecture with recurrent state.
// - Uses convolution + selective scan (ssm_conv, ssm_scan) instead of attention.
// - Per-layer RS state cache (conv_states, ssm_states) replaces KV-cache.
// - Supports both MAMBA and MAMBA2 variants (ssm_dt_rank determines head structure).
// - Optional RMS norms on B/C/Dt for FalconMamba/Jamba variants (ssm_dt_b_c_rms).
//
// Ownership/lifetime:
// - conv_states_all, ssm_states_all: owned by RecurrentCache / memory context.
// - State updates are written back via ggml_cpy into cache tensors.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;
const recurrent_cache = llama.recurrent_cache;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;
const llm_graph_input_rs = llama.graph.llm_graph_input_rs;
const RecurrentCache = recurrent_cache.RecurrentCache;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor, MissingMemoryContext } || ggml.Error;

/// Build a single Mamba (v1) layer.
///
fn build_mamba_layer(
    base: *llm_graph_context,
    rs_cache: *const RecurrentCache,
    inp_rs: *const llm_graph_input_rs,
    cur: *ggml.ggml_tensor,
    model: *llama_model_repr,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const layer = &model.layers.?[@intCast(il)];

    const n_seqs: i64 = @intCast(base.ubatch.n_seqs);
    const n_seq_tokens: i64 = @intCast(base.ubatch.n_seq_tokens);
    const kv_head: u32 = rs_cache.head;

    const d_conv: i64 = @intCast(hparams.ssm_d_conv);
    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    const d_state: i64 = @intCast(hparams.ssm_d_state);
    const dt_rank: i64 = @intCast(hparams.ssm_dt_rank);
    const n_head: i64 = d_inner;
    const head_dim: i64 = 1;
    const ssm_dt_b_c_rms = hparams.ssm_dt_b_c_rms;

    std.debug.assert(n_seqs > 0);
    std.debug.assert(n_seq_tokens * n_seqs == base.n_tokens);

    const conv_states_all = rs_cache.get_r_l(@intCast(il));
    const ssm_states_all = rs_cache.get_s_l(@intCast(il));

    // Build conv state from cache
    const conv = graph.build_rs_impl(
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
    const conv_3d = ggml.ggml_reshape_3d(ctx0, conv, d_conv - 1, d_inner, n_seqs);
    base.cb(conv_3d, "conv_states", il);

    // {n_embd, n_tokens} => {n_embd, n_seq_tokens, n_seqs}
    const cur_3d = ggml.ggml_reshape_3d(ctx0, cur, cur.*.dims[0], n_seq_tokens, n_seqs);

    // {n_embd, 2*d_inner} @ {n_embd, n_seq_tokens, n_seqs} => {2*d_inner, n_seq_tokens, n_seqs}
    const ssm_in = layer.ssm_in orelse return BuildError.MissingTensor;
    const xz = try ctx0.build_lora_mm(ssm_in, cur_3d);
    base.cb(xz, "xz", il);

    // Split into x and z
    const x = ggml.ggml_view_3d(ctx0, xz, d_inner, xz.*.dims[1], xz.*.dims[2], xz.*.strides[1], xz.*.strides[2], 0);
    const z = ggml.ggml_view_3d(ctx0, xz, d_inner, xz.*.dims[1], xz.*.dims[2], xz.*.strides[1], xz.*.strides[2], @as(usize, @intCast(d_inner)) * @sizeOf(f32));
    base.cb(x, "x", il);
    base.cb(z, "z", il);

    // Convolution
    var x_conv: *ggml.ggml_tensor = undefined;
    {
        // Concat conv state and transposed x: {d_conv - 1 + n_seq_tokens, d_inner, n_seqs}
        const x_t = ggml.ggml_transpose(ctx0, x);
        const conv_x = try ctx0.concat(conv_3d, x_t, 0);
        base.cb(conv_x, "conv_x", il);

        // Copy last (d_conv - 1) columns back into state cache
        const last_conv = ggml.ggml_view_3d(
            ctx0,
            conv_x,
            d_conv - 1,
            d_inner,
            n_seqs,
            conv_x.*.strides[1],
            conv_x.*.strides[2],
            @as(usize, @intCast(n_seq_tokens)) * conv_x.*.strides[0],
        );
        const conv_dst = ggml.ggml_view_1d(
            ctx0,
            conv_states_all,
            (d_conv - 1) * d_inner * n_seqs,
            @as(usize, kv_head) * @as(usize, @intCast((d_conv - 1) * d_inner)) * conv_states_all.*.type_.type_size(),
        );
        base.gf.build_forward_expand(ggml.ggml_cpy(ctx0, last_conv, conv_dst)) catch |err| {
            std.log.warn("mamba conv build_forward_expand failed (layer {}): {}", .{ il, err });
            return BuildError.InitFailed;
        };

        // 1D convolution
        const conv1d = layer.ssm_conv1d orelse return BuildError.MissingTensor;
        x_conv = try ctx0.ssm_conv(conv_x, conv1d);
        base.cb(x_conv, "x_ssm_conv", il);

        // Add bias
        if (layer.ssm_conv1d_b) |bias| {
            x_conv = ggml.ggml_add(ctx0, x_conv, bias);
            base.cb(x_conv, "x_conv_bias", il);
        }

        // SiLU activation
        x_conv = try ctx0.silu(x_conv);
        base.cb(x_conv, "x_conv_silu", il);
    }

    // SSM: {d_inner, dt_rank + 2*d_state} @ {d_inner, n_seq_tokens, n_seqs}
    var result: *ggml.ggml_tensor = undefined;
    {
        const ssm_x = layer.ssm_x orelse return BuildError.MissingTensor;
        const x_db = try ctx0.build_lora_mm(ssm_x, x_conv);
        base.cb(x_db, "x_db", il);

        // Split into dt, B, C
        var dt = ggml.ggml_view_3d(ctx0, x_db, dt_rank, n_seq_tokens, n_seqs, x_db.*.strides[1], x_db.*.strides[2], 0);
        var B = ggml.ggml_view_4d(
            ctx0,
            x_db,
            d_state,
            1, // n_group
            n_seq_tokens,
            n_seqs,
            @as(usize, @intCast(d_state)) * x_db.*.strides[0],
            x_db.*.strides[1],
            x_db.*.strides[2],
            @as(usize, @intCast(dt_rank)) * @sizeOf(f32),
        );
        var C = ggml.ggml_view_4d(
            ctx0,
            x_db,
            d_state,
            1, // n_group
            n_seq_tokens,
            n_seqs,
            @as(usize, @intCast(d_state)) * x_db.*.strides[0],
            x_db.*.strides[1],
            x_db.*.strides[2],
            @as(usize, @intCast(dt_rank + d_state)) * @sizeOf(f32),
        );
        base.cb(dt, "dt", il);
        base.cb(B, "B", il);
        base.cb(C, "C", il);

        // Optional RMS norms on dt, B, C (FalconMamba, Jamba)
        if (ssm_dt_b_c_rms or (layer.ssm_dt_norm != null and layer.ssm_b_norm != null and layer.ssm_c_norm != null)) {
            if (layer.ssm_dt_norm) |dt_norm| {
                dt = graph.build_norm_impl(ctx0, dt, dt_norm, null, 1, il, hparams.n_norm_groups, hparams.f_norm_group_eps, hparams.f_norm_eps, hparams.f_norm_rms_eps);
                base.cb(dt, "dt_norm", il);
            }
            if (layer.ssm_b_norm) |b_norm| {
                B = graph.build_norm_impl(ctx0, B, b_norm, null, 1, il, hparams.n_norm_groups, hparams.f_norm_group_eps, hparams.f_norm_eps, hparams.f_norm_rms_eps);
                base.cb(B, "B_norm", il);
            }
            if (layer.ssm_c_norm) |c_norm| {
                C = graph.build_norm_impl(ctx0, C, c_norm, null, 1, il, hparams.n_norm_groups, hparams.f_norm_group_eps, hparams.f_norm_eps, hparams.f_norm_rms_eps);
                base.cb(C, "C_norm", il);
            }
        }

        // {dt_rank, d_inner} @ {dt_rank, n_seq_tokens, n_seqs} => {d_inner, n_seq_tokens, n_seqs}
        const ssm_dt = layer.ssm_dt orelse return BuildError.MissingTensor;
        dt = try ctx0.build_lora_mm(ssm_dt, dt);
        if (layer.ssm_dt_b) |dt_b| {
            dt = ggml.ggml_add(ctx0, dt, dt_b);
        }
        base.cb(dt, "dt_proj", il);

        // Prepare x for SSM scan: {head_dim, n_head, n_seq_tokens, n_seqs}
        const x_4d = ggml.ggml_reshape_4d(ctx0, x_conv, head_dim, n_head, n_seq_tokens, n_seqs);
        base.cb(x_4d, "x_4d", il);

        const A = layer.ssm_a orelse return BuildError.MissingTensor;

        // Build SSM states from cache
        const ssm_state = graph.build_rs_impl(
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
        const ssm_reshaped = ggml.ggml_reshape_4d(ctx0, ssm_state, d_state, head_dim, n_head, @intCast(rs_cache.size));
        base.cb(ssm_reshaped, "ssm_state", il);

        // SSM scan
        const y_ssm = try ctx0.ssm_scan(ssm_reshaped, x_4d, dt, A, B, C, inp_rs.s_copy_main.?);
        base.cb(y_ssm, "y_ssm", il);

        // Store last states back to cache
        const state_out = ggml.ggml_view_1d(
            ctx0,
            y_ssm,
            d_state * d_inner * n_seqs,
            x_4d.*.strides[3] * @as(usize, @intCast(x_4d.*.dims[3])),
        );
        const ssm_dst = ggml.ggml_view_1d(
            ctx0,
            ssm_states_all,
            d_state * d_inner * n_seqs,
            @as(usize, kv_head) * @as(usize, @intCast(d_state * d_inner)) * ssm_states_all.*.type_.type_size(),
        );
        base.gf.build_forward_expand(ggml.ggml_cpy(ctx0, state_out, ssm_dst)) catch |err| {
            std.log.warn("mamba ssm build_forward_expand failed (layer {}): {}", .{ il, err });
            return BuildError.InitFailed;
        };

        // Extract output y: {d_inner, n_seq_tokens, n_seqs}
        var y = ggml.ggml_view_3d(ctx0, y_ssm, d_inner, n_seq_tokens, n_seqs, x_4d.*.strides[2], x_4d.*.strides[3], 0);
        base.cb(y, "y", il);

        // y = y + x * D
        const ssm_d = layer.ssm_d orelse return BuildError.MissingTensor;
        y = ggml.ggml_add(ctx0, y, ggml.ggml_mul(ctx0, x_conv, ssm_d));
        base.cb(y, "y_plus_d", il);

        // y = swiglu_split(z, y)
        const y_cont = ggml.ggml_cont(ctx0, z);
        y = ggml.ggml_swiglu_split(ctx0, y_cont, y);
        base.cb(y, "y_gated", il);

        // Output projection: {d_inner, n_embd} @ {d_inner, n_seq_tokens, n_seqs}
        const ssm_out = layer.ssm_out orelse return BuildError.MissingTensor;
        result = try ctx0.build_lora_mm(ssm_out, y);
        base.cb(result, "ssm_out", il);
    }

    // {n_embd, n_seq_tokens, n_seqs} => {n_embd, n_tokens}
    result = ggml.ggml_reshape_2d(ctx0, result, result.*.dims[0], n_seq_tokens * n_seqs);

    return result;
}

/// Build a single Mamba2 layer.
///
fn build_mamba2_layer(
    base: *llm_graph_context,
    rs_cache: *const RecurrentCache,
    inp_rs: *const llm_graph_input_rs,
    cur: *ggml.ggml_tensor,
    model: *llama_model_repr,
    il: c_int,
) BuildError!*ggml.ggml_tensor {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;
    const layer = &model.layers.?[@intCast(il)];

    const n_seqs: i64 = @intCast(base.ubatch.n_seqs);
    const n_seq_tokens: i64 = @intCast(base.ubatch.n_seq_tokens);
    const kv_head: u32 = rs_cache.head;

    const d_conv: i64 = @intCast(hparams.ssm_d_conv);
    const d_inner: i64 = @intCast(hparams.ssm_d_inner);
    const d_state: i64 = @intCast(hparams.ssm_d_state);
    const n_head: i64 = @intCast(hparams.ssm_dt_rank);
    const head_dim: i64 = @divExact(d_inner, n_head);
    const n_group: i64 = @intCast(hparams.ssm_n_group);

    std.debug.assert(n_seqs > 0);
    std.debug.assert(n_seq_tokens * n_seqs == base.n_tokens);

    const conv_states_all = rs_cache.get_r_l(@intCast(il));
    const ssm_states_all = rs_cache.get_s_l(@intCast(il));

    // Build conv state from cache
    const conv_channels = d_inner + 2 * n_group * d_state;
    const conv = graph.build_rs_impl(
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
    const conv_3d = ggml.ggml_reshape_3d(ctx0, conv, d_conv - 1, conv_channels, n_seqs);
    base.cb(conv_3d, "conv_states", il);

    // {n_embd, n_tokens} => {n_embd, n_seq_tokens, n_seqs}
    const cur_3d = ggml.ggml_reshape_3d(ctx0, cur, cur.*.dims[0], n_seq_tokens, n_seqs);

    // Input projection => {d_in_proj, n_seq_tokens, n_seqs}
    // d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head
    const ssm_in = layer.ssm_in orelse return BuildError.MissingTensor;
    const zxBCdt = try ctx0.build_lora_mm(ssm_in, cur_3d);
    base.cb(zxBCdt, "zxBCdt", il);

    // Split into z, xBC, dt
    const z = ggml.ggml_view_4d(
        ctx0,
        zxBCdt,
        head_dim,
        n_head,
        n_seq_tokens,
        n_seqs,
        head_dim * zxBCdt.*.nb[0],
        zxBCdt.*.nb[1],
        zxBCdt.*.nb[2],
        0,
    );
    var xBC = ggml.ggml_view_3d(
        ctx0,
        zxBCdt,
        conv_channels,
        n_seq_tokens,
        n_seqs,
        zxBCdt.*.nb[1],
        zxBCdt.*.nb[2],
        @as(usize, @intCast(d_inner)) * @sizeOf(f32),
    );
    var dt = ggml.ggml_view_3d(
        ctx0,
        zxBCdt,
        n_head,
        n_seq_tokens,
        n_seqs,
        zxBCdt.*.nb[1],
        zxBCdt.*.nb[2],
        @as(usize, @intCast(2 * d_inner + 2 * n_group * d_state)) * @sizeOf(f32),
    );
    base.cb(z, "z", il);
    base.cb(xBC, "xBC", il);
    base.cb(dt, "dt", il);

    // Convolution
    {
        // Concat conv state and transposed xBC
        const xBC_t = ggml.ggml_transpose(ctx0, xBC);
        const conv_x = try ctx0.concat(conv_3d, xBC_t, 0);
        base.cb(conv_x, "conv_x", il);

        // Copy last (d_conv - 1) columns back into state cache
        const last_conv = ggml.ggml_view_3d(
            ctx0,
            conv_x,
            d_conv - 1,
            conv_channels,
            n_seqs,
            conv_x.*.nb[1],
            conv_x.*.nb[2],
            @as(usize, @intCast(n_seq_tokens)) * conv_x.*.nb[0],
        );
        const conv_dst = ggml.ggml_view_1d(
            ctx0,
            conv_states_all,
            (d_conv - 1) * conv_channels * n_seqs,
            @as(usize, kv_head) * @as(usize, @intCast((d_conv - 1) * conv_channels)) * conv_states_all.*.type_.type_size(),
        );
        base.gf.build_forward_expand(ggml.ggml_cpy(ctx0, last_conv, conv_dst)) catch |err| {
            std.log.warn("mamba conv build_forward_expand failed (layer {}): {}", .{ il, err });
            return BuildError.InitFailed;
        };

        // 1D convolution
        const conv1d = layer.ssm_conv1d orelse return BuildError.MissingTensor;
        xBC = try ctx0.ssm_conv(conv_x, conv1d);
        base.cb(xBC, "xBC_ssm_conv", il);

        // Add bias
        if (layer.ssm_conv1d_b) |bias| {
            xBC = ggml.ggml_add(ctx0, xBC, bias);
            base.cb(xBC, "xBC_conv_bias", il);
        }

        // SiLU activation
        xBC = try ctx0.silu(xBC);
        base.cb(xBC, "xBC_conv_silu", il);
    }

    // SSM
    var result: *ggml.ggml_tensor = undefined;
    {
        // V, K, Q in SSM/attention duality
        const x = ggml.ggml_view_4d(
            ctx0,
            xBC,
            head_dim,
            n_head,
            n_seq_tokens,
            n_seqs,
            head_dim * xBC.*.nb[0],
            xBC.*.nb[1],
            xBC.*.nb[2],
            0,
        );
        const B = ggml.ggml_view_4d(
            ctx0,
            xBC,
            d_state,
            n_group,
            n_seq_tokens,
            n_seqs,
            d_state * xBC.*.nb[0],
            xBC.*.nb[1],
            xBC.*.nb[2],
            @as(usize, @intCast(d_inner)) * @sizeOf(f32),
        );
        const C = ggml.ggml_view_4d(
            ctx0,
            xBC,
            d_state,
            n_group,
            n_seq_tokens,
            n_seqs,
            d_state * xBC.*.nb[0],
            xBC.*.nb[1],
            xBC.*.nb[2],
            @as(usize, @intCast(d_inner + n_group * d_state)) * @sizeOf(f32),
        );
        base.cb(x, "x", il);
        base.cb(B, "B", il);
        base.cb(C, "C", il);

        // {n_head, n_seq_tokens, n_seqs}
        dt = ggml.ggml_cont(ctx0, dt);
        if (layer.ssm_dt_b) |dt_b| {
            dt = ggml.ggml_add(ctx0, dt, dt_b);
        }
        base.cb(dt, "dt_bias", il);

        const A = layer.ssm_a orelse return BuildError.MissingTensor;

        // Build SSM states from cache
        const ssm_state = graph.build_rs_impl(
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
        const ssm_reshaped = ggml.ggml_reshape_4d(ctx0, ssm_state, d_state, head_dim, n_head, @intCast(rs_cache.size));
        base.cb(ssm_reshaped, "ssm_state", il);

        // SSM scan
        const y_ssm = try ctx0.ssm_scan(ssm_reshaped, x, dt, A, B, C, inp_rs.s_copy_main.?);
        base.cb(y_ssm, "y_ssm", il);

        // Store last states back to cache
        const state_out = ggml.ggml_view_1d(
            ctx0,
            y_ssm,
            d_state * d_inner * n_seqs,
            @sizeOf(f32) * @as(usize, @intCast(ggml.ggml_nelements(x))),
        );
        const ssm_dst = ggml.ggml_view_1d(
            ctx0,
            ssm_states_all,
            d_state * d_inner * n_seqs,
            @as(usize, kv_head) * @as(usize, @intCast(d_state * d_inner)) * ssm_states_all.*.type_.type_size(),
        );
        base.gf.build_forward_expand(ggml.ggml_cpy(ctx0, state_out, ssm_dst)) catch |err| {
            std.log.warn("mamba ssm build_forward_expand failed (layer {}): {}", .{ il, err });
            return BuildError.InitFailed;
        };

        // Extract output y: {head_dim, n_head, n_seq_tokens, n_seqs}
        var y = ggml.ggml_view_4d(
            ctx0,
            y_ssm,
            head_dim,
            n_head,
            n_seq_tokens,
            n_seqs,
            x.*.nb[1],
            n_head * x.*.nb[1],
            n_seq_tokens * n_head * x.*.nb[1],
            0,
        );
        base.cb(y, "y", il);

        // y = y + x * D
        const ssm_d = layer.ssm_d orelse return BuildError.MissingTensor;
        y = ggml.ggml_add(ctx0, y, ggml.ggml_mul(ctx0, x, ssm_d));
        base.cb(y, "y_plus_d", il);

        // y = swiglu_split(z, y)
        const z_cont = ggml.ggml_cont(ctx0, z);
        y = ggml.ggml_swiglu_split(ctx0, z_cont, y);
        base.cb(y, "y_gated", il);

        // Optional grouped RMS norm
        if (layer.ssm_norm) |norm| {
            y = ggml.ggml_reshape_4d(ctx0, y, @divExact(d_inner, n_group), n_group, n_seq_tokens, n_seqs);
            y = graph.build_norm_impl(ctx0, y, norm, null, 1, il, hparams.n_norm_groups, hparams.f_norm_group_eps, hparams.f_norm_eps, hparams.f_norm_rms_eps);
            base.cb(y, "y_norm", il);
        }

        y = ggml.ggml_reshape_3d(ctx0, y, d_inner, n_seq_tokens, n_seqs);

        // Output projection: {d_inner, n_embd} @ {d_inner, n_seq_tokens, n_seqs}
        const ssm_out = layer.ssm_out orelse return BuildError.MissingTensor;
        result = try ctx0.build_lora_mm(ssm_out, y);
        base.cb(result, "ssm_out", il);
    }

    // {n_embd, n_seq_tokens, n_seqs} => {n_embd, n_tokens}
    result = ggml.ggml_reshape_2d(ctx0, result, result.*.ne[0], n_seq_tokens * n_seqs);
    base.cb(result, "mamba_out", il);

    return result;
}

fn build_mamba_common(base: *llm_graph_context, model: *llama_model_repr, is_mamba2: bool) BuildError!void {
    const ctx0 = base.ctx0;
    const hparams = base.hparams;

    if (model.tok_embd == null) return BuildError.MissingTensor;
    if (model.layers == null) return BuildError.MissingTensor;
    if (model.output == null) return BuildError.MissingTensor;

    // Get RS cache from memory context
    const mem_ctx_ptr = base.mctx orelse return BuildError.MissingMemoryContext;
    const mem_ctx: *const llama.llama_memory_context_i_struct = @ptrCast(mem_ctx_ptr);
    const rs_cache_ptr = mem_ctx.rs orelse return BuildError.MissingMemoryContext;
    const rs_cache: *const RecurrentCache = @ptrCast(@alignCast(rs_cache_ptr));

    var cur: *ggml.ggml_tensor = undefined;
    var inpL: *ggml.ggml_tensor = undefined;

    // Embedding input
    inpL = graph.build_inp_embd_impl(base, model.tok_embd.?);

    // Build RS input (recurrent state copy indices)
    const n_rs: i64 = @intCast(base.ubatch.n_seqs); // For pure SSM, n_rs == n_seqs
    const inp_rs = graph.build_inp_rs_impl(base, mem_ctx, n_rs);

    const inp_out_ids = graph.build_inp_out_ids_impl(base);

    var il: i64 = 0;
    while (il < base.n_layer) : (il += 1) {
        const il_i: c_int = @intCast(il);
        const layer = &model.layers.?[@intCast(il)];

        // Input normalization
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

        // Mamba layer (v1 or v2)
        if (is_mamba2) {
            cur = try build_mamba2_layer(base, rs_cache, &inp_rs, cur, model, il_i);
        } else {
            cur = try build_mamba_layer(base, rs_cache, &inp_rs, cur, model, il_i);
        }

        // Output slicing for last layer
        if (il == base.n_layer - 1 and inp_out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, inp_out_ids.?);
            inpL = ggml.ggml_get_rows(ctx0, inpL, inp_out_ids.?);
        }

        // Residual
        cur = ggml.ggml_add(ctx0, cur, inpL);

        cur = graph.build_cvec_impl(base, cur, il_i);
        base.cb(cur, "l_out", il_i);

        inpL = cur;
    }

    // Final norm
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

    // LM head
    cur = try ctx0.build_lora_mm(model.output, cur);
    base.cb(cur, "result_output", -1);
    base.res.*.t_logits = cur;

    base.gf.build_forward_expand(cur) catch |err| {
        std.log.warn("mamba logits build_forward_expand failed: {}", .{err});
        return BuildError.InitFailed;
    };
}

pub const llm_build_mamba = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_mamba {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_mamba{ .base = base };
        try build_mamba_common(&self.base, m, false);
        return self;
    }
};

pub const llm_build_mamba2 = struct {
    base: llm_graph_context,

    pub const InitError = BuildError;

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_mamba2 {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        var self = llm_build_mamba2{ .base = base };
        try build_mamba_common(&self.base, m, true);
        return self;
    }
};

test "mamba builder: type definitions compile" {
    // Basic type verification - Mamba requires recurrent state context
    // which is complex to mock, so just verify types compile correctly.
    _ = llm_build_mamba;
    _ = llm_build_mamba2;
    _ = build_mamba_layer;
    _ = build_mamba2_layer;
}
