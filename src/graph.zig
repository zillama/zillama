// Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context` methods
// This module provides graph-building helpers for LLM inference pipelines.

const ggml = @import("ggml");
const std = @import("std");
const env_compat = @import("env_compat.zig");
const llama = @import("llama.zig");
const kv_cache_mod = @import("kv_cache.zig");

// Re-export llama types for use in this module
const llama_hparams = llama.llama_hparams;
const llama_cparams = llama.llama_cparams;
const llama_ubatch = llama.llama_ubatch;
const llama_pooling_type = llama.llama_pooling_type;
const llama_rope_type = llama.llama_rope_type;
const llama_adapter_cvec = llama.llama_adapter_cvec;
const llama_adapter_loras = llama.llama_adapter_loras;
const llama_memory_context_i = llama.llama_memory_context_i;
const llama_memory_context_i_struct = llama.llama_memory_context_i_struct;
const llama_memory_recurrent_context = llama.llama_memory_recurrent_context;
const llama_cross = llama.llama_cross;
const llm_arch = llama.llm_arch;
const llm_graph_type = llama.llm_graph_type;
const llm_norm_type = llama.llm_norm_type;
const llm_ffn_op_type = llama.llm_ffn_op_type;
const llm_ffn_gate_type = llama.llm_ffn_gate_type;
const llama_expert_gating_func_type = llama.llama_expert_gating_func_type;

const kv_cache_guard_log = struct {
    var warned_invalid_metadata: bool = false;
    var warned_invalid_layout: bool = false;
};

// Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context::build_norm`
pub fn build_norm_impl(
    ctx0: *ggml.ggml_context,
    cur: *ggml.ggml_tensor,
    mw: ?*ggml.ggml_tensor,
    mb: ?*ggml.ggml_tensor,
    typ_i: i32,
    il: c_int,
    n_norm_groups: u32,
    f_norm_group_eps: f32,
    f_norm_eps: f32,
    f_norm_rms_eps: f32,
) *ggml.ggml_tensor {
    _ = il; // Parameter reserved for future use
    var out = cur;

    switch (typ_i) {
        0 => out = ctx0.norm(out, f_norm_eps) catch unreachable,
        1 => out = ctx0.rms_norm(out, f_norm_rms_eps) catch unreachable,
        2 => {
            out = ggml.ggml_reshape_3d(ctx0, out, out.*.dims[0], 1, out.*.dims[1]);
            out = ggml.ggml_group_norm(ctx0, out, @as(i32, @intCast(n_norm_groups)), f_norm_group_eps);
            out = ggml.ggml_reshape_2d(ctx0, out, out.*.dims[0], out.*.dims[2]);
        },
        else => {},
    }

    if (mw != null or mb != null) {
        // Caller may perform callback externally; keep helper minimal.
    }

    if (mw != null) {
        out = ggml.ggml_mul(ctx0, out, mw.?);
    }

    if (mb != null) {
        out = ggml.ggml_add(ctx0, out, mb.?);
    }

    return out;
}

// Use the ggml helpers implemented in `ggml.zig` for base matmul logic.

pub fn build_inp_embd_impl(gctx: *llm_graph_context, tok_embd: *ggml.ggml_tensor) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;
    const ub = gctx.ubatch;

    // If token indices are provided, create an input token tensor and get rows
    if (ub.token != null) {
        const t_tokens = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.I32, @as(i64, @intCast(ub.n_tokens)));
        t_tokens.set_input();
        gctx.res.*.t_tokens = t_tokens;

        var cur = ggml.ggml_get_rows(ctx0, tok_embd, t_tokens);

        if (gctx.hparams.f_embedding_scale != 0.0) {
            cur = ggml.ggml_scale(ctx0, cur, gctx.hparams.f_embedding_scale);
        }

        return cur;
    }

    // Otherwise create an embedding input tensor and return it
    const n_embd: i64 = @intCast(gctx.hparams.n_embd);
    const embd = ggml.ggml_new_tensor_2d(ctx0, ggml.ggml_type.F32, n_embd, @as(i64, @intCast(ub.n_tokens)));
    embd.set_input();
    gctx.res.*.t_embd = embd;

    if (gctx.hparams.f_embedding_scale != 0.0) {
        return ggml.ggml_scale(ctx0, embd, gctx.hparams.f_embedding_scale);
    }

    return embd;
}

pub fn build_inp_pos_impl(gctx: *llm_graph_context) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;
    const n_tokens: i64 = @intCast(gctx.n_tokens);
    // many hparams expose n_pos_per_embd = 1 in practice; use 1 conservatively
    const n_per: i64 = 1;
    const pos = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.I32, n_tokens * n_per);
    pos.set_input();
    gctx.res.*.t_pos = pos;
    return pos;
}

// Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context::build_inp_attn_scale`
//
// Creates an optional 1x1xN (broadcastable) input tensor holding per-token
// attention temperature scaling factors.
pub fn build_inp_attn_scale_impl(gctx: *llm_graph_context) ?*ggml.ggml_tensor {
    if (gctx.hparams.f_attn_temp_scale == 0.0) return null;

    std.debug.assert(gctx.hparams.n_attn_temp_floor_scale != 0);

    const ctx0 = gctx.ctx0;
    const n_tokens: i64 = @intCast(gctx.n_tokens);

    // this needs to be 1x1xN for broadcasting
    const attn_scale = ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F32, 1, 1, n_tokens);
    attn_scale.set_input();
    gctx.res.*.t_attn_scale = attn_scale;

    // Best-effort host-side initialization when positions are available and
    // the tensor has host backing memory.
    if (gctx.ubatch.pos) |pos_ptr| {
        if (attn_scale.get_data()) |raw| {
            const out_ptr: [*]f32 = @ptrCast(@alignCast(raw));
            const out: []f32 = out_ptr[0..@intCast(n_tokens)];

            const floor_scale: f32 = @floatFromInt(gctx.hparams.n_attn_temp_floor_scale);
            for (out, 0..) |*dst, i| {
                const pos_f: f32 = @floatFromInt(pos_ptr[i]);
                const temp: f32 = @floor((pos_f + 1.0) / floor_scale) + 1.0;
                dst.* = @log(temp) * gctx.hparams.f_attn_temp_scale + 1.0;
            }
        }
    }

    return attn_scale;
}

pub fn build_inp_out_ids_impl(gctx: *llm_graph_context) ?*ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;
    if (gctx.n_outputs <= 0) return null;
    const out_ids = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.I32, @as(i64, @intCast(gctx.n_outputs)));
    out_ids.set_input();
    return out_ids;
}

// Ported from vendor/llama.cpp/src/llama-graph.cpp: `build_rs_inp_impl` (RS graph input).
//
// Creates an input tensor `s_copy` (I32 [n_rs]) and cached views into it.
// The runtime is expected to populate `s_copy` with row indices to select from
// the RS state cache.
pub fn build_inp_rs_impl(
    gctx: *llm_graph_context,
    mctx: *const llama_memory_context_i_struct,
    n_rs: i64,
) llm_graph_input_rs {
    const ctx0 = gctx.ctx0;
    const n_seqs: i64 = @intCast(gctx.ubatch.n_seqs);

    const s_copy = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.I32, n_rs);
    s_copy.set_input();
    gctx.res.*.t_rs_copy = s_copy;

    const s_copy_main = ggml.ggml_view_1d(ctx0, s_copy, n_seqs, 0);
    const s_copy_extra_offs: usize = @as(usize, @intCast(n_seqs)) * s_copy.*.strides[0];
    const s_copy_extra = ggml.ggml_view_1d(ctx0, s_copy, n_rs - n_seqs, s_copy_extra_offs);

    return .{
        .s_copy = s_copy,
        .s_copy_main = s_copy_main,
        .s_copy_extra = s_copy_extra,
        .mctx = mctx,
    };
}

// Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context::build_rs`.
pub fn build_rs_impl(
    gctx: *llm_graph_context,
    s: *ggml.ggml_tensor,
    state_copy_main: *ggml.ggml_tensor,
    state_copy_extra: *ggml.ggml_tensor,
    state_size: i32,
    n_seqs: i32,
    n_rs: u32,
    rs_head: u32,
    rs_size: u32,
    rs_zero: i32,
    get_state_rows: *const fn (*ggml.ggml_context, *ggml.ggml_tensor, *ggml.ggml_tensor) *ggml.ggml_tensor,
) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;

    const states = ggml.ggml_reshape_2d(ctx0, s, @intCast(state_size), @intCast(rs_size));

    // Clear a single known-zero state row (if present).
    // Note: this is a no-op when rs_zero < 0.
    const has_zero: i64 = if (rs_zero >= 0) 1 else 0;
    const zero_offs: usize = if (rs_zero >= 0) @as(usize, @intCast(rs_zero)) * states.*.strides[1] else 0;
    const state_zero = ggml.ggml_view_1d(ctx0, states, @as(i64, @intCast(state_size)) * has_zero, zero_offs);
    const zero_scaled = ggml.ggml_scale_inplace(ctx0, state_zero, 0);
    gctx.gf.build_forward_expand(zero_scaled) catch unreachable;

    // Copy main states that will be consumed by the graph.
    const output_states = get_state_rows(ctx0, states, state_copy_main);
    gctx.gf.build_forward_expand(output_states) catch unreachable;

    // Copy extra states (n_seqs..n_rs) back into the cache slice.
    const extra_rows: i64 = @as(i64, @intCast(n_rs)) - @as(i64, @intCast(n_seqs));
    if (extra_rows > 0) {
        const states_extra = ggml.ggml_get_rows(ctx0, states, state_copy_extra);
        const dst_extra = ggml.ggml_view_1d(
            ctx0,
            s,
            @as(i64, @intCast(state_size)) * extra_rows,
            (@as(usize, @intCast(rs_head)) + @as(usize, @intCast(n_seqs))) * @as(usize, @intCast(state_size)) * s.*.type_.type_size(),
        );
        const extra_cpy = ggml.ggml_cpy(ctx0, states_extra, dst_extra);
        gctx.gf.build_forward_expand(extra_cpy) catch unreachable;
    }

    return output_states;
}

pub fn build_attn_impl(
    gctx: *llm_graph_context,
    inp: ?*anyopaque,
    wo: ?*ggml.ggml_tensor,
    wo_b: ?*ggml.ggml_tensor,
    q_cur: *ggml.ggml_tensor,
    k_cur: *ggml.ggml_tensor,
    v_cur: *ggml.ggml_tensor,
    kq_b: ?*ggml.ggml_tensor,
    _sinks: ?*ggml.ggml_tensor,
    _v_mla: ?*ggml.ggml_tensor,
    _kq_scale: f32,
    _il: c_int,
) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;
    // silence unused optional parameters in this fallback implementation
    _ = inp;
    _ = _sinks;
    _ = _v_mla;

    // Expected shapes from model builders (vendor-style):
    // - q_cur: [d, n_head,    n_tokens]
    // - k_cur: [d, n_head_kv, n_tokens]
    // - v_cur: [d, n_head_kv, n_tokens]
    //
    // Match upstream llama.cpp behavior (see vendor/llama.cpp/src/llama-graph.cpp:
    // `llm_graph_context::build_attn_mha`): permute Q/K/V views but do not `cont()` them
    // for attention math. Vulkan's p021 fastpath relies on the permuted (non-contiguous)
    // stride pattern.

    const q: *ggml.ggml_tensor = ggml.ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
    var k_seq: *ggml.ggml_tensor = ggml.ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
    var v_seq: *ggml.ggml_tensor = ggml.ggml_permute(ctx0, v_cur, 0, 2, 1, 3);

    const n_tokens: i64 = q.*.dims[1];
    const n_head: i64 = q.*.dims[2];

    // DEBUG: Trace Q tensor dimensions after permute
    if (env_compat.getenv("ZILLAMA_TRACE_Q_PERMUTE") != null and n_tokens == 5 and _il == 0) {
        std.debug.print("[Q_PERMUTE] layer={} q_cur.dims=[{},{},{},{}] -> q.dims=[{},{},{},{}]\n", .{
            _il,         q_cur.*.dims[0], q_cur.*.dims[1], q_cur.*.dims[2], q_cur.*.dims[3],
            q.*.dims[0], q.*.dims[1],     q.*.dims[2],     q.*.dims[3],
        });
        std.debug.print("[Q_PERMUTE] q_cur.strides=[{},{},{},{}] -> q.strides=[{},{},{},{}]\n", .{
            q_cur.*.strides[0], q_cur.*.strides[1], q_cur.*.strides[2], q_cur.*.strides[3],
            q.*.strides[0],     q.*.strides[1],     q.*.strides[2],     q.*.strides[3],
        });
    }

    // Optional per-layer KV cache wiring.
    // The runtime passes a tagged memory context via `gctx.mctx`.
    var n_past: i32 = 0;
    if (env_compat.getenv("ZILLAMA_TRACE_KV_CACHE") != null) {
        std.debug.print("[KV_CACHE_BEFORE_CHECK] _il={} mctx={any} t_pos={any}\n", .{ _il, gctx.mctx != null, gctx.res.t_pos != null });
    }
    if (gctx.mctx != null and _il >= 0 and gctx.res.t_pos != null) {
        const mctx = gctx.mctx.?;
        if (env_compat.getenv("ZILLAMA_TRACE_KV_CACHE") != null) {
            std.debug.print("[KV_CACHE_ENTRY] mctx.kind={any} mctx.kv={any}\n", .{ mctx.kind, mctx.kv != null });
        }
        switch (mctx.kind) {
            .kv_cache, .hybrid => if (mctx.kv) |kv_ptr| {
                if (env_compat.getenv("ZILLAMA_TRACE_KV_CACHE") != null) {
                    std.debug.print("[KV_CACHE_ENTER] Entered KV cache code path\n", .{});
                }
                const kv_cache: *kv_cache_mod.KvCache = @ptrCast(@alignCast(kv_ptr));
                const il: usize = @intCast(_il);
                // Use actual array length for bounds checking (n_layer can be corrupted)
                if (il < kv_cache.n_layer and il < kv_cache.k.len and il < kv_cache.v.len) {
                    // The index tensor for set_rows is the position input.
                    const idx = gctx.res.t_pos.?;

                    const head_dim: i64 = kv_cache.head_dim;
                    const n_head_kv: i64 = kv_cache.n_head_kv;
                    const n_kv: i64 = kv_cache.n_ctx;
                    const k_cache = kv_cache.k[il];
                    const v_cache = kv_cache.v[il];

                    const n_embd_kv_opt: ?i64 = blk: {
                        if (head_dim <= 0 or n_head_kv <= 0 or n_kv <= 0) {
                            if (!kv_cache_guard_log.warned_invalid_metadata) {
                                kv_cache_guard_log.warned_invalid_metadata = true;
                                std.log.warn(
                                    "Skipping KV cache wiring due to invalid metadata (layer={}, head_dim={}, n_head_kv={}, n_ctx={}, n_layer={})",
                                    .{ il, head_dim, n_head_kv, n_kv, kv_cache.n_layer },
                                );
                            }
                            break :blk null;
                        }

                        break :blk std.math.mul(i64, head_dim, n_head_kv) catch {
                            if (!kv_cache_guard_log.warned_invalid_metadata) {
                                kv_cache_guard_log.warned_invalid_metadata = true;
                                std.log.warn(
                                    "Skipping KV cache wiring due to overflowed metadata (layer={}, head_dim={}, n_head_kv={})",
                                    .{ il, head_dim, n_head_kv },
                                );
                            }
                            break :blk null;
                        };
                    };

                    if (n_embd_kv_opt) |n_embd_kv| {
                        if (k_cache.dims[0] < n_embd_kv or v_cache.dims[0] < n_embd_kv or
                            k_cache.strides[2] == 0 or v_cache.strides[2] == 0)
                        {
                            if (!kv_cache_guard_log.warned_invalid_layout) {
                                kv_cache_guard_log.warned_invalid_layout = true;
                                std.log.warn(
                                    "Skipping KV cache wiring due to invalid tensor layout (layer={}, k_dims0={}, v_dims0={}, expected_embd_kv={}, k_stride2={}, v_stride2={})",
                                    .{ il, k_cache.dims[0], v_cache.dims[0], n_embd_kv, k_cache.strides[2], v_cache.strides[2] },
                                );
                            }
                        } else {

                            // The KV cache is stored in a flattened layout to match vendor:
                            // cache.{k,v}[il] shape: [head_dim*n_head_kv, n_ctx, 1].
                            // Our incoming K/V (after permute above) have shape: [head_dim, n_tokens, n_head_kv, 1].
                            // Flatten to [head_dim*n_head_kv, n_tokens, 1] before set_rows.

                            const n_tokens_kv: i64 = k_cur.*.dims[2];
                            std.debug.assert(k_cur.*.dims[0] == head_dim);
                            std.debug.assert(k_cur.*.dims[1] == n_head_kv);
                            std.debug.assert(v_cur.*.dims[0] == head_dim);
                            std.debug.assert(v_cur.*.dims[1] == n_head_kv);

                            // Materialize contiguous layout for the update slice.
                            // Important: flatten combines (head_dim * n_head_kv) as the leading
                            // dimension, so we must flatten using the pre-permute layout
                            // [head_dim, n_head_kv, n_tokens].
                            const k_upd_cont = ggml.ggml_cont(ctx0, k_cur);
                            const v_upd_cont = ggml.ggml_cont(ctx0, v_cur);

                            // Match vendor: use 2D reshape [n_embd_kv, n_tokens] instead of 3D [n_embd_kv, n_tokens, 1]
                            // See vendor/llama.cpp/src/llama-kv-cache.cpp:cpy_k() line 18
                            const k_upd_flat = ggml.ggml_view_2d(ctx0, k_upd_cont, n_embd_kv, n_tokens_kv, k_upd_cont.*.strides[2], 0);
                            const v_upd_flat = ggml.ggml_view_2d(ctx0, v_upd_cont, n_embd_kv, n_tokens_kv, v_upd_cont.*.strides[2], 0);

                            // NOTE: SET_ROWS requires source to be FP32 and handles type conversion to destination internally
                            // See ggml.zig:454 assertion: b.*.type_ == ggml_type.F32

                            // Debug: trace SET_ROWS inputs
                            if (env_compat.getenv("ZILLAMA_TRACE_SET_ROWS_SHAPES") != null and il == 0 and n_tokens_kv <= 5) {
                                std.debug.print("[SET_ROWS_SHAPES] layer={} n_tokens_kv={}\n", .{ il, n_tokens_kv });
                                std.debug.print("[SET_ROWS_SHAPES] k_cur:       dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                                    k_cur.*.dims[0],    k_cur.*.dims[1],    k_cur.*.dims[2],    k_cur.*.dims[3],
                                    k_cur.*.strides[0], k_cur.*.strides[1], k_cur.*.strides[2], k_cur.*.strides[3],
                                });
                                std.debug.print("[SET_ROWS_SHAPES] k_upd_cont:  dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                                    k_upd_cont.*.dims[0],    k_upd_cont.*.dims[1],    k_upd_cont.*.dims[2],    k_upd_cont.*.dims[3],
                                    k_upd_cont.*.strides[0], k_upd_cont.*.strides[1], k_upd_cont.*.strides[2], k_upd_cont.*.strides[3],
                                });
                                std.debug.print("[SET_ROWS_SHAPES] k_upd_flat:  dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                                    k_upd_flat.*.dims[0],    k_upd_flat.*.dims[1],    k_upd_flat.*.dims[2],    k_upd_flat.*.dims[3],
                                    k_upd_flat.*.strides[0], k_upd_flat.*.strides[1], k_upd_flat.*.strides[2], k_upd_flat.*.strides[3],
                                });
                                std.debug.print("[SET_ROWS_SHAPES] cache.k[{}]:  dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                                    il,
                                    k_cache.dims[0],
                                    k_cache.dims[1],
                                    k_cache.dims[2],
                                    k_cache.dims[3],
                                    k_cache.strides[0],
                                    k_cache.strides[1],
                                    k_cache.strides[2],
                                    k_cache.strides[3],
                                });
                                std.debug.print("[SET_ROWS_SHAPES] idx:         dims=[{},{},{},{}] type={s}\n", .{
                                    idx.*.dims[0],         idx.*.dims[1], idx.*.dims[2], idx.*.dims[3],
                                    @tagName(idx.*.type_),
                                });
                            }

                            // Update K/V caches at the provided positions.
                            const k_cache_upd_flat = ggml.ggml_set_rows(ctx0, k_cache, k_upd_flat, idx);
                            const v_cache_upd_flat = ggml.ggml_set_rows(ctx0, v_cache, v_upd_flat, idx);

                            // After cache update, attend over the full cache length.
                            // Create 4D views that match upstream build_attn_mha expectations:
                            // [head_dim, n_head_kv, n_ctx, 1] then permute to [head_dim, n_ctx, n_head_kv, 1].
                            // Debug: trace cache dimensions and strides (only first layer of each phase)
                            const trace_kv = struct {
                                var last_n_tokens: i64 = -1;
                                var count_per_phase: u32 = 0;
                            };

                            if (env_compat.getenv("ZILLAMA_TRACE_KV_CACHE") != null) {
                                // Reset counter when n_tokens changes (new phase)
                                if (trace_kv.last_n_tokens != n_tokens_kv) {
                                    trace_kv.last_n_tokens = n_tokens_kv;
                                    trace_kv.count_per_phase = 0;
                                }

                                // Only trace first layer of each phase
                                if (trace_kv.count_per_phase == 0) {
                                    trace_kv.count_per_phase += 1;
                                    std.debug.print("[KV_CACHE_PHASE] n_tokens_kv={} layer={} head_dim={} n_head_kv={}\n", .{ n_tokens_kv, il, head_dim, n_head_kv });
                                    std.debug.print("[KV_CACHE_PHASE] cache.k dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                                        k_cache.dims[0],    k_cache.dims[1],    k_cache.dims[2],    k_cache.dims[3],
                                        k_cache.strides[0], k_cache.strides[1], k_cache.strides[2], k_cache.strides[3],
                                    });
                                }
                            }

                            const cache_type_size: usize = k_cache.*.type_.type_size();
                            const nb1: usize = @as(usize, @intCast(head_dim)) * cache_type_size;
                            const nb2: usize = @as(usize, @intCast(n_embd_kv)) * cache_type_size;
                            const nb3: usize = k_cache.*.strides[2];

                            if (env_compat.getenv("ZILLAMA_TRACE_KV_CACHE") != null and trace_kv.count_per_phase == 1) {
                                std.debug.print("[KV_CACHE_PHASE] cache_type_size={} nb1={} nb2={} nb3={}\n", .{ cache_type_size, nb1, nb2, nb3 });
                            }

                            // Attend over the full KV cache capacity (n_ctx). This matches vendor behavior
                            // and ensures decode can see all past tokens (n_past is applied via diag_mask).
                            const k_cache_view = ggml.ggml_view_4d(ctx0, k_cache_upd_flat, head_dim, n_head_kv, n_kv, 1, nb1, nb2, nb3, 0);
                            const v_cache_view = ggml.ggml_view_4d(ctx0, v_cache_upd_flat, head_dim, n_head_kv, n_kv, 1, nb1, nb2, nb3, 0);

                            k_seq = ggml.ggml_permute(ctx0, k_cache_view, 0, 2, 1, 3);
                            v_seq = ggml.ggml_permute(ctx0, v_cache_view, 0, 2, 1, 3);

                            // For incremental decoding the CLI sets `pos[0] = n_past`.
                            // We store n_past in DIAG_MASK_INF op_params at runtime.
                            // Default to 0 here; caller may patch before execution.
                            n_past = 0;
                        }
                    }
                }
            },
            else => {},
        }
    }

    // NOTE: For GQA (grouped-query attention), we do NOT explicitly repeat K/V heads.
    // Instead, the Vulkan p021 shader handles GQA natively via its gqa_ratio parameter,
    // which computes the correct KV head for each Q head using integer division.
    //
    // The naive REPEAT approach produces interleaved head layout (heads 0,2,4,... from KV0,
    // heads 1,3,5,... from KV1) which doesn't match the contiguous grouping expected by
    // standard attention (heads 0-5 from KV0, heads 6-11 from KV1 for gqa_ratio=6).
    //
    // For the kqv = V * softmax(kq) multiplication, the same GQA handling applies.

    // kq = K^T * Q
    // - K: [d, n_kv, n_head_kv]
    // - Q: [d, n_tokens, n_head]
    // => kq: [n_kv, n_tokens, n_head]
    var kq = ggml.ggml_mul_mat(ctx0, k_seq, q);
    kq.mul_mat_set_prec(.F32);

    // DEBUG: Trace kq tensor dimensions and operation type
    if (env_compat.getenv("ZILLAMA_CHECK_KQ_OUTPUT") != null and n_tokens == 5 and _il == 0) {
        std.debug.print("[KQ_DIMS] layer={} kq.dims=[{},{},{},{}] op={}\n", .{
            _il, kq.*.dims[0], kq.*.dims[1], kq.*.dims[2], kq.*.dims[3], kq.*.op,
        });
        std.debug.print("[KQ_DIMS] q.dims=[{},{},{},{}] k_seq.dims=[{},{},{},{}]\n", .{
            q.*.dims[0],     q.*.dims[1],     q.*.dims[2],     q.*.dims[3],
            k_seq.*.dims[0], k_seq.*.dims[1], k_seq.*.dims[2], k_seq.*.dims[3],
        });
        std.debug.print("[KQ_DIMS] kq.strides=[{},{},{},{}]\n", .{
            kq.*.strides[0], kq.*.strides[1], kq.*.strides[2], kq.*.strides[3],
        });
    }

    if (_kq_scale != 1.0) {
        kq = ggml.ggml_scale(ctx0, kq, _kq_scale);
    }
    if (kq_b != null) {
        kq = ggml.ggml_add(ctx0, kq, kq_b.?);
    }

    // Apply causal masking.
    // - For full-seq prefill: n_past=0 masks future tokens inside the block.
    // - For cached decode: the CLI patches n_past per step (pos of current token).
    // Note: n_past is stored in op_params[0] and can be updated in-place.
    kq = ggml.ggml_diag_mask_inf(ctx0, kq, n_past);

    // softmax over the key dimension
    kq = ggml.ggml_soft_max(ctx0, kq);

    // kqv = V * softmax(kq)
    // V: [d, n_kv, n_head] -> [n_kv, d, n_head]
    const v_perm = ggml.ggml_permute(ctx0, v_seq, 1, 0, 2, 3);
    const kqv = ggml.ggml_mul_mat(ctx0, v_perm, kq);

    // [d, n_tokens, n_head] -> [d * n_head, n_tokens]
    var cur = ggml.ggml_permute(ctx0, kqv, 0, 2, 1, 3);
    const d = cur.*.dims[0];
    cur = ggml.ggml_cont_2d(ctx0, cur, d * n_head, n_tokens);

    // DEBUG: Trace attention output dimensions
    if (env_compat.getenv("ZILLAMA_CHECK_ATTN_BLOCK_OUTPUT") != null and n_tokens == 5 and _il == 0) {
        std.debug.print("[ATTN_OUT_DIMS] layer={} cur.dims=[{},{},{},{}] d={} n_head={}\n", .{
            _il, cur.*.dims[0], cur.*.dims[1], cur.*.dims[2], cur.*.dims[3], d, n_head,
        });
    }

    if (wo) |w| {
        cur = ctx0.build_lora_mm(w, cur) catch unreachable;
    }

    if (wo_b) |b| {
        cur = ggml.ggml_add(ctx0, cur, b);
    }

    // expose for forward build
    gctx.gf.build_forward_expand(cur) catch unreachable;

    return cur;
}

pub fn build_ffn_impl(
    gctx: *llm_graph_context,
    cur: *ggml.ggml_tensor,
    up: ?*ggml.ggml_tensor,
    up_b: ?*ggml.ggml_tensor,
    up_s: ?*ggml.ggml_tensor,
    gate: ?*ggml.ggml_tensor,
    gate_b: ?*ggml.ggml_tensor,
    gate_s: ?*ggml.ggml_tensor,
    down: ?*ggml.ggml_tensor,
    down_b: ?*ggml.ggml_tensor,
    down_s: ?*ggml.ggml_tensor,
    act_scales: ?*ggml.ggml_tensor,
    type_op: i32,
    type_gate: i32,
    il: c_int,
) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;

    // Compute "up" projection (supports optional indexed mul_mat_id via *_s).
    var up_out: *ggml.ggml_tensor = cur;
    if (up) |w| {
        if (up_s) |ids| {
            up_out = ggml.ggml_mul_mat_id(ctx0, w, cur, ids);
        } else {
            up_out = ggml.ggml_mul_mat(ctx0, w, cur);
        }
        if (up_b) |b| up_out = ggml.ggml_add(ctx0, up_out, b);
    }

    // Compute gate projection if present.
    var gate_out: ?*ggml.ggml_tensor = null;
    if (gate) |gw| {
        if (gate_s) |ids| {
            gate_out = ggml.ggml_mul_mat_id(ctx0, gw, cur, ids);
        } else {
            gate_out = ggml.ggml_mul_mat(ctx0, gw, cur);
        }
        if (gate_b) |b| gate_out = ggml.ggml_add(ctx0, gate_out.?, b);
    }

    // Activation / gating:
    // - For parallel gated FFNs (e.g., LLaMA SwiGLU), apply activation to the
    //   gate branch and multiply with the up branch.
    // - For non-gated FFNs, apply activation to the up branch.
    var hidden: *ggml.ggml_tensor = up_out;

    const op_is_silu = type_op == @as(i32, @intFromEnum(llm_ffn_op_type.LLM_FFN_SILU));
    const op_is_gelu = type_op == @as(i32, @intFromEnum(llm_ffn_op_type.LLM_FFN_GELU));
    const gate_is_par = type_gate == @as(i32, @intFromEnum(llm_ffn_gate_type.LLM_FFN_PAR));

    if (gate_out) |g_raw| {
        var g = g_raw;
        if (op_is_silu) {
            g = ctx0.silu(g) catch unreachable;
        } else if (op_is_gelu) {
            g = ctx0.gelu(g) catch unreachable;
        }
        if (!gate_is_par) {
            // Fallback: treat non-parallel gating as elementwise multiply.
        }
        hidden = ggml.ggml_mul(ctx0, up_out, g);
    } else {
        if (op_is_silu) {
            hidden = ctx0.silu(hidden) catch unreachable;
        } else if (op_is_gelu) {
            hidden = ctx0.gelu(hidden) catch unreachable;
        } else if (type_op == @as(i32, @intFromEnum(llm_ffn_op_type.LLM_FFN_SWIGLU))) {
            // Vendor behavior: for SWIGLU without an explicit gate tensor, `up_out`
            // is expected to be a concatenation of two equal halves along dim0.
            // ggml_swiglu performs: silu(a0) * a1.
            const ne0: i64 = up_out.*.dims[0];
            const ne1: i64 = up_out.*.dims[1];
            std.debug.assert(@rem(ne0, 2) == 0);
            const half: i64 = @divExact(ne0, 2);

            const row_stride: usize = up_out.*.strides[1];
            const elem_size: usize = up_out.*.type_.type_size();

            const a0 = ggml.ggml_view_2d(ctx0, up_out, half, ne1, row_stride, 0);
            const a1 = ggml.ggml_view_2d(ctx0, up_out, half, ne1, row_stride, @as(usize, @intCast(half)) * elem_size);
            const gated = ctx0.silu(a0) catch unreachable;
            hidden = ggml.ggml_mul(ctx0, gated, a1);
        }
    }

    _ = il;

    // Optional per-activation scaling
    if (act_scales) |s| hidden = ggml.ggml_mul(ctx0, hidden, s);

    // Down projection
    var out: *ggml.ggml_tensor = hidden;
    if (down) |dw| {
        if (down_s) |ids| {
            out = ggml.ggml_mul_mat_id(ctx0, dw, hidden, ids);
        } else {
            out = ggml.ggml_mul_mat(ctx0, dw, hidden);
        }
        if (down_b) |b| out = ggml.ggml_add(ctx0, out, b);
    }

    // Expose for forward-build expansion
    gctx.gf.build_forward_expand(out) catch unreachable;

    return out;
}

// Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context::build_moe_ffn`
//
// Note: this is currently a minimal implementation intended to support Qwen3MoE
// (softmax router + top-k selection + weighted expert FFN). Architectures that
// rely on expert-group masking, llama4 weight-before-FFN, or special gating
// branches are not implemented yet.
pub fn build_moe_ffn_impl(
    gctx: *llm_graph_context,
    cur: *ggml.ggml_tensor,
    gate_inp: *ggml.ggml_tensor,
    up_exps: *ggml.ggml_tensor,
    gate_exps: ?*ggml.ggml_tensor,
    down_exps: *ggml.ggml_tensor,
    exp_probs_b: ?*ggml.ggml_tensor,
    n_expert: i64,
    n_expert_used: i64,
    type_op: llm_ffn_op_type,
    norm_w: bool,
    scale_w: bool,
    w_scale: f32,
    gating_op: llama_expert_gating_func_type,
    il: c_int,
) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;

    const n_embd: i64 = cur.*.dims[0];
    const n_tokens: i64 = cur.*.dims[1];

    const logits = ctx0.build_lora_mm(gate_inp, cur) catch unreachable; // [n_expert, n_tokens]
    gctx.cb(logits, "ffn_moe_logits", il);

    var probs: *ggml.ggml_tensor = switch (gating_op) {
        .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX => ggml.ggml_soft_max(ctx0, logits),
        .LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID => ctx0.sigmoid(logits) catch unreachable,
        .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT => logits,
        else => ggml.ggml_soft_max(ctx0, logits),
    };
    gctx.cb(probs, "ffn_moe_probs", il);

    var selection_probs = probs;
    if (exp_probs_b) |b| {
        selection_probs = ggml.ggml_add(ctx0, probs, b);
        gctx.cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // Expert-group masking (DeepSeek-style): select top n_group_used groups then
    // mask out other groups by setting their logits to -inf.
    // Ported from vendor/llama.cpp/src/llama-graph.cpp: `llm_graph_context::build_moe_ffn`
    if (gctx.hparams.n_expert_groups > 1 and n_tokens > 0) {
        const n_groups: i64 = @intCast(gctx.hparams.n_expert_groups);
        const n_group_used: i64 = @intCast(gctx.hparams.n_group_used);
        std.debug.assert(n_groups > 0);
        std.debug.assert(n_group_used > 0);
        std.debug.assert(@mod(n_expert, n_groups) == 0);
        const n_exp_per_group: i64 = @divTrunc(n_expert, n_groups);

        // [n_exp_per_group, n_expert_groups, n_tokens]
        const selection_groups = ggml.ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, n_groups, n_tokens);

        // top-2 experts per group
        var group_scores = ctx0.argsort_top_k(selection_groups, 2) catch unreachable; // [2, n_groups, n_tokens]
        group_scores = ggml.ggml_get_rows(
            ctx0,
            ggml.ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups.*.dims[0], selection_groups.*.dims[1], selection_groups.*.dims[2]),
            group_scores,
        ); // [1, 2, n_groups, n_tokens]

        // sum top-2 scores for each group
        group_scores = ctx0.sum_rows(ggml.ggml_reshape_3d(ctx0, group_scores, group_scores.*.dims[1], group_scores.*.dims[2], group_scores.*.dims[3])) catch unreachable;
        group_scores = ggml.ggml_reshape_2d(ctx0, group_scores, group_scores.*.dims[1], group_scores.*.dims[2]); // [n_groups, n_tokens]

        const expert_groups = ctx0.argsort_top_k(group_scores, @as(i32, @intCast(n_group_used))) catch unreachable; // [n_group_used, n_tokens]
        gctx.cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out other groups
        var masked = ggml.ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        masked = ggml.ggml_set_rows(ctx0, ggml.ggml_fill(ctx0, selection_groups, -std.math.inf(f32)), masked, expert_groups);
        selection_probs = ggml.ggml_reshape_2d(ctx0, masked, n_expert, n_tokens);
        gctx.cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    const selected_experts = ctx0.argsort_top_k(selection_probs, @as(i32, @intCast(n_expert_used))) catch unreachable; // [n_expert_used, n_tokens]
    gctx.cb(selected_experts, "ffn_moe_topk", il);

    // gather weights for selected experts
    probs = ggml.ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    var weights = ggml.ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    gctx.cb(weights, "ffn_moe_weights", il);

    if (gating_op == .LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        var w2 = ggml.ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        w2 = ggml.ggml_soft_max(ctx0, w2);
        weights = ggml.ggml_reshape_3d(ctx0, w2, 1, n_expert_used, n_tokens);
        gctx.cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        var w2 = ggml.ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        var weights_sum = ctx0.sum_rows(w2) catch unreachable; // [1, n_tokens]
        gctx.cb(weights_sum, "ffn_moe_weights_sum", il);

        // Avoid division by zero, clamp to smallest number representable by F16.
        weights_sum = ctx0.clamp(weights_sum, 6.103515625e-5, std.math.inf(f32)) catch unreachable;
        gctx.cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        w2 = ggml.ggml_div(ctx0, w2, weights_sum);
        gctx.cb(w2, "ffn_moe_weights_norm", il);

        weights = ggml.ggml_reshape_3d(ctx0, w2, 1, n_expert_used, n_tokens);
    }

    if (scale_w) {
        weights = ggml.ggml_scale(ctx0, weights, w_scale);
        gctx.cb(weights, "ffn_moe_weights_scaled", il);
    }

    // reshape input to match vendor path: [n_embd, 1, n_tokens]
    const cur3 = ggml.ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    const up = ctx0.build_lora_mm_id(up_exps, cur3, selected_experts) catch unreachable; // [n_ff, n_expert_used, n_tokens]
    gctx.cb(up, "ffn_moe_up", il);

    const gate: *ggml.ggml_tensor = if (gate_exps) |gw| blk: {
        const g = ctx0.build_lora_mm_id(gw, cur3, selected_experts) catch unreachable; // [n_ff, n_expert_used, n_tokens]
        gctx.cb(g, "ffn_moe_gate", il);
        break :blk g;
    } else up;

    // Activation.
    // Vendor behavior: if `gate_exps` is null, apply the activation directly to `up`.
    // Otherwise, apply activation to `gate` and multiply by `up` (gated FFN).
    var hidden: *ggml.ggml_tensor = undefined;
    if (gate_exps != null) {
        switch (type_op) {
            .LLM_FFN_SILU => hidden = ggml.ggml_mul(ctx0, up, ctx0.silu(gate) catch unreachable),
            .LLM_FFN_GELU => hidden = ggml.ggml_mul(ctx0, up, ctx0.gelu(gate) catch unreachable),
            else => hidden = ggml.ggml_mul(ctx0, up, ctx0.silu(gate) catch unreachable),
        }
    } else {
        switch (type_op) {
            .LLM_FFN_SILU => hidden = ctx0.silu(gate) catch unreachable,
            .LLM_FFN_GELU => hidden = ctx0.gelu(gate) catch unreachable,
            else => hidden = ctx0.silu(gate) catch unreachable,
        }
    }
    gctx.cb(hidden, "ffn_moe_act", il);

    var experts = ctx0.build_lora_mm_id(down_exps, hidden, selected_experts) catch unreachable; // [n_embd, n_expert_used, n_tokens]
    gctx.cb(experts, "ffn_moe_down", il);

    experts = ggml.ggml_mul(ctx0, experts, weights);
    gctx.cb(experts, "ffn_moe_weighted", il);

    const used: usize = @intCast(gctx.hparams.n_expert_used);
    std.debug.assert(used > 0);

    var moe_out: *ggml.ggml_tensor = undefined;
    for (0..used) |i| {
        const view = ctx0.view_2d(experts, n_embd, n_tokens, experts.*.strides[2], i * experts.*.strides[1]) catch unreachable;
        if (i == 0) {
            moe_out = view;
        } else {
            moe_out = ggml.ggml_add(ctx0, moe_out, view);
        }
    }

    if (used == 1) {
        moe_out = ggml.ggml_cont(ctx0, moe_out);
    }

    gctx.cb(moe_out, "ffn_moe_out", il);
    return moe_out;
}

pub fn build_cvec_impl(gctx: *llm_graph_context, cur: *ggml.ggml_tensor, il: c_int) *ggml.ggml_tensor {
    const ctx0 = gctx.ctx0;

    const cvec = gctx.cvec orelse return cur;

    if (cvec.*.tensors.items.len == 0) return cur;
    if (il < 0) return cur;

    const idx: usize = @intCast(il);
    if (idx >= cvec.*.tensors.items.len) return cur;

    const layer_dir = cvec.*.tensors.items[idx];
    if (layer_dir == null) return cur;

    return ggml.ggml_add(ctx0, cur, layer_dir.?);
}

pub fn llm_graph_context_init(params: llm_graph_params) ?llm_graph_context {
    const cb: *const llm_graph_cb = params.cb orelse &_llm_graph_cb_noop;

    if (params.res == null) return null;

    const res_p = params.res.?;

    return llm_graph_context{
        .arch = params.arch,
        // Store copies: `params` is passed by value through the public graph
        // build APIs, so taking pointers to its fields would dangle.
        .hparams = params.hparams,
        .cparams = params.cparams,
        .ubatch = params.ubatch,

        .n_embd = @intCast(params.hparams.n_embd),
        .n_layer = @intCast(params.hparams.n_layer),
        .n_rot = @intCast(params.hparams.n_rot),
        .n_ctx = @intCast(params.cparams.n_ctx),
        .n_head = @intCast(params.hparams.n_head_arr[0]),
        .n_head_kv = @intCast(params.hparams.n_head_kv_arr[0]),
        .n_embd_head_k = @intCast(params.hparams.n_embd_head_k),
        .n_embd_k_gqa = @intCast(params.hparams.n_embd_head_k),
        .n_embd_head_v = @intCast(params.hparams.n_embd_head_v),
        .n_embd_v_gqa = @intCast(params.hparams.n_embd_head_v),
        .n_expert = @intCast(params.hparams.n_expert),
        .n_expert_used = @intCast(params.hparams.n_expert_used),

        .freq_base = params.cparams.rope_freq_base,
        .freq_scale = params.cparams.rope_freq_scale,
        .ext_factor = params.cparams.yarn_ext_factor,
        .attn_factor = params.cparams.yarn_attn_factor,
        .beta_fast = params.cparams.yarn_beta_fast,
        .beta_slow = params.cparams.yarn_beta_slow,
        .norm_eps = params.hparams.f_norm_eps,
        .norm_rms_eps = params.hparams.f_norm_rms_eps,

        .n_tokens = @intCast(params.ubatch.n_tokens),
        .n_outputs = @intCast(params.n_outputs),
        .n_ctx_orig = @intCast(params.cparams.n_ctx_orig_yarn),

        .pooling_type = params.hparams.pooling_type,
        .rope_type = params.hparams.rope_type,

        .sched = params.sched,
        .backend_cpu = params.backend_cpu,

        .cvec = params.cvec,
        .loras = params.loras,
        .mctx = params.mctx,
        .cross = params.cross,

        .cb_func = cb,

        .res = res_p,

        .ctx0 = res_p.*.ctx,
        .gf = res_p.*.gf,
    };
}

pub const llm_graph_input_rs = struct {
    s_copy: ?*ggml.ggml_tensor,
    s_copy_main: ?*ggml.ggml_tensor,
    s_copy_extra: ?*ggml.ggml_tensor,
    mctx: *const llama_memory_context_i_struct,
};

pub const llm_graph_input_attn_kv = struct {
    self_k_idxs: ?*ggml.ggml_tensor,
    self_v_idxs: ?*ggml.ggml_tensor,

    self_kq_mask: ?*ggml.ggml_tensor,
    self_kq_mask_cnv: ?*ggml.ggml_tensor,

    hparams: llama_hparams,
    cparams: llama_cparams,

    mctx: *const llama_memory_context_i_struct,
};

pub const llm_graph_cb = fn (ubatch: *const llama_ubatch, cur: *ggml.ggml_tensor, name: [*]const u8, il: c_int) void;

pub const llm_graph_input_i_struct = extern struct {};
pub const llm_graph_input_i = *llm_graph_input_i_struct;

pub const llm_graph_result = struct {
    t_tokens: ?*ggml.ggml_tensor,
    // Ported from vendor/llama.cpp/src/llama-graph.cpp: position input tensor (used for RoPE).
    t_pos: ?*ggml.ggml_tensor = null,
    // Ported from vendor/llama.cpp/src/llama-graph.cpp: recurrent state copy indices (I32 [n_rs]).
    t_rs_copy: ?*ggml.ggml_tensor = null,
    t_logits: ?*ggml.ggml_tensor,
    t_embd: ?*ggml.ggml_tensor,
    t_embd_pooled: ?*ggml.ggml_tensor,
    t_attn_scale: ?*ggml.ggml_tensor,

    gf: *ggml.ggml_cgraph,
    ctx: *ggml.ggml_context,

    inputs: ?*std.ArrayList(llm_graph_input_i),

    max_nodes: i64,
};

pub const llm_graph_params = struct {
    arch: llm_arch,

    hparams: llama_hparams,
    cparams: llama_cparams,

    ubatch: llama_ubatch,

    gtype: llm_graph_type,

    sched: ggml.ggml_backend_sched_t,
    backend_cpu: ggml.ggml_backend_t,

    cvec: ?*const llama_adapter_cvec,
    loras: ?*const llama_adapter_loras,
    mctx: ?llama_memory_context_i,
    cross: ?llama_cross,

    n_outputs: u32,

    cb: ?*const llm_graph_cb,

    res: ?*llm_graph_result,
};

pub const llm_graph_context = struct {
    arch: llm_arch,

    hparams: llama_hparams,
    cparams: llama_cparams,
    ubatch: llama_ubatch,

    n_embd: i64,
    n_layer: i64,
    n_rot: i64,
    n_ctx: i64,
    n_head: i64,
    n_head_kv: i64,
    n_embd_head_k: i64,
    n_embd_k_gqa: i64,
    n_embd_head_v: i64,
    n_embd_v_gqa: i64,
    n_expert: i64,
    n_expert_used: i64,

    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    norm_eps: f32,
    norm_rms_eps: f32,

    n_tokens: i64,
    n_outputs: i64,
    n_ctx_orig: i32,

    pooling_type: llama_pooling_type,
    rope_type: llama_rope_type,

    sched: ggml.ggml_backend_sched_t,
    backend_cpu: ggml.ggml_backend_t,

    cvec: ?*const llama_adapter_cvec,
    loras: ?*const llama_adapter_loras,
    mctx: ?llama_memory_context_i,
    cross: ?llama_cross,

    cb_func: *const llm_graph_cb,

    res: *llm_graph_result,

    ctx0: *ggml.ggml_context,
    gf: *ggml.ggml_cgraph,

    pub fn cb(self: llm_graph_context, cur: *ggml.ggml_tensor, name: []const u8, il: c_int) void {
        self.cb_func(&self.ubatch, cur, name.ptr, il);
    }
};

fn _llm_graph_cb_noop(ubatch: *const llama_ubatch, cur: *ggml.ggml_tensor, name: [*]const u8, il: c_int) void {
    _ = ubatch;
    _ = cur;
    _ = name;
    _ = il;
}

fn tensorHasAncestorOpForTest(tensor_opt: ?*ggml.ggml_tensor, wanted: ggml.ggml_op, depth: usize) bool {
    const tensor = tensor_opt orelse return false;
    if (tensor.*.op == wanted) return true;
    if (depth == 0) return false;

    for (tensor.*.src[0..ggml.GGML_MAX_SRC]) |src| {
        if (tensorHasAncestorOpForTest(src, wanted, depth - 1)) {
            return true;
        }
    }

    return false;
}

test "graph: build_attn_impl kv-cache GQA avoids repeat and preserves grouped KV heads" {
    const allocator = std.testing.allocator;

    const ggml_ctx = try ggml.ggml_init(allocator, .{
        .mem_size = 8 * 1024 * 1024,
        .no_alloc = false,
        .pool_allocator = null,
    });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 128);
    defer cgraph.deinit(allocator);

    var res = llm_graph_result{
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
        .max_nodes = 128,
    };

    var hparams = std.mem.zeroes(llama_hparams);
    hparams.n_embd = 16;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_head_arr[0] = 4;
    hparams.n_head_kv_arr[0] = 2;
    hparams.rope_type = .LLAMA_ROPE_TYPE_NORM;

    var dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined;
    const cparams = llama_cparams{
        .n_ctx = 8,
        .n_ctx_seq = 8,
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

    const ubatch = llama_ubatch{
        .b_equal_seqs = 0,
        .n_tokens = 2,
        .n_seq_tokens = 2,
        .n_seqs = 1,
        .n_seqs_unq = 0,
        .n_pos = 0,
        .token = null,
        .embd = null,
        .pos = null,
        .n_seq_id = null,
        .seq_id = null,
        .seq_id_unq = null,
        .seq_idx = null,
        .output = null,
        .data = null,
    };

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    var kv_cache = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, 1, 8, 4, 2);
    defer kv_cache.deinit(allocator);

    var mctx_storage = llama_memory_context_i_struct{
        .kind = .kv_cache,
        .kv = @ptrCast(&kv_cache),
        .rs = null,
    };

    const params = llm_graph_params{
        .arch = .LLM_ARCH_QWEN3,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = null,
        .loras = null,
        .mctx = &mctx_storage,
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    var gctx = llm_graph_context_init(params) orelse return error.TestUnexpectedResult;
    _ = build_inp_pos_impl(&gctx);

    const q_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 4, 2);
    const k_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 2, 2);
    const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, 4, 2, 2);

    const out = build_attn_impl(&gctx, null, null, null, q_cur, k_cur, v_cur, null, null, null, 1.0, 0);
    try std.testing.expectEqual(@as(i64, 16), out.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 2), out.*.dims[1]);

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var repeat_count: usize = 0;
    var set_rows_count: usize = 0;
    var diag_mask_count: usize = 0;
    var soft_max_count: usize = 0;
    var mul_mat_count: usize = 0;
    var kq_node: ?*ggml.ggml_tensor = null;
    var kqv_node: ?*ggml.ggml_tensor = null;

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        switch (t.*.op) {
            .REPEAT => repeat_count += 1,
            .SET_ROWS => set_rows_count += 1,
            .DIAG_MASK_INF => diag_mask_count += 1,
            .SOFT_MAX => soft_max_count += 1,
            .MUL_MAT => {
                mul_mat_count += 1;
                if (t.*.dims[0] == 8 and t.*.dims[1] == 2 and t.*.dims[2] == 4) {
                    kq_node = t;
                }
                if (t.*.dims[0] == 4 and t.*.dims[1] == 2 and t.*.dims[2] == 4) {
                    kqv_node = t;
                }
            },
            else => {},
        }
    }

    try std.testing.expectEqual(@as(usize, 0), repeat_count);
    try std.testing.expectEqual(@as(usize, 2), set_rows_count);
    try std.testing.expectEqual(@as(usize, 1), diag_mask_count);
    try std.testing.expectEqual(@as(usize, 1), soft_max_count);
    try std.testing.expectEqual(@as(usize, 2), mul_mat_count);
    try std.testing.expect(kq_node != null);
    try std.testing.expect(kqv_node != null);

    const kq = kq_node orelse return error.TestUnexpectedResult;
    const kq_k = kq.*.src[0] orelse return error.TestUnexpectedResult;
    const kq_q = kq.*.src[1] orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(i64, 2), kq_k.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 4), kq_q.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 4), kq.*.dims[2]);

    const kqv = kqv_node orelse return error.TestUnexpectedResult;
    const kqv_v = kqv.*.src[0] orelse return error.TestUnexpectedResult;
    const kqv_probs = kqv.*.src[1] orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(i64, 2), kqv_v.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 4), kqv_probs.*.dims[2]);
    try std.testing.expectEqual(ggml.ggml_op.SOFT_MAX, kqv_probs.*.op);
}

test "graph: grouped-head decode block threads cache-backed attention into ffn and logits" {
    const allocator = std.testing.allocator;

    const ggml_ctx = try ggml.ggml_init(allocator, .{
        .mem_size = 16 * 1024 * 1024,
        .no_alloc = false,
        .pool_allocator = null,
    });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 256);
    defer cgraph.deinit(allocator);

    var res = llm_graph_result{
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
        .max_nodes = 256,
    };

    var hparams = std.mem.zeroes(llama_hparams);
    hparams.n_embd = 16;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_embd_head_v = 4;
    hparams.n_head_arr[0] = 4;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.rope_type = .LLAMA_ROPE_TYPE_NORM;

    var dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined;
    const cparams = llama_cparams{
        .n_ctx = 8,
        .n_ctx_seq = 8,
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

    const ubatch = llama_ubatch{
        .b_equal_seqs = 0,
        .n_tokens = 2,
        .n_seq_tokens = 2,
        .n_seqs = 1,
        .n_seqs_unq = 0,
        .n_pos = 0,
        .token = null,
        .embd = null,
        .pos = null,
        .n_seq_id = null,
        .seq_id = null,
        .seq_id_unq = null,
        .seq_idx = null,
        .output = null,
        .data = null,
    };

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    var kv_cache = try kv_cache_mod.KvCache.init(allocator, ggml_ctx, 1, 8, 4, 2);
    defer kv_cache.deinit(allocator);

    var mctx_storage = llama_memory_context_i_struct{
        .kind = .kv_cache,
        .kv = @ptrCast(&kv_cache),
        .rs = null,
    };

    const params = llm_graph_params{
        .arch = .LLM_ARCH_QWEN3,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = null,
        .loras = null,
        .mctx = &mctx_storage,
        .cross = null,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    var gctx = llm_graph_context_init(params) orelse return error.TestUnexpectedResult;
    _ = build_inp_pos_impl(&gctx);

    const n_embd: i64 = 16;
    const n_tokens: i64 = 2;
    const head_dim: i64 = 4;
    const n_head: i64 = 4;
    const n_head_kv: i64 = 2;
    const ff_dim: i64 = 24;
    const vocab: i64 = 12;

    const inpL = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_tokens);
    const q_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, head_dim, n_head, n_tokens);
    const k_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, head_dim, n_head_kv, n_tokens);
    const v_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, head_dim, n_head_kv, n_tokens);

    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff_dim);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff_dim, n_embd);
    const output_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);

    const attn_out = build_attn_impl(&gctx, null, wo, null, q_cur, k_cur, v_cur, null, null, null, 1.0, 0);
    try std.testing.expectEqual(@as(i64, n_embd), attn_out.*.dims[0]);
    try std.testing.expectEqual(@as(i64, n_tokens), attn_out.*.dims[1]);

    const ffn_inp = ggml.ggml_add(ggml_ctx, attn_out, inpL);
    const ffn_normed = build_norm_impl(
        ggml_ctx,
        ffn_inp,
        ffn_norm,
        null,
        1,
        0,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    const ffn_out = build_ffn_impl(
        &gctx,
        ffn_normed,
        ffn_up,
        null,
        null,
        ffn_gate,
        null,
        null,
        ffn_down,
        null,
        null,
        null,
        @intFromEnum(llm_ffn_op_type.LLM_FFN_SILU),
        @intFromEnum(llm_ffn_gate_type.LLM_FFN_PAR),
        0,
    );
    const layer_out = ggml.ggml_add(ggml_ctx, ffn_out, ffn_inp);
    const result_norm = build_norm_impl(
        ggml_ctx,
        layer_out,
        output_norm,
        null,
        1,
        -1,
        hparams.n_norm_groups,
        hparams.f_norm_group_eps,
        hparams.f_norm_eps,
        hparams.f_norm_rms_eps,
    );
    const logits = gctx.ctx0.build_lora_mm(output, result_norm) catch unreachable;
    gctx.gf.build_forward_expand(logits) catch unreachable;

    try std.testing.expectEqual(@as(i64, vocab), logits.*.dims[0]);
    try std.testing.expectEqual(@as(i64, n_tokens), logits.*.dims[1]);

    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
    var repeat_count: usize = 0;
    var set_rows_count: usize = 0;
    var diag_mask_count: usize = 0;
    var soft_max_count: usize = 0;
    var mul_mat_count: usize = 0;
    var rms_norm_count: usize = 0;
    var add_count: usize = 0;
    var silu_count: usize = 0;
    var mul_count: usize = 0;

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
            .MUL => mul_count += 1,
            else => {},
        }
    }

    try std.testing.expectEqual(@as(usize, 0), repeat_count);
    try std.testing.expectEqual(@as(usize, 2), set_rows_count);
    try std.testing.expectEqual(@as(usize, 1), diag_mask_count);
    try std.testing.expectEqual(@as(usize, 1), soft_max_count);
    try std.testing.expect(mul_mat_count >= 7);
    try std.testing.expect(rms_norm_count >= 2);
    try std.testing.expect(add_count >= 2);
    try std.testing.expect(silu_count >= 1);
    try std.testing.expect(mul_count >= 3);

    try std.testing.expect(tensorHasAncestorOpForTest(logits, .SET_ROWS, 32));
    try std.testing.expect(tensorHasAncestorOpForTest(logits, .DIAG_MASK_INF, 32));
    try std.testing.expect(tensorHasAncestorOpForTest(logits, .SOFT_MAX, 32));
    try std.testing.expect(tensorHasAncestorOpForTest(logits, .UNARY, 32));
}
