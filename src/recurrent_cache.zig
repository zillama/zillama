const std = @import("std");
const ggml = @import("ggml");

const llama = @import("llama.zig");

fn setLayerTensorName(t: *ggml.ggml_tensor_struct, layer_idx: usize, suffix: []const u8) void {
    var name_buf: [64]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, "blk.{d}.{s}", .{ layer_idx, suffix }) catch |err| {
        std.log.warn("failed to format recurrent cache tensor name 'blk.{d}.{s}': {}", .{ layer_idx, suffix, err });
        return;
    };
    @memset(t.name[0..], 0);
    const n = @min(name.len, t.name.len - 1);
    @memcpy(t.name[0..n], name[0..n]);
}

/// Simple per-layer recurrent (R/S) state cache.
///
/// This is an intentionally minimal Zig-side cache used by recurrent/hybrid model
/// graph builders (e.g. Mamba/RWKV/Qwen3Next).
///
/// Ownership/lifetime:
/// - The `r`/`s` tensor headers are allocated inside the passed `ggml_context`.
/// - The slices `r` and `s` are owned by the caller and must be freed via `deinit()`.
/// - Device buffers backing these tensors are managed by the backend buffer context.
pub const RecurrentCache = struct {
    n_layer: usize,

    /// Total number of RS "cells" in the cache.
    ///
    /// Vendor meaning: `llama_memory_recurrent::size`.
    size: u32,

    /// Number of token-position rows held by each QSA raw-key cache.
    /// This is separate from `size`: recurrent state has one row per active
    /// sequence, while QSA retains one raw index key per token position.
    index_size: u32,

    /// Cache "head" for the current batch.
    ///
    /// Vendor meaning: `llama_memory_recurrent::head`.
    head: u32,

    /// Index of the first known-zero state row (or -1 if none).
    ///
    /// Vendor meaning: `llama_memory_recurrent::rs_z`.
    rs_z: i32,

    /// Per-layer R state storage, shape: 1D [n_embd_r * size]
    r: []*ggml.ggml_tensor_struct,
    /// Per-layer S state storage, shape: 1D [n_embd_s * size]
    s: []*ggml.ggml_tensor_struct,
    /// Qwen4 PLE layers keep a separate dilated-convolution history. Null entries
    /// belong to non-PLE layers. Tensor storage is owned by the GGML context.
    ple: []?*ggml.ggml_tensor_struct,
    /// Raw indexer keys are kept by token position for each compressed layer.
    index_k: []?*ggml.ggml_tensor_struct,

    pub fn init(
        allocator: std.mem.Allocator,
        ctx0: *ggml.ggml_context,
        hparams: *const llama.llama_hparams,
        n_layer: usize,
        size: u32,
    ) !RecurrentCache {
        return initWithIndexSize(allocator, ctx0, hparams, n_layer, size, size);
    }

    /// Recurrent `r_l`/`s_l` are sequence-state rows; Qwen4 `index_k` rows are token-position indexed.
    /// The sizes are separate because the single-sequence CLI needs one recurrent
    /// state row and a context-sized QSA key cache.
    pub fn initWithIndexSize(
        allocator: std.mem.Allocator,
        ctx0: *ggml.ggml_context,
        hparams: *const llama.llama_hparams,
        n_layer: usize,
        size: u32,
        index_size: u32,
    ) !RecurrentCache {
        if (size == 0 or (hparams.qwen4exp.indexer_head_size != 0 and index_size == 0)) return error.InvalidRecurrentCacheShape;
        const r = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(r);

        const s = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(s);

        const ple = try allocator.alloc(?*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(ple);
        @memset(ple, null);

        const index_k = try allocator.alloc(?*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(index_k);
        @memset(index_k, null);

        const n_embd_r: i64 = @intCast(hparams.n_embd_r());
        const n_embd_s: i64 = @intCast(hparams.n_embd_s());
        const size_i64: i64 = @intCast(size);
        const index_size_i64: i64 = @intCast(index_size);

        for (r, 0..) |*dst, il| {
            const t = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.F32, n_embd_r * size_i64);
            setLayerTensorName(t, il, "r_cache");
            dst.* = t;
        }

        for (s, 0..) |*dst, il| {
            const t = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.F32, n_embd_s * size_i64);
            setLayerTensorName(t, il, "s_cache");
            dst.* = t;
        }

        if (hparams.qwen4exp.ple_n_heads != 0) {
            const hc_dim: i64 = @intCast(hparams.n_embd * hparams.qwen4exp.dsv4_hc_mult);
            const kernel: i64 = @intCast(hparams.qwen4exp.ple_conv_kernel);
            const dilation: i64 = @intCast(hparams.qwen4exp.ple_ngram_size);
            if (hc_dim <= 0 or kernel <= 0 or dilation <= 0) return error.InvalidPLeCacheShape;
            const history = (kernel - 1) * dilation;
            const state_size = std.math.mul(i64, history * hc_dim, size_i64) catch return error.InvalidPLeCacheShape;

            for (ple, 0..) |*dst, il| {
                if (!hparams.qwen4exp.isPle(@intCast(il))) continue;
                const t = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.F32, state_size);
                setLayerTensorName(t, il, "ple_cache");
                dst.* = t;
            }
        }

        if (hparams.qwen4exp.indexer_head_size != 0) {
            const index_width: i64 = @intCast(hparams.qwen4exp.indexer_head_size);
            if (index_width <= 0) return error.InvalidIndexerCacheShape;
            for (index_k, 0..) |*dst, il| {
                if (hparams.qwen4exp.dsv4_compress_ratios[il] == 0) continue;
                const t = ggml.ggml_new_tensor_2d(ctx0, ggml.ggml_type.F32, index_width, index_size_i64);
                setLayerTensorName(t, il, "index_k_cache");
                dst.* = t;
            }
        }

        return .{
            .n_layer = n_layer,
            .size = size,
            .index_size = index_size,
            .head = 0,
            .rs_z = -1,
            .r = r,
            .s = s,
            .ple = ple,
            .index_k = index_k,
        };
    }

    pub fn deinit(self: *RecurrentCache, allocator: std.mem.Allocator) void {
        allocator.free(self.r);
        allocator.free(self.s);
        allocator.free(self.ple);
        allocator.free(self.index_k);
        self.* = undefined;
    }

    pub fn get_r_l(self: *const RecurrentCache, il: usize) *ggml.ggml_tensor_struct {
        std.debug.assert(il < self.n_layer);
        return self.r[il];
    }

    pub fn get_s_l(self: *const RecurrentCache, il: usize) *ggml.ggml_tensor_struct {
        std.debug.assert(il < self.n_layer);
        return self.s[il];
    }

    /// Returns the PLE convolution state for a PLE layer; the cache owns the
    /// tensor header through its GGML context and the caller must not free it.
    pub fn get_ple_l(self: *const RecurrentCache, il: usize) ?*ggml.ggml_tensor_struct {
        std.debug.assert(il < self.n_layer);
        return self.ple[il];
    }

    /// Returns the raw QSA indexer-key cache for a compressed attention layer.
    /// The tensor is owned by the GGML context; callers only create graph views.
    pub fn get_index_k_l(self: *const RecurrentCache, il: usize) ?*ggml.ggml_tensor_struct {
        std.debug.assert(il < self.n_layer);
        return self.index_k[il];
    }
};

test "qwen4 recurrent cache separates sequence state rows from QSA token rows" {
    const allocator = std.testing.allocator;
    const ctx0 = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx0);

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.ssm_d_conv = 2;
    hparams.ssm_d_inner = 4;
    hparams.ssm_d_state = 2;
    hparams.ssm_n_group = 1;
    hparams.qwen4exp.indexer_head_size = 2;
    hparams.qwen4exp.dsv4_compress_ratios[0] = 2;

    var cache = try RecurrentCache.initWithIndexSize(allocator, ctx0, &hparams, 1, 1, 8);
    defer cache.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 1), cache.size);
    try std.testing.expectEqual(@as(u32, 8), cache.index_size);
    try std.testing.expectEqual(@as(i64, 8), cache.get_r_l(0).*.dims[0]);
    try std.testing.expectEqual(@as(i64, 8), cache.get_s_l(0).*.dims[0]);
    try std.testing.expectEqual(@as(i64, 2), cache.get_index_k_l(0).?.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 8), cache.get_index_k_l(0).?.*.dims[1]);
}
