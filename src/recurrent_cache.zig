const std = @import("std");
const ggml = @import("ggml");

const llama = @import("llama.zig");

/// Simple per-layer recurrent (R/S) state cache.
///
/// Ported from vendor/llama.cpp/src/llama-memory-recurrent.cpp: allocation of `r_l`/`s_l` tensors.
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

    pub fn init(
        allocator: std.mem.Allocator,
        ctx0: *ggml.ggml_context,
        hparams: *const llama.llama_hparams,
        n_layer: usize,
        size: u32,
    ) !RecurrentCache {
        const r = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(r);

        const s = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(s);

        const n_embd_r: i64 = @intCast(hparams.n_embd_r());
        const n_embd_s: i64 = @intCast(hparams.n_embd_s());
        const size_i64: i64 = @intCast(size);

        for (r, 0..) |*dst, il| {
            _ = il;
            const t = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.F32, n_embd_r * size_i64);
            dst.* = t;
        }

        for (s, 0..) |*dst, il| {
            _ = il;
            const t = ggml.ggml_new_tensor_1d(ctx0, ggml.ggml_type.F32, n_embd_s * size_i64);
            dst.* = t;
        }

        return .{
            .n_layer = n_layer,
            .size = size,
            .head = 0,
            .rs_z = -1,
            .r = r,
            .s = s,
        };
    }

    pub fn deinit(self: *RecurrentCache, allocator: std.mem.Allocator) void {
        allocator.free(self.r);
        allocator.free(self.s);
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
};
