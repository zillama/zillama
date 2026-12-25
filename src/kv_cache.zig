const std = @import("std");
const ggml = @import("ggml");

/// Simple per-layer KV cache used by the CLI.
///
/// Ownership/lifetime:
/// - The `k`/`v` tensor headers are allocated inside the passed `ggml_context`.
/// - The slices `k` and `v` are owned by the caller and must be freed via `deinit()`.
/// - Device buffers backing these tensors are managed by the backend buffer context.
pub const KvCache = struct {
    n_layer: usize,
    n_ctx: i64,

    /// Head dimension for this model (per-head embedding size).
    head_dim: i64,

    /// Number of KV heads.
    n_head_kv: i64,

    /// Per-layer K cache tensor.
    ///
    /// Ported layout intent from vendor/llama.cpp/src/llama-kv-cache.cpp:
    /// - K cache is allocated as a flat embedding dimension along axis 0.
    /// - Shape: [head_dim * n_head_kv, n_ctx, 1]
    ///
    /// This layout allows creating a 4D view [head_dim, n_head_kv, n_ctx, 1]
    /// and then permuting to the attention-friendly [head_dim, n_ctx, n_head_kv, 1]
    /// without making the cache itself non-contiguous.
    k: []*ggml.ggml_tensor_struct,
    /// Per-layer V cache tensor, shape: [head_dim * n_head_kv, n_ctx, 1]
    v: []*ggml.ggml_tensor_struct,

    pub fn init(
        allocator: std.mem.Allocator,
        ctx0: *ggml.ggml_context,
        n_layer: usize,
        n_ctx: i64,
        head_dim: i64,
        n_head_kv: i64,
    ) !KvCache {
        const k = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(k);

        const v = try allocator.alloc(*ggml.ggml_tensor_struct, n_layer);
        errdefer allocator.free(v);

        const n_embd_kv: i64 = head_dim * n_head_kv;

        for (k, 0..) |*dst, il| {
            const t = ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F16, n_embd_kv, n_ctx, 1);
            // Layer-aware naming so Vulkan multi-GPU layer placement can colocate KV with
            // the corresponding repeating layer (and thus actually use multiple devices).
            //
            // Ported intent from vendor/llama.cpp/src/llama-kv-cache.cpp: per-layer KV cache.
            var name_buf: [64]u8 = undefined;
            const name = std.fmt.bufPrint(&name_buf, "blk.{d}.k_cache", .{il}) catch |err| {
                std.log.warn("failed to format k_cache tensor name for layer {}: {}", .{ il, err });
                return err;
            };
            @memset(t.name[0..], 0);
            const n = @min(name.len, t.name.len - 1);
            @memcpy(t.name[0..n], name[0..n]);
            dst.* = t;
        }

        for (v, 0..) |*dst, il| {
            const t = ggml.ggml_new_tensor_3d(ctx0, ggml.ggml_type.F16, n_embd_kv, n_ctx, 1);
            var name_buf: [64]u8 = undefined;
            const name = std.fmt.bufPrint(&name_buf, "blk.{d}.v_cache", .{il}) catch |err| {
                std.log.warn("failed to format v_cache tensor name for layer {}: {}", .{ il, err });
                return err;
            };
            @memset(t.name[0..], 0);
            const n = @min(name.len, t.name.len - 1);
            @memcpy(t.name[0..n], name[0..n]);
            dst.* = t;
        }

        return .{
            .n_layer = n_layer,
            .n_ctx = n_ctx,
            .head_dim = head_dim,
            .n_head_kv = n_head_kv,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *KvCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }
};
