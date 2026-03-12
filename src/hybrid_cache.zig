const std = @import("std");
const ggml = @import("ggml");

const kv_cache = @import("kv_cache.zig");
const recurrent_cache = @import("recurrent_cache.zig");
const llama = @import("llama.zig");

/// A minimal hybrid memory cache combining transformer KV cache and recurrent RS cache.
///
/// Ported conceptually from vendor/llama.cpp: `llama_memory_hybrid_context` which provides
/// `get_attn()` + `get_recr()`.
///
/// Ownership/lifetime:
/// - Owns both sub-caches; call `deinit()` to free slices.
pub const HybridCache = struct {
    kv: kv_cache.KvCache,
    rs: recurrent_cache.RecurrentCache,

    pub fn init(
        allocator: std.mem.Allocator,
        ctx0: *ggml.ggml_context,
        hparams: *const llama.llama_hparams,
        cparams: *const llama.llama_cparams,
    ) !HybridCache {
        const head_dim: i64 = @intCast(hparams.n_embd_head_k);
        const n_layer: usize = @intCast(hparams.n_layer);
        const n_head_kv: i64 = @intCast(hparams.n_head_kv_arr[0]);
        const n_ctx: i64 = @intCast(cparams.n_ctx);

        // RS cache sizing is model/runtime specific; default to n_ctx cells.
        // This is a conservative placeholder until a full recurrent memory manager
        // is ported (slot finding/seq accounting).
        const rs_size: u32 = cparams.n_ctx;

        return .{
            .kv = try kv_cache.KvCache.init(allocator, ctx0, n_layer, n_ctx, head_dim, n_head_kv),
            .rs = try recurrent_cache.RecurrentCache.init(allocator, ctx0, hparams, n_layer, rs_size),
        };
    }

    pub fn deinit(self: *HybridCache, allocator: std.mem.Allocator) void {
        self.rs.deinit(allocator);
        self.kv.deinit(allocator);
        self.* = undefined;
    }
};
