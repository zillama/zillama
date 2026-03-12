// Environment variable handling for the Vulkan backend
// Refactor: Centralized all GGML_VK_* environment variable names and access functions.
// Previously these were scattered across instance.zig and device_init.zig.

const std = @import("std");

/// All environment variable names used by the Vulkan backend.
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
pub const Vars = struct {
    // Device selection
    pub const VISIBLE_DEVICES = "GGML_VK_VISIBLE_DEVICES";

    // Feature toggles (presence = enabled/disabled)
    pub const DISABLE_F16 = "GGML_VK_DISABLE_F16";
    pub const DISABLE_COOPMAT = "GGML_VK_DISABLE_COOPMAT";
    pub const DISABLE_COOPMAT2 = "GGML_VK_DISABLE_COOPMAT2";
    pub const DISABLE_INTEGER_DOT_PRODUCT = "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT";
    // Force-enable integer dot product even if the backend would auto-disable it.
    // This is intended for debugging/bringup and may produce incorrect results on some drivers.
    pub const FORCE_INTEGER_DOT_PRODUCT = "GGML_VK_FORCE_INTEGER_DOT_PRODUCT";

    // Runtime self-test (correctness probes). When enabled, the backend runs a tiny
    // GPU computation during init and checks the result against a CPU reference.
    // Intended for debugging/bringup and auto-detecting driver miscompilations.
    pub const FEATURE_SELF_TEST = "GGML_VK_FEATURE_SELF_TEST";
    // If set, backend init fails when a self-test fails (instead of warning).
    pub const FEATURE_SELF_TEST_STRICT = "GGML_VK_FEATURE_SELF_TEST_STRICT";
    pub const DISABLE_BFLOAT16 = "GGML_VK_DISABLE_BFLOAT16";
    pub const DISABLE_ASYNC = "GGML_VK_DISABLE_ASYNC";
    pub const DISABLE_MMVQ = "GGML_VK_DISABLE_MMVQ";
    pub const DISABLE_FUSION = "GGML_VK_DISABLE_FUSION";
    pub const DISABLE_MULTI_ADD = "GGML_VK_DISABLE_MULTI_ADD";

    // Memory configuration
    pub const PREFER_HOST_MEMORY = "GGML_VK_PREFER_HOST_MEMORY";
    pub const DISABLE_HOST_VISIBLE_VIDMEM = "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM";
    pub const ALLOW_SYSMEM_FALLBACK = "GGML_VK_ALLOW_SYSMEM_FALLBACK";
    pub const ENABLE_MEMORY_PRIORITY = "GGML_VK_ENABLE_MEMORY_PRIORITY";

    // Size overrides
    pub const FORCE_MAX_ALLOCATION_SIZE = "GGML_VK_FORCE_MAX_ALLOCATION_SIZE";
    pub const FORCE_MAX_BUFFER_SIZE = "GGML_VK_FORCE_MAX_BUFFER_SIZE";
    pub const SUBALLOCATION_BLOCK_SIZE = "GGML_VK_SUBALLOCATION_BLOCK_SIZE";

    // Optimization toggles
    pub const FORCE_MMVQ = "GGML_VK_FORCE_MMVQ";
    pub const DISABLE_GRAPH_OPTIMIZE = "GGML_VK_DISABLE_GRAPH_OPTIMIZE";

    // Debug
    pub const DEBUG_MARKERS = "GGML_VK_DEBUG_MARKERS";
    // If set, require selecting a compute queue family that does NOT support graphics.
    // This is mainly useful for profiling tools that label graphics-capable queues as "graphics"
    // even when submitting only compute workloads.
    //
    // Note: many Vulkan drivers expose only a single graphics+compute queue family; on those
    // systems this will prevent backend initialization.
    pub const REQUIRE_COMPUTE_ONLY_QUEUE = "GGML_VK_REQUIRE_COMPUTE_ONLY_QUEUE";

    // Performance tuning
    // When set, large host-side staging memcpys/memsets may be executed in parallel.
    pub const PARALLEL_STAGING_MEMCPY = "GGML_VK_PARALLEL_STAGING_MEMCPY";
    pub const PARALLEL_STAGING_MEMSET = "GGML_VK_PARALLEL_STAGING_MEMSET";
    pub const PARALLEL_STAGING_MIN_BYTES = "GGML_VK_PARALLEL_STAGING_MIN_BYTES";
    pub const PARALLEL_STAGING_MAX_THREADS = "GGML_VK_PARALLEL_STAGING_MAX_THREADS";

    // Autotuning
    // Enables runtime microbenchmarks (GPU timestamps) to refine some heuristics.
    // This is intentionally distinct from device selection (GGML_VK_VISIBLE_DEVICES).
    pub const AUTOTUNE = "GGML_VK_AUTOTUNE";
    // Iterations per benchmark point (average ns is computed).
    pub const AUTOTUNE_ITERS = "GGML_VK_AUTOTUNE_ITERS";

    // Multi-GPU layer auto-placement policy (when GGML_VK_LAYER_SPLIT is not set).
    // Values: "bench", "visible", "vram".
    // - bench: run a small per-device benchmark and sort fastest-first.
    // - visible: follow GGML_VK_VISIBLE_DEVICES order.
    // - vram: prefer largest VRAM first.
    // Default: if GGML_VK_VISIBLE_DEVICES is set -> "visible", else -> "bench".
    pub const LAYER_AUTO_ORDER = "GGML_VK_LAYER_AUTO_ORDER";

    // Multi-GPU automatic layer split (llama.cpp-like behavior).
    // When enabled and multiple devices are visible, repeating layers are split into
    // contiguous ranges across devices proportional to free VRAM.
    //
    // Default: enabled.
    // Set to 0/false/off to keep allocating all layers on the preferred device
    // unless it runs out of memory.
    pub const LAYER_AUTO_SPLIT = "GGML_VK_LAYER_AUTO_SPLIT";

    // Per-device reserve (in MiB) subtracted from "free VRAM" when computing auto-split.
    // This helps avoid OOM when KV cache + intermediates also need memory.
    // Default: 1024 MiB.
    pub const LAYER_AUTO_SPLIT_RESERVE_MIB = "GGML_VK_LAYER_AUTO_SPLIT_RESERVE_MIB";

    // Auto-split policy (when GGML_VK_LAYER_SPLIT is not set).
    // Values:
    // - "vram": split proportional to free device-local bytes (default when LAYER_AUTO_ORDER != bench)
    // - "bench": split proportional to free bytes weighted by per-device benchmark score (default when LAYER_AUTO_ORDER = bench)
    pub const LAYER_AUTO_SPLIT_POLICY = "GGML_VK_LAYER_AUTO_SPLIT_POLICY";
};

/// Check if an environment variable is set (any non-null value = true).
/// Ported from vendor pattern: getenv("VAR") != nullptr
pub inline fn getBool(name: []const u8) bool {
    return std.posix.getenv(name) != null;
}

/// Get a boolean environment variable value with a default.
///
/// Parsing rules (case-insensitive):
/// - "0", "false", "no", "off" => false
/// - "1", "true", "yes", "on" => true
/// - any other non-empty value => true
/// - unset => `default`
pub fn getBoolValue(name: []const u8, default: bool) bool {
    const val = std.posix.getenv(name) orelse return default;
    const trimmed = std.mem.trim(u8, val, " \t\n\r");
    if (trimmed.len == 0) return default;

    if (std.ascii.eqlIgnoreCase(trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no") or
        std.ascii.eqlIgnoreCase(trimmed, "off"))
    {
        return false;
    }

    if (std.ascii.eqlIgnoreCase(trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on"))
    {
        return true;
    }

    // Presence-based fallback: any other value enables.
    return true;
}

/// Check whether an environment variable is present (set to any value).
/// Useful for distinguishing "unset" from "set to default-ish value".
pub inline fn isSet(name: []const u8) bool {
    return std.posix.getenv(name) != null;
}

/// Get an environment variable as u64, returning default if not set or invalid.
/// Ported from vendor pattern: std::stoull(getenv("VAR"))
pub fn getU64(name: []const u8, default: u64) u64 {
    const val = std.posix.getenv(name) orelse return default;
    return std.fmt.parseInt(u64, val, 10) catch default;
}

/// Get an environment variable as i64, returning default if not set or invalid.
pub fn getI64(name: []const u8, default: i64) i64 {
    const val = std.posix.getenv(name) orelse return default;
    return std.fmt.parseInt(i64, val, 10) catch default;
}

/// Get an environment variable as usize, returning default if not set or invalid.
pub fn getUsizeValue(name: []const u8, default: usize) usize {
    const val = std.posix.getenv(name) orelse return default;
    return std.fmt.parseInt(usize, val, 10) catch default;
}

/// Get an environment variable as a string slice.
/// Returns null if not set. The returned slice is valid for the program lifetime.
pub fn getString(name: []const u8) ?[]const u8 {
    return std.posix.getenv(name);
}

// Layer splitting (multi-GPU)
// Format: comma-separated per-device layer counts or weights.
// Example: "12,8" or "1,2".
pub const LAYER_SPLIT = "GGML_VK_LAYER_SPLIT";

/// Get an environment variable with allocation (for parsing comma-separated lists, etc.)
/// Caller owns returned memory.
pub fn getStringAlloc(allocator: std.mem.Allocator, name: []const u8) ?[]const u8 {
    const val = std.posix.getenv(name) orelse return null;
    return allocator.dupe(u8, val) catch null;
}

/// Parse a comma-separated list of indices from an environment variable.
/// Returns empty slice if not set.
pub fn getIndices(allocator: std.mem.Allocator, name: []const u8) !std.ArrayList(usize) {
    var result = std.ArrayList(usize){};
    errdefer result.deinit(allocator);

    const val = std.posix.getenv(name) orelse return result;

    var it = std.mem.splitScalar(u8, val, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len == 0) continue;

        const idx = std.fmt.parseInt(usize, trimmed, 10) catch continue;
        try result.append(allocator, idx);
    }

    return result;
}

// ============================================================================
// Tests
// ============================================================================

test "getBool returns false for unset var" {
    // This test assumes GGML_VK_TEST_UNSET_VAR is not set
    try std.testing.expect(!getBool("GGML_VK_TEST_UNSET_VAR_12345"));
}

test "isSet returns false for unset var" {
    try std.testing.expect(!isSet("GGML_VK_TEST_UNSET_VAR_12345"));
}

test "getU64 returns default for unset var" {
    const result = getU64("GGML_VK_TEST_UNSET_VAR_12345", 42);
    try std.testing.expectEqual(@as(u64, 42), result);
}

test "getIndices returns empty for unset var" {
    const allocator = std.testing.allocator;
    var indices = try getIndices(allocator, "GGML_VK_TEST_UNSET_VAR_12345");
    defer indices.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), indices.items.len);
}
