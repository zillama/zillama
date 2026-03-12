//! Vendored Shader Registry - Runtime loading of pre-compiled SPIR-V
//!
//! This module provides access to 2151 pre-compiled vendor shaders.
//! Instead of embedding all shaders at compile time (50MB+ binary bloat),
//! we load them at runtime from the vendored/ directory.
//!
//! Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/

const std = @import("std");
const spirv_validate = @import("../spirv_validate.zig");

var global_mutex: std.Thread.Mutex = .{};
var global_registry: ?VendoredShaderRegistry = null;
var global_shader_dir: ?[]const u8 = null;

/// Shader source types
pub const ShaderSource = enum {
    compiled, // Compiled at build time from .comp source
    vendored, // Pre-compiled SPIR-V from vendor build
};

/// Shader data with SPIR-V bytecode and metadata
pub const ShaderData = struct {
    name: []const u8,
    data: []const u8,
    source: ShaderSource,
    entrypoint: []const u8 = "main",

    /// Validate SPIR-V blob is structurally sound.
    pub fn isValidSpirV(self: *const ShaderData) bool {
        spirv_validate.validateSpirVBytes(self.data) catch return false;
        return true;
    }

    /// Get SPIR-V data as u32 slice for Vulkan API
    pub fn asU32Slice(self: *const ShaderData) []const u32 {
        const ptr: [*]const u32 = @ptrCast(@alignCast(self.data.ptr));
        return ptr[0 .. self.data.len / 4];
    }
};

// =============================================================================
// Compile-Time Embedded Shaders (our custom shaders)
// =============================================================================

const shader_config = @import("shader_config_minimal.zig");

const compiled_shaders = blk: {
    @setEvalBranchQuota(10000);
    var shader_list: []const ShaderData = &.{};

    for (shader_config.shader_catalog) |config| {
        const spv_data = @embedFile(std.fmt.comptimePrint("generated/{s}.spv", .{config.name}));

        shader_list = shader_list ++ &[_]ShaderData{.{
            .name = config.name,
            .data = spv_data,
            .source = .compiled,
        }};
    }

    break :blk shader_list;
};

// =============================================================================
// Runtime Vendored Shader Loading
// =============================================================================

/// Shader registry for vendored pre-compiled SPIR-V
/// This is populated at runtime by loading from vendored/ directory
pub const VendoredShaderRegistry = struct {
    allocator: std.mem.Allocator,
    shaders: std.StringHashMap([]const u8), // name -> SPIR-V bytes

    pub fn init(allocator: std.mem.Allocator) VendoredShaderRegistry {
        return .{
            .allocator = allocator,
            .shaders = std.StringHashMap([]const u8).init(allocator),
        };
    }

    pub fn deinit(self: *VendoredShaderRegistry) void {
        var it = self.shaders.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*); // Free shader name
            self.allocator.free(entry.value_ptr.*); // Free SPIR-V data
        }
        self.shaders.deinit();
    }

    /// Load all vendored shaders from directory
    pub fn loadVendoredShaders(self: *VendoredShaderRegistry, shader_dir: []const u8) !void {
        var dir = if (std.fs.path.isAbsolute(shader_dir))
            try std.fs.openDirAbsolute(shader_dir, .{ .iterate = true })
        else
            try std.fs.cwd().openDir(shader_dir, .{ .iterate = true });
        defer dir.close();

        var walker = try dir.walk(self.allocator);
        defer walker.deinit();

        while (try walker.next()) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.basename, ".spv")) continue;

            const data = try dir.readFileAlloc(entry.path, self.allocator, @enumFromInt(1024 * 1024)); // Max 1MB per shader
            errdefer self.allocator.free(data);

            const name = entry.basename[0 .. entry.basename.len - ".spv".len];
            const name_owned = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(name_owned);

            try self.shaders.put(name_owned, data);
        }
    }

    /// Get vendored shader by name
    pub fn getShader(self: *const VendoredShaderRegistry, name: []const u8) ?[]const u8 {
        return self.shaders.get(name);
    }

    pub fn shaderCount(self: *const VendoredShaderRegistry) usize {
        return self.shaders.count();
    }

    pub const ValidationSummary = struct {
        total: usize,
        valid: usize,
        invalid: usize,
    };

    /// Validate every loaded shader blob.
    ///
    /// This is meant for debugging/triage; it is O(n) over all loaded shaders.
    pub fn validateAll(self: *const VendoredShaderRegistry) ValidationSummary {
        var summary: ValidationSummary = .{ .total = 0, .valid = 0, .invalid = 0 };
        var it = self.shaders.iterator();
        while (it.next()) |entry| {
            summary.total += 1;
            const data = entry.value_ptr.*;
            spirv_validate.validateSpirVBytes(data) catch {
                summary.invalid += 1;
                continue;
            };
            summary.valid += 1;
        }
        return summary;
    }
};

/// Load the vendored shader registry once per-process and reuse it for every Vulkan device.
///
/// This avoids reading ~2k `.spv` files from disk per device, which can dramatically
/// improve "time to first token" when multi-GPU is enabled.
pub fn getOrLoadGlobalVendoredShaders(
    allocator: std.mem.Allocator,
    shader_dir: []const u8,
) !*const VendoredShaderRegistry {
    global_mutex.lock();
    defer global_mutex.unlock();

    if (global_registry) |*reg| {
        if (global_shader_dir) |dir| {
            if (!std.mem.eql(u8, dir, shader_dir)) return error.ShaderDirMismatch;
        }
        return reg;
    }

    var reg = VendoredShaderRegistry.init(allocator);
    errdefer reg.deinit();

    const log_times = std.posix.getenv("ZILLAMA_VK_LOG_LOAD_TIMES") != null;
    var timer = if (log_times) (std.time.Timer.start() catch null) else null;

    try reg.loadVendoredShaders(shader_dir);

    if (std.posix.getenv("ZILLAMA_VK_VALIDATE_SHADERS") != null) {
        const summary = reg.validateAll();
        if (summary.invalid != 0) {
            std.log.err(
                "ggml_vulkan: Vendored shader validation failed: invalid={}/{}",
                .{ summary.invalid, summary.total },
            );
            return error.InvalidSpirV;
        }
        std.log.info(
            "ggml_vulkan: Vendored shader validation OK: {}/{}",
            .{ summary.valid, summary.total },
        );
    }

    if (timer) |*t| {
        const ns = t.read();
        const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        std.log.info(
            "ggml_vulkan: Loaded {} vendored shaders (global cache) in {d:.2} ms",
            .{ reg.shaderCount(), ms },
        );
    } else {
        std.log.info("ggml_vulkan: Loaded {} vendored shaders (global cache)", .{reg.shaderCount()});
    }

    global_shader_dir = shader_dir;
    global_registry = reg;
    return &global_registry.?;
}

pub fn deinitGlobalVendoredShaders() void {
    global_mutex.lock();
    defer global_mutex.unlock();
    if (global_registry) |*reg| {
        reg.deinit();
        global_registry = null;
        global_shader_dir = null;
    }
}

// =============================================================================
// Unified Shader Lookup (compiled + vendored)
// =============================================================================

/// Get shader by name (checks compiled first, then vendored)
pub fn getShader(
    vendored_registry: ?*const VendoredShaderRegistry,
    name: []const u8,
) ?ShaderData {
    // Check compiled shaders first
    for (compiled_shaders) |*s| {
        if (std.mem.eql(u8, s.name, name)) {
            if (s.isValidSpirV()) {
                return s.*;
            }
        }
    }

    // Check vendored shaders
    if (vendored_registry) |registry| {
        if (registry.getShader(name)) |data| {
            return ShaderData{
                .name = name,
                .data = data,
                .source = .vendored,
            };
        }
    }

    return null;
}

/// Count of valid (compiled) shaders
pub fn compiledShaderCount() usize {
    var count: usize = 0;
    for (compiled_shaders) |*s| {
        if (s.isValidSpirV()) {
            count += 1;
        }
    }
    return count;
}

// =============================================================================
// Tests
// =============================================================================

test "ShaderData validation" {
    const empty_shader = ShaderData{
        .name = "test",
        .data = &[_]u8{},
        .source = .compiled,
    };
    try std.testing.expect(!empty_shader.isValidSpirV());

    // Minimal structurally-valid SPIR-V (header + single OpNop).
    // Words:
    //   magic=0x07230203, version=0x00010000, generator=0, bound=1, schema=0, OpNop
    const valid_spv: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x01, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop (word_count=1, opcode=0)
    };
    const valid_shader = ShaderData{
        .name = "test",
        .data = &valid_spv,
        .source = .compiled,
    };
    try std.testing.expect(valid_shader.isValidSpirV());
}

test "compiled shader catalog loaded" {
    // Verify we have shaders from catalog
    try std.testing.expect(compiled_shaders.len > 0);
    std.debug.print("\nLoaded {} compiled shaders\n", .{compiled_shaders.len});
}

test "vendored shader registry" {
    // Lightweight packaging sanity check: ensure the repo vendored directory contains at
    // least one `.spv` file with a valid SPIR-V magic number.
    const vendored_dir = "src/ggml/backends/vulkan/pipeline/shaders/vendored";

    var dir = std.fs.cwd().openDir(vendored_dir, .{ .iterate = true }) catch return error.SkipZigTest;
    defer dir.close();

    var walker = try dir.walk(std.testing.allocator);
    defer walker.deinit();

    while (try walker.next()) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.basename, ".spv")) continue;

        var file = try dir.openFile(entry.path, .{});
        defer file.close();

        var header: [4]u8 = undefined;
        var filled: usize = 0;
        while (filled < header.len) {
            const n = try file.read(header[filled..]);
            if (n == 0) break;
            filled += n;
        }
        try std.testing.expectEqual(@as(usize, 4), filled);
        try std.testing.expectEqual(@as(u32, 0x07230203), std.mem.readInt(u32, &header, .little));
        return;
    }

    return error.SkipZigTest;
}

test "vendored shader directory validates (opt-in)" {
    // This can take a bit (loads and scans all vendored SPIR-V blobs), so keep it
    // opt-in for CI and normal `zig build test` runs.
    if (std.posix.getenv("ZILLAMA_TEST_VALIDATE_ALL_SHADERS") == null) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const vendored_dir = "src/ggml/backends/vulkan/pipeline/shaders/vendored";

    var registry = VendoredShaderRegistry.init(allocator);
    defer registry.deinit();

    try registry.loadVendoredShaders(vendored_dir);
    const summary = registry.validateAll();
    try std.testing.expectEqual(summary.total, summary.valid);
    try std.testing.expectEqual(@as(usize, 0), summary.invalid);
}
