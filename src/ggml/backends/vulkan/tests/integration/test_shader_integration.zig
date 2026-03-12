//! Integration test for vendored shader loading in VkDevice
//!
//! Run with: zig build test
//!
//! This test verifies that:
//! 1. VkDevice can be initialized with shader registry
//! 2. Vendored shaders can be loaded from directory
//! 3. Shaders can be retrieved by name
//! 4. SPIR-V validation works

const std = @import("std");

// Note: These tests are meant to be run via build.zig, not standalone
// They test the integration between device.zig and the shader system

test "shader registry basic functionality" {
    const shaders = @import("../../pipeline/shaders/embedded_vendored.zig");
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal structurally-valid SPIR-V (header + OpNop). Use different bounds
    // so the blobs are distinct while still valid.
    const spv_a: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x01, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop
    };
    const spv_b: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x02, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop
    };

    try tmp.dir.writeFile(.{ .sub_path = "a.spv", .data = &spv_a });
    try tmp.dir.writeFile(.{ .sub_path = "b.spv", .data = &spv_b });

    const abs_dir = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(abs_dir);

    var registry = shaders.VendoredShaderRegistry.init(allocator);
    defer registry.deinit();

    try registry.loadVendoredShaders(abs_dir);
    try std.testing.expectEqual(@as(usize, 2), registry.shaderCount());

    const got_a = registry.getShader("a") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u8, &spv_a, got_a);

    const shader_a = shaders.getShader(&registry, "a") orelse return error.TestUnexpectedResult;
    try std.testing.expect(shader_a.isValidSpirV());
}

test "shader data structure validation" {
    const shaders = @import("../../pipeline/shaders/embedded_vendored.zig");

    // Minimal structurally-valid SPIR-V.
    const valid_magic: [24]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // magic
        0x00, 0x00, 0x01, 0x00, // version
        0x00, 0x00, 0x00, 0x00, // generator
        0x01, 0x00, 0x00, 0x00, // bound
        0x00, 0x00, 0x00, 0x00, // schema
        0x00, 0x00, 0x01, 0x00, // OpNop
    };
    const valid_shader = shaders.ShaderData{
        .name = "test",
        .data = &valid_magic,
        .source = .compiled,
    };
    try std.testing.expect(valid_shader.isValidSpirV());

    // Test invalid SPIR-V
    const invalid_shader = shaders.ShaderData{
        .name = "test",
        .data = &[_]u8{},
        .source = .compiled,
    };
    try std.testing.expect(!invalid_shader.isValidSpirV());

    std.debug.print("✓ ShaderData SPIR-V validation works correctly\n", .{});
}

test "shader data u32 slice conversion" {
    const shaders = @import("../../pipeline/shaders/embedded_vendored.zig");

    // SPIR-V must be 4-byte aligned
    const spv_data: [16]u8 align(4) = .{
        0x03, 0x02, 0x23, 0x07, // Magic number
        0x00, 0x00, 0x01, 0x00, // Version
        0x00, 0x00, 0x00, 0x00, // Generator
        0x00, 0x00, 0x00, 0x00, // Bound
    };

    const shader = shaders.ShaderData{
        .name = "test",
        .data = &spv_data,
        .source = .compiled,
    };

    const u32_slice = shader.asU32Slice();

    // Verify conversion
    try std.testing.expect(u32_slice.len == spv_data.len / 4);
    try std.testing.expectEqual(@as(u32, 0x07230203), u32_slice[0]);

    std.debug.print("✓ u32 slice conversion works for Vulkan API\n", .{});
}
