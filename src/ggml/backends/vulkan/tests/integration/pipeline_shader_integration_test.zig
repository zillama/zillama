// Integration test demonstrating shader lookup and pipeline creation
// Run with: zig test pipeline_shader_integration_test.zig

const std = @import("std");

test "pipeline shader integration mock" {
    // This is a mock test demonstrating the integration flow
    // Real test would require Vulkan instance initialization

    const allocator = std.testing.allocator;

    // Mock shader data (simulating device.getShader() return)
    const mock_shader_data = MockShaderData{
        .name = "mul_mat_q4_k_f16_aligned_l",
        .data = &[_]u8{
            0x03, 0x02, 0x23, 0x07, // SPIR-V magic number
            0x00, 0x00, 0x01, 0x00, // Version 1.0
            // ... rest of SPIR-V bytecode would go here
        },
        .entrypoint = "main",
    };

    // Verify shader data structure
    try std.testing.expectEqualStrings("mul_mat_q4_k_f16_aligned_l", mock_shader_data.name);
    try std.testing.expectEqualStrings("main", mock_shader_data.entrypoint);
    try std.testing.expect(mock_shader_data.data.len >= 4);

    // Verify SPIR-V magic number
    const magic = std.mem.readInt(u32, mock_shader_data.data[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0x07230203), magic);

    std.debug.print("✓ Mock shader data validated\n", .{});
    std.debug.print("  Name: {s}\n", .{mock_shader_data.name});
    std.debug.print("  Entry: {s}\n", .{mock_shader_data.entrypoint});
    std.debug.print("  Size: {} bytes\n", .{mock_shader_data.data.len});

    _ = allocator;
}

const MockShaderData = struct {
    name: []const u8,
    data: []const u8,
    entrypoint: []const u8,
};

test "shader naming convention validation" {
    // Test shader name patterns used in llama.cpp
    const shader_names = [_][]const u8{
        "mul_mat_q4_k_f16_aligned_l",
        "mul_mat_q4_k_f16_aligned_m",
        "mul_mat_q4_k_f16_aligned_s",
        "mul_mat_f32",
        "get_rows_q4_k",
        "add_f32",
        "rope_norm_f32",
        "im2col_f32",
        "pool2d_max_f32",
    };

    for (shader_names) |name| {
        // Validate naming patterns
        try std.testing.expect(name.len > 0);
        try std.testing.expect(name.len < 64); // Reasonable length limit

        // Check for common operation prefixes
        const has_valid_prefix =
            std.mem.startsWith(u8, name, "mul_mat_") or
            std.mem.startsWith(u8, name, "get_rows_") or
            std.mem.startsWith(u8, name, "add_") or
            std.mem.startsWith(u8, name, "rope_") or
            std.mem.startsWith(u8, name, "im2col_") or
            std.mem.startsWith(u8, name, "pool2d_");

        try std.testing.expect(has_valid_prefix);
    }

    std.debug.print("✓ Validated {} shader names\n", .{shader_names.len});
}

test "shader variant extraction" {
    // Test extracting variant (L/M/S) from shader names
    const TestCase = struct {
        name: []const u8,
        expected_variant: ?u8,
    };

    const test_cases = [_]TestCase{
        .{ .name = "mul_mat_q4_k_f16_aligned_l", .expected_variant = 'l' },
        .{ .name = "mul_mat_q4_k_f16_aligned_m", .expected_variant = 'm' },
        .{ .name = "mul_mat_q4_k_f16_aligned_s", .expected_variant = 's' },
        .{ .name = "mul_mat_f32", .expected_variant = null },
        .{ .name = "add_f32", .expected_variant = null },
    };

    for (test_cases) |tc| {
        const variant = extractVariant(tc.name);
        if (tc.expected_variant) |expected| {
            try std.testing.expect(variant != null);
            try std.testing.expectEqual(expected, variant.?);
        } else {
            try std.testing.expect(variant == null);
        }
    }

    std.debug.print("✓ Shader variant extraction validated\n", .{});
}

fn extractVariant(name: []const u8) ?u8 {
    // Check if name ends with _l, _m, or _s
    if (name.len < 2) return null;

    const last_char = name[name.len - 1];
    const second_last = name[name.len - 2];

    if (second_last == '_' and (last_char == 'l' or last_char == 'm' or last_char == 's')) {
        return last_char;
    }

    return null;
}

test "operation to shader name mapping" {
    // Test conceptual mapping from GGML operation to shader name
    const OpShaderMap = struct {
        op: []const u8,
        quant_type: []const u8,
        shader_base: []const u8,
    };

    const mappings = [_]OpShaderMap{
        .{ .op = "mul_mat", .quant_type = "q4_k", .shader_base = "mul_mat_q4_k_f16_aligned" },
        .{ .op = "mul_mat", .quant_type = "f32", .shader_base = "mul_mat_f32" },
        .{ .op = "get_rows", .quant_type = "q4_k", .shader_base = "get_rows_q4_k" },
        .{ .op = "add", .quant_type = "f32", .shader_base = "add_f32" },
    };

    for (mappings) |mapping| {
        // In real code, this would lookup shader from device registry.
        // Here we at least assert basic naming invariants for the mapping table.
        try std.testing.expect(mapping.op.len > 0);
        try std.testing.expect(mapping.quant_type.len > 0);
        try std.testing.expect(mapping.shader_base.len > 0);
        try std.testing.expect(std.mem.startsWith(u8, mapping.shader_base, mapping.op));

        if (std.mem.eql(u8, mapping.quant_type, "f32")) {
            try std.testing.expect(std.mem.endsWith(u8, mapping.shader_base, "_f32"));
        } else {
            try std.testing.expect(std.mem.indexOf(u8, mapping.shader_base, mapping.quant_type) != null);
        }

        std.debug.print("  {s} + {s} -> {s}\n", .{
            mapping.op,
            mapping.quant_type,
            mapping.shader_base,
        });
    }

    std.debug.print("✓ Operation mapping demonstration complete\n", .{});
}
