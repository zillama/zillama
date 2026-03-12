// Vulkan Backend Integration Test
// Tests end-to-end backend initialization and basic operations

const std = @import("std");
const backend = @import("../../backend.zig");
const instance = @import("../../device/instance.zig");
const device_mod = @import("../../device/device.zig");
const buffer_type = @import("../../memory/buffer_type.zig");

test "backend: device enumeration" {
    const allocator = std.testing.allocator;

    // Initialize instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    // Get device count
    const dev_count = backend.getDeviceCount();
    std.debug.print("\nVulkan devices found: {}\n", .{dev_count});

    try std.testing.expect(dev_count > 0);

    // Get description of first device
    var desc_buf: [256]u8 = undefined;
    const desc_len = backend.getDeviceDescription(0, &desc_buf);
    const desc = desc_buf[0..desc_len];
    std.debug.print("Device 0: {s}\n", .{desc});

    try std.testing.expect(desc_len > 0);
}

test "backend: device type detection" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    const dev_type = backend.getDeviceType(0);
    std.debug.print("Device 0 type: {s}\n", .{@tagName(dev_type)});

    // Should be either GPU or IGPU
    try std.testing.expect(dev_type == .gpu or dev_type == .igpu);
}

test "backend: memory query" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    var free: usize = 0;
    var total: usize = 0;
    backend.getDeviceMemory(0, &free, &total);

    std.debug.print("Device 0 memory: {} MB free / {} MB total\n", .{
        free / (1024 * 1024),
        total / (1024 * 1024),
    });

    try std.testing.expect(total > 0);
    try std.testing.expect(free <= total);
}

test "backend: operation support queries" {
    const dev_idx: usize = 0;

    // Basic ops should be supported
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .add));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .mul));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .rms_norm));
    try std.testing.expect(backend.deviceSupportsOp(dev_idx, .mul_mat));

    // Some ops should NOT be supported
    try std.testing.expect(!backend.deviceSupportsOp(dev_idx, .out_prod));
    try std.testing.expect(!backend.deviceSupportsOp(dev_idx, .flash_attn_back));

    std.debug.print("✓ Operation support queries validated\n", .{});
}

test "backend: initialization and cleanup" {
    const allocator = std.testing.allocator;

    // Initialize instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) {
        instance.instanceDeinit();
        return error.SkipZigTest;
    }

    // Initialize device 0
    const dev = try device_mod.getDevice(0);
    try std.testing.expect(dev != null);

    std.debug.print("✓ Device 0 initialized successfully\n", .{});

    // Cleanup
    instance.instanceDeinit();

    std.debug.print("✓ Backend cleanup successful\n", .{});
}

test "backend: buffer type query" {
    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    // Get buffer type for device 0
    const buf_type = buffer_type.getBufferType(0);
    try std.testing.expect(buf_type != null);

    std.debug.print("✓ Buffer type query successful\n", .{});
}

test "backend: registry initialization" {
    const allocator = std.testing.allocator;

    // Get global registry
    const registry = try backend.getRegistry(allocator);
    try std.testing.expect(registry.initialized);
    try std.testing.expect(registry.devices.items.len > 0);

    std.debug.print("Registry has {} devices\n", .{registry.devices.items.len});

    for (registry.devices.items, 0..) |dev_ctx, i| {
        std.debug.print("  Device {}: {s} ({s})\n", .{
            i,
            dev_ctx.getName(),
            if (dev_ctx.is_integrated_gpu) "integrated" else "discrete",
        });
    }

    // Cleanup registry
    backend.deinitRegistry();

    std.debug.print("✓ Registry test passed\n", .{});
}

test "backend: end-to-end smoke test" {
    const allocator = std.testing.allocator;

    // 1. Initialize instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    // 2. Enumerate devices
    const dev_count = backend.getDeviceCount();
    if (dev_count == 0) return error.SkipZigTest;

    std.debug.print("\n=== Vulkan Backend Smoke Test ===\n", .{});
    std.debug.print("Devices: {}\n", .{dev_count});

    // 3. Initialize first device
    const dev = try device_mod.getDevice(0);
    try std.testing.expect(dev != null);

    // 4. Query device properties
    var desc_buf: [256]u8 = undefined;
    const desc_len = backend.getDeviceDescription(0, &desc_buf);
    std.debug.print("Device: {s}\n", .{desc_buf[0..desc_len]});

    var free: usize = 0;
    var total: usize = 0;
    backend.getDeviceMemory(0, &free, &total);
    std.debug.print("Memory: {} MB / {} MB\n", .{
        free / (1024 * 1024),
        total / (1024 * 1024),
    });

    // 5. Check operation support
    const supported_ops = [_]backend.GgmlOp{ .add, .mul, .rms_norm, .mul_mat };
    for (supported_ops) |op| {
        const supported = backend.deviceSupportsOp(0, op);
        std.debug.print("  {s}: {s}\n", .{
            @tagName(op),
            if (supported) "✓" else "✗",
        });
        try std.testing.expect(supported);
    }

    std.debug.print("=== Smoke Test PASSED ===\n\n", .{});
}
