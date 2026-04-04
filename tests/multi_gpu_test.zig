// Multi-GPU Vulkan Backend Testing
// Tests backend initialization and device enumeration for multi-GPU configurations
//
// Test execution modes:
// 1. Device enumeration (list all Vulkan devices)
// 2. Single device initialization (any available GPU)
// 3. Multi-device support verification
//
// Environment variables:
//   GGML_VK_VISIBLE_DEVICES=0     # First GPU only
//   GGML_VK_VISIBLE_DEVICES=1     # Second GPU only
//   GGML_VK_VISIBLE_DEVICES=0,1   # Multiple GPUs
//
// This tests the backend infrastructure - compute tests are in fusion_test.zig

const std = @import("std");
const testing = std.testing;
const ggml = @import("ggml");

// Import Vulkan backend modules
const vulkan = ggml.backends.vulkan;
const backend = vulkan.backend;
const device_mod = vulkan.device;
const instance_mod = vulkan.instance;
const vk = vulkan.vk.vk;

fn testVerbose() bool {
    return std.posix.getenv("ZILLAMA_TEST_VERBOSE") != null;
}

// Test configuration
const TEST_TIMEOUT_MS: u64 = 5000; // 5 seconds per test

// ============================================================================
// Device Enumeration Tests
// ============================================================================
// Device Enumeration Tests
// ============================================================================

test "multi_gpu: device_enumeration" {
    const allocator = testing.allocator;
    const verbose = testVerbose();

    // Initialize instance
    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Failed to initialize Vulkan instance: {any}\n", .{err});
        std.debug.print("    Make sure Vulkan drivers are installed\n\n", .{});
        return error.SkipZigTest;
    };
    defer instance_mod.instanceDeinit();

    // Get device count
    const device_count = instance_mod.getDeviceCount();

    // Keep this test's output minimal but useful for comparisons.
    std.debug.print("Vulkan devices visible: {}\n", .{device_count});

    if (device_count == 0) {
        if (verbose) std.debug.print("No Vulkan devices found\n", .{});
        return error.SkipZigTest;
    }

    // Enumerate each device
    for (0..device_count) |i| {
        if (device_mod.getDevice(i)) |dev| {
            const props = dev.properties;
            const device_name = std.mem.sliceTo(&props.device_name, 0);
            var tag_buf: [128]u8 = undefined;
            const id_tag = dev.formatIdentityTag(&tag_buf);
            const device_type = switch (props.device_type) {
                .integrated_gpu => "Integrated GPU",
                .discrete_gpu => "Discrete GPU",
                .virtual_gpu => "Virtual GPU",
                .cpu => "CPU",
                else => "Other",
            };

            // Map the visible index (post GGML_VK_VISIBLE_DEVICES filtering) back to the
            // underlying physical-device index for stable comparison/debugging.
            var phys_idx: ?usize = null;
            if (instance_mod.getInstance()) |inst| {
                if (i < inst.device_indices.items.len) {
                    phys_idx = inst.device_indices.items[i];
                }
            }

            const api_ver: u32 = @bitCast(props.api_version);
            const api_major: u32 = (api_ver >> 22) & 0x7F;
            const api_minor: u32 = (api_ver >> 12) & 0x3FF;
            const api_patch: u32 = api_ver & 0xFFF;

            if (phys_idx) |p| {
                std.debug.print(
                    "Device {} (phys={}): {s} ({s}) | Vulkan {}.{}.{} | {s}\n",
                    .{ i, p, device_name, device_type, api_major, api_minor, api_patch, id_tag },
                );
            } else {
                std.debug.print(
                    "Device {}: {s} ({s}) | Vulkan {}.{}.{} | {s}\n",
                    .{ i, device_name, device_type, api_major, api_minor, api_patch, id_tag },
                );
            }
            if (verbose) {
                std.debug.print("  Driver Version: {}\n", .{props.driver_version});
            }
        }
    }

    std.debug.print("\n", .{});

    try testing.expect(device_count > 0);
}

test "multi_gpu: device_memory_query" {
    const verbose = testVerbose();
    if (verbose) {
        std.debug.print("\nDevice Memory Information\n", .{});
        std.debug.print("════════════════════════\n\n", .{});
    }

    const allocator = testing.allocator;

    // Initialize instance
    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Vulkan not available: {any}\n\n", .{err});
        return error.SkipZigTest;
    };
    defer instance_mod.instanceDeinit();

    const device_count = instance_mod.getDeviceCount();
    if (device_count == 0) {
        return error.SkipZigTest;
    }

    // Query memory for each device
    for (0..device_count) |i| {
        var free: u64 = 0;
        var total: u64 = 0;
        backend.getDeviceMemory(i, &free, &total);

        if (device_mod.getDevice(i)) |dev| {
            const device_name = std.mem.sliceTo(&dev.properties.device_name, 0);
            if (verbose) {
                std.debug.print("Device {}: {s}\n", .{ i, device_name });
                std.debug.print("  Total Memory:  {} MB\n", .{total / 1024 / 1024});
                std.debug.print("  Free Memory:   {} MB\n", .{free / 1024 / 1024});
                std.debug.print("  Used:          {} MB\n\n", .{(total - free) / 1024 / 1024});
            }
        }
    }
}

// ============================================================================
// Backend Initialization Tests
// ============================================================================

test "multi_gpu: backend_init_first_device" {
    const verbose = testVerbose();
    if (!verbose) {
        // Still validate initialization, just without banners.
    }

    const allocator = testing.allocator;

    // Initialize instance
    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Vulkan not available: {any}\n\n", .{err});
        return error.SkipZigTest;
    };
    defer vulkan.buffer_context.deinitGlobalContext(allocator);
    defer instance_mod.instanceDeinit();

    const device_count = instance_mod.getDeviceCount();
    if (device_count == 0) {
        std.debug.print("❌ No devices available\n\n", .{});
        return error.SkipZigTest;
    }

    if (verbose) std.debug.print("Initializing backend for device 0...\n", .{});

    // Initialize backend for first device
    const ctx = backend.backendVkInit(allocator, 0) catch |err| {
        std.debug.print("❌ Backend init failed: {any}\n\n", .{err});
        return err;
    };
    defer backend.backendVkFree(allocator, ctx);

    if (verbose) {
        std.debug.print("Backend initialized: {s} (idx={})\n", .{ ctx.getName(), ctx.device_idx });
    }

    if (ctx.device) |dev| {
        const device_name = std.mem.sliceTo(&dev.properties.device_name, 0);
        if (verbose) std.debug.print("Device name: {s}\n\n", .{device_name});
    }

    try testing.expect(ctx.device != null);
    try testing.expect(ctx.device_idx == 0);
}

test "multi_gpu: backend_init_all_devices" {
    const verbose = testVerbose();
    if (verbose) {
        std.debug.print("\nMulti-Device Backend Initialization\n", .{});
        std.debug.print("══════════════════════════════════\n\n", .{});
    }

    const allocator = testing.allocator;

    // Initialize instance
    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Vulkan not available: {any}\n\n", .{err});
        return error.SkipZigTest;
    };
    defer vulkan.buffer_context.deinitGlobalContext(allocator);
    defer instance_mod.instanceDeinit();

    const device_count = instance_mod.getDeviceCount();
    if (device_count == 0) {
        return error.SkipZigTest;
    }

    // Skip this test if we have less than 2 GPUs
    if (device_count < 2) {
        if (verbose) std.debug.print("Skipping: requires 2+ GPUs, found {}\n\n", .{device_count});
        return error.SkipZigTest;
    }

    if (verbose) std.debug.print("Testing backend initialization for {} device(s)\n\n", .{device_count});

    // Try initializing backend for each device
    var initialized_count: usize = 0;
    for (0..device_count) |i| {
        if (verbose) std.debug.print("Device {}: ", .{i});

        const ctx = backend.backendVkInit(allocator, i) catch |err| {
            if (verbose) std.debug.print("Failed ({s})\n", .{@errorName(err)});
            continue;
        };
        defer backend.backendVkFree(allocator, ctx);

        if (verbose) {
            const dev_name: []const u8 = if (ctx.device) |dev| std.mem.sliceTo(&dev.properties.device_name, 0) else "<unknown>";
            std.debug.print("OK {s} ({s})\n", .{ ctx.getName(), dev_name });
        }
        initialized_count += 1;
    }

    if (verbose) std.debug.print("\nInitialized {}/{} device(s)\n\n", .{ initialized_count, device_count });

    try testing.expect(initialized_count > 0);
}

test "multi_gpu: backend_device_type_classification" {
    const verbose = testVerbose();
    if (verbose) {
        std.debug.print("\nDevice Type Classification\n", .{});
        std.debug.print("══════════════════════════\n\n", .{});
    }

    const allocator = testing.allocator;

    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Vulkan not available: {any}\n\n", .{err});
        return error.SkipZigTest;
    };
    defer instance_mod.instanceDeinit();

    const device_count = instance_mod.getDeviceCount();
    if (device_count == 0) {
        return error.SkipZigTest;
    }

    for (0..device_count) |i| {
        const dev_type = backend.getDeviceType(i);
        if (device_mod.getDevice(i)) |dev| {
            const device_name = std.mem.sliceTo(&dev.properties.device_name, 0);
            const type_str = switch (dev_type) {
                .cpu => "CPU",
                .gpu => "Discrete GPU",
                .igpu => "Integrated GPU",
                .accel => "Accelerator",
            };
            if (verbose) std.debug.print("Device {}: {s} → {s}\n", .{ i, device_name, type_str });
        }
    }
    if (verbose) std.debug.print("\n", .{});
}

// ============================================================================
// Environment Variable Tests
// ============================================================================

test "multi_gpu: env_var_visible_devices" {
    const verbose = testVerbose();
    if (verbose) {
        std.debug.print("\nGGML_VK_VISIBLE_DEVICES\n", .{});
        std.debug.print("══════════════════════\n\n", .{});
    }

    const allocator = testing.allocator;

    const visible_devices_opt: ?[]u8 = std.process.getEnvVarOwned(allocator, "GGML_VK_VISIBLE_DEVICES") catch |err| switch (err) {
        error.EnvironmentVariableNotFound => null,
        else => return err,
    };
    defer if (visible_devices_opt) |visible_devices| allocator.free(visible_devices);

    if (visible_devices_opt == null) {
        if (verbose) {
            std.debug.print("GGML_VK_VISIBLE_DEVICES not set (all devices visible)\n\n", .{});
        }
        // Valid behavior: variable may be unset.
        try testing.expectEqual(@as(?[]u8, null), visible_devices_opt);
        return;
    }

    const visible_devices = visible_devices_opt.?;

    // Validate format: comma-separated non-empty integer indices.
    var it = std.mem.splitScalar(u8, visible_devices, ',');
    var saw_any = false;
    while (it.next()) |token| {
        const trimmed = std.mem.trim(u8, token, " \t\r\n");
        try testing.expect(trimmed.len > 0);
        _ = try std.fmt.parseInt(usize, trimmed, 10);
        saw_any = true;
    }
    try testing.expect(saw_any);

    if (verbose) {
        std.debug.print("GGML_VK_VISIBLE_DEVICES = {s}\n\n", .{visible_devices});
        std.debug.print("  (filters enumeration; indices remap from 0)\n\n", .{});
    }
}

// ============================================================================
// Multi-GPU Capability Tests
// ============================================================================

test "multi_gpu: detect_multi_gpu_system" {
    const verbose = testVerbose();
    if (verbose) {
        std.debug.print("\nMulti-GPU System Detection\n", .{});
        std.debug.print("════════════════════════\n\n", .{});
    }

    const allocator = testing.allocator;

    instance_mod.instanceInit(allocator) catch |err| {
        std.debug.print("⚠️  Vulkan not available: {any}\n\n", .{err});
        return error.SkipZigTest;
    };
    defer instance_mod.instanceDeinit();

    const device_count = instance_mod.getDeviceCount();

    if (device_count == 0) {
        if (verbose) std.debug.print("No Vulkan devices found\n\n", .{});
        return error.SkipZigTest;
    }

    // Skip this test if we have less than 2 GPUs
    if (device_count < 2) {
        if (verbose) {
            std.debug.print("Single GPU system detected\n", .{});
            if (device_mod.getDevice(0)) |dev| {
                const device_name = std.mem.sliceTo(&dev.properties.device_name, 0);
                std.debug.print("   Device: {s}\n\n", .{device_name});
            }
            std.debug.print("Skipping: requires 2+ GPUs\n\n", .{});
        }
        return error.SkipZigTest;
    }

    // Multi-GPU system - run the actual test
    if (verbose) std.debug.print("Multi-GPU system detected ({} devices)\n\n", .{device_count});

    for (0..device_count) |i| {
        if (device_mod.getDevice(i)) |dev| {
            const device_name = std.mem.sliceTo(&dev.properties.device_name, 0);
            const dev_type = backend.getDeviceType(i);
            const type_str = switch (dev_type) {
                .gpu => "Discrete",
                .igpu => "Integrated",
                .accel => "Accelerator",
                .cpu => "CPU",
            };
            if (verbose) std.debug.print("   Device {}: {s} ({s})\n", .{ i, device_name, type_str });
        }
    }
    if (verbose) std.debug.print("\n", .{});

    try testing.expect(device_count >= 2);
}

test "multi_gpu: summary_and_usage" {
    // Intentionally silent by default to keep CI and E2E lanes readable.
    if (!testVerbose()) return;

    std.debug.print("\nMulti-GPU tests completed.\n", .{});
}
