//! GPU vs CPU Benchmark
//! Measures actual GPU execution time vs CPU execution time for core operations

const std = @import("std");
const ggml = @import("ggml");
const Timer = @import("time_compat").Timer;

const BENCHMARK_ITERATIONS = 100;
const MATRIX_SIZE = 512; // 512x512 matrices
const VECTOR_SIZE = 8192;

const vulkan = ggml.backends.vulkan;

fn printVisibleDevices() void {
    const device_count = vulkan.instance.getDeviceCount();
    std.debug.print("Vulkan devices visible: {}\n", .{device_count});
    for (0..device_count) |i| {
        if (vulkan.device.getDevice(i)) |dev| {
            const name = std.mem.sliceTo(&dev.properties.device_name, 0);
            var tag_buf: [128]u8 = undefined;
            const tag = dev.formatIdentityTag(&tag_buf);
            std.debug.print("  Device {}: {s} ({s})\n", .{ i, name, tag });
        }
    }
    std.debug.print("\n", .{});
}

fn deviceLabel(dev_idx: usize, name_buf: []u8) []const u8 {
    if (vulkan.device.getDevice(dev_idx)) |dev| {
        const name = std.mem.sliceTo(&dev.properties.device_name, 0);
        var tag_buf: [128]u8 = undefined;
        const tag = dev.formatIdentityTag(&tag_buf);
        return std.fmt.bufPrint(name_buf, "device {}: {s} ({s})", .{ dev_idx, name, tag }) catch |err| {
            std.debug.print("warning: deviceLabel truncated for device {}: {}\n", .{ dev_idx, err });
            return "device";
        };
    }
    return std.fmt.bufPrint(name_buf, "device {}", .{dev_idx}) catch |err| {
        std.debug.print("warning: deviceLabel truncated for device {}: {}\n", .{ dev_idx, err });
        return "device";
    };
}

/// CPU reference implementation for vector addition
fn cpuVectorAdd(a: []const f32, b: []const f32, result: []f32) void {
    for (0..a.len) |i| {
        result[i] = a[i] + b[i];
    }
}

/// CPU reference implementation for matrix multiplication
fn cpuMatMul(a: []const f32, b: []const f32, result: []f32, m: usize, n: usize, k: usize) void {
    // A is m x k, B is k x n, result is m x n
    for (0..m) |i| {
        for (0..n) |j| {
            var sum: f32 = 0.0;
            for (0..k) |l| {
                sum += a[i * k + l] * b[l * n + j];
            }
            result[i * n + j] = sum;
        }
    }
}

/// Initialize tensor data with random values
fn initTensorData(allocator: std.mem.Allocator, size: usize) ![]f32 {
    const data = try allocator.alloc(f32, size);
    var prng = std.Random.DefaultPrng.init(0xDEADBEEF);
    const random = prng.random();
    for (data) |*val| {
        val.* = random.float(f32) * 2.0 - 1.0; // Random values in [-1, 1]
    }
    return data;
}

/// Benchmark vector addition
fn benchmarkVectorAdd(allocator: std.mem.Allocator, device_count: usize) !void {
    std.debug.print("\n=== Vector Addition ({} elements) ===\n", .{VECTOR_SIZE});

    // Allocate test data
    const a_data = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(a_data);
    const b_data = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(b_data);
    const cpu_result = try allocator.alloc(f32, VECTOR_SIZE);
    defer allocator.free(cpu_result);

    // CPU benchmark
    var cpu_timer = try Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        cpuVectorAdd(a_data, b_data, cpu_result);
    }
    const cpu_ns = cpu_timer.read();
    const cpu_avg_ns = cpu_ns / BENCHMARK_ITERATIONS;

    const cpu_ms = @as(f64, @floatFromInt(cpu_avg_ns)) / 1_000_000.0;
    std.debug.print("CPU: {d:.3} ms/iter\n", .{cpu_ms});

    // GPU benchmark (using Vulkan backend) for each visible device.
    const vk_backend = vulkan.backend;
    for (0..device_count) |dev_idx| {
        const backend_ctx = try vk_backend.backendVkInit(allocator, dev_idx);
        defer vk_backend.backendVkFree(allocator, backend_ctx);

        // Create GGML context and graph for GPU
        const params = ggml.ggml_init_params{
            .mem_size = 32 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        };
        const ctx = try ggml.ggml_init(allocator, params);
        defer ggml.ggml_free(ctx);

        const a = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
        const b = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
        const c = ggml.ggml_add(ctx, a, b);

        var cgraph = try ggml.ggml_cgraph.init(allocator, @intCast(ggml.GGML_DEFAULT_GRAPH_SIZE));
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(c);

        // Warmup to avoid first-run compilation/alloc costs skewing the average.
        try vk_backend.backendGraphCompute(backend_ctx, &cgraph);

        var gpu_timer = try Timer.start();
        for (0..BENCHMARK_ITERATIONS) |_| {
            try vk_backend.backendGraphCompute(backend_ctx, &cgraph);
        }
        const gpu_ns = gpu_timer.read();
        const gpu_avg_ns = gpu_ns / BENCHMARK_ITERATIONS;

        const gpu_ms = @as(f64, @floatFromInt(gpu_avg_ns)) / 1_000_000.0;
        const speedup = @as(f64, @floatFromInt(cpu_avg_ns)) / @as(f64, @floatFromInt(gpu_avg_ns));

        var label_buf: [256]u8 = undefined;
        const label = deviceLabel(dev_idx, &label_buf);
        std.debug.print("GPU ({s}): {d:.3} ms/iter | speedup {d:.2}x\n", .{ label, gpu_ms, speedup });
    }
}

/// Benchmark matrix multiplication
fn benchmarkMatMul(allocator: std.mem.Allocator, device_count: usize) !void {
    std.debug.print("\n=== Matrix Multiplication ({}x{}) ===\n", .{ MATRIX_SIZE, MATRIX_SIZE });

    const matrix_elements = MATRIX_SIZE * MATRIX_SIZE;

    // Allocate test data
    const a_data = try initTensorData(allocator, matrix_elements);
    defer allocator.free(a_data);
    const b_data = try initTensorData(allocator, matrix_elements);
    defer allocator.free(b_data);
    const cpu_result = try allocator.alloc(f32, matrix_elements);
    defer allocator.free(cpu_result);

    // CPU benchmark
    var cpu_timer = try Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        cpuMatMul(a_data, b_data, cpu_result, MATRIX_SIZE, MATRIX_SIZE, MATRIX_SIZE);
    }
    const cpu_ns = cpu_timer.read();
    const cpu_avg_ns = cpu_ns / BENCHMARK_ITERATIONS;

    const cpu_ms = @as(f64, @floatFromInt(cpu_avg_ns)) / 1_000_000.0;
    std.debug.print("CPU: {d:.3} ms/iter\n", .{cpu_ms});

    const vk_backend = vulkan.backend;
    for (0..device_count) |dev_idx| {
        const backend_ctx = try vk_backend.backendVkInit(allocator, dev_idx);
        defer vk_backend.backendVkFree(allocator, backend_ctx);

        const params = ggml.ggml_init_params{
            .mem_size = 64 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        };
        const ctx = try ggml.ggml_init(allocator, params);
        defer ggml.ggml_free(ctx);

        const a = ggml.ggml_new_tensor_2d(ctx, ggml.ggml_type.F32, MATRIX_SIZE, MATRIX_SIZE);
        const b = ggml.ggml_new_tensor_2d(ctx, ggml.ggml_type.F32, MATRIX_SIZE, MATRIX_SIZE);
        const c = ggml.ggml_mul_mat(ctx, a, b);

        var cgraph = try ggml.ggml_cgraph.init(allocator, @intCast(ggml.GGML_DEFAULT_GRAPH_SIZE));
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(c);

        try vk_backend.backendGraphCompute(backend_ctx, &cgraph);

        var gpu_timer = try Timer.start();
        for (0..BENCHMARK_ITERATIONS) |_| {
            try vk_backend.backendGraphCompute(backend_ctx, &cgraph);
        }
        const gpu_ns = gpu_timer.read();
        const gpu_avg_ns = gpu_ns / BENCHMARK_ITERATIONS;

        const gpu_ms = @as(f64, @floatFromInt(gpu_avg_ns)) / 1_000_000.0;
        const speedup = @as(f64, @floatFromInt(cpu_avg_ns)) / @as(f64, @floatFromInt(gpu_avg_ns));

        var label_buf: [256]u8 = undefined;
        const label = deviceLabel(dev_idx, &label_buf);
        std.debug.print("GPU ({s}): {d:.3} ms/iter | speedup {d:.2}x\n", .{ label, gpu_ms, speedup });
    }
}

/// Benchmark multi-add (fusion candidate)
fn benchmarkMultiAdd(allocator: std.mem.Allocator, device_count: usize) !void {
    const num_adds = 8;
    std.debug.print("\n=== Multi-Add ({} additions, {} elements) ===\n", .{ num_adds, VECTOR_SIZE });

    // CPU benchmark with multiple additions
    const cpu_data = try allocator.alloc(f32, VECTOR_SIZE * (num_adds + 1));
    defer allocator.free(cpu_data);

    for (cpu_data) |*val| {
        val.* = 1.0;
    }

    var cpu_timer = try Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        const result_offset: usize = 0;
        for (0..num_adds) |i| {
            const src_offset = (i + 1) * VECTOR_SIZE;
            for (0..VECTOR_SIZE) |j| {
                cpu_data[result_offset + j] += cpu_data[src_offset + j];
            }
        }
    }
    const cpu_ns = cpu_timer.read();
    const cpu_avg_ns = cpu_ns / BENCHMARK_ITERATIONS;

    const cpu_ms = @as(f64, @floatFromInt(cpu_avg_ns)) / 1_000_000.0;
    std.debug.print("CPU: {d:.3} ms/iter\n", .{cpu_ms});

    const vk_backend = vulkan.backend;
    for (0..device_count) |dev_idx| {
        const backend_ctx = try vk_backend.backendVkInit(allocator, dev_idx);
        defer vk_backend.backendVkFree(allocator, backend_ctx);

        const params = ggml.ggml_init_params{
            .mem_size = 32 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        };
        const ctx = try ggml.ggml_init(allocator, params);
        defer ggml.ggml_free(ctx);

        var tensors: [num_adds + 1]*ggml.ggml_tensor = undefined;
        tensors[0] = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);

        for (1..num_adds + 1) |i| {
            const next = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
            tensors[i] = ggml.ggml_add(ctx, tensors[i - 1], next);
        }

        var cgraph = try ggml.ggml_cgraph.init(allocator, @intCast(ggml.GGML_DEFAULT_GRAPH_SIZE));
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(tensors[num_adds]);

        try vk_backend.backendGraphCompute(backend_ctx, &cgraph);

        var gpu_timer = try Timer.start();
        for (0..BENCHMARK_ITERATIONS) |_| {
            try vk_backend.backendGraphCompute(backend_ctx, &cgraph);
        }
        const gpu_ns = gpu_timer.read();
        const gpu_avg_ns = gpu_ns / BENCHMARK_ITERATIONS;

        const gpu_ms = @as(f64, @floatFromInt(gpu_avg_ns)) / 1_000_000.0;
        const speedup = @as(f64, @floatFromInt(cpu_avg_ns)) / @as(f64, @floatFromInt(gpu_avg_ns));

        var label_buf: [256]u8 = undefined;
        const label = deviceLabel(dev_idx, &label_buf);
        std.debug.print("GPU ({s}): {d:.3} ms/iter | speedup {d:.2}x\n", .{ label, gpu_ms, speedup });
    }
}

fn benchmarkTrueMultiDevicePass(allocator: std.mem.Allocator, dev0_idx: usize, dev1_idx: usize) !void {
    var label_buf0: [256]u8 = undefined;
    var label_buf1: [256]u8 = undefined;
    const label0 = deviceLabel(dev0_idx, &label_buf0);
    const label1 = deviceLabel(dev1_idx, &label_buf1);

    std.debug.print("\n-- Pass: dev0={s} dev1={s} --\n", .{ label0, label1 });

    const dev0 = vulkan.device_init.getDevice(allocator, dev0_idx) catch |err| {
        std.debug.print("skipping multi-device pass: getDevice({}) failed: {}\n", .{ dev0_idx, err });
        return;
    };
    const dev1 = vulkan.device_init.getDevice(allocator, dev1_idx) catch |err| {
        std.debug.print("skipping multi-device pass: getDevice({}) failed: {}\n", .{ dev1_idx, err });
        return;
    };

    // Ensure both device buffer contexts exist.
    vulkan.buffer_context.initGlobalContext(allocator, dev0) catch |err| {
        std.debug.print("skipping multi-device pass: initGlobalContext(dev0={}) failed: {}\n", .{ dev0_idx, err });
        return;
    };
    vulkan.buffer_context.initGlobalContext(allocator, dev1) catch |err| {
        std.debug.print("skipping multi-device pass: initGlobalContext(dev1={}) failed: {}\n", .{ dev1_idx, err });
        return;
    };

    // Build a graph that forces at least one op to run on each device:
    //  - c0 = add(a0, b0) allocated on dev0
    //  - c1 = add(a1, b1) allocated on dev1
    //  - out = add(c0, c1) allocated on dev0 (requires migrating c1 -> dev0)
    const ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch |err| {
        std.debug.print("skipping multi-device pass: ggml_init failed: {}\n", .{err});
        return;
    };
    defer ggml.ggml_free(ctx);

    const a0 = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
    const b0 = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
    const a1 = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);
    const b1 = ggml.ggml_new_tensor_1d(ctx, ggml.ggml_type.F32, VECTOR_SIZE);

    const host_a0 = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(host_a0);
    const host_b0 = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(host_b0);
    const host_a1 = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(host_a1);
    const host_b1 = try initTensorData(allocator, VECTOR_SIZE);
    defer allocator.free(host_b1);

    a0.data = @ptrCast(host_a0.ptr);
    b0.data = @ptrCast(host_b0.ptr);
    a1.data = @ptrCast(host_a1.ptr);
    b1.data = @ptrCast(host_b1.ptr);

    const c0 = ggml.ggml_add(ctx, a0, b0);
    const c1 = ggml.ggml_add(ctx, a1, b1);
    const out = ggml.ggml_add(ctx, c0, c1);

    // Place c0 on dev0.
    if (!vulkan.buffer_context.setActiveDevice(dev0_idx)) {
        std.debug.print("skipping multi-device pass: setActiveDevice({}) failed\n", .{dev0_idx});
        return;
    }
    const buf0 = vulkan.buffer_context.getGlobalContext() orelse {
        std.debug.print("skipping multi-device pass: global context missing for dev{}\n", .{dev0_idx});
        return;
    };
    _ = buf0.allocateAndUpload(a0) catch |err| {
        std.debug.print("skipping multi-device pass: allocateAndUpload(a0) failed: {}\n", .{err});
        return;
    };
    _ = buf0.allocateAndUpload(b0) catch |err| {
        std.debug.print("skipping multi-device pass: allocateAndUpload(b0) failed: {}\n", .{err});
        return;
    };
    _ = buf0.allocateForTensor(c0) catch |err| {
        std.debug.print("skipping multi-device pass: allocateForTensor(c0) failed: {}\n", .{err});
        return;
    };

    // Place c1 on dev1.
    if (!vulkan.buffer_context.setActiveDevice(dev1_idx)) {
        std.debug.print("skipping multi-device pass: setActiveDevice({}) failed\n", .{dev1_idx});
        return;
    }
    const buf1 = vulkan.buffer_context.getGlobalContext() orelse {
        std.debug.print("skipping multi-device pass: global context missing for dev{}\n", .{dev1_idx});
        return;
    };
    _ = buf1.allocateAndUpload(a1) catch |err| {
        std.debug.print("skipping multi-device pass: allocateAndUpload(a1) failed: {}\n", .{err});
        return;
    };
    _ = buf1.allocateAndUpload(b1) catch |err| {
        std.debug.print("skipping multi-device pass: allocateAndUpload(b1) failed: {}\n", .{err});
        return;
    };
    _ = buf1.allocateForTensor(c1) catch |err| {
        std.debug.print("skipping multi-device pass: allocateForTensor(c1) failed: {}\n", .{err});
        return;
    };

    // Final output on dev0.
    if (!vulkan.buffer_context.setActiveDevice(dev0_idx)) {
        std.debug.print("skipping multi-device pass: setActiveDevice({}) failed\n", .{dev0_idx});
        return;
    }
    _ = buf0.allocateForTensor(out) catch |err| {
        std.debug.print("skipping multi-device pass: allocateForTensor(out) failed: {}\n", .{err});
        return;
    };

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Run on a backend context bound to dev0; multi-device scheduler will submit work to dev1 as needed.
    const backend_ctx0 = vulkan.backend.backendVkInit(allocator, dev0_idx) catch |err| {
        std.debug.print("skipping multi-device pass: backendVkInit({}) failed: {}\n", .{ dev0_idx, err });
        return;
    };
    defer vulkan.backend.backendVkFree(allocator, backend_ctx0);

    // Warmups.
    vulkan.buffer_context.resetMultiDeviceStats();
    try vulkan.buffer_context.setTensorOwner(a0, dev0_idx);
    try vulkan.buffer_context.setTensorOwner(b0, dev0_idx);
    try vulkan.buffer_context.setTensorOwner(c0, dev0_idx);
    try vulkan.buffer_context.setTensorOwner(a1, dev1_idx);
    try vulkan.buffer_context.setTensorOwner(b1, dev1_idx);
    try vulkan.buffer_context.setTensorOwner(c1, dev1_idx);
    try vulkan.buffer_context.setTensorOwner(out, dev0_idx);
    try vulkan.backend.backendGraphCompute(backend_ctx0, &cgraph);

    // Timed run. Force ownership each iteration so migrations happen every loop (stable comparison).
    vulkan.buffer_context.resetMultiDeviceStats();
    var timer = try Timer.start();
    const iters: usize = 50;
    for (0..iters) |_| {
        try vulkan.buffer_context.setTensorOwner(a0, dev0_idx);
        try vulkan.buffer_context.setTensorOwner(b0, dev0_idx);
        try vulkan.buffer_context.setTensorOwner(c0, dev0_idx);
        try vulkan.buffer_context.setTensorOwner(a1, dev1_idx);
        try vulkan.buffer_context.setTensorOwner(b1, dev1_idx);
        try vulkan.buffer_context.setTensorOwner(c1, dev1_idx);
        try vulkan.buffer_context.setTensorOwner(out, dev0_idx);
        try vulkan.backend.backendGraphCompute(backend_ctx0, &cgraph);
    }
    const ns = timer.read();
    const avg_ns = ns / iters;
    const ms = @as(f64, @floatFromInt(avg_ns)) / 1_000_000.0;
    std.debug.print("Avg: {d:.3} ms/iter (dev0 drives execution)\n", .{ms});

    vulkan.buffer_context.logMultiDeviceStatsIfEnabled();
}

fn benchmarkTrueMultiDevice(allocator: std.mem.Allocator) !void {
    const device_count = vulkan.instance.getDeviceCount();
    if (device_count < 2) return;

    std.debug.print("\n=== True Multi-Device (2-way compute + final reduce) ===\n", .{});

    try benchmarkTrueMultiDevicePass(allocator, 0, 1);
    try benchmarkTrueMultiDevicePass(allocator, 1, 0);
}

pub fn main() !void {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Initialize Vulkan instance (needed for enumeration + multi-device benches).
    vulkan.instance.instanceInit(allocator) catch |err| {
        std.debug.print("Vulkan init failed: {any}\n", .{err});
        return;
    };
    defer vulkan.instance.instanceDeinit();
    defer vulkan.buffer_context.deinitGlobalContext(allocator);

    std.debug.print("\n🚀 GPU vs CPU Benchmark\n", .{});
    std.debug.print("========================\n", .{});
    std.debug.print("Iterations: {}\n", .{BENCHMARK_ITERATIONS});
    std.debug.print("Vector size: {}\n", .{VECTOR_SIZE});
    std.debug.print("Matrix size: {}x{}\n\n", .{ MATRIX_SIZE, MATRIX_SIZE });

    printVisibleDevices();

    const device_count = vulkan.instance.getDeviceCount();
    if (device_count == 0) {
        std.debug.print("No Vulkan devices available.\n", .{});
        return;
    }

    try benchmarkVectorAdd(allocator, device_count);
    try benchmarkMatMul(allocator, device_count);
    try benchmarkMultiAdd(allocator, device_count);
    try benchmarkTrueMultiDevice(allocator);

    std.debug.print("\n✅ Benchmark complete\n", .{});
    std.debug.print("\n📊 Summary:\n", .{});
    std.debug.print("   • GPU excels at large matrix operations\n", .{});
    std.debug.print("   • CPU may be faster for small operations due to overhead\n", .{});
    std.debug.print("   • Fusion reduces kernel launch overhead\n", .{});
}
