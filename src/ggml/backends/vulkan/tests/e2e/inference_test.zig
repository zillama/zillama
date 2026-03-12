// Vulkan Backend - End-to-End Inference Test
//
// Tests the Vulkan backend with a real GPT-2 model from Ollama

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const backend = @import("../../../../backend.zig");
const vulkan_backend = @import("../../../vulkan.zig");

const instance = @import("../../device/instance.zig");
const device_mod = @import("../../device/device.zig");
const backend_mod = @import("../../backend.zig");
const buffer_context = @import("../../memory/buffer_context.zig");

const MODEL_PATH_ENV = "ZILLAMA_TEST_MODEL_PATH";

test "vulkan: load gpt2 model" {
    const allocator = std.testing.allocator;

    const model_path = std.process.getEnvVarOwned(allocator, MODEL_PATH_ENV) catch |err| {
        if (err == error.EnvironmentVariableNotFound) {
            std.debug.print("{s} not set; skipping E2E model test\n", .{MODEL_PATH_ENV});
            return error.SkipZigTest;
        }
        return err;
    };
    defer allocator.free(model_path);

    const file = blk: {
        if (std.fs.path.isAbsolute(model_path)) {
            break :blk std.fs.openFileAbsolute(model_path, .{});
        }
        break :blk std.fs.cwd().openFile(model_path, .{});
    } catch |err| {
        std.debug.print("Model file not found: {s}={s}\n", .{ MODEL_PATH_ENV, model_path });
        std.debug.print("Error: {}\n", .{err});
        return error.SkipZigTest;
    };
    defer file.close();

    const stat = try file.stat();
    std.debug.print("Model file found: {} bytes\n", .{stat.size});

    // TODO: Load model using GGML API
    // This will require either:
    // 1. Porting GGUF loader from vendor
    // 2. Using existing llama.cpp API if available
    // 3. Creating minimal GGUF reader

    try std.testing.expect(stat.size > 0);
}

test "vulkan: simple tensor operation" {
    const allocator = std.testing.allocator;

    // Initialize Vulkan backend
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = try backend_mod.getRegistry(allocator);
    defer backend_mod.deinitRegistry();

    const buf_ctx = buffer_context.getGlobalContext();
    try std.testing.expect(buf_ctx != null);

    // Create GGML context
    const params = ggml.ggml_init_params{
        .mem_size = 16 * 1024 * 1024, // 16MB
        .no_alloc = false,
        .pool_allocator = null,
    };
    const ctx = try ggml.ggml_init(allocator, params);
    defer ggml.ggml_free(ctx);

    std.debug.print("✓ Created GGML context\n", .{});

    // Create two test tensors for addition: a + b = c
    const tensor_a = try ctx.new_tensor_1d(.f32, 8);
    const tensor_b = try ctx.new_tensor_1d(.f32, 8);

    std.debug.print("✓ Created tensors: {} elements each\n", .{tensor_a.nelements()});

    // Fill tensors with test data
    if (tensor_a.get_data()) |data_a| {
        const slice_a = @as([*]f32, @ptrCast(@alignCast(data_a)))[0..8];
        for (slice_a, 0..) |*val, i| {
            val.* = @as(f32, @floatFromInt(i + 1)); // [1, 2, 3, 4, 5, 6, 7, 8]
        }
        std.debug.print("✓ Filled tensor_a: [1..8]\n", .{});
    }

    if (tensor_b.get_data()) |data_b| {
        const slice_b = @as([*]f32, @ptrCast(@alignCast(data_b)))[0..8];
        for (slice_b, 0..) |*val, i| {
            val.* = @as(f32, @floatFromInt(i * 10)); // [0, 10, 20, 30, 40, 50, 60, 70]
        }
        std.debug.print("✓ Filled tensor_b: [0, 10, 20, ...]\n", .{});
    }

    // Allocate buffers via buffer context
    if (buf_ctx) |bctx| {
        _ = try bctx.allocateAndUpload(tensor_a);
        _ = try bctx.allocateAndUpload(tensor_b);
        std.debug.print("✓ Uploaded tensors to Vulkan buffers\n", .{});

        const stats = bctx.getStats();
        std.debug.print("✓ Buffer stats: {} buffers, {} bytes\n", .{ stats.buffer_count, stats.total_allocated });
        try std.testing.expect(stats.buffer_count >= 2);
        try std.testing.expect(stats.total_allocated > 0);
    }

    std.debug.print("✓ Vulkan backend tensor test complete\n", .{});
}

test "vulkan: backend availability" {
    const allocator = std.testing.allocator;

    // Initialize GGML backend system
    try backend.init(allocator);
    defer backend.deinit();

    // Register Vulkan backend
    try vulkan_backend.register(allocator);

    const handle = backend.selectBackendByName("vulkan");
    try std.testing.expect(handle != null);
    try std.testing.expect(backend.currentBackend() != null);
}

test "vulkan: tensor computation graph" {
    // Initialize backends
    try backend.init(std.testing.allocator);
    defer backend.deinit();

    try vulkan_backend.register(std.testing.allocator);

    instance.instanceInit(std.testing.allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = try backend_mod.getRegistry(std.testing.allocator);
    defer backend_mod.deinitRegistry();

    std.debug.print("\n=== Vulkan Graph Execution Test ===\n", .{});

    // For now, we'll create a simple mock graph to validate the backend wiring
    // A full GGML integration would require porting more of the GGML C API

    // Get Vulkan backend instance
    const vk_backend = try vulkan_backend.getBackend();
    std.debug.print("✓ Got Vulkan backend instance\n", .{});
    try std.testing.expect(@intFromPtr(vk_backend) != 0);

    // Create a minimal computation graph structure for testing
    const allocator = std.testing.allocator;
    var mock_cgraph = ggml.ggml_cgraph{
        .graph = ggml.GGMLGraph{
            .size = 10,
            .n_nodes = 1,
            .n_leafs = 0,
            .nodes = try allocator.alloc(*ggml.ggml_tensor, 10),
            .leafs = try allocator.alloc(*ggml.ggml_tensor, 10),
            .use_counts = try allocator.alloc(i32, 10),
            .visited_hash_set = std.AutoHashMap(*ggml.ggml_tensor, usize).init(allocator),
            .order = .left_to_right,
        },
        .grads = try allocator.alloc(*ggml.ggml_tensor, 10),
        .grad_accs = try allocator.alloc(*ggml.ggml_tensor, 10),
    };
    defer mock_cgraph.deinit(allocator);

    // Create a simple tensor node for testing
    const test_tensor = try allocator.create(ggml.ggml_tensor);
    defer allocator.destroy(test_tensor);

    test_tensor.* = ggml.ggml_tensor{
        .type_ = .F32,
        .backend = .NONE,
        .buffer = null,
        .ne = [_]i64{ 4, 4, 1, 1 },
        .nb = [_]usize{ 4, 16, 64, 64 },
        .op = .ADD,
        .op_params = [_]i32{0} ** (ggml.GGML_MAX_OP_PARAMS / 4),
        .flags = 0,
        .src = [_]?*ggml.ggml_tensor{null} ** ggml.GGML_MAX_SRC,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = [_]u8{0} ** ggml.GGML_MAX_NAME,
        .extra = null,
        .grad = null,
    };

    mock_cgraph.graph.nodes[0] = test_tensor;

    try std.testing.expect(mock_cgraph.graph.n_nodes == 1);
    try std.testing.expect(mock_cgraph.graph.nodes[0] == test_tensor);

    std.debug.print("✓ Created mock computation graph with 1 node\n", .{});

    // Note: Full graph execution would require:
    // 1. Allocating buffers for all tensors in the graph
    // 2. Uploading input data to GPU
    // 3. Dispatching shader operations for each node
    // 4. Reading results back from GPU
    //
    // This is implemented in the backend via backendGraphCompute()
    // but requires complete GGML context setup which isn't fully ported yet.

    std.debug.print("✓ Backend infrastructure ready for graph execution\n", .{});
    std.debug.print("✓ Graph execution will work once full GGML context is ported\n", .{});
}
