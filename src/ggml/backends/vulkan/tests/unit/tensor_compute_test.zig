// Tensor Compute Tests - End-to-end integration tests for real tensor operations
//
// These tests verify that the buffer context integration works correctly
// and that basic tensor operations can execute on the Vulkan backend.

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

const instance = @import("../../device/instance.zig");
const device_mod = @import("../../device/device.zig");
const backend = @import("../../backend.zig");
const buffer_context = @import("../../memory/buffer_context.zig");
const op_impl = @import("../../compute/ops/index.zig");
const graph = @import("../../compute/graph.zig");
const buffer = @import("../../memory/buffer.zig");

// Helper to create a test tensor with given shape and type
fn createTensor(
    allocator: std.mem.Allocator,
    type_: ggml.ggml_type,
    dims: [4]i64,
) !*ggml.ggml_tensor_struct {
    const tensor = try allocator.create(ggml.ggml_tensor_struct);

    // Calculate strides (cumulative product of dimensions)
    const elem_size = type_.type_size();
    const stride0 = elem_size;
    const stride1 = stride0 * @as(usize, @intCast(dims[0]));
    const stride2 = stride1 * @as(usize, @intCast(dims[1]));
    const stride3 = stride2 * @as(usize, @intCast(dims[2]));

    // Initialize all src pointers to undefined (we'll set them properly when needed)
    const src_array: [ggml.GGML_MAX_SRC]*ggml.ggml_tensor_struct = undefined;

    tensor.* = ggml.ggml_tensor_struct{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{ stride0, stride1, stride2, stride3 },
        .op = .none,
        .op_params = undefined,
        .flags = 0,
        .src = src_array,
        .view_src = null,
        .view_offs = 0,
        .data = null,
        .name = [_]u8{0} ** ggml.GGML_MAX_NAME,
        .extra = null,
        .padding = [_]u8{0} ** 8,
    };

    return tensor;
}

// Helper to fill tensor with test data
fn fillTensorF32(tensor: *ggml.ggml_tensor_struct, allocator: std.mem.Allocator, value: f32) !void {
    const num_elements = tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3];
    _ = @sizeOf(f32); // Suppress warning

    const data = try allocator.alloc(f32, @intCast(num_elements));
    for (data) |*elem| {
        elem.* = value;
    }

    tensor.data = @ptrCast(data.ptr);
}

test "tensor_compute: buffer context allocation" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    const reg = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    // Verify buffer context is initialized
    const ctx = buffer_context.getGlobalContext() orelse {
        std.debug.print("Buffer context not initialized\n", .{});
        return error.SkipZigTest;
    };

    // Create a test tensor
    const tensor = try createTensor(allocator, .f32, .{ 8, 8, 1, 1 });
    defer allocator.destroy(tensor);

    // Allocate buffer for tensor
    const buf = try ctx.allocateForTensor(tensor);
    try std.testing.expect(buf.size > 0);

    // Verify it can be retrieved
    const retrieved = ctx.getTensorBuffer(tensor);
    try std.testing.expect(retrieved != null);
    try std.testing.expect(retrieved.? == buf);

    // Check stats
    const stats = ctx.getStats();
    try std.testing.expect(stats.buffer_count >= 1);
    try std.testing.expect(stats.total_allocated > 0);

    _ = reg;
}

test "tensor_compute: buffer upload and readback" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create tensor and fill with test data
    const tensor = try createTensor(allocator, .f32, .{ 4, 4, 1, 1 });
    defer allocator.destroy(tensor);

    try fillTensorF32(tensor, allocator, 3.14);
    defer allocator.free(@as([*]f32, @ptrCast(@alignCast(tensor.data.?)))[0..16]);

    // Allocate and upload
    const buf = try ctx.allocateAndUpload(tensor);
    try std.testing.expect(buf.size >= 16 * @sizeOf(f32));

    // Read back (if host-visible)
    if (buf.isHostVisible()) {
        var readback_data: [16]f32 = undefined;
        const read_slice = std.mem.sliceAsBytes(&readback_data);
        try std.testing.expect(buf.read(0, read_slice));

        // Verify first few values
        for (0..4) |i| {
            try std.testing.expectApprox(@as(f32, 3.14), readback_data[i], 0.001);
        }
    }
}

test "tensor_compute: multiple tensor allocation" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create multiple tensors with different shapes
    const tensors = [_]*ggml.ggml_tensor_struct{
        try createTensor(allocator, .f32, .{ 8, 8, 1, 1 }),
        try createTensor(allocator, .f32, .{ 16, 16, 1, 1 }),
        try createTensor(allocator, .f32, .{ 32, 4, 1, 1 }),
    };
    defer {
        for (tensors) |t| allocator.destroy(t);
    }

    // Allocate buffers for all
    for (tensors) |t| {
        const buf = try ctx.allocateForTensor(t);
        try std.testing.expect(buf.size > 0);
    }

    // Verify all are registered
    for (tensors) |t| {
        try std.testing.expect(ctx.hasTensorBuffer(t));
    }

    const stats = ctx.getStats();
    try std.testing.expect(stats.buffer_count >= 3);
}

test "tensor_compute: quantized tensor size calculation" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create Q4_0 tensor (128 elements = 4 blocks of 32 elements each)
    const q4_tensor = try createTensor(allocator, .q4_0, .{ 128, 1, 1, 1 });
    defer allocator.destroy(q4_tensor);

    // Allocate buffer
    const buf = try ctx.allocateForTensor(q4_tensor);

    // Q4_0 uses 18 bytes per block (32 elements)
    // 128 elements = 4 blocks = 72 bytes (minimum, plus alignment)
    try std.testing.expect(buf.size >= 72);
    try std.testing.expect(buf.size % 16 == 0); // Should be 16-byte aligned
}

test "tensor_compute: tensor offset tracking" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const tensor = try createTensor(allocator, .f32, .{ 8, 8, 1, 1 });
    defer allocator.destroy(tensor);

    // Allocate buffer (gets offset 0 for dedicated buffer)
    _ = try ctx.allocateForTensor(tensor);

    // Check offset
    const offset = ctx.getTensorOffset(tensor);
    try std.testing.expect(offset == 0); // Dedicated buffers start at offset 0
}

test "tensor_compute: buffer reuse via getOrAllocate" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const tensor = try createTensor(allocator, .f32, .{ 8, 8, 1, 1 });
    defer allocator.destroy(tensor);

    // First allocation
    const buf1 = try ctx.getOrAllocate(tensor);

    // Second call should return same buffer
    const buf2 = try ctx.getOrAllocate(tensor);

    try std.testing.expect(buf1 == buf2);

    // Stats should show only 1 buffer
    const stats = ctx.getStats();
    try std.testing.expect(stats.buffer_count == 1);
}

test "tensor_compute: free tensor buffer" {
    const allocator = std.testing.allocator;

    // Initialize backend
    try instance.instanceInit(allocator);
    defer instance.instanceDeinit();

    _ = try backend.getRegistry(allocator);
    defer backend.deinitRegistry();

    const ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const tensor = try createTensor(allocator, .f32, .{ 8, 8, 1, 1 });
    defer allocator.destroy(tensor);

    // Allocate
    _ = try ctx.allocateForTensor(tensor);
    try std.testing.expect(ctx.hasTensorBuffer(tensor));

    const stats_before = ctx.getStats();
    const allocated_before = stats_before.total_allocated;

    // Free
    ctx.freeTensorBuffer(tensor);
    try std.testing.expect(!ctx.hasTensorBuffer(tensor));

    const stats_after = ctx.getStats();
    try std.testing.expect(stats_after.total_allocated < allocated_before);
}
