// Real GPU Execution Test - End-to-End Validation
// Demonstrates actual tensor operations executing on Vulkan GPU with result verification

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const backend_mod = @import("../../backend.zig");
const instance = @import("../../device/instance.zig");
const buffer_context = @import("../../memory/buffer_context.zig");
const buffer = @import("../../memory/buffer.zig");
const device_mod = @import("../../device/device.zig");
const device_init = @import("../../device/device_init.zig");
const dispatch = @import("../../compute/dispatch.zig");
const ops = @import("../../compute/ops.zig");
const test_exec = @import("../unit/test_exec_helper.zig");
const env = @import("../../core/env.zig");

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern fn unsetenv(name: [*:0]const u8) c_int;

fn e2eVerbose() bool {
    return std.posix.getenv("ZILLAMA_E2E_VERBOSE") != null;
}

// Helper to create a test tensor
fn createTensor(
    allocator: std.mem.Allocator,
    type_: ggml.ggml_type,
    dims: [4]i64,
) !*ggml.ggml_tensor_struct {
    const tensor = try allocator.create(ggml.ggml_tensor_struct);

    const elem_size = type_.type_size();
    const stride0 = elem_size;
    const stride1 = stride0 * @as(usize, @intCast(dims[0]));
    const stride2 = stride1 * @as(usize, @intCast(dims[1]));
    const stride3 = stride2 * @as(usize, @intCast(dims[2]));

    const src_array: [ggml.GGML_MAX_SRC]*ggml.ggml_tensor_struct = undefined;

    tensor.* = ggml.ggml_tensor_struct{
        .type_ = type_,
        .buffer = null,
        .dims = dims,
        .strides = .{ stride0, stride1, stride2, stride3 },
        .op = .NONE,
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

// Helper to read back f32 tensor data - uses staging buffer for device-local memory
fn readTensorF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f32);

    const result = try std.testing.allocator.alloc(f32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    const dst_bytes = std.mem.sliceAsBytes(result);

    // Use bufferRead which handles staging automatically for device-local memory
    buffer.bufferRead(buf, base_off, dst_bytes.ptr, @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    return result;
}

fn readTensorF16AsF32(tensor: *ggml.ggml_tensor_struct, ctx: *buffer_context.BufferContext) ![]f32 {
    const buf = ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;

    const num_elements = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
    const data_size = num_elements * @sizeOf(f16);

    const tmp = try std.testing.allocator.alloc(f16, num_elements);
    defer std.testing.allocator.free(tmp);

    const result = try std.testing.allocator.alloc(f32, num_elements);
    errdefer std.testing.allocator.free(result);

    const base_off: u64 = ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
    buffer.bufferRead(buf, base_off, @ptrCast(tmp.ptr), @intCast(data_size)) catch |err| {
        std.debug.print("bufferRead failed: {}\n", .{err});
        return error.ReadFailed;
    };

    for (tmp, 0..) |v, i| {
        result[i] = @as(f32, v);
    }

    return result;
}

test "e2e: backendGraphCompute executes fill + set_rows masking" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute FILL + SET_ROWS (Masking) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    // This E2E covers ops that are not guaranteed to have pipelines wired up
    // yet. If the backend reports missing support, skip instead of failing the
    // whole lane.
    if (!backend_mod.deviceSupportsOp(0, .fill) or !backend_mod.deviceSupportsOp(0, .set_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // a: [cols=4, rows=5]
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 5);
    const filled = ggml.ggml_fill(ggml_ctx, a, -1.0);

    // b: replacement rows [cols=4, rows=2]
    const b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 2);
    const host_b = try allocator.alloc(f32, 4 * 2);
    defer allocator.free(host_b);
    // Row 0
    host_b[0] = 10;
    host_b[1] = 11;
    host_b[2] = 12;
    host_b[3] = 13;
    // Row 1
    host_b[4] = 20;
    host_b[5] = 21;
    host_b[6] = 22;
    host_b[7] = 23;
    b.data = @ptrCast(host_b.ptr);

    // c: row indices (I32) [nrows=2]
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 2);
    const host_c = try allocator.alloc(i32, 2);
    defer allocator.free(host_c);
    host_c[0] = 1;
    host_c[1] = 3;
    c.data = @ptrCast(host_c.ptr);

    const out = ggml.ggml_set_rows(ggml_ctx, filled, b, c);

    // Allocate/upload buffers for graph tensors.
    _ = try buf_ctx.allocateForTensor(a);
    _ = try buf_ctx.allocateForTensor(filled);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Expected: start filled with -1, then set rows 1 and 3.
    // Layout: contiguous with dims[0]=cols.
    for (0..5) |row| {
        for (0..4) |col| {
            const idx: usize = row * 4 + col;
            const expected: f32 = switch (row) {
                1 => host_b[col],
                3 => host_b[4 + col],
                else => -1.0,
            };
            try std.testing.expectApproxEqAbs(expected, result[idx], 0.001);
        }
    }
}

test "e2e: backendGraphCompute SET_ROWS f16+i32 updates rows" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute SET_ROWS (F16 dst, I32 indices) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .set_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Base tensor a: [cols=4, rows=5] (F16)
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F16, 4, 5);
    const host_a = try allocator.alloc(f16, 4 * 5);
    defer allocator.free(host_a);
    for (host_a) |*v| v.* = @as(f16, -1.0);
    a.data = @ptrCast(host_a.ptr);

    // Rows tensor b: replacement rows [cols=4, rows=2] (F32)
    // ggml_set_rows asserts b is F32; dst type drives the Vulkan pipeline name.
    const b = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 2);
    const host_b = try allocator.alloc(f32, 4 * 2);
    defer allocator.free(host_b);
    host_b[0] = 10.0;
    host_b[1] = 11.0;
    host_b[2] = 12.0;
    host_b[3] = 13.0;
    host_b[4] = 20.0;
    host_b[5] = 21.0;
    host_b[6] = 22.0;
    host_b[7] = 23.0;
    b.data = @ptrCast(host_b.ptr);

    // Indices tensor c: row indices (I32) [nrows=2]
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 2);
    const host_c = try allocator.alloc(i32, 2);
    defer allocator.free(host_c);
    host_c[0] = 1;
    host_c[1] = 3;
    c.data = @ptrCast(host_c.ptr);

    const out = ggml.ggml_set_rows(ggml_ctx, a, b, c);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF16AsF32(out, buf_ctx);
    defer allocator.free(result);

    // Expected: start with -1, then set rows 1 and 3.
    for (0..5) |row| {
        for (0..4) |col| {
            const idx: usize = row * 4 + col;
            const expected: f32 = switch (row) {
                1 => host_b[col],
                3 => host_b[4 + col],
                else => -1.0,
            };
            try std.testing.expectApproxEqAbs(expected, result[idx], 0.001);
        }
    }
}

test "e2e: backendGraphCompute MUL_MAT uses p021 f16->f32 mat-vec correctly" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute MUL_MAT p021 (F16 A, F32 B, F32 D) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 64 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Shape mimics attention p021 path:
    // - A_cur: [K, ch_x, M]
    // - A:     permute(A_cur, 0,2,1,3) -> [K, M, ch_x]
    // - B_cur: [K, ch_y, 1]
    // - B:     permute(B_cur, 0,2,1,3) -> [K, 1, ch_y]
    // - D:     A^T * B -> [M, 1, ch_y]
    const K: i64 = 128;
    const M: i64 = 64;
    const ch_x: i64 = 2;
    const ch_y: i64 = 2;

    const a_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F16, K, ch_x, M);
    const b_cur = ggml.ggml_new_tensor_3d(ggml_ctx, .F32, K, ch_y, 1);

    const host_a = try allocator.alloc(f16, @intCast(K * ch_x * M));
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, @intCast(K * ch_y));
    defer allocator.free(host_b);

    // Fill A with deterministic non-trivial values.
    // Indexing for a_cur: [k + K*cx + K*ch_x*m]
    for (0..@as(usize, @intCast(M))) |m| {
        for (0..@as(usize, @intCast(ch_x))) |cx| {
            for (0..@as(usize, @intCast(K))) |k| {
                const idx: usize = k + @as(usize, @intCast(K)) * cx + @as(usize, @intCast(K * ch_x)) * m;
                const v: f32 = (@as(f32, @floatFromInt((k % 17) + 1)) * 0.01) +
                    (@as(f32, @floatFromInt(cx)) * 0.1) +
                    (@as(f32, @floatFromInt(m % 7)) * 0.001);
                host_a[idx] = @as(f16, @floatCast(v));
            }
        }
    }

    // Fill B with deterministic values.
    // Indexing for b_cur: [k + K*cy]
    for (0..@as(usize, @intCast(ch_y))) |cy| {
        for (0..@as(usize, @intCast(K))) |k| {
            const idx: usize = k + @as(usize, @intCast(K)) * cy;
            host_b[idx] = (@as(f32, @floatFromInt((k % 13) + 1)) * 0.02) + (@as(f32, @floatFromInt(cy)) * 0.05);
        }
    }

    a_cur.data = @ptrCast(host_a.ptr);
    b_cur.data = @ptrCast(host_b.ptr);

    const a = ggml.ggml_permute(ggml_ctx, a_cur, 0, 2, 1, 3);
    const b = ggml.ggml_permute(ggml_ctx, b_cur, 0, 2, 1, 3);

    const out = ggml.ggml_mul_mat(ggml_ctx, a, b);
    out.mul_mat_set_prec(.F32);

    _ = try buf_ctx.allocateAndUpload(a_cur);
    _ = try buf_ctx.allocateAndUpload(b_cur);
    _ = try buf_ctx.allocateForTensor(a);
    _ = try buf_ctx.allocateForTensor(b);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Force p021 selection for this test run.
    // If the fastpath is not selected, the result should still be correct; but this
    // helps keep coverage on the intended kernel.
    _ = setenv("ZILLAMA_CHECK_P021", "1", 1);
    defer _ = unsetenv("ZILLAMA_CHECK_P021");

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // CPU reference: out[m, 0, cy] = sum_k A[k, m, cx] * B[k, 0, cy]
    // where cx = cy (gqa=1 in this test).
    const K_usize: usize = @intCast(K);
    const M_usize: usize = @intCast(M);
    const chx_usize: usize = @intCast(ch_x);
    const chy_usize: usize = @intCast(ch_y);
    std.debug.assert(chx_usize == chy_usize);

    for (0..chy_usize) |cy| {
        const cx: usize = cy;
        for (0..M_usize) |m| {
            var acc: f32 = 0;
            for (0..K_usize) |k| {
                const a_idx: usize = k + K_usize * cx + (K_usize * chx_usize) * m;
                const b_idx: usize = k + K_usize * cy;
                acc += @as(f32, host_a[a_idx]) * host_b[b_idx];
            }

            // ggml output is laid out with ne0=M, ne1=1, ne2=ch_y.
            const out_idx: usize = m + M_usize * 0 + (M_usize * 1) * cy;
            try std.testing.expectApproxEqAbs(acc, result[out_idx], 1e-2);
        }
    }
}

test "e2e: backendGraphCompute GET_ROWS q4_k dequantizes correctly (synthetic block)" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute GET_ROWS Q4_K dequant ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .get_rows)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // One Q4_K block covers 256 elements.
    const n_embd: i64 = 256;
    const n_vocab: i64 = 1;

    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_K, n_embd, n_vocab);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);

    const row_bytes: usize = a.*.strides[1];
    const host_a = try allocator.alloc(u8, row_bytes);
    defer allocator.free(host_a);
    @memset(host_a, 0);

    const host_idx = try allocator.alloc(i32, 1);
    defer allocator.free(host_idx);
    host_idx[0] = 0;

    // block_q4_K layout (vendor/llama.cpp/ggml/src/ggml-common.h: block_q4_K)
    const Q4KBlock = extern struct {
        d: f16,
        dmin: f16,
        scales: [12]u8,
        qs: [128]u8,
    };

    // Construct a block where dequant reduces to: out = q (no offset), for the first 32 values.
    // - d = 1.0
    // - dmin = 0.0
    // - sc = 1, m = 0 (via scales bits)
    // - qs bytes encode nibbles 0..15 repeating.
    var blk: Q4KBlock = .{
        .d = @as(f16, 1.0),
        .dmin = @as(f16, 0.0),
        .scales = [_]u8{0} ** 12,
        .qs = [_]u8{0} ** 128,
    };
    blk.scales[0] = 1; // scale0 low 6 bits => sc=1
    // scale4 low 6 bits => mbyte=0 (already 0)

    // Q4_K layout (as implemented in shader):
    // qs[0..31] low nibbles -> values 0..31
    // qs[32..63] low nibbles -> values 32..63
    // qs[0..31] high nibbles -> values 64..95
    // qs[32..63] high nibbles -> values 96..127

    // We only test 0..31, so we populate the low nibbles of the first 32 bytes.
    for (0..32) |i| {
        const val: u8 = @intCast(i % 16);
        blk.qs[i] = val; // Set low nibble, high nibble 0
    }

    // Copy block bytes into the row.
    const blk_bytes = std.mem.asBytes(&blk);
    std.debug.assert(blk_bytes.len <= host_a.len);
    @memcpy(host_a[0..blk_bytes.len], blk_bytes);

    a.data = @ptrCast(host_a.ptr);
    idx.data = @ptrCast(host_idx.ptr);

    const out = ggml.ggml_get_rows(ggml_ctx, a, idx);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Validate first 32 elements: should match q nibble values.
    for (0..32) |i| {
        const expected: f32 = @floatFromInt(i % 16);
        try std.testing.expectApproxEqAbs(expected, result[i], 1e-3);
    }
}

test "e2e: backendGraphCompute GET_ROWS q6_k dequantizes correctly (synthetic block)" {
    const allocator = std.testing.allocator;
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 1024 * 1024, .pool_allocator = null, .no_alloc = false });
    defer ggml.ggml_free(ggml_ctx);

    // Create Q6_K tensor (1 row, 256 elements = 1 block)
    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .Q6_K, 256);
    const idx = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 1);

    const host_a = try allocator.alloc(u8, a.nbytes());
    defer allocator.free(host_a);
    const host_idx = try allocator.alloc(i32, 1);
    defer allocator.free(host_idx);
    host_idx[0] = 0;

    // block_q6_K layout
    const Q6KBlock = extern struct {
        ql: [128]u8,
        qh: [64]u8,
        scales: [16]i8,
        d: f16,
    };

    var blk: Q6KBlock = .{
        .ql = [_]u8{0} ** 128,
        .qh = [_]u8{0} ** 64,
        .scales = [_]i8{1} ** 16, // scales=1
        .d = @as(f16, 1.0),
    };

    // We want value 0.5.
    // value = d * scale * (q - 32)
    // Let d = 0.5.
    // Let scale = 1.
    // We need q - 32 = 1 => q = 33.
    // 33 in binary is 100001.
    // Lower 4 bits: 0001 (1).
    // Upper 2 bits: 10 (2).

    // ql bytes:
    // Each byte stores two values (low 4 bits).
    // val 0 low: 1. val 1 low: 1.
    // byte = 1 | (1 << 4) = 0x11.
    for (0..128) |i| {
        blk.ql[i] = 0x11;
    }

    // qh bytes:
    // Each byte stores four values (high 2 bits).
    // val 0 high: 2. val 1 high: 2. val 2 high: 2. val 3 high: 2.
    // byte = 2 | (2 << 2) | (2 << 4) | (2 << 6)
    //      = 2 | 8 | 32 | 128
    //      = 0x02 | 0x08 | 0x20 | 0x80 = 0xAA.
    for (0..64) |i| {
        blk.qh[i] = 0xAA;
    }

    // scales: 16 bytes.
    // Each byte stores scales for 16 values?
    // struct block_q6_K { ... int8_t scales[QUANT_K_Q6_K/16]; ... }
    // 256 / 16 = 16 scales.
    // So each scale covers 16 values.
    // We want scale = 1.
    for (0..16) |i| {
        blk.scales[i] = 1;
    }

    // d: f16
    // We want d = 0.5.
    blk.d = @as(f16, 0.5);

    const blk_bytes = std.mem.asBytes(&blk);
    @memcpy(host_a[0..blk_bytes.len], blk_bytes);

    a.data = @ptrCast(host_a.ptr);
    idx.data = @ptrCast(host_idx.ptr);

    const out = ggml.ggml_get_rows(ggml_ctx, a, idx);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // Validate
    // We expect 0.5 because:
    // q=33, q-32=1.
    // d=0.5. scale=1.
    // value = 1 * 1 * 0.5 = 0.5.
    for (0..256) |i| {
        const expected: f32 = 0.5;
        const actual = result[i];
        if (i == 0) {
            std.debug.print("Q6_K result[0]: {d} (expected {d})\n", .{ actual, expected });
        }
        if (@abs(actual - expected) > 0.001) {
            std.debug.print("Q6_K test failure at index {}: expected {d}, got {d}\n", .{ i, expected, actual });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

test "e2e: GPU vector addition with verification" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: GPU Vector Addition Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }

    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    if (e2eVerbose()) std.debug.print("Initialized Vulkan backend\n", .{});

    // Create test tensors (16 elements)
    const tensor_a = try createTensor(allocator, .F32, .{ 16, 1, 1, 1 });
    defer allocator.destroy(tensor_a);
    const tensor_b = try createTensor(allocator, .F32, .{ 16, 1, 1, 1 });
    defer allocator.destroy(tensor_b);
    const tensor_c = try createTensor(allocator, .F32, .{ 16, 1, 1, 1 });
    defer allocator.destroy(tensor_c);

    // Fill input tensors
    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| {
        val.* = @as(f32, @floatFromInt(i + 1)); // [1, 2, 3, ..., 16]
    }
    for (host_b, 0..) |*val, i| {
        val.* = @as(f32, @floatFromInt(i * 10)); // [0, 10, 20, ..., 150]
    }

    tensor_a.data = @ptrCast(host_a.ptr);
    tensor_b.data = @ptrCast(host_b.ptr);

    if (e2eVerbose()) {
        std.debug.print("Created tensors (16 elements each)\n", .{});
        std.debug.print("  a = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ host_a[0], host_a[1], host_a[2], host_a[15] });
        std.debug.print("  b = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ host_b[0], host_b[1], host_b[2], host_b[15] });
    }

    // Upload to GPU
    _ = try buf_ctx.allocateAndUpload(tensor_a);
    _ = try buf_ctx.allocateAndUpload(tensor_b);
    _ = try buf_ctx.allocateForTensor(tensor_c);

    if (e2eVerbose()) std.debug.print("Uploaded data to GPU\n", .{});

    // Execute ADD operation on GPU
    var exec_ctx = try test_exec.TestExecutionContext.init(allocator);
    defer exec_ctx.deinit();

    try exec_ctx.executeBinaryOp(.add, tensor_a, tensor_b, tensor_c);

    if (e2eVerbose()) std.debug.print("Executed ADD shader on GPU\n", .{});

    // Read back results
    const result = try readTensorF32(tensor_c, buf_ctx);
    defer allocator.free(result);

    if (e2eVerbose()) {
        std.debug.print("Downloaded results from GPU\n", .{});
        std.debug.print("  c = [{d:.0}, {d:.0}, {d:.0}, ..., {d:.0}]\n", .{ result[0], result[1], result[2], result[15] });
    }

    // Verify all results
    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }

    if (e2eVerbose()) {
        std.debug.print("All results verified correct.\n", .{});
        std.debug.print("E2E GPU execution test PASSED\n", .{});
    }
}

test "e2e: mul_mat_vec f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (F16 weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Shape: W[K, M] * x[K, 1] = y[M, 1]
    const K: usize = 32;
    const M: usize = 16;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .F16, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    // Host data.
    const host_w = try allocator.alloc(f16, K * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.01;
    }
    // Fill W with a simple deterministic pattern.
    // Layout is contiguous with dims[0]=K (k is fastest).
    for (0..M) |m| {
        for (0..K) |k| {
            const idx: usize = m * K + k;
            const v: f32 = (@as(f32, @floatFromInt(m)) * 0.1) + (@as(f32, @floatFromInt(k)) * 0.001);
            host_w[idx] = @floatCast(v);
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    // Allocate/upload buffers.
    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference.
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const w_idx: usize = m * K + k;
            acc += @as(f32, host_w[w_idx]) * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-2);
    }
}

test "e2e: mul_mat_vec q4_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q4_K weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Q4_K block requires K multiple of 256.
    const K: usize = 256;
    const M: usize = 8;

    // W[K, M] is quantized, x[K, 1] is f32, y[M, 1] is f32.
    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q4_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 144), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q4_K`
    // (we only need the layout for test-data construction).
    const BlockQ4K = extern struct {
        d: f16,
        dmin: f16,
        scales: [12]u8,
        qs: [128]u8,
    };

    // Fill each row with a single q4_k super-block:
    // - d=1.0, dmin=0.0
    // - scales encode sc=1, m=0 for all 32-element groups
    // - qs encode 4-bit values v(k,m) = (k + m) & 0xF (so rows differ)
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ4K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        blk.dmin = @as(f16, 0.0);

        // Encode sc=1 for j=0..7, m=0 for j=0..7.
        // For j < 4: d = scales[j] & 63, m = scales[j+4] & 63.
        blk.scales[0] = 1;
        blk.scales[1] = 1;
        blk.scales[2] = 1;
        blk.scales[3] = 1;
        blk.scales[4] = 0;
        blk.scales[5] = 0;
        blk.scales[6] = 0;
        blk.scales[7] = 0;
        // For j >= 4: d/m are reconstructed from scales[8..11] and high bits of scales[0..7].
        // Keep high bits zero, and set low nibble to 1.
        blk.scales[8] = 0x01;
        blk.scales[9] = 0x01;
        blk.scales[10] = 0x01;
        blk.scales[11] = 0x01;

        // qs packs 2x 4-bit values per byte: low nibble is element, high nibble is element+32 within each 64-chunk.
        for (0..4) |chunk64| {
            for (0..32) |l| {
                const k0: usize = chunk64 * 64 + l;
                const k1: usize = chunk64 * 64 + l + 32;
                const low: u8 = @intCast((k0 + m) & 0xF);
                const high: u8 = @intCast((k1 + m) & 0xF);
                blk.qs[chunk64 * 32 + l] = low | (high << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference: because we set d=1, dmin=0, sc=1, m=0, dequant is simply v(k,m) in [0..15].
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @floatFromInt((k + m) & 0xF);
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_vec p021 f16xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (P021 F16 x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // This test is crafted to satisfy `shouldUseP021()`:
    // - s0: F16, permuted 0,2,1,3, dims (K, M, ch_x, 1)
    // - s1: F32, permuted 0,2,1,3, dims (K, 1, ch_y, 1)
    // - ch_y % ch_x == 0 (GQA ratio)
    const K: usize = 64;
    const M: usize = 128;
    const ch_x: usize = 2;
    const ch_y: usize = 4;
    try std.testing.expectEqual(@as(usize, 0), ch_y % ch_x);
    const gqa_ratio: usize = ch_y / ch_x;

    // Base layouts are contiguous and then permuted (view-only) in the graph.
    const base0 = ggml.ggml_new_tensor_4d(ggml_ctx, .F16, @intCast(K), @intCast(ch_x), @intCast(M), 1);
    const base1 = ggml.ggml_new_tensor_4d(ggml_ctx, .F32, @intCast(K), @intCast(ch_y), 1, 1);

    const s0 = ggml.ggml_permute(ggml_ctx, base0, 0, 2, 1, 3); // (K, M, ch_x, 1)
    const s1 = ggml.ggml_permute(ggml_ctx, base1, 0, 2, 1, 3); // (K, 1, ch_y, 1)

    const y = ggml.ggml_mul_mat(ggml_ctx, s0, s1);

    // Expected output layout: (M, 1, ch_y, 1)
    try std.testing.expectEqual(@as(i64, @intCast(M)), y.*.dims[0]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[1]);
    try std.testing.expectEqual(@as(i64, @intCast(ch_y)), y.*.dims[2]);
    try std.testing.expectEqual(@as(i64, 1), y.*.dims[3]);

    const host0 = try allocator.alloc(f16, K * ch_x * M);
    defer allocator.free(host0);
    const host1 = try allocator.alloc(f32, K * ch_y);
    defer allocator.free(host1);

    // Fill base0 in its original layout: (K, ch_x, M)
    // Index: k + K * (cx + ch_x * m)
    for (0..M) |m| {
        for (0..ch_x) |cx| {
            for (0..K) |k| {
                const idx: usize = k + K * (cx + ch_x * m);
                const v: f32 = (@as(f32, @floatFromInt(m)) * 0.01) + (@as(f32, @floatFromInt(cx)) * 0.1) + (@as(f32, @floatFromInt(k)) * 0.001);
                host0[idx] = @as(f16, @floatCast(v));
            }
        }
    }

    // Fill base1 in its original layout: (K, ch_y)
    for (0..ch_y) |cy| {
        for (0..K) |k| {
            const idx: usize = k + K * cy;
            host1[idx] = (@as(f32, @floatFromInt(cy)) * 0.05) + (@as(f32, @floatFromInt(k)) * 0.002);
        }
    }

    base0.data = @ptrCast(host0.ptr);
    base1.data = @ptrCast(host1.ptr);

    _ = try buf_ctx.allocateAndUpload(base0);
    _ = try buf_ctx.allocateAndUpload(base1);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference with GQA mapping: query head cy uses kv head cx = cy / gqa_ratio.
    // y dims: (M, 1, ch_y, 1) -> linear index = m + M * cy.
    for (0..ch_y) |cy| {
        const cx: usize = cy / gqa_ratio;
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const w_idx: usize = k + K * (cx + ch_x * m);
                const x_idx: usize = k + K * cy;
                const wv: f32 = @as(f32, host0[w_idx]);
                acc += wv * host1[x_idx];
            }
            const out_idx: usize = m + M * cy;
            try std.testing.expectApproxEqAbs(acc, got[out_idx], 2e-2);
        }
    }
}

test "e2e: mul_mat_vec q4_0xf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q4_0 weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Q4_0 block requires K multiple of 32.
    const K: usize = 256;
    const M: usize = 8;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q4_0, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q4_0, @intCast(K));
    try std.testing.expectEqual(@as(usize, 144), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q4_0`
    // Dequant reference: vendor/llama.cpp/ggml/src/ggml-quants.c: `dequantize_row_q4_0`
    const BlockQ40 = extern struct {
        d: f16,
        qs: [16]u8,
    };

    // Fill each row as contiguous q4_0 blocks:
    // - d=1.0
    // - nibble value n in [0..15] dequants to (n - 8) * d
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);

        const blocks_per_row: usize = K / 32;
        try std.testing.expectEqual(@as(usize, 8), blocks_per_row);

        for (0..blocks_per_row) |b| {
            const blk_bytes = row[b * @sizeOf(BlockQ40) ..][0..@sizeOf(BlockQ40)];
            var blk: *BlockQ40 = @ptrCast(@alignCast(blk_bytes.ptr));
            blk.d = @as(f16, 1.0);

            const base_k: usize = b * 32;
            for (0..16) |j| {
                const k0: usize = base_k + j;
                const k1: usize = base_k + j + 16;

                const n0: u8 = @intCast((k0 + m) & 0xF);
                const n1: u8 = @intCast((k1 + m) & 0xF);
                blk.qs[j] = n0 | (n1 << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // CPU reference: wv(k,m) = ((k+m)&0xF) - 8, with d=1.
    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @as(f32, @floatFromInt(((k + m) & 0xF))) - 8.0;
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_vec q6_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q6_K weights x F32 vec) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), 1);
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K);
    defer allocator.free(host_x);

    for (0..K) |k| {
        host_x[k] = @as(f32, @floatFromInt(k)) * 0.001;
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q6_K`
    const BlockQ6K = extern struct {
        ql: [128]u8,
        qh: [64]u8,
        scales: [16]i8,
        d: f16,
    };

    // Build a single q6_k super-block per row with:
    // - d = 1.0
    // - scales all 1
    // - encoded q values produce dequant weights wv(k,m) = ((k + m) & 0xF)
    //   (because raw = 32 + wv, and dequant subtracts 32)
    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        // Two 128-element chunks. For each l, we pack four 6-bit values into ql/qh.
        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    for (0..M) |m| {
        var acc: f32 = 0;
        for (0..K) |k| {
            const wv: f32 = @floatFromInt((k + m) & 0xF);
            acc += wv * host_x[k];
        }
        try std.testing.expectApproxEqAbs(acc, got[m], 1e-1);
    }
}

test "e2e: mul_mat_mat q6_kxf32 produces correct output" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: MUL_MAT (Q6_K weights x F32 mat) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (!backend_mod.deviceSupportsOp(0, .mul_mat)) {
        return error.SkipZigTest;
    }

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const K: usize = 256;
    const M: usize = 8;
    const N: usize = 33;

    const w = ggml.ggml_new_tensor_2d(ggml_ctx, .Q6_K, @intCast(K), @intCast(M));
    const x = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(K), @intCast(N));
    const y = ggml.ggml_mul_mat(ggml_ctx, w, x);

    const row_bytes: usize = ggml.ggml_type.row_size(.Q6_K, @intCast(K));
    try std.testing.expectEqual(@as(usize, 210), row_bytes);

    const host_w = try allocator.alloc(u8, row_bytes * M);
    defer allocator.free(host_w);
    const host_x = try allocator.alloc(f32, K * N);
    defer allocator.free(host_x);

    // x[k, n] in ggml's row-major (contiguous) tensor memory for 2d is k-fastest.
    for (0..N) |n| {
        for (0..K) |k| {
            host_x[n * K + k] = @as(f32, @floatFromInt(k)) * 0.001 + @as(f32, @floatFromInt(n)) * 0.01;
        }
    }

    // Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q6_K`
    const BlockQ6K = extern struct {
        ql: [128]u8,
        qh: [64]u8,
        scales: [16]i8,
        d: f16,
    };

    for (0..M) |m| {
        const row = host_w[m * row_bytes ..][0..row_bytes];
        @memset(row, 0);
        var blk: *BlockQ6K = @ptrCast(@alignCast(row.ptr));

        blk.d = @as(f16, 1.0);
        for (&blk.scales) |*s| s.* = 1;

        for (0..2) |chunk128| {
            const base_k: usize = chunk128 * 128;
            for (0..32) |l| {
                const k1: usize = base_k + l;
                const k2: usize = base_k + l + 32;
                const k3: usize = base_k + l + 64;
                const k4: usize = base_k + l + 96;

                const q1_raw: u8 = 32 + @as(u8, @intCast((k1 + m) & 0xF));
                const q2_raw: u8 = 32 + @as(u8, @intCast((k2 + m) & 0xF));
                const q3_raw: u8 = 32 + @as(u8, @intCast((k3 + m) & 0xF));
                const q4_raw: u8 = 32 + @as(u8, @intCast((k4 + m) & 0xF));

                const qh_byte: u8 = ((q1_raw >> 4) & 0x3) |
                    (((q2_raw >> 4) & 0x3) << 2) |
                    (((q3_raw >> 4) & 0x3) << 4) |
                    (((q4_raw >> 4) & 0x3) << 6);

                blk.qh[chunk128 * 32 + l] = qh_byte;
                blk.ql[chunk128 * 64 + l] = (q1_raw & 0xF) | ((q3_raw & 0xF) << 4);
                blk.ql[chunk128 * 64 + 32 + l] = (q2_raw & 0xF) | ((q4_raw & 0xF) << 4);
            }
        }
    }

    w.data = @ptrCast(host_w.ptr);
    x.data = @ptrCast(host_x.ptr);

    _ = try buf_ctx.allocateAndUpload(w);
    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateForTensor(y);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 128);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(y);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(y, buf_ctx);
    defer allocator.free(got);

    // y is [M, N] with m-fastest for 2d output.
    for (0..N) |n| {
        for (0..M) |m| {
            var acc: f32 = 0;
            for (0..K) |k| {
                const wv: f32 = @floatFromInt((k + m) & 0xF);
                const xv: f32 = host_x[n * K + k];
                acc += wv * xv;
            }
            const idx: usize = n * M + m;
            try std.testing.expectApproxEqAbs(acc, got[idx], 2e-1);
        }
    }
}

test "e2e: backendGraphCompute executes add graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute ADD Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    // Create a ggml context with a backing arena. ggml tensor creation requires
    // allocatable storage; `mem_size=0` with `no_alloc=true` will produce tensors
    // with null `.data` and crash during construction.
    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const out = ggml.ggml_add(ggml_ctx, a, b);

    // Fill inputs
    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    // Upload/allocate buffers for graph tensors
    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateForTensor(out);

    // Build graph
    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Run through the actual backend graph path
    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    // Read back and verify
    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute GET_ROWS handles misaligned index views" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute GET_ROWS Misaligned Index View ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // This test is specifically about descriptor offset/view handling. Keep it
    // single-device to avoid cross-device migrations affecting the buffers.
    _ = setenv("ZILLAMA_E2E_TRUE_MULTI_DEVICE", "0", 1);
    defer _ = unsetenv("ZILLAMA_E2E_TRUE_MULTI_DEVICE");

    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    // Embedding table: [cols=4, rows=8]
    const a = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, 4, 8);
    const host_a = try allocator.alloc(f32, 4 * 8);
    defer allocator.free(host_a);
    for (0..8) |r| {
        for (0..4) |c| {
            host_a[r * 4 + c] = @as(f32, @floatFromInt(r * 10 + c));
        }
    }
    a.data = @ptrCast(host_a.ptr);

    // Index base tensor: length 8, but we take a view at a misaligned offset
    // (4 bytes). This exercises the GET_ROWS scratch-copy path.
    const idx_base = ggml.ggml_new_tensor_1d(ggml_ctx, .I32, 8);
    const host_idx = try allocator.alloc(i32, 8);
    defer allocator.free(host_idx);
    @memset(host_idx, 0);
    host_idx[1] = 2; // select row 2 (but stored at offset 4 bytes)
    idx_base.data = @ptrCast(host_idx.ptr);

    const idx_view = ggml.ggml_view_1d(ggml_ctx, idx_base, 1, 4);
    const out = ggml.ggml_get_rows(ggml_ctx, a, idx_view);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(idx_base);
    _ = try buf_ctx.getOrAllocate(idx_view);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);
    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const got = try readTensorF32(out, buf_ctx);
    defer allocator.free(got);

    // CPU reference: out is the selected row (row 2).
    for (0..4) |c| {
        const expected = @as(f32, @floatFromInt(2 * 10 + c));
        try std.testing.expectApproxEqAbs(expected, got[c], 0.001);
    }
}

test "e2e: backendGraphCompute executes add graph on two devices" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute ADD Graph (Multi-Device) ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const device_count = instance.getDeviceCount();
    if (device_count < 2) {
        return error.SkipZigTest;
    }

    // Run the same small ADD graph on device 0 and device 1.
    // This validates that the backend can execute real work on both iGPU and dGPU
    // within a single process (no workload splitting yet).
    for (0..2) |device_idx| {
        const dev = device_init.getDevice(allocator, device_idx) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
        if (!buffer_context.setActiveDevice(device_idx)) return error.SkipZigTest;

        const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

        const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
        defer ggml.ggml_free(ggml_ctx);

        const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
        const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
        const out = ggml.ggml_add(ggml_ctx, a, b);

        const host_a = try allocator.alloc(f32, 16);
        defer allocator.free(host_a);
        const host_b = try allocator.alloc(f32, 16);
        defer allocator.free(host_b);

        for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
        for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
        a.data = @ptrCast(host_a.ptr);
        b.data = @ptrCast(host_b.ptr);

        _ = try buf_ctx.allocateAndUpload(a);
        _ = try buf_ctx.allocateAndUpload(b);
        _ = try buf_ctx.allocateForTensor(out);

        var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
        defer cgraph.deinit(allocator);
        try cgraph.build_forward_expand(out);

        const vk_backend = backend_mod.backendVkInit(allocator, device_idx) catch return error.SkipZigTest;
        defer backend_mod.backendVkFree(allocator, vk_backend);

        try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

        const result = try readTensorF32(out, buf_ctx);
        defer allocator.free(result);

        for (result, 0..) |val, i| {
            const expected = host_a[i] + host_b[i];
            try std.testing.expectApproxEqAbs(expected, val, 0.001);
        }
    }
}

test "e2e: backendGraphCompute migrates cross-device inputs (true multi-device)" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute Cross-Device Input Migration ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    const device_count = instance.getDeviceCount();
    if (device_count < 2) {
        return error.SkipZigTest;
    }

    // Default-on (when 2+ devices are visible) so E2E runs cover the true multi-device path.
    // Opt-out via `ZILLAMA_E2E_TRUE_MULTI_DEVICE=0`.
    if (!env.getBoolValue("ZILLAMA_E2E_TRUE_MULTI_DEVICE", true)) return error.SkipZigTest;

    // Create both device contexts.
    const dev0 = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    const dev1 = device_init.getDevice(allocator, 1) catch return error.SkipZigTest;
    buffer_context.initGlobalContext(allocator, dev0) catch return error.SkipZigTest;
    buffer_context.initGlobalContext(allocator, dev1) catch return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const out = ggml.ggml_add(ggml_ctx, a, b);

    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);

    // Allocate `a` on device 0, `b` on device 1, and `out` on device 0.
    if (!buffer_context.setActiveDevice(0)) return error.SkipZigTest;
    const buf_ctx0 = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    _ = try buf_ctx0.allocateAndUpload(a);

    if (!buffer_context.setActiveDevice(1)) return error.SkipZigTest;
    const buf_ctx1 = buffer_context.getGlobalContext() orelse return error.SkipZigTest;
    _ = try buf_ctx1.allocateAndUpload(b);

    // Sanity: verify `b` is actually present on device 1.
    {
        const b_dev1 = try readTensorF32(b, buf_ctx1);
        defer allocator.free(b_dev1);
        for (b_dev1, 0..) |val, i| {
            try std.testing.expectApproxEqAbs(host_b[i], val, 0.001);
        }
    }

    if (!buffer_context.setActiveDevice(0)) return error.SkipZigTest;
    _ = try buf_ctx0.allocateForTensor(out);

    // Ensure the initial ownership is device 1 so the backend must migrate.
    try std.testing.expectEqual(@as(?usize, 1), buffer_context.getTensorDeviceIdx(b));

    var cgraph = try ggml.ggml_cgraph.init(allocator, 32);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    // Execute the graph with a backend context bound to device 0.
    // The backend should migrate `b` from device 1 to device 0 for this node.
    const vk_backend0 = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend0);

    try backend_mod.backendGraphCompute(vk_backend0, @ptrCast(&cgraph));

    // After compute, `b` must be readable on device 0 for this node.
    // Note: ownership may remain on the original upload device (device 1) since
    // `b` is read-only input for this graph.
    {
        const b_dev0 = try readTensorF32(b, buf_ctx0);
        defer allocator.free(b_dev0);
        for (b_dev0, 0..) |val, i| {
            try std.testing.expectApproxEqAbs(host_b[i], val, 0.001);
        }
    }

    const result = try readTensorF32(out, buf_ctx0);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute executes chained add graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute Chained ADD Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const a = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const b = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const c = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const t1 = ggml.ggml_add(ggml_ctx, a, b);
    const out = ggml.ggml_add(ggml_ctx, t1, c);

    const host_a = try allocator.alloc(f32, 16);
    defer allocator.free(host_a);
    const host_b = try allocator.alloc(f32, 16);
    defer allocator.free(host_b);
    const host_c = try allocator.alloc(f32, 16);
    defer allocator.free(host_c);

    for (host_a, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i));
    for (host_b, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 2));
    for (host_c, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i * 3));
    a.data = @ptrCast(host_a.ptr);
    b.data = @ptrCast(host_b.ptr);
    c.data = @ptrCast(host_c.ptr);

    _ = try buf_ctx.allocateAndUpload(a);
    _ = try buf_ctx.allocateAndUpload(b);
    _ = try buf_ctx.allocateAndUpload(c);

    // Allocate buffers for all computed tensors in the graph.
    _ = try buf_ctx.allocateForTensor(t1);
    _ = try buf_ctx.allocateForTensor(out);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    for (result, 0..) |val, i| {
        const expected = host_a[i] + host_b[i] + host_c[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.001);
    }
}

test "e2e: backendGraphCompute executes rms_norm+mul graph" {
    if (e2eVerbose()) {
        std.debug.print("\n=== E2E: backendGraphCompute RMS_NORM+MUL Graph Test ===\n", .{});
    }

    const allocator = std.testing.allocator;

    // Initialize Vulkan instance
    instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    const buf_ctx = buffer_context.getGlobalContext() orelse return error.SkipZigTest;

    const ggml_ctx = ggml.ggml_init(allocator, .{ .mem_size = 16 * 1024 * 1024, .no_alloc = false, .pool_allocator = null }) catch return error.SkipZigTest;
    defer ggml.ggml_free(ggml_ctx);

    const x = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);
    const scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, 16);

    // Match current Vulkan fused path (push constant hard-coded epsilon).
    const eps: f32 = 1e-5;
    const rms = try ggml_ctx.rms_norm(x, eps);
    const out = ggml.ggml_mul(ggml_ctx, rms, scale);

    const host_x = try allocator.alloc(f32, 16);
    defer allocator.free(host_x);
    const host_scale = try allocator.alloc(f32, 16);
    defer allocator.free(host_scale);

    for (host_x, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i + 1));
    for (host_scale, 0..) |*val, i| val.* = 0.5 + @as(f32, @floatFromInt(i)) * 0.01;
    x.data = @ptrCast(host_x.ptr);
    scale.data = @ptrCast(host_scale.ptr);

    _ = try buf_ctx.allocateAndUpload(x);
    _ = try buf_ctx.allocateAndUpload(scale);
    _ = try buf_ctx.allocateForTensor(rms);
    _ = try buf_ctx.allocateForTensor(out);

    // Sanity-check that buffers don't alias (would explain input corruption).
    {
        const x_buf = buf_ctx.getTensorBuffer(x) orelse return error.BufferNotFound;
        const scale_buf = buf_ctx.getTensorBuffer(scale) orelse return error.BufferNotFound;
        const out_buf = buf_ctx.getTensorBuffer(out) orelse return error.BufferNotFound;
        try std.testing.expect(x_buf.buffer != out_buf.buffer);
        try std.testing.expect(scale_buf.buffer != out_buf.buffer);
    }

    // Sanity-check uploads before dispatch.
    {
        const x_uploaded = try readTensorF32(x, buf_ctx);
        defer allocator.free(x_uploaded);
        const scale_uploaded = try readTensorF32(scale, buf_ctx);
        defer allocator.free(scale_uploaded);

        for (x_uploaded, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_x[idx], val, 0.0);
        }
        for (scale_uploaded, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_scale[idx], val, 0.0);
        }
    }

    var cgraph = try ggml.ggml_cgraph.init(allocator, 64);
    defer cgraph.deinit(allocator);
    try cgraph.build_forward_expand(out);

    const vk_backend = backend_mod.backendVkInit(allocator, 0) catch return error.SkipZigTest;
    defer backend_mod.backendVkFree(allocator, vk_backend);

    try backend_mod.backendGraphCompute(vk_backend, @ptrCast(&cgraph));

    // Sanity-check that the input wasn't overwritten by a bad descriptor binding.
    {
        const x_after = try readTensorF32(x, buf_ctx);
        defer allocator.free(x_after);
        for (x_after, 0..) |val, idx| {
            try std.testing.expectApproxEqAbs(host_x[idx], val, 0.0);
        }
    }

    const result = try readTensorF32(out, buf_ctx);
    defer allocator.free(result);

    // CPU reference: out = (x / sqrt(mean(x^2) + eps)) * scale
    var sumsq: f32 = 0;
    for (host_x) |v| sumsq += v * v;
    const mean: f32 = sumsq / @as(f32, @floatFromInt(host_x.len));
    const inv: f32 = 1.0 / @sqrt(mean + eps);

    for (result, 0..) |val, i| {
        const expected = host_x[i] * inv * host_scale[i];
        try std.testing.expectApproxEqAbs(expected, val, 0.01);
    }
}
