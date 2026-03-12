// Miscellaneous Operation Implementations
//
// sum, argsort, im2col, timestep_embedding, pool, leaky_relu, rwkv, ssm, arange, fill, topk, tri, add_id
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
//
// Refactor: moved miscellaneous dispatchers from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/ops/misc.zig`
// Reason: keep `op_impl.zig` focused while extracting unrelated ops into dedicated modules.
// Diff: no functional changes; code moved and now uses `ops/helpers.zig` utilities.

const std = @import("std");
const h = @import("helpers.zig");

const graph = h.graph;
const push_constants = h.push_constants;
const OpError = h.OpError;

const toVkType = h.toVkType;
const tensorNElements = h.tensorNElements;
const getPipelineForOp = h.getPipelineForOp;
const getBufferInfo = h.getBufferInfo;
const dispatchPipeline = h.dispatchPipeline;

/// Dispatch add_id operation
pub fn dispatchAddId(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch sum/sum_rows operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_sum_rows`
pub fn dispatchSum(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get sum_rows pipeline
    const p = registry.getPipelineForOp(.sum_rows, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Push constants: vk_op_push_constants with nelements
    const ne = tensorNElements(s0);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 0,
        .param1 = 0.0,
        .param2 = 0.0,
    };

    // Dispatch
    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(dst.dims[0]), 1, 1 });
}

/// Dispatch argsort operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_argsort`
pub fn dispatchArgsort(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get argsort pipeline
    const p = registry.getPipelineForOp(.argsort, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Argsort parameters from op_params
    const order = dst.op_params[0]; // 0 = ascending, 1 = descending

    const ncols_i64 = s0.dims[0];
    const ncols: u64 = @intCast(ncols_i64);
    const nrows = tensorNElements(s0) / ncols;

    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ncols),
        .KY = @intCast(nrows),
        .param1 = @as(f32, @floatFromInt(order)),
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(nrows), 1, 1 });
}

/// Dispatch im2col operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_im2col` (line 10448)
pub fn dispatchIm2Col(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get im2col pipeline
    const p = registry.getPipelineForOp(.im2col, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Im2col parameters from op_params
    const s0_param = dst.op_params[0]; // stride x
    const s1_param = dst.op_params[1]; // stride y
    const p0 = dst.op_params[2]; // padding x
    const p1 = dst.op_params[3]; // padding y
    const d0 = dst.op_params[4]; // dilation x
    const d1 = dst.op_params[5]; // dilation y
    const is_2d = dst.op_params[6] == 1;

    _ = s0_param;
    _ = s1_param;
    _ = p0;
    _ = p1;
    _ = d0;
    _ = d1;
    _ = is_2d;

    // For now, dispatch with basic push constants
    const ne = tensorNElements(dst);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 0,
        .param1 = 0.0,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch timestep embedding
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_timestep_embedding`
pub fn dispatchTimestepEmbedding(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get timestep embedding pipeline
    const p = registry.getPipelineForOp(.timestep_embedding, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Timestep embedding parameters
    const dim = dst.op_params[0];
    const max_period = dst.op_params[1];

    const pc = push_constants.OpPushConstants{
        .KX = @intCast(dst.dims[0]),
        .KY = @intCast(dim),
        .param1 = @as(f32, @floatFromInt(max_period)),
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(dst.dims[0]), @intCast(s0.dims[0]), 1 });
}

/// Dispatch pooling operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_pool_2d`
pub fn dispatchPool(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get pool_2d pipeline
    const p = registry.getPipelineForOp(.pool_2d, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Pool parameters from op_params
    const op_type = dst.op_params[0]; // 0=max, 1=avg
    const k0 = dst.op_params[1]; // kernel width
    const k1 = dst.op_params[2]; // kernel height
    const s0_param = dst.op_params[3]; // stride x
    const s1_param = dst.op_params[4]; // stride y
    const p0 = dst.op_params[5]; // padding x
    const p1 = dst.op_params[6]; // padding y

    _ = op_type;
    _ = k0;
    _ = k1;
    _ = s0_param;
    _ = s1_param;
    _ = p0;
    _ = p1;

    const ne = tensorNElements(dst);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 0,
        .param1 = 0.0,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(dst.dims[0]), @intCast(dst.dims[1]), @intCast(dst.dims[2] * dst.dims[3]) });
}

/// Dispatch leaky ReLU
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_leaky_relu` (line 10687)
pub fn dispatchLeakyRelu(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get leaky_relu pipeline
    const p = registry.getPipelineForOp(.leaky_relu, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // Leaky ReLU negative slope from op_params
    const negative_slope = @as(f32, @bitCast(dst.op_params[0]));

    const ne = tensorNElements(s0);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 0,
        .param1 = negative_slope,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch RWKV WKV6 operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_rwkv_wkv6`
/// Note: WKV kernels are specialized for RWKV models. Returns NoPipeline if not available.
pub fn dispatchRwkvWkv6(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // RWKV WKV6 requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch RWKV WKV7 operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_rwkv_wkv7`
pub fn dispatchRwkvWkv7(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // RWKV WKV7 requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch SSM convolution
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_ssm_conv`
/// Note: SSM kernels are specialized for Mamba models. Returns NoPipeline if not available.
pub fn dispatchSsmConv(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // SSM conv requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch SSM scan
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_ssm_scan`
pub fn dispatchSsmScan(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // SSM scan requires specialized kernel - fall back if not available
    _ = ctx;
    _ = src0;
    _ = src1;
    _ = src2;
    _ = src3;
    _ = dst;
    return OpError.NoPipeline;
}

/// Dispatch arange operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_arange` (line 9720)
pub fn dispatchArange(
    ctx: *graph.GraphComputeContext,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get arange pipeline
    const p = registry.getPipelineForOp(.arange, .f32) orelse {
        return OpError.NoPipeline;
    };

    // Arange parameters: start (param1) and step (param2) from op_params
    const start = @as(f32, @bitCast(dst.op_params[0]));
    const step = @as(f32, @bitCast(dst.op_params[2]));

    const ne = tensorNElements(dst);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 1,
        .param1 = start,
        .param2 = step,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch fill operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_fill` (line 9741)
pub fn dispatchFill(
    ctx: *graph.GraphComputeContext,
    dst: *graph.GgmlTensor,
) OpError!void {
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get fill pipeline
    const p = registry.getPipelineForOp(.fill, .f32) orelse {
        return OpError.NoPipeline;
    };

    // Fill value from op_params
    const fill_value = @as(f32, @bitCast(dst.op_params[0]));

    const ne = tensorNElements(dst);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = 1,
        .param1 = fill_value,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(ne), 1, 1 });
}

/// Dispatch top-k operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_topk`
pub fn dispatchTopK(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Top-k pipeline (uses argsort internally)
    const p = registry.getPipelineForOp(.argsort, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    // K value from op_params
    const k = dst.op_params[0];

    const ncols = s0.dims[0];
    const nrows = @as(u64, @intCast(tensorNElements(s0))) / @as(u64, @intCast(ncols));

    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ncols),
        .KY = @intCast(k),
        .param1 = 0.0,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(nrows), 1, 1 });
}

/// Dispatch triangular matrix operation
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: tri shader
pub fn dispatchTri(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;
    const registry = &dev.pipeline_registry;

    // Get tri pipeline
    const p = registry.getPipelineForOp(.tri, toVkType(s0.type_)) orelse {
        return OpError.NoPipeline;
    };

    const ne = tensorNElements(s0);
    const pc = push_constants.OpPushConstants{
        .KX = @intCast(ne),
        .KY = @intCast(s0.dims[0]),
        .param1 = 0.0,
        .param2 = 0.0,
    };

    try dispatchPipeline(ctx, p, &.{
        getBufferInfo(s0, ctx.device.?),
        getBufferInfo(dst, ctx.device.?),
    }, std.mem.asBytes(&pc), .{ @intCast(s0.dims[0]), @intCast(s0.dims[1]), 1 });
}
