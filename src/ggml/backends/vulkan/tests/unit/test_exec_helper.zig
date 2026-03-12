// Test Execution Helper - Simplified interface for testing compute operations
//
// Provides a high-level API to execute single operations for testing purposes,
// without needing full graph context setup.

const std = @import("std");
const ggml = @import("../../../../ggml.zig");
const vk_mod = @import("../../core/vk.zig");
const vk = vk_mod.vk;

const device_mod = @import("../../device/device.zig");
const buffer_context = @import("../../memory/buffer_context.zig");
const buffer = @import("../../memory/buffer.zig");
const pipeline_registry = @import("../../pipeline/pipeline_registry.zig");
const context_mod = @import("../../core/context.zig");
const queue = @import("../../device/queue.zig");
const descriptor = @import("../../pipeline/descriptor.zig");
const ops = @import("../../compute/ops.zig");
const push_constants = @import("../../pipeline/push_constants.zig");
const op_impl = @import("../../compute/ops/index.zig");

fn toOpsType(t: ggml.ggml_type) ops.GgmlType {
    return switch (t) {
        .F32 => .f32,
        .F16 => .f16,
        else => .f32,
    };
}

pub const ExecutionError = error{
    DeviceNotFound,
    BufferNotFound,
    PipelineNotFound,
    ContextNotFound,
    CommandBufferFailed,
    SubmitFailed,
    InvalidTensor,
    OutOfMemory,
};

/// Simple execution context for testing
pub const TestExecutionContext = struct {
    device: *device_mod.VkDevice,
    buffer_ctx: *buffer_context.BufferContext,
    allocator: std.mem.Allocator,
    descriptor_pool: ?vk.DescriptorPool = null,
    descriptor_set_layout: ?vk.DescriptorSetLayout = null,
    command_pool: ?vk.CommandPool = null,
    owns_pipeline_registry: bool = false,

    pub fn init(allocator: std.mem.Allocator) !TestExecutionContext {
        const dev = device_mod.getDevice(0) orelse return ExecutionError.DeviceNotFound;
        const buf_ctx = buffer_context.getGlobalContext() orelse return ExecutionError.ContextNotFound;

        var ctx = TestExecutionContext{
            .device = dev,
            .buffer_ctx = buf_ctx,
            .allocator = allocator,
        };

        try ctx.ensurePipelineRegistry();

        // Create descriptor set layout for testing
        try ctx.createDescriptorSetLayout();
        try ctx.createDescriptorPool();

        return ctx;
    }

    fn ensurePipelineRegistry(self: *TestExecutionContext) !void {
        if (!self.device.pipeline_registry_initialized) {
            self.device.pipeline_registry = pipeline_registry.PipelineRegistry.init(self.device.allocator, self.device);
            try self.device.pipeline_registry.loadShaders();
            self.device.pipeline_registry_initialized = true;
            self.owns_pipeline_registry = true;
        }
    }

    pub fn deinit(self: *TestExecutionContext) void {
        if (self.device.vkd) |vkd| {
            if (self.descriptor_pool) |pool| {
                vkd.destroyDescriptorPool(self.device.device, pool, null);
            }
            if (self.descriptor_set_layout) |layout| {
                vkd.destroyDescriptorSetLayout(self.device.device, layout, null);
            }
            if (self.command_pool) |pool| {
                vkd.destroyCommandPool(self.device.device, pool, null);
            }
        }

        if (self.owns_pipeline_registry) {
            self.device.pipeline_registry.deinit();
            self.device.pipeline_registry_initialized = false;
        }
    }

    fn createDescriptorSetLayout(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        // Match vendor behavior: fixed descriptor set layout with MAX_PARAMETER_COUNT bindings.
        var bindings: [descriptor.MAX_PARAMETER_COUNT]vk.DescriptorSetLayoutBinding = undefined;
        for (0..descriptor.MAX_PARAMETER_COUNT) |i| {
            bindings[i] = .{
                .binding = @intCast(i),
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute_bit = true },
                .p_immutable_samplers = null,
            };
        }

        const layout_info = vk.DescriptorSetLayoutCreateInfo{
            .binding_count = descriptor.MAX_PARAMETER_COUNT,
            .p_bindings = &bindings,
            .flags = .{},
        };

        self.descriptor_set_layout = try vkd.createDescriptorSetLayout(self.device.device, &layout_info, null);
    }

    fn createDescriptorPool(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        const pool_size = vk.DescriptorPoolSize{
            .type = .storage_buffer,
            .descriptor_count = descriptor.MAX_PARAMETER_COUNT * 128, // Enough for multiple test runs
        };

        const pool_info = vk.DescriptorPoolCreateInfo{
            .max_sets = 32,
            .pool_size_count = 1,
            .p_pool_sizes = @ptrCast(&pool_size),
            .flags = .{ .free_descriptor_set_bit = true },
        };

        self.descriptor_pool = try vkd.createDescriptorPool(self.device.device, &pool_info, null);
    }

    fn allocateDescriptorSet(self: *TestExecutionContext) !vk.DescriptorSet {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptor_pool = self.descriptor_pool.?,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&self.descriptor_set_layout.?),
        };

        var desc_set: vk.DescriptorSet = undefined;
        try vkd.allocateDescriptorSets(self.device.device, &alloc_info, @ptrCast(&desc_set));
        return desc_set;
    }

    fn updateDescriptorSet(
        self: *TestExecutionContext,
        desc_set: vk.DescriptorSet,
        buffers: []const *buffer.VkBuffer,
    ) !void {
        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        var buffer_infos: [3]vk.DescriptorBufferInfo = undefined;
        var writes: [3]vk.WriteDescriptorSet = undefined;

        for (buffers, 0..) |buf, i| {
            if (i >= 3) break;

            buffer_infos[i] = .{
                .buffer = buf.buffer,
                .offset = 0,
                .range = buf.size,
            };

            writes[i] = .{
                .dst_set = desc_set,
                .dst_binding = @intCast(i),
                .dst_array_element = 0,
                .descriptor_count = 1,
                .descriptor_type = .storage_buffer,
                .p_image_info = undefined,
                .p_buffer_info = @ptrCast(&buffer_infos[i]),
                .p_texel_buffer_view = undefined,
            };
        }

        vkd.updateDescriptorSets(self.device.device, @intCast(buffers.len), &writes, 0, undefined);
    }

    /// Execute a simple binary operation (ADD, MUL, SUB, DIV)
    pub fn executeBinaryOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src0: *ggml.ggml_tensor_struct,
        src1: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        // Ensure all tensors have buffers
        const buf0 = self.buffer_ctx.getTensorBuffer(src0) orelse return ExecutionError.BufferNotFound;
        const buf1 = self.buffer_ctx.getTensorBuffer(src1) orelse return ExecutionError.BufferNotFound;
        const buf_dst = self.buffer_ctx.getTensorBuffer(dst) orelse return ExecutionError.BufferNotFound;

        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        // 1. Create command pool if not exists
        if (self.command_pool == null) {
            const pool_info = vk.CommandPoolCreateInfo{
                .queue_family_index = self.device.compute_queue.queue_family_index,
                .flags = .{ .reset_command_buffer_bit = true },
            };
            self.command_pool = try vkd.createCommandPool(self.device.device, &pool_info, null);
        }

        // 2. Allocate descriptor set and bind buffers
        const desc_set = try self.allocateDescriptorSet();
        const buffers = [_]*buffer.VkBuffer{ buf0, buf1, buf_dst };
        try self.updateDescriptorSet(desc_set, &buffers);

        // 3. Allocate command buffer
        const cmd_alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = self.command_pool.?,
            .level = .primary,
            .command_buffer_count = 1,
        };
        var cmd_buffer: vk.CommandBuffer = undefined;
        try vkd.allocateCommandBuffers(self.device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

        // 4. Get pipeline from registry
        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForBinaryOp(
            op,
            toOpsType(src0.type_),
            toOpsType(src1.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;

        // 5. Begin command buffer
        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit_bit = true },
            .p_inheritance_info = null,
        };
        try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

        // 6. Bind pipeline
        vkd.cmdBindPipeline(cmd_buffer, .compute, pipe.pipeline);

        // 7. Bind descriptor sets
        vkd.cmdBindDescriptorSets(
            cmd_buffer,
            .compute,
            pipe.layout,
            0,
            1,
            @ptrCast(&desc_set),
            0,
            undefined,
        );

        // 8. Push constants with tensor dimensions
        const pc = op_impl.initBinaryPushConstants(
            @ptrCast(src0),
            @ptrCast(src1),
            @ptrCast(dst),
        );
        vkd.cmdPushConstants(
            cmd_buffer,
            pipe.layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(@TypeOf(pc)),
            @ptrCast(&pc),
        );

        // 9. Calculate workgroup counts and dispatch
        const num_elements = @as(u64, @intCast(dst.dims[0])) *
            @as(u64, @intCast(dst.dims[1])) *
            @as(u64, @intCast(dst.dims[2])) *
            @as(u64, @intCast(dst.dims[3]));

        // Default workgroup size is 256 (typical for compute shaders)
        const workgroup_size: u64 = 256;
        const num_workgroups = (num_elements + workgroup_size - 1) / workgroup_size;

        vkd.cmdDispatch(
            cmd_buffer,
            @intCast(num_workgroups),
            1,
            1,
        );

        // 10. End command buffer
        try vkd.endCommandBuffer(cmd_buffer);

        // 5. Submit to queue
        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = undefined,
            .p_wait_dst_stage_mask = undefined,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buffer),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = undefined,
        };
        try vkd.queueSubmit(self.device.compute_queue.queue, 1, @ptrCast(&submit_info), .null_handle);

        // 11. Wait for completion
        try vkd.queueWaitIdle(self.device.compute_queue.queue);

        // 12. Free command buffer and descriptor set
        vkd.freeCommandBuffers(self.device.device, self.command_pool.?, 1, @ptrCast(&cmd_buffer));
        try vkd.freeDescriptorSets(self.device.device, self.descriptor_pool.?, 1, @ptrCast(&desc_set));
    }

    /// Execute a unary operation (SQR, SQRT, SIN, COS, LOG, etc.)
    pub fn executeUnaryOp(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
    ) !void {
        const buf_src = self.buffer_ctx.getTensorBuffer(src) orelse return ExecutionError.BufferNotFound;
        const buf_dst = self.buffer_ctx.getTensorBuffer(dst) orelse return ExecutionError.BufferNotFound;

        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        // Create command pool if not exists
        if (self.command_pool == null) {
            const pool_info = vk.CommandPoolCreateInfo{
                .queue_family_index = self.device.compute_queue.queue_family_index,
                .flags = .{ .reset_command_buffer_bit = true },
            };
            self.command_pool = try vkd.createCommandPool(self.device.device, &pool_info, null);
        }

        // Allocate command buffer
        const cmd_alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = self.command_pool.?,
            .level = .primary,
            .command_buffer_count = 1,
        };
        var cmd_buffer: vk.CommandBuffer = undefined;
        try vkd.allocateCommandBuffers(self.device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

        // Allocate descriptor set and bind buffers
        const desc_set = try self.allocateDescriptorSet();
        const buffers = [_]*buffer.VkBuffer{ buf_src, buf_dst, buf_dst }; // src, dst, dst (unary uses 2 buffers)
        try self.updateDescriptorSet(desc_set, &buffers);

        // Get pipeline from registry
        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForUnaryOp(
            op,
            toOpsType(src.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;

        // Begin command buffer
        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit_bit = true },
            .p_inheritance_info = null,
        };
        try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

        // Bind pipeline
        vkd.cmdBindPipeline(cmd_buffer, .compute, pipe.pipeline);

        // Bind descriptor sets
        vkd.cmdBindDescriptorSets(
            cmd_buffer,
            .compute,
            pipe.layout,
            0,
            1,
            @ptrCast(&desc_set),
            0,
            undefined,
        );

        // Push constants with tensor dimensions
        const pc = op_impl.initUnaryPushConstants(
            @ptrCast(src),
            @ptrCast(dst),
        );
        vkd.cmdPushConstants(
            cmd_buffer,
            pipe.layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(@TypeOf(pc)),
            @ptrCast(&pc),
        );

        // Calculate workgroup counts and dispatch
        const num_elements = @as(u64, @intCast(dst.dims[0])) *
            @as(u64, @intCast(dst.dims[1])) *
            @as(u64, @intCast(dst.dims[2])) *
            @as(u64, @intCast(dst.dims[3]));

        const workgroup_size: u64 = 256;
        const num_workgroups = (num_elements + workgroup_size - 1) / workgroup_size;

        vkd.cmdDispatch(
            cmd_buffer,
            @intCast(num_workgroups),
            1,
            1,
        );

        // End command buffer
        try vkd.endCommandBuffer(cmd_buffer);

        // Submit to queue
        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = undefined,
            .p_wait_dst_stage_mask = undefined,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buffer),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = undefined,
        };
        try vkd.queueSubmit(self.device.compute_queue.queue, 1, @ptrCast(&submit_info), .null_handle);

        // Wait for completion
        try vkd.queueWaitIdle(self.device.compute_queue.queue);

        // Free command buffer and descriptor set
        vkd.freeCommandBuffers(self.device.device, self.command_pool.?, 1, @ptrCast(&cmd_buffer));
        try vkd.freeDescriptorSets(self.device.device, self.descriptor_pool.?, 1, @ptrCast(&desc_set));
    }

    /// Execute a unary operation with parameters (SCALE, CLAMP, etc.)
    pub fn executeUnaryOpWithParams(
        self: *TestExecutionContext,
        op: ops.GgmlOp,
        src: *ggml.ggml_tensor_struct,
        dst: *ggml.ggml_tensor_struct,
        param1: f32,
        param2: f32,
    ) !void {
        const buf_src = self.buffer_ctx.getTensorBuffer(src) orelse return ExecutionError.BufferNotFound;
        const buf_dst = self.buffer_ctx.getTensorBuffer(dst) orelse return ExecutionError.BufferNotFound;

        const vkd = self.device.vkd orelse return ExecutionError.DeviceNotFound;

        // Create command pool if not exists
        if (self.command_pool == null) {
            const pool_info = vk.CommandPoolCreateInfo{
                .queue_family_index = self.device.compute_queue.queue_family_index,
                .flags = .{ .reset_command_buffer_bit = true },
            };
            self.command_pool = try vkd.createCommandPool(self.device.device, &pool_info, null);
        }

        // Allocate command buffer
        const cmd_alloc_info = vk.CommandBufferAllocateInfo{
            .command_pool = self.command_pool.?,
            .level = .primary,
            .command_buffer_count = 1,
        };
        var cmd_buffer: vk.CommandBuffer = undefined;
        try vkd.allocateCommandBuffers(self.device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

        // Allocate descriptor set and bind buffers
        const desc_set = try self.allocateDescriptorSet();
        const buffers = [_]*buffer.VkBuffer{ buf_src, buf_dst, buf_dst };
        try self.updateDescriptorSet(desc_set, &buffers);

        // Get pipeline from registry
        const pipe_registry = &self.device.pipeline_registry;
        const pipe = pipe_registry.getPipelineForUnaryOp(
            op,
            toOpsType(src.type_),
            toOpsType(dst.type_),
        ) orelse return ExecutionError.PipelineNotFound;

        // Begin command buffer
        const begin_info = vk.CommandBufferBeginInfo{
            .flags = .{ .one_time_submit_bit = true },
            .p_inheritance_info = null,
        };
        try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

        // Bind pipeline
        vkd.cmdBindPipeline(cmd_buffer, .compute, pipe.pipeline);

        // Bind descriptor sets
        vkd.cmdBindDescriptorSets(
            cmd_buffer,
            .compute,
            pipe.layout,
            0,
            1,
            @ptrCast(&desc_set),
            0,
            undefined,
        );

        // Push constants with custom parameters
        var pc = op_impl.initUnaryPushConstants(
            @ptrCast(src),
            @ptrCast(dst),
        );
        pc.param1 = param1;
        pc.param2 = param2;

        vkd.cmdPushConstants(
            cmd_buffer,
            pipe.layout,
            .{ .compute_bit = true },
            0,
            @sizeOf(@TypeOf(pc)),
            @ptrCast(&pc),
        );

        // Calculate workgroup counts and dispatch
        const num_elements = @as(u64, @intCast(dst.dims[0])) *
            @as(u64, @intCast(dst.dims[1])) *
            @as(u64, @intCast(dst.dims[2])) *
            @as(u64, @intCast(dst.dims[3]));

        const workgroup_size: u64 = 256;
        const num_workgroups = (num_elements + workgroup_size - 1) / workgroup_size;

        vkd.cmdDispatch(
            cmd_buffer,
            @intCast(num_workgroups),
            1,
            1,
        );

        // End command buffer
        try vkd.endCommandBuffer(cmd_buffer);

        // Submit to queue
        const submit_info = vk.SubmitInfo{
            .wait_semaphore_count = 0,
            .p_wait_semaphores = undefined,
            .p_wait_dst_stage_mask = undefined,
            .command_buffer_count = 1,
            .p_command_buffers = @ptrCast(&cmd_buffer),
            .signal_semaphore_count = 0,
            .p_signal_semaphores = undefined,
        };
        try vkd.queueSubmit(self.device.compute_queue.queue, 1, @ptrCast(&submit_info), .null_handle);

        // Wait for completion
        try vkd.queueWaitIdle(self.device.compute_queue.queue);

        // Free command buffer and descriptor set
        vkd.freeCommandBuffers(self.device.device, self.command_pool.?, 1, @ptrCast(&cmd_buffer));
        try vkd.freeDescriptorSets(self.device.device, self.descriptor_pool.?, 1, @ptrCast(&desc_set));
    }

    /// Synchronize GPU - wait for all operations to complete
    pub fn synchronize(self: *TestExecutionContext) !void {
        const vkd = self.device.vkd orelse return;
        if (self.device.compute_queue.queue != .null_handle) {
            try vkd.queueWaitIdle(self.device.compute_queue.queue);
        }
    }
};

// ============================================================================
// Minimal Compute Dispatch for Testing
// ============================================================================

/// Simple compute dispatch for testing - creates command buffer, binds pipeline,
/// dispatches compute, and waits for completion.
/// This is a simplified version for testing only - production code uses the
/// full dispatch.zig infrastructure with batching and optimization.
pub fn dispatchComputeSimple(
    device: *device_mod.VkDevice,
    allocator: std.mem.Allocator,
    pipeline_handle: vk.Pipeline,
    workgroup_count_x: u32,
    workgroup_count_y: u32,
    workgroup_count_z: u32,
) !void {
    _ = allocator;

    const vkd = device.vkd orelse return ExecutionError.DeviceNotFound;

    // 1. Create a temporary command pool
    const pool_info = vk.CommandPoolCreateInfo{
        .queue_family_index = device.compute_queue.queue_family_index,
        .flags = .{ .reset_command_buffer_bit = true },
    };
    const command_pool = try vkd.createCommandPool(device.device, &pool_info, null);
    defer vkd.destroyCommandPool(device.device, command_pool, null);

    // 2. Allocate command buffer
    const cmd_alloc_info = vk.CommandBufferAllocateInfo{
        .command_pool = command_pool,
        .level = .primary,
        .command_buffer_count = 1,
    };
    var cmd_buffer: vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(device.device, &cmd_alloc_info, @ptrCast(&cmd_buffer));

    // 3. Begin command buffer
    const begin_info = vk.CommandBufferBeginInfo{
        .flags = .{ .one_time_submit_bit = true },
        .p_inheritance_info = null,
    };
    try vkd.beginCommandBuffer(cmd_buffer, &begin_info);

    // 4. Bind compute pipeline
    vkd.cmdBindPipeline(cmd_buffer, .compute, pipeline_handle);

    // 5. TODO: Bind descriptor sets (needs descriptor set parameter)
    // 6. TODO: Push constants (needs layout and data parameter)

    // 7. Dispatch compute workgroups
    vkd.cmdDispatch(cmd_buffer, workgroup_count_x, workgroup_count_y, workgroup_count_z);

    // 8. End command buffer
    try vkd.endCommandBuffer(cmd_buffer);

    // 9. Submit to compute queue
    const submit_info = vk.SubmitInfo{
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = @ptrCast(&cmd_buffer),
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };
    try vkd.queueSubmit(device.compute_queue.queue, 1, @ptrCast(&submit_info), .null_handle);

    // 10. Wait for completion
    try vkd.queueWaitIdle(device.compute_queue.queue);

    // Free command buffer
    vkd.freeCommandBuffers(device.device, command_pool, 1, @ptrCast(&cmd_buffer));
}
