// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: struct vk_command_pool
// Refactor: Now uses vk.zig types instead of ?*anyopaque
// Diff: cmd_buffer_idx changed from C++ uint32_t to Zig u32 (matching ABI)

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

pub const VkCommandPool = struct {
    pool_handle: ?vk.CommandPool = null, // vk::CommandPool (nullable)
    cmd_buffer_idx: u32 = 0, // uint32_t in C++
    cmd_buffers: std.ArrayList(vk.CommandBuffer) = std.ArrayList(vk.CommandBuffer).empty, // std::vector<vk::CommandBuffer>
    queue_ptr: ?*VkQueue = null, // vk_queue *q in C++
    allocator: ?std.mem.Allocator = null, // For cmd_buffers allocation
    initialized: bool = false,

    pub fn init(self: *VkCommandPool, alloc: std.mem.Allocator) void {
        self.pool_handle = null;
        self.cmd_buffer_idx = 0;
        self.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
        self.allocator = alloc;
        self.initialized = true;
    }

    pub fn deinit(self: *VkCommandPool) void {
        if (self.initialized) {
            if (self.allocator) |alloc| {
                self.cmd_buffers.deinit(alloc);
                self.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
            }
            self.initialized = false;
        }
    }
};

pub fn init_command_pool(pool: *VkCommandPool, queue: *VkQueue, alloc: std.mem.Allocator) void {
    pool.pool_handle = null;
    pool.cmd_buffer_idx = 0;
    pool.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
    pool.queue_ptr = queue;
    pool.allocator = alloc;
    pool.initialized = true;
}

pub fn destroy_command_pool(pool: *VkCommandPool) void {
    if (pool.initialized) {
        if (pool.allocator) |alloc| {
            pool.cmd_buffers.deinit(alloc);
            pool.cmd_buffers = std.ArrayList(vk.CommandBuffer).empty;
        }
        pool.initialized = false;
    }
    pool.pool_handle = null;
    pool.cmd_buffer_idx = 0;
    pool.queue_ptr = null;
}

pub const VkPipelineStageFlags = u32;

pub const StageFlags = struct {
    pub const ComputeShader: VkPipelineStageFlags = 0x00000020; // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    pub const Transfer: VkPipelineStageFlags = 0x00001000; // VK_PIPELINE_STAGE_TRANSFER_BIT
    pub const ComputeAndTransfer: VkPipelineStageFlags = ComputeShader | Transfer;
};

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: struct vk_queue
// Refactor: Now uses vk.Queue from vk.zig instead of ?*anyopaque
// Diff: queue_family_index changed from C++ uint32_t to Zig u32 (matching ABI)
pub const VkQueue = struct {
    queue_family_index: u32 = 0, // uint32_t in C++
    queue: vk.Queue = .null_handle, // vk::Queue
    cmd_pool: VkCommandPool = .{},
    stage_flags: VkPipelineStageFlags = 0,
    transfer_only: bool = false,
};

pub fn init_queue(queue: *VkQueue, family_index: u32, stage_flags: VkPipelineStageFlags, transfer_only: bool) void {
    queue.queue_family_index = family_index;
    queue.queue = .null_handle;
    queue.stage_flags = stage_flags;
    queue.transfer_only = transfer_only;
    init_command_pool(&queue.cmd_pool, queue);
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_create_queue
pub fn create(queue: *VkQueue, family_index: u32, stage_flags: VkPipelineStageFlags, transfer_only: bool, handle: vk.Queue) void {
    init_queue(queue, family_index, stage_flags, transfer_only);
    queue.queue = handle;
}

pub fn set_handle(queue: *VkQueue, handle: vk.Queue) void {
    queue.queue = handle;
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: vk_queue::copyFrom
// "copy everything except the cmd_pool"
pub fn copy_from(dest: *VkQueue, src: *const VkQueue) void {
    dest.queue_family_index = src.queue_family_index;
    dest.queue = src.queue;
    dest.stage_flags = src.stage_flags;
    dest.transfer_only = src.transfer_only;
    // Note: cmd_pool is NOT copied (matches C++ copyFrom behavior)
}

pub const CleanupFrequency = 10;

pub fn cleanup_command_pool(pool: *VkCommandPool) void {
    pool.cmd_buffer_idx = 0;
}

pub fn maybe_cleanup_command_pool(pool: *VkCommandPool) void {
    if (pool.cmd_buffer_idx >= CleanupFrequency) {
        cleanup_command_pool(pool);
    }
}

// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_find_queue_family_index (lines 2179-2218)
// Finds the best queue family index matching requirements and avoiding undesired flags.
// Search strategy:
//   1. Try families with required flags, avoiding undesired ones, not compute_index
//   2. Fall back to required flags only, not compute_index
//   3. Fall back to required flags anywhere (may reuse compute queue)
//   4. Last resort: any family with required flags, ignoring min queue count
//   5. If still not found and compute_index valid, return compute_index (fallback to compute queue)
// Refactor: C++ aborts on failure, Zig returns error union. Uses vk.QueueFlags instead of custom flags.

pub const QueueFamilyError = error{
    NoSuitableQueueFamily,
};

/// Find queue family matching requirements.
/// Uses vk.QueueFamilyProperties from vulkan-zig.
pub fn find_queue_family_index(
    queue_family_props: []const vk.QueueFamilyProperties,
    required: vk.QueueFlags,
    avoid: vk.QueueFlags,
    compute_index: i32,
    min_num_queues: u32,
) QueueFamilyError!u32 {
    // Helper to check if flags contain required bits
    const hasRequired = struct {
        fn check(flags: vk.QueueFlags, req: vk.QueueFlags) bool {
            return flags.contains(req);
        }
    }.check;

    // Helper to check if flags intersect with avoid bits
    const intersectsAvoid = struct {
        fn check(flags: vk.QueueFlags, av: vk.QueueFlags) bool {
            return flags.intersect(av).toInt() != 0;
        }
    }.check;

    // Try with avoid preferences first
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            (compute_index < 0 or i != @as(usize, @intCast(compute_index))) and
            hasRequired(props.queue_flags, required) and
            !intersectsAvoid(props.queue_flags, avoid))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to only required
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            (compute_index < 0 or i != @as(usize, @intCast(compute_index))) and
            hasRequired(props.queue_flags, required))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to reusing compute queue
    for (queue_family_props, 0..) |props, i| {
        if (props.queue_count >= min_num_queues and
            hasRequired(props.queue_flags, required))
        {
            return @as(u32, @intCast(i));
        }
    }

    // Fall back to ignoring min_num_queues
    for (queue_family_props, 0..) |props, i| {
        if (hasRequired(props.queue_flags, required)) {
            return @as(u32, @intCast(i));
        }
    }

    // All commands that are allowed on a queue that supports transfer operations are also allowed
    // on a queue that supports either graphics or compute operations.
    // Thus, if the capabilities of a queue family include VK_QUEUE_GRAPHICS_BIT or VK_QUEUE_COMPUTE_BIT,
    // then reporting the VK_QUEUE_TRANSFER_BIT capability separately for that queue family is optional.
    if (compute_index >= 0) {
        return @as(u32, @intCast(compute_index));
    }

    // No suitable queue family found - C++ aborts, Zig returns error
    return QueueFamilyError.NoSuitableQueueFamily;
}
