// Pipeline Registry Module
//
// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp
// This module manages the mapping from GGML operations to Vulkan compute pipelines.
//
// Key vendor functions ported:
// - ggml_vk_create_pipeline (line 1909) - pipeline creation
// - ggml_vk_load_shaders (line 3330) - shader loading into pipelines
// - Pipeline lookup patterns in ggml_vk_build_graph (line 8500+)

const std = @import("std");
const vk_mod = @import("../core/vk.zig");
const vk = vk_mod.vk;

const ops = @import("../compute/ops.zig");
const constants = @import("../core/constants.zig");
const pipeline = @import("pipeline.zig");
const shader = @import("shader.zig");
const push_constants = @import("push_constants.zig");
const descriptor = @import("descriptor.zig");
const device_mod = @import("../device/device.zig");
const graph = @import("../compute/graph.zig");
const embedded = @import("shaders/embedded.zig");

// ============================================================================
// Pipeline Name Generation
// ============================================================================

/// Generate pipeline name for binary operations
/// Ported from vendor pattern: "add_f32_f32", "mul_f16_f32", etc.
pub fn binaryOpPipelineName(
    buf: []u8,
    op: ops.GgmlOp,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) []const u8 {
    const op_name = opToName(op);
    const src0_name = typeToName(src0_type);
    const src1_name = typeToName(src1_type);
    const dst_name = typeToName(dst_type);

    // Vendor naming uses explicit src0/src1/dst suffixes (see vendor ggml-vulkan.cpp CREATE_BINARY).
    return std.fmt.bufPrint(buf, "{s}_{s}_{s}_{s}", .{ op_name, src0_name, src1_name, dst_name }) catch "";
}

/// Generate pipeline name for unary operations
pub fn unaryOpPipelineName(
    buf: []u8,
    op: ops.GgmlOp,
    src_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) []const u8 {
    const op_name = opToName(op);
    const src_name = typeToName(src_type);
    const dst_name = typeToName(dst_type);

    if (src_type == dst_type) {
        return std.fmt.bufPrint(buf, "{s}_{s}", .{ op_name, src_name }) catch "";
    } else {
        return std.fmt.bufPrint(buf, "{s}_{s}_{s}", .{ op_name, src_name, dst_name }) catch "";
    }
}

/// Convert GGML op to shader name component
fn opToName(op: ops.GgmlOp) []const u8 {
    return switch (op) {
        .add => "add",
        .sub => "sub",
        .mul => "mul",
        .div => "div",
        .sqr => "sqr",
        .sqrt => "sqrt",
        .log => "log",
        .sin => "sin",
        .cos => "cos",
        .abs => "abs",
        .neg => "neg",
        .sgn => "sgn",
        .step => "step",
        .tanh => "tanh",
        .elu => "elu",
        .leaky_relu => "leaky_relu",
        .clamp => "clamp",
        .scale => "scale",
        .norm => "norm",
        .rms_norm => "rms_norm",
        .group_norm => "group_norm",
        .l2_norm => "l2_norm",
        .soft_max => "soft_max",
        .rope => "rope",
        .diag_mask_inf => "diag_mask_inf",
        .mul_mat => "mul_mat",
        .mul_mat_id => "mul_mat_id",
        .flash_attn_ext => "flash_attn",
        .cpy => "cpy",
        .get_rows => "get_rows",
        .set_rows => "set_rows",
        .concat => "concat",
        .repeat => "repeat",
        .pad => "pad",
        .upscale => "upscale",
        .argsort => "argsort",
        .glu => "glu",
        .timestep_embedding => "timestep_embedding",
        .im2col => "im2col",
        .pool_2d => "pool_2d",
        .unary => "unary",
        .sum => "sum",
        .sum_rows => "sum_rows",
        .arange => "arange",
        .fill => "fill",
        .tri => "tri",
        .acc => "acc",

        // Fusion operations
        .multi_add_2 => "multi_add_2",
        .multi_add_3 => "multi_add_3",
        .multi_add_4 => "multi_add_4",
        .multi_add_5 => "multi_add_5",
        .multi_add_6 => "multi_add_6",
        .multi_add_7 => "multi_add_7",
        .multi_add_8 => "multi_add_8",
        .rms_norm_mul => "rms_norm_mul",
        .rms_norm_mul_rope_norm => "rms_norm_mul_rope_norm",
        .rms_norm_mul_rope_neox => "rms_norm_mul_rope_neox",
        .rope_set_rows => "rope_set_rows",
        else => "unknown",
    };
}

/// Convert GGML type to shader name component
fn typeToName(t: ops.GgmlType) []const u8 {
    return switch (t) {
        .f32 => "f32",
        .f16 => "f16",
        .bf16 => "bf16",
        .i32 => "i32",
        .i64 => "i64",
        .i16 => "i16",
        .i8 => "i8",
        .q4_0 => "q4_0",
        .q4_1 => "q4_1",
        .q5_0 => "q5_0",
        .q5_1 => "q5_1",
        .q8_0 => "q8_0",
        .q8_1 => "q8_1",
        .q2_k => "q2_k",
        .q3_k => "q3_k",
        .q4_k => "q4_k",
        .q5_k => "q5_k",
        .q6_k => "q6_k",
        .iq4_nl => "iq4_nl",
        else => "unknown",
    };
}

fn mulMatVecPipelineName(
    buf: []u8,
    src0_type: ops.GgmlType,
    src1_type: ops.GgmlType,
    dst_type: ops.GgmlType,
) ?[]const u8 {
    // Vendor naming patterns present in vendored shader pack:
    //   mul_mat_vec_<src0>_<src1>_<dst>
    // Examples:
    //   mul_mat_vec_f16_f32_f32
    //   mul_mat_vec_q4_k_f16_f32
    //   mul_mat_vec_q4_k_q8_1_f32
    const s0 = typeToName(src0_type);
    const s1 = typeToName(src1_type);
    const sd = typeToName(dst_type);
    if (std.mem.eql(u8, s0, "unknown") or std.mem.eql(u8, s1, "unknown") or std.mem.eql(u8, sd, "unknown")) return null;
    return std.fmt.bufPrint(buf, "mul_mat_vec_{s}_{s}_{s}", .{ s0, s1, sd }) catch return null;
}

fn setRowsPipelineName(
    buf: []u8,
    dst_type: ops.GgmlType,
    idx_type: ops.GgmlType,
    rte: bool,
) ?[]const u8 {
    // Vendor naming patterns present in vendored shader pack:
    //   set_rows_<dst>_<idx>
    // Optional: _rte suffix when float controls are enabled.
    const dt = typeToName(dst_type);
    const it = typeToName(idx_type);
    if (std.mem.eql(u8, dt, "unknown") or std.mem.eql(u8, it, "unknown")) return null;
    if (rte) {
        return std.fmt.bufPrint(buf, "set_rows_{s}_{s}_rte", .{ dt, it }) catch return null;
    }
    return std.fmt.bufPrint(buf, "set_rows_{s}_{s}", .{ dt, it }) catch return null;
}

// ============================================================================
// Pipeline Registry
// ============================================================================

/// Registry for all compute pipelines used by the Vulkan backend
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: vk_device struct pipeline fields (line 955+)
pub const PipelineRegistry = struct {
    allocator: std.mem.Allocator,
    device: ?*device_mod.VkDevice,

    // Shader registry for SPIR-V bytecode
    shaders: shader.ShaderRegistry,

    // Pipeline cache for compiled pipelines
    cache: shader.PipelineCache,

    // Dynamically-created pipelines keyed by (src_type, dst_type).
    // Used for ops where we don't keep dedicated fields for every type variant.
    // Currently used for GET_ROWS.
    get_rows_dynamic: std.AutoHashMap(u64, *pipeline.VkPipeline),

    // Dynamically-created mul_mat_vec pipelines keyed by (src0_type, src1_type, dst_type).
    // Backed by vendored shader pack (mul_mat_vec_*).
    mul_mat_vec_dynamic: std.AutoHashMap(u64, *pipeline.VkPipeline),

    // Specialized mul_mat_vec pipelines for permuted 0213 layout.
    // Backed by vendored shader `mul_mat_vec_p021` with specialization constants:
    //   { BLOCK_SIZE (=local_size_x), gqa_ratio }
    mul_mat_vec_p021_dynamic: std.AutoHashMap(u32, *pipeline.VkPipeline),

    // Specialized mul_mat_vec pipelines for non-contiguous A layouts (nc).
    // Backed by vendored shader `mul_mat_vec_nc_f16_f32` for f16->f32 paths.
    mul_mat_vec_nc_dynamic: std.AutoHashMap(u64, *pipeline.VkPipeline),

    // Dynamically-created set_rows pipelines keyed by (dst_type, idx_type, rte_used).
    // Backed by vendored shader pack (set_rows_*).
    set_rows_dynamic: std.AutoHashMap(u64, *pipeline.VkPipeline),

    // Dynamically-created elementwise unary pipelines keyed by (unary_op, src_type, dst_type, rte_used).
    // Backed by vendored shader pack (e.g. relu_f16, silu_f32, exp_f16_rte).
    unary_elementwise_dynamic: std.AutoHashMap(u64, *pipeline.VkPipeline),

    // Pre-compiled pipelines for common operations
    // Binary ops
    pipeline_add_f32: ?*pipeline.VkPipeline = null,
    pipeline_add_f16: ?*pipeline.VkPipeline = null,
    pipeline_sub_f32: ?*pipeline.VkPipeline = null,
    pipeline_sub_f16: ?*pipeline.VkPipeline = null,
    pipeline_mul_f32: ?*pipeline.VkPipeline = null,
    pipeline_mul_f16: ?*pipeline.VkPipeline = null,
    pipeline_div_f32: ?*pipeline.VkPipeline = null,
    pipeline_div_f16: ?*pipeline.VkPipeline = null,

    // Unary ops
    pipeline_sqr_f32: ?*pipeline.VkPipeline = null,
    pipeline_sqrt_f32: ?*pipeline.VkPipeline = null,
    pipeline_sin_f32: ?*pipeline.VkPipeline = null,
    pipeline_cos_f32: ?*pipeline.VkPipeline = null,
    pipeline_log_f32: ?*pipeline.VkPipeline = null,
    pipeline_scale_f32: ?*pipeline.VkPipeline = null,
    pipeline_clamp_f32: ?*pipeline.VkPipeline = null,

    // Normalization ops
    pipeline_norm_f32: ?*pipeline.VkPipeline = null,
    pipeline_rms_norm_f32: ?*pipeline.VkPipeline = null,
    pipeline_group_norm_f32: ?*pipeline.VkPipeline = null,
    pipeline_l2_norm_f32: ?*pipeline.VkPipeline = null,

    // Attention ops
    pipeline_soft_max_f32: ?*pipeline.VkPipeline = null,
    pipeline_diag_mask_inf_f32: ?*pipeline.VkPipeline = null,
    // RoPE has multiple shader variants keyed by op mode.
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_load_shaders` (ROPE pipelines)
    pipeline_rope_norm_f32: ?*pipeline.VkPipeline = null,
    pipeline_rope_neox_f32: ?*pipeline.VkPipeline = null,
    pipeline_rope_multi_f32: ?*pipeline.VkPipeline = null,
    pipeline_rope_vision_f32: ?*pipeline.VkPipeline = null,

    // Matrix ops (L/M/S variants)
    pipeline_mul_mat_f32: pipeline.VkMatmulPipeline = .{},
    pipeline_mul_mat_f16: pipeline.VkMatmulPipeline = .{},
    pipeline_mul_mat_q4_0: pipeline.VkMatmulPipeline = .{},
    pipeline_mul_mat_q4_1: pipeline.VkMatmulPipeline = .{},
    pipeline_mul_mat_q8_0: pipeline.VkMatmulPipeline = .{},

    // Mul-mat variant selection thresholds.
    // FIXED: Match vendor ggml-vulkan.cpp:6369-6375 (non-coopmat2 path)
    // Vendor uses: small if m<=32||n<=32, medium if m<=64||n<=64, large otherwise
    mul_mat_threshold_l: u32 = 64,  // medium/large boundary
    mul_mat_threshold_m: u32 = 32,  // small/medium boundary
    mul_mat_thresholds_autotuned: bool = false,

    // Memory ops
    pipeline_cpy_f32_f32: ?*pipeline.VkPipeline = null,
    pipeline_cpy_f32_f16: ?*pipeline.VkPipeline = null,
    pipeline_cpy_f16_f32: ?*pipeline.VkPipeline = null,
    pipeline_cpy_f16_f16: ?*pipeline.VkPipeline = null,
    pipeline_get_rows_f32: ?*pipeline.VkPipeline = null,
    pipeline_get_rows_f16: ?*pipeline.VkPipeline = null,
    pipeline_get_rows_q4_0: ?*pipeline.VkPipeline = null,
    pipeline_concat_f32: ?*pipeline.VkPipeline = null,
    pipeline_repeat_f32: ?*pipeline.VkPipeline = null,
    pipeline_repeat_back_f32: ?*pipeline.VkPipeline = null,

    // Special ops
    pipeline_argsort_f32: ?*pipeline.VkPipeline = null,
    pipeline_leaky_relu_f32: ?*pipeline.VkPipeline = null,
    pipeline_glu_f32: ?*pipeline.VkPipeline = null,
    pipeline_timestep_embedding_f32: ?*pipeline.VkPipeline = null,
    pipeline_im2col_f32: ?*pipeline.VkPipeline = null,
    pipeline_pool_2d_f32: ?*pipeline.VkPipeline = null,

    // Flash attention
    pipeline_flash_attn_f16: ?*pipeline.VkPipeline = null,
    pipeline_flash_attn_f32: ?*pipeline.VkPipeline = null,

    // Fusion pipelines (Phase 17)
    // Multi-add fusion (2-8 inputs)
    pipeline_multi_add_2: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_3: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_4: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_5: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_6: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_7: ?*pipeline.VkPipeline = null,
    pipeline_multi_add_8: ?*pipeline.VkPipeline = null,

    // RMS normalization fusions
    pipeline_rms_norm_mul: ?*pipeline.VkPipeline = null,
    pipeline_rms_norm_mul_rope_norm: ?*pipeline.VkPipeline = null,
    pipeline_rms_norm_mul_rope_neox: ?*pipeline.VkPipeline = null,

    // ROPE fusion
    pipeline_rope_set_rows: ?*pipeline.VkPipeline = null,

    // State
    initialized: bool = false,

    pub fn init(allocator: std.mem.Allocator, dev: ?*device_mod.VkDevice) PipelineRegistry {
        return PipelineRegistry{
            .allocator = allocator,
            .device = dev,
            .shaders = shader.ShaderRegistry.init(allocator),
            .cache = shader.PipelineCache.init(allocator),
            .get_rows_dynamic = std.AutoHashMap(u64, *pipeline.VkPipeline).init(allocator),
            .mul_mat_vec_dynamic = std.AutoHashMap(u64, *pipeline.VkPipeline).init(allocator),
            .mul_mat_vec_p021_dynamic = std.AutoHashMap(u32, *pipeline.VkPipeline).init(allocator),
            .mul_mat_vec_nc_dynamic = std.AutoHashMap(u64, *pipeline.VkPipeline).init(allocator),
            .set_rows_dynamic = std.AutoHashMap(u64, *pipeline.VkPipeline).init(allocator),
            .unary_elementwise_dynamic = std.AutoHashMap(u64, *pipeline.VkPipeline).init(allocator),
        };
    }

    pub fn deinit(self: *PipelineRegistry) void {
        self.shaders.deinit();
        self.cache.deinit();

        // Destroy all allocated pipelines
        self.destroyPipelines();

        self.get_rows_dynamic.deinit();
        self.mul_mat_vec_dynamic.deinit();
        self.mul_mat_vec_p021_dynamic.deinit();
        self.mul_mat_vec_nc_dynamic.deinit();
        self.set_rows_dynamic.deinit();
        self.unary_elementwise_dynamic.deinit();
    }

    pub fn clearMulMatVecDynamic(self: *PipelineRegistry) void {
        const dev = self.device;
        var it_mm = self.mul_mat_vec_dynamic.iterator();
        while (it_mm.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.mul_mat_vec_dynamic.clearRetainingCapacity();
    }

    fn destroyPipelines(self: *PipelineRegistry) void {
        const dev = self.device;

        const destroyPipelinePtr = struct {
            fn call(self_: *PipelineRegistry, dev_: ?*device_mod.VkDevice, pp: *?*pipeline.VkPipeline) void {
                if (pp.*) |p| {
                    if (dev_) |d| {
                        pipeline.destroy_pipeline(d, p);
                    }
                    self_.allocator.destroy(p);
                    pp.* = null;
                }
            }
        }.call;

        // Destroy binary op pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_add_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_add_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_sub_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_sub_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_mul_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_mul_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_div_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_div_f16);

        // Destroy unary op pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_sqr_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_sqrt_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_sin_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_cos_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_log_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_scale_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_clamp_f32);

        // Destroy norm pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_norm_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_rms_norm_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_group_norm_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_l2_norm_f32);

        // Destroy attention pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_soft_max_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_diag_mask_inf_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_rope_norm_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_rope_neox_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_rope_multi_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_rope_vision_f32);

        // Destroy matmul pipelines (L/M/S)
        self.destroyMatmulPipelines(dev, &self.pipeline_mul_mat_f32);
        self.destroyMatmulPipelines(dev, &self.pipeline_mul_mat_f16);
        self.destroyMatmulPipelines(dev, &self.pipeline_mul_mat_q4_0);
        self.destroyMatmulPipelines(dev, &self.pipeline_mul_mat_q4_1);
        self.destroyMatmulPipelines(dev, &self.pipeline_mul_mat_q8_0);

        // Destroy memory op pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_cpy_f32_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_cpy_f32_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_cpy_f16_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_cpy_f16_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_get_rows_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_get_rows_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_get_rows_q4_0);
        destroyPipelinePtr(self, dev, &self.pipeline_concat_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_repeat_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_repeat_back_f32);

        // Destroy dynamically-created GET_ROWS pipelines.
        var it = self.get_rows_dynamic.iterator();
        while (it.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            // Names for dynamic pipelines are heap-allocated.
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.get_rows_dynamic.clearRetainingCapacity();

        // Destroy dynamically-created MUL_MAT_VEC pipelines.
        self.clearMulMatVecDynamic();

        // Destroy dynamically-created MUL_MAT_VEC_P021 pipelines.
        var it_p021 = self.mul_mat_vec_p021_dynamic.iterator();
        while (it_p021.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.mul_mat_vec_p021_dynamic.clearRetainingCapacity();

        // Destroy dynamically-created MUL_MAT_VEC_NC pipelines.
        var it_nc = self.mul_mat_vec_nc_dynamic.iterator();
        while (it_nc.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.mul_mat_vec_nc_dynamic.clearRetainingCapacity();

        // Destroy dynamically-created SET_ROWS pipelines.
        var it_sr = self.set_rows_dynamic.iterator();
        while (it_sr.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.set_rows_dynamic.clearRetainingCapacity();

        // Destroy dynamically-created elementwise UNARY pipelines.
        var it_ue = self.unary_elementwise_dynamic.iterator();
        while (it_ue.next()) |entry| {
            const p = entry.value_ptr.*;
            if (dev) |d| {
                pipeline.destroy_pipeline(d, p);
            }
            self.allocator.free(p.name);
            self.allocator.destroy(p);
        }
        self.unary_elementwise_dynamic.clearRetainingCapacity();

        // Destroy special op pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_argsort_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_leaky_relu_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_glu_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_timestep_embedding_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_im2col_f32);
        destroyPipelinePtr(self, dev, &self.pipeline_pool_2d_f32);

        // Destroy flash attention pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_flash_attn_f16);
        destroyPipelinePtr(self, dev, &self.pipeline_flash_attn_f32);

        // Destroy fusion pipelines
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_2);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_3);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_4);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_5);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_6);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_7);
        destroyPipelinePtr(self, dev, &self.pipeline_multi_add_8);
        destroyPipelinePtr(self, dev, &self.pipeline_rms_norm_mul);
        destroyPipelinePtr(self, dev, &self.pipeline_rms_norm_mul_rope_norm);
        destroyPipelinePtr(self, dev, &self.pipeline_rms_norm_mul_rope_neox);
        destroyPipelinePtr(self, dev, &self.pipeline_rope_set_rows);
    }

    fn destroyMatmulPipelines(self: *PipelineRegistry, dev: ?*device_mod.VkDevice, mp: *pipeline.VkMatmulPipeline) void {
        if (dev) |d| {
            pipeline.destroy_matmul_pipelines(d, mp, self.allocator);
            mp.* = .{};
            return;
        }

        if (mp.l) |p| self.allocator.destroy(p);
        if (mp.m) |p| self.allocator.destroy(p);
        if (mp.s) |p| self.allocator.destroy(p);
        if (mp.a_l) |p| self.allocator.destroy(p);
        if (mp.a_m) |p| self.allocator.destroy(p);
        if (mp.a_s) |p| self.allocator.destroy(p);
        mp.* = .{};
    }

    // ========================================================================
    // Pipeline Lookup Functions
    // ========================================================================

    /// Get pipeline for binary operation
    /// Ported from vendor pattern in ggml_vk_build_graph (line 8500+)
    pub fn getPipelineForBinaryOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const all_f32 = src0_type == .f32 and src1_type == .f32 and dst_type == .f32;
        const all_f16 = src0_type == .f16 and src1_type == .f16 and dst_type == .f16;

        return switch (op) {
            .add => if (all_f32) self.pipeline_add_f32 else if (all_f16) self.pipeline_add_f16 else null,
            .sub => if (all_f32) self.pipeline_sub_f32 else if (all_f16) self.pipeline_sub_f16 else null,
            .mul => if (all_f32) self.pipeline_mul_f32 else if (all_f16) self.pipeline_mul_f16 else null,
            .div => if (all_f32) self.pipeline_div_f32 else if (all_f16) self.pipeline_div_f16 else null,
            else => null,
        };
    }

    /// Get pipeline for unary operation
    pub fn getPipelineForUnaryOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        _ = dst_type;

        if (src_type != .f32) return null;

        return switch (op) {
            .sqr => self.pipeline_sqr_f32,
            .sqrt => self.pipeline_sqrt_f32,
            .sin => self.pipeline_sin_f32,
            .cos => self.pipeline_cos_f32,
            .log => self.pipeline_log_f32,
            .scale => self.pipeline_scale_f32,
            .clamp => self.pipeline_clamp_f32,
            else => null,
        };
    }

    /// Get pipeline for normalization operation
    pub fn getPipelineForNormOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        // Matches vendor Vulkan backend: norm-family ops are wired for f32->f32.
        if (src_type != .f32 or dst_type != .f32) return null;

        return switch (op) {
            .norm => self.pipeline_norm_f32,
            .rms_norm => self.pipeline_rms_norm_f32,
            .group_norm => self.pipeline_group_norm_f32,
            .l2_norm => self.pipeline_l2_norm_f32,
            else => null,
        };
    }

    /// Get pipeline for matrix multiplication
    /// Ported from vendor pattern: select L/M/S variant based on matrix dimensions
    pub fn getPipelineForMulMat(
        self: *const PipelineRegistry,
        src_type: ops.GgmlType,
        m: u32,
        n: u32,
    ) ?*pipeline.VkPipeline {
        const mp: *const pipeline.VkMatmulPipeline = switch (src_type) {
            .f32 => &self.pipeline_mul_mat_f32,
            .f16 => &self.pipeline_mul_mat_f16,
            .q4_0 => &self.pipeline_mul_mat_q4_0,
            .q4_1 => &self.pipeline_mul_mat_q4_1,
            .q8_0 => &self.pipeline_mul_mat_q8_0,
            else => return null,
        };

        // Select variant based on matrix size (thresholds may be autotuned)
        const variant = shader.selectPipelineVariant(m, n, self.mul_mat_threshold_l, self.mul_mat_threshold_m);
        return switch (variant) {
            .large => mp.l orelse mp.m orelse mp.s,
            .medium => mp.m orelse mp.s,
            .small => mp.s,
        };
    }

    /// Get (or create) a pipeline for matrix-vector multiplication.
    /// Backed by vendored shader pack (mul_mat_vec_*).
    ///
    /// Ported conceptually from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    /// `ggml_vk_get_mul_mat_vec` shader selection and creation.
    pub fn getPipelineForMulMatVec(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
        dst_type: ops.GgmlType,
        n_cols: u32,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        // Vendor creates separate pipelines per N (1..mul_mat_vec_max_cols) via specialization constants.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: "// mul mat vec"
        // (see ggml_vk_create_pipeline calls for mul_mat_vec_* passing {wg_size, rm_*, i+1}).
        if (n_cols == 0 or n_cols > ops.MUL_MAT_VEC_MAX_COLS) return null;

        const tuning = mulMatVecTuning(dev, src0_type) orelse return null;

        // Pack enum values into a stable u64 key (ggml type values are small).
        // Include n_cols: the shader uses it as a specialization constant.
        const key: u64 = (@as(u64, @intFromEnum(src0_type)) << 48) |
            (@as(u64, @intFromEnum(src1_type)) << 32) |
            (@as(u64, @intFromEnum(dst_type)) << 16) |
            @as(u64, n_cols);

        if (self.mul_mat_vec_dynamic.get(key)) |p| return p;

        var name_buf: [128]u8 = undefined;
        const base_name = mulMatVecPipelineName(name_buf[0..], src0_type, src1_type, dst_type) orelse return null;

        // Vendor selects among three SPIR-V variants for mul_mat_vec:
        //   base (SHMEM), _subgroup (HYBRID), _subgroup_no_shmem (SUBGROUP).
        //
        // Ported mapping from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
        // `shader_reduction_mode reduc = ... SUBGROUP/HYBRID/SHMEM` and the shader-pack
        // tables `arr_dmmv_*_data[reduc]`.
        //
        // When the workgroup size is exactly the (forced) subgroup size, vendor uses the
        // "SUBGROUP" reduction mode which corresponds to `_subgroup_no_shmem` (no cross-subgroup
        // accumulation needed). When the workgroup spans multiple subgroups, vendor uses the
        // "HYBRID" reduction mode which corresponds to `_subgroup`.
        //
        // In this port we mirror that selection and fall back through the available variants.
        //
        // Debug override: force the base shader to help diagnose subgroup-related correctness
        // issues on some drivers/devices.
        const force_base = (std.posix.getenv("ZILLAMA_MATVEC_FORCE_BASE") != null) or dev.force_matvec_base;
        //
        // NOTE: subgroup_buf must be declared in outer scope so shader_name remains valid.
        var subgroup_buf_primary: [192]u8 = undefined;
        var subgroup_buf_secondary: [192]u8 = undefined;
        var shader_name: []const u8 = base_name;
        if (!force_base and tuning.use_subgroup_shader) {
            // If we force a specific subgroup size, and the chosen WG size matches it,
            // prefer the no-shmem subgroup shader.
            const prefer_no_shmem = tuning.required_subgroup_size > 0 and tuning.wg_size == tuning.required_subgroup_size;
            const primary_suffix: []const u8 = if (prefer_no_shmem) "_subgroup_no_shmem" else "_subgroup";
            const secondary_suffix: []const u8 = if (prefer_no_shmem) "_subgroup" else "_subgroup_no_shmem";

            const primary_name = std.fmt.bufPrint(subgroup_buf_primary[0..], "{s}{s}", .{ base_name, primary_suffix }) catch return null;
            if (dev.getShader(primary_name) != null) {
                shader_name = primary_name;
            } else {
                const secondary_name = std.fmt.bufPrint(subgroup_buf_secondary[0..], "{s}{s}", .{ base_name, secondary_suffix }) catch return null;
                if (dev.getShader(secondary_name) != null) {
                    shader_name = secondary_name;
                } else if (std.posix.getenv("ZILLAMA_TRACE_PIPELINE_CREATION") != null) {
                    std.debug.print("debug: subgroup shaders '{s}' and '{s}' not found, falling back to '{s}'\n", .{ primary_name, secondary_name, base_name });
                }
            }
        } else if (force_base and std.posix.getenv("ZILLAMA_TRACE_PIPELINE_CREATION") != null) {
            std.debug.print("debug: forcing base matvec shader for '{s}' via ZILLAMA_MATVEC_FORCE_BASE\n", .{base_name});
        } else if (std.posix.getenv("ZILLAMA_TRACE_PIPELINE_CREATION") != null) {
            std.debug.print("debug: use_subgroup_shader=false for {s}, dev.subgroup_arithmetic={}\n", .{ base_name, dev.subgroup_arithmetic });
        }

        // Ensure the shader exists in the device registry.
        if (dev.getShader(shader_name) == null) return null;

        const name_owned = self.allocator.dupe(u8, shader_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        const wg_denoms = [3]u32{ tuning.rows_per_shader, 1, 1 };

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = @sizeOf(push_constants.MatVecPushConstants),
            // Mat-vec shaders declare 5 storage buffers (A, B, D, Fuse0, Fuse1).
            // Even when fusion is disabled via push-constant flags, the bindings
            // must be present in the descriptor set layout.
            .parameter_count = 5,
            .wg_denoms = wg_denoms,
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        // Vendor specialization constants for mul_mat_vec pipelines:
        //   { wg_size_subgroup(16), rows_per_shader, n_cols }
        if (std.posix.getenv("ZILLAMA_DEBUG_SPEC_CONST") != null) {
            std.debug.print("SPEC_CONST: Creating pipeline with wg_size={} rows_per_shader={} NUM_COLS={}\n", .{ tuning.wg_size, tuning.rows_per_shader, n_cols });
        }
        spec.appendSlice(&[_]u32{ tuning.wg_size, tuning.rows_per_shader, n_cols }) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            5,
            @sizeOf(push_constants.MatVecPushConstants),
            wg_denoms,
            spec,
            1,
            false,
            tuning.require_full_subgroups,
            tuning.required_subgroup_size,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.mul_mat_vec_dynamic.put(key, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    /// Get (or create) a pipeline for permuted-0213 matrix-vector multiplication.
    /// Backed by vendored shader `mul_mat_vec_p021`.
    ///
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    /// `pipeline_mul_mat_vec_p021_f16_f32[gqa_ratio - 1]` and `ggml_vk_mul_mat_vec_p021_f16_f32`.
    pub fn getPipelineForMulMatVecP021(
        self: *PipelineRegistry,
        gqa_ratio: u32,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;
        if (gqa_ratio == 0 or gqa_ratio > 8) return null;

        if (self.mul_mat_vec_p021_dynamic.get(gqa_ratio)) |p| return p;

        // Vendored shader pack provides an f16->f32 specialization for this path.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
        // `mul_mat_vec_p021_f16_f32`.
        // CRITICAL FIX (Bug #8): Vendor uses different shader variants based on device features:
        //   - mul_mat_vec_p021_f16_f32_subgroup_add (when subgroup_arithmetic && subgroup_require_full_support)
        //   - mul_mat_vec_p021_f16_f32 (otherwise)
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:3767-3773
        const shader_name: []const u8 = if (dev.subgroup_arithmetic and dev.subgroup_require_full_support)
            "mul_mat_vec_p021_f16_f32_subgroup_add"
        else
            "mul_mat_vec_p021_f16_f32";
        if (dev.getShader(shader_name) == null) return null;

        const name_owned = self.allocator.dupe(u8, shader_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        // Vendor uses wg_denoms {1,1,1} for p021.
        const wg_denoms = [3]u32{ 1, 1, 1 };

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = @sizeOf(push_constants.MatVecP021PushConstants),
            // mul_mat_vec_p021 declares 5 storage buffers (A, B, D, Fuse0, Fuse1).
            .parameter_count = 5,
            .wg_denoms = wg_denoms,
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        // Specialization constants:
        //  - constant_id 0: BLOCK_SIZE (= local_size_x)
        //  - constant_id 1: gqa_ratio
        // Vendor sets BLOCK_SIZE to device->subgroup_size.
        // On Intel with subgroup size control, prefer forcing 16 when available
        // (matches other mat-vec tuning paths and typically performs better).
        const max_wg: u32 = @as(u32, 1) << @intCast(dev.max_workgroup_size_log2);
        const subgroup_size: u32 = if (dev.vendor_id == constants.VK_VENDOR_ID_INTEL and
            dev.subgroup_size_control and
            dev.subgroup_min_size <= 16 and
            dev.subgroup_max_size >= 16)
            16
        else
            dev.subgroup_size;
        const block_size: u32 = @max(1, @min(max_wg, subgroup_size));
        spec.appendSlice(&[_]u32{ block_size, gqa_ratio }) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            5,
            @sizeOf(push_constants.MatVecP021PushConstants),
            wg_denoms,
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.mul_mat_vec_p021_dynamic.put(gqa_ratio, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    /// Get (or create) a pipeline for non-contiguous mat-vec (nc) specialized for f16->f32.
    /// Backed by vendored shader `mul_mat_vec_nc_f16_f32`.
    pub fn getPipelineForMulMatVecNC(
        self: *PipelineRegistry,
        src0_type: ops.GgmlType,
        src1_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        // Only support f16->f32 variant (vendor only creates this specialization)
        if (src0_type != .f16 or src1_type != .f32) return null;

        // Key by packed src types
        const key: u64 = (@as(u64, @intFromEnum(src0_type)) << 32) | (@as(u64, @intFromEnum(src1_type)));
        if (self.mul_mat_vec_nc_dynamic.get(key)) |p| return p;

        const shader_name = "mul_mat_vec_nc_f16_f32";
        if (dev.getShader(shader_name) == null) return null;

        const name_owned = self.allocator.dupe(u8, shader_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        // Vendor uses wg_denoms {1,1,1} for nc.
        const wg_denoms = [3]u32{ 1, 1, 1 };

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = @sizeOf(push_constants.MatVecNcPushConstants),
            .parameter_count = 5,
            .wg_denoms = wg_denoms,
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        // No specialization constants for nc in vendor build

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            5,
            @sizeOf(push_constants.MatVecNcPushConstants),
            wg_denoms,
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.mul_mat_vec_nc_dynamic.put(key, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    const MulMatVecTuning = struct {
        wg_size: u32,
        rows_per_shader: u32,
        require_full_subgroups: bool,
        required_subgroup_size: u32,
        use_subgroup_shader: bool,
    };

    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // "// mul mat vec" tuning (rm_stdq/rm_kq/rm_iq) and pipeline spec constants.
    fn mulMatVecTuning(dev: *const device_mod.VkDevice, src0_type: ops.GgmlType) ?MulMatVecTuning {
        var rm_stdq: u32 = 1;
        var rm_kq: u32 = 2;

        // Quant mat-vec row multiplier heuristics.
        if (dev.vendor_id == constants.VK_VENDOR_ID_AMD) {
            if (dev.architecture == .AMD_GCN) {
                rm_stdq = 2;
                rm_kq = 4;
            }
        } else if (dev.vendor_id == constants.VK_VENDOR_ID_INTEL) {
            rm_stdq = 2;
        }
        const rm_iq: u32 = 2 * rm_kq;

        // Vendor uses subgroup implementations for mat-vec when supported.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
        //   const bool use_subgroups = device->subgroup_arithmetic && device->architecture != AMD_GCN;
        const use_subgroups: bool = dev.subgroup_arithmetic and dev.architecture != .AMD_GCN;

        // Match vendor subgroup sizing behavior used for specialization constant 0.
        // Vendor uses `subgroup_size` for DMMV_WG_SIZE_SUBGROUP and `subgroup_size*4` for DMMV_WG_SIZE_LARGE.
        // For Intel with subgroup size control, vendor forces 16 if available.
        const subgroup_size: u32 = if (dev.vendor_id == constants.VK_VENDOR_ID_INTEL and dev.subgroup_size_control and dev.subgroup_min_size <= 16 and dev.subgroup_max_size >= 16)
            16
        else
            dev.subgroup_size;
        const subgroup_size16: u32 = @max(subgroup_size, 16);
        const max_wg: u32 = @as(u32, 1) << @intCast(dev.max_workgroup_size_log2);

        // If we can use subgroup-based kernels, prefer the SUBGROUP variant for correctness.
        // This mirrors vendor's DMMV_WG_SIZE_SUBGROUP choice.
        const subgroup_size_16_available: bool = (subgroup_size >= 16) or (dev.subgroup_size_control and dev.subgroup_min_size <= 16 and dev.subgroup_max_size >= 16);

        const rows_per_shader: u32 = switch (src0_type) {
            .f32 => 1,
            .f16, .bf16 => 2,

            .q4_0, .q4_1, .q5_0, .q5_1 => 2 * rm_stdq,
            .q8_0 => 1 * rm_stdq,

            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => rm_kq,

            .iq1_s, .iq1_m, .iq2_s, .iq2_xs, .iq2_xxs, .iq3_s, .iq3_xxs, .iq4_xs, .iq4_nl => rm_iq,

            else => return null,
        };

        const use_16: bool = switch (src0_type) {
            .q2_k,
            .q3_k,
            .q4_k,
            .q5_k,
            .q6_k,
            .iq1_s,
            .iq1_m,
            .iq2_s,
            .iq2_xs,
            .iq2_xxs,
            .iq3_s,
            .iq3_xxs,
            .iq4_xs,
            .iq4_nl,
            => true,
            else => false,
        };

        // Vendor uses `use_subgroups16` for K/IQ types; otherwise it falls back to SHMEM.
        const use_subgroups_for_type: bool = if (use_16) (use_subgroups and subgroup_size_16_available) else use_subgroups;

        const wg_size: u32 = if (use_subgroups_for_type)
            // DMMV_WG_SIZE_SUBGROUP
            @max(1, @min(max_wg, if (use_16) subgroup_size16 else subgroup_size))
        else
            // DMMV_WG_SIZE_LARGE (SHMEM reduction)
            @max(1, @min(max_wg, (if (use_16) subgroup_size16 else subgroup_size) * 4));

        // Force subgroup size when using subgroup kernels, matching vendor's
        // `force_subgroup_size(16)` behavior.
        const required_subgroup_size: u32 = if (use_subgroups_for_type)
            (if (use_16) subgroup_size16 else subgroup_size)
        else
            0;

        return .{
            .wg_size = wg_size,
            .rows_per_shader = rows_per_shader,
            .require_full_subgroups = use_subgroups_for_type,
            .required_subgroup_size = required_subgroup_size,
            .use_subgroup_shader = use_subgroups_for_type,
        };
    }

    /// Get pipeline for attention operations
    pub fn getPipelineForAttention(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32) return null;

        return switch (op) {
            .soft_max => self.pipeline_soft_max_f32,
            .diag_mask_inf => self.pipeline_diag_mask_inf_f32,
            else => null,
        };
    }

    /// Get pipeline for ROPE operation, selecting the correct shader variant based on mode.
    ///
    /// Ported from vendor/llama.cpp/ggml/include/ggml.h: GGML_ROPE_TYPE_* constants.
    pub fn getPipelineForRope(
        self: *const PipelineRegistry,
        mode: i32,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32) return null;

        const GGML_ROPE_TYPE_NORMAL: i32 = 0;
        const GGML_ROPE_TYPE_NEOX: i32 = 2;
        const GGML_ROPE_TYPE_MROPE: i32 = 8;
        const GGML_ROPE_TYPE_VISION: i32 = 24;

        // Prefer mode-specific variants when present.
        if (mode == GGML_ROPE_TYPE_VISION) {
            return self.pipeline_rope_vision_f32 orelse self.pipeline_rope_norm_f32;
        }
        if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
            return self.pipeline_rope_multi_f32 orelse self.pipeline_rope_norm_f32;
        }
        if ((mode & GGML_ROPE_TYPE_NEOX) != 0) {
            return self.pipeline_rope_neox_f32 orelse self.pipeline_rope_norm_f32;
        }
        if (mode == GGML_ROPE_TYPE_NORMAL) {
            return self.pipeline_rope_norm_f32;
        }

        // Fallback: treat unknown modes as NORMAL.
        return self.pipeline_rope_norm_f32;
    }

    /// Get pipeline for copy operation
    pub fn getPipelineForCopy(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        const slot: *?*pipeline.VkPipeline = if (src_type == .f32 and dst_type == .f32)
            &self.pipeline_cpy_f32_f32
        else if (src_type == .f32 and dst_type == .f16)
            &self.pipeline_cpy_f32_f16
        else if (src_type == .f16 and dst_type == .f32)
            &self.pipeline_cpy_f16_f32
        else if (src_type == .f16 and dst_type == .f16)
            &self.pipeline_cpy_f16_f16
        else
            return null;

        if (slot.*) |p| return p;

        const shader_name: []const u8 = if (src_type == .f32 and dst_type == .f32)
            "cpy_f32_f32"
        else if (src_type == .f32 and dst_type == .f16)
            "cpy_f32_f16"
        else if (src_type == .f16 and dst_type == .f32)
            "cpy_f16_f32"
        else if (src_type == .f16 and dst_type == .f16)
            "cpy_f16_f16"
        else
            return null;

        if (dev.getShader(shader_name) == null) return null;

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        p.* = pipeline.VkPipeline{
            .name = shader_name,
            .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
            .parameter_count = 2, // src0, dst
            .wg_denoms = [3]u32{ 512, 1, 1 },
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        pipeline.create_pipeline_by_name(
            dev,
            p,
            shader_name,
            2,
            @sizeOf(push_constants.OpUnaryPushConstants),
            [3]u32{ 512, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            return null;
        };

        slot.* = p;
        return p;
    }

    /// Get pipeline for get_rows operation
    pub fn getPipelineForGetRows(
        self: *PipelineRegistry,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        // Prefer existing fixed pipelines when wired.
        if (dst_type == .f16) {
            switch (src_type) {
                .f32 => if (self.pipeline_get_rows_f32) |p| return p,
                .f16 => if (self.pipeline_get_rows_f16) |p| return p,
                .q4_0 => if (self.pipeline_get_rows_q4_0) |p| return p,
                else => {},
            }
        }

        const dev = self.device orelse return null;

        var name_buf: [64]u8 = undefined;
        const shader_name = getRowsPipelineName(name_buf[0..], src_type, dst_type) orelse return null;

        // Ensure the shader exists in the device registry.
        if (dev.getShader(shader_name) == null) return null;

        const key: u64 = (@as(u64, @intFromEnum(src_type)) << 32) | @as(u64, @intFromEnum(dst_type));
        if (self.get_rows_dynamic.get(key)) |p| return p;

        const name_owned = self.allocator.dupe(u8, shader_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
            .parameter_count = 3, // src0, src1, dst
            .wg_denoms = [3]u32{ 256, 1, 1 },
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            3,
            @sizeOf(push_constants.OpBinaryPushConstants),
            [3]u32{ 256, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            // Failed to create - drop the pipeline and name.
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.get_rows_dynamic.put(key, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    /// Get pipeline for set_rows operation
    pub fn getPipelineForSetRows(
        self: *PipelineRegistry,
        dst_type: ops.GgmlType,
        idx_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        // Vendor enables *_rte variants when float controls are available.
        const use_rte = dev.float_controls_rte_fp16;

        var name_buf: [64]u8 = undefined;
        const shader_name = setRowsPipelineName(name_buf[0..], dst_type, idx_type, use_rte) orelse return null;
        if (dev.getShader(shader_name) == null) return null;

        const key: u64 = (@as(u64, @intFromEnum(dst_type)) << 32) |
            (@as(u64, @intFromEnum(idx_type)) << 1) |
            @as(u64, if (use_rte) 1 else 0);

        if (self.set_rows_dynamic.get(key)) |p| return p;

        const name_owned = self.allocator.dupe(u8, shader_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
            .parameter_count = 3, // src0, src1 (indices), dst
            .wg_denoms = [3]u32{ 256, 1, 1 },
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            3,
            @sizeOf(push_constants.OpBinaryPushConstants),
            [3]u32{ 256, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.set_rows_dynamic.put(key, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    /// Get (or create) an elementwise unary pipeline (GGML_OP_UNARY sub-ops).
    ///
    /// This is used to implement GGML_OP_UNARY sub-ops by dispatching the corresponding
    /// vendored shader (e.g. `relu_f16`, `tanh_f32`, `exp_f16_rte`).
    ///
    /// Ported conceptually from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    /// `CREATE_UNARY` shader naming and caching.
    pub fn getPipelineForUnaryElementwise(
        self: *PipelineRegistry,
        unary_op: ops.GgmlUnaryOp,
        src_type: ops.GgmlType,
        dst_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        const dev = self.device orelse return null;

        // Prefer _rte variants for f16 when supported, but fall back if shader isn't present.
        const want_rte = (src_type == .f16 or dst_type == .f16) and dev.float_controls_rte_fp16;

        var name_buf: [96]u8 = undefined;
        const op_name: []const u8 = @tagName(unary_op);
        const src_name = typeToName(src_type);
        const dst_name = typeToName(dst_type);
        const base_name: []const u8 = if (src_type == dst_type)
            (std.fmt.bufPrint(name_buf[0..], "{s}_{s}", .{ op_name, src_name }) catch return null)
        else
            (std.fmt.bufPrint(name_buf[0..], "{s}_{s}_{s}", .{ op_name, src_name, dst_name }) catch return null);

        var shader_buf: [112]u8 = undefined;
        const shader_name: []const u8 = if (want_rte)
            (std.fmt.bufPrint(shader_buf[0..], "{s}_rte", .{base_name}) catch base_name)
        else
            base_name;

        const chosen_name: []const u8 = blk: {
            if (dev.getShader(shader_name) != null) break :blk shader_name;
            if (want_rte and dev.getShader(base_name) != null) break :blk base_name;
            break :blk "";
        };
        if (chosen_name.len == 0) return null;

        const used_rte: u64 = if (want_rte and std.mem.eql(u8, chosen_name, shader_name)) 1 else 0;

        // Pack enum values into a stable u64 key.
        const key: u64 = (@as(u64, @intFromEnum(unary_op)) << 48) |
            (@as(u64, @intFromEnum(src_type)) << 32) |
            (@as(u64, @intFromEnum(dst_type)) << 16) |
            used_rte;

        if (self.unary_elementwise_dynamic.get(key)) |p| return p;

        const name_owned = self.allocator.dupe(u8, chosen_name) catch return null;
        errdefer self.allocator.free(name_owned);

        const p = self.allocator.create(pipeline.VkPipeline) catch return null;
        errdefer self.allocator.destroy(p);

        p.* = pipeline.VkPipeline{
            .name = name_owned,
            // Elementwise unary shaders use `vk_op_unary_push_constants`.
            .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
            .parameter_count = 2, // A, D
            .wg_denoms = [3]u32{ 256, 1, 1 },
            .alignment = 1,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        pipeline.create_pipeline_by_name(
            dev,
            p,
            name_owned,
            2,
            @sizeOf(push_constants.OpUnaryPushConstants),
            [3]u32{ 256, 1, 1 },
            spec,
            1,
            false,
            false,
            0,
            self.allocator,
        ) catch {
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        self.unary_elementwise_dynamic.put(key, p) catch {
            pipeline.destroy_pipeline(dev, p);
            self.allocator.destroy(p);
            self.allocator.free(name_owned);
            return null;
        };

        return p;
    }

    fn getRowsPipelineName(buf: []u8, src_type: ops.GgmlType, dst_type: ops.GgmlType) ?[]const u8 {
        // Vendor shader naming patterns present in vendored shader pack:
        // - float src:
        //     get_rows_f32
        //     get_rows_f16
        //     get_rows_f16_f32
        //     get_rows_f32_f32
        // - quant src:
        //     get_rows_q4_k
        //     get_rows_q4_k_f32
        // We select based on dst_type to avoid mismatches.
        if (dst_type == .f32) {
            return switch (src_type) {
                // `get_rows_f32` is the f32->f16 path (wired as a fixed pipeline above).
                // For f32->f32 we must use the explicit `_f32` dst variant.
                .f32 => "get_rows_f32_f32",
                .f16 => std.fmt.bufPrint(buf, "get_rows_{s}_f32", .{typeToName(src_type)}) catch return null,
                .bf16 => std.fmt.bufPrint(buf, "get_rows_{s}_f32", .{typeToName(src_type)}) catch return null,
                else => std.fmt.bufPrint(buf, "get_rows_{s}_f32", .{typeToName(src_type)}) catch return null,
            };
        }

        // Default to non-_f32 variant.
        return switch (src_type) {
            .f32 => "get_rows_f32",
            .f16 => "get_rows_f16",
            .bf16 => "get_rows_bf16",
            else => std.fmt.bufPrint(buf, "get_rows_{s}", .{typeToName(src_type)}) catch return null,
        };
    }

    /// Get pipeline for flash attention
    pub fn getPipelineForFlashAttn(
        self: *const PipelineRegistry,
        kv_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        return switch (kv_type) {
            .f16 => self.pipeline_flash_attn_f16,
            .f32 => self.pipeline_flash_attn_f32,
            else => null,
        };
    }

    /// Get pipeline for general operation (fallback)
    pub fn getPipelineForOp(
        self: *const PipelineRegistry,
        op: ops.GgmlOp,
        src_type: ops.GgmlType,
    ) ?*pipeline.VkPipeline {
        if (src_type != .f32) return null;

        return switch (op) {
            .concat => self.pipeline_concat_f32,
            .repeat => self.pipeline_repeat_f32,
            .repeat_back => self.pipeline_repeat_back_f32,
            .argsort => self.pipeline_argsort_f32,
            .leaky_relu => self.pipeline_leaky_relu_f32,
            .glu => self.pipeline_glu_f32,
            .timestep_embedding => self.pipeline_timestep_embedding_f32,
            .im2col => self.pipeline_im2col_f32,
            .pool_2d => self.pipeline_pool_2d_f32,
            else => null,
        };
    }

    // ========================================================================
    // Pipeline Loading
    // ========================================================================

    /// Load all shaders and create pipelines
    /// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_load_shaders (line 2718)
    ///
    /// This function initializes all compute pipelines from SPIR-V shader bytecode.
    /// The shaders can be:
    /// 1. Embedded at compile time (preferred for production)
    /// 2. Loaded from disk at runtime (for development/testing)
    /// 3. Registered dynamically via the shader registry
    ///
    /// Pipeline creation follows the vendor pattern:
    /// - Subgroup size calculation based on GPU architecture
    /// - Warptile specialization constants for matmul variants
    /// - L/M/S pipeline variants for different problem sizes
    pub fn loadShaders(self: *PipelineRegistry) !void {
        if (self.initialized) return;

        const dev = self.device orelse {
            std.log.warn("loadShaders: No device set, cannot load pipelines", .{});
            self.initialized = true;
            return;
        };

        const vkd = dev.vkd orelse {
            std.log.warn("loadShaders: No device wrapper, cannot load pipelines", .{});
            self.initialized = true;
            return;
        };

        // Ported from vendor: subgroup size calculations (line 2723-2731)
        // Some shaders have minimum subgroup size requirements
        const base_subgroup_size = dev.subgroup_size;
        const subgroup_size_8 = @max(base_subgroup_size, 8);
        const subgroup_size_16 = @max(base_subgroup_size, 16);
        const subgroup_size_32 = @max(base_subgroup_size, 32);

        // Intel-specific subgroup handling (vendor line 2728)
        const mul_mat_subgroup_size = if (dev.vendor_id == 0x8086 and dev.subgroup_size_control)
            dev.subgroup_min_size
        else
            base_subgroup_size;

        _ = subgroup_size_8;
        _ = subgroup_size_16;
        _ = subgroup_size_32;
        _ = mul_mat_subgroup_size;

        // Ported from vendor: alignment values (line 2787-2789)
        const l_align: u32 = 128;
        const m_align: u32 = 64;
        const s_align: u32 = 32;

        // Ported from vendor: workgroup denominators (line 2783-2785)
        const l_wg_denoms = [3]u32{ 128, 128, 1 };
        const m_wg_denoms = [3]u32{ 64, 64, 1 };
        const s_wg_denoms = [3]u32{ 32, 32, 1 };

        // =====================================================================
        // Load Embedded Shaders
        // =====================================================================
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_load_shaders
        // Load shaders from embedded SPIR-V bytecode compiled at build time.

        var loaded_count: usize = 0;

        // Load add_f32 shader
        if (embedded.getShader("add_f32")) |shader_data| {
            self.pipeline_add_f32 = self.allocator.create(pipeline.VkPipeline) catch null;
            if (self.pipeline_add_f32) |p| {
                p.* = pipeline.VkPipeline{
                    .name = "add_f32",
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 3, // A, B, D buffers
                    .wg_denoms = [3]u32{ 256, 1, 1 },
                    .alignment = 1,
                };
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                pipeline.create_pipeline_from_shader(
                    dev,
                    p,
                    "add_f32",
                    sd,
                    3,
                    @sizeOf(push_constants.OpBinaryPushConstants),
                    [3]u32{ 256, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create add_f32 pipeline: {}", .{err});
                    self.allocator.destroy(p);
                    self.pipeline_add_f32 = null;
                };
                if (self.pipeline_add_f32 != null) loaded_count += 1;
            }
        }

        // Load scale_f32 shader
        if (embedded.getShader("scale_f32")) |shader_data| {
            self.pipeline_scale_f32 = self.allocator.create(pipeline.VkPipeline) catch null;
            if (self.pipeline_scale_f32) |p| {
                p.* = pipeline.VkPipeline{
                    .name = "scale_f32",
                    .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                    .parameter_count = 2, // A, D buffers
                    .wg_denoms = [3]u32{ 256, 1, 1 },
                    .alignment = 1,
                };
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                pipeline.create_pipeline_from_shader(
                    dev,
                    p,
                    "scale_f32",
                    sd,
                    2,
                    @sizeOf(push_constants.OpUnaryPushConstants),
                    [3]u32{ 256, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create scale_f32 pipeline: {}", .{err});
                    self.allocator.destroy(p);
                    self.pipeline_scale_f32 = null;
                };
                if (self.pipeline_scale_f32 != null) loaded_count += 1;
            }
        }

        // Load clamp_f32 shader
        if (embedded.getShader("clamp_f32")) |shader_data| {
            self.pipeline_clamp_f32 = self.allocator.create(pipeline.VkPipeline) catch null;
            if (self.pipeline_clamp_f32) |p| {
                p.* = pipeline.VkPipeline{
                    .name = "clamp_f32",
                    .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                    .parameter_count = 2, // A, D buffers
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                pipeline.create_pipeline_from_shader(
                    dev,
                    p,
                    "clamp_f32",
                    sd,
                    2,
                    @sizeOf(push_constants.OpUnaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create clamp_f32 pipeline: {}", .{err});
                    self.allocator.destroy(p);
                    self.pipeline_clamp_f32 = null;
                };
                if (self.pipeline_clamp_f32 != null) loaded_count += 1;
            }
        }

        // =====================================================================
        // Load Fusion Shaders
        // =====================================================================
        // Ported from vendor/llama.cpp multi-add and RMS fusion patterns
        std.log.debug("Loading fusion pipelines...", .{});

        // Multi-add fusion variants (2-8 inputs)
        const multi_add_names = [_][]const u8{
            "multi_add_f32_2",
            "multi_add_f32_3",
            "multi_add_f32_4",
            "multi_add_f32_5",
            "multi_add_f32_6",
            "multi_add_f32_7",
            "multi_add_f32_8",
        };
        for (multi_add_names, 0..) |shader_name, idx| {
            const num_inputs: u32 = @intCast(idx + 2);
            if (embedded.getShader(shader_name)) |shader_data| {
                const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch {
                    std.log.warn("Failed to allocate pipeline '{s}'", .{shader_name});
                    continue;
                };
                errdefer self.allocator.destroy(pipeline_ptr);

                // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
                // `ggml_vk_load_shaders` multi_add block (around the ggml_vk_create_pipeline2 calls).
                // - MAX_PARAMETER_COUNT descriptor bindings
                // - push constants: vk_op_multi_add_push_constants
                // - wg_denoms: {512, 1, 1}
                // - specialization constant (constant_id=0): num_srcs = num_inputs + 1
                pipeline_ptr.* = pipeline.VkPipeline{
                    .name = shader_name,
                    .push_constant_size = @sizeOf(push_constants.OpMultiAddPushConstants),
                    .parameter_count = descriptor.MAX_PARAMETER_COUNT,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                const num_srcs: u32 = num_inputs + 1;
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(num_srcs) catch {
                    std.log.warn("Failed to build specialization constants for {s}", .{shader_name});
                    continue;
                };

                const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                pipeline.create_pipeline_from_shader(
                    dev,
                    pipeline_ptr,
                    shader_name,
                    sd,
                    descriptor.MAX_PARAMETER_COUNT,
                    @sizeOf(push_constants.OpMultiAddPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create {s} pipeline: {}", .{ shader_name, err });
                    continue;
                };

                switch (num_inputs) {
                    2 => self.pipeline_multi_add_2 = pipeline_ptr,
                    3 => self.pipeline_multi_add_3 = pipeline_ptr,
                    4 => self.pipeline_multi_add_4 = pipeline_ptr,
                    5 => self.pipeline_multi_add_5 = pipeline_ptr,
                    6 => self.pipeline_multi_add_6 = pipeline_ptr,
                    7 => self.pipeline_multi_add_7 = pipeline_ptr,
                    8 => self.pipeline_multi_add_8 = pipeline_ptr,
                    else => {
                        std.log.warn("Unexpected multi_add input count: {}", .{num_inputs});
                        continue;
                    },
                }

                loaded_count += 1;
            }
        }

        // RMS norm + mul fusion
        if (embedded.getShader("rms_norm_mul_f32")) |shader_data| {
            const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch null;
            if (pipeline_ptr) |p| {
                // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
                // ggml_vk_create_pipeline(..., "rms_norm_mul_f32", ..., 4, sizeof(vk_op_binary_push_constants), {1,1,1}, {0,1}, ...)
                p.* = pipeline.VkPipeline{
                    .name = "rms_norm_mul_f32",
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 4,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var created_ok = true;
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                spec.appendSlice(&[_]u32{ 0, 1 }) catch {
                    std.log.warn("Failed to build specialization constants for rms_norm_mul_f32", .{});
                    created_ok = false;
                };

                if (created_ok) {
                    const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                    pipeline.create_pipeline_from_shader(
                        dev,
                        p,
                        "rms_norm_mul_f32",
                        sd,
                        4,
                        @sizeOf(push_constants.OpBinaryPushConstants),
                        [3]u32{ 1, 1, 1 },
                        spec,
                        1,
                        true,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create rms_norm_mul_f32 pipeline: {}", .{err});
                        created_ok = false;
                    };
                }

                if (created_ok) {
                    self.pipeline_rms_norm_mul = p;
                    loaded_count += 1;
                } else {
                    self.allocator.destroy(p);
                }
            }
        }

        // RMS + mul + ROPE fusion (normal mode)
        if (embedded.getShader("rms_norm_mul_rope_f32_f32")) |shader_data| {
            const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch null;
            if (pipeline_ptr) |p| {
                // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
                // ggml_vk_create_pipeline(..., "rms_norm_mul_rope_f32_f32", ..., 7, sizeof(vk_op_rms_norm_mul_rope_push_constants), {1,1,1}, {0,1}, ...)
                p.* = pipeline.VkPipeline{
                    .name = "rms_norm_mul_rope_f32_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
                    .parameter_count = 7,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var created_ok = true;
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.appendSlice(&[_]u32{ 0, 1 }) catch {
                    std.log.warn("Failed to build specialization constants for rms_norm_mul_rope_f32_f32", .{});
                    created_ok = false;
                };

                if (created_ok) {
                    const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                    pipeline.create_pipeline_from_shader(
                        dev,
                        p,
                        "rms_norm_mul_rope_f32_f32",
                        sd,
                        7,
                        @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
                        [3]u32{ 1, 1, 1 },
                        spec,
                        1,
                        true,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create rms_norm_mul_rope_f32_f32 pipeline: {}", .{err});
                        created_ok = false;
                    };
                }

                if (created_ok) {
                    self.pipeline_rms_norm_mul_rope_norm = p;
                    loaded_count += 1;
                } else {
                    self.allocator.destroy(p);
                }
            }
        }

        // RMS + mul + ROPE fusion (neox mode)
        if (embedded.getShader("rms_norm_mul_rope_neox_f32")) |shader_data| {
            const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch null;
            if (pipeline_ptr) |p| {
                p.* = pipeline.VkPipeline{
                    .name = "rms_norm_mul_rope_neox_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
                    .parameter_count = 7,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var created_ok = true;
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.appendSlice(&[_]u32{ 0, 1 }) catch {
                    std.log.warn("Failed to build specialization constants for rms_norm_mul_rope_neox_f32", .{});
                    created_ok = false;
                };

                if (created_ok) {
                    const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                    pipeline.create_pipeline_from_shader(
                        dev,
                        p,
                        "rms_norm_mul_rope_neox_f32",
                        sd,
                        7,
                        @sizeOf(push_constants.OpRmsNormMulRopePushConstants),
                        [3]u32{ 1, 1, 1 },
                        spec,
                        1,
                        true,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create rms_norm_mul_rope_neox_f32 pipeline: {}", .{err});
                        created_ok = false;
                    };
                }

                if (created_ok) {
                    self.pipeline_rms_norm_mul_rope_neox = p;
                    loaded_count += 1;
                } else {
                    self.allocator.destroy(p);
                }
            }
        }

        // ROPE + set_rows fusion
        if (embedded.getShader("rope_set_rows_f32")) |shader_data| {
            const pipeline_ptr = self.allocator.create(pipeline.VkPipeline) catch null;
            if (pipeline_ptr) |p| {
                // Matches vendor rope_head.glsl binding layout (0..4) and workgroup mapping.
                p.* = pipeline.VkPipeline{
                    .name = "rope_set_rows_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
                    .parameter_count = 5,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var created_ok = true;
                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                const sd = shader.ShaderData{ .name = shader_data.name, .data = shader_data.data, .entrypoint = shader_data.entrypoint };
                pipeline.create_pipeline_from_shader(
                    dev,
                    p,
                    "rope_set_rows_f32",
                    sd,
                    5,
                    @sizeOf(push_constants.OpRopePushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rope_set_rows_f32 pipeline: {}", .{err});
                    created_ok = false;
                };

                if (created_ok) {
                    self.pipeline_rope_set_rows = p;
                    loaded_count += 1;
                } else {
                    self.allocator.destroy(p);
                }
            }
        }

        // =====================================================================
        // Load Vendored Shaders (optional)
        // =====================================================================
        // If the runtime vendored shader registry is available, wire up ROPE.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
        // `ggml_vk_load_shaders` rope pipelines (around line 3999)
        if (self.pipeline_rope_norm_f32 == null and dev.getShader("rope_norm_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "rope_norm_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
                    .parameter_count = 5,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "rope_norm_f32",
                    5,
                    @sizeOf(push_constants.OpRopePushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rope_norm_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_rope_norm_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_rope_neox_f32 == null and dev.getShader("rope_neox_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "rope_neox_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
                    .parameter_count = 5,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "rope_neox_f32",
                    5,
                    @sizeOf(push_constants.OpRopePushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rope_neox_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_rope_neox_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_rope_multi_f32 == null and dev.getShader("rope_multi_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "rope_multi_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
                    .parameter_count = 5,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "rope_multi_f32",
                    5,
                    @sizeOf(push_constants.OpRopePushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rope_multi_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_rope_multi_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_rope_vision_f32 == null and dev.getShader("rope_vision_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "rope_vision_f32",
                    .push_constant_size = @sizeOf(push_constants.OpRopePushConstants),
                    .parameter_count = 5,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "rope_vision_f32",
                    5,
                    @sizeOf(push_constants.OpRopePushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rope_vision_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_rope_vision_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // =====================================================================
        // Load Core Ops from Vendored Shaders (recommended for development)
        // =====================================================================
        // Many ops are not embedded yet. Prefer loading from the device shader
        // registry (compiled SPIR-V pack) when available.

        // Binary ops (mul/sub/div): load from vendored shader pack when not embedded.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: CREATE_BINARY(mul/sub/div)
        const mul_f32_name: []const u8 = if (dev.float_controls_rte_fp16) "mul_f32_f32_f32_rte" else "mul_f32_f32_f32";
        const sub_f32_name: []const u8 = if (dev.float_controls_rte_fp16) "sub_f32_f32_f32_rte" else "sub_f32_f32_f32";
        const div_f32_name: []const u8 = if (dev.float_controls_rte_fp16) "div_f32_f32_f32_rte" else "div_f32_f32_f32";

        if (self.pipeline_mul_f32 == null and dev.getShader(mul_f32_name) != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = mul_f32_name,
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                // spec constant: repeat=0
                spec.append(0) catch {};

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    mul_f32_name,
                    3,
                    @sizeOf(push_constants.OpBinaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ mul_f32_name, err });
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_sub_f32 == null and dev.getShader(sub_f32_name) != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = sub_f32_name,
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(0) catch {};

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    sub_f32_name,
                    3,
                    @sizeOf(push_constants.OpBinaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ sub_f32_name, err });
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_sub_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_div_f32 == null and dev.getShader(div_f32_name) != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = div_f32_name,
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(0) catch {};

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    div_f32_name,
                    3,
                    @sizeOf(push_constants.OpBinaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ div_f32_name, err });
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_div_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // Repeat ops (repeat/repeat_back): load from vendored shader pack.
        // Ported conceptually from vendor ggml-vulkan.cpp CREATE_UNARY(repeat/repeat_back).
        if (self.pipeline_repeat_f32 == null and dev.getShader("repeat_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "repeat_f32",
                    .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(0) catch {};

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "repeat_f32",
                    2,
                    @sizeOf(push_constants.OpUnaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create repeat_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_repeat_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (self.pipeline_repeat_back_f32 == null and dev.getShader("repeat_back_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "repeat_back_f32",
                    .push_constant_size = @sizeOf(push_constants.OpUnaryPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 512, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(0) catch {};

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "repeat_back_f32",
                    2,
                    @sizeOf(push_constants.OpUnaryPushConstants),
                    [3]u32{ 512, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create repeat_back_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_repeat_back_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        if (dev.fp16) {
            const mul_f16_name: []const u8 = if (dev.float_controls_rte_fp16) "mul_f16_f16_f16_rte" else "mul_f16_f16_f16";
            const sub_f16_name: []const u8 = if (dev.float_controls_rte_fp16) "sub_f16_f16_f16_rte" else "sub_f16_f16_f16";
            const div_f16_name: []const u8 = if (dev.float_controls_rte_fp16) "div_f16_f16_f16_rte" else "div_f16_f16_f16";

            if (self.pipeline_mul_f16 == null and dev.getShader(mul_f16_name) != null) {
                const p = self.allocator.create(pipeline.VkPipeline) catch null;
                if (p) |pipe_ptr| {
                    pipe_ptr.* = pipeline.VkPipeline{
                        .name = mul_f16_name,
                        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                        .parameter_count = 3,
                        .wg_denoms = [3]u32{ 512, 1, 1 },
                        .alignment = 1,
                    };

                    var spec = shader.SpecializationConstants.init(self.allocator);
                    defer spec.deinit();
                    spec.append(0) catch {};

                    pipeline.create_pipeline_by_name(
                        dev,
                        pipe_ptr,
                        mul_f16_name,
                        3,
                        @sizeOf(push_constants.OpBinaryPushConstants),
                        [3]u32{ 512, 1, 1 },
                        spec,
                        1,
                        false,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ mul_f16_name, err });
                        self.allocator.destroy(pipe_ptr);
                    };

                    if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                        self.pipeline_mul_f16 = pipe_ptr;
                        loaded_count += 1;
                    }
                }
            }

            if (self.pipeline_sub_f16 == null and dev.getShader(sub_f16_name) != null) {
                const p = self.allocator.create(pipeline.VkPipeline) catch null;
                if (p) |pipe_ptr| {
                    pipe_ptr.* = pipeline.VkPipeline{
                        .name = sub_f16_name,
                        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                        .parameter_count = 3,
                        .wg_denoms = [3]u32{ 512, 1, 1 },
                        .alignment = 1,
                    };

                    var spec = shader.SpecializationConstants.init(self.allocator);
                    defer spec.deinit();
                    spec.append(0) catch {};

                    pipeline.create_pipeline_by_name(
                        dev,
                        pipe_ptr,
                        sub_f16_name,
                        3,
                        @sizeOf(push_constants.OpBinaryPushConstants),
                        [3]u32{ 512, 1, 1 },
                        spec,
                        1,
                        false,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ sub_f16_name, err });
                        self.allocator.destroy(pipe_ptr);
                    };

                    if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                        self.pipeline_sub_f16 = pipe_ptr;
                        loaded_count += 1;
                    }
                }
            }

            if (self.pipeline_div_f16 == null and dev.getShader(div_f16_name) != null) {
                const p = self.allocator.create(pipeline.VkPipeline) catch null;
                if (p) |pipe_ptr| {
                    pipe_ptr.* = pipeline.VkPipeline{
                        .name = div_f16_name,
                        .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                        .parameter_count = 3,
                        .wg_denoms = [3]u32{ 512, 1, 1 },
                        .alignment = 1,
                    };

                    var spec = shader.SpecializationConstants.init(self.allocator);
                    defer spec.deinit();
                    spec.append(0) catch {};

                    pipeline.create_pipeline_by_name(
                        dev,
                        pipe_ptr,
                        div_f16_name,
                        3,
                        @sizeOf(push_constants.OpBinaryPushConstants),
                        [3]u32{ 512, 1, 1 },
                        spec,
                        1,
                        false,
                        false,
                        0,
                        self.allocator,
                    ) catch |err| {
                        std.log.warn("Failed to create {s} pipeline from vendored shaders: {}", .{ div_f16_name, err });
                        self.allocator.destroy(pipe_ptr);
                    };

                    if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                        self.pipeline_div_f16 = pipe_ptr;
                        loaded_count += 1;
                    }
                }
            }
        }

        // norm_f32
        if (self.pipeline_norm_f32 == null and dev.getShader("norm_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "norm_f32",
                    .push_constant_size = @sizeOf(push_constants.OpPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "norm_f32",
                    2,
                    @sizeOf(push_constants.OpPushConstants),
                    [3]u32{ 1, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create norm_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_norm_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // rms_norm_f32
        if (self.pipeline_rms_norm_f32 == null and dev.getShader("rms_norm_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
                // ggml_vk_create_pipeline(..., "rms_norm_f32", ..., 4, sizeof(vk_op_binary_push_constants), {1,1,1}, {0,0}, 1, true)
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "rms_norm_f32",
                    .push_constant_size = @sizeOf(push_constants.OpBinaryPushConstants),
                    .parameter_count = 4,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                // do_multiply=0, use_partials=0
                spec.appendSlice(&[_]u32{ 0, 0 }) catch {
                    std.log.warn("Failed to build specialization constants for rms_norm_f32", .{});
                };

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "rms_norm_f32",
                    4,
                    @sizeOf(push_constants.OpBinaryPushConstants),
                    [3]u32{ 1, 1, 1 },
                    spec,
                    1,
                    true,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create rms_norm_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_rms_norm_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // group_norm_f32
        if (self.pipeline_group_norm_f32 == null and dev.getShader("group_norm_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "group_norm_f32",
                    .push_constant_size = @sizeOf(push_constants.OpPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "group_norm_f32",
                    2,
                    @sizeOf(push_constants.OpPushConstants),
                    [3]u32{ 1, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create group_norm_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_group_norm_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // l2_norm_f32
        if (self.pipeline_l2_norm_f32 == null and dev.getShader("l2_norm_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "l2_norm_f32",
                    .push_constant_size = @sizeOf(push_constants.OpPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "l2_norm_f32",
                    2,
                    @sizeOf(push_constants.OpPushConstants),
                    [3]u32{ 1, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create l2_norm_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_l2_norm_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // diag_mask_inf_f32
        if (self.pipeline_diag_mask_inf_f32 == null and dev.getShader("diag_mask_inf_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                // Ported from vendor: wg_denoms {1,512,1}, disable_robustness=true.
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "diag_mask_inf_f32",
                    .push_constant_size = @sizeOf(push_constants.OpDiagMaskPushConstants),
                    .parameter_count = 2,
                    .wg_denoms = [3]u32{ 1, 512, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "diag_mask_inf_f32",
                    2,
                    @sizeOf(push_constants.OpDiagMaskPushConstants),
                    [3]u32{ 1, 512, 1 },
                    spec,
                    1,
                    true,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create diag_mask_inf_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_diag_mask_inf_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // soft_max_f32 (uses subgroup size specialization constant)
        if (self.pipeline_soft_max_f32 == null and dev.getShader("soft_max_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                // Ported from vendor: specialization constant = device subgroup size.
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "soft_max_f32",
                    .push_constant_size = @sizeOf(push_constants.OpSoftMaxPushConstants),
                    .parameter_count = 4,
                    .wg_denoms = [3]u32{ 1, 1, 1 },
                    .alignment = 1,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();
                spec.append(@intCast(dev.subgroup_size)) catch {
                    std.log.warn("Failed to build specialization constants for soft_max_f32", .{});
                };

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "soft_max_f32",
                    4,
                    @sizeOf(push_constants.OpSoftMaxPushConstants),
                    [3]u32{ 1, 1, 1 },
                    spec,
                    1,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create soft_max_f32 pipeline from vendored shaders: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_soft_max_f32 = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // =====================================================================
        // Mat-Mat (GEMM) Pipelines for f16 and f32
        // =====================================================================
        // These are created on-demand from vendored shaders.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_load_shaders
        // The vendor creates small/medium/large variants based on matrix size thresholds.

        // f16 mat-mat pipelines (matmul_f16)
        // Enable via explicit env or a lightweight self-test probe; allow opt-out via disable env.
        const enable_matmul_f16 = blk: {
            if (std.posix.getenv("ZILLAMA_DISABLE_MATMUL_F16") != null) break :blk false;
            if (std.posix.getenv("ZILLAMA_ENABLE_MATMUL_F16") != null) break :blk true;
            break :blk self.matmulF16Probe(dev);
        };

        // Emit a single info log mirroring other feature self-tests.
        // Example: "vk feature self-test: matmul_f16 probe OK" / "... failed"
        const probe_log_once = struct {
            var logged = false;
        };
        if (!probe_log_once.logged) {
            probe_log_once.logged = true;
            std.log.info("vk feature self-test: matmul_f16 probe {s}", .{if (enable_matmul_f16) "OK" else "failed"});
        }

        // Small variant
        if (enable_matmul_f16 and self.pipeline_mul_mat_f16.s == null and dev.getShader("matmul_f16") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f16_s",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = s_wg_denoms,
                    .alignment = s_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f16",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    s_wg_denoms,
                    spec,
                    s_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f16_s pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f16.s = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // Medium variant
        if (enable_matmul_f16 and self.pipeline_mul_mat_f16.m == null and dev.getShader("matmul_f16") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f16_m",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = m_wg_denoms,
                    .alignment = m_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f16",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    m_wg_denoms,
                    spec,
                    m_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f16_m pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f16.m = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // Large variant
        if (enable_matmul_f16 and self.pipeline_mul_mat_f16.l == null and dev.getShader("matmul_f16") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f16_l",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = l_wg_denoms,
                    .alignment = l_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f16",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    l_wg_denoms,
                    spec,
                    l_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f16_l pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f16.l = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // f32 mat-mat pipelines (matmul_f32)
        // Custom shader replaces buggy vendor matmul_f32_f32_aligned to fix GPU crash (DeviceLost error).
        // Ported from vendor/llama.cpp; implemented as pragmatic simple dot-product algorithm for reliability.
        // Vendor reference: vendor/llama.cpp/ggml/src/ggml-vulkan/shaders/mul_mm.comp + mul_mm_funcs.glsl
        //
        // Enable via explicit env or lightweight self-test probe; allow opt-out via disable env.
        const enable_matmul_f32 = blk: {
            if (std.posix.getenv("ZILLAMA_DISABLE_MATMUL_F32") != null) break :blk false;
            if (std.posix.getenv("ZILLAMA_ENABLE_MATMUL_F32") != null) break :blk true;
            break :blk self.matmulF32Probe(dev);
        };

        // Emit a single info log mirroring other feature self-tests.
        const f32_probe_log_once = struct {
            var logged = false;
        };
        if (!f32_probe_log_once.logged) {
            f32_probe_log_once.logged = true;
            std.log.info("vk feature self-test: matmul_f32 probe {s}", .{if (enable_matmul_f32) "OK" else "failed"});
        }

        // Small variant
        if (enable_matmul_f32 and self.pipeline_mul_mat_f32.s == null and dev.getShader("matmul_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f32_s",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 8, 8, 1 },
                    .alignment = s_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f32",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    [3]u32{ 8, 8, 1 },
                    spec,
                    s_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f32_s pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f32.s = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // Medium variant
        if (enable_matmul_f32 and self.pipeline_mul_mat_f32.m == null and dev.getShader("matmul_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f32_m",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 8, 8, 1 },
                    .alignment = m_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f32",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    [3]u32{ 8, 8, 1 },
                    spec,
                    m_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f32_m pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f32.m = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        // Large variant
        if (enable_matmul_f32 and self.pipeline_mul_mat_f32.l == null and dev.getShader("matmul_f32") != null) {
            const p = self.allocator.create(pipeline.VkPipeline) catch null;
            if (p) |pipe_ptr| {
                pipe_ptr.* = pipeline.VkPipeline{
                    .name = "matmul_f32_l",
                    .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
                    .parameter_count = 3,
                    .wg_denoms = [3]u32{ 8, 8, 1 },
                    .alignment = l_align,
                };

                var spec = shader.SpecializationConstants.init(self.allocator);
                defer spec.deinit();

                pipeline.create_pipeline_by_name(
                    dev,
                    pipe_ptr,
                    "matmul_f32",
                    3,
                    @sizeOf(push_constants.MatMatPushConstants),
                    [3]u32{ 8, 8, 1 },
                    spec,
                    l_align,
                    false,
                    false,
                    0,
                    self.allocator,
                ) catch |err| {
                    std.log.warn("Failed to create matmul_f32_l pipeline: {}", .{err});
                    self.allocator.destroy(pipe_ptr);
                };

                if (pipe_ptr.initialized and pipe_ptr.pipeline != .null_handle) {
                    self.pipeline_mul_mat_f32.l = pipe_ptr;
                    loaded_count += 1;
                }
            }
        }

        std.log.info("✅ Loaded {d} total pipelines (includes fusion)", .{loaded_count});

        // Log shader loading status
        const valid_shaders = embedded.validShaderCount();
        std.log.debug("loadShaders: Loaded {}/{} embedded shaders", .{ loaded_count, valid_shaders });
        if (dev.properties.device_name[0] != 0) {
            const name: []const u8 = std.mem.sliceTo(&dev.properties.device_name, 0);
            std.log.debug("  Device: {s}", .{name});
        }
        std.log.debug("  Subgroup size: {}", .{base_subgroup_size});

        _ = vkd; // Will be used for more shader loading

        self.initialized = true;
    }

    /// Lightweight self-test: attempts to create a matmul_f16 pipeline and destroys it.
    /// Returns true if creation succeeds, false otherwise. No dispatch is executed.
    fn matmulF16Probe(self: *PipelineRegistry, dev: *device_mod.VkDevice) bool {
        if (dev.getShader("matmul_f16") == null) return false;

        // Use small-variant params; no specialization constants needed.
        const wg_denoms = [3]u32{ 32, 32, 1 };
        const alignment_val: u32 = 32;

        var tmp = pipeline.VkPipeline{
            .name = "matmul_f16_probe",
            .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
            .parameter_count = 3,
            .wg_denoms = wg_denoms,
            .alignment = alignment_val,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        const res = pipeline.create_pipeline_by_name(
            dev,
            &tmp,
            "matmul_f16",
            3,
            @sizeOf(push_constants.MatMatPushConstants),
            wg_denoms,
            spec,
            alignment_val,
            false,
            false,
            0,
            self.allocator,
        );
        if (res) |_| {
            pipeline.destroy_pipeline(dev, &tmp);
            return true;
        } else |_| {
            return false;
        }
    }

    /// Probe for custom F32 GEMM shader (matmul_f32).
    /// Returns true if shader exists and can be compiled into a pipeline.
    /// Ported from vendor pattern; using custom shader instead of buggy vendor matmul_f32_f32_aligned.
    fn matmulF32Probe(self: *PipelineRegistry, dev: *device_mod.VkDevice) bool {
        if (dev.getShader("matmul_f32") == null) return false;

        // Use small-variant params; no specialization constants needed.
        const wg_denoms = [3]u32{ 32, 32, 1 };
        const alignment_val: u32 = 32;

        var tmp = pipeline.VkPipeline{
            .name = "matmul_f32_probe",
            .push_constant_size = @sizeOf(push_constants.MatMatPushConstants),
            .parameter_count = 3,
            .wg_denoms = wg_denoms,
            .alignment = alignment_val,
        };

        var spec = shader.SpecializationConstants.init(self.allocator);
        defer spec.deinit();

        const res = pipeline.create_pipeline_by_name(
            dev,
            &tmp,
            "matmul_f32",
            3,
            @sizeOf(push_constants.MatMatPushConstants),
            wg_denoms,
            spec,
            alignment_val,
            false,
            false,
            0,
            self.allocator,
        );
        if (res) |_| {
            pipeline.destroy_pipeline(dev, &tmp);
            return true;
        } else |_| {
            return false;
        }
    }

    /// Load shaders from a directory on disk
    /// Ported from vendor build system pattern (vulkan-shaders-gen.cpp)
    ///
    /// This allows loading pre-compiled SPIR-V files from a directory.
    /// File naming convention: {op}_{type}.spv (e.g., add_f32_f32.spv)
    pub fn loadShadersFromDisk(self: *PipelineRegistry, shader_dir: []const u8) !void {
        var dir = std.fs.cwd().openDir(shader_dir, .{ .iterate = true }) catch |err| {
            std.log.warn("Failed to open shader directory '{s}': {}", .{ shader_dir, err });
            return;
        };
        defer dir.close();

        var iter = dir.iterate();
        while (try iter.next()) |entry| {
            if (entry.kind != .file) continue;

            // Check for .spv extension
            if (!std.mem.endsWith(u8, entry.name, ".spv")) continue;

            // Strip .spv extension to get shader name
            const name_len = entry.name.len - 4;
            const shader_name = entry.name[0..name_len];

            // Load SPIR-V from file
            const shader_data = shader.loadShaderFromDisk(self.allocator, entry.name) catch |err| {
                std.log.warn("Failed to load shader '{s}': {}", .{ entry.name, err });
                continue;
            };

            // Register shader
            self.shaders.register(shader_name, shader_data.data, shader_data.entrypoint) catch |err| {
                std.log.warn("Failed to register shader '{s}': {}", .{ shader_name, err });
                self.allocator.free(shader_data.data);
                continue;
            };

            std.log.debug("Loaded shader: {s}", .{shader_name});
        }
    }

    /// Register a single shader from embedded SPIR-V data
    /// Use this to register shaders compiled at build time.
    pub fn registerShader(
        self: *PipelineRegistry,
        name: []const u8,
        spv_data: []const u8,
        entrypoint: []const u8,
    ) !void {
        try self.shaders.register(name, spv_data, entrypoint);
    }
};

// ============================================================================
// Global Registry Access
// ============================================================================

/// Thread-local/context-local registry accessor
/// The registry is typically stored in the device or backend context
pub fn getRegistryFromContext(ctx: *graph.GraphComputeContext) ?*PipelineRegistry {
    const dev = ctx.device orelse return null;
    return &dev.pipeline_registry;
}

// ============================================================================
// Tests
// ============================================================================

test "binaryOpPipelineName" {
    var buf: [64]u8 = undefined;

    const name1 = binaryOpPipelineName(&buf, .add, .f32, .f32, .f32);
    try std.testing.expectEqualStrings("add_f32_f32_f32", name1);

    const name2 = binaryOpPipelineName(&buf, .mul, .f16, .f32, .f32);
    try std.testing.expectEqualStrings("mul_f16_f32_f32", name2);
}

test "unaryOpPipelineName" {
    var buf: [64]u8 = undefined;

    const name1 = unaryOpPipelineName(&buf, .sqrt, .f32, .f32);
    try std.testing.expectEqualStrings("sqrt_f32", name1);

    const name2 = unaryOpPipelineName(&buf, .cpy, .f16, .f32);
    try std.testing.expectEqualStrings("cpy_f16_f32", name2);
}

test "opToName" {
    try std.testing.expectEqualStrings("add", opToName(.add));
    try std.testing.expectEqualStrings("mul_mat", opToName(.mul_mat));
    try std.testing.expectEqualStrings("rms_norm", opToName(.rms_norm));
}

test "typeToName" {
    try std.testing.expectEqualStrings("f32", typeToName(.f32));
    try std.testing.expectEqualStrings("f16", typeToName(.f16));
    try std.testing.expectEqualStrings("q4_0", typeToName(.q4_0));
}

test "PipelineRegistry init/deinit" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    try std.testing.expect(!reg.initialized);
    try std.testing.expect(reg.pipeline_add_f32 == null);
}

test "PipelineRegistry lookup returns null when not loaded" {
    const allocator = std.testing.allocator;
    var reg = PipelineRegistry.init(allocator, null);
    defer reg.deinit();

    // Before loading shaders, all lookups return null
    try std.testing.expect(reg.getPipelineForBinaryOp(.add, .f32, .f32, .f32) == null);
    try std.testing.expect(reg.getPipelineForUnaryOp(.sqrt, .f32, .f32) == null);
    try std.testing.expect(reg.getPipelineForNormOp(.rms_norm, .f32, .f32) == null);
}
