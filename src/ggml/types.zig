const std = @import("std");
const builtin = @import("builtin");

pub const GGML_MAX_DIMS = 4;
pub const GGML_MAX_PARAMS = 2048;
pub const GGML_MAX_SRC = 10;
pub const GGML_MAX_N_THREADS = 512;
pub const GGML_MAX_OP_PARAMS = 64;
pub const GGML_MAX_NAME = 64;
pub const GGML_DEFAULT_N_THREADS = 4;
pub const GGML_DEFAULT_GRAPH_SIZE = 2048;
pub const GGML_MROPE_SECTIONS = 4;

// Ported from vendor/llama.cpp/ggml/include/ggml.h: `GGML_MEM_ALIGN`
// Note: upstream uses a fixed alignment constant; in Zig we tie this to the
// target ABI stack alignment, which matches how the rest of this repo sizes
// allocations.
pub const GGML_MEM_ALIGN = std.Target.stackAlignment(&builtin.target);

// Quantization block constants.
// Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `QK_*` defines.
pub const QK4_0: i64 = 32;
pub const QK4_1: i64 = 32;
pub const QK5_0: i64 = 32;
pub const QK5_1: i64 = 32;
pub const QK8_0: i64 = 32;
pub const QK8_1: i64 = 32;
pub const QK_MXFP4: i64 = 32;
pub const QK4_NL: i64 = 32;
pub const QK_K: i64 = 256;

// Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `K_SCALE_SIZE`.
pub const K_SCALE_SIZE: i64 = 12;
// Ported from vendor/llama.cpp/ggml/src/ggml-common.h: `IQ3S_N_SCALE`.
pub const IQ3S_N_SCALE: i64 = QK_K / 64;

/// Number of tensor types in ggml_type enum
/// Ported from vendor/llama.cpp/ggml/include/ggml.h: GGML_TYPE_COUNT
pub const GGML_TYPE_COUNT = 40;

pub const ggml_rope_type = enum(i32) {
    NORMAL = 0,
    NEOX = 2,
    MROPE = 8,
    VISION = 24,
    IMROPE = 40,
};

pub const ggml_prec = enum(i32) {
    DEFAULT = 0,
    F32 = 10,
};

pub const ggml_type = enum(i32) {
    // Ported from vendor/llama.cpp/ggml/src/ggml.c:
    // - `ggml_blck_size`
    // - `ggml_type_size`
    // - `ggml_type_sizef`
    //
    // Semantics:
    // - `type_size` is the byte-size of a *block* for quantized types.
    // - `blck_size` is the number of elements per stored block.
    // - For non-quantized types, `blck_size == 1` and `type_size` is the
    //   element byte-size.
    pub fn blck_size(t: ggml_type) i64 {
        return switch (t) {
            .Q4_0 => QK4_0,
            .Q4_1 => QK4_1,
            .Q5_0 => QK5_0,
            .Q5_1 => QK5_1,
            .Q8_0 => QK8_0,
            .Q8_1 => QK8_1,
            .MXFP4 => QK_MXFP4,
            .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .Q8_K => QK_K,
            .IQ2_XXS, .IQ2_XS, .IQ3_XXS, .IQ1_S, .IQ4_NL, .IQ3_S, .IQ2_S, .IQ4_XS, .IQ1_M, .TQ1_0, .TQ2_0 => QK_K,
            else => 1,
        };
    }

    pub fn type_size(t: ggml_type) usize {
        return switch (t) {
            .I8 => 1,
            .I16 => 2,
            .I32 => 4,
            .I64 => 8,
            .F16 => 2,
            .BF16 => 2,
            .F32 => 4,
            .F64 => 8,

            // Ported from vendor/llama.cpp/ggml/src/ggml-common.h block structs.
            .Q4_0 => @as(usize, @intCast(2 + QK4_0 / 2)),
            .Q4_1 => @as(usize, @intCast(4 + QK4_1 / 2)),
            .Q5_0 => @as(usize, @intCast(2 + 4 + QK5_0 / 2)),
            .Q5_1 => @as(usize, @intCast(4 + 4 + QK5_1 / 2)),
            .Q8_0 => @as(usize, @intCast(2 + QK8_0)),
            .Q8_1 => @as(usize, @intCast(4 + QK8_1)),
            .MXFP4 => @as(usize, @intCast(1 + QK_MXFP4 / 2)),

            .Q2_K => @as(usize, @intCast(4 + QK_K / 16 + QK_K / 4)),
            .Q3_K => @as(usize, @intCast(2 + QK_K / 4 + QK_K / 8 + 12)),
            .Q4_K => @as(usize, @intCast(4 + K_SCALE_SIZE + QK_K / 2)),
            .Q5_K => @as(usize, @intCast(4 + K_SCALE_SIZE + QK_K / 2 + QK_K / 8)),
            .Q6_K => @as(usize, @intCast(2 + QK_K / 16 + 3 * QK_K / 4)),
            .Q8_K => @as(usize, @intCast(4 + QK_K + (QK_K / 16) * 2)),

            .IQ2_XXS => @as(usize, @intCast(2 + (QK_K / 8) * 2)),
            .IQ2_XS => @as(usize, @intCast(2 + (QK_K / 8) * 2 + QK_K / 32)),
            .IQ3_XXS => @as(usize, @intCast(2 + 3 * (QK_K / 8))),
            .IQ3_S => @as(usize, @intCast(2 + 13 * (QK_K / 32) + IQ3S_N_SCALE)),
            .IQ2_S => @as(usize, @intCast(2 + QK_K / 4 + QK_K / 16)),
            .IQ1_S => @as(usize, @intCast(2 + QK_K / 8 + QK_K / 16)),
            .IQ1_M => @as(usize, @intCast(QK_K / 8 + QK_K / 16 + QK_K / 32)),
            .IQ4_NL => @as(usize, @intCast(2 + QK4_NL / 2)),
            .IQ4_XS => @as(usize, @intCast(2 + 2 + QK_K / 64 + QK_K / 2)),

            .TQ1_0 => @as(usize, @intCast(2 + QK_K / 64 + (QK_K - 4 * (QK_K / 64)) / 5)),
            .TQ2_0 => @as(usize, @intCast(2 + QK_K / 4)),

            // Unknown/unsupported types (including removed enum values).
            else => 0,
        };
    }

    pub fn type_sizef(t: ggml_type) f64 {
        const bs: f64 = @floatFromInt(t.blck_size());
        if (bs == 0) return 0;
        return @as(f64, @floatFromInt(t.type_size())) / bs;
    }

    pub fn is_quantized(t: ggml_type) bool {
        return t.blck_size() > 1;
    }

    pub fn row_size(t: ggml_type, ne0: i64) usize {
        const bs = t.blck_size();
        std.debug.assert(bs > 0);
        std.debug.assert(@rem(ne0, bs) == 0);
        return t.type_size() * @as(usize, @intCast(@divExact(ne0, bs)));
    }

    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    COUNT = 40,
};

pub const ggml_tensor_flag = enum(i32) {
    INPUT = 1,
    OUTPUT = 2,
    PARAM = 4,
};

// Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_tri_type`
pub const ggml_tri_type = enum(i32) {
    UPPER_DIAG = 0,
    UPPER = 1,
    LOWER_DIAG = 2,
    LOWER = 3,
};

pub const ggml_unary_op = enum(i32) {
    ABS = 0,
    SGN = 1,
    NEG = 2,
    STEP = 3,
    TANH = 4,
    ELU = 5,
    RELU = 6,
    SIGMOID = 7,
    GELU = 8,
    GELU_QUICK = 9,
    SILU = 10,
    EXP = 11,
    HARDSWISH = 12,
    HARDSIGMOID = 13,
    SOFTPLUS = 14,
    SQRT = 15,
    LOG = 16,
    SIN = 17,
    COS = 18,
    SQR = 19,
    COUNT = 20,
};

pub const ggml_op = enum(i32) {
    NONE = 0,
    DUP = 1,
    ADD = 2,
    // Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_op` (GGML_OP_ADD_ID)
    // Note: this repo's ggml op enum is a partial mapping; numeric values are internal.
    ADD_ID = 74,
    SUB = 3,
    MUL = 4,
    DIV = 5,
    SQRT = 6,
    LOG = 7,
    SUM = 8,
    SUM_ROWS = 9,
    MEAN = 10,
    ARGMAX = 11,
    COUNT_EQUAL = 12,
    REPEAT = 13,
    REPEAT_BACK = 14,
    CONCAT = 15,
    SILU_BACK = 16,
    NORM = 17,
    RMS_NORM = 18,
    GROUP_NORM = 19,
    MUL_MAT = 20,
    MUL_MAT_ID = 21,
    OUT_PROD = 22,
    SCALE = 23,
    SET = 24,
    CPY = 25,
    CONT = 26,
    RESHAPE = 27,
    VIEW = 28,
    PERMUTE = 29,
    TRANSPOSE = 30,
    GET_ROWS = 31,
    GET_ROWS_BACK = 32,
    // Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_op` (GGML_OP_SET_ROWS)
    SET_ROWS = 76,
    DIAG = 33,
    DIAG_MASK_INF = 34,
    DIAG_MASK_ZERO = 35,
    SOFT_MAX = 36,
    SOFT_MAX_BACK = 37,
    ROPE = 38,
    ROPE_BACK = 39,
    // Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_op` (GGML_OP_CLAMP)
    // Used by MoE weight normalization.
    CLAMP = 75,
    CONV_TRANSPOSE_1D = 40,
    IM2COL = 41,
    CONV_TRANSPOSE_2D = 42,
    POOL_1D = 43,
    POOL_2D = 44,
    UPSCALE = 45,
    PAD = 46,
    ARANGE = 47,
    TIMESTEP_EMBEDDING = 48,
    ARGSORT = 49,
    LEAKY_RELU = 50,
    FLASH_ATTN = 51,
    FLASH_ATTN_BACK = 52,
    SSM_CONV = 53,
    SSM_SCAN = 54,
    WIN_PART = 55,
    WIN_UNPART = 56,
    GET_REL_POS = 57,
    ADD_REL_POS = 58,
    RWKV_WKV = 59,
    GATED_LINEAR_ATTN = 60,
    UNARY = 61,
    MAP_UNARY = 62,
    MAP_BINARY = 63,
    MAP_CUSTOM1_F32 = 64,
    MAP_CUSTOM2_F32 = 65,
    MAP_CUSTOM3_F32 = 66,
    MAP_CUSTOM1 = 67,
    MAP_CUSTOM2 = 68,
    MAP_CUSTOM3 = 69,
    CROSS_ENTROPY_LOSS = 70,
    CROSS_ENTROPY_LOSS_BACK = 71,
    OPT_STEP_ADAMW = 72,
    // Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_op` (GGML_OP_FILL)
    FILL = 77,
    COUNT = 78,

    // Extra ops needed by Qwen3Next and Vulkan tests.
    // Numeric values are internal to this repo; keep them unique.
    CUMSUM = 79,
    L2_NORM = 80,
    SOLVE_TRI = 81,
    TRI = 82,
};

// Ported from vendor/llama.cpp/ggml/include/ggml.h: `enum ggml_sort_order`
pub const ggml_sort_order = enum(i32) {
    ASC = 0,
    DESC = 1,
};
