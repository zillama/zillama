//! MINIMAL Shader configuration - only standalone compilable shaders
//!
//! This version includes ONLY shaders that compile without defines.
//! Most vendor shaders need -D flags and should use pre-compiled SPIR-V instead.
//!
//! See SHADER_PORTING_STATUS.md for full solution.

const std = @import("std");

/// Shader variant types
pub const VariantType = enum {
    simple, // No parameterization needed
    quant, // Quantization type variants (Q2_K, Q3_K, etc.)
    warptile, // Warptile size variants (L/M/S)
    coopmat, // Cooperative matrix variants (CM1/CM2)
    combined, // Multiple parameters combined
};

/// Shader configuration descriptor
pub const ShaderConfig = struct {
    name: []const u8,
    variant: VariantType,
};

/// MINIMAL shader catalog - only standalone shaders that compile without defines
pub const shader_catalog = blk: {
    var catalog: []const ShaderConfig = &.{};

    // Only our custom shaders that compile standalone without defines
    const standalone_shaders = [_][]const u8{
        "add_f32",
        "scale_f32",
        "clamp_f32",
        "matmul_f32",
    };

    for (standalone_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // Fusion shaders (multi-add variants)
    // Ported from vendor/llama.cpp multi_add.comp shader with NUM_ADDS variants
    const fusion_multi_add = [_][]const u8{
        "multi_add_f32",
        "multi_add_f32_2",
        "multi_add_f32_3",
        "multi_add_f32_4",
        "multi_add_f32_5",
        "multi_add_f32_6",
        "multi_add_f32_7",
        "multi_add_f32_8",
    };

    for (fusion_multi_add) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // RMS normalization fusion shaders
    // Ported from vendor/llama.cpp rms_norm_mul and rope fusion variants
    const fusion_rms = [_][]const u8{
        "rms_norm_mul_f32",
        "rms_norm_mul_rope_f32_f32",
        "rms_norm_mul_rope_neox_f32",
        "multi_add_rms_f32",
    };

    for (fusion_rms) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    // ROPE fusion shader
    catalog = catalog ++ &[_]ShaderConfig{.{
        .name = "rope_set_rows_f32",
        .variant = .simple,
    }};

    // Precompiled standalone kernels present in generated/
    const extra_shaders = [_][]const u8{
        "flash_attn_split_k_reduce",
        "mul_mat_split_k_reduce",
        "quantize_q8_1",
        "cpy_f32_f32",
        "cpy_f16_f32",
        "cpy_f32_f16",
        "ssm_conv",
        "ssm_scan",
        "topk_moe",
    };

    for (extra_shaders) |name| {
        catalog = catalog ++ &[_]ShaderConfig{.{
            .name = name,
            .variant = .simple,
        }};
    }

    break :blk catalog;
};

/// Generate variant name (simple pass-through for standalone shaders)
pub inline fn variantName(comptime config: ShaderConfig) []const u8 {
    return config.name;
}

// Tests
test "minimal shader catalog contains expected entries" {
    const testing = std.testing;

    // This catalog is the small set of shaders we embed/ship for now, including
    // a few fusion kernels that are referenced by higher-level code.
    try testing.expect(shader_catalog.len >= 2);

    var has_add_f32 = false;
    var has_scale_f32 = false;

    for (shader_catalog) |cfg| {
        if (std.mem.eql(u8, cfg.name, "add_f32")) has_add_f32 = true;
        if (std.mem.eql(u8, cfg.name, "scale_f32")) has_scale_f32 = true;
    }

    try testing.expect(has_add_f32);
    try testing.expect(has_scale_f32);
}
