// Matrix Multiplication Operations
//
// This module provides matrix multiplication (mul_mat, mul_mat_id) operations.
//
// The matmul code is ~2100 lines and includes:
// - Mat-vec path (mul_mat_vec kernels for N <= 8)
// - Mat-mat path (tiled GEMM for N > 8)
// - P021 permuted fastpath for attention
// - Non-contiguous fastpath
// - Scratch copy logic for misaligned tensors
// - Extensive debug tracing (ZILLAMA_CHECK_*, ZILLAMA_TRACE_*)
// - MoE expert routing (mul_mat_id)
//
// TODO: Remove the legacy mul_mat_id copy in op_impl.zig once this module has soaked.
const std = @import("std");
const h = @import("helpers.zig");

const vk = h.vk;
const ops = h.ops;
const context_mod = h.context_mod;
const buffer = h.buffer;
const buffer_context = h.buffer_context;
const push_constants = h.push_constants;
const graph = h.graph;
const OpError = h.OpError;

const toVkType = h.toVkType;
const getTypeSize = h.getTypeSize;
const tensorNElements = h.tensorNElements;
const strideInElements = h.strideInElements;
const getPipelineForMulMat = h.getPipelineForMulMat;
const getPipelineForMulMatVec = h.getPipelineForMulMatVec;
const getPipelineForMulMatVecP021 = h.getPipelineForMulMatVecP021;
const getPipelineForMulMatVecNC = h.getPipelineForMulMatVecNC;
const getBufferInfo = h.getBufferInfo;
const dispatchPipeline = h.dispatchPipeline;

// Limit verbose p021 tracing to keep logs readable.
var g_p021_trace_counter = std.atomic.Value(u32).init(0);
// Limit p021 selection tracing (can otherwise spam heavily during decode).
var g_p021_selected_trace_counter = std.atomic.Value(u32).init(0);

// Emitted-trace counter to prevent unbounded flooding when tracing mat-vec
// dispatches. Incremented on each emitted trace; tracing code only prints when
// this counter is below a small threshold.
var matvec_trace_emitted: u32 = 0;
// Emitted-trace counter for V@softmax-specific matvec tracing.
var vsoftmax_trace_emitted: u32 = 0;

/// Dispatch matrix multiplication
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_mul_mat` (line 7368)
///
/// This handles both mat-mat (GEMM) and mat-vec cases. The vendor uses different
/// code paths based on matrix dimensions and types:
/// - Mat-vec (dst.dims[1] == 1): Uses optimized vector kernels
/// - Mat-mat: Uses tiled matrix multiplication with L/M/S variants
pub fn dispatchMulMat(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    // std.debug.print("DEBUG: dispatchMulMat called\n", .{});
    const s0 = src0 orelse return OpError.InvalidTensor;
    const s1 = src1 orelse return OpError.InvalidTensor;
    const dev = ctx.device orelse return OpError.NoDevice;

    const global_buf_ctx = buffer_context.getGlobalContext();

    // Vendor helper: ggml_vk_dim01_contiguous(t)
    // We only need this in mul_mat_vec to decide whether to scratch-copy A/B/D.
    const isDim01Contiguous = struct {
        fn call(t: *const graph.GgmlTensor) bool {
            const ts: usize = t.type_.type_size();
            const bs: i64 = t.type_.blck_size();

            var next_nb: usize = ts;
            if (t.dims[0] != bs and t.strides[0] != next_nb) return false;
            next_nb *= @as(usize, @intCast(@divExact(t.dims[0], bs)));

            if (t.dims[1] != 1) {
                if (t.strides[1] != next_nb) return false;
            }
            return true;
        }
    }.call;

    const makeContigScratch = struct {
        fn call(src: *const graph.GgmlTensor) graph.GgmlTensor {
            var out = src.*;
            out.view_src = null;
            out.view_offs = 0;
            out.buffer = null;
            out.data = null;

            const ts: usize = out.type_.type_size();
            const bs: i64 = out.type_.blck_size();
            out.strides[0] = ts;
            out.strides[1] = ts * @as(usize, @intCast(@divExact(out.dims[0], bs)));
            out.strides[2] = out.strides[1] * @as(usize, @intCast(out.dims[1]));
            out.strides[3] = out.strides[2] * @as(usize, @intCast(out.dims[2]));
            return out;
        }
    }.call;

    // Get tensor dimensions
    // src0: [K, M] weights (transposed for efficiency)
    // src1: [K, N] inputs
    // dst:  [M, N] outputs
    const ne00 = s0.dims[0]; // K
    const ne01 = s0.dims[1]; // M
    const ne02 = s0.dims[2]; // batch dim 2
    const ne03 = s0.dims[3]; // batch dim 3

    const ne10 = s1.dims[0]; // K
    const ne11 = s1.dims[1]; // N
    const ne12 = s1.dims[2]; // batch dim 2
    const ne13 = s1.dims[3]; // batch dim 3

    const ne0 = dst.dims[0]; // M
    const ne1 = dst.dims[1]; // N

    // Calculate broadcast ratios (vendor line 6990)
    const r2 = @divTrunc(ne12, ne02);
    const r3 = @divTrunc(ne13, ne03);

    // Get type info
    const src0_type = toVkType(s0.type_);
    const src1_type = toVkType(s1.type_);
    const dst_type = toVkType(dst.type_);

    // Calculate strides (in elements, not bytes)
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp line ~6868
    //
    // CRITICAL: For mul_mat_vec, the shader expects strides in ELEMENT counts,
    // not in byte strides divided by type size. The shader divides by QUANT_K
    // internally to get block indices for quantized types.
    //
    // Vendor uses: stride_a = ne10 (k dimension)
    //              batch_stride_a = ne00 * ne01 (elements per matrix)
    //
    // We only fall back to byte-stride calculation for non-contiguous tensors.
    const src1_type_size = getTypeSize(src1_type);
    const dst_type_size = getTypeSize(dst_type);

    // Stride for src1 (input) and dst (output) - these are f32/f16, so byte-stride works
    const stride_b = strideInElements(s1.strides[1], src1_type_size);
    const stride_d_mat = strideInElements(dst.strides[1], dst_type_size);
    const batch_stride_b_mat = strideInElements(s1.strides[2], src1_type_size);
    const batch_stride_d_mat = strideInElements(dst.strides[2], dst_type_size);

    // For src0 (weights), use element counts for contiguous tensors
    // Ported from vendor: stride_batch_x = ne00*ne01
    // The shader expects element counts, which it then divides by QUANT_K for quantized types
    //
    // IMPORTANT: For F32/F16 mat-mat, use actual tensor stride, not ne00!
    // For quantized types, ne00 is correct since they handle block layouts differently.
    const src0_type_size = getTypeSize(src0_type);
    const stride_a: u32 = if (src0_type == .f32 or src0_type == .f16)
        strideInElements(s0.strides[1], src0_type_size)
    else
        @intCast(ne00); // Quantized types use ne00
    // Use the actual stride for dim2 to support permuted/non-contiguous batches.
    // For contiguous tensors this equals ne00 * ne01.
    const batch_stride_a: u32 = strideInElements(s0.strides[2], src0_type_size);

    // DEBUG stride_a calculation
    if (src0_type == .f32 and std.posix.getenv("ZILLAMA_TRACE_STRIDE") != null) {
        std.debug.print("F32 mat-mat stride_a: ne00={} s0.strides[1]={} src0_type_size={} stride_a={}\n", .{
            ne00, s0.strides[1], src0_type_size, stride_a,
        });
    }

    // DEBUG: trace stride values a few times
    const trace_stride_once = struct {
        var count: u32 = 0;
    };
    if (trace_stride_once.count < 5 and std.posix.getenv("ZILLAMA_TRACE_STRIDE") != null) {
        trace_stride_once.count += 1;
        std.debug.print("stride-debug #{}: ne00={} ne01={} stride_a={} batch_stride_a={} src0_type={s}\n", .{
            trace_stride_once.count, ne00, ne01, stride_a, batch_stride_a, @tagName(src0_type),
        });
    }

    // Determine if this is mul_mat_vec or mat-mat.
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:
    // `mul_mat_vec_max_cols` and ggml_vk_mul_mat() branching.
    //
    // Vendor behavior:
    // - Always use mul_mat_vec when N == 1
    // - Also use mul_mat_vec when N <= 8 and src1 has no extra batch dims (ne12*ne13 == 1)
    //   (treating N as the number of columns, up to 8)
    // Use mat-vec for small N (tokens in batch) only when src1 has no extra batch dims.
    // Vendor: (dst->ne[1] == 1 || (dst->ne[1] <= 8 && src1->ne[2] * src1->ne[3] == 1))
    const is_matvec = ne1 == 1 or (ne1 <= 8 and ne12 == 1 and ne13 == 1);

    if (is_matvec) {
        // DEBUG: Log KQ matmul entering matvec path
        if (std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null and ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5) {
            std.debug.print("[KQ_MATVEC] Entering matvec path: ne00={} ne01={} ne10={} ne11={} dst.dims=[{},{},{},{}]\n", .{
                ne00, ne01, ne10, ne11, dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
            });
            std.debug.print("[KQ_MATVEC] types: src0={} src1={} dst={}\n", .{ src0_type, src1_type, dst_type });
        }

        // NOTE: In the vendor Vulkan backend, `vk_mat_vec_push_constants.stride_d` is the
        // logical number of output rows (M), not a byte-stride-derived value.
        // The shader uses it only for bounds (`first_row + NUM_ROWS <= p.stride_d`).
        // If we pass a 1D-ish stride here (e.g. 1), only row0 gets computed.

        // Vendor `batch_n` mode: when computing multiple vectors (N>1) with no extra
        // batch dims, the shader expects `batch_stride_b/d` to act as per-column strides.
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_mul_mat_vec_q_f16`.
        // ZILLAMA_DISABLE_BATCH_N: Force disable batching for testing
        const batch_n = (std.posix.getenv("ZILLAMA_DISABLE_BATCH_N") == null) and (ne11 > 1);

        // DEBUG: Trace intermediate calculation for logits
        if (ne01 == 151936 and !batch_n) {
            const product_u64 = ne00 * ne01;
            std.debug.print("DEBUG_MULT: s0.dims=[{},{},{},{}]\n", .{
                s0.dims[0],
                s0.dims[1],
                s0.dims[2],
                s0.dims[3],
            });
            std.debug.print("DEBUG_MULT: ne00={} ne01={} ne00*ne01(u64)={} as_u32={}\n", .{
                ne00,
                ne01,
                product_u64,
                @as(u32, @intCast(product_u64)),
            });
            std.debug.print("DEBUG_MULT: EXPECTED: 4096*151936={}\n", .{@as(u64, 4096) * @as(u64, 151936)});
        }

        const batch_stride_a_matvec: u32 = if (batch_n) 0 else @intCast(ne00 * ne01);
        const batch_stride_b_matvec: u32 = if (batch_n) @intCast(ne10) else @intCast(ne10 * ne11);
        const batch_stride_d_matvec: u32 = if (batch_n) @intCast(ne0) else @intCast(ne0 * ne1);

        // DEBUG: Trace batch_stride calculation for logits
        if (ne01 == 151936) {
            std.debug.print("DEBUG_BATCH_STRIDE_CALC: ne00={} ne01={} batch_n={} batch_stride_a_matvec={}\n", .{
                ne00,
                ne01,
                batch_n,
                batch_stride_a_matvec,
            });
        }

        // Vendor lines 7130-7136: DEAD CODE - condition is logically impossible
        // Vendor checks: if (!dim01_contiguous(src0) && !qx_needs_dequant)
        // But qx_needs_dequant = x_non_contig (line 7030), so condition is:
        //   if (non_contiguous && contiguous) = always false!
        // CRITICAL FIX (Bug #19): Comment out this dead code path that should never execute
        // If enabled, it corrupts batch_stride_a for non-contiguous tensors!
        //
        // Original buggy code that we incorrectly ported:
        // const src0_contiguous = isDim01Contiguous(s0);
        // const src1_contiguous = isDim01Contiguous(s1);
        // if (!src0_contiguous) {
        //     batch_stride_a_matvec = @intCast(s0.strides[0] / src0_type_size);
        // }
        // if (!src1_contiguous) {
        //     batch_stride_b_matvec = @intCast(s1.strides[0] / src1_type_size);
        // }

        const trace_vsoftmax = std.posix.getenv("ZILLAMA_TRACE_VSOFTMAX") != null;
        const is_vsoftmax_shape = (ne00 == 4096 and ne01 == 128 and ne10 == 4096 and ne11 == 1 and ne03 == 1 and ne13 == 1 and ne12 >= ne02);
        const do_vsoftmax_trace = trace_vsoftmax and is_vsoftmax_shape and vsoftmax_trace_emitted < 4;

        const trace_p021 = std.posix.getenv("ZILLAMA_TRACE_P021") != null;
        const trace_p021_verbose = std.posix.getenv("ZILLAMA_TRACE_P021_VERBOSE") != null;
        const p021_check = @import("../p021_check.zig");

        // Keep a local alias to the permutation-check helper so that test code
        // can validate the same logic without importing heavy Vulkan modules.
        const isPermuted0213 = p021_check.isPermuted0213;

        // Permuted-0213 mat-vec fastpath.
        // Ported from vendor: ggml_vk_mul_mat_vec_p021_f16_f32.
        const p021_shape_ok = (ne11 == 1 and ne03 == 1 and ne13 == 1 and @mod(ne12, ne02) == 0);

        if (trace_p021_verbose) {
            const idx = g_p021_trace_counter.fetchAdd(1, .monotonic);
            if (idx < 32) {
                const p021_types_ok = (src0_type == .f16 and src1_type == .f32 and dst_type == .f32);
                const perm0 = isPermuted0213(s0);
                const perm1 = isPermuted0213(s1);
                const should = p021_types_ok and p021_check.shouldUseP021(s0, s1);

                std.debug.print(
                    "p021-why: shape_ok={} types_ok={} should={} Atype={s} Btype={s} Dtype={s} permA={} permB={} A.dims=({},{},{},{}) B.dims=({},{},{},{})\n",
                    .{
                        p021_shape_ok,
                        p021_types_ok,
                        should,
                        @tagName(src0_type),
                        @tagName(src1_type),
                        @tagName(dst_type),
                        perm0,
                        perm1,
                        ne00,
                        ne01,
                        ne02,
                        ne03,
                        ne10,
                        ne11,
                        ne12,
                        ne13,
                    },
                );
            }
        }
        if (src0_type == .f16 and src1_type == .f32 and dst_type == .f32 and
            !dev.disable_p021 and
            std.posix.getenv("ZILLAMA_DISABLE_P021") == null and
            p021_check.shouldUseP021(s0, s1))
        {
            // DEBUG: Log KQ matmul using P021 path
            if (std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null and ne00 == 128 and ne01 == 5) {
                std.debug.print("[KQ_P021] Using P021 permuted fastpath! ne02={} ne12={}\n", .{ ne02, ne12 });
            }

            // `shouldUseP021` validates gqa ratio and shapes/size limits.
            const gqa_ratio: u32 = @intCast(@divTrunc(ne12, ne02));
            const p = getPipelineForMulMatVecP021(ctx, gqa_ratio) orelse return OpError.NoPipeline;

            if (trace_p021) {
                const idx = g_p021_selected_trace_counter.fetchAdd(1, .monotonic);
                if (idx < 32) {
                    std.debug.print(
                        "p021-trace: gqa_ratio={} A({},{},{},{}) nb=({},{},{},{}) | B({},{},{}) | D({},{},{},{}) nb=({},{},{},{})\n",
                        .{
                            gqa_ratio,
                            ne00,
                            ne01,
                            ne02,
                            ne03,
                            s0.strides[0],
                            s0.strides[1],
                            s0.strides[2],
                            s0.strides[3],
                            ne10,
                            ne11,
                            ne12,
                            dst.dims[0],
                            dst.dims[1],
                            dst.dims[2],
                            dst.dims[3],
                            dst.strides[0],
                            dst.strides[1],
                            dst.strides[2],
                            dst.strides[3],
                        },
                    );
                }
            }

            const pc = push_constants.MatVecP021PushConstants{
                .ncols_x = @intCast(ne00),
                .nrows_x = @intCast(ne01),
                .nchannels_x = @intCast(ne02),
                .nchannels_y = @intCast(ne12),
                .b_offset = 0,
                .d_offset = 0,
                .fusion_flags = 0,
            };

            const src0_buf = getBufferInfo(s0, dev);
            const src1_buf = getBufferInfo(s1, dev);
            const dst_buf = getBufferInfo(dst, dev);

            if (trace_p021) {
                std.debug.print("DEBUG_P021: ncols_x={} nrows_x={} nchannels_x={} nchannels_y={} gqa_ratio={}\n", .{
                    pc.ncols_x,
                    pc.nrows_x,
                    pc.nchannels_x,
                    pc.nchannels_y,
                    gqa_ratio,
                });
                std.debug.print("DEBUG_P021: src0_offset={} src1_offset={} dst_offset={}\n", .{
                    src0_buf.offset,
                    src1_buf.offset,
                    dst_buf.offset,
                });
            }

            const descriptor_infos = [_]vk.DescriptorBufferInfo{
                src0_buf,
                src1_buf,
                dst_buf,
                dst_buf, // Fuse0 (unused)
                dst_buf, // Fuse1 (unused)
            };

            var workgroups_z: u32 = @intCast(ne12);
            if (gqa_ratio > 1) {
                workgroups_z = @intCast(@divTrunc(ne12, gqa_ratio));
            }

            const elements = [3]u32{ 1, @intCast(ne01), workgroups_z };

            if (trace_p021) {
                std.debug.print("DEBUG_P021: elements=[{},{},{}]\n", .{ elements[0], elements[1], elements[2] });
            }

            try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);

            // DEBUG: Check if P021 output is all zeros (decode bug investigation)
            if (std.posix.getenv("ZILLAMA_CHECK_P021_OUTPUT") != null and ne01 == 1 and ne00 == 128) {
                const vkd = dev.vkd orelse return OpError.NoDevice;
                const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

                // Force sync
                context_mod.ctx_end(subctx, vkd) catch return OpError.DispatchFailed;
                context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch return OpError.DispatchFailed;
                vkd.deviceWaitIdle(dev.device) catch return OpError.DispatchFailed;

                if (global_buf_ctx) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                        const dst_offset = buf_ctx.getTensorOffset(dst);
                        var output_sample: [8]f32 = undefined;

                        buffer.bufferRead(dst_gpu_buf, dst_offset, std.mem.asBytes(&output_sample).ptr, 8 * 4) catch {};

                        std.debug.print("[P021_OUT] First 8 values: ", .{});
                        for (output_sample) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        const all_zero = for (output_sample) |val| {
                            if (val != 0.0) break false;
                        } else true;

                        if (all_zero) {
                            std.debug.print("[P021_OUT] *** WARNING: All output values are ZERO! ***\n", .{});
                        }

                        // Restart context
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch return OpError.DispatchFailed;
                    }
                }
            }

            // Optional correctness spot-check for the p021 mat-vec fastpath.
            // This reads back a small slice and compares against a CPU reference dot product.
            // Enabled only for debugging because it synchronizes the device.
            const trace_p021_check_once = struct {
                var count: u32 = 0;
            };
            if (trace_p021_check_once.count < 4 and std.posix.getenv("ZILLAMA_CHECK_P021") != null) {
                trace_p021_check_once.count += 1;

                const trace_p021_dbg_once = struct {
                    var printed: bool = false;
                    var printed_a: bool = false;
                };

                // IMPORTANT: The op implementations record into the compute command buffer;
                // the buffer is submitted later by the graph runner. For readback-based
                // spot-checks we must explicitly end+submit+sync here, otherwise we will
                // read stale/undefined contents (often all zeros) and misdiagnose.
                const trace_dev2 = ctx.device orelse return;
                const vkd2 = trace_dev2.vkd orelse return;
                const compute_ctx2 = ctx.compute_ctx orelse return;

                context_mod.ctx_end(compute_ctx2, vkd2) catch {};
                context_mod.execute_staging_inputs(compute_ctx2);
                context_mod.submit(compute_ctx2, .null_handle, vkd2, trace_dev2.compute_queue.queue) catch {};
                vkd2.deviceWaitIdle(trace_dev2.device) catch {};
                context_mod.ctx_begin(compute_ctx2, trace_dev2.device, vkd2) catch {};
                context_mod.sync_buffers(null, compute_ctx2, false, vkd2) catch {};

                if (buffer_context.getGlobalContext()) |buf_ctx| {
                    const buf_a = buf_ctx.getTensorBuffer(s0) orelse return;
                    const buf_b = buf_ctx.getTensorBuffer(s1) orelse return;
                    const buf_d = buf_ctx.getTensorBuffer(dst) orelse return;

                    const base_a: u64 = buf_ctx.getTensorOffset(s0) + @as(u64, @intCast(s0.view_offs));
                    const base_b: u64 = buf_ctx.getTensorOffset(s1) + @as(u64, @intCast(s1.view_offs));
                    const base_d: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));

                    const K: usize = @intCast(ne00);
                    const M: usize = @intCast(ne01);
                    const channels_x: usize = @intCast(ne02);
                    const channels_y: usize = @intCast(ne12);
                    const gqa: usize = if (channels_x != 0) (channels_y / channels_x) else 1;

                    if (channels_x == 0 or channels_y == 0 or M == 0 or K == 0) return;

                    // Choose a non-trivial sample (cy,m) so the check is informative.
                    // Some early decode paths can produce zeros for certain channels/rows.
                    const cy_limit: usize = @min(channels_y, 4);
                    const probe_ms = [_]usize{ 0, 17, 123, if (M > 0) (M - 1) else 0 };

                    var picked_cy: ?usize = null;
                    var picked_m: usize = 0;
                    var picked_b_norm1: f32 = 0;
                    var picked_a_norm1: f32 = 0;

                    // Scratch buffers reused across probes.
                    var host_b = ctx.allocator.alloc(f32, K) catch return;
                    defer ctx.allocator.free(host_b);
                    var host_a = ctx.allocator.alloc(f16, K) catch return;
                    defer ctx.allocator.free(host_a);

                    for (0..cy_limit) |cy_probe| {
                        const cx_probe: usize = if (gqa != 0) (cy_probe / gqa) else 0;
                        if (cx_probe >= channels_x) continue;

                        const b_off = base_b + @as(u64, @intCast(cy_probe)) * @as(u64, @intCast(s1.strides[2]));
                        buffer.bufferRead(buf_b, b_off, @ptrCast(host_b.ptr), @as(u64, @intCast(K * @sizeOf(f32)))) catch continue;

                        var b_norm1: f32 = 0;
                        var b_min: f32 = host_b[0];
                        var b_max: f32 = host_b[0];
                        for (host_b) |v| b_norm1 += @abs(v);

                        if (!trace_p021_dbg_once.printed and cy_probe == 0 and b_norm1 < 1e-6) {
                            trace_p021_dbg_once.printed = true;
                            for (host_b) |v| {
                                b_min = @min(b_min, v);
                                b_max = @max(b_max, v);
                            }
                            std.debug.print(
                                "p021-check dbg: B(Q) near-zero? base_b={} view_offs={} stride0={} stride2={} b_off={} b_norm1={d:.6} b_min={d:.6} b_max={d:.6} b0=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
                                .{ base_b, s1.view_offs, s1.strides[0], s1.strides[2], b_off, b_norm1, b_min, b_max, host_b[0], host_b[1], host_b[2], host_b[3] },
                            );
                        }
                        if (b_norm1 < 1e-6) continue;

                        for (probe_ms) |m_probe| {
                            if (m_probe >= M) continue;
                            const a_off = base_a +
                                @as(u64, @intCast(m_probe)) * @as(u64, @intCast(s0.strides[1])) +
                                @as(u64, @intCast(cx_probe)) * @as(u64, @intCast(s0.strides[2]));
                            buffer.bufferRead(buf_a, a_off, @ptrCast(host_a.ptr), @as(u64, @intCast(K * @sizeOf(f16)))) catch continue;

                            var a_norm1: f32 = 0;
                            for (host_a) |v| a_norm1 += @abs(@as(f32, v));

                            if (!trace_p021_dbg_once.printed_a and b_norm1 >= 1e-6 and a_norm1 < 1e-6) {
                                trace_p021_dbg_once.printed_a = true;
                                var a_min: f32 = @as(f32, host_a[0]);
                                var a_max: f32 = @as(f32, host_a[0]);
                                for (host_a) |v| {
                                    const fv: f32 = @as(f32, v);
                                    a_min = @min(a_min, fv);
                                    a_max = @max(a_max, fv);
                                }
                                const s0_view_src_ptr: usize = if (s0.view_src) |vs| @intFromPtr(vs) else 0;
                                const s0_view_src2_ptr: usize = if (s0.view_src) |vs| if (vs.view_src) |vs2| @intFromPtr(vs2) else 0 else 0;

                                std.debug.print(
                                    "p021-check dbg: A(K) near-zero? op0={} base_a={} view_offs={} stride1={} stride2={} a_off={} a_norm1={d:.6} a_min={d:.6} a_max={d:.6} a0=[{d:.6},{d:.6},{d:.6},{d:.6}] (cy={} cx={} m={}) | buf_a={x} buf_b={x} buf_d={x} | s0_ptr={x} s0_view_src={x} s0_view_src2={x}\n",
                                    .{
                                        @intFromEnum(s0.op),
                                        base_a,
                                        s0.view_offs,
                                        s0.strides[1],
                                        s0.strides[2],
                                        a_off,
                                        a_norm1,
                                        a_min,
                                        a_max,
                                        @as(f32, host_a[0]),
                                        @as(f32, host_a[1]),
                                        @as(f32, host_a[2]),
                                        @as(f32, host_a[3]),
                                        cy_probe,
                                        cx_probe,
                                        m_probe,
                                        @intFromEnum(buf_a.buffer),
                                        @intFromEnum(buf_b.buffer),
                                        @intFromEnum(buf_d.buffer),
                                        @intFromPtr(s0),
                                        s0_view_src_ptr,
                                        s0_view_src2_ptr,
                                    },
                                );
                            }
                            if (a_norm1 < 1e-6) continue;

                            picked_cy = cy_probe;
                            picked_m = m_probe;
                            picked_b_norm1 = b_norm1;
                            picked_a_norm1 = a_norm1;
                            break;
                        }

                        if (picked_cy != null) break;
                    }

                    const cy = picked_cy orelse {
                        std.debug.print(
                            "p021-check #{d}: shader={s} K={} M={} channels_x={} channels_y={} (could not find non-zero probe)\n",
                            .{ trace_p021_check_once.count, p.name, K, M, channels_x, channels_y },
                        );
                        return;
                    };
                    const m = picked_m;
                    const cx: usize = if (gqa != 0) (cy / gqa) else 0;

                    // CPU dot for comparison (only f16/f32 path; quantized A not supported here)
                    var out_cpu: f32 = 0;
                    var i: usize = 0;
                    while (i < K) : (i += 1) {
                        out_cpu += @as(f32, host_a[i]) * host_b[i];
                    }

                    // Read GPU output for dst[m, cy]
                    const dst_off = base_d +
                        @as(u64, @intCast(m)) * @as(u64, @intCast(dst.strides[0])) +
                        @as(u64, @intCast(cy)) * @as(u64, @intCast(dst.strides[1]));
                    var out_gpu: f32 = 0;
                    buffer.bufferRead(buf_d, dst_off, @ptrCast(&out_gpu), @sizeOf(f32)) catch return;

                    const diff = @abs(out_gpu - out_cpu);
                    std.debug.print(
                        "p021-check: cy={} cx={} m={} K={} b_norm1={d:.6} a_norm1={d:.6} gpu={d:.6} cpu={d:.6} diff={d:.6}\n",
                        .{ cy, cx, m, K, picked_b_norm1, picked_a_norm1, out_gpu, out_cpu, diff },
                    );
                }
            }
            return;
        }

        // For non-permuted mat-vec path: choose the appropriate mat-vec pipeline.
        // Use specialized quantized mat-vec for contiguous weights when available.
        const s0_contig = isDim01Contiguous(s0);
        const s1_contig = isDim01Contiguous(s1);
        const dst_contig = isDim01Contiguous(dst);

        const use_nc_path = !(s0_contig and s1_contig and dst_contig);

        // DEBUG: Trace logits operation path selection
        if (ne01 == 151936) {
            const s0_name = std.mem.sliceTo(&s0.name, 0);
            const s1_name = std.mem.sliceTo(&s1.name, 0);
            const dst_name = std.mem.sliceTo(&dst.name, 0);
            std.debug.print("DEBUG_LOGITS_PATH: s0='{s}' s1='{s}' dst='{s}'\n", .{ s0_name, s1_name, dst_name });
            std.debug.print("DEBUG_LOGITS_PATH: s1.op={}\n", .{s1.op});
            if (s1.src[0]) |src| {
                const src0_name = std.mem.sliceTo(&src.name, 0);
                std.debug.print("DEBUG_LOGITS_PATH: s1.src[0]='{s}' op={}\n", .{ src0_name, src.op });
            }
            if (s1.src[1]) |src| {
                const src1_name = std.mem.sliceTo(&src.name, 0);
                std.debug.print("DEBUG_LOGITS_PATH: s1.src[1]='{s}' op={}\n", .{ src1_name, src.op });
            }
            std.debug.print("DEBUG_LOGITS_PATH: s0_type={} s1_type={} dst_type={}\n", .{ src0_type, src1_type, dst_type });
            std.debug.print("DEBUG_LOGITS_PATH: s0_contig={} s1_contig={} dst_contig={} use_nc_path={}\n", .{ s0_contig, s1_contig, dst_contig, use_nc_path });
            std.debug.print("DEBUG_LOGITS_PATH: s0.dims=[{},{},{},{}] s0.strides=[{},{},{},{}]\n", .{
                s0.dims[0],    s0.dims[1],    s0.dims[2],    s0.dims[3],
                s0.strides[0], s0.strides[1], s0.strides[2], s0.strides[3],
            });
            // For Q6_K: expected strides[0]=210 bytes (one block), strides[1]=num_blocks_in_row*210
            const q6k_blocks_per_row: i64 = @divTrunc(s0.dims[0], 256); // 4096/256=16
            const q6k_expected_stride1: i64 = q6k_blocks_per_row * 210; // 16*210=3360
            std.debug.print("DEBUG_Q6K_STRIDE: expected_stride[1]={} actual_stride[1]={} MATCH={}\n", .{
                q6k_expected_stride1,
                s0.strides[1],
                q6k_expected_stride1 == s0.strides[1],
            });
            std.debug.print("DEBUG_LOGITS_PATH: s1.dims=[{},{},{},{}] s1.strides=[{},{},{},{}]\n", .{
                s1.dims[0],    s1.dims[1],    s1.dims[2],    s1.dims[3],
                s1.strides[0], s1.strides[1], s1.strides[2], s1.strides[3],
            });
            std.debug.print("DEBUG_LOGITS_PATH: dst.dims=[{},{},{},{}] dst.strides=[{},{},{},{}]\n", .{
                dst.dims[0],    dst.dims[1],    dst.dims[2],    dst.dims[3],
                dst.strides[0], dst.strides[1], dst.strides[2], dst.strides[3],
            });
        }

        // DEBUG: Show which shader pipeline was selected for logits
        if (ne01 == 151936 and std.posix.getenv("ZILLAMA_VERIFY_WEIGHTS") != null) {
            // Verify weight data exists on CPU and try to read back from GPU
            if (s0.data) |cpu_data| {
                const cpu_bytes: [*]const u8 = @ptrCast(cpu_data);
                std.debug.print("DEBUG_WEIGHT_VERIFY: CPU data first 8 bytes: {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2}\n", .{
                    cpu_bytes[0],
                    cpu_bytes[1],
                    cpu_bytes[2],
                    cpu_bytes[3],
                    cpu_bytes[4],
                    cpu_bytes[5],
                    cpu_bytes[6],
                    cpu_bytes[7],
                });

                // Try to read back from GPU buffer to verify upload
                if (std.posix.getenv("ZILLAMA_VERIFY_GPU_WEIGHTS") != null) {
                    if (buffer_context.getGlobalContext()) |buf_ctx| {
                        if (buf_ctx.getTensorBuffer(s0)) |gpu_buf| {
                            const offset: u64 = buf_ctx.getTensorOffset(s0);
                            var gpu_bytes: [8]u8 = undefined;
                            buffer.bufferRead(gpu_buf, offset, &gpu_bytes, 8) catch |err| {
                                std.debug.print("DEBUG_GPU_READ: Failed to read GPU buffer: {}\n", .{err});
                            };
                            std.debug.print("DEBUG_GPU_VERIFY: GPU data first 8 bytes: {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2} {x:0>2}\n", .{
                                gpu_bytes[0], gpu_bytes[1], gpu_bytes[2], gpu_bytes[3],
                                gpu_bytes[4], gpu_bytes[5], gpu_bytes[6], gpu_bytes[7],
                            });
                            const match = std.mem.eql(u8, cpu_bytes[0..8], &gpu_bytes);
                            std.debug.print("DEBUG_GPU_VERIFY: CPU==GPU: {}\n", .{match});
                        }
                    }
                }
            } else {
                std.debug.print("DEBUG_WEIGHT_VERIFY: CPU data is NULL!\n", .{});
            }

            // Also check input tensor (s1) - should have CPU data or be null (GPU-only)
            std.debug.print("DEBUG_INPUT_VERIFY: s1.data={?*} type={} dims=[{},{},{},{}]\n", .{
                s1.data,
                s1.type_,
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
            });
            const name_len = std.mem.indexOf(u8, &s1.name, &[_]u8{0}) orelse s1.name.len;
            std.debug.print("DEBUG_INPUT_SRC: s1.op={} s1.name={s}\n", .{
                s1.op,
                s1.name[0..name_len],
            });

            if (s1.data) |input_data| {
                const input_f32: [*]const f32 = @ptrCast(@alignCast(input_data));
                std.debug.print("DEBUG_INPUT_VERIFY: CPU first 8 f32 values: ", .{});
                const count: usize = @min(@as(usize, @intCast(ne10)), 8);
                for (0..count) |i| {
                    std.debug.print("{d:.4} ", .{input_f32[i]});
                }
                std.debug.print("\n", .{});
            }

            // Read back GPU input tensor to verify what the shader actually sees
            if (std.posix.getenv("ZILLAMA_VERIFY_GPU_INPUT") != null) {
                if (buffer_context.getGlobalContext()) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(s1)) |gpu_input_buf| {
                        const input_offset: u64 = buf_ctx.getTensorOffset(s1);
                        const read_count: usize = @min(@as(usize, @intCast(ne10)), 16);
                        var gpu_input_f32: [16]f32 = undefined;
                        const byte_slice = std.mem.sliceAsBytes(gpu_input_f32[0..read_count]);
                        buffer.bufferRead(gpu_input_buf, input_offset, byte_slice.ptr, read_count * @sizeOf(f32)) catch |err| {
                            std.debug.print("DEBUG_GPU_INPUT_READ: Failed to read GPU input buffer: {}\n", .{err});
                        };
                        std.debug.print("DEBUG_GPU_INPUT: buffer={x} offset={} tensor_ptr={x} First {} f32: ", .{ @intFromPtr(gpu_input_buf), input_offset, @intFromPtr(s1), read_count });
                        for (0..read_count) |i| {
                            std.debug.print("{d:.4} ", .{gpu_input_f32[i]});
                        }
                        std.debug.print("\n", .{});

                        // Check for NaN/Inf
                        var has_nan = false;
                        var has_inf = false;
                        for (0..read_count) |i| {
                            if (std.math.isNan(gpu_input_f32[i])) has_nan = true;
                            if (std.math.isInf(gpu_input_f32[i])) has_inf = true;
                        }
                        std.debug.print("DEBUG_GPU_INPUT: has_nan={} has_inf={}\n", .{ has_nan, has_inf });
                    }
                }
            }
        }

        const K = ne00;
        const cols: u32 = @intCast(ne11);

        // For NC path: compute strides in vendor format (elements for f16, bytes/sizeof for others)
        // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_mul_mat_vec_nc_f16_f32
        // NOTE: These will be recalculated later if using scratch buffers
        var row_stride_x = if (use_nc_path) @as(u32, @intCast(s0.strides[1] / @sizeOf(f16))) else 0;
        var channel_stride_x = if (use_nc_path) @as(u32, @intCast(s0.strides[2] / @sizeOf(f16))) else 0;
        var channel_stride_y = if (use_nc_path) @as(u32, @intCast(s1.strides[2] / @sizeOf(f32))) else 0;
        var nb03 = if (use_nc_path) @as(u32, @intCast(s0.strides[3] / @sizeOf(f16))) else 0;
        var nb13 = if (use_nc_path) @as(u32, @intCast(s1.strides[3] / @sizeOf(f32))) else 0;
        var nb23 = if (use_nc_path) @as(u32, @intCast(dst.strides[3] / @sizeOf(f32))) else 0;
        const channel_x_divisor = if (use_nc_path) @as(u32, @intCast(@divTrunc(ne12, ne02))) else 0;

        // Special handling for non-contiguous tensors: scratch copy into contiguous buffers.
        var s0_temp: graph.GgmlTensor = undefined;
        var s1_temp: graph.GgmlTensor = undefined;
        var dst_temp: graph.GgmlTensor = undefined;

        // Determine batch_n_mode early to select correct NUM_COLS
        // batch_n_mode: when ne11 > 1, process all columns in one workgroup (requires ne12*ne13==1)
        // ZILLAMA_DISABLE_BATCH_N: Force disable batching for testing
        const will_use_batch_n_mode = (std.posix.getenv("ZILLAMA_DISABLE_BATCH_N") == null) and (ne11 > 1 and ne12 * ne13 == 1);

        // DEBUG: Log KQ matmul path selection
        if (std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null and ne00 == 128 and ne01 == 5) {
            std.debug.print("[KQ_PATH] use_nc_path={} will_use_batch_n_mode={} ne11={} ne12={} ne13={}\n", .{
                use_nc_path, will_use_batch_n_mode, ne11, ne12, ne13,
            });
            std.debug.print("[KQ_PATH] s0_contig={} s1_contig={} dst_contig={}\n", .{
                s0_contig, s1_contig, dst_contig,
            });
        }

        // Get pipeline for mat-vec operation
        // When batch_n_mode=true: use min(ne11, 8) columns (shader processes all columns in one workgroup)
        // When batch_n_mode=false: use 1 column (each workgroup processes one column)
        const n_cols_for_pipeline: u32 = if (will_use_batch_n_mode)
            @min(cols, ops.MUL_MAT_VEC_MAX_COLS)
        else
            1;

        const p_vec = if (use_nc_path)
            getPipelineForMulMatVecNC(ctx, src0_type, src1_type) orelse {
                std.debug.print("ERROR: getMulMatVecNC returned null! src0_type={} src1_type={}\n", .{ src0_type, src1_type });
                return OpError.NoPipeline;
            }
        else
            getPipelineForMulMatVec(ctx, src0_type, src1_type, dst_type, n_cols_for_pipeline) orelse {
                std.debug.print("ERROR: getMulMatVec returned null! src0_type={} src1_type={} dst_type={} n_cols_requested={}\n", .{ src0_type, src1_type, dst_type, n_cols_for_pipeline });
                return OpError.NoPipeline;
            };

        // DEBUG: Log KQ matmul pipeline selection
        if (std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null and ne00 == 128 and ne01 == 5) {
            const pipeline_path = if (use_nc_path) "NC" else "REGULAR";
            std.debug.print("[KQ_PIPELINE] Using {s} matvec path, n_cols_for_pipeline={}\n", .{
                pipeline_path, n_cols_for_pipeline,
            });
        }

        var s0_buf = getBufferInfo(s0, dev);
        var s1_buf = getBufferInfo(s1, dev);
        var dst_buf = getBufferInfo(dst, dev);

        var use_scratch = false;
        if (use_nc_path and global_buf_ctx != null) {
            // CRITICAL FIX: Only use scratch buffers for CPU tensors that need GPU upload
            // For GPU tensors (s0.buffer != null means already on GPU), use NC shader directly
            // with the proper strides - no need for scratch copy
            const s0_on_gpu = s0.buffer != null;
            const s1_on_gpu = s1.buffer != null;
            use_scratch = !s0_on_gpu and !s1_on_gpu;

            if (!use_scratch and (s0_on_gpu or s1_on_gpu)) {
                // GPU tensors: NC shader will use original buffers with non-contiguous strides
                // No scratch needed - strides already calculated correctly from s0/s1
            } else if (use_scratch) {
                // CPU tensors: need scratch buffers and CPU-to-GPU upload
                const buf_ctx = global_buf_ctx.?;

                // Create contiguous scratch versions for src0/src1/dst
                s0_temp = makeContigScratch(s0);
                s1_temp = makeContigScratch(s1);
                dst_temp = makeContigScratch(dst);

                s0_temp.buffer = null;
                s1_temp.buffer = null;
                dst_temp.buffer = null;

                if (s0_temp.dims[0] > 0) {
                    _ = buf_ctx.allocateForTensor(&s0_temp) catch return OpError.OutOfMemory;
                    if (s0.data != null) {
                        // Upload data for source tensors only.
                        _ = buf_ctx.allocateAndUpload(&s0_temp) catch return OpError.OutOfMemory;
                    }
                }
                if (s1_temp.dims[0] > 0) {
                    _ = buf_ctx.allocateForTensor(&s1_temp) catch return OpError.OutOfMemory;
                    if (s1.data != null) {
                        _ = buf_ctx.allocateAndUpload(&s1_temp) catch return OpError.OutOfMemory;
                    }
                }
                if (dst_temp.dims[0] > 0) {
                    _ = buf_ctx.allocateForTensor(&dst_temp) catch return OpError.OutOfMemory;
                }

                s0_buf = getBufferInfo(&s0_temp, dev);
                s1_buf = getBufferInfo(&s1_temp, dev);
                dst_buf = getBufferInfo(&dst_temp, dev);

                // CRITICAL FIX: Recalculate strides from scratch buffers (contiguous layout)
                // The shader operates on scratch buffers, so it needs their strides, not the original tensor strides!
                row_stride_x = @as(u32, @intCast(s0_temp.strides[1] / @sizeOf(f16)));
                channel_stride_x = @as(u32, @intCast(s0_temp.strides[2] / @sizeOf(f16)));
                channel_stride_y = @as(u32, @intCast(s1_temp.strides[2] / @sizeOf(f32)));
                nb03 = @as(u32, @intCast(s0_temp.strides[3] / @sizeOf(f16)));
                nb13 = @as(u32, @intCast(s1_temp.strides[3] / @sizeOf(f32)));
                nb23 = @as(u32, @intCast(dst_temp.strides[3] / @sizeOf(f32)));
            }
        }

        // Build push constants based on path (NC or regular)
        if (use_nc_path) {
            // NC path: use MatVecNcPushConstants with row/channel strides
            // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_mul_mat_vec_nc_f16_f32
            const pc = push_constants.MatVecNcPushConstants{
                .ncols_x = @intCast(K),
                .nrows_x = @intCast(ne01),
                .row_stride_x = row_stride_x,
                .channel_stride_x = channel_stride_x,
                .channel_stride_y = channel_stride_y,
                .channel_x_divisor = channel_x_divisor,
                .ne12 = @intCast(ne12),
                .b_offset = 0,
                .d_offset = 0,
                .nb03 = nb03,
                .nb13 = nb13,
                .nb23 = nb23,
                .fusion_flags = 0,
            };

            var descriptor_infos = [_]vk.DescriptorBufferInfo{
                s0_buf,
                s1_buf,
                dst_buf,
                dst_buf, // Fuse0 (unused)
                dst_buf, // Fuse1 (unused)
            };

            const max_groups_x: u32 = dev.properties.limits.max_compute_work_group_count[0];
            var groups_x: u32 = @intCast(ne01);
            var groups_z: u32 = 1;
            if (groups_x > max_groups_x) {
                groups_z = 64;
                groups_x = @intCast((@as(u64, groups_x) + @as(u64, groups_z) - 1) / @as(u64, groups_z));
            }
            // CRITICAL FIX: Dispatch grid should be [groups_x, ne01, ne12*ne13]
            // - X: workgroups for parallelization
            // - Y: matrix rows (row_x in shader = gl_GlobalInvocationID.y, should be 0 to ne01-1)
            // - Z: heads/channels (channel in shader = gl_GlobalInvocationID.z, should be 0 to ne12*ne13-1)
            const elements = [3]u32{ groups_x, @intCast(ne01), @intCast(ne12 * ne13) };

            // DEBUG: Log KQ NC push constants
            if (ne00 == 128 and ne01 == 5 and std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null) {
                std.debug.print("[KQ_NC_PC] use_scratch={} ncols_x={} nrows_x={} K={}\n", .{ use_scratch, pc.ncols_x, pc.nrows_x, K });
                std.debug.print("[KQ_NC_PC] row_stride_x={} channel_stride_x={} channel_stride_y={}\n", .{
                    pc.row_stride_x,
                    pc.channel_stride_x,
                    pc.channel_stride_y,
                });
                std.debug.print("[KQ_NC_PC] channel_x_divisor={} ne12={} nb03={} nb13={} nb23={}\n", .{
                    pc.channel_x_divisor,
                    pc.ne12,
                    pc.nb03,
                    pc.nb13,
                    pc.nb23,
                });
                std.debug.print("[KQ_NC_PC] elements=[{},{},{}] groups_x={} groups_z={}\n", .{
                    elements[0],
                    elements[1],
                    elements[2],
                    groups_x,
                    groups_z,
                });
                std.debug.print("[KQ_NC_PC] s0.strides=[{},{},{},{}] s1.strides=[{},{},{},{}]\n", .{
                    s0.strides[0],
                    s0.strides[1],
                    s0.strides[2],
                    s0.strides[3],
                    s1.strides[0],
                    s1.strides[1],
                    s1.strides[2],
                    s1.strides[3],
                });
                if (use_scratch) {
                    std.debug.print("[KQ_NC_PC] s0_temp.strides=[{},{},{},{}] s1_temp.strides=[{},{},{},{}]\n", .{
                        s0_temp.strides[0],
                        s0_temp.strides[1],
                        s0_temp.strides[2],
                        s0_temp.strides[3],
                        s1_temp.strides[0],
                        s1_temp.strides[1],
                        s1_temp.strides[2],
                        s1_temp.strides[3],
                    });
                    std.debug.print("[KQ_NC_PC] STRIDE MISMATCH! Should use s0_temp strides but using s0 strides!\n", .{});
                    std.debug.print("[KQ_NC_PC] row_stride_x should be {} but is {}\n", .{
                        s0_temp.strides[1] / @sizeOf(f16),
                        row_stride_x,
                    });
                }
            }

            if (ne01 == 151936) {
                std.debug.print("DEBUG_NC_LOGITS: K={} nrows={} ne12={} ne13={}\n", .{ K, ne01, ne12, ne13 });
                std.debug.print("DEBUG_NC_LOGITS: row_stride_x={} channel_stride_x={} channel_stride_y={} channel_x_divisor={}\n", .{
                    row_stride_x,
                    channel_stride_x,
                    channel_stride_y,
                    channel_x_divisor,
                });
                std.debug.print("DEBUG_NC_LOGITS: elements=[{},{},{}] (groups_x={} groups_z={})\n", .{ elements[0], elements[1], elements[2], groups_x, groups_z });
                std.debug.print("DEBUG_NC_LOGITS: s0_offset={} s1_offset={} dst_offset={} use_scratch={}\n", .{ s0_buf.offset, s1_buf.offset, dst_buf.offset, use_scratch });
            }

            try dispatchPipeline(ctx, p_vec, &descriptor_infos, std.mem.asBytes(&pc), elements);

            // DEBUG: Check KQ attention scores for NC path
            if (ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5 and std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null) {
                const vkd = dev.vkd orelse return OpError.NoDevice;
                const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

                // Force sync
                context_mod.ctx_end(subctx, vkd) catch return OpError.DispatchFailed;
                context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch return OpError.DispatchFailed;
                vkd.deviceWaitIdle(dev.device) catch return OpError.DispatchFailed;

                // Read KQ scores for tokens 1 and 3 (head 0)
                // KQ tensor: [5, 5, 32, 1] with strides=[4, 20, 100, 3200]
                // Token 1 (dim1=1), head 0: starts at stride[1] * 1 = 20 bytes
                // Token 3 (dim1=3), head 0: starts at stride[1] * 3 = 60 bytes
                if (global_buf_ctx) |buf_ctx| {
                    if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                        const dst_offset = buf_ctx.getTensorOffset(dst);
                        var tok1_scores: [5]f32 = undefined; // 5 KV positions for token 1
                        var tok3_scores: [5]f32 = undefined; // 5 KV positions for token 3

                        const tok1_offset: u64 = dst_offset + 20; // stride[1] * 1
                        const tok3_offset: u64 = dst_offset + 60; // stride[1] * 3

                        buffer.bufferRead(dst_gpu_buf, tok1_offset, std.mem.asBytes(&tok1_scores).ptr, 5 * 4) catch {};
                        buffer.bufferRead(dst_gpu_buf, tok3_offset, std.mem.asBytes(&tok3_scores).ptr, 5 * 4) catch {};

                        std.debug.print("[KQ_SCORES_NC] Token 1 scores (head 0): ", .{});
                        for (tok1_scores) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        std.debug.print("[KQ_SCORES_NC] Token 3 scores (head 0): ", .{});
                        for (tok3_scores) |val| std.debug.print("{d:.6} ", .{val});
                        std.debug.print("\n", .{});

                        if (std.mem.eql(u8, std.mem.asBytes(&tok1_scores), std.mem.asBytes(&tok3_scores))) {
                            std.debug.print("[KQ_SCORES_NC] *** BUG FOUND: Tokens 1 and 3 have IDENTICAL attention scores! ***\n", .{});
                        } else {
                            std.debug.print("[KQ_SCORES_NC] Tokens 1 and 3 have DIFFERENT attention scores (correct)\n", .{});
                        }

                        // Restart context for subsequent operations
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch return OpError.DispatchFailed;
                    }
                }
            }

            return;
        }

        // Regular (contiguous) mat-vec path using MatVecPushConstants
        // When using scratch buffers, recompute strides for contiguous layout
        // CRITICAL FIX (Bug #18): Use will_use_batch_n_mode instead of raw ne11 > 1 check
        // This ensures we respect ZILLAMA_DISABLE_BATCH_N env var and ne12*ne13 condition
        // Vendor: stride_batch_x = batch_n ? 0 : ne00*ne01 (line 7126)
        //         stride_batch_y = batch_n ? ne10 : ne10*ne11 (line 7127)
        //         stride_batch_d = batch_n ? ne20 : ne20*ne21 (line 7128)
        const actual_batch_stride_a = if (use_scratch)
            (if (will_use_batch_n_mode) 0 else @as(u32, @intCast(ne00 * ne01)))
        else
            batch_stride_a_matvec;
        const actual_batch_stride_b = if (use_scratch)
            (if (will_use_batch_n_mode) @as(u32, @intCast(ne10)) else @as(u32, @intCast(ne10 * ne11)))
        else
            batch_stride_b_matvec;
        const actual_batch_stride_d = if (use_scratch)
            (if (will_use_batch_n_mode) @as(u32, @intCast(ne0)) else @as(u32, @intCast(ne0 * ne1)))
        else
            batch_stride_d_matvec;

        // IMPORTANT: Vendor code passes ne10 for both stride_a and stride_b!
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:7166
        // They pass: {ne00, ne10, ne10, ne01, ...} for {ncols, stride_a, stride_b, stride_d, ...}
        const vendor_stride_a: u32 = @intCast(ne10);
        const vendor_stride_b: u32 = @intCast(ne10);
        const vendor_stride_d: u32 = @intCast(ne01);

        const pc = push_constants.MatVecPushConstants{
            .ncols = @intCast(K),
            .stride_a = vendor_stride_a, // Vendor uses ne10
            .stride_b = vendor_stride_b, // Vendor uses ne10
            .stride_d = vendor_stride_d, // Vendor uses ne01
            .batch_stride_a = actual_batch_stride_a,
            .batch_stride_b = actual_batch_stride_b,
            .batch_stride_d = actual_batch_stride_d,
            .fusion_flags = 0,
            .ne02 = @intCast(ne02),
            .ne12 = @intCast(ne12),
            .broadcast2 = @intCast(r2),
            .broadcast3 = @intCast(r3),
        };

        var descriptor_infos = [_]vk.DescriptorBufferInfo{
            s0_buf, // Binding 0: weight matrix (A)
            s1_buf, // Binding 1: input vector (B)
            dst_buf, // Binding 2: output vector (D)
            dst_buf, // Binding 3: Fuse0 (unused)
            dst_buf, // Binding 4: Fuse1 (unused)
        };

        // DEBUG: Verify descriptor bindings for logits operation
        if (ne01 == 151936) {
            std.debug.print("DEBUG_LOGITS_DESCRIPTORS: binding0(weight)={} binding1(input)={} binding2(output)={}\n", .{
                descriptor_infos[0].buffer,
                descriptor_infos[1].buffer,
                descriptor_infos[2].buffer,
            });
            std.debug.print("DEBUG_LOGITS_OFFSETS: binding0_off={} binding1_off={} binding2_off={}\n", .{
                descriptor_infos[0].offset,
                descriptor_infos[1].offset,
                descriptor_infos[2].offset,
            });
            std.debug.print("DEBUG_LOGITS_TENSOR_DIMS: s1(input)=[{},{},{},{}] s1_buffer={?*}\n", .{
                s1.dims[0], s1.dims[1], s1.dims[2], s1.dims[3], s1.buffer,
            });
            std.debug.print("DEBUG_LOGITS_VIEW_OFFS: s0.view_offs={} s1.view_offs={} dst.view_offs={}\n", .{
                s0.view_offs,
                s1.view_offs,
                dst.view_offs,
            });
            // Check buffer sizes
            const s1_expected_size = s1.dims[0] * s1.dims[1] * s1.dims[2] * s1.dims[3] * 4; // f32 = 4 bytes
            std.debug.print("DEBUG_LOGITS_BUFFER_SIZE: s1 expected_bytes={} ({}x{}x{}x{} f32)\n", .{
                s1_expected_size,
                s1.dims[0],
                s1.dims[1],
                s1.dims[2],
                s1.dims[3],
            });
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(s1)) |s1_vk_buf| {
                    std.debug.print("DEBUG_LOGITS_BUFFER_SIZE: s1 actual_buffer_size={}\n", .{s1_vk_buf.size});

                    // DEBUG: Read input buffer to check for all-zero values
                    if (std.posix.getenv("ZILLAMA_DEBUG_LOGITS_INPUT") != null and ne01 == 151936 and ne11 == 1) {
                        // Decode step: check if logits input is all zeros
                        const s1_offset = buf_ctx.getTensorOffset(s1);
                        var input_sample: [16]f32 = undefined;

                        buffer.bufferRead(s1_vk_buf, s1_offset, std.mem.asBytes(&input_sample).ptr, 16 * 4) catch {};

                        std.debug.print("DEBUG_LOGITS_INPUT: First 16 values: ", .{});
                        for (input_sample) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        const all_zero = for (input_sample) |v| {
                            if (v != 0.0) break false;
                        } else true;

                        if (all_zero) {
                            std.debug.print("DEBUG_LOGITS_INPUT: *** INPUT IS ALL ZEROS! ***\n", .{});
                        }
                    }

                    // DEBUG: Read first 8 f32 values from columns 1 and 3 to check if they're identical
                    if (std.posix.getenv("ZILLAMA_DEBUG_INPUT_BUFFER") != null and ne11 >= 4) {
                        const s1_offset = buf_ctx.getTensorOffset(s1);
                        var col1_data: [8]f32 = undefined;
                        var col3_data: [8]f32 = undefined;

                        // getTensorOffset returns u64, work with u64 throughout
                        const ne10_u64: u64 = @intCast(ne10);
                        const col1_offset: u64 = s1_offset + 1 * ne10_u64 * 4; // Column 1 starts at ne10 elements
                        const col3_offset: u64 = s1_offset + 3 * ne10_u64 * 4; // Column 3 starts at 3*ne10 elements

                        buffer.bufferRead(s1_vk_buf, col1_offset, std.mem.asBytes(&col1_data).ptr, 8 * 4) catch {};
                        buffer.bufferRead(s1_vk_buf, col3_offset, std.mem.asBytes(&col3_data).ptr, 8 * 4) catch {};

                        std.debug.print("DEBUG_INPUT_BUFFER: Column 1 first 8: ", .{});
                        for (col1_data) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        std.debug.print("DEBUG_INPUT_BUFFER: Column 3 first 8: ", .{});
                        for (col3_data) |v| std.debug.print("{d:.4} ", .{v});
                        std.debug.print("\n", .{});

                        if (std.mem.eql(u8, std.mem.asBytes(&col1_data), std.mem.asBytes(&col3_data))) {
                            std.debug.print("DEBUG_INPUT_BUFFER: Columns 1 and 3 are IDENTICAL!\n", .{});
                        } else {
                            std.debug.print("DEBUG_INPUT_BUFFER: Columns 1 and 3 are DIFFERENT\n", .{});
                        }
                    }
                }
            }
        }

        const max_groups_x: u32 = dev.properties.limits.max_compute_work_group_count[0];
        var groups_x: u32 = @intCast(ne01);
        var groups_z: u32 = 1;
        if (groups_x > max_groups_x) {
            groups_z = 64;
            groups_x = @intCast((@as(u64, groups_x) + @as(u64, groups_z) - 1) / @as(u64, groups_z));
        }
        // CRITICAL FIX: Vendor ALWAYS dispatches with Y = ne12 * ne13, regardless of batch_n mode!
        // batch_n only affects batch strides in push constants, NOT dispatch dimensions.
        // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp:7183
        const batch_n_mode = will_use_batch_n_mode;
        const elements = [3]u32{ groups_x, @intCast(ne12 * ne13), groups_z };

        // DEBUG: Trace logits operation push constants (regular path)
        if (std.posix.getenv("ZILLAMA_DEBUG_LOGITS_REGULAR") != null and ne01 == 151936) {
            std.debug.print("DEBUG_LOGITS_REGULAR: pipeline={s} batch_n_mode={}\n", .{ p_vec.name, batch_n_mode });
            std.debug.print("DEBUG_LOGITS_REGULAR: ncols={} stride_a={} stride_b={} stride_d={}\n", .{
                pc.ncols,
                pc.stride_a,
                pc.stride_b,
                pc.stride_d,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: batch_stride_a={} batch_stride_b={} batch_stride_d={}\n", .{
                pc.batch_stride_a,
                pc.batch_stride_b,
                pc.batch_stride_d,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: ne02={} ne12={} broadcast2={} broadcast3={}\n", .{
                pc.ne02,
                pc.ne12,
                pc.broadcast2,
                pc.broadcast3,
            });
            std.debug.print("DEBUG_LOGITS_REGULAR: elements=[{},{},{}] use_scratch={}\n", .{ elements[0], elements[1], elements[2], use_scratch });
            std.debug.print("DEBUG_LOGITS_REGULAR: s0_offset={} s1_offset={} dst_offset={}\n", .{ s0_buf.offset, s1_buf.offset, dst_buf.offset });
            std.debug.print("DEBUG_LOGITS_REGULAR: ne00={} ne01={} ne10={} ne11={}\n", .{ ne00, ne01, ne10, ne11 });
            std.debug.print("DEBUG_LOGITS_REGULAR: stride_a should be ne10={} but we pass stride_a={}\n", .{ ne10, pc.stride_a });
        }

        if (std.posix.getenv("ZILLAMA_TRACE_MATMUL") != null and cols <= 64 and elements[1] <= 64 and matvec_trace_emitted < 8) {
            // Selective tracing for mat-vec: only print small cases to reduce noise.
            std.debug.print(
                "matvec-trace: shader={s} cols={} ncols={} stride_a={} stride_b={} stride_d={} batch_stride_a={} batch_stride_b={} batch_stride_d={} broadcast2={} broadcast3={} groups_x={} groups_z={} src1.off={} dst.off={} elements=({},{},{})\n",
                .{
                    p_vec.name,
                    cols,
                    pc.ncols,
                    pc.stride_a,
                    pc.stride_b,
                    pc.stride_d,
                    pc.batch_stride_a,
                    pc.batch_stride_b,
                    pc.batch_stride_d,
                    pc.broadcast2,
                    pc.broadcast3,
                    elements[0],
                    elements[2],
                    descriptor_infos[1].offset,
                    descriptor_infos[2].offset,
                    elements[0],
                    elements[1],
                    elements[2],
                },
            );
            matvec_trace_emitted += 1;
        }

        // Single dispatch with y-batching: elements[1]=ne11 means shader processes all columns
        // via gl_GlobalInvocationID.y (batch_idx from 0 to ne11-1)
        try dispatchPipeline(ctx, p_vec, &descriptor_infos, std.mem.asBytes(&pc), elements);

        // DEBUG: Check logits output immediately after dispatch
        if (std.posix.getenv("ZILLAMA_DEBUG_LOGITS_OUTPUT") != null and ne01 == 151936 and ne11 == 1) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync
            context_mod.ctx_end(subctx, vkd) catch return OpError.DispatchFailed;
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch return OpError.DispatchFailed;
            vkd.deviceWaitIdle(dev.device) catch return OpError.DispatchFailed;

            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset = buf_ctx.getTensorOffset(dst);
                    var logits_sample: [16]f32 = undefined;

                    buffer.bufferRead(dst_gpu_buf, dst_offset, std.mem.asBytes(&logits_sample).ptr, 16 * 4) catch {};

                    std.debug.print("DEBUG_LOGITS_OUTPUT: First 16 logits: ", .{});
                    for (logits_sample) |v| std.debug.print("{d:.4} ", .{v});
                    std.debug.print("\n", .{});

                    const all_zero = for (logits_sample) |v| {
                        if (v != 0.0) break false;
                    } else true;

                    if (all_zero) {
                        std.debug.print("DEBUG_LOGITS_OUTPUT: *** LOGITS ARE ALL ZEROS AFTER DISPATCH! ***\n", .{});
                    }

                    // Restart context
                    context_mod.ctx_begin(subctx, dev.device, vkd) catch return OpError.DispatchFailed;
                }
            }
        }

        // DEBUG: Check KQ attention scores matmul (K^T * Q)
        const kq_trace = struct {
            var printed: bool = false;
        };
        if (std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null and !kq_trace.printed and ne00 == 128 and ne01 == 5) {
            kq_trace.printed = true;
            std.debug.print("[KQ_MATMUL_SEARCH] ne00={} ne01={} ne10={} ne11={} dst.dims=[{},{},{},{}]\n", .{
                ne00, ne01, ne10, ne11, dst.dims[0], dst.dims[1], dst.dims[2], dst.dims[3],
            });
        }
        if (ne00 == 128 and ne01 == 5 and ne10 == 128 and ne11 == 5 and std.posix.getenv("ZILLAMA_CHECK_KQ_MATMUL") != null) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync
            context_mod.ctx_end(subctx, vkd) catch return OpError.DispatchFailed;
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch return OpError.DispatchFailed;
            vkd.deviceWaitIdle(dev.device) catch return OpError.DispatchFailed;

            // Read KQ scores for tokens 1 and 3 (head 0)
            // KQ tensor: [5, 5, 32, 1] with strides=[4, 20, 100, 3200]
            // Token 1 (dim1=1), head 0: starts at stride[1] * 1 = 20 bytes
            // Token 3 (dim1=3), head 0: starts at stride[1] * 3 = 60 bytes
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));

                    var tok1_scores: [5]f32 = undefined; // 5 keys (dim0)
                    var tok3_scores: [5]f32 = undefined;

                    // Read token 1 scores: offset = 1 * stride[1] = 1 * 20 = 20 bytes
                    const tok1_offset = dst_offset + 20;
                    buffer.bufferRead(dst_gpu_buf, tok1_offset, std.mem.asBytes(&tok1_scores).ptr, 20) catch {
                        std.debug.print("[KQ_MATMUL] Failed to read token 1 scores\n", .{});
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch return;
                        return;
                    };

                    // Read token 3 scores: offset = 3 * stride[1] = 3 * 20 = 60 bytes
                    const tok3_offset = dst_offset + 60;
                    buffer.bufferRead(dst_gpu_buf, tok3_offset, std.mem.asBytes(&tok3_scores).ptr, 20) catch {
                        std.debug.print("[KQ_MATMUL] Failed to read token 3 scores\n", .{});
                        context_mod.ctx_begin(subctx, dev.device, vkd) catch return;
                        return;
                    };

                    std.debug.print("[KQ_MATMUL] Token 1 attention scores (head 0, 5 keys): ", .{});
                    for (tok1_scores) |score| std.debug.print("{d:.4} ", .{score});
                    std.debug.print("\n[KQ_MATMUL] Token 3 attention scores (head 0, 5 keys): ", .{});
                    for (tok3_scores) |score| std.debug.print("{d:.4} ", .{score});
                    std.debug.print("\n", .{});

                    if (std.mem.eql(u8, std.mem.asBytes(&tok1_scores), std.mem.asBytes(&tok3_scores))) {
                        std.debug.print("[KQ_MATMUL] *** ATTENTION SCORES ARE IDENTICAL! BUG IN K^T*Q MATMUL! ***\n", .{});
                    } else {
                        std.debug.print("[KQ_MATMUL] Attention scores are DIFFERENT (correct!)\n", .{});
                    }

                    context_mod.ctx_begin(subctx, dev.device, vkd) catch return;
                }
            }
        }

        // DEBUG: Read back GPU output immediately after shader to verify results
        if (ne01 == 151936 and ne11 == 5 and std.posix.getenv("ZILLAMA_CHECK_SHADER_OUTPUT") != null) {
            const vkd = dev.vkd orelse return OpError.NoDevice;
            const subctx = ctx.compute_ctx orelse return OpError.NoDevice;

            // Force sync to ensure shader completes
            context_mod.ctx_end(subctx, vkd) catch return OpError.DispatchFailed;
            context_mod.submit(subctx, .null_handle, vkd, dev.compute_queue.queue) catch return OpError.DispatchFailed;
            vkd.deviceWaitIdle(dev.device) catch return OpError.DispatchFailed;

            // Read back first 10 elements from each column
            if (global_buf_ctx) |buf_ctx| {
                if (buf_ctx.getTensorBuffer(dst)) |dst_gpu_buf| {
                    const dst_offset: u64 = buf_ctx.getTensorOffset(dst) + @as(u64, @intCast(dst.view_offs));
                    var output_samples: [10]f32 = undefined;

                    std.debug.print("SHADER_OUTPUT_CHECK (5 columns):\n", .{});
                    for (0..5) |col| {
                        const col_offset = dst_offset + col * 151936 * 4; // 151936 f32 per column
                        buffer.bufferRead(dst_gpu_buf, col_offset, std.mem.sliceAsBytes(output_samples[0..]).ptr, 10 * @sizeOf(f32)) catch continue;

                        std.debug.print("  Column {}: ", .{col});
                        for (0..10) |i| {
                            std.debug.print("{d:.4} ", .{output_samples[i]});
                        }
                        std.debug.print("\n", .{});
                    }
                }
            }

            // Restart context for next operations
            context_mod.ctx_begin(subctx, dev.device, vkd) catch return OpError.DispatchFailed;
        }

        if (do_vsoftmax_trace) {
            vsoftmax_trace_emitted += 1;
            std.debug.print(
                "matvec-vsoftmax: A=({},{},{},{}) B=({},{},{},{}) D=({},{},{},{}) stride_a={} stride_b={} stride_d={} batch_stride_a={} batch_stride_b={} batch_stride_d={} broadcast2={} broadcast3={} groups_x={} groups_z={} elements=({},{},{})\n",
                .{
                    ne00,
                    ne01,
                    ne02,
                    ne03,
                    ne10,
                    ne11,
                    ne12,
                    ne13,
                    dst.dims[0],
                    dst.dims[1],
                    dst.dims[2],
                    dst.dims[3],
                    pc.stride_a,
                    pc.stride_b,
                    pc.stride_d,
                    pc.batch_stride_a,
                    pc.batch_stride_b,
                    pc.batch_stride_d,
                    pc.broadcast2,
                    pc.broadcast3,
                    elements[0],
                    elements[2],
                    elements[0],
                    elements[1],
                    elements[2],
                },
            );
        }

        return;
    }

    // Mat-mat (GEMM) path.
    const p_mat = getPipelineForMulMat(ctx, src0_type, @intCast(ne01), @intCast(ne11));
    if (p_mat == null) {
        std.debug.print("ERROR: getPipelineForMulMat returned null! src0_type={} ne01={} ne11={}\n", .{ src0_type, ne01, ne11 });
        return OpError.NoPipeline;
    }

    const p = p_mat.?;

    // Initialize push constants
    const pc = push_constants.MatMatPushConstants{
        .M = @intCast(ne01),
        .N = @intCast(ne11),
        .K = @intCast(ne00),
        .stride_a = stride_a,
        .stride_b = stride_b,
        .stride_d = stride_d_mat,
        .batch_stride_a = batch_stride_a,
        .batch_stride_b = batch_stride_b_mat,
        .batch_stride_d = batch_stride_d_mat,
        // Vendor sets k_split = K when split_k == 1 (see ggml_vk_matmul).
        .k_split = @intCast(ne00),
        .ne02 = @intCast(ne02),
        .ne12 = @intCast(ne12),
        .broadcast2 = @intCast(r2),
        .broadcast3 = @intCast(r3),
        .padded_N = @intCast(ne1), // Padding handled by shader
    };

    // Get buffer info
    const src0_buf = getBufferInfo(s0, dev);
    const src1_buf = getBufferInfo(s1, dev);
    const dst_buf = getBufferInfo(dst, dev);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        src0_buf,
        src1_buf,
        dst_buf,
    };

    // Calculate workgroup count based on tile size
    // Workgroups tile the output matrix
    // Vendor dispatch batches over src1's extra dims (ne12 * ne13), not src0's.
    // See vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_matmul(..., batch = ne12*ne13).
    const elements = [3]u32{ @intCast(ne0), @intCast(ne1), @intCast(ne12 * ne13) };

    // Dispatch
    try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);
}

/// Dispatch matrix multiplication with expert routing (MoE)
/// Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: `ggml_vk_mul_mat_id` (line 7543)
///
/// This is used for Mixture of Experts (MoE) models where different tokens
/// are routed to different expert matrices based on routing indices.
pub fn dispatchMulMatId(
    ctx: *graph.GraphComputeContext,
    src0: ?*graph.GgmlTensor,
    src1: ?*graph.GgmlTensor,
    src2: ?*graph.GgmlTensor,
    src3: ?*graph.GgmlTensor,
    dst: *graph.GgmlTensor,
) OpError!void {
    const s0 = src0 orelse return OpError.InvalidTensor; // Expert weights [K, M, n_experts]
    const s1 = src1 orelse return OpError.InvalidTensor; // Input [K, N]
    const ids = src2 orelse return OpError.InvalidTensor; // Expert indices [N]
    _ = src3; // Optional mask

    const dev = ctx.device orelse return OpError.NoDevice;

    // Get dimensions
    const ne00 = s0.dims[0]; // K
    const ne01 = s0.dims[1]; // M
    const ne02 = s0.dims[2]; // n_experts

    const ne10 = s1.dims[0]; // K
    const ne11 = s1.dims[1]; // N (number of tokens)
    const ne12 = s1.dims[2]; // batch
    _ = ne12; // Used in comment for reference

    const nei0 = ids.dims[0]; // should be N
    const nei1 = ids.dims[1]; // number of experts per token

    // Get type info
    const src0_type = toVkType(s0.type_);

    // Calculate strides
    const src0_type_size = getTypeSize(src0_type);
    const stride_a_id = strideInElements(s0.strides[1], src0_type_size);
    const stride_b_id = strideInElements(s1.strides[1], 4);
    const stride_d_id = strideInElements(dst.strides[1], 4);

    // Get pipeline for MoE matmul
    const p = getPipelineForMulMat(ctx, src0_type, @intCast(ne01), @intCast(nei1)) orelse
        return OpError.NoPipeline;

    // Initialize push constants for mul_mat_id
    // Ported from vendor/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp: ggml_vk_matmul_id
    // Vendor dispatch: { m, nei1, n_as } where n_as = ne02 (expert count)
    // Vendor pc: { M, N, K, stride_a, stride_b, stride_d, batch_stride_a, batch_stride_b, batch_stride_d, nei0, nei1, nbi1, ne11, padded_N }
    const pc = push_constants.MatMatIdPushConstants{
        .M = @intCast(ne01),
        .N = @intCast(ne10),
        .K = @intCast(ne00),
        .stride_a = stride_a_id,
        .stride_b = stride_b_id,
        .stride_d = stride_d_id,
        .batch_stride_a = strideInElements(s0.strides[2], src0_type_size), // Per-expert stride
        .batch_stride_b = strideInElements(s1.strides[2], 4),
        .batch_stride_d = strideInElements(dst.strides[2], 4),
        .nei0 = @intCast(nei0),
        .nei1 = @intCast(nei1),
        .nbi1 = @intCast(ids.strides[1] / @sizeOf(i32)),
        .ne11 = @intCast(ne11),
        .padded_N = @intCast(ne11), // Padded N for alignment (same as ne11 when no padding)
    };

    // Get buffer info
    const src0_buf = getBufferInfo(s0, dev);
    const src1_buf = getBufferInfo(s1, dev);
    const ids_buf = getBufferInfo(ids, dev);
    const dst_buf = getBufferInfo(dst, dev);

    const descriptor_infos = [_]vk.DescriptorBufferInfo{
        src0_buf,
        src1_buf,
        ids_buf,
        dst_buf,
    };

    // Dispatch
    // Vendor dispatch: { M, nei1, ne02 } where ne02 is expert count
    const elements = [3]u32{ @intCast(ne01), @intCast(nei1), @intCast(ne02) };
    try dispatchPipeline(ctx, p, &descriptor_infos, std.mem.asBytes(&pc), elements);
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;
const backend_mod = @import("../../backend.zig");
const ggml = @import("../../../../ggml.zig");
const instance = @import("../../device/instance.zig");
const device_init = @import("../../device/device_init.zig");

const TestContext = struct {
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    ggml_ctx: *ggml.ggml_context,
    vk_backend: *backend_mod.VkBackendContext,

    fn init(allocator: std.mem.Allocator) !TestContext {
        instance.instanceInit(allocator) catch return error.SkipZigTest;
        errdefer instance.instanceDeinit();

        _ = backend_mod.getRegistry(allocator) catch {
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer backend_mod.deinitRegistry();

        if (buffer_context.getGlobalContext() == null) {
            const dev = device_init.getDevice(allocator, 0) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
            buffer_context.initGlobalContext(allocator, dev) catch {
                backend_mod.deinitRegistry();
                instance.instanceDeinit();
                return error.SkipZigTest;
            };
        }
        const buf_ctx = buffer_context.getGlobalContext() orelse {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        const ggml_ctx = ggml.ggml_init(allocator, .{
            .mem_size = 64 * 1024 * 1024,
            .no_alloc = false,
            .pool_allocator = null,
        }) catch {
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };
        errdefer ggml.ggml_free(ggml_ctx);

        const vk_backend = backend_mod.backendVkInit(allocator, 0) catch {
            ggml.ggml_free(ggml_ctx);
            backend_mod.deinitRegistry();
            instance.instanceDeinit();
            return error.SkipZigTest;
        };

        return .{
            .allocator = allocator,
            .buf_ctx = buf_ctx,
            .ggml_ctx = ggml_ctx,
            .vk_backend = vk_backend,
        };
    }

    fn deinit(self: *TestContext) void {
        backend_mod.backendVkFree(self.allocator, self.vk_backend);
        ggml.ggml_free(self.ggml_ctx);
        backend_mod.deinitRegistry();
        instance.instanceDeinit();
    }

    fn executeGraph(self: *TestContext, output: *ggml.ggml_tensor_struct) !void {
        var cgraph = try ggml.ggml_cgraph.init(self.allocator, 64);
        defer cgraph.deinit(self.allocator);
        try cgraph.build_forward_expand(output);
        try backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&cgraph));
    }

    fn readF32(self: *TestContext, tensor: *ggml.ggml_tensor_struct) ![]f32 {
        const buf = self.buf_ctx.getTensorBuffer(tensor) orelse return error.BufferNotFound;
        const n = @as(usize, @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]));
        const result = try self.allocator.alloc(f32, n);
        errdefer self.allocator.free(result);
        const base: u64 = self.buf_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
        buffer.bufferRead(buf, base, @ptrCast(result.ptr), @intCast(n * @sizeOf(f32))) catch return error.ReadFailed;
        return result;
    }
};

// Test mat-vec multiplication: y = A @ x where A is [K, M] and x is [K, 1]
// Result y is [M, 1]
test "dispatchMulMat mat-vec basic" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // Create weight matrix A [K=4, M=3] and input vector x [K=4, N=1]
    const K: i64 = 4;
    const M: i64 = 3;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, 1);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K));
    defer allocator.free(host_x);

    // Initialize weights: A[m,k] = (m+1) * (k+1)
    // A = [[1, 2, 3, 4],
    //      [2, 4, 6, 8],
    //      [3, 6, 9, 12]]
    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            host_a[m * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt((m + 1) * (k + 1)));
        }
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize input vector: x = [1, 2, 3, 4]
    for (0..@intCast(K)) |k| {
        host_x[k] = @as(f32, @floatFromInt(k + 1));
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    // Compute y = A @ x
    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Expected: y[m] = sum_k(A[m,k] * x[k])
    // y[0] = 1*1 + 2*2 + 3*3 + 4*4 = 1 + 4 + 9 + 16 = 30
    // y[1] = 2*1 + 4*2 + 6*3 + 8*4 = 2 + 8 + 18 + 32 = 60
    // y[2] = 3*1 + 6*2 + 9*3 + 12*4 = 3 + 12 + 27 + 48 = 90
    const expected = [_]f32{ 30.0, 60.0, 90.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("Mat-vec mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

// Test mat-vec with N > 1 (batch_n path)
test "dispatchMulMat mat-vec batch" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=4, M=3], X [K=4, N=2]
    const K: i64 = 4;
    const M: i64 = 3;
    const N: i64 = 2;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // Initialize A: identity-ish pattern
    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            host_a[m * @as(usize, @intCast(K)) + k] = if (m == k) 1.0 else 0.0;
        }
    }
    a.data = @ptrCast(host_a.ptr);
    // Since K=4, M=3, the matrix is effectively:
    // A = [[1, 0, 0, 0],
    //      [0, 1, 0, 0],
    //      [0, 0, 1, 0]]

    // Initialize X: two columns
    // Column 0: [1, 2, 3, 4]
    host_x[0] = 1.0;
    host_x[1] = 2.0;
    host_x[2] = 3.0;
    host_x[3] = 4.0;
    // Column 1: [5, 6, 7, 8]
    host_x[4] = 5.0;
    host_x[5] = 6.0;
    host_x[6] = 7.0;
    host_x[7] = 8.0;
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Y = A @ X: [M, N] = [3, 2]
    // Column 0: [1, 2, 3] (first 3 elements of X col 0)
    // Column 1: [5, 6, 7] (first 3 elements of X col 1)
    const expected = [_]f32{ 1.0, 2.0, 3.0, 5.0, 6.0, 7.0 };
    for (expected, 0..) |exp, i| {
        const diff = @abs(result[i] - exp);
        if (diff > 0.01) {
            std.debug.print("Mat-vec batch mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, result[i], exp });
            return error.TestFailed;
        }
    }
}

// Test mat-mat multiplication: Y = A @ X where N > 8 (uses GEMM path)
test "dispatchMulMat mat-mat GEMM" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=8, M=4], X [K=8, N=16] -> Y [M=4, N=16]
    // N=16 forces the GEMM path (> 8)
    const K: i64 = 8;
    const M: i64 = 4;
    const N: i64 = 16;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // Initialize A: simple pattern A[m,k] = 1.0 for all
    for (0..@intCast(M * K)) |i| {
        host_a[i] = 1.0;
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize X: X[k,n] = 1.0 for all
    for (0..@intCast(K * N)) |i| {
        host_x[i] = 1.0;
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Each element of Y should be K (sum of K ones)
    const expected_val: f32 = @floatFromInt(K);
    for (result, 0..) |val, i| {
        const diff = @abs(val - expected_val);
        if (diff > 0.01) {
            std.debug.print("Mat-mat mismatch at {}: got {d:.4}, expected {d:.4}\n", .{ i, val, expected_val });
            return error.TestFailed;
        }
    }
}

// Test larger mat-mat with varying values
test "dispatchMulMat mat-mat varying" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=4, M=2], X [K=4, N=12] -> Y [M=2, N=12]
    const K: i64 = 4;
    const M: i64 = 2;
    const N: i64 = 12;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, N);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K * N));
    defer allocator.free(host_x);

    // A = [[1, 0, 0, 0],
    //      [0, 1, 0, 0]]
    @memset(host_a, 0.0);
    host_a[0] = 1.0; // A[0,0] = 1
    host_a[5] = 1.0; // A[1,1] = 1
    a.data = @ptrCast(host_a.ptr);

    // X: each column n has x[k] = n + k
    for (0..@intCast(N)) |n| {
        for (0..@intCast(K)) |k| {
            host_x[n * @as(usize, @intCast(K)) + k] = @as(f32, @floatFromInt(n + k));
        }
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Y[m,n] = sum_k(A[m,k] * X[k,n])
    // Y[0,n] = X[0,n] = n (since A[0,0]=1 and rest are 0)
    // Y[1,n] = X[1,n] = n+1 (since A[1,1]=1 and rest are 0)
    for (0..@intCast(N)) |n| {
        const y0 = result[n * @as(usize, @intCast(M)) + 0];
        const y1 = result[n * @as(usize, @intCast(M)) + 1];
        const exp0: f32 = @floatFromInt(n);
        const exp1: f32 = @floatFromInt(n + 1);

        if (@abs(y0 - exp0) > 0.01 or @abs(y1 - exp1) > 0.01) {
            std.debug.print("Mat-mat varying mismatch at n={}: got ({d:.4}, {d:.4}), expected ({d:.4}, {d:.4})\n", .{ n, y0, y1, exp0, exp1 });
            return error.TestFailed;
        }
    }
}

// Test large mat-vec for stress testing
test "dispatchMulMat mat-vec large" {
    const allocator = testing.allocator;
    var ctx = TestContext.init(allocator) catch |err| {
        if (err == error.VulkanUnavailable or err == error.GgmlInitFailed) return;
        return err;
    };
    defer ctx.deinit();

    // A [K=256, M=128], x [K=256, N=1]
    const K: i64 = 256;
    const M: i64 = 128;
    const a = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, M);
    const x = ggml.ggml_new_tensor_2d(ctx.ggml_ctx, .F32, K, 1);

    // Allocate host memory for tensors
    const host_a = try allocator.alloc(f32, @intCast(K * M));
    defer allocator.free(host_a);
    const host_x = try allocator.alloc(f32, @intCast(K));
    defer allocator.free(host_x);

    // Initialize A: A[m,k] = 1/K (so each row sums to 1 when multiplied by ones)
    const scale: f32 = 1.0 / @as(f32, @floatFromInt(K));
    for (0..@intCast(M * K)) |i| {
        host_a[i] = scale;
    }
    a.data = @ptrCast(host_a.ptr);

    // Initialize x: all ones
    for (0..@intCast(K)) |i| {
        host_x[i] = 1.0;
    }
    x.data = @ptrCast(host_x.ptr);

    // Allocate and upload to GPU
    _ = try ctx.buf_ctx.allocateAndUpload(a);
    _ = try ctx.buf_ctx.allocateAndUpload(x);

    const y = ggml.ggml_mul_mat(ctx.ggml_ctx, a, x);
    _ = try ctx.buf_ctx.allocateForTensor(y);

    try ctx.executeGraph(y);

    const result = try ctx.readF32(y);
    defer allocator.free(result);

    // Each element should be 1.0 (sum of K * (1/K) * 1)
    for (result, 0..) |val, i| {
        const diff = @abs(val - 1.0);
        if (diff > 0.01) {
            std.debug.print("Mat-vec large mismatch at {}: got {d:.6}, expected 1.0\n", .{ i, val });
            return error.TestFailed;
        }
    }
}
