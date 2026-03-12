const std = @import("std");
const types = @import("types.zig");
const graph = @import("graph.zig");

pub const ggml_backend_buffer_struct = extern struct {};
pub const ggml_backend_buffer = *ggml_backend_buffer_struct;

pub fn Tensor(comptime MAX_DIMS: usize, comptime MAX_SRC: usize, comptime MAX_OP_PARAMS: usize, comptime MAX_NAME: usize) type {
    return extern struct {
        // `type_` represents the element type; use the `ggml_type` enum
        // for clearer semantics while preserving the underlying i32 ABI.
        type_: types.ggml_type,

        buffer: ?*ggml_backend_buffer_struct,

        // More descriptive names: `dims` (was `ne`) and `strides` (was `nb`).
        // Keep the same shapes and semantics as the vendor layout.
        dims: [MAX_DIMS]i64,
        strides: [MAX_DIMS]usize,

        // Operation id (uses the `ggml_op` enum for clarity).
        op: types.ggml_op,

        // op_params allocated as int32_t for alignment
        op_params: [MAX_OP_PARAMS / @sizeOf(i32)]i32,

        flags: i32,

        src: [MAX_SRC]?*@This(),

        view_src: ?*@This(),
        view_offs: usize,

        // Backend-specific pointer (e.g. used by CUDA/other backends).
        // Not owned by ggml_tensor; lifetime is managed by the backend.
        data: ?*anyopaque,

        name: [MAX_NAME]u8,

        // Reserved for backend-specific extra state (e.g. GPU resources).
        // Keep as an opaque pointer to avoid coupling backend implementations.
        extra: ?*anyopaque,
        padding: [8]u8,

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_set_input`
        pub fn set_input(self: ?*@This()) void {
            if (self) |s| s.*.flags |= @intFromEnum(types.ggml_tensor_flag.INPUT);
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_set_output`
        pub fn set_output(self: ?*@This()) void {
            if (self) |s| s.*.flags |= @intFromEnum(types.ggml_tensor_flag.OUTPUT);
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_get_data`
        pub fn get_data(self: ?*@This()) ?*anyopaque {
            if (self) |s| {
                return s.*.data;
            }
            return null;
        }

        // `get_data` returns the raw data pointer; callers can cast to `*f32`
        // when they know the tensor type is `GGML_TYPE_F32`.

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_get_name`
        pub fn get_name(self: ?*@This()) ?*const u8 {
            if (self) |s| {
                return &s.*.name[0];
            }
            return null;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nelements`
        pub fn nelements(self: ?*@This()) i64 {
            if (self) |s| {
                return s.*.dims[0] * s.*.dims[1] * s.*.dims[2] * s.*.dims[3];
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nrows`
        pub fn nrows(self: ?*@This()) i64 {
            if (self) |s| {
                return s.*.dims[1] * s.*.dims[2] * s.*.dims[3];
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nbytes`
        pub fn nbytes(self: ?*@This()) usize {
            if (self) |s| {
                // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_nbytes`
                // This accounts for quantized block layouts.
                inline for (0..MAX_DIMS) |i| {
                    if (s.*.dims[i] <= 0) return 0;
                }

                const bs: i64 = s.*.type_.blck_size();
                if (bs == 1) {
                    var total: usize = s.*.type_.type_size();
                    inline for (0..MAX_DIMS) |i| {
                        total += @as(usize, @intCast(s.*.dims[i] - 1)) * s.*.strides[i];
                    }
                    return total;
                }

                var total: usize = @as(usize, @intCast(s.*.dims[0])) * s.*.strides[0] / @as(usize, @intCast(bs));
                inline for (1..MAX_DIMS) |i| {
                    total += @as(usize, @intCast(s.*.dims[i] - 1)) * s.*.strides[i];
                }
                return total;
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_nbytes_pad`
        pub fn nbytes_pad(self: ?*@This()) usize {
            // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_nbytes_pad`
            return std.mem.alignForward(usize, self.nbytes(), types.GGML_MEM_ALIGN);
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_n_dims`
        pub fn n_dims(self: ?*@This()) i32 {
            if (self) |s| {
                var i: i32 = @as(i32, MAX_DIMS) - 1;
                while (i >= 1) : (i -= 1) {
                    if (s.*.dims[@as(usize, i)] > 1) return i + 1;
                }
                return 1;
            }
            return 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_scalar`
        pub fn is_scalar(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[0] == 1 and s.*.dims[1] == 1 and s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_vector`
        pub fn is_vector(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[1] == 1 and s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Check if tensor is empty (any dimension is 0)
        pub fn isEmpty(self: *@This()) bool {
            return self.*.dims[0] == 0 or self.*.dims[1] == 0 or
                self.*.dims[2] == 0 or self.*.dims[3] == 0;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_matrix`
        pub fn is_matrix(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[2] == 1 and s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_3d`
        pub fn is_3d(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.dims[3] == 1;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_contiguous`
        pub fn is_contiguous(self: ?*@This()) bool {
            if (self) |s| {
                // Ported from vendor/llama.cpp/ggml/src/ggml.c:
                // - `ggml_is_contiguous`
                // - `ggml_is_contiguous_n` with n = 0
                var next_nb: usize = s.*.type_.type_size();
                const bs: i64 = s.*.type_.blck_size();
                if (s.*.dims[0] != bs and s.*.strides[0] != next_nb) {
                    return false;
                }
                next_nb *= @as(usize, @intCast(@divExact(s.*.dims[0], bs)));

                // n = 0: every non-singleton dimension must be contiguous.
                inline for (1..MAX_DIMS) |i| {
                    if (s.*.dims[i] != 1) {
                        if (s.*.strides[i] != next_nb) return false;
                        next_nb *= @as(usize, @intCast(s.*.dims[i]));
                    }
                }
                return true;
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_permuted`
        pub fn is_permuted(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.strides[0] > s.*.strides[1] or s.*.strides[1] > s.*.strides[2] or s.*.strides[2] > s.*.strides[3];
            }
            return false;
        }

        // Ported from vendor/llama.cpp/ggml/include/ggml.h: `ggml_is_transposed`
        pub fn is_transposed(self: ?*@This()) bool {
            if (self) |s| {
                return s.*.strides[0] > s.*.strides[1];
            }
            return false;
        }

        // Set the precision hint for a previously-created `GGML_OP_MUL_MAT`
        // node. This was previously a free function in `ggml.zig` but is
        // more naturally a method on the tensor type itself.
        pub fn mul_mat_set_prec(self: *@This(), prec: types.ggml_prec) void {
            std.debug.assert(self.*.op == types.ggml_op.MUL_MAT);
            const prec_i32 = @intFromEnum(prec);
            self.*.op_params[0] = prec_i32;
        }

        // Ported from vendor/llama.cpp/ggml/src/ggml.c: `ggml_is_padded_1d`
        pub fn is_padded_1d(self: ?*@This()) bool {
            if (self) |s| {
                const elem_size = s.*.type_.type_size();
                return s.*.strides[0] == elem_size and
                    s.*.strides[2] == s.*.strides[1] * @as(usize, @intCast(s.*.dims[1])) and
                    s.*.strides[3] == s.*.strides[2] * @as(usize, @intCast(s.*.dims[2]));
            }
            return false;
        }

        // Collect non-null `src` pointers in the order specified by `order`.
        //
        // IMPORTANT: We cannot return a slice backed by a local array here
        // (it would dangle). Callers must provide scratch storage.
        pub fn get_dependencies(
            self: *const @This(),
            order: graph.ggml_cgraph_eval_order,
            out: *[MAX_SRC]?*@This(),
        ) []const ?*@This() {
            var count: usize = 0;
            var k: usize = 0;
            while (k < MAX_SRC) : (k += 1) {
                const src_k = if (order == graph.ggml_cgraph_eval_order.left_to_right) k else (MAX_SRC - 1 - k);
                if (self.*.src[src_k]) |src| {
                    out[count] = src;
                    count += 1;
                }
            }
            return out[0..count];
        }

        // Lightweight leaf check that avoids depending on ggml enums to
        // prevent circular imports. `op == 0` means no op assigned; `flags`
        // bit 2 (0x4) is PARAM in the ggml API.
        pub fn is_leaf_node(self: *const @This()) bool {
            return @intFromEnum(self.*.op) == 0 and (self.*.flags & 0x4) == 0;
        }

        // Helper for broadcasting: check if other can be broadcasted to self
        pub fn can_repeat(self: *@This(), other: *@This()) bool {
            // Follow vendor ggml_can_repeat semantics: each dimension of `self`
            // must be an integer multiple of `other`'s dimension (empty tensors
            // are treated as repeatable only if both sides are empty). This is
            // stricter than simple equality/one checks and matches how the C
            // backend validates broadcastability.
            const dims_repeatable = struct {
                fn check(self_dim: i64, other_dim: i64) bool {
                    if (other_dim == 0) return self_dim == 0;
                    return @rem(self_dim, other_dim) == 0;
                }
            }.check;
            return dims_repeatable(self.*.dims[0], other.*.dims[0]) and
                dims_repeatable(self.*.dims[1], other.*.dims[1]) and
                dims_repeatable(self.*.dims[2], other.*.dims[2]) and
                dims_repeatable(self.*.dims[3], other.*.dims[3]);
        }

        // Compute broadcasted shape with other
        pub fn broadcast_shape(self: *@This(), other: *@This()) [4]i64 {
            return [_]i64{
                @max(self.*.dims[0], other.*.dims[0]),
                @max(self.*.dims[1], other.*.dims[1]),
                @max(self.*.dims[2], other.*.dims[2]),
                @max(self.*.dims[3], other.*.dims[3]),
            };
        }

        // Helper for matrix multiplication check with other
        pub fn can_mul_mat(self: *@This(), other: *@This()) bool {
            return (self.*.dims[0] == other.*.dims[0]) and
                (@rem(other.*.dims[2], self.*.dims[2]) == 0) and
                (@rem(other.*.dims[3], self.*.dims[3]) == 0);
        }
    };
}
