const std = @import("std");
const ggml = @import("ggml");
const io_compat = @import("io_compat.zig");

pub const Error = error{
    InvalidMagic,
    UnsupportedVersion,
    Truncated,
    InvalidType,
    InvalidString,
    InvalidTensorDims,
    InvalidTensorShape,
    InvalidTensorOffset,
};

/// Ported from vendor/llama.cpp/ggml/include/gguf.h: `#define GGUF_VERSION 3`
pub const GGUF_VERSION: u32 = 3;

/// Ported from vendor/llama.cpp/ggml/include/gguf.h: `enum gguf_type`
pub const gguf_type = enum(i32) {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
    COUNT = 13,
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]i64,
    type_: ggml.ggml_type,
    /// Offset into the tensor-data blob (not file offset).
    data_offset: u64,
};

pub const Kv = struct {
    key: []const u8,
    type_: gguf_type,
    /// For ARRAY, this is the element type.
    arr_type: ?gguf_type,
    /// For ARRAY, this is the number of elements.
    arr_len: u64,
    /// Slice into the mapped file that contains the value payload.
    ///
    /// Ownership/Lifetime: non-owning; valid while `Context` is alive.
    raw: []const u8,
};

/// Minimal mmap-backed GGUF reader.
///
/// Ported from vendor/llama.cpp/ggml/include/gguf.h: GGUF binary layout comments.
///
/// Ownership/Lifetime:
/// - `kv[*].key`, `tensor[*].name`, and all returned slices point into the
///   read-only mmapped GGUF file. They remain valid until `deinit()`.
pub const Context = struct {
    allocator: std.mem.Allocator,
    file: std.Io.File,
    map: []align(std.heap.page_size_min) const u8,

    version: u32,
    n_tensors: i64,
    n_kv: i64,

    kv: []Kv,
    tensors: []TensorInfo,

    /// File offset where tensor-data blob begins.
    data_offset: usize,
    /// Alignment used for the data blob (default 32).
    alignment: u32,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !Context {
        const io = io_compat.get();
        var file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only })
        else
            try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        errdefer file.close(io);

        const stat = try file.stat(io);
        if (stat.size == 0) return Error.Truncated;

        const mapped = try std.posix.mmap(
            null,
            @intCast(stat.size),
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        var ctx: Context = .{
            .allocator = allocator,
            .file = file,
            .map = mapped,
            .version = 0,
            .n_tensors = 0,
            .n_kv = 0,
            .kv = &[_]Kv{},
            .tensors = &[_]TensorInfo{},
            .data_offset = 0,
            .alignment = 32,
        };

        try ctx.parse();
        return ctx;
    }

    pub fn deinit(self: *Context) void {
        self.allocator.free(self.kv);
        self.allocator.free(self.tensors);
        std.posix.munmap(self.map);
        self.file.close(io_compat.get());
    }

    pub fn getVersion(self: *const Context) u32 {
        return self.version;
    }

    pub fn getDataOffset(self: *const Context) usize {
        return self.data_offset;
    }

    pub fn getAlignment(self: *const Context) u32 {
        return self.alignment;
    }

    pub fn getNTensors(self: *const Context) i64 {
        return self.n_tensors;
    }

    pub fn getNKv(self: *const Context) i64 {
        return self.n_kv;
    }

    pub fn findKey(self: *const Context, key: []const u8) ?usize {
        for (self.kv, 0..) |kv, i| {
            if (std.mem.eql(u8, kv.key, key)) return i;
        }
        return null;
    }

    pub fn getKv(self: *const Context, idx: usize) Kv {
        return self.kv[idx];
    }

    pub fn findTensor(self: *const Context, name: []const u8) ?usize {
        for (self.tensors, 0..) |t, i| {
            if (std.mem.eql(u8, t.name, name)) return i;
        }
        return null;
    }

    pub fn getTensor(self: *const Context, idx: usize) TensorInfo {
        return self.tensors[idx];
    }

    /// Compute the byte size of a tensor's data payload in the GGUF data blob.
    ///
    /// Ported from vendor/llama.cpp/ggml/src/gguf.cpp: `ggml_type_size`, `ggml_blck_size`, and `ggml_nbytes` usage.
    pub fn tensorNBytes(self: *const Context, idx: usize) !usize {
        return tensorInfoNBytes(self.tensors[idx]);
    }

    /// Return a slice into the mmapped file corresponding to a tensor's raw data.
    ///
    /// Ownership/Lifetime: non-owning; valid while `Context` is alive.
    pub fn tensorData(self: *const Context, idx: usize) ![]const u8 {
        const t = self.tensors[idx];
        const nbytes = try tensorInfoNBytes(t);
        const start = self.data_offset + @as(usize, @intCast(t.data_offset));
        if (start > self.map.len) return Error.Truncated;
        const end = start + nbytes;
        if (end < start or end > self.map.len) return Error.Truncated;
        return self.map[start..end];
    }

    /// Validate the tensor data section for internal consistency.
    ///
    /// Checks that tensor offsets form a contiguous sequence when accounting for
    /// `alignment` padding (as in the reference gguf loader).
    ///
    /// Returns the computed total size (bytes) of the GGUF data blob.
    pub fn validateAndComputeDataSize(self: *const Context) !usize {
        var expected: usize = 0;
        for (self.tensors) |t| {
            if (t.data_offset != expected) return Error.InvalidTensorOffset;
            const nbytes = try tensorInfoNBytes(t);
            expected += alignUp(nbytes, self.alignment);
        }

        const blob_start = self.data_offset;
        const blob_end = blob_start + expected;
        if (blob_end < blob_start or blob_end > self.map.len) return Error.Truncated;

        return expected;
    }

    pub fn kvGetU32(self: *const Context, key: []const u8) !u32 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .UINT32) return Error.InvalidType;
        if (item.raw.len != 4) return Error.Truncated;
        return std.mem.readInt(u32, item.raw[0..4], .little);
    }

    /// Scalar decoding follows GGUF's little-endian payload encoding.
    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetI32(self: *const Context, key: []const u8) !i32 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .INT32) return Error.InvalidType;
        if (item.raw.len != 4) return Error.Truncated;
        return std.mem.readInt(i32, item.raw[0..4], .little);
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetU64(self: *const Context, key: []const u8) !u64 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .UINT64) return Error.InvalidType;
        if (item.raw.len != 8) return Error.Truncated;
        return std.mem.readInt(u64, item.raw[0..8], .little);
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetI64(self: *const Context, key: []const u8) !i64 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .INT64) return Error.InvalidType;
        if (item.raw.len != 8) return Error.Truncated;
        return std.mem.readInt(i64, item.raw[0..8], .little);
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetBool(self: *const Context, key: []const u8) !bool {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .BOOL) return Error.InvalidType;
        if (item.raw.len != 1) return Error.Truncated;
        return item.raw[0] != 0;
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetF32(self: *const Context, key: []const u8) !f32 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .FLOAT32) return Error.InvalidType;
        if (item.raw.len != 4) return Error.Truncated;
        const bits = std.mem.readInt(u32, item.raw[0..4], .little);
        return @bitCast(bits);
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: scalar value payload layout per `enum gguf_type`.
    pub fn kvGetF64(self: *const Context, key: []const u8) !f64 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .FLOAT64) return Error.InvalidType;
        if (item.raw.len != 8) return Error.Truncated;
        const bits = std.mem.readInt(u64, item.raw[0..8], .little);
        return @bitCast(bits);
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: `gguf_get_val_str` style KV access.
    pub fn kvGetString(self: *const Context, key: []const u8) ![]const u8 {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .STRING) return Error.InvalidType;
        return item.raw;
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: array KV payload layout
    /// (`GGUF_TYPE_ARRAY` header + element payload).
    pub fn kvGetArrayInfo(self: *const Context, key: []const u8) !struct { elem: gguf_type, len: u64, raw: []const u8 } {
        const idx = self.findKey(key) orelse return error.KeyNotFound;
        const item = self.kv[idx];
        if (item.type_ != .ARRAY) return Error.InvalidType;
        const elem = item.arr_type orelse return Error.InvalidType;
        return .{ .elem = elem, .len = item.arr_len, .raw = item.raw };
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: ARRAY(STRING) decoding.
    /// Decode an ARRAY(STRING) into a slice of string slices.
    ///
    /// Ownership/Lifetime:
    /// - Returned outer slice is owned by `allocator` and must be freed by the caller.
    /// - Each returned string slice points into the mmapped GGUF file and is valid until `Context.deinit()`.
    pub fn kvGetArrayStringsAlloc(self: *const Context, allocator: std.mem.Allocator, key: []const u8) ![]const []const u8 {
        const info = try self.kvGetArrayInfo(key);
        if (info.elem != .STRING) return Error.InvalidType;

        if (info.len > std.math.maxInt(usize)) return Error.Truncated;
        const n: usize = @intCast(info.len);

        var out = try allocator.alloc([]const u8, n);
        errdefer allocator.free(out);

        var cur: usize = 0;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            // payload is u64-len + bytes, repeated
            const len = try readIntLittle(u64, info.raw, &cur);
            if (len > std.math.maxInt(usize)) return Error.InvalidString;
            const l: usize = @intCast(len);
            const b = try readBytes(info.raw, &cur, l);
            out[i] = b;
        }

        if (cur != info.raw.len) {
            // tolerate trailing padding? GGUF array payloads are exact; treat as truncation/mismatch
            // to catch corrupted models.
            return Error.Truncated;
        }

        return out;
    }

    /// Ported from vendor/llama.cpp/ggml/include/gguf.h: ARRAY(FLOAT32) decoding.
    /// Decode an ARRAY(FLOAT32) into an owned slice of f32.
    pub fn kvGetArrayF32Alloc(self: *const Context, allocator: std.mem.Allocator, key: []const u8) ![]f32 {
        const info = try self.kvGetArrayInfo(key);
        if (info.elem != .FLOAT32) return Error.InvalidType;
        if (info.len > std.math.maxInt(usize)) return Error.Truncated;
        const n: usize = @intCast(info.len);

        const need = std.math.mul(usize, n, @sizeOf(f32)) catch return Error.Truncated;
        if (info.raw.len != need) return Error.Truncated;

        var out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);

        var cur: usize = 0;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const bits = try readIntLittle(u32, info.raw, &cur);
            out[i] = @bitCast(bits);
        }
        return out;
    }

    fn parse(self: *Context) !void {
        var cur: usize = 0;

        const magic = try readBytes(self.map, &cur, 4);
        if (!std.mem.eql(u8, magic, "GGUF")) return Error.InvalidMagic;

        self.version = try readIntLittle(u32, self.map, &cur);
        if (self.version != GGUF_VERSION) return Error.UnsupportedVersion;

        self.n_tensors = try readIntLittle(i64, self.map, &cur);
        self.n_kv = try readIntLittle(i64, self.map, &cur);
        if (self.n_tensors < 0 or self.n_kv < 0) return Error.Truncated;

        const kv_count: usize = @intCast(self.n_kv);
        self.kv = try self.allocator.alloc(Kv, kv_count);
        errdefer self.allocator.free(self.kv);

        for (self.kv, 0..) |*out, i| {
            _ = i;
            const key = try readString(self.map, &cur);
            const ty_i32 = try readIntLittle(i32, self.map, &cur);
            const ty: gguf_type = @fromBackingInt(@intCast(@as(u32, @bitCast(ty_i32))));

            var arr_type: ?gguf_type = null;
            var arr_len: u64 = 0;
            var raw: []const u8 = &[_]u8{};

            if (ty == .ARRAY) {
                const elem_i32 = try readIntLittle(i32, self.map, &cur);
                arr_type = @fromBackingInt(@intCast(@as(u32, @bitCast(elem_i32))));
                arr_len = try readIntLittle(u64, self.map, &cur);

                const start = cur;
                try skipArrayPayload(self.map, &cur, arr_type.?, arr_len);
                raw = self.map[start..cur];
            } else {
                raw = try readScalarPayload(self.map, &cur, ty);
            }

            out.* = .{
                .key = key,
                .type_ = ty,
                .arr_type = arr_type,
                .arr_len = arr_len,
                .raw = raw,
            };

            // special-case general.alignment if present
            if (std.mem.eql(u8, key, "general.alignment") and ty == .UINT32) {
                const v = std.mem.readInt(u32, raw[0..4], .little);
                if (v != 0) self.alignment = v;
            }
        }

        const tensor_count: usize = @intCast(self.n_tensors);
        self.tensors = try self.allocator.alloc(TensorInfo, tensor_count);
        errdefer self.allocator.free(self.tensors);

        for (self.tensors) |*t| {
            const name = try readString(self.map, &cur);
            const n_dims = try readIntLittle(u32, self.map, &cur);
            if (n_dims == 0 or n_dims > 4) return Error.InvalidTensorDims;

            var dims: [4]i64 = .{ 1, 1, 1, 1 };
            var di: u32 = 0;
            while (di < n_dims) : (di += 1) {
                dims[@intCast(di)] = try readIntLittle(i64, self.map, &cur);
            }

            const ggml_ty_i32 = try readIntLittle(i32, self.map, &cur);
            const ggml_ty: ggml.ggml_type = @fromBackingInt(@intCast(@as(u32, @bitCast(ggml_ty_i32))));

            const data_off = try readIntLittle(u64, self.map, &cur);

            t.* = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .type_ = ggml_ty,
                .data_offset = data_off,
            };
        }

        // Data blob starts at current offset, aligned.
        self.data_offset = alignUp(cur, self.alignment);
        if (self.data_offset > self.map.len) return Error.Truncated;
    }
};

fn alignUp(x: usize, alignment: u32) usize {
    const a: usize = if (alignment == 0) 1 else @intCast(alignment);
    return std.mem.alignForward(usize, x, a);
}

fn tensorInfoNBytes(t: TensorInfo) !usize {
    // Keep GGUF sizing consistent with core ggml semantics.
    // Ported behavior from vendor/llama.cpp/ggml/src/ggml.c: `ggml_row_size` usage.
    const type_size = t.type_.type_size();
    const blck_size: i64 = t.type_.blck_size();
    if (type_size == 0 or blck_size == 0) return Error.InvalidType;

    if (t.n_dims == 0 or t.n_dims > 4) return Error.InvalidTensorDims;
    var ne: [4]u64 = .{ 1, 1, 1, 1 };
    var i: u32 = 0;
    while (i < t.n_dims) : (i += 1) {
        const d = t.dims[@intCast(i)];
        if (d <= 0) return Error.InvalidTensorShape;
        ne[@intCast(i)] = @intCast(d);
    }

    if (ne[0] % @as(u64, @intCast(blck_size)) != 0) return Error.InvalidTensorShape;

    const blocks0 = ne[0] / @as(u64, @intCast(blck_size));
    const total_blocks = std.math.mul(u64, blocks0, ne[1]) catch return Error.Truncated;
    const total_blocks2 = std.math.mul(u64, total_blocks, ne[2]) catch return Error.Truncated;
    const total_blocks3 = std.math.mul(u64, total_blocks2, ne[3]) catch return Error.Truncated;

    const bytes_u64 = std.math.mul(u64, total_blocks3, @as(u64, @intCast(type_size))) catch return Error.Truncated;
    return std.math.cast(usize, bytes_u64) orelse return Error.Truncated;
}

fn readBytes(buf: []const u8, cur: *usize, n: usize) ![]const u8 {
    if (cur.* + n > buf.len) return Error.Truncated;
    const out = buf[cur.* .. cur.* + n];
    cur.* += n;
    return out;
}

fn readIntLittle(comptime T: type, buf: []const u8, cur: *usize) !T {
    const n = @sizeOf(T);
    const b = try readBytes(buf, cur, n);
    return std.mem.readInt(T, b[0..n], .little);
}

fn readString(buf: []const u8, cur: *usize) ![]const u8 {
    const len = try readIntLittle(u64, buf, cur);
    if (len > std.math.maxInt(usize)) return Error.InvalidString;
    const l: usize = @intCast(len);
    const b = try readBytes(buf, cur, l);
    return b;
}

fn readScalarPayload(buf: []const u8, cur: *usize, ty: gguf_type) ![]const u8 {
    return switch (ty) {
        .UINT8 => readBytes(buf, cur, 1),
        .INT8 => readBytes(buf, cur, 1),
        .UINT16 => readBytes(buf, cur, 2),
        .INT16 => readBytes(buf, cur, 2),
        .UINT32 => readBytes(buf, cur, 4),
        .INT32 => readBytes(buf, cur, 4),
        .UINT64 => readBytes(buf, cur, 8),
        .INT64 => readBytes(buf, cur, 8),
        .FLOAT32 => readBytes(buf, cur, 4),
        .FLOAT64 => readBytes(buf, cur, 8),
        .BOOL => readBytes(buf, cur, 1),
        .STRING => readString(buf, cur),
        .ARRAY => unreachable,
        else => return Error.InvalidType,
    };
}

fn skipArrayPayload(buf: []const u8, cur: *usize, elem_ty: gguf_type, n: u64) !void {
    if (elem_ty == .STRING) {
        var i: u64 = 0;
        while (i < n) : (i += 1) {
            _ = try readString(buf, cur);
        }
        return;
    }

    const elem_size: usize = switch (elem_ty) {
        .UINT8, .INT8, .BOOL => 1,
        .UINT16, .INT16 => 2,
        .UINT32, .INT32, .FLOAT32 => 4,
        .UINT64, .INT64, .FLOAT64 => 8,
        else => return Error.InvalidType,
    };

    const total = std.math.mul(usize, elem_size, @intCast(n)) catch return Error.Truncated;
    _ = try readBytes(buf, cur, total);
}

test "gguf: parse minimal file" {
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const path = "minimal.gguf";
    var f = try tmp.dir.createFile(std.testing.io, path, .{});
    defer f.close(std.testing.io);

    // Build a minimal GGUF v3 file:
    // magic + version + n_tensors + n_kv + 1 kv (general.alignment=32) + 1 tensor + aligned blob
    var bytes = std.ArrayList(u8).empty;
    defer bytes.deinit(allocator);

    try bytes.appendSlice(allocator, "GGUF");
    try appendInt(u32, allocator, &bytes, GGUF_VERSION);
    try appendInt(i64, allocator, &bytes, 1); // n_tensors
    try appendInt(i64, allocator, &bytes, 1); // n_kv

    try appendString(allocator, &bytes, "general.alignment");
    try appendInt(i32, allocator, &bytes, @backingInt(gguf_type.UINT32));
    try appendInt(u32, allocator, &bytes, 32);

    // one tensor: name="t", dims=[32], type=Q4_0, data_offset=0
    try appendString(allocator, &bytes, "t");
    try appendInt(u32, allocator, &bytes, 1); // n_dims
    try appendInt(i64, allocator, &bytes, 32);
    try appendInt(i32, allocator, &bytes, @backingInt(ggml.ggml_type.Q4_0));
    try appendInt(u64, allocator, &bytes, 0); // data_offset within blob

    // pad to 32
    while ((bytes.items.len % 32) != 0) try bytes.append(allocator, 0);

    // data blob: Q4_0 of 32 elements is exactly one block.
    // sizeof(block_q4_0) = sizeof(half) + 16 = 18
    const payload: [18]u8 = @splat(0xAB);
    try bytes.appendSlice(allocator, &payload);

    try f.writeStreamingAll(std.testing.io, bytes.items);

    const full_path = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", tmp.sub_path[0..], path });
    defer allocator.free(full_path);

    var ctx = try Context.open(allocator, full_path);
    defer ctx.deinit();

    try std.testing.expectEqual(@as(u32, GGUF_VERSION), ctx.getVersion());
    try std.testing.expectEqual(@as(u32, 32), ctx.getAlignment());
    try std.testing.expectEqual(@as(i64, 1), ctx.getNTensors());
    try std.testing.expectEqual(@as(i64, 1), ctx.getNKv());

    const alignment_val = try ctx.kvGetU32("general.alignment");
    try std.testing.expectEqual(@as(u32, 32), alignment_val);

    const nbytes = try ctx.tensorNBytes(0);
    try std.testing.expectEqual(@as(usize, 18), nbytes);
    const data = try ctx.tensorData(0);
    try std.testing.expectEqual(@as(usize, 18), data.len);
    try std.testing.expectEqual(@as(u8, 0xAB), data[0]);
}

fn appendInt(comptime T: type, allocator: std.mem.Allocator, list: *std.ArrayList(u8), v: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, v, .little);
    try list.appendSlice(allocator, &buf);
}

fn appendString(allocator: std.mem.Allocator, list: *std.ArrayList(u8), s: []const u8) !void {
    try appendInt(u64, allocator, list, @intCast(s.len));
    try list.appendSlice(allocator, s);
}
