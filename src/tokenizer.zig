const std = @import("std");
const gguf = @import("gguf.zig");
const gpt2 = @import("tokenizer_gpt2.zig");

pub const Error = gpt2.Error;
pub const TokenId = gpt2.TokenId;

pub const SpecialTokenIds = struct {
    bos: ?TokenId = null,
    eos: ?TokenId = null,
    eot: ?TokenId = null,
    eom: ?TokenId = null,
};

pub const Tokenizer = struct {
    inner: gpt2.Tokenizer,
    special: SpecialTokenIds,
    add_bos_token: bool,
    add_eos_token: bool,

    pub fn init(allocator: std.mem.Allocator, ctx: *const gguf.Context) !Tokenizer {
        const special = SpecialTokenIds{
            .bos = kvGetTokenIdOptional(ctx, "tokenizer.ggml.bos_token_id"),
            .eos = kvGetTokenIdOptional(ctx, "tokenizer.ggml.eos_token_id"),
            .eot = kvGetTokenIdOptional(ctx, "tokenizer.ggml.eot_token_id"),
            .eom = kvGetTokenIdOptional(ctx, "tokenizer.ggml.eom_token_id"),
        };

        // Default to `true` when GGUF keys are missing (matches typical llama.cpp behavior).
        const add_bos_token = kvGetBoolDefault(ctx, "tokenizer.ggml.add_bos_token", true);
        const add_eos_token = kvGetBoolDefault(ctx, "tokenizer.ggml.add_eos_token", true);

        return .{
            .inner = try gpt2.Tokenizer.init(allocator, ctx),
            .special = special,
            .add_bos_token = add_bos_token,
            .add_eos_token = add_eos_token,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.inner.deinit();
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]TokenId {
        return self.inner.encode(allocator, text);
    }

    pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, out: *std.ArrayList(u8), tokens: []const TokenId) !void {
        return self.inner.decodeAppend(allocator, out, tokens);
    }

    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, tokens: []const TokenId) ![]u8 {
        return self.inner.decode(allocator, tokens);
    }

    pub fn getSpecialTokenIds(self: *const Tokenizer) SpecialTokenIds {
        return self.special;
    }

    pub fn hasStopTokens(self: *const Tokenizer) bool {
        return self.special.eos != null or self.special.eot != null or self.special.eom != null;
    }

    pub fn isStopToken(self: *const Tokenizer, id: TokenId) bool {
        if (self.special.eos) |v| if (id == v) return true;
        if (self.special.eot) |v| if (id == v) return true;
        if (self.special.eom) |v| if (id == v) return true;
        return false;
    }
};

fn kvGetTokenIdOptional(ctx: *const gguf.Context, key: []const u8) ?TokenId {
    if (ctx.kvGetU32(key)) |u| {
        return u; // u32 -> u32 direct
    } else |err| switch (err) {
        error.KeyNotFound, gguf.Error.InvalidType => {},
        else => std.log.warn("failed reading token id '{s}' as u32: {}", .{ key, err }),
    }

    if (ctx.kvGetI32(key)) |v| {
        if (v < 0) return null; // reject negative sentinels
        return @intCast(v); // safe: v >= 0, fits in u32
    } else |err| switch (err) {
        error.KeyNotFound => {},
        else => std.log.warn("failed reading token id '{s}' as i32: {}", .{ key, err }),
    }

    return null;
}

fn kvGetBoolDefault(ctx: *const gguf.Context, key: []const u8, default_value: bool) bool {
    return ctx.kvGetBool(key) catch |err| {
        if (err != error.KeyNotFound) {
            std.log.warn("failed reading bool metadata '{s}': {} (using default {})", .{ key, err, default_value });
        }
        return default_value;
    };
}
