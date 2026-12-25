const std = @import("std");
const gguf = @import("gguf.zig");

// Ported from vendor/llama.cpp/src/llama-vocab.cpp: GPT-2 BPE tokenizer path
// (tokenizer type "gpt2" backed by GGUF keys like `tokenizer.ggml.tokens`).

pub const Error = error{
    UnsupportedTokenizer,
    MissingTokenizerData,
    TokenNotFound,
    InvalidUtf8,
} || std.mem.Allocator.Error || gguf.Error;

pub const TokenId = u32;
pub const INVALID_TOKEN: TokenId = std.math.maxInt(u32);

const Pair = struct {
    a: []const u8,
    b: []const u8,
};

const PairContext = struct {
    pub fn hash(_: PairContext, p: Pair) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(p.a);
        h.update(&[_]u8{0});
        h.update(p.b);
        return h.final();
    }

    pub fn eql(_: PairContext, x: Pair, y: Pair) bool {
        return std.mem.eql(u8, x.a, y.a) and std.mem.eql(u8, x.b, y.b);
    }
};

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,

    // Controls the regex-like pre-tokenization step before byte-BPE.
    // Ported from vendor/llama.cpp/src/llama-vocab.cpp: pre-tokenizer selection
    // based on `tokenizer.ggml.pre`.
    pre: PreTokenizer,

    // GGUF-backed token strings (non-owning; live as long as GGUF mmap lives).
    tokens: []const []const u8,

    // token string -> id
    token_to_id: std.StringHashMapUnmanaged(u32),

    // merges (pair ranks)
    pair_rank: std.HashMapUnmanaged(Pair, u32, PairContext, std.hash_map.default_max_load_percentage),

    // Special tokens (control markers) that should be matched as whole strings
    // before applying GPT-2 byte-BPE. Many instruction-tuned GGUF vocabs include
    // chat markers like "<｜User｜>" as single tokens; treating them as raw UTF-8
    // bytes breaks prompting and yields nonsense.
    special_tokens: []const SpecialToken,

    // byte encoder/decoder
    byte_encoder: [256]u21,
    byte_decoder: std.AutoHashMap(u21, u8),

    pub fn init(allocator: std.mem.Allocator, ctx: *const gguf.Context) !Tokenizer {
        const model = ctx.kvGetString("tokenizer.ggml.model") catch return Error.MissingTokenizerData;
        if (!std.ascii.eqlIgnoreCase(model, "gpt2")) return Error.UnsupportedTokenizer;

        const tok_pre = ctx.kvGetString("tokenizer.ggml.pre") catch "";
        const pre: PreTokenizer = if (std.ascii.eqlIgnoreCase(tok_pre, "qwen2")) .qwen2 else .gpt2;

        const tokens = try ctx.kvGetArrayStringsAlloc(allocator, "tokenizer.ggml.tokens");
        errdefer allocator.free(tokens);

        // merges are optional for some tokenizers, but gpt2 needs them
        const merges = try ctx.kvGetArrayStringsAlloc(allocator, "tokenizer.ggml.merges");
        defer allocator.free(merges);

        var token_to_id: std.StringHashMapUnmanaged(u32) = .{};
        errdefer token_to_id.deinit(allocator);
        try token_to_id.ensureTotalCapacity(allocator, @intCast(tokens.len));
        for (tokens, 0..) |t, i| {
            // First occurrence wins.
            _ = try token_to_id.getOrPut(allocator, t);
            token_to_id.putAssumeCapacity(t, @intCast(i));
        }

        var pair_rank: std.HashMapUnmanaged(Pair, u32, PairContext, std.hash_map.default_max_load_percentage) = .{};
        errdefer pair_rank.deinit(allocator);
        try pair_rank.ensureTotalCapacity(allocator, @intCast(merges.len));

        for (merges, 0..) |m, rank| {
            // Each merge is "A B".
            const sp = std.mem.indexOfScalar(u8, m, ' ') orelse continue;
            const a = m[0..sp];
            const b = m[sp + 1 ..];
            if (a.len == 0 or b.len == 0) continue;
            // Store non-owning slices into GGUF mmap.
            pair_rank.putAssumeCapacity(Pair{ .a = a, .b = b }, @intCast(rank));
        }

        var byte_encoder: [256]u21 = undefined;
        var byte_decoder = std.AutoHashMap(u21, u8).init(allocator);
        errdefer byte_decoder.deinit();
        try buildByteUnicodeMaps(&byte_encoder, &byte_decoder);

        const special_tokens = try buildSpecialTokenList(allocator, &token_to_id);
        errdefer allocator.free(special_tokens);

        return .{
            .allocator = allocator,
            .pre = pre,
            .tokens = tokens,
            .token_to_id = token_to_id,
            .pair_rank = pair_rank,
            .special_tokens = special_tokens,
            .byte_encoder = byte_encoder,
            .byte_decoder = byte_decoder,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.tokens);
        self.token_to_id.deinit(self.allocator);
        self.pair_rank.deinit(self.allocator);
        self.allocator.free(self.special_tokens);
        self.byte_decoder.deinit();
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]TokenId {
        // First, match any known special/control tokens as whole strings.
        // Between special tokens, fall back to the normal GPT-2 byte-BPE encoding.
        var out = std.ArrayList(TokenId).empty;
        errdefer out.deinit(allocator);

        var seg_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.matchSpecialAt(text, i)) |spec| {
                if (i > seg_start) {
                    try self.encodeNoSpecial(&out, allocator, text[seg_start..i]);
                }
                try out.append(allocator, @intCast(spec.id));
                i += spec.text.len;
                seg_start = i;
                continue;
            }
            i += 1;
        }

        if (seg_start < text.len) {
            try self.encodeNoSpecial(&out, allocator, text[seg_start..]);
        }

        return out.toOwnedSlice(allocator);
    }

    fn encodeNoSpecial(self: *const Tokenizer, out: *std.ArrayList(TokenId), allocator: std.mem.Allocator, text: []const u8) !void {
        switch (self.pre) {
            .gpt2 => try self.encodePretokSimpleSpaces(out, allocator, text),
            .qwen2 => try self.encodePretokQwen2(out, allocator, text),
        }
    }

    const PreTokenizer = enum {
        gpt2,
        qwen2,
    };

    fn encodePretokSimpleSpaces(self: *const Tokenizer, out: *std.ArrayList(TokenId), allocator: std.mem.Allocator, text: []const u8) !void {
        // Minimal GPT-2 style pretokenization:
        // group leading ASCII spaces with the following non-space run.
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            while (i < text.len and text[i] == ' ') : (i += 1) {}
            if (i == text.len) {
                try self.encodePiece(out, allocator, text[start..i]);
                break;
            }

            while (i < text.len and text[i] != ' ') : (i += 1) {}
            try self.encodePiece(out, allocator, text[start..i]);
        }
    }

    fn encodePretokQwen2(self: *const Tokenizer, out: *std.ArrayList(TokenId), allocator: std.mem.Allocator, text: []const u8) !void {
        // Approximation of llama.cpp's Qwen2 regex pre-tokenizer:
        // vendor/llama.cpp/src/llama-vocab.cpp, case LLAMA_VOCAB_PRE_TYPE_QWEN2.
        // Regex (for reference):
        //   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|
        //   [^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
        //   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const end = try nextQwen2Piece(text, i);
            if (end <= start) break;
            try self.encodePiece(out, allocator, text[start..end]);
            i = end;
        }
    }

    fn nextQwen2Piece(text: []const u8, at: usize) !usize {
        const i: usize = at;
        if (i >= text.len) return i;

        // 1) Contractions: '(s|t|re|ve|m|ll|d) (ASCII, case-insensitive)
        if (text[i] == '\'' and i + 1 < text.len) {
            const tail = text[i..];
            if (startsWithAsciiIgnoreCase(tail, "'s") or
                startsWithAsciiIgnoreCase(tail, "'t") or
                startsWithAsciiIgnoreCase(tail, "'m") or
                startsWithAsciiIgnoreCase(tail, "'d"))
            {
                return i + 2;
            }
            if (startsWithAsciiIgnoreCase(tail, "'re") or startsWithAsciiIgnoreCase(tail, "'ve") or startsWithAsciiIgnoreCase(tail, "'ll")) {
                return i + 3;
            }
        }

        const first = try decodeCp(text, i);
        const cp0 = first.cp;
        const s0 = first.size;

        const is_nl0 = (cp0 == '\n' or cp0 == '\r');
        const is_ws0 = isWhitespaceCp(cp0);
        const is_letter0 = isLetterCp(cp0);
        const is_digit0 = isDigitCp(cp0);

        // 5) Whitespace + newlines: \s*[\r\n]+
        if (is_ws0) {
            var j: usize = i;
            var saw_nl: bool = false;
            while (j < text.len) {
                const d = decodeCp(text, j) catch break;
                if (!isWhitespaceCp(d.cp)) break;
                if (d.cp == '\n' or d.cp == '\r') saw_nl = true;
                j += d.size;
            }
            if (saw_nl) return j;
        }

        // 2) Optional prefix (one non-(\r\n|L|N) codepoint) + letters
        //    or just letters.
        if (!is_nl0 and !is_digit0 and !is_letter0) {
            const j0 = i + s0;
            if (j0 < text.len) {
                const next = decodeCp(text, j0) catch return j0;
                if (isLetterCp(next.cp)) {
                    var j: usize = j0;
                    while (j < text.len) {
                        const d = decodeCp(text, j) catch break;
                        if (!isLetterCp(d.cp)) break;
                        j += d.size;
                    }
                    return j;
                }
            }
        }
        if (is_letter0) {
            var j: usize = i + s0;
            while (j < text.len) {
                const d = decodeCp(text, j) catch break;
                if (!isLetterCp(d.cp)) break;
                j += d.size;
            }
            return j;
        }

        // 3) Single numeric codepoint: \p{N}
        if (is_digit0) return i + s0;

        // 4) Optional leading ASCII space + punctuation/symbol run (+ optional newlines)
        //    ?[^\s\p{L}\p{N}]+[\r\n]*
        if (text[i] == ' ' and i + 1 < text.len) {
            const d1 = decodeCp(text, i + 1) catch return i + 1;
            const is_punct1 = !isWhitespaceCp(d1.cp) and !isLetterCp(d1.cp) and !isDigitCp(d1.cp) and d1.cp != '\n' and d1.cp != '\r';
            if (is_punct1) {
                var j: usize = i + 1;
                while (j < text.len) {
                    const d = decodeCp(text, j) catch break;
                    const is_punct = !isWhitespaceCp(d.cp) and !isLetterCp(d.cp) and !isDigitCp(d.cp) and d.cp != '\n' and d.cp != '\r';
                    if (!is_punct) break;
                    j += d.size;
                }
                while (j < text.len) {
                    const d = decodeCp(text, j) catch break;
                    if (d.cp != '\n' and d.cp != '\r') break;
                    j += d.size;
                }
                return j;
            }
        }

        const is_punct0 = !is_ws0 and !is_letter0 and !is_digit0 and !is_nl0;
        if (is_punct0) {
            var j: usize = i + s0;
            while (j < text.len) {
                const d = decodeCp(text, j) catch break;
                const is_punct = !isWhitespaceCp(d.cp) and !isLetterCp(d.cp) and !isDigitCp(d.cp) and d.cp != '\n' and d.cp != '\r';
                if (!is_punct) break;
                j += d.size;
            }
            while (j < text.len) {
                const d = decodeCp(text, j) catch break;
                if (d.cp != '\n' and d.cp != '\r') break;
                j += d.size;
            }
            return j;
        }

        // 6/7) Remaining whitespace: \s+(?!\S) or \s+
        if (is_ws0) {
            var j: usize = i + s0;
            while (j < text.len) {
                const d = decodeCp(text, j) catch break;
                if (!isWhitespaceCp(d.cp)) break;
                j += d.size;
            }
            return j;
        }

        // Fallback: consume one codepoint.
        return i + s0;
    }

    const DecodedCp = struct {
        cp: u21,
        size: usize,
    };

    fn decodeCp(text: []const u8, at: usize) !DecodedCp {
        if (at >= text.len) return Error.InvalidUtf8;
        const first = text[at];
        const n = std.unicode.utf8ByteSequenceLength(first) catch return Error.InvalidUtf8;
        if (at + n > text.len) return Error.InvalidUtf8;
        const cp = std.unicode.utf8Decode(text[at .. at + n]) catch return Error.InvalidUtf8;
        return .{ .cp = cp, .size = n };
    }

    fn startsWithAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
        if (haystack.len < needle.len) return false;
        var i: usize = 0;
        while (i < needle.len) : (i += 1) {
            if (std.ascii.toLower(haystack[i]) != std.ascii.toLower(needle[i])) return false;
        }
        return true;
    }

    fn isWhitespaceCp(cp: u21) bool {
        return switch (cp) {
            ' ', '\t', '\n', '\r', 0x0B, 0x0C => true, // space, tab, LF, CR, VT, FF
            else => false,
        };
    }

    fn isLetterCp(cp: u21) bool {
        if (cp <= 0x7F) return std.ascii.isAlphabetic(@intCast(cp));
        return false;
    }

    fn isDigitCp(cp: u21) bool {
        if (cp <= 0x7F) return std.ascii.isDigit(@intCast(cp));
        return false;
    }
    fn encodePiece(self: *const Tokenizer, out: *std.ArrayList(TokenId), allocator: std.mem.Allocator, piece: []const u8) !void {
        if (piece.len == 0) return;

        // 1) bytes -> unicode string (UTF-8) using byte encoder
        var enc = std.ArrayList(u8).empty;
        defer enc.deinit(allocator);
        try bytesToUnicodeUtf8(allocator, self.byte_encoder, piece, &enc);

        // 2) BPE merge into subtokens
        var scratch = std.heap.ArenaAllocator.init(allocator);
        defer scratch.deinit();
        const subtoks = try bpe(self, scratch.allocator(), enc.items);

        // 3) lookup ids
        for (subtoks) |s| {
            if (self.token_to_id.get(s)) |id| {
                try out.append(allocator, @intCast(id));
            } else {
                // Fallback: byte-level ids.
                // This should rarely happen if pretokenization matches.
                try self.encodeBytesFallback(out, allocator, piece);
                return;
            }
        }
    }

    fn encodeBytesFallback(self: *const Tokenizer, out: *std.ArrayList(TokenId), allocator: std.mem.Allocator, piece: []const u8) !void {
        var tmp = std.ArrayList(u8).empty;
        defer tmp.deinit(allocator);

        for (piece) |b| {
            tmp.clearRetainingCapacity();
            try codepointToUtf8(allocator, self.byte_encoder[b], &tmp);
            const s = tmp.items;
            const id = self.token_to_id.get(s) orelse return Error.TokenNotFound;
            try out.append(allocator, @intCast(id));
        }
    }

    pub fn decodeAppend(self: *const Tokenizer, allocator: std.mem.Allocator, out: *std.ArrayList(u8), tokens: []const TokenId) !void {
        for (tokens) |tid| {
            if (tid == INVALID_TOKEN) continue;
            const idx: usize = tid;
            if (idx >= self.tokens.len) continue;
            const tok = self.tokens[idx];
            // Most GPT-2 vocab tokens are stored using the byte->unicode trick and
            // must be converted back to bytes. Some GGUF vocabs also include literal
            // UTF-8 tokens (e.g., Qwen3 markers with U+FF5C). Treat those as literal.
            unicodeUtf8ToBytes(allocator, tok, &self.byte_decoder, out) catch |err| switch (err) {
                Error.TokenNotFound => try out.appendSlice(allocator, tok),
                else => return err,
            };
        }
    }

    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, tokens: []const TokenId) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);

        try self.decodeAppend(allocator, &out, tokens);

        return out.toOwnedSlice(allocator);
    }

    fn matchSpecialAt(self: *const Tokenizer, text: []const u8, at: usize) ?SpecialToken {
        const tail = text[at..];
        for (self.special_tokens) |spec| {
            if (tail.len < spec.text.len) continue;
            if (std.mem.startsWith(u8, tail, spec.text)) return spec;
        }
        return null;
    }
};

const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

fn buildSpecialTokenList(allocator: std.mem.Allocator, token_to_id: *const std.StringHashMapUnmanaged(u32)) ![]const SpecialToken {
    // Minimal, high-signal allowlist. We only add tokens that exist in this vocab.
    // Order matters: we sort by descending length to ensure longest-match-first.
    const candidates = [_][]const u8{
        "<｜Assistant｜>",
        "<｜User｜>",
        "<|im_start|>",
        "</think>",
        "<think>",
        "<|im_end|>",
    };
        "<|endoftext|>",

    var list = std.ArrayList(SpecialToken).empty;
    errdefer list.deinit(allocator);

    for (candidates) |s| {
        if (token_to_id.get(s)) |id| {
            try list.append(allocator, .{ .text = s, .id = id });
        }
    }

    std.sort.pdq(SpecialToken, list.items, {}, struct {
        fn lessThan(_: void, a: SpecialToken, b: SpecialToken) bool {
            return a.text.len > b.text.len;
        }
    }.lessThan);

    return list.toOwnedSlice(allocator);
}

fn buildByteUnicodeMaps(encoder: *[256]u21, decoder: *std.AutoHashMap(u21, u8)) !void {
    // Ported from the well-known GPT-2 `bytes_to_unicode()` approach.
    // This avoids hardcoding a 256-entry table.

    var scratch_buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&scratch_buf);
    const scratch = fba.allocator();

    var bs = std.ArrayList(u16).empty;
    defer bs.deinit(scratch);
    try bs.ensureTotalCapacity(scratch, 256);

    // bytes that map to themselves as unicode codepoints
    for (33..127) |b| try bs.append(scratch, @intCast(b));
    for (161..173) |b| try bs.append(scratch, @intCast(b));
    for (174..256) |b| try bs.append(scratch, @intCast(b));

    var cs = std.ArrayList(u21).empty;
    defer cs.deinit(scratch);
    try cs.ensureTotalCapacity(scratch, bs.items.len);
    for (bs.items) |b| try cs.append(scratch, @intCast(b));

    var n: u21 = 0;
    var b: u16 = 0;
    while (b < 256) : (b += 1) {
        var found = false;
        for (bs.items) |x| {
            if (x == b) {
                found = true;
                break;
            }
        }
        if (!found) {
            try bs.append(scratch, b);
            try cs.append(scratch, 256 + n);
            n += 1;
        }
    }

    // Build encoder/decoder.
    for (bs.items, 0..) |byte_u16, i| {
        const byte: u8 = @intCast(byte_u16);
        const cp: u21 = cs.items[i];
        encoder[byte] = cp;
        try decoder.put(cp, byte);
    }
}

fn bytesToUnicodeUtf8(allocator: std.mem.Allocator, encoder: [256]u21, bytes: []const u8, out: *std.ArrayList(u8)) !void {
    for (bytes) |b| {
        try codepointToUtf8(allocator, encoder[b], out);
    }
}

fn codepointToUtf8(allocator: std.mem.Allocator, cp: u21, out: *std.ArrayList(u8)) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return Error.InvalidUtf8;
    try out.appendSlice(allocator, buf[0..n]);
}

fn unicodeUtf8ToBytes(allocator: std.mem.Allocator, tok: []const u8, decoder: *const std.AutoHashMap(u21, u8), out: *std.ArrayList(u8)) !void {
    var it = std.unicode.Utf8Iterator{ .bytes = tok, .i = 0 };
    while (it.nextCodepoint()) |cp| {
        const byte = decoder.get(cp) orelse return Error.TokenNotFound;
        try out.append(allocator, byte);
    }
}

const Symbol = struct {
    // UTF-8 slice owned by an arena for this call.
    bytes: []const u8,
};

fn bpe(self: *const Tokenizer, allocator: std.mem.Allocator, word: []const u8) ![]const []const u8 {
    // Split `word` into UTF-8 codepoint symbols.
    var symbols = std.ArrayList(Symbol).empty;
    defer symbols.deinit(allocator);

    var it = std.unicode.Utf8Iterator{ .bytes = word, .i = 0 };
    while (it.nextCodepointSlice()) |slice| {
        try symbols.append(allocator, .{ .bytes = slice });
    }

    if (symbols.items.len == 0) return &[_][]const u8{};

    while (true) {
        var best_rank: ?u32 = null;
        var best_idx: usize = 0;

        var i: usize = 0;
        while (i + 1 < symbols.items.len) : (i += 1) {
            const p = Pair{ .a = symbols.items[i].bytes, .b = symbols.items[i + 1].bytes };
            if (self.pair_rank.get(p)) |rank| {
                if (best_rank == null or rank < best_rank.?) {
                    best_rank = rank;
                    best_idx = i;
                }
            }
        }

        if (best_rank == null) break;

        // Merge symbols[best_idx] and symbols[best_idx+1]
        const a = symbols.items[best_idx].bytes;
        const b = symbols.items[best_idx + 1].bytes;
        const merged = try allocator.alloc(u8, a.len + b.len);
        @memcpy(merged[0..a.len], a);
        @memcpy(merged[a.len..], b);

        symbols.items[best_idx].bytes = merged;
        _ = symbols.orderedRemove(best_idx + 1);
    }

    const out = try allocator.alloc([]const u8, symbols.items.len);
    for (out, 0..) |*dst, i| dst.* = symbols.items[i].bytes;
    return out;
}
