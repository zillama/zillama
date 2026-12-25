const std = @import("std");
const builtin = @import("builtin");

const ggml = @import("ggml");
const ggml_backend = ggml.backend;
const vulkan_backend = ggml.backends.vulkan;

const vk_instance = ggml.backends.vulkan.instance;
const device_init = ggml.backends.vulkan.device_init;
const backend_mod = ggml.backends.vulkan.backend;
const buffer_context = ggml.backends.vulkan.buffer_context;

const llama = @import("llama.zig");
const model_loader_gguf = @import("model_loader_gguf.zig");
const tokenizer_mod = @import("tokenizer.zig");
const kv_cache_mod = @import("kv_cache.zig");
const recurrent_cache_mod = @import("recurrent_cache.zig");
const env_compat = @import("env_compat.zig");
const io_compat = @import("io_compat.zig");
const Timer = @import("time_compat.zig").Timer;

// Ported/inspired from vendor/llama.cpp/examples/main/main.cpp: a minimal
// interactive CLI loop that loads a GGUF model and generates tokens.

fn envBoolValue(name: []const u8, default: bool) bool {
    const val = env_compat.getenv(name) orelse return default;
    const trimmed = std.mem.trim(u8, val, " \t\n\r");
    if (trimmed.len == 0) return default;

    if (std.ascii.eqlIgnoreCase(trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no") or
        std.ascii.eqlIgnoreCase(trimmed, "off"))
    {
        return false;
    }

    if (std.ascii.eqlIgnoreCase(trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "yes") or
        std.ascii.eqlIgnoreCase(trimmed, "on"))
    {
        return true;
    }

    // Presence-based fallback: any other value enables.
    return true;
}

fn debugLogitsRegularEnabled() bool {
    return env_compat.getenv("ZILLAMA_DEBUG_LOGITS_REGULAR") != null;
}

pub const Error = error{
    MissingPrompt,
    UnsupportedArch,
    VulkanUnavailable,
    LogitsUnavailable,
    BufferNotFound,
    BufferNotHostVisible,
    MapFailed,
    InvalidMetadata,
    UnsupportedPleTensorType,
    TokenIndexOverflow,
} || std.mem.Allocator.Error || std.Io.File.OpenError || model_loader_gguf.Error || tokenizer_mod.Error || ggml.Error;

pub const CliOptions = struct {
    /// Additional GGUF shards, matching llama.cpp's `--ple`/`--shard` option.
    shards: []const []const u8 = &.{},
    prompt: ?[]const u8 = null,
    interactive: bool = false,
    // Wrap prompts using a minimal envelope inferred from GGUF `tokenizer.chat_template`.
    // This is intended to match model-specific templates embedded in GGUF.
    chat: bool = false,
    // Disable auto chat-template wrapping.
    // When set, prompts are passed through unchanged unless `chatml` is enabled.
    no_chat: bool = false,
    // Wrap prompts in a Qwen-style ChatML envelope:
    //   <|im_start|>role\n...<|im_end|>\n<|im_start|>assistant\n
    chatml: bool = false,
    n_predict: u32 = 64,
    // Cap context length used for KV cache allocation.
    // If null: use the model's declared context length.
    // If set: effective n_ctx = min(model_n_ctx, n_ctx).
    n_ctx: ?u32 = null,
    temp: f32 = 0.8,
    top_k: u32 = 40,
    top_p: f32 = 0.95,
    seed: u64 = 0,

    // Prompt ingestion chunk size (multi-token prefill batching).
    // Must be >= 1.
    prefill_max_tokens: usize = 512,

    // Debug: print prompt / generated token IDs to stderr.
    dump_tokens: bool = false,

    // Refactor: zillama CLI feature (no vendor equivalent).
    // Print an Ollama-like timing summary (load/prompt-eval/eval/token rates).
    verbose: bool = false,
};

const RunOnceSummary = struct {
    runner_init_ns: u64 = 0,
    prompt_eval_ns: u64 = 0,
    eval_ns: u64 = 0,
    prompt_tokens: usize = 0,
    eval_tokens: usize = 0,
};

fn secondsFromNs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
}

fn printVerboseSummary(total_ns: u64, load_ns: u64, s: RunOnceSummary) void {
    const total_s = secondsFromNs(total_ns);
    const load_s = secondsFromNs(load_ns);
    const prompt_s = secondsFromNs(s.prompt_eval_ns);
    const eval_s = secondsFromNs(s.eval_ns);

    const prompt_rate: f64 = if (s.prompt_eval_ns == 0) 0 else @as(f64, @floatFromInt(s.prompt_tokens)) / prompt_s;
    const eval_rate: f64 = if (s.eval_ns == 0) 0 else @as(f64, @floatFromInt(s.eval_tokens)) / eval_s;

    // Keep the format close to `ollama run --verbose` so it’s easy to compare.
    std.debug.print("\n", .{});
    std.debug.print("total duration:       {d:.3}s\n", .{total_s});
    std.debug.print("load duration:        {d:.3}s\n", .{load_s});
    std.debug.print("prompt eval count:    {} token(s)\n", .{s.prompt_tokens});
    std.debug.print("prompt eval duration: {d:.3}s\n", .{prompt_s});
    std.debug.print("prompt eval rate:     {d:.2} tokens/s\n", .{prompt_rate});
    std.debug.print("eval count:           {} token(s)\n", .{s.eval_tokens});
    std.debug.print("eval duration:        {d:.3}s\n", .{eval_s});
    std.debug.print("eval rate:            {d:.2} tokens/s\n", .{eval_rate});
}

fn startTimerOptional(label: []const u8) ?Timer {
    return Timer.start() catch |err| {
        std.log.debug("timer start failed for {s}: {}", .{ label, err });
        return null;
    };
}

fn writeF32Bin(path: []const u8, data: []const f32) !void {
    const io = io_compat.get();
    std.Io.Dir.cwd().createDirPath(io, "data") catch |err| {
        std.log.warn("failed to ensure 'data' directory exists before writing '{s}': {}", .{ path, err });
    };

    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);

    try file.writeStreamingAll(io, std.mem.sliceAsBytes(data));
}

fn resolveTensorBufferContext(
    buf_ctx: *buffer_context.BufferContext,
    tensor: *ggml.ggml_tensor_struct,
) !*buffer_context.BufferContext {
    if (buf_ctx.getTensorBuffer(tensor) != null) return buf_ctx;
    if (buffer_context.getTensorDeviceIdx(tensor)) |device_idx| {
        if (buffer_context.getContextForDevice(device_idx)) |owner_ctx| {
            if (owner_ctx.getTensorBuffer(tensor) != null) return owner_ctx;
        }
    }
    return Error.BufferNotFound;
}

fn readColumnF16OrF32AsF32(
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
    rows: usize,
    col: usize,
) ![]f32 {
    const owner_ctx = try resolveTensorBufferContext(buf_ctx, tensor);
    const buf = owner_ctx.getTensorBuffer(tensor) orelse return Error.BufferNotFound;
    const start: u64 = owner_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs)) + @as(u64, @intCast(tensor.strides[1])) * @as(u64, @intCast(col));

    if (debugLogitsRegularEnabled()) {
        std.debug.print("DEBUG_TENSOR: buffer={x} dims=[{},{},{},{}] strides=[{},{},{},{}] col={} rows={} start_offset={}\n", .{
            @backingInt(buf.buffer),
            tensor.dims[0],
            tensor.dims[1],
            tensor.dims[2],
            tensor.dims[3],
            tensor.strides[0],
            tensor.strides[1],
            tensor.strides[2],
            tensor.strides[3],
            col,
            rows,
            start,
        });
    }

    const out = try allocator.alloc(f32, rows);

    switch (tensor.type_) {
        .F32 => {
            try vulkan_backend.buffer.bufferRead(
                buf,
                start,
                @ptrCast(std.mem.sliceAsBytes(out).ptr),
                @as(u64, @intCast(rows * @sizeOf(f32))),
            );

            // DEBUG: Show first few logits for comparison
            if (env_compat.getenv("ZILLAMA_CHECK_LOGITS_OUTPUT") != null) {
                std.debug.print("LOGITS_READ: col={} first 10: ", .{col});
                for (0..@min(10, out.len)) |i| {
                    std.debug.print("{d:.4} ", .{out[i]});
                }
                std.debug.print("\n", .{});

                // Also read token 0's logits for comparison
                if (col > 0) {
                    const token0_start: u64 = owner_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));
                    var token0_logits: [10]f32 = undefined;
                    try vulkan_backend.buffer.bufferRead(
                        buf,
                        token0_start,
                        @ptrCast(std.mem.sliceAsBytes(token0_logits[0..]).ptr),
                        10 * @sizeOf(f32),
                    );
                    std.debug.print("LOGITS_READ: col=0 first 10: ", .{});
                    for (0..10) |i| {
                        std.debug.print("{d:.4} ", .{token0_logits[i]});
                    }
                    std.debug.print("\n", .{});
                }
            }

            return out;
        },
        .F16 => {
            const tmp = try allocator.alloc(u16, rows);
            defer allocator.free(tmp);
            try vulkan_backend.buffer.bufferRead(
                buf,
                start,
                @ptrCast(std.mem.sliceAsBytes(tmp).ptr),
                @as(u64, @intCast(rows * @sizeOf(u16))),
            );
            for (tmp, 0..) |bits, i| {
                out[i] = @as(f32, @floatCast(@as(f16, @bitCast(bits))));
            }
            return out;
        },
        else => return Error.InvalidMetadata,
    }
}

fn formatChatmlTurn(allocator: std.mem.Allocator, role: []const u8, content: []const u8, add_assistant_prefix: bool) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    _ = try formatChatmlTurnInto(&out, allocator, role, content, add_assistant_prefix);
    return out.toOwnedSlice(allocator);
}

fn maybePrependBos(allocator: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer, tokens: []tokenizer_mod.TokenId) ![]tokenizer_mod.TokenId {
    const bos = tok.special.bos orelse return tokens;
    if (tokens.len != 0 and tokens[0] == bos) return tokens;

    const out = try allocator.alloc(tokenizer_mod.TokenId, tokens.len + 1);
    out[0] = bos;
    @memcpy(out[1..], tokens);
    return out;
}

const ChatTemplateKind = enum {
    none,
    qwen3,
    chatml,
    qwen4,
};

fn detectChatTemplateKind(chat_template: ?[]const u8) ChatTemplateKind {
    const tpl = chat_template orelse return .none;

    // Qwen4 templates include a fixed system reasoning-effort banner and a
    // prefilled ` thinking` marker in the assistant generation prompt.
    if (std.mem.indexOf(u8, tpl, "Reasoning effort is set to") != null and
        std.mem.indexOf(u8, tpl, "<|im_start|>") != null)
    {
        return .qwen4;
    }

    // Qwen3 / DeepSeek-R1 distill templates in GGUF commonly use these markers.
    if (std.mem.indexOf(u8, tpl, "<｜User｜>") != null and std.mem.indexOf(u8, tpl, "<｜Assistant｜>") != null) {
        return .qwen3;
    }

    // ChatML markers.
    if (std.mem.indexOf(u8, tpl, "<|im_start|>") != null and std.mem.indexOf(u8, tpl, "<|im_end|>") != null) {
        return .chatml;
    }

    return .none;
}

fn formatChatmlTurnInto(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    role: []const u8,
    content: []const u8,
    add_assistant_prefix: bool,
) ![]const u8 {
    out.clearRetainingCapacity();
    try out.appendSlice(allocator, "<|im_start|>");
    try out.appendSlice(allocator, role);
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, content);
    try out.appendSlice(allocator, "<|im_end|>\n");
    if (add_assistant_prefix) {
        try out.appendSlice(allocator, "<|im_start|>assistant\n");
    }
    return out.items;
}

fn formatUserTurnAutoInto(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    kind: ChatTemplateKind,
    content: []const u8,
) ![]const u8 {
    out.clearRetainingCapacity();
    return switch (kind) {
        .qwen3 => blk: {
            try out.appendSlice(allocator, "<｜User｜>");
            try out.appendSlice(allocator, content);
            try out.appendSlice(allocator, "<｜Assistant｜>");
            break :blk out.items;
        },
        .chatml => formatChatmlTurnInto(out, allocator, "user", content, true),
        .qwen4 => blk: {
            // Matches the GGUF Qwen4 Jinja template up to the assistant role
            // prefix, but leaves the opening think marker to the model so the
            // generated stream starts with the ` thinking` token.
            try out.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n");
            try out.appendSlice(allocator, "<|im_start|>user\n");
            try out.appendSlice(allocator, content);
            try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");
            break :blk out.items;
        },
        .none => blk: {
            try out.appendSlice(allocator, content);
            break :blk out.items;
        },
    };
}

fn formatSystemPromptAutoInto(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    kind: ChatTemplateKind,
    content: []const u8,
) ![]const u8 {
    out.clearRetainingCapacity();
    return switch (kind) {
        .qwen3, .none, .qwen4 => blk: {
            try out.appendSlice(allocator, content);
            break :blk out.items;
        },
        .chatml => formatChatmlTurnInto(out, allocator, "system", content, false),
    };
}

fn textLooksLikeWrappedChat(kind: ChatTemplateKind, text: []const u8) bool {
    return switch (kind) {
        .qwen3 => std.mem.indexOf(u8, text, "<｜User｜>") != null or std.mem.indexOf(u8, text, "<｜Assistant｜>") != null,
        .chatml, .qwen4 => std.mem.indexOf(u8, text, "<|im_start|>") != null or std.mem.indexOf(u8, text, "<|im_end|>") != null,
        .none => false,
    };
}

fn shouldUseChatTemplate(opts: CliOptions, kind: ChatTemplateKind, prompt: []const u8) bool {
    if (opts.chatml) return false;
    if (opts.no_chat) return false;
    if (opts.chat) return true;
    if (kind == .none) return false;
    // Auto-enable template wrapping when the model advertises a known chat template
    // and the user's prompt doesn't already contain the template markers.
    return !textLooksLikeWrappedChat(kind, prompt);
}

fn decodeTokensScratch(
    scratch: *RuntimeScratch,
    tok: *const tokenizer_mod.Tokenizer,
    allocator: std.mem.Allocator,
    tokens: []const tokenizer_mod.TokenId,
) ![]const u8 {
    scratch.decoded_text.clearRetainingCapacity();
    try tok.decodeAppend(allocator, &scratch.decoded_text, tokens);
    return scratch.decoded_text.items;
}

const PrefillVariant = struct {
    n_tokens: usize,
    cgraph: ggml.ggml_cgraph,
    res: llama.llm_graph_result,
    token_buf: []i32,
    pos_buf: []i32,
    rope_pos_buf: ?[]i32,
    ple_rows_buf: ?[]i32,
    ple_embd_buf: ?[]f32,
    qsa_pool_idxs_buf: ?[]i32,
    qsa_pool_mask_buf: ?[]f32,
    qsa_tail_idxs_buf: ?[]i32,
    qsa_pool_pos_buf: ?[]i32,
    rs_copy_buf: ?[]i32,
};

const RuntimeScratch = struct {
    logits_f32: []f32 = &[_]f32{},
    logits_f16: []u16 = &[_]u16{},
    sample_idxs: []usize = &[_]usize{},
    sample_probs: []f32 = &[_]f32{},
    decoded_text: std.ArrayList(u8) = .empty,

    fn deinit(self: *RuntimeScratch, allocator: std.mem.Allocator) void {
        if (self.logits_f32.len != 0) allocator.free(self.logits_f32);
        if (self.logits_f16.len != 0) allocator.free(self.logits_f16);
        if (self.sample_idxs.len != 0) allocator.free(self.sample_idxs);
        if (self.sample_probs.len != 0) allocator.free(self.sample_probs);
        self.decoded_text.deinit(allocator);
        self.* = .{};
    }

    fn ensureLogitsF32(self: *RuntimeScratch, allocator: std.mem.Allocator, rows: usize) ![]f32 {
        return ensureOwnedCapacity(f32, allocator, &self.logits_f32, rows);
    }

    fn ensureLogitsF16(self: *RuntimeScratch, allocator: std.mem.Allocator, rows: usize) ![]u16 {
        return ensureOwnedCapacity(u16, allocator, &self.logits_f16, rows);
    }

    fn ensureSampleIdxs(self: *RuntimeScratch, allocator: std.mem.Allocator, count: usize) ![]usize {
        return ensureOwnedCapacity(usize, allocator, &self.sample_idxs, count);
    }

    fn ensureSampleProbs(self: *RuntimeScratch, allocator: std.mem.Allocator, count: usize) ![]f32 {
        return ensureOwnedCapacity(f32, allocator, &self.sample_probs, count);
    }
};

fn ensureOwnedCapacity(comptime T: type, allocator: std.mem.Allocator, buf: *[]T, needed: usize) ![]T {
    if (buf.*.len < needed) {
        if (buf.*.len != 0) allocator.free(buf.*);
        buf.* = try allocator.alloc(T, needed);
    }
    return buf.*[0..needed];
}

fn tensorBase(t: *ggml.ggml_tensor_struct) *ggml.ggml_tensor_struct {
    var cur = t;
    while (cur.view_src) |src| {
        cur = src;
    }
    return cur;
}

fn freeGraphBuffers(allocator: std.mem.Allocator, buf_ctx: *buffer_context.BufferContext, cgraph: *const ggml.ggml_cgraph) void {
    _ = buf_ctx;
    _ = allocator;

    const n_leafs: usize = @intCast(cgraph.graph.n_leafs);
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);

    for (cgraph.graph.leafs[0..n_leafs]) |t| {
        const base = tensorBase(t);
        buffer_context.freeTensorBufferGlobal(base);
    }

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        const base = tensorBase(t);
        buffer_context.freeTensorBufferGlobal(base);

        for (t.src) |maybe_src| {
            if (maybe_src) |src_t| {
                const src_base = tensorBase(src_t);
                buffer_context.freeTensorBufferGlobal(src_base);
            }
        }
    }
}

fn readColumnF16OrF32AsF32Scratch(
    scratch: *RuntimeScratch,
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
    rows: usize,
    col: usize,
) ![]const f32 {
    const owner_ctx = try resolveTensorBufferContext(buf_ctx, tensor);
    const buf = owner_ctx.getTensorBuffer(tensor) orelse return Error.BufferNotFound;
    const start: u64 = owner_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs)) + @as(u64, @intCast(tensor.strides[1])) * @as(u64, @intCast(col));
    const out = try scratch.ensureLogitsF32(allocator, rows);

    switch (tensor.type_) {
        .F32 => {
            try vulkan_backend.buffer.bufferRead(
                buf,
                start,
                @ptrCast(std.mem.sliceAsBytes(out).ptr),
                @as(u64, @intCast(rows * @sizeOf(f32))),
            );
            return out;
        },
        .F16 => {
            const tmp = try scratch.ensureLogitsF16(allocator, rows);
            try vulkan_backend.buffer.bufferRead(
                buf,
                start,
                @ptrCast(std.mem.sliceAsBytes(tmp).ptr),
                @as(u64, @intCast(rows * @sizeOf(u16))),
            );
            for (tmp, 0..) |bits, i| {
                out[i] = @as(f32, @floatCast(@as(f16, @bitCast(bits))));
            }
            return out;
        },
        else => return Error.InvalidMetadata,
    }
}

fn readLogitsColumnF32Scratch(
    scratch: *RuntimeScratch,
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
    vocab: usize,
    col: usize,
) ![]const f32 {
    return readColumnF16OrF32AsF32Scratch(scratch, allocator, tensor, buf_ctx, vocab, col);
}

pub fn run(allocator: std.mem.Allocator, model_path: []const u8, opts: CliOptions) !void {
    // `ollama run --verbose`-style summary (non-interactive).
    var total_timer = if (opts.verbose and !opts.interactive) startTimerOptional("total") else null;
    var load_timer = if (opts.verbose and !opts.interactive) startTimerOptional("load") else null;

    var loaded = try model_loader_gguf.loadWithShards(allocator, model_path, opts.shards);
    defer loaded.deinit();

    // DEBUG: Trace embedding tensor data
    if (env_compat.getenv("ZILLAMA_TRACE_EMBD") != null) {
        if (loaded.model.tok_embd) |embd| {
            std.debug.print("[EMBD] type={s} dims=[{},{},{},{}] nbytes={}\n", .{
                @tagName(embd.type_),
                embd.dims[0],
                embd.dims[1],
                embd.dims[2],
                embd.dims[3],
                embd.nbytes(),
            });
            // Also trace the GGUF tensor offset
            if (loaded.gguf_ctx.findTensor("token_embd.weight")) |tidx| {
                const tinfo = loaded.gguf_ctx.getTensor(tidx);
                std.debug.print("[EMBD] GGUF data_offset={} (tensor local), ctx data_offset={}\n", .{
                    tinfo.data_offset,
                    loaded.gguf_ctx.data_offset,
                });
            }
            if (embd.data) |data_ptr| {
                const bytes: [*]const u8 = @ptrCast(data_ptr);
                std.debug.print("[EMBD] First 32 bytes: ", .{});
                for (0..32) |i| {
                    std.debug.print("{x:0>2} ", .{bytes[i]});
                }
                std.debug.print("\n", .{});
            } else {
                std.debug.print("[EMBD] WARNING: data is null!\n", .{});
            }
        } else {
            std.debug.print("[EMBD] WARNING: tok_embd not found in model!\n", .{});
        }
    }

    // Tokenizer (GGUF-backed)
    var tok = try tokenizer_mod.Tokenizer.init(allocator, &loaded.gguf_ctx);
    defer tok.deinit();

    // Vulkan init (best-effort: if not available, fail clearly)
    vk_instance.instanceInit(allocator) catch |err| {
        std.log.warn("Vulkan instanceInit failed: {}", .{err});
        return Error.VulkanUnavailable;
    };
    defer vk_instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch |err| {
        std.log.warn("Vulkan getRegistry failed: {}", .{err});
        return Error.VulkanUnavailable;
    };
    defer backend_mod.deinitRegistry();

    // Global buffer contexts and their Vulkan buffers must be torn down on exit,
    // otherwise the debug allocator will report leaks (and it drowns out Vulkan
    // per-op tracing when debugging DeviceLost).
    defer buffer_context.deinitGlobalContext(allocator);

    // Make sure global buffer contexts exist for device 0 (single-device for now).
    if (buffer_context.getGlobalContext() == null) {
        const dev = device_init.getDevice(allocator, 0) catch |err| {
            std.log.warn("Vulkan getDevice(0) failed: {}", .{err});
            return Error.VulkanUnavailable;
        };
        buffer_context.initGlobalContext(allocator, dev) catch |err| {
            std.log.warn("Vulkan initGlobalContext(0) failed: {}", .{err});
            return Error.VulkanUnavailable;
        };
    }

    const prompt = opts.prompt orelse if (opts.interactive) "" else return Error.MissingPrompt;

    // Build model metadata once.
    const hparams = try buildHparamsForLoaded(&loaded);
    var cparams = buildCparams(&loaded.gguf_ctx);
    applyCliOverridesToCparams(&cparams, opts);

    if (!opts.interactive) {
        const base_load_ns: u64 = if (load_timer) |*t| t.read() else 0;
        const summary = try runOnce(allocator, &loaded, &tok, prompt, hparams, &cparams, opts);
        if (total_timer) |*t| {
            const total_ns: u64 = t.read();
            const load_ns: u64 = base_load_ns + summary.runner_init_ns;
            printVerboseSummary(total_ns, load_ns, summary);
        }
        return;
    }

    var session = try InteractiveSession.init(allocator, &loaded, hparams, &cparams);
    defer session.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(opts.seed);

    const chat_template = loaded.gguf_ctx.kvGetString("tokenizer.chat_template") catch |err| blk: {
        if (err != error.KeyNotFound) std.log.warn("failed reading 'tokenizer.chat_template': {}", .{err});
        break :blk "";
    };
    const chat_kind: ChatTemplateKind = detectChatTemplateKind(if (chat_template.len == 0) null else chat_template);

    var input_text_buf = std.ArrayList(u8).empty;
    defer input_text_buf.deinit(allocator);

    if (prompt.len != 0) {
        // Treat any initial prompt as a system message and feed it into the session.
        if (shouldUseChatTemplate(opts, chat_kind, prompt)) {
            const sys_text = try formatSystemPromptAutoInto(&input_text_buf, allocator, chat_kind, prompt);
            // Keep prefill single-token to reduce VRAM pressure.
            try session.feedText(allocator, &tok, sys_text, 1);
        } else if (opts.chatml) {
            const sys_text = try formatChatmlTurnInto(&input_text_buf, allocator, "system", prompt, false);
            // Keep prefill single-token to reduce VRAM pressure.
            try session.feedText(allocator, &tok, sys_text, 1);
        } else {
            try session.feedText(allocator, &tok, prompt, opts.prefill_max_tokens);
        }
        std.debug.print("{s}\n", .{prompt});
    }

    // Interactive loop: one model session + KV cache.
    var lr = LineReader.init(std.Io.File.stdin());
    var line_buf = std.ArrayList(u8).empty;
    defer line_buf.deinit(allocator);
    while (true) {
        std.debug.print("\n> ", .{});
        const line_full = try lr.readLineInto(allocator, &line_buf) orelse break;

        var line_end = line_full.len;
        while (line_end > 0 and (line_full[line_end - 1] == '\r' or line_full[line_end - 1] == '\n')) : (line_end -= 1) {}
        const line = line_full[0..line_end];
        if (line.len == 0) continue;

        if (std.mem.startsWith(u8, line, "/")) {
            if (std.mem.eql(u8, line, "/exit") or std.mem.eql(u8, line, "/quit")) {
                break;
            }
            if (std.mem.eql(u8, line, "/reset")) {
                try session.reset(allocator);
                std.debug.print("(session reset)\n", .{});
                continue;
            }

            std.debug.print("Unknown command. Supported: /reset, /exit\n", .{});
            continue;
        }

        if (shouldUseChatTemplate(opts, chat_kind, line)) {
            const input_text = try formatUserTurnAutoInto(&input_text_buf, allocator, chat_kind, line);
            // Wrapping adds extra tokens; keep prefill single-token to reduce VRAM pressure.
            try session.feedText(allocator, &tok, input_text, 1);
        } else if (opts.chatml) {
            const input_text = try formatChatmlTurnInto(&input_text_buf, allocator, "user", line, true);
            // ChatML wrapping adds extra tokens; keep prefill single-token to reduce VRAM pressure.
            try session.feedText(allocator, &tok, input_text, 1);
        } else {
            // Feed user input (add a newline delimiter to separate turns).
            input_text_buf.clearRetainingCapacity();
            try input_text_buf.appendSlice(allocator, line);
            try input_text_buf.append(allocator, '\n');
            try session.feedText(allocator, &tok, input_text_buf.items, opts.prefill_max_tokens);
        }
        try session.generate(allocator, &tok, opts, prng.random());
    }
}

fn applyCliOverridesToCparams(cparams: *llama.llama_cparams, opts: CliOptions) void {
    if (opts.n_ctx) |cap| {
        if (cap > 0) {
            cparams.n_ctx = @min(cparams.n_ctx, cap);
            cparams.n_ctx_seq = @min(cparams.n_ctx_seq, cap);
        }
    }
}

const LineReader = struct {
    file: std.Io.File,
    buf: [4096]u8 = undefined,
    start: usize = 0,
    end: usize = 0,

    fn init(file: std.Io.File) LineReader {
        return .{ .file = file };
    }

    fn readLineInto(self: *LineReader, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !?[]const u8 {
        out.clearRetainingCapacity();

        while (true) {
            if (self.start >= self.end) {
                const n = try self.file.readStreaming(io_compat.get(), &.{self.buf[0..]});
                if (n == 0) {
                    if (out.items.len == 0) return null;
                    break;
                }
                self.start = 0;
                self.end = n;
            }

            const chunk = self.buf[self.start..self.end];
            if (std.mem.indexOfScalar(u8, chunk, '\n')) |rel_nl| {
                const part = chunk[0..rel_nl];
                try out.appendSlice(allocator, part);
                self.start += rel_nl + 1;
                break;
            } else {
                try out.appendSlice(allocator, chunk);
                self.start = self.end;
            }
        }

        return out.items;
    }

    fn readLineAlloc(self: *LineReader, allocator: std.mem.Allocator) !?[]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);

        _ = try self.readLineInto(allocator, &out) orelse return null;
        return out.toOwnedSlice(allocator);
    }
};

fn isFatalPrefillBackendError(err: anyerror) bool {
    // A failed graph dispatch can often be retried with a smaller batch. A Vulkan
    // submit or synchronization error means the device/queue state is no longer
    // trustworthy, so replaying on that backend can turn a DeviceLost into a crash.
    return err == error.VulkanError or err == error.SyncFailed;
}

test "cli: prefill retries graph dispatch failures but stops after Vulkan failure" {
    try std.testing.expect(isFatalPrefillBackendError(error.VulkanError));
    try std.testing.expect(isFatalPrefillBackendError(error.SyncFailed));
    try std.testing.expect(!isFatalPrefillBackendError(error.GraphComputeFailed));
}

fn runOnce(
    allocator: std.mem.Allocator,
    loaded: *model_loader_gguf.LoadedGgufModel,
    tok: *tokenizer_mod.Tokenizer,
    prompt: []const u8,
    hparams: llama.llama_hparams,
    cparams: *llama.llama_cparams,
    opts: CliOptions,
) !RunOnceSummary {
    const stdout = std.Io.File.stdout();
    var summary: RunOnceSummary = .{};

    var prompt_text_buf = std.ArrayList(u8).empty;
    defer prompt_text_buf.deinit(allocator);

    const chat_template = loaded.gguf_ctx.kvGetString("tokenizer.chat_template") catch |err| blk: {
        if (err != error.KeyNotFound) std.log.warn("failed reading 'tokenizer.chat_template': {}", .{err});
        break :blk "";
    };
    const chat_kind: ChatTemplateKind = detectChatTemplateKind(if (chat_template.len == 0) null else chat_template);
    const use_chat_template = shouldUseChatTemplate(opts, chat_kind, prompt);

    const prompt_text: []const u8 = if (use_chat_template)
        try formatUserTurnAutoInto(&prompt_text_buf, allocator, chat_kind, prompt)
    else if (opts.chatml)
        try formatChatmlTurnInto(&prompt_text_buf, allocator, "user", prompt, true)
    else
        prompt;

    if (opts.dump_tokens) {
        const tok_model = loaded.gguf_ctx.kvGetString("tokenizer.ggml.model") catch |err| blk: {
            if (err != error.KeyNotFound) std.log.warn("failed reading 'tokenizer.ggml.model': {}", .{err});
            break :blk "";
        };
        const tok_pre = loaded.gguf_ctx.kvGetString("tokenizer.ggml.pre") catch |err| blk: {
            if (err != error.KeyNotFound) std.log.warn("failed reading 'tokenizer.ggml.pre': {}", .{err});
            break :blk "";
        };
        std.debug.print("\n[zillama] tokenizer.ggml.model='{s}' tokenizer.ggml.pre='{s}'\n", .{ tok_model, tok_pre });
        std.debug.print("[zillama] vocab_size={}\n", .{tok.inner.tokens.len});

        std.debug.print("[zillama] special_token_ids: bos={?d} eos={?d} eot={?d} eom={?d}\n", .{
            tok.special.bos,
            tok.special.eos,
            tok.special.eot,
            tok.special.eom,
        });

        if (tok.special.bos) |id| debugDumpSingleToken(allocator, tok, "bos", id);
        if (tok.special.eos) |id| debugDumpSingleToken(allocator, tok, "eos", id);
        if (tok.special.eot) |id| debugDumpSingleToken(allocator, tok, "eot", id);
        if (tok.special.eom) |id| debugDumpSingleToken(allocator, tok, "eom", id);

        std.debug.print("[zillama] tokenizer.chat_template: len={} kind={s} applied={}\n", .{
            chat_template.len,
            @tagName(chat_kind),
            use_chat_template,
        });
        if (chat_template.len != 0) {
            debugDumpTextPreview("chat_template", chat_template);
        }
        std.debug.print("[zillama] prompt_wrapping: use_chat_template={} chatml={}\n", .{ use_chat_template, opts.chatml });
        debugDumpTextPreview("prompt(raw)", prompt);
        if (prompt_text.ptr != prompt.ptr or prompt_text.len != prompt.len) {
            debugDumpTextPreview("prompt(wrapped)", prompt_text);
        }
    }

    // Encode prompt.
    const prompt_tokens_raw = try tok.encode(allocator, prompt_text);
    defer allocator.free(prompt_tokens_raw);

    if (opts.dump_tokens) {
        std.debug.print("\n[zillama] prompt_text bytes={}\n", .{prompt_text.len});
        std.debug.print("[zillama] prompt_tokens_raw (no BOS prepend):", .{});
        for (prompt_tokens_raw) |t| std.debug.print(" {d}", .{t});
        std.debug.print("\n", .{});
        debugDumpTokenPieces(allocator, tok, "prompt_tokens_raw_pieces", prompt_tokens_raw);
    }

    var prompt_tokens = try maybePrependBos(allocator, tok, prompt_tokens_raw);
    defer if (prompt_tokens.ptr != prompt_tokens_raw.ptr) allocator.free(prompt_tokens);
    summary.prompt_tokens = prompt_tokens.len;

    if (opts.dump_tokens and prompt_tokens.ptr != prompt_tokens_raw.ptr) {
        std.debug.print("[zillama] prompt_tokens (after BOS prepend):", .{});
        for (prompt_tokens) |t| std.debug.print(" {d}", .{t});
        std.debug.print("\n", .{});
        debugDumpTokenPieces(allocator, tok, "prompt_tokens_pieces", prompt_tokens);

        // Sanity check: peek at token embedding rows on CPU for BOS and the last prompt token.
        // This helps validate Vulkan GET_ROWS correctness (especially for Q4_K embeddings).
        if (tok.special.bos) |bos_id| {
            debugDumpTokEmbQ4KPrefix(loaded, bos_id, "BOS");
        }
        debugDumpTokEmbQ4KPrefix(loaded, prompt_tokens[prompt_tokens.len - 1], "LAST_PROMPT");
    }

    // Emit user prompt as-is (not the wrapped ChatML).
    try stdout.writeStreamingAll(io_compat.get(), prompt);

    var prng = std.Random.DefaultPrng.init(opts.seed);
    const rng = prng.random();

    // Create a single-token graph and run incremental prefill + decode with KV cache.
    var init_timer = if (opts.verbose) startTimerOptional("runner_init") else null;
    var runner = try ModelRunner.init(allocator, loaded, hparams, cparams);
    runner.bindInputPointers(); // Must be called after init() since struct was moved
    defer runner.deinit(allocator);
    if (init_timer) |*t| summary.runner_init_ns = t.read();

    var pos: i32 = 0;
    var last_logits: []const f32 = &[_]f32{};

    // Prefill: evaluate the prompt in chunks when possible to reduce TTFT.
    //
    // Some Vulkan pipelines may not support multi-token prefill for all quant types
    // on all devices; if a chunked prefill fails, fall back by halving the chunk size
    // until 1 (token-by-token).
    var prefill_timer = if (opts.verbose) startTimerOptional("prefill") else null;
    const max_chunk: usize = @max(@as(usize, 1), opts.prefill_max_tokens);
    if (debugLogitsRegularEnabled()) {
        std.debug.print("DEBUG_PREFILL: max_chunk={} prompt_tokens.len={}\n", .{ max_chunk, prompt_tokens.len });
    }
    var prefill_warned: bool = false;
    var i_tok: usize = 0;
    while (i_tok < prompt_tokens.len) {
        const remaining = prompt_tokens.len - i_tok;
        var chunk_len: usize = @min(max_chunk, remaining);
        const log_times = env_compat.getenv("ZILLAMA_VK_LOG_LOAD_TIMES") != null;
        if (log_times and i_tok == 0 and chunk_len > 1) {
            std.log.info("vk load: prefill chunk start pos={} n_tokens={}", .{ pos, chunk_len });
        }

        // Try chunked prefill first when chunk_len > 1, falling back by halving.
        while (chunk_len > 1) {
            const logits = runner.evalBatchScratch(allocator, prompt_tokens[i_tok .. i_tok + chunk_len], pos) catch |err| {
                if (isFatalPrefillBackendError(err)) {
                    std.log.err("vk prefill stopped after a fatal backend error (n_tokens={}): {}", .{ chunk_len, err });
                    return err;
                }
                if (!prefill_warned) {
                    prefill_warned = true;
                    std.log.warn(
                        "vk prefill: batched prefill failed (n_tokens={}): {}; falling back to smaller chunks / single-token",
                        .{ chunk_len, err },
                    );
                }

                try runner.resetAndReplayTokens(allocator, prompt_tokens[0..i_tok]);
                pos = std.math.cast(i32, i_tok) orelse return Error.TokenIndexOverflow;
                chunk_len = @max(@as(usize, 1), chunk_len / 2);
                continue;
            };

            last_logits = logits;
            pos += @intCast(chunk_len);
            i_tok += chunk_len;
            break;
        }

        // If chunk_len reached 1, fall back to token-by-token.
        if (chunk_len == 1) {
            last_logits = try runner.evalTokenScratch(allocator, prompt_tokens[i_tok], pos);
            pos += 1;
            i_tok += 1;
        }
    }
    if (prefill_timer) |*t| summary.prompt_eval_ns = t.read();

    // If prompt is empty, we currently have no logits to sample from.
    if (last_logits.len == 0) {
        try stdout.writeStreamingAll(io_compat.get(), "\n");
        return summary;
    }

    var step: u32 = 0;
    var eval_timer = if (opts.verbose) startTimerOptional("eval") else null;
    while (step < opts.n_predict) : (step += 1) {
        if (env_compat.getenv("ZILLAMA_DUMP_TOP_TOKENS") != null and step == 0) {
            dumpTopTokens(allocator, tok, last_logits, 10) catch |err| {
                std.log.warn("dumpTopTokens failed: {}", .{err});
            };
        }

        const next = try sampleFromLogits(&runner.runtime_scratch, allocator, last_logits, opts, rng);

        if (opts.dump_tokens) {
            std.debug.print("[zillama] gen[{d}] token_id={d}\n", .{ step, next });
        }

        if (tok.isStopToken(next)) break;

        const chunk = try decodeTokensScratch(&runner.runtime_scratch, tok, allocator, &[_]tokenizer_mod.TokenId{next});
        try stdout.writeStreamingAll(io_compat.get(), chunk);
        summary.eval_tokens +|= 1;

        if (!tok.hasStopTokens() and opts.interactive) {
            if (std.mem.indexOfScalar(u8, chunk, '\n') != null) break;
        }

        last_logits = try runner.evalTokenScratch(allocator, next, pos);
        pos += 1;
    }
    if (eval_timer) |*t| summary.eval_ns = t.read();

    try stdout.writeStreamingAll(io_compat.get(), "\n");
    return summary;
}

const InteractiveSession = struct {
    loaded: *model_loader_gguf.LoadedGgufModel,
    hparams: llama.llama_hparams,
    cparams: *llama.llama_cparams,

    runner: ModelRunner,
    pos: i32,
    last_logits: ?[]const f32,
    history_tokens: std.ArrayList(tokenizer_mod.TokenId),

    pub fn init(
        allocator: std.mem.Allocator,
        loaded: *model_loader_gguf.LoadedGgufModel,
        hparams: llama.llama_hparams,
        cparams: *llama.llama_cparams,
    ) !InteractiveSession {
        var runner = try ModelRunner.init(allocator, loaded, hparams, cparams);
        runner.bindInputPointers(); // Must be called after init() since struct was moved
        return .{
            .loaded = loaded,
            .hparams = hparams,
            .cparams = cparams,
            .runner = runner,
            .pos = 0,
            .last_logits = null,
            .history_tokens = .empty,
        };
    }

    pub fn deinit(self: *InteractiveSession, allocator: std.mem.Allocator) void {
        self.history_tokens.deinit(allocator);
        self.runner.deinit(allocator);
        self.* = undefined;
    }

    pub fn reset(self: *InteractiveSession, allocator: std.mem.Allocator) !void {
        if (self.last_logits != null) {
            self.last_logits = null;
        }
        self.history_tokens.clearRetainingCapacity();
        try self.runner.reset(allocator);
        self.pos = 0;
    }

    fn rebuildFromHistory(self: *InteractiveSession, allocator: std.mem.Allocator) !void {
        if (self.last_logits != null) {
            self.last_logits = null;
        }

        try self.runner.resetAndReplayTokens(allocator, self.history_tokens.items);
        self.pos = std.math.cast(i32, self.history_tokens.items.len) orelse return Error.TokenIndexOverflow;
    }

    pub fn feedText(
        self: *InteractiveSession,
        allocator: std.mem.Allocator,
        tok: *tokenizer_mod.Tokenizer,
        text: []const u8,
        prefill_max_tokens_opt: usize,
    ) !void {
        const toks = try tok.encode(allocator, text);
        defer allocator.free(toks);

        var reserve_tokens = toks.len;
        if (self.pos == 0) {
            if (tok.special.bos) |bos| {
                if (toks.len == 0 or toks[0] != bos) {
                    reserve_tokens += 1;
                }
            }
        }
        try self.history_tokens.ensureTotalCapacity(allocator, self.history_tokens.items.len + reserve_tokens);

        // Feed in chunks when possible (reduces TTFT). Fall back to smaller chunks / single-token
        // if batched prefill isn't supported by the current Vulkan pipeline set.
        const max_chunk: usize = @max(@as(usize, 1), prefill_max_tokens_opt);
        var prefill_warned: bool = false;

        if (self.pos == 0) {
            if (tok.special.bos) |bos| {
                if (toks.len == 0 or toks[0] != bos) {
                    if (self.last_logits != null) {
                        self.last_logits = null;
                    }
                    const logits = try self.runner.evalTokenScratch(allocator, bos, self.pos);
                    self.last_logits = logits;
                    try self.history_tokens.append(allocator, bos);
                    self.pos += 1;
                }
            }
        }

        var i_tok: usize = 0;
        while (i_tok < toks.len) {
            const remaining = toks.len - i_tok;
            var chunk_len: usize = @min(max_chunk, remaining);

            while (chunk_len > 1) {
                if (self.last_logits != null) {
                    self.last_logits = null;
                }

                const logits = self.runner.evalBatchScratch(allocator, toks[i_tok .. i_tok + chunk_len], self.pos) catch |err| {
                    if (isFatalPrefillBackendError(err)) {
                        std.log.err("vk prefill stopped after a fatal backend error (n_tokens={}): {}", .{ chunk_len, err });
                        return err;
                    }
                    if (!prefill_warned) {
                        prefill_warned = true;
                        std.log.warn(
                            "vk prefill: batched prefill failed (n_tokens={}): {}; falling back to smaller chunks / single-token",
                            .{ chunk_len, err },
                        );
                    }

                    try self.rebuildFromHistory(allocator);
                    chunk_len = @max(@as(usize, 1), chunk_len / 2);
                    continue;
                };

                self.last_logits = logits;
                try self.history_tokens.appendSlice(allocator, toks[i_tok .. i_tok + chunk_len]);
                self.pos += @intCast(chunk_len);
                i_tok += chunk_len;
                break;
            }

            if (chunk_len == 1) {
                if (self.last_logits != null) {
                    self.last_logits = null;
                }
                const logits = try self.runner.evalTokenScratch(allocator, toks[i_tok], self.pos);
                self.last_logits = logits;
                try self.history_tokens.append(allocator, toks[i_tok]);
                self.pos += 1;
                i_tok += 1;
            }
        }
    }

    pub fn generate(
        self: *InteractiveSession,
        allocator: std.mem.Allocator,
        tok: *tokenizer_mod.Tokenizer,
        opts: CliOptions,
        rng: std.Random,
    ) !void {
        const stdout = std.Io.File.stdout();
        var cur_logits = self.last_logits orelse return;
        self.last_logits = null;
        try self.history_tokens.ensureTotalCapacity(allocator, self.history_tokens.items.len + @as(usize, @intCast(opts.n_predict)));

        var step: u32 = 0;
        while (step < opts.n_predict) : (step += 1) {
            if (env_compat.getenv("ZILLAMA_DUMP_TOP_TOKENS") != null and step == 0) {
                dumpTopTokens(allocator, tok, cur_logits, 10) catch |err| {
                    std.log.warn("dumpTopTokens failed: {}", .{err});
                };
            }

            const next = try sampleFromLogits(&self.runner.runtime_scratch, allocator, cur_logits, opts, rng);

            if (tok.isStopToken(next)) {
                return;
            }

            const chunk = try decodeTokensScratch(&self.runner.runtime_scratch, tok, allocator, &[_]tokenizer_mod.TokenId{next});
            try stdout.writeStreamingAll(io_compat.get(), chunk);

            if (!tok.hasStopTokens() and opts.interactive) {
                if (std.mem.indexOfScalar(u8, chunk, '\n') != null) break;
            }

            cur_logits = try self.runner.evalTokenScratch(allocator, next, self.pos);
            try self.history_tokens.append(allocator, next);
            self.pos += 1;
        }

        self.last_logits = cur_logits;

        try stdout.writeStreamingAll(io_compat.get(), "\n");
    }
};

fn dumpTopTokens(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    logits: []const f32,
    comptime top_n: usize,
) !void {
    if (logits.len == 0) return;

    var nan_count: usize = 0;
    var min_v: f32 = logits[0];
    var max_v: f32 = logits[0];
    for (logits) |v| {
        if (std.math.isNan(v)) nan_count += 1;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }

    var ids: [top_n]usize = undefined;
    var vals: [top_n]f32 = undefined;
    for (0..top_n) |i| {
        ids[i] = 0;
        vals[i] = -std.math.inf(f32);
    }

    for (logits, 0..) |v, i| {
        // Insert into descending top-N.
        var j: usize = 0;
        while (j < top_n) : (j += 1) {
            if (v > vals[j]) {
                var k: usize = top_n - 1;
                while (k > j) : (k -= 1) {
                    vals[k] = vals[k - 1];
                    ids[k] = ids[k - 1];
                }
                vals[j] = v;
                ids[j] = i;
                break;
            }
        }
    }

    std.debug.print("\n[debug] logits: len={} min={d} max={d} nan={}\n", .{ logits.len, min_v, max_v, nan_count });

    // Show special tokens for DeepSeek R1 model
    const special_tokens = [_]usize{ 151648, 151649 }; // <think>, </think>
    for (special_tokens) |st| {
        if (st < logits.len) {
            std.debug.print("[debug] special token {}: logit={d}\n", .{ st, logits[st] });
        }
    }

    std.debug.print("[debug] top-{} tokens:\n", .{top_n});
    for (0..top_n) |i| {
        const tid: tokenizer_mod.TokenId = @intCast(ids[i]);
        const piece = tok.decode(allocator, &[_]tokenizer_mod.TokenId{tid}) catch |err| {
            std.debug.print("  #{d}: id={} logit={d} <decode err={}>\n", .{ i, tid, vals[i], err });
            continue;
        };
        defer allocator.free(piece);

        // Avoid printing huge pieces.
        const preview = if (piece.len > 64) piece[0..64] else piece;
        std.debug.print("  #{d}: id={} logit={d} piece='{s}'\n", .{ i, tid, vals[i], preview });
    }
    std.debug.print("\n", .{});
}

fn debugDumpTextPreview(label: []const u8, text: []const u8) void {
    var buf: [256]u8 = undefined;
    const preview = debugEscapePreview(&buf, text, 180);
    std.debug.print("[zillama] {s}: len={} preview='{s}'\n", .{ label, text.len, preview });
}

fn debugDumpSingleToken(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    label: []const u8,
    id: tokenizer_mod.TokenId,
) void {
    const piece = tok.decode(allocator, &[_]tokenizer_mod.TokenId{id}) catch |err| {
        std.debug.print("[zillama] {s}: id={d} <decode err={}>\n", .{ label, id, err });
        return;
    };
    defer allocator.free(piece);

    var buf: [192]u8 = undefined;
    const preview = debugEscapePreview(&buf, piece, 120);
    std.debug.print("[zillama] {s}: id={d} piece='{s}'\n", .{ label, id, preview });
}

fn debugDumpTokenPieces(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    label: []const u8,
    tokens: []const tokenizer_mod.TokenId,
) void {
    const max_tokens: usize = 32;
    const n = @min(tokens.len, max_tokens);

    std.debug.print("[zillama] {s}: count={}\n", .{ label, tokens.len });
    for (0..n) |i| {
        const id = tokens[i];
        const piece = tok.decode(allocator, &[_]tokenizer_mod.TokenId{id}) catch |err| {
            std.debug.print("  [{d}] id={d} <decode err={}>\n", .{ i, id, err });
            continue;
        };
        defer allocator.free(piece);

        var buf: [192]u8 = undefined;
        const preview = debugEscapePreview(&buf, piece, 120);
        std.debug.print("  [{d}] id={d} piece='{s}'\n", .{ i, id, preview });
    }

    if (tokens.len > max_tokens) {
        std.debug.print("  ... (truncated, showing first {})\n", .{max_tokens});
    }
}

const Q4KBlock = extern struct {
    // Ported layout from vendor/llama.cpp/ggml/src/ggml-common.h: `block_q4_K`
    // Used only for lightweight CPU diagnostics.
    d: f16,
    dmin: f16,
    scales: [12]u8,
    qs: [128]u8,
};

fn q4kDequantPrefix4(block: *const Q4KBlock) [4]f32 {
    // Mirrors the Vulkan shader dequant logic for Q4_K for the first 32 values
    // (is=0). See:
    // src/ggml/backends/vulkan/pipeline/shaders/src/dequant_funcs_cm2.glsl: `dequantFuncQ4_K`
    const d_base: f32 = @as(f32, @floatCast(block.d));
    const dmin_base: f32 = @as(f32, @floatCast(block.dmin));

    const scale0: u32 = std.mem.readInt(u32, block.scales[0..4], .little);
    const scale4: u32 = std.mem.readInt(u32, block.scales[4..8], .little);

    const sc: u32 = scale0 & 0x3F; // is=0
    const mbyte: u32 = scale4 & 0x3F;

    const d: f32 = d_base * @as(f32, @floatFromInt(sc));
    const m: f32 = dmin_base * @as(f32, @floatFromInt(mbyte));

    var out: [4]f32 = undefined;
    inline for (0..4) |idx_usize| {
        const idx: u32 = @intCast(idx_usize);
        const qbyte_idx: u32 = ((idx & 0xC0) >> 2) + ((idx & 0x1E) >> 1);
        const qbyte: u32 = block.qs[@intCast(qbyte_idx)];
        const shift: u32 = 8 * (idx & 1); // b=0 for idx<32
        const q: u32 = (qbyte >> shift) & 0xF;
        out[idx_usize] = d * @as(f32, @floatFromInt(q)) - m;
    }
    return out;
}

fn debugDumpTokEmbQ4KPrefix(loaded: *model_loader_gguf.LoadedGgufModel, token_id: tokenizer_mod.TokenId, label: []const u8) void {
    const t = loaded.model.tok_embd orelse return;
    if (t.type_ != .Q4_K) return;
    if (token_id < 0) return;

    const n_embd: usize = @intCast(t.dims[0]);
    const n_vocab: usize = @intCast(t.dims[1]);
    const tid: usize = @intCast(token_id);
    if (tid >= n_vocab) return;
    if (n_embd < 4) return;

    const data_ptr = t.data orelse return;
    const row_bytes: usize = @intCast(t.strides[1]);
    const row_off: usize = tid * row_bytes;
    const base = @as([*]const u8, @ptrCast(data_ptr));
    const blk_bytes = base[row_off .. row_off + @sizeOf(Q4KBlock)];
    const blk: Q4KBlock = std.mem.bytesToValue(Q4KBlock, blk_bytes);
    const prefix = q4kDequantPrefix4(&blk);

    const scale0: u32 = std.mem.readInt(u32, blk.scales[0..4], .little);
    const scale4: u32 = std.mem.readInt(u32, blk.scales[4..8], .little);
    const sc0: u32 = scale0 & 0x3F;
    const m0: u32 = scale4 & 0x3F;

    std.debug.print(
        "[zillama] tok_embd(Q4_K) {s}: token_id={d} row_bytes={} d={d:.6} dmin={d:.6} sc0={} m0={} prefix4=[{d:.6},{d:.6},{d:.6},{d:.6}]\n",
        .{
            label,
            token_id,
            row_bytes,
            @as(f32, @floatCast(blk.d)),
            @as(f32, @floatCast(blk.dmin)),
            sc0,
            m0,
            prefix[0],
            prefix[1],
            prefix[2],
            prefix[3],
        },
    );
}

fn debugEscapePreview(buf: []u8, text: []const u8, max_in: usize) []const u8 {
    var out_i: usize = 0;
    const n_in = @min(text.len, max_in);
    var i: usize = 0;
    while (i < n_in and out_i + 1 < buf.len) : (i += 1) {
        const b: u8 = text[i];
        switch (b) {
            '\\' => {
                if (out_i + 2 >= buf.len) break;
                buf[out_i] = '\\';
                buf[out_i + 1] = '\\';
                out_i += 2;
            },
            '\n' => {
                if (out_i + 2 >= buf.len) break;
                buf[out_i] = '\\';
                buf[out_i + 1] = 'n';
                out_i += 2;
            },
            '\r' => {
                if (out_i + 2 >= buf.len) break;
                buf[out_i] = '\\';
                buf[out_i + 1] = 'r';
                out_i += 2;
            },
            '\t' => {
                if (out_i + 2 >= buf.len) break;
                buf[out_i] = '\\';
                buf[out_i + 1] = 't';
                out_i += 2;
            },
            else => {
                if (b >= 0x20 and b < 0x7f) {
                    buf[out_i] = b;
                    out_i += 1;
                } else {
                    if (out_i + 4 >= buf.len) break;
                    buf[out_i] = '\\';
                    buf[out_i + 1] = 'x';
                    const hex = "0123456789abcdef";
                    buf[out_i + 2] = hex[b >> 4];
                    buf[out_i + 3] = hex[b & 0x0f];
                    out_i += 4;
                }
            },
        }
    }

    if (text.len > n_in and out_i + 3 < buf.len) {
        buf[out_i] = '.';
        buf[out_i + 1] = '.';
        buf[out_i + 2] = '.';
        out_i += 3;
    }

    return buf[0..out_i];
}

const ModelRunner = struct {
    initialized: bool = false,
    loaded: *model_loader_gguf.LoadedGgufModel,
    hparams: llama.llama_hparams,
    cparams: *llama.llama_cparams,

    ggml_ctx: *ggml.ggml_context,
    cgraph: ggml.ggml_cgraph,
    res: llama.llm_graph_result,

    prefill_variants: std.AutoHashMap(usize, *PrefillVariant),

    kv_cache: kv_cache_mod.KvCache,

    // Optional recurrent (RS) cache for hybrid/recurrent models.
    rs_cache: ?recurrent_cache_mod.RecurrentCache = null,

    // Tagged memory context passed to graph builders.
    mem_ctx: llama.llama_memory_context_i_struct = .{},

    // Runtime input scalars (host memory that input tensors point to).
    token_i32: i32 = 0,
    pos_i32: i32 = 0,
    pos_mrope: [4]i32 = .{ 0, 0, 0, 0 },

    // One-time timing markers (for TTFT / first decode observability).
    logged_first_decode_compute: bool = false,
    logged_first_decode_readback: bool = false,

    // Optional RS copy input buffer (I32 [n_rs]) for recurrent/hybrid models.
    rs_copy_buf: ?[]i32 = null,
    // Host-side token history is used by Qwen4 PLE to reproduce EOS-reset n-gram hashes.
    token_history: std.ArrayList(tokenizer_mod.TokenId) = .empty,
    ple_rows_buf: ?[]i32 = null,
    ple_embd_buf: ?[]f32 = null,
    qsa_pool_idxs_buf: ?[]i32 = null,
    qsa_pool_mask_buf: ?[]f32 = null,
    qsa_tail_idxs_buf: ?[]i32 = null,
    qsa_pool_pos_buf: ?[]i32 = null,

    runtime_scratch: RuntimeScratch = .{},

    // Cached backend handles.
    buf_ctx: *buffer_context.BufferContext,
    vk_backend: *backend_mod.VkBackendContext,

    // Minimal adapters and placeholder pointers required by graph params.
    dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined,
    dummy_backend_storage: ggml.ggml_backend_struct = undefined,
    dummy_cross_storage: llama.llama_cross_struct = undefined,
    dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined,

    cvec: llama.llama_adapter_cvec = undefined,
    loras: llama.llama_adapter_loras = undefined,

    pub fn init(
        allocator: std.mem.Allocator,
        loaded: *model_loader_gguf.LoadedGgufModel,
        hparams: llama.llama_hparams,
        cparams: *llama.llama_cparams,
    ) !ModelRunner {
        // Single-token graph context.
        const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
        var ggml_ctx_owned = true;
        errdefer if (ggml_ctx_owned) ggml.ggml_free(ggml_ctx);

        var cgraph = try ggml.ggml_cgraph.init(allocator, 32768);
        var cgraph_owned = true;
        errdefer if (cgraph_owned) cgraph.deinit(allocator);

        // Ensure backend is initialized (registry + buffer contexts are set up in `run`).
        const buf_ctx = buffer_context.getGlobalContext() orelse return Error.VulkanUnavailable;
        const vk_backend = backend_mod.backendVkInit(allocator, 0) catch |err| {
            std.log.warn("Vulkan backendVkInit(0) failed: {}", .{err});
            return Error.VulkanUnavailable;
        };

        // Minimal adapters.
        var alloc_copy = allocator;
        const cvec = llama.llama_adapter_cvec_init(&alloc_copy, 0, 0);
        const loras = llama.llama_adapter_loras.init(allocator);

        var self = ModelRunner{
            .initialized = true,
            .loaded = loaded,
            .hparams = hparams,
            .cparams = cparams,
            .ggml_ctx = ggml_ctx,
            .cgraph = cgraph,
            .res = undefined,
            .kv_cache = undefined,
            .buf_ctx = buf_ctx,
            .vk_backend = vk_backend,
            .cvec = cvec,
            .loras = loras,
            .prefill_variants = std.AutoHashMap(usize, *PrefillVariant).init(allocator),
        };

        // Ownership transferred to `self`; use a single cleanup block for all later failures.
        ggml_ctx_owned = false;
        cgraph_owned = false;

        var graph_built = false;
        var kv_cache_ready = false;
        var rs_cache_ready = false;
        errdefer {
            // Resolve pending GPU work before graph buffers are released. If a
            // drain still fails, backendVkFree marks the device pending so
            // freeGraphBuffers defers those Vulkan allocations for shutdown.
            backend_mod.backendVkFree(allocator, self.vk_backend);
            if (self.rs_copy_buf) |buf| allocator.free(buf);
            if (self.ple_rows_buf) |buf| allocator.free(buf);
            if (self.ple_embd_buf) |buf| allocator.free(buf);
            if (self.qsa_pool_idxs_buf) |buf| allocator.free(buf);
            if (self.qsa_pool_mask_buf) |buf| allocator.free(buf);
            if (self.qsa_tail_idxs_buf) |buf| allocator.free(buf);
            if (self.qsa_pool_pos_buf) |buf| allocator.free(buf);
            self.token_history.deinit(allocator);
            if (rs_cache_ready) self.rs_cache.?.deinit(allocator);
            if (kv_cache_ready) self.kv_cache.deinit(allocator);
            if (graph_built) freeGraphBuffers(allocator, self.buf_ctx, &self.cgraph);
            self.runtime_scratch.deinit(allocator);

            self.loras.deinit();
            llama.llama_adapter_cvec_deinit(&self.cvec);
            self.prefill_variants.deinit();
            self.cgraph.deinit(allocator);
            ggml.ggml_free(self.ggml_ctx);
        }

        self.res = llama.llm_graph_result{
            .t_tokens = null,
            .t_pos = null,
            .t_rs_copy = null,
            .t_logits = null,
            .t_embd = null,
            .t_embd_pooled = null,
            .t_attn_scale = null,
            .gf = &self.cgraph,
            .ctx = self.ggml_ctx,
            .inputs = null,
            .max_nodes = 32768,
        };

        // Create KV cache tensors inside the same GGML context.
        const head_dim: i64 = @intCast(hparams.n_embd_head_k);
        const n_layer: usize = if (loaded.model.arch == .LLM_ARCH_QWEN4EXP)
            @intCast(hparams.qwen4exp.n_layer_all)
        else
            @intCast(hparams.n_layer);
        const n_head_kv: i64 = @intCast(hparams.n_head_kv_arr[0]);
        const n_ctx: i64 = @intCast(cparams.n_ctx);

        // Inform Vulkan autosplit of the expected KV cache footprint so it can keep
        // enough device-local headroom when placing weights across GPUs.
        //
        // KV layout here is per-layer K + per-layer V, both F16:
        // - K: [head_dim * n_head_kv, n_ctx, 1]
        // - V: [head_dim * n_head_kv, n_ctx, 1]
        const n_embd_kv_u64: u64 = @as(u64, @intCast(head_dim * n_head_kv));
        const n_ctx_u64: u64 = @as(u64, @intCast(n_ctx));
        const kv_one_bytes: u64 = n_embd_kv_u64 * n_ctx_u64 * 2; // F16
        buffer_context.setExpectedKvBytesPerLayer(kv_one_bytes * 2);

        self.kv_cache = try kv_cache_mod.KvCache.init(allocator, self.ggml_ctx, n_layer, n_ctx, head_dim, n_head_kv);
        kv_cache_ready = true;

        // Required by graph param structs.
        self.cparams.cb_eval_user_data = &self.dummy_cb_user_data;

        // Initialize optional recurrent cache for hybrid/recurrent architectures.
        if (loaded.model.arch == .LLM_ARCH_QWEN3NEXT or loaded.model.arch == .LLM_ARCH_QWEN4EXP) {
            // The CLI evaluates one sequence, so recurrent state has one row and
            // remains in that row across token positions. QSA raw keys use their
            // own context-sized cache, indexed by absolute token position.
            const rs_size: u32 = 1;
            const index_size: u32 = if (loaded.model.arch == .LLM_ARCH_QWEN4EXP)
                @intCast(cparams.n_ctx)
            else
                rs_size;
            self.rs_cache = try recurrent_cache_mod.RecurrentCache.initWithIndexSize(
                allocator,
                self.ggml_ctx,
                &hparams,
                n_layer,
                rs_size,
                index_size,
            );
            rs_cache_ready = true;
            self.mem_ctx = .{ .kind = .hybrid, .kv = @ptrCast(&self.kv_cache), .rs = @ptrCast(&self.rs_cache.?) };
        } else {
            self.mem_ctx = .{ .kind = .kv_cache, .kv = @ptrCast(&self.kv_cache), .rs = null };
        }

        // Build ubatch with n_tokens=1 and stable pointers.
        var ubatch = std.mem.zeroes(llama.llama_ubatch);
        ubatch.n_tokens = 1;
        ubatch.n_seq_tokens = 1;
        ubatch.n_seqs = 1;
        ubatch.token = @ptrCast(&self.token_i32);
        ubatch.pos = @ptrCast(&self.pos_i32);

        const dummy_sched: ggml.ggml_backend_sched_t = &self.dummy_sched_storage;
        const dummy_backend: ggml.ggml_backend_t = &self.dummy_backend_storage;
        const dummy_cross: llama.llama_cross = &self.dummy_cross_storage;

        const mctx_ptr: llama.llama_memory_context_i = &self.mem_ctx;

        const params = llama.llm_graph_params{
            .arch = loaded.model.arch,
            .hparams = hparams,
            .cparams = self.cparams.*,
            .ubatch = ubatch,
            .gtype = .LLM_GRAPH_TYPE_DEFAULT,
            .sched = dummy_sched,
            .backend_cpu = dummy_backend,
            .cvec = &self.cvec,
            .loras = &self.loras,
            .mctx = mctx_ptr,
            .cross = dummy_cross,
            .n_outputs = 0,
            .cb = null,
            .res = &self.res,
        };

        try llama.llama_model_build_graph(loaded.getModelPtr(), params);
        graph_built = true;

        // NOTE: Do NOT bind t_tokens.data/t_pos.data here!
        // The ModelRunner is returned by value, so &self.token_i32 would become stale.
        // The caller must call bindInputPointers() after init() returns.

        // Bind optional recurrent state-copy indices (these use heap-allocated buffers).
        if (self.res.t_rs_copy) |t| {
            const n: usize = @intCast(t.*.dims[0]);
            const buf = try allocator.alloc(i32, n);
            @memset(buf, 0);
            self.rs_copy_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        if (self.res.t_ple_embd) |t| {
            const n: usize = @intCast(t.*.nbytes() / t.*.type_.type_size());
            const buf = try allocator.alloc(f32, n);
            @memset(buf, 0);
            self.ple_embd_buf = buf;
            t.data = @ptrCast(buf.ptr);
            const n_rows: usize = @intCast(hparams.qwen4exp.ple_n_heads);
            const rows = try allocator.alloc(i32, n_rows);
            @memset(rows, 0);
            self.ple_rows_buf = rows;
        }
        if (self.res.t_qsa_pool_idxs) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            self.qsa_pool_idxs_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        if (self.res.t_qsa_pool_mask) |t| {
            const buf = try allocator.alloc(f32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            self.qsa_pool_mask_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        if (self.res.t_qsa_tail_idxs) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            self.qsa_tail_idxs_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        if (self.res.t_qsa_pool_pos) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            self.qsa_pool_pos_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }

        // Allocate buffers for graph tensors (weights + KV cache + intermediates).
        try allocateGraphBuffers(allocator, self.buf_ctx, &self.cgraph);

        if (envBoolValue("ZILLAMA_VK_TRACE_OPS", false)) {
            const stats = self.buf_ctx.getStats();
            std.debug.print("[vk] buffers allocated: {} ({} bytes)\n", .{ stats.buffer_count, stats.total_allocated });
        }

        return self;
    }

    /// Bind input tensor data pointers to the ModelRunner's internal scalars.
    /// This MUST be called after init() returns, because init() returns by value
    /// and the addresses of token_i32/pos_i32 change when the struct is moved.
    pub fn bindInputPointers(self: *ModelRunner) void {
        if (self.res.t_tokens) |t| {
            t.data = @ptrCast(&self.token_i32);
        }
        if (self.res.t_pos) |t| {
            t.data = @ptrCast(&self.pos_i32);
        }
        if (self.res.t_rope_pos) |t| {
            t.data = @ptrCast(&self.pos_mrope[0]);
        }
    }

    pub fn deinit(self: *ModelRunner, allocator: std.mem.Allocator) void {
        // `reset` tears down the previous runner before rebuilding it. If init
        // fails, the caller's deferred deinit still runs on this value; leave a
        // stable inactive state instead of reading undefined HashMap fields.
        if (!self.initialized) return;

        // Drain before graph/variant buffers are released. If the drain fails,
        // backendVkFree marks device work pending and those buffer frees are
        // retained until Vulkan shutdown can retry synchronization.
        backend_mod.backendVkFree(allocator, self.vk_backend);

        var it = self.prefill_variants.valueIterator();
        while (it.next()) |variant_ptr| {
            const variant = variant_ptr.*;
            allocator.free(variant.token_buf);
            allocator.free(variant.pos_buf);
            if (variant.rope_pos_buf) |buf| allocator.free(buf);
            if (variant.ple_rows_buf) |buf| allocator.free(buf);
            if (variant.ple_embd_buf) |buf| allocator.free(buf);
            if (variant.qsa_pool_idxs_buf) |buf| allocator.free(buf);
            if (variant.qsa_pool_mask_buf) |buf| allocator.free(buf);
            if (variant.qsa_tail_idxs_buf) |buf| allocator.free(buf);
            if (variant.qsa_pool_pos_buf) |buf| allocator.free(buf);
            if (variant.rs_copy_buf) |buf| allocator.free(buf);

            // Free any Vulkan buffers introduced by this graph variant.
            freeGraphBuffers(allocator, self.buf_ctx, &variant.cgraph);

            variant.cgraph.deinit(allocator);
            allocator.destroy(variant);
        }
        self.prefill_variants.deinit();

        if (self.rs_copy_buf) |buf| allocator.free(buf);
        if (self.ple_rows_buf) |buf| allocator.free(buf);
        if (self.ple_embd_buf) |buf| allocator.free(buf);
        if (self.qsa_pool_idxs_buf) |buf| allocator.free(buf);
        if (self.qsa_pool_mask_buf) |buf| allocator.free(buf);
        if (self.qsa_tail_idxs_buf) |buf| allocator.free(buf);
        if (self.qsa_pool_pos_buf) |buf| allocator.free(buf);
        self.token_history.deinit(allocator);

        // Free Vulkan buffers associated with the main graph (weights, KV cache, intermediates).
        // These are stored in the global BufferContext; without this, GPA leak reporting becomes
        // unusable when debugging Vulkan DeviceLost.
        if (envBoolValue("ZILLAMA_VK_TRACE_OPS", false)) {
            const stats_before = self.buf_ctx.getStats();
            std.debug.print("[vk] buffers before freeGraphBuffers: {} ({} bytes)\n", .{ stats_before.buffer_count, stats_before.total_allocated });
        }
        freeGraphBuffers(allocator, self.buf_ctx, &self.cgraph);
        if (envBoolValue("ZILLAMA_VK_TRACE_OPS", false)) {
            const stats_after = self.buf_ctx.getStats();
            std.debug.print("[vk] buffers after freeGraphBuffers: {} ({} bytes)\n", .{ stats_after.buffer_count, stats_after.total_allocated });
        }

        self.runtime_scratch.deinit(allocator);
        self.loras.deinit();
        llama.llama_adapter_cvec_deinit(&self.cvec);
        if (self.rs_cache) |*rs| rs.deinit(allocator);
        self.kv_cache.deinit(allocator);
        self.cgraph.deinit(allocator);
        ggml.ggml_free(self.ggml_ctx);
        self.initialized = false;
    }

    pub fn reset(self: *ModelRunner, allocator: std.mem.Allocator) !void {
        const loaded = self.loaded;
        const hparams = self.hparams;
        const cparams = self.cparams;

        self.deinit(allocator);
        self.* = try ModelRunner.init(allocator, loaded, hparams, cparams);
        self.bindInputPointers();
    }

    pub fn resetAndReplayTokens(
        self: *ModelRunner,
        allocator: std.mem.Allocator,
        tokens: []const tokenizer_mod.TokenId,
    ) !void {
        try self.reset(allocator);
        if (tokens.len == 0) return;

        var replay_pos: i32 = 0;

        for (tokens) |token| {
            _ = try self.evalTokenScratch(allocator, token, replay_pos);
            replay_pos += 1;
        }
    }

    fn patchRuntimeOpParams(cgraph: *ggml.ggml_cgraph, n_past: i32, n_ctx: i32) void {
        const n_nodes: usize = @intCast(cgraph.graph.n_nodes);
        for (cgraph.graph.nodes[0..n_nodes]) |t| {
            switch (t.*.op) {
                .DIAG_MASK_INF, .DIAG_MASK_ZERO => {
                    t.*.op_params[0] = @intCast(n_past);
                },
                .ROPE => {
                    // ggml_rope_ext packs op_params[0]=n_past and op_params[3]=n_ctx and leaves
                    // them as 0 at graph-build time. Normally the scheduler fills these.
                    // Since the CLI drives the backend directly, patch them here.
                    t.*.op_params[0] = @intCast(n_past);
                    t.*.op_params[3] = @intCast(n_ctx);
                },
                else => {},
            }
        }
    }

    fn getOrBuildPrefillVariant(self: *ModelRunner, allocator: std.mem.Allocator, n_tokens: usize) !*PrefillVariant {
        if (self.prefill_variants.get(n_tokens)) |v| return v;

        // Validate KV cache before building new graph variant (failed executions can corrupt it)
        if (self.kv_cache.head_dim <= 0 or self.kv_cache.head_dim > 1024 or
            self.kv_cache.n_head_kv <= 0 or self.kv_cache.n_head_kv > 256)
        {
            std.log.err("Cannot build prefill variant: KV cache is corrupted (head_dim={}, n_head_kv={})", .{ self.kv_cache.head_dim, self.kv_cache.n_head_kv });
            return error.CorruptedKvCache;
        }

        const variant = try allocator.create(PrefillVariant);
        errdefer allocator.destroy(variant);

        // Reserve ArrayList capacity BEFORE building this variant to prevent reallocation
        // from invalidating existing tensor pointers (especially KV cache).
        // Each prefill variant adds ~1000-1500 objects depending on model/batch size.
        const current_count = self.ggml_ctx.objects.items.len;
        const new_capacity = current_count + 2000; // Safety margin
        try ggml.ggml_reserve_objects_capacity(self.ggml_ctx, new_capacity);

        var cgraph = try ggml.ggml_cgraph.init(allocator, 32768);
        errdefer cgraph.deinit(allocator);
        var graph_built = false;
        errdefer if (graph_built) freeGraphBuffers(allocator, self.buf_ctx, &cgraph);

        const token_buf = try allocator.alloc(i32, n_tokens);
        errdefer allocator.free(token_buf);

        const pos_buf = try allocator.alloc(i32, n_tokens);
        errdefer allocator.free(pos_buf);

        var res = llama.llm_graph_result{
            .t_tokens = null,
            .t_pos = null,
            .t_rs_copy = null,
            .t_logits = null,
            .t_embd = null,
            .t_embd_pooled = null,
            .t_attn_scale = null,
            .gf = &cgraph,
            .ctx = self.ggml_ctx,
            .inputs = null,
            .max_nodes = 32768,
        };

        var ubatch = std.mem.zeroes(llama.llama_ubatch);
        ubatch.n_tokens = @intCast(n_tokens);
        ubatch.n_seq_tokens = @intCast(n_tokens);
        ubatch.n_seqs = 1;
        ubatch.token = @ptrCast(token_buf.ptr);
        ubatch.pos = @ptrCast(pos_buf.ptr);

        const dummy_sched: ggml.ggml_backend_sched_t = &self.dummy_sched_storage;
        const dummy_backend: ggml.ggml_backend_t = &self.dummy_backend_storage;
        const dummy_cross: llama.llama_cross = &self.dummy_cross_storage;
        const mctx_ptr: llama.llama_memory_context_i = &self.mem_ctx;

        const params = llama.llm_graph_params{
            .arch = self.loaded.model.arch,
            .hparams = self.hparams,
            .cparams = self.cparams.*,
            .ubatch = ubatch,
            .gtype = .LLM_GRAPH_TYPE_DEFAULT,
            .sched = dummy_sched,
            .backend_cpu = dummy_backend,
            .cvec = &self.cvec,
            .loras = &self.loras,
            .mctx = mctx_ptr,
            .cross = dummy_cross,
            .n_outputs = 0,
            .cb = null,
            .res = &res,
        };

        try llama.llama_model_build_graph(self.loaded.getModelPtr(), params);
        graph_built = true;

        // Bind input tensors to our host-side buffers.
        if (res.t_tokens) |t| t.data = @ptrCast(token_buf.ptr);
        if (res.t_pos) |t| t.data = @ptrCast(pos_buf.ptr);
        var rope_pos_buf: ?[]i32 = null;
        errdefer if (rope_pos_buf) |buf| allocator.free(buf);
        if (res.t_rope_pos) |t| {
            const buf = try allocator.alloc(i32, n_tokens * 4);
            @memset(buf, 0);
            rope_pos_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }

        var ple_rows_buf: ?[]i32 = null;
        errdefer if (ple_rows_buf) |buf| allocator.free(buf);
        var ple_embd_buf: ?[]f32 = null;
        errdefer if (ple_embd_buf) |buf| allocator.free(buf);
        if (res.t_ple_embd) |t| {
            const embd_count: usize = @intCast(t.*.nbytes() / t.*.type_.type_size());
            const embd = try allocator.alloc(f32, embd_count);
            @memset(embd, 0);
            ple_embd_buf = embd;
            t.data = @ptrCast(embd.ptr);

            const row_count = std.math.mul(usize, n_tokens, @intCast(self.hparams.qwen4exp.ple_n_heads)) catch |err| {
                std.log.warn("PLE row buffer size overflow (n_tokens={}, ple_n_heads={}): {}", .{ n_tokens, self.hparams.qwen4exp.ple_n_heads, err });
                return Error.InvalidMetadata;
            };
            const rows = try allocator.alloc(i32, row_count);
            @memset(rows, 0);
            ple_rows_buf = rows;
        }

        var qsa_pool_idxs_buf: ?[]i32 = null;
        errdefer if (qsa_pool_idxs_buf) |buf| allocator.free(buf);
        if (res.t_qsa_pool_idxs) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            qsa_pool_idxs_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        var qsa_pool_mask_buf: ?[]f32 = null;
        errdefer if (qsa_pool_mask_buf) |buf| allocator.free(buf);
        if (res.t_qsa_pool_mask) |t| {
            const buf = try allocator.alloc(f32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            qsa_pool_mask_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        var qsa_tail_idxs_buf: ?[]i32 = null;
        errdefer if (qsa_tail_idxs_buf) |buf| allocator.free(buf);
        if (res.t_qsa_tail_idxs) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            qsa_tail_idxs_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }
        var qsa_pool_pos_buf: ?[]i32 = null;
        errdefer if (qsa_pool_pos_buf) |buf| allocator.free(buf);
        if (res.t_qsa_pool_pos) |t| {
            const buf = try allocator.alloc(i32, @intCast(t.*.nbytes() / t.*.type_.type_size()));
            qsa_pool_pos_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }

        var rs_copy_buf: ?[]i32 = null;
        errdefer if (rs_copy_buf) |buf| allocator.free(buf);
        if (res.t_rs_copy) |t| {
            const n: usize = @intCast(t.*.dims[0]);
            const buf = try allocator.alloc(i32, n);
            @memset(buf, 0);
            rs_copy_buf = buf;
            t.data = @ptrCast(buf.ptr);
        }

        // Allocate buffers for any new tensors referenced by this graph variant.
        const log_times = env_compat.getenv("ZILLAMA_VK_LOG_LOAD_TIMES") != null;
        var timer = if (log_times) startTimerOptional("prefill_variant_buffers") else null;
        try allocateGraphBuffers(allocator, self.buf_ctx, &cgraph);
        if (timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            std.log.info("vk load: prefill variant buffers n_tokens={} time_ms={d:.2}", .{ n_tokens, ms });
        }

        variant.* = .{
            .n_tokens = n_tokens,
            .cgraph = cgraph,
            .res = res,
            .token_buf = token_buf,
            .pos_buf = pos_buf,
            .rope_pos_buf = rope_pos_buf,
            .ple_rows_buf = ple_rows_buf,
            .ple_embd_buf = ple_embd_buf,
            .qsa_pool_idxs_buf = qsa_pool_idxs_buf,
            .qsa_pool_mask_buf = qsa_pool_mask_buf,
            .qsa_tail_idxs_buf = qsa_tail_idxs_buf,
            .qsa_pool_pos_buf = qsa_pool_pos_buf,
            .rs_copy_buf = rs_copy_buf,
        };

        try self.prefill_variants.put(n_tokens, variant);
        return variant;
    }

    fn evalTokenScratch(self: *ModelRunner, allocator: std.mem.Allocator, token: tokenizer_mod.TokenId, pos: i32) ![]const f32 {
        try self.token_history.ensureUnusedCapacity(allocator, 1);
        self.token_i32 = @intCast(token);
        self.pos_i32 = pos;
        self.pos_mrope = .{ pos, pos, pos, 0 };

        if (self.ple_rows_buf) |rows| {
            fillQwen4PleRows(&self.hparams.qwen4exp, self.token_history.items, &[_]tokenizer_mod.TokenId{token}, rows) catch |err| {
                std.log.warn("fillQwen4PleRows failed (pos={}): {}", .{ pos, err });
                return Error.InvalidMetadata;
            };
            fillQwen4PleEmbeddings(
                allocator,
                self.loaded.model.tok_embd_per_layer,
                self.loaded.model.qwen4exp.per_layer_tok_embd_scale,
                @intCast(self.hparams.qwen4exp.ple_head_dim),
                rows,
                self.ple_embd_buf orelse return Error.InvalidMetadata,
            ) catch |err| {
                std.log.warn("fillQwen4PleEmbeddings failed (pos={}): {}", .{ pos, err });
                if (err == error.UnsupportedPleTensorType) return Error.UnsupportedPleTensorType;
                return Error.InvalidMetadata;
            };
        }
        if (self.qsa_pool_idxs_buf) |pool_idxs| {
            fillQwen4QsaInputs(
                &self.hparams.qwen4exp,
                @intCast(self.cparams.n_ctx),
                pos,
                &[_]tokenizer_mod.TokenId{token},
                pool_idxs,
                self.qsa_pool_mask_buf orelse return Error.InvalidMetadata,
                self.qsa_tail_idxs_buf orelse return Error.InvalidMetadata,
                self.qsa_pool_pos_buf orelse return Error.InvalidMetadata,
            ) catch |err| {
                std.log.warn("fillQwen4QsaInputs failed (pos={}): {}", .{ pos, err });
                return Error.InvalidMetadata;
            };
        }

        // Debug trace for token upload
        if (env_compat.getenv("ZILLAMA_TRACE_TOKEN") != null) {
            std.debug.print("[TOKEN] evalToken: token={} pos={} token_i32={}\n", .{ token, pos, self.token_i32 });
        }

        // Keep hybrid recurrent cache in sync with the current position.
        if (self.rs_cache) |*rs| {
            rs.head = @intCast(@as(u32, @intCast(pos)) % rs.size);
            if (self.rs_copy_buf) |buf| {
                if (buf.len > 0) buf[0] = @intCast(rs.head);
            }
        }

        // Patch runtime-dependent op params (n_past/n_ctx) for ops built with placeholder params.
        patchRuntimeOpParams(&self.cgraph, pos, @intCast(self.cparams.n_ctx_seq));

        // Upload updated inputs (token + pos) each step.
        if (self.res.t_tokens) |t| {
            if (env_compat.getenv("ZILLAMA_TRACE_UPLOADS") != null) {
                std.debug.print("[UPLOAD] t_tokens: dims=[{}, {}, {}, {}] type={}\n", .{ t.dims[0], t.dims[1], t.dims[2], t.dims[3], t.type_ });
            }
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (self.res.t_pos) |t| {
            if (env_compat.getenv("ZILLAMA_TRACE_UPLOADS") != null) {
                std.debug.print("[UPLOAD] t_pos: dims=[{}, {}, {}, {}] type={}\n", .{ t.dims[0], t.dims[1], t.dims[2], t.dims[3], t.type_ });
            }
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (self.res.t_rope_pos) |t| {
            if (env_compat.getenv("ZILLAMA_TRACE_UPLOADS") != null) {
                std.debug.print("[UPLOAD] t_rope_pos: dims=[{}, {}, {}, {}] type={}\n", .{ t.dims[0], t.dims[1], t.dims[2], t.dims[3], t.type_ });
            }
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (self.res.t_ple_embd) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (self.res.t_qsa_pool_idxs) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (self.res.t_qsa_pool_mask) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (self.res.t_qsa_tail_idxs) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (self.res.t_qsa_pool_pos) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (self.res.t_rs_copy) |t| {
            if (env_compat.getenv("ZILLAMA_TRACE_UPLOADS") != null) {
                std.debug.print("[UPLOAD] t_rs_copy: dims=[{}, {}, {}, {}] type={}\n", .{ t.dims[0], t.dims[1], t.dims[2], t.dims[3], t.type_ });
            }
            _ = try self.buf_ctx.allocateAndUpload(t);
        }

        // Save KV cache dimensions before graph execution (failed Vulkan ops corrupt them)
        const saved_head_dim = self.kv_cache.head_dim;
        const saved_n_head_kv = self.kv_cache.n_head_kv;
        const saved_n_layer = self.kv_cache.n_layer;

        const log_times = env_compat.getenv("ZILLAMA_VK_LOG_LOAD_TIMES") != null;
        var timer = if (log_times and !self.logged_first_decode_compute) startTimerOptional("first_decode_compute") else null;

        backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&self.cgraph)) catch |err| {
            // Restore KV cache dimensions after failed execution
            self.kv_cache.head_dim = saved_head_dim;
            self.kv_cache.n_head_kv = saved_n_head_kv;
            self.kv_cache.n_layer = saved_n_layer;
            return err;
        };

        // DEBUG: Verify graph compute succeeded and check GPU buffer contents
        if (env_compat.getenv("ZILLAMA_DEBUG_GPU_COMPUTE") != null) {
            std.debug.print("[GPU_COMPUTE] backendGraphCompute succeeded for pos={}\n", .{pos});

            // Check if logits tensor buffer has non-zero data
            if (self.res.t_logits) |logits_t| {
                const logits_ctx = resolveTensorBufferContext(self.buf_ctx, logits_t) catch |err| blk: {
                    std.debug.print("[GPU_COMPUTE] failed to resolve logits buffer context: {}\n", .{err});
                    break :blk null;
                };
                if (if (logits_ctx) |ctx| ctx.getTensorBuffer(logits_t) else null) |buf| {
                    const offset = logits_ctx.?.getTensorOffset(logits_t) + @as(u64, @intCast(logits_t.view_offs));
                    std.debug.print("[GPU_COMPUTE] logits tensor: buffer={x} offset={} type={s} dims=[{},{},{},{}]\n", .{
                        @backingInt(buf.buffer),
                        offset,
                        @tagName(logits_t.type_),
                        logits_t.dims[0],
                        logits_t.dims[1],
                        logits_t.dims[2],
                        logits_t.dims[3],
                    });

                    // Read first 32 floats from GPU to verify computation produced results
                    var test_data: [32]f32 = undefined;
                    const read_size = @min(32 * @sizeOf(f32), logits_t.nbytes());
                    vulkan_backend.buffer.bufferRead(buf, offset, @ptrCast(std.mem.sliceAsBytes(test_data[0..])[0..read_size].ptr), read_size) catch |read_err| {
                        std.debug.print("[GPU_COMPUTE] Failed to read buffer: {}\n", .{read_err});
                    };

                    std.debug.print("[GPU_COMPUTE] First 32 logits from GPU: ", .{});
                    for (test_data) |v| {
                        std.debug.print("{d:.4} ", .{v});
                    }
                    std.debug.print("\n", .{});

                    // Check if all values are zero
                    var all_zero = true;
                    for (test_data) |v| {
                        if (v != 0.0) {
                            all_zero = false;
                            break;
                        }
                    }
                    if (all_zero) {
                        std.debug.print("[GPU_COMPUTE] WARNING: All sampled logits are ZERO - GPU computation may have failed!\n", .{});
                    } else {
                        std.debug.print("[GPU_COMPUTE] Logits buffer contains non-zero values - GPU computation appears successful\n", .{});
                    }
                } else {
                    std.debug.print("[GPU_COMPUTE] ERROR: No buffer found for logits tensor\n", .{});
                }
            } else {
                std.debug.print("[GPU_COMPUTE] ERROR: No logits tensor in result\n", .{});
            }
        }

        if (timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            std.log.info("vk load: decode graph compute pos={} time_ms={d:.2}", .{ pos, ms });
            self.logged_first_decode_compute = true;
        }

        // DEBUG: Trace multiple node outputs to find where garbage starts
        if (env_compat.getenv("ZILLAMA_TRACE_NODES") != null) {
            const max_trace: usize = 50; // Extended to see first layer attention
            const n_to_trace = @min(@as(usize, @intCast(self.cgraph.graph.n_nodes)), max_trace);
            std.debug.print("[NODES] Tracing first {} of {} nodes:\n", .{ n_to_trace, self.cgraph.graph.n_nodes });
            for (0..n_to_trace) |i| {
                const node = self.cgraph.graph.nodes[i];
                const name_ptr = &node.name;
                const name = std.mem.sliceTo(name_ptr, 0);
                std.debug.print("  [{d}] name='{s}' op={s} type={s} dims=[{},{},{},{}]", .{
                    i,
                    name,
                    @tagName(node.op),
                    @tagName(node.type_),
                    node.dims[0],
                    node.dims[1],
                    node.dims[2],
                    node.dims[3],
                });
                // Read back first 4 floats from the output
                if (node.type_ == .F32 or node.type_ == .F16) {
                    const node_ctx = resolveTensorBufferContext(self.buf_ctx, node) catch |err| blk: {
                        std.debug.print(" [buffer ctx err={}]", .{err});
                        break :blk null;
                    };
                    if (if (node_ctx) |ctx| ctx.getTensorBuffer(node) else null) |buf| {
                        const offset = node_ctx.?.getTensorOffset(node) + @as(u64, @intCast(node.view_offs));
                        // Debug trace for V@softmax output (node 31 in 8B model)
                        if (node.op == .MUL_MAT and node.dims[0] == 128 and node.dims[2] == 40 and i < 40) {
                            std.debug.print(" [V@softmax buf={x} off={} view_offs={}]", .{
                                @backingInt(buf.buffer), offset, node.view_offs,
                            });
                        }
                        var out_data: [16]u8 align(4) = undefined;
                        vulkan_backend.buffer.bufferRead(buf, offset, &out_data, 16) catch |read_err| {
                            std.debug.print(" [read failed: {}]", .{read_err});
                        };
                        if (node.type_ == .F32) {
                            const floats: *const [4]f32 = @ptrCast(&out_data);
                            std.debug.print(" -> [{d:.4}, {d:.4}, {d:.4}, {d:.4}]", .{
                                floats[0], floats[1], floats[2], floats[3],
                            });
                        } else {
                            // F16 - convert first 8 f16s to f32 for display
                            const halfs: *const [8]f16 = @ptrCast(&out_data);
                            std.debug.print(" -> [{d:.4}, {d:.4}, {d:.4}, {d:.4}]f16", .{
                                @as(f32, halfs[0]), @as(f32, halfs[1]),
                                @as(f32, halfs[2]), @as(f32, halfs[3]),
                            });
                        }
                    }
                }
                std.debug.print("\n", .{});
            }
            // Also trace the last few nodes (should include logits)
            const n_nodes: usize = @intCast(self.cgraph.graph.n_nodes);
            if (n_nodes > 10) {
                std.debug.print("[NODES] Last 5 nodes:\n", .{});
                const start = n_nodes - 5;
                for (start..n_nodes) |i| {
                    const node = self.cgraph.graph.nodes[i];
                    const name_ptr = &node.name;
                    const name = std.mem.sliceTo(name_ptr, 0);
                    std.debug.print("  [{d}] name='{s}' op={s} type={s} dims=[{},{},{},{}]", .{
                        i,
                        name,
                        @tagName(node.op),
                        @tagName(node.type_),
                        node.dims[0],
                        node.dims[1],
                        node.dims[2],
                        node.dims[3],
                    });
                    if (node.type_ == .F32) {
                        const node_ctx = resolveTensorBufferContext(self.buf_ctx, node) catch |err| blk: {
                            std.debug.print(" [buffer ctx err={}]", .{err});
                            break :blk null;
                        };
                        if (if (node_ctx) |ctx| ctx.getTensorBuffer(node) else null) |buf| {
                            const offset = node_ctx.?.getTensorOffset(node) + @as(u64, @intCast(node.view_offs));
                            var out_data: [16]u8 align(4) = undefined;
                            vulkan_backend.buffer.bufferRead(buf, offset, &out_data, 16) catch |read_err| {
                                std.debug.print(" [read failed: {}]", .{read_err});
                            };
                            const floats: *const [4]f32 = @ptrCast(&out_data);
                            std.debug.print(" -> [{d:.4}, {d:.4}, {d:.4}, {d:.4}]", .{
                                floats[0], floats[1], floats[2], floats[3],
                            });
                        }
                    }
                    std.debug.print("\n", .{});
                }
            }
        }

        const logits_t = self.res.t_logits orelse return Error.LogitsUnavailable;
        const vocab: usize = @intCast(logits_t.dims[0]);
        const n_tok: usize = @intCast(logits_t.dims[1]);
        if (n_tok == 0) return Error.LogitsUnavailable;

        const col: usize = n_tok - 1;
        var read_timer = if (log_times and !self.logged_first_decode_readback) startTimerOptional("first_decode_readback") else null;
        const logits = try readLogitsColumnF32Scratch(&self.runtime_scratch, allocator, logits_t, self.buf_ctx, vocab, col);
        if (read_timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            std.log.info("vk load: decode logits readback pos={} vocab={} time_ms={d:.2}", .{ pos, vocab, ms });
            self.logged_first_decode_readback = true;
        }

        // Debug: trace logits tensor info
        if (env_compat.getenv("ZILLAMA_TRACE_LOGITS_DETAIL") != null) {
            std.debug.print("[LOGITS_DETAIL] type={any} dims=[{d},{d},{d},{d}] strides=[{d},{d},{d},{d}] vocab={d} n_tok={d} col={d}\n", .{
                logits_t.type_,
                logits_t.dims[0],
                logits_t.dims[1],
                logits_t.dims[2],
                logits_t.dims[3],
                logits_t.strides[0],
                logits_t.strides[1],
                logits_t.strides[2],
                logits_t.strides[3],
                vocab,
                n_tok,
                col,
            });
            // Print first 10 logits and token 19 (expected "4")
            std.debug.print("[LOGITS_DETAIL] first10: [{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4}]\n", .{
                logits[0], logits[1], logits[2], logits[3], logits[4],
                logits[5], logits[6], logits[7], logits[8], logits[9],
            });
            if (vocab > 19) {
                std.debug.print("[LOGITS_DETAIL] tok19('4'): {d:.4}\n", .{logits[19]});
            }
        }

        if (env_compat.getenv("ZILLAMA_TRACE_LOGITS_TOPK") != null) {
            traceLogitsTopK(logits, 10);
        }

        // Optional: dump logits/embeddings to disk for CPU-vs-Vulkan comparisons.
        // Intended to diff against llama.cpp `llama-logits` outputs.
        if (env_compat.getenv("ZILLAMA_DUMP_VK_LOGITS") != null) {
            const out_path = std.fmt.allocPrint(allocator, "data/zillama-vk-logits-pos{d}-tok{d}.bin", .{ pos, token }) catch |err| blk: {
                std.log.warn("failed to format logits dump path: {}", .{err});
                break :blk null;
            };
            if (out_path) |p| {
                defer allocator.free(p);
                writeF32Bin(p, logits) catch |err| {
                    std.log.warn("failed to write logits dump '{s}': {}", .{ p, err });
                };
            }
        }

        if (env_compat.getenv("ZILLAMA_DUMP_VK_EMBD") != null) {
            if (self.res.t_embd) |embd_t| {
                const n_embd: usize = @intCast(embd_t.dims[0]);
                const embd = readColumnF16OrF32AsF32(allocator, embd_t, self.buf_ctx, n_embd, 0) catch |err| blk: {
                    std.log.warn("failed to read embeddings for dump: {}", .{err});
                    break :blk null;
                };
                if (embd) |v| {
                    defer allocator.free(v);
                    const out_path = std.fmt.allocPrint(allocator, "data/zillama-vk-embd-pos{d}-tok{d}.bin", .{ pos, token }) catch |err| blk: {
                        std.log.warn("failed to format embeddings dump path: {}", .{err});
                        break :blk null;
                    };
                    if (out_path) |p| {
                        defer allocator.free(p);
                        writeF32Bin(p, v) catch |err| {
                            std.log.warn("failed to write embeddings dump '{s}': {}", .{ p, err });
                        };
                    }
                }
            }
        }

        self.token_history.appendAssumeCapacity(token);
        return logits;
    }

    pub fn evalToken(self: *ModelRunner, allocator: std.mem.Allocator, token: tokenizer_mod.TokenId, pos: i32) ![]f32 {
        const logits = try self.evalTokenScratch(allocator, token, pos);
        return allocator.dupe(f32, logits);
    }

    fn evalBatchScratch(
        self: *ModelRunner,
        allocator: std.mem.Allocator,
        tokens: []const tokenizer_mod.TokenId,
        start_pos: i32,
    ) ![]const f32 {
        if (tokens.len == 0) return &[_]f32{};
        if (tokens.len == 1) return self.evalTokenScratch(allocator, tokens[0], start_pos);

        try self.token_history.ensureUnusedCapacity(allocator, tokens.len);

        const variant = try self.getOrBuildPrefillVariant(allocator, tokens.len);

        if (self.rs_cache) |*rs| {
            rs.head = @intCast(@as(u32, @intCast(start_pos)) % rs.size);
            if (variant.rs_copy_buf) |buf| {
                if (buf.len > 0) buf[0] = @intCast(rs.head);
            }
        }

        for (tokens, 0..) |t, i| {
            variant.token_buf[i] = @intCast(t);
            const pos = start_pos + @as(i32, @intCast(i));
            variant.pos_buf[i] = pos;
            if (variant.rope_pos_buf) |rope_positions| {
                // rope_multi reads positions plane-major: pos[token + n_tokens*plane].
                const n_tokens = tokens.len;
                rope_positions[i] = pos;
                rope_positions[n_tokens + i] = pos;
                rope_positions[2 * n_tokens + i] = pos;
                rope_positions[3 * n_tokens + i] = 0;
            }
        }
        if (variant.ple_rows_buf) |rows| {
            fillQwen4PleRows(&self.hparams.qwen4exp, self.token_history.items, tokens, rows) catch |err| {
                std.log.warn("fillQwen4PleRows failed (start_pos={}, n_tokens={}): {}", .{ start_pos, tokens.len, err });
                return Error.InvalidMetadata;
            };
            fillQwen4PleEmbeddings(
                allocator,
                self.loaded.model.tok_embd_per_layer,
                self.loaded.model.qwen4exp.per_layer_tok_embd_scale,
                @intCast(self.hparams.qwen4exp.ple_head_dim),
                rows,
                variant.ple_embd_buf orelse return Error.InvalidMetadata,
            ) catch |err| {
                std.log.warn("fillQwen4PleEmbeddings failed (start_pos={}, n_tokens={}): {}", .{ start_pos, tokens.len, err });
                if (err == error.UnsupportedPleTensorType) return Error.UnsupportedPleTensorType;
                return Error.InvalidMetadata;
            };
        }
        if (variant.qsa_pool_idxs_buf) |pool_idxs| {
            fillQwen4QsaInputs(
                &self.hparams.qwen4exp,
                @intCast(self.cparams.n_ctx),
                start_pos,
                tokens,
                pool_idxs,
                variant.qsa_pool_mask_buf orelse return Error.InvalidMetadata,
                variant.qsa_tail_idxs_buf orelse return Error.InvalidMetadata,
                variant.qsa_pool_pos_buf orelse return Error.InvalidMetadata,
            ) catch |err| {
                std.log.warn("fillQwen4QsaInputs failed (start_pos={}, n_tokens={}): {}", .{ start_pos, tokens.len, err });
                return Error.InvalidMetadata;
            };
        }

        // DEBUG: Verify pos_buf contents
        if (env_compat.getenv("ZILLAMA_TRACE_POS_BUF") != null and tokens.len <= 10) {
            std.debug.print("[POS_BUF] start_pos={} n_tokens={} pos_buf=[", .{ start_pos, tokens.len });
            for (variant.pos_buf[0..tokens.len], 0..) |p, i| {
                if (i > 0) std.debug.print(", ", .{});
                std.debug.print("{}", .{p});
            }
            std.debug.print("]\n", .{});
        }

        // For a batched prefill, `n_past` is the starting position before this batch.
        patchRuntimeOpParams(&variant.cgraph, start_pos, @intCast(self.cparams.n_ctx_seq));

        if (variant.res.t_tokens) |t| {
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (variant.res.t_pos) |t| {
            // DEBUG: Verify position data before upload
            if (env_compat.getenv("ZILLAMA_TRACE_POS_UPLOAD") != null and tokens.len <= 10) {
                const pos_data: [*]const i32 = @ptrCast(@alignCast(t.data));
                std.debug.print("[POS_UPLOAD] Uploading position tensor: dims=[{},{},{},{}] data=[", .{
                    t.dims[0], t.dims[1], t.dims[2], t.dims[3],
                });
                for (0..tokens.len) |i| {
                    if (i > 0) std.debug.print(", ", .{});
                    std.debug.print("{}", .{pos_data[i]});
                }
                std.debug.print("]\n", .{});
            }
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (variant.res.t_rope_pos) |t| {
            _ = try self.buf_ctx.allocateAndUpload(t);
        }
        if (variant.res.t_ple_embd) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (variant.res.t_qsa_pool_idxs) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (variant.res.t_qsa_pool_mask) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (variant.res.t_qsa_tail_idxs) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (variant.res.t_qsa_pool_pos) |t| _ = try self.buf_ctx.allocateAndUpload(t);
        if (variant.res.t_rs_copy) |t| {
            _ = try self.buf_ctx.allocateAndUpload(t);
        }

        // Save KV cache dimensions before graph execution (failed Vulkan ops corrupt them)
        const saved_head_dim = self.kv_cache.head_dim;
        const saved_n_head_kv = self.kv_cache.n_head_kv;
        const saved_n_layer = self.kv_cache.n_layer;

        const log_times = env_compat.getenv("ZILLAMA_VK_LOG_LOAD_TIMES") != null;
        var timer = if (log_times and start_pos == 0) startTimerOptional("prefill_compute") else null;

        backend_mod.backendGraphCompute(self.vk_backend, @ptrCast(&variant.cgraph)) catch |err| {
            // Restore KV cache dimensions after failed execution
            self.kv_cache.head_dim = saved_head_dim;
            self.kv_cache.n_head_kv = saved_n_head_kv;
            self.kv_cache.n_layer = saved_n_layer;
            return err;
        };

        // DEBUG: Verify prefill graph compute succeeded and check GPU buffer contents
        if (env_compat.getenv("ZILLAMA_DEBUG_GPU_COMPUTE") != null) {
            std.debug.print("[GPU_COMPUTE_PREFILL] backendGraphCompute succeeded for start_pos={} n_tokens={}\n", .{ start_pos, tokens.len });

            // Check if logits tensor buffer has non-zero data
            if (variant.res.t_logits) |logits_t| {
                const logits_ctx = resolveTensorBufferContext(self.buf_ctx, logits_t) catch |err| blk: {
                    std.debug.print("[GPU_COMPUTE_PREFILL] failed to resolve logits buffer context: {}\n", .{err});
                    break :blk null;
                };
                if (if (logits_ctx) |ctx| ctx.getTensorBuffer(logits_t) else null) |buf| {
                    const offset = logits_ctx.?.getTensorOffset(logits_t) + @as(u64, @intCast(logits_t.view_offs));
                    std.debug.print("[GPU_COMPUTE_PREFILL] logits tensor: buffer={x} offset={} type={s} dims=[{},{},{},{}]\n", .{
                        @backingInt(buf.buffer),
                        offset,
                        @tagName(logits_t.type_),
                        logits_t.dims[0],
                        logits_t.dims[1],
                        logits_t.dims[2],
                        logits_t.dims[3],
                    });

                    // Read first 32 floats from the LAST column (which will be sampled)
                    const n_tok: usize = @intCast(logits_t.dims[1]);
                    const last_col: usize = @min(tokens.len - 1, n_tok - 1);
                    const col_offset = offset + @as(u64, @intCast(logits_t.strides[1])) * @as(u64, last_col);

                    std.debug.print("[GPU_COMPUTE_PREFILL] Reading from column {} offset={}\n", .{ last_col, col_offset });

                    // Check BOTH column 0 and last column
                    var test_data_col0: [32]f32 = undefined;
                    vulkan_backend.buffer.bufferRead(buf, offset, @ptrCast(std.mem.sliceAsBytes(test_data_col0[0..])[0..128].ptr), 128) catch |read_err| {
                        std.debug.print("[GPU_COMPUTE_PREFILL] Failed to read buffer col 0: {}\n", .{read_err});
                    };

                    std.debug.print("[GPU_COMPUTE_PREFILL] First 32 logits from GPU (col 0): ", .{});
                    for (test_data_col0) |v| {
                        std.debug.print("{d:.4} ", .{v});
                    }
                    std.debug.print("\n", .{});

                    var test_data: [32]f32 = undefined;
                    vulkan_backend.buffer.bufferRead(buf, col_offset, @ptrCast(std.mem.sliceAsBytes(test_data[0..])[0..128].ptr), 128) catch |read_err| {
                        std.debug.print("[GPU_COMPUTE_PREFILL] Failed to read buffer: {}\n", .{read_err});
                    };

                    std.debug.print("[GPU_COMPUTE_PREFILL] First 32 logits from GPU (col {}): ", .{last_col});
                    for (test_data) |v| {
                        std.debug.print("{d:.4} ", .{v});
                    }
                    std.debug.print("\n", .{});

                    // Check if all values are zero
                    var all_zero = true;
                    for (test_data) |v| {
                        if (v != 0.0) {
                            all_zero = false;
                            break;
                        }
                    }
                    if (all_zero) {
                        std.debug.print("[GPU_COMPUTE_PREFILL] WARNING: All sampled logits are ZERO - GPU computation may have failed!\n", .{});
                    } else {
                        std.debug.print("[GPU_COMPUTE_PREFILL] Logits buffer contains non-zero values - GPU computation appears successful\n", .{});
                    }
                } else {
                    std.debug.print("[GPU_COMPUTE_PREFILL] ERROR: No buffer found for logits tensor\n", .{});
                }
            } else {
                std.debug.print("[GPU_COMPUTE_PREFILL] ERROR: No logits tensor in result\n", .{});
            }
        }

        if (timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            std.log.info("vk load: prefill graph compute n_tokens={} time_ms={d:.2}", .{ tokens.len, ms });
        }

        const logits_t = variant.res.t_logits orelse return Error.LogitsUnavailable;
        const vocab: usize = @intCast(logits_t.dims[0]);
        const n_tok: usize = @intCast(logits_t.dims[1]);
        if (n_tok == 0) return Error.LogitsUnavailable;

        // DEBUG: Print logits tensor layout for prefill
        if (debugLogitsRegularEnabled()) {
            std.debug.print("DEBUG_PREFILL_LOGITS: dims=[{},{},{},{}] strides=[{},{},{},{}]\n", .{
                logits_t.dims[0],
                logits_t.dims[1],
                logits_t.dims[2],
                logits_t.dims[3],
                logits_t.strides[0],
                logits_t.strides[1],
                logits_t.strides[2],
                logits_t.strides[3],
            });
        }

        const last_col: usize = @min(tokens.len - 1, n_tok - 1);

        // DEBUG: Check all columns to see if correct values are in wrong column
        if (env_compat.getenv("ZILLAMA_DEBUG_ALL_COLUMNS") != null) {
            std.debug.print("DEBUG_ALL_COLUMNS: Checking all {} columns:\n", .{n_tok});

            // Also check input hidden states to see if columns 1 and 3 have same input
            if (env_compat.getenv("ZILLAMA_DEBUG_INPUT_COLUMNS") != null) {
                if (self.res.t_embd) |embd_t| {
                    const n_embd: usize = @intCast(embd_t.dims[0]);
                    std.debug.print("DEBUG_INPUT: Checking input hidden states (embd) dims=[{},{},{},{}]:\n", .{ embd_t.dims[0], embd_t.dims[1], embd_t.dims[2], embd_t.dims[3] });
                    const embd_cols: usize = @intCast(embd_t.dims[1]);
                    for (0..@min(n_tok, embd_cols)) |col| {
                        const col_embd = try readColumnF16OrF32AsF32(allocator, embd_t, self.buf_ctx, n_embd, col);
                        defer allocator.free(col_embd);
                        std.debug.print("  Input col {}: first 8 values: ", .{col});
                        for (0..@min(8, col_embd.len)) |i| {
                            std.debug.print("{d:.4} ", .{col_embd[i]});
                        }
                        std.debug.print("\n", .{});
                    }
                }
            }

            for (0..n_tok) |col| {
                const col_logits = try readLogitsColumnF32(allocator, logits_t, self.buf_ctx, vocab, col);
                defer allocator.free(col_logits);

                // Find max
                var max_tok: usize = 0;
                var max_val: f32 = col_logits[0];
                for (col_logits, 0..) |v, i| {
                    if (v > max_val) {
                        max_val = v;
                        max_tok = i;
                    }
                }

                std.debug.print("  Output col {}: max_tok={} max_val={d:.4}\n", .{ col, max_tok, max_val });
            }
        }

        var read_timer = if (log_times and start_pos == 0) startTimerOptional("prefill_readback") else null;
        const logits = try readLogitsColumnF32Scratch(&self.runtime_scratch, allocator, logits_t, self.buf_ctx, vocab, last_col);
        if (read_timer) |*t| {
            const ns = t.read();
            const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            std.log.info(
                "vk load: prefill logits readback n_tokens={} vocab={} col={} time_ms={d:.2}",
                .{ tokens.len, vocab, last_col, ms },
            );
        }
        if (env_compat.getenv("ZILLAMA_TRACE_LOGITS_TOPK") != null) {
            traceLogitsTopK(logits, 10);
        }

        // CRITICAL: Restore KV cache dimensions to ensure they're valid for next chunk
        // (Vulkan compute may have corrupted them)
        self.kv_cache.head_dim = saved_head_dim;
        self.kv_cache.n_head_kv = saved_n_head_kv;
        self.kv_cache.n_layer = saved_n_layer;

        self.token_history.appendSliceAssumeCapacity(tokens);

        return logits;
    }

    pub fn evalBatch(
        self: *ModelRunner,
        allocator: std.mem.Allocator,
        tokens: []const tokenizer_mod.TokenId,
        start_pos: i32,
    ) ![]f32 {
        const logits = try self.evalBatchScratch(allocator, tokens, start_pos);
        return allocator.dupe(f32, logits);
    }
};

test "cli: ModelRunner deinit tolerates a failed reset init" {
    var runner: ModelRunner = undefined;
    runner.initialized = false;
    runner.deinit(std.testing.allocator);
}

fn traceLogitsTopK(logits: []const f32, comptime K: usize) void {
    if (logits.len == 0) return;

    var min_v: f32 = logits[0];
    var max_v: f32 = logits[0];
    var nan_count: u32 = 0;
    var inf_count: u32 = 0;

    const Entry = struct { idx: u32, v: f32 };
    var top: [K]Entry = undefined;
    var top_len: usize = 0;

    for (logits, 0..) |v, i| {
        if (std.math.isNan(v)) nan_count += 1;
        if (!std.math.isFinite(v)) inf_count += 1;
        min_v = @min(min_v, v);
        max_v = @max(max_v, v);

        const e = Entry{ .idx = @intCast(i), .v = v };
        if (top_len < K) {
            top[top_len] = e;
            top_len += 1;
            var j: usize = top_len - 1;
            while (j > 0 and top[j].v > top[j - 1].v) : (j -= 1) {
                const tmp = top[j - 1];
                top[j - 1] = top[j];
                top[j] = tmp;
            }
        } else if (v > top[top_len - 1].v) {
            top[top_len - 1] = e;
            var j: usize = top_len - 1;
            while (j > 0 and top[j].v > top[j - 1].v) : (j -= 1) {
                const tmp = top[j - 1];
                top[j - 1] = top[j];
                top[j] = tmp;
            }
        }
    }

    std.debug.print("[LOGITS] n={} min={d:.6} max={d:.6} nan={} inf={} top{}=", .{ logits.len, min_v, max_v, nan_count, inf_count, K });
    var i: usize = 0;
    while (i < top_len) : (i += 1) {
        std.debug.print(" {d}:{d:.6}", .{ top[i].idx, top[i].v });
    }
    std.debug.print("\n", .{});
}

fn buildHparams(ctx: *const @import("gguf.zig").Context) !llama.llama_hparams {
    var h = std.mem.zeroes(llama.llama_hparams);

    const arch_str = kvGetStringOrDefault(ctx, &.{"general.architecture"}, "");

    const n_embd = try kvU32Any(ctx, &.{ "llama.embedding_length", "qwen2.embedding_length", "qwen3.embedding_length", "qwen3next.embedding_length" });
    const n_layer = try kvU32Any(ctx, &.{ "llama.block_count", "qwen2.block_count", "qwen3.block_count", "qwen3next.block_count" });
    const n_head = try kvU32Any(ctx, &.{ "llama.attention.head_count", "qwen2.attention.head_count", "qwen3.attention.head_count", "qwen3next.attention.head_count" });
    const n_head_kv = kvGetU32OrDefault(ctx, &.{
        "qwen3next.attention.head_count_kv",
        "qwen3.attention.head_count_kv",
        "qwen2.attention.head_count_kv",
        "llama.attention.head_count_kv",
    }, n_head);

    h.n_embd = n_embd;
    h.n_layer = n_layer;

    // Fill per-layer arrays (vendor uses per-layer values; many models are constant).
    var il: usize = 0;
    while (il < @as(usize, @intCast(n_layer)) and il < llama.LLAMA_MAX_LAYERS) : (il += 1) {
        h.n_head_arr[il] = n_head;
        h.n_head_kv_arr[il] = n_head_kv;
    }

    if (n_head == 0 or (n_embd % n_head) != 0) return Error.InvalidMetadata;
    const head_dim: u32 = n_embd / n_head;

    h.n_embd_head_k = head_dim;
    h.n_embd_head_v = head_dim;

    const n_rot = kvGetU32OrDefault(ctx, &.{
        "qwen3next.rope.dimension_count",
        "qwen3.rope.dimension_count",
        "qwen2.rope.dimension_count",
        "llama.rope.dimension_count",
    }, head_dim);
    h.n_rot = n_rot;

    h.f_norm_rms_eps = kvGetF32OrDefault(ctx, &.{
        "qwen3next.attention.layer_norm_rms_epsilon",
        "qwen3.attention.layer_norm_rms_epsilon",
        "qwen2.attention.layer_norm_rms_epsilon",
        "llama.attention.layer_norm_rms_epsilon",
        "llama.norm_rms_epsilon",
    }, 1e-6);
    h.f_norm_eps = kvGetF32OrDefault(ctx, &.{"llama.norm_epsilon"}, 1e-5);

    // MoE + SSM metadata used by Qwen3Next.
    h.n_expert = kvGetU32OrDefault(ctx, &.{ "qwen3next.expert_count", "qwen3.expert_count" }, 0);
    h.n_expert_used = kvGetU32OrDefault(ctx, &.{ "qwen3next.expert_used_count", "qwen3.expert_used_count" }, 0);

    h.n_ff_exp = kvGetU32OrDefault(ctx, &.{"qwen3next.expert_feed_forward_length"}, 0);
    h.n_ff_shexp = kvGetU32OrDefault(ctx, &.{"qwen3next.expert_shared_feed_forward_length"}, 0);

    h.ssm_d_conv = kvGetU32OrDefault(ctx, &.{"qwen3next.ssm.conv_kernel"}, 0);
    h.ssm_d_inner = kvGetU32OrDefault(ctx, &.{"qwen3next.ssm.inner_size"}, 0);
    h.ssm_d_state = kvGetU32OrDefault(ctx, &.{"qwen3next.ssm.state_size"}, 0);
    h.ssm_dt_rank = kvGetU32OrDefault(ctx, &.{"qwen3next.ssm.time_step_rank"}, 0);
    h.ssm_n_group = kvGetU32OrDefault(ctx, &.{"qwen3next.ssm.group_count"}, 0);
    h.ssm_dt_b_c_rms = kvGetBoolOrDefault(ctx, "qwen3next.ssm.dt_b_c_rms", false);

    if (std.mem.eql(u8, arch_str, "qwen3next")) {
        il = 0;
        while (il < @as(usize, @intCast(n_layer)) and il < llama.LLAMA_MAX_LAYERS) : (il += 1) {
            h.recurrent_layer_arr[il] = ((il + 1) % 4 != 0);
        }
    }

    h.f_embedding_scale = kvGetF32OrDefault(ctx, &.{"llama.embedding_scale"}, 0.0);

    h.rope_type = .LLAMA_ROPE_TYPE_NEOX;
    h.pooling_type = .LLAMA_POOLING_TYPE_NONE;

    h.n_norm_groups = 1;
    h.f_norm_group_eps = 1e-5;

    // Rope scaling / YaRN context metadata.
    // Ported intent from vendor/llama.cpp/src/llama-model.cpp: rope scaling KV reads.
    // Note: In llama.cpp, the *runtime* cparams carry the yarn_* values used by graph build.
    // We still set hparams.n_ctx_orig_yarn so `get_rope_factors()` can choose long/short tables.
    const n_ctx_train = kvGetU32OrDefault(ctx, &.{
        "qwen3next.context_length",
        "qwen3.context_length",
        "qwen2.context_length",
        "llama.context_length",
    }, 0);
    h.n_ctx_orig_yarn = kvGetU32OrDefault(ctx, &.{
        "qwen3next.rope.scaling.original_context_length",
        "qwen3.rope.scaling.original_context_length",
        "qwen2.rope.scaling.original_context_length",
        "llama.rope.scaling.original_context_length",
    }, if (n_ctx_train != 0) n_ctx_train else 0);

    return h;
}

fn buildHparamsForLoaded(loaded: *const model_loader_gguf.LoadedGgufModel) !llama.llama_hparams {
    if (loaded.model.arch == .LLM_ARCH_QWEN4EXP) return loaded.hparams;
    return buildHparams(&loaded.gguf_ctx);
}

fn buildCparams(ctx: *const @import("gguf.zig").Context) llama.llama_cparams {
    const n_ctx = kvGetU32OrDefault(ctx, &.{
        "qwen4exp.context_length",
        "qwen3next.context_length",
        "qwen3.context_length",
        "qwen2.context_length",
        "llama.context_length",
    }, 2048);
    const rope_base = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.freq_base",
        "qwen3next.rope.freq_base",
        "qwen3.rope.freq_base",
        "qwen2.rope.freq_base",
        "llama.rope.freq_base",
    }, 10000.0);

    // In GGUF, the canonical key is `*.rope.scaling.factor` (with an older alias `*.rope.scale_linear`).
    // llama.cpp stores rope_freq_scale as the inverse of this factor.
    const rope_scaling_factor = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.factor",
        "qwen3next.rope.scaling.factor",
        "qwen3.rope.scaling.factor",
        "qwen2.rope.scaling.factor",
        "llama.rope.scaling.factor",
        "qwen3next.rope.scale_linear",
        "qwen3.rope.scale_linear",
        "qwen2.rope.scale_linear",
        "llama.rope.scale_linear",
    }, 0.0);
    const rope_scale: f32 = if (rope_scaling_factor == 0.0) 1.0 else 1.0 / rope_scaling_factor;

    const rope_scaling_type = kvGetStringOrDefault(ctx, &.{
        "qwen4exp.rope.scaling.type",
        "qwen3next.rope.scaling.type",
        "qwen3.rope.scaling.type",
        "qwen2.rope.scaling.type",
        "llama.rope.scaling.type",
    }, "");

    const n_ctx_orig_yarn: u32 = kvGetU32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.original_context_length",
        "qwen3next.rope.scaling.original_context_length",
        "qwen3.rope.scaling.original_context_length",
        "qwen2.rope.scaling.original_context_length",
        "llama.rope.scaling.original_context_length",
    }, n_ctx);

    const rope_attn_factor: f32 = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.attn_factor",
        "qwen3next.rope.scaling.attn_factor",
        "qwen3.rope.scaling.attn_factor",
        "qwen2.rope.scaling.attn_factor",
        "llama.rope.scaling.attn_factor",
    }, 1.0);

    // YaRN parameters (default to llama.cpp defaults).
    // llama.cpp chooses ext_factor based on rope scaling type when not set.
    const yarn_ext_default: f32 = if (std.mem.eql(u8, rope_scaling_type, "yarn")) 1.0 else 0.0;
    const yarn_ext_factor: f32 = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.yarn_ext_factor",
        "qwen3next.rope.scaling.yarn_ext_factor",
        "qwen3.rope.scaling.yarn_ext_factor",
        "qwen2.rope.scaling.yarn_ext_factor",
        "llama.rope.scaling.yarn_ext_factor",
    }, yarn_ext_default);

    const yarn_attn_factor_base: f32 = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.yarn_attn_factor",
        "qwen3next.rope.scaling.yarn_attn_factor",
        "qwen3.rope.scaling.yarn_attn_factor",
        "qwen2.rope.scaling.yarn_attn_factor",
        "llama.rope.scaling.yarn_attn_factor",
    }, 1.0);
    const yarn_attn_factor: f32 = yarn_attn_factor_base * rope_attn_factor;

    const yarn_beta_fast: f32 = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.yarn_beta_fast",
        "qwen3next.rope.scaling.yarn_beta_fast",
        "qwen3.rope.scaling.yarn_beta_fast",
        "qwen2.rope.scaling.yarn_beta_fast",
        "llama.rope.scaling.yarn_beta_fast",
    }, 32.0);
    const yarn_beta_slow: f32 = kvGetF32OrDefault(ctx, &.{
        "qwen4exp.rope.scaling.yarn_beta_slow",
        "qwen3next.rope.scaling.yarn_beta_slow",
        "qwen3.rope.scaling.yarn_beta_slow",
        "qwen2.rope.scaling.yarn_beta_slow",
        "llama.rope.scaling.yarn_beta_slow",
    }, 1.0);

    // NOTE: Many fields are not used by the current builders; keep conservative defaults.
    return .{
        .n_ctx = n_ctx,
        .n_ctx_seq = n_ctx,
        .n_batch = 0,
        .n_ubatch = 0,
        .n_seq_max = 0,
        .n_threads = 0,
        .n_threads_batch = 0,
        .rope_freq_base = rope_base,
        .rope_freq_scale = rope_scale,
        .n_ctx_orig_yarn = n_ctx_orig_yarn,
        .yarn_ext_factor = yarn_ext_factor,
        .yarn_attn_factor = yarn_attn_factor,
        .yarn_beta_fast = yarn_beta_fast,
        .yarn_beta_slow = yarn_beta_slow,
        .embeddings = false,
        .causal_attn = true,
        .offload_kqv = false,
        .flash_attn = false,
        .no_perf = false,
        .warmup = false,
        .op_offload = false,
        .kv_unified = false,
        .pooling_type = .LLAMA_POOLING_TYPE_NONE,
        .cb_eval = null,
        .cb_eval_user_data = undefined,
    };
}

fn kvGetU32OrDefault(ctx: *const @import("gguf.zig").Context, keys: []const []const u8, default_value: u32) u32 {
    for (keys) |k| {
        if (ctx.kvGetU32(k)) |v| return v else |err| {
            if (err != error.KeyNotFound) std.log.warn("failed reading u32 metadata '{s}': {}", .{ k, err });
        }
    }
    return default_value;
}

fn kvGetF32OrDefault(ctx: *const @import("gguf.zig").Context, keys: []const []const u8, default_value: f32) f32 {
    for (keys) |k| {
        if (ctx.kvGetF32(k)) |v| return v else |err| {
            if (err != error.KeyNotFound) std.log.warn("failed reading f32 metadata '{s}': {}", .{ k, err });
        }
    }
    return default_value;
}

fn kvGetStringOrDefault(ctx: *const @import("gguf.zig").Context, keys: []const []const u8, default_value: []const u8) []const u8 {
    for (keys) |k| {
        if (ctx.kvGetString(k)) |v| return v else |err| {
            if (err != error.KeyNotFound) std.log.warn("failed reading string metadata '{s}': {}", .{ k, err });
        }
    }
    return default_value;
}

fn kvGetBoolOrDefault(ctx: *const @import("gguf.zig").Context, key: []const u8, default_value: bool) bool {
    return ctx.kvGetBool(key) catch |err| {
        if (err != error.KeyNotFound) std.log.warn("failed reading bool metadata '{s}': {}", .{ key, err });
        return default_value;
    };
}

fn kvU32Any(ctx: *const @import("gguf.zig").Context, keys: []const []const u8) !u32 {
    for (keys) |k| {
        if (ctx.kvGetU32(k)) |v| return v else |err| {
            if (err != error.KeyNotFound) std.log.warn("failed reading u32 metadata '{s}': {}", .{ k, err });
        }
    }
    return Error.InvalidMetadata;
}

fn fillQwen4PleRows(
    hparams: *const llama.llama_qwen4exp_hparams,
    history: []const tokenizer_mod.TokenId,
    tokens: []const tokenizer_mod.TokenId,
    out: []i32,
) !void {
    const n_heads: usize = hparams.ple_n_heads;
    const ngram: usize = hparams.ple_ngram_size;
    const per_ngram: usize = hparams.ple_heads_per_ngram;
    if (n_heads == 0 or ngram < 2 or ngram > hparams.ple_layer_multipliers.len or
        per_ngram == 0 or (ngram - 1) * per_ngram != n_heads or out.len != n_heads * tokens.len)
    {
        return error.InvalidPLeRows;
    }

    const eos: i64 = hparams.ple_eos_token_id;
    for (tokens, 0..) |token, token_i| {
        var context: [8]i64 = @splat(eos);
        context[0] = @intCast(token);
        var cut = false;
        for (1..ngram) |back| {
            const current_index = history.len + token_i;
            const predecessor: ?tokenizer_mod.TokenId = if (back <= current_index)
                (if (current_index - back < history.len)
                    history[current_index - back]
                else
                    tokens[current_index - back - history.len])
            else
                null;
            const value: i64 = if (predecessor) |prev| @intCast(prev) else -1;
            cut = cut or value < 0 or value == eos;
            context[back] = if (cut) eos else value;
        }

        for (2..ngram + 1) |n| {
            var mixed = @as(u64, @intCast(context[0])) *% hparams.ple_layer_multipliers[0];
            for (1..n) |j| {
                mixed ^= @as(u64, @intCast(context[j])) *% hparams.ple_layer_multipliers[j];
            }
            const first_head = (n - 2) * per_ngram;
            for (0..per_ngram) |group| {
                const head = first_head + group;
                const vocab = hparams.ple_head_vocab_sizes[head];
                if (vocab == 0) return error.InvalidPLeRows;
                const row = mixed % vocab + hparams.ple_head_offsets[head];
                out[token_i * n_heads + head] = std.math.cast(i32, row) orelse return error.InvalidPLeRows;
            }
        }
    }
}

// Refactor: moved PLE row gathering from vendor/llama.cpp/src/models/qwen4exp.cpp
// (`build_inp_ple`) into the CLI host path (`fillQwen4PleEmbeddings`).
// Reason: the full external table can exceed Vulkan's storage-buffer limit.
// Diff: hash rows on the host, dequantize/scale selected rows, and upload compact F32 inputs.
// The loaded GGUF mapping owns the table; this function only reads it. The caller owns `out`.
fn fillQwen4PleEmbeddings(
    allocator: std.mem.Allocator,
    table_opt: ?*ggml.ggml_tensor,
    scale_opt: ?*ggml.ggml_tensor,
    head_dim: usize,
    row_ids: []const i32,
    out: []f32,
) !void {
    const table = table_opt orelse return error.MissingPleTable;
    if (head_dim == 0 or table.*.dims[0] != @as(i64, @intCast(head_dim)) or
        table.*.dims[1] < 0 or table.*.dims[2] != 1 or table.*.dims[3] != 1)
    {
        return error.InvalidPleTable;
    }
    const output_len = std.math.mul(usize, head_dim, row_ids.len) catch return error.InvalidPleTable;
    if (out.len != output_len) return error.InvalidPleTable;
    const data = table.*.data orelse return error.InvalidPleTable;
    const block_elements = table.*.type_.blck_size();
    if (block_elements <= 0 or head_dim % @as(usize, @intCast(block_elements)) != 0) return error.InvalidPleTable;
    const row_bytes = table.*.type_.row_size(@intCast(head_dim));
    const row_stride = table.*.strides[1];
    if (row_bytes == 0 or row_stride < row_bytes) return error.InvalidPleTable;

    var scale: f32 = 1.0;
    if (scale_opt) |scale_tensor| {
        if (scale_tensor.*.type_ != .F32 or !std.mem.eql(i64, &scale_tensor.*.dims, &.{ 1, 1, 1, 1 })) {
            return error.InvalidPleTable;
        }
        const scale_data = scale_tensor.*.data orelse return error.InvalidPleTable;
        scale = @as(*const f32, @ptrCast(@alignCast(scale_data))).*;
    }

    const table_bytes: [*]const u8 = @ptrCast(data);
    prefetchQwen4PleRows(allocator, data, row_stride, row_bytes, row_ids, table.*.dims[1]);
    for (row_ids, 0..) |row_id, row_i| {
        if (row_id < 0 or @as(u64, @intCast(row_id)) >= @as(u64, @intCast(table.*.dims[1]))) {
            return error.InvalidPleTable;
        }
        const offset = std.math.mul(usize, @intCast(row_id), row_stride) catch return error.InvalidPleTable;
        const row_data = table_bytes[offset..][0..row_bytes];
        const row_out = out[row_i * head_dim ..][0..head_dim];
        try dequantizeQwen4PleRow(table.*.type_, row_data, row_out);
        if (scale != 1.0) {
            for (row_out) |*value| value.* *= scale;
        }
    }
}

const Qwen4PlePageRange = struct {
    start: usize,
    end: usize,

    fn lessThan(_: void, a: Qwen4PlePageRange, b: Qwen4PlePageRange) bool {
        return a.start < b.start;
    }
};

// The GGUF mapping remains owned by LoadedGgufModel; WILLNEED asks the OS to
// page in only the selected PLE rows and does not copy or pin the full table.
fn prefetchQwen4PleRows(
    allocator: std.mem.Allocator,
    table_data: ?*anyopaque,
    row_stride: usize,
    row_bytes: usize,
    row_ids: []const i32,
    n_rows: i64,
) void {
    if (comptime builtin.os.tag != .linux) return;
    const data = table_data orelse return;
    if (row_ids.len == 0 or row_bytes == 0 or row_stride < row_bytes or n_rows <= 0) return;

    const page_size = std.heap.pageSize();
    if (page_size == 0 or !std.math.isPowerOfTwo(page_size)) return;
    const ranges = allocator.alloc(Qwen4PlePageRange, row_ids.len) catch |err| {
        std.log.debug("PLE row prefetch skipped (alloc {} entries failed): {}", .{ row_ids.len, err });
        return;
    };
    defer allocator.free(ranges);

    const table_base = @intFromPtr(data);
    var n_ranges: usize = 0;
    for (row_ids) |row_id| {
        if (row_id < 0 or row_id >= n_rows) continue;
        const row_offset = std.math.mul(usize, @intCast(row_id), row_stride) catch |err| {
            std.log.debug("PLE row prefetch skipped row {}: offset overflow ({})", .{ row_id, err });
            continue;
        };
        const row_start = std.math.add(usize, table_base, row_offset) catch |err| {
            std.log.debug("PLE row prefetch skipped row {}: start overflow ({})", .{ row_id, err });
            continue;
        };
        const row_end = std.math.add(usize, row_start, row_bytes) catch |err| {
            std.log.debug("PLE row prefetch skipped row {}: end overflow ({})", .{ row_id, err });
            continue;
        };
        ranges[n_ranges] = .{
            .start = row_start & ~(page_size - 1),
            .end = std.mem.alignForward(usize, row_end, page_size),
        };
        n_ranges += 1;
    }
    if (n_ranges == 0) return;

    std.mem.sort(Qwen4PlePageRange, ranges[0..n_ranges], {}, Qwen4PlePageRange.lessThan);
    var merged_len: usize = 0;
    for (ranges[0..n_ranges]) |range| {
        if (merged_len != 0 and range.start <= ranges[merged_len - 1].end) {
            ranges[merged_len - 1].end = @max(ranges[merged_len - 1].end, range.end);
        } else {
            ranges[merged_len] = range;
            merged_len += 1;
        }
    }

    for (ranges[0..merged_len]) |range| {
        const aligned: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(range.start);
        std.posix.madvise(aligned, range.end - range.start, std.posix.MADV.WILLNEED) catch |err| {
            std.log.debug("PLE madvise(WILLNEED) failed for range [{x}, {x}): {}", .{ range.start, range.end, err });
        };
    }
}

fn dequantizeQwen4PleRow(type_: ggml.ggml_type, row: []const u8, out: []f32) !void {
    switch (type_) {
        .F32 => {
            if (row.len != out.len * 4) return error.InvalidPleTable;
            for (out, 0..) |*value, i| {
                const bits = std.mem.readInt(u32, row[i * 4 ..][0..4], .little);
                value.* = @bitCast(bits);
            }
        },
        .F16 => {
            if (row.len != out.len * 2) return error.InvalidPleTable;
            for (out, 0..) |*value, i| {
                const bits = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
                value.* = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .BF16 => {
            if (row.len != out.len * 2) return error.InvalidPleTable;
            for (out, 0..) |*value, i| {
                const bits = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
                value.* = @bitCast(@as(u32, bits) << 16);
            }
        },
        .IQ4_NL => {
            const values = [_]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
            if (out.len % 32 != 0 or row.len != (out.len / 32) * 18) return error.InvalidPleTable;
            for (0..out.len / 32) |block_i| {
                const block = row[block_i * 18 ..][0..18];
                const d_bits = std.mem.readInt(u16, block[0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                const qs = block[2..18];
                for (0..16) |j| {
                    out[block_i * 32 + j] = d * @as(f32, @floatFromInt(values[qs[j] & 0x0f]));
                    out[block_i * 32 + j + 16] = d * @as(f32, @floatFromInt(values[qs[j] >> 4]));
                }
            }
        },
        .Q4_0 => {
            if (out.len % 32 != 0 or row.len != (out.len / 32) * 18) return error.InvalidPleTable;
            for (0..out.len / 32) |block_i| {
                const block = row[block_i * 18 ..][0..18];
                const d_bits = std.mem.readInt(u16, block[0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                for (0..16) |j| {
                    out[block_i * 32 + j] = d * (@as(f32, @floatFromInt(block[2 + j] & 0x0f)) - 8.0);
                    out[block_i * 32 + j + 16] = d * (@as(f32, @floatFromInt(block[2 + j] >> 4)) - 8.0);
                }
            }
        },
        .Q4_1 => {
            if (out.len % 32 != 0 or row.len != (out.len / 32) * 20) return error.InvalidPleTable;
            for (0..out.len / 32) |block_i| {
                const block = row[block_i * 20 ..][0..20];
                const d_bits = std.mem.readInt(u16, block[0..2], .little);
                const m_bits = std.mem.readInt(u16, block[2..4], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                const m: f32 = @floatCast(@as(f16, @bitCast(m_bits)));
                for (0..16) |j| {
                    out[block_i * 32 + j] = d * @as(f32, @floatFromInt(block[4 + j] & 0x0f)) + m;
                    out[block_i * 32 + j + 16] = d * @as(f32, @floatFromInt(block[4 + j] >> 4)) + m;
                }
            }
        },
        .Q8_0 => {
            if (out.len % 32 != 0 or row.len != (out.len / 32) * 34) return error.InvalidPleTable;
            for (0..out.len / 32) |block_i| {
                const block = row[block_i * 34 ..][0..34];
                const d_bits = std.mem.readInt(u16, block[0..2], .little);
                const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
                for (0..32) |j| {
                    const q: i8 = @bitCast(block[2 + j]);
                    out[block_i * 32 + j] = d * @as(f32, @floatFromInt(q));
                }
            }
        },
        else => return error.UnsupportedPleTensorType,
    }
}

test "qwen4 PLE host gather dequantizes IQ4_NL rows and applies scalar scale" {
    var bytes: [36]u8 = @splat(0);
    std.mem.writeInt(u16, bytes[0..2], @bitCast(@as(f16, 1.0)), .little);
    @memset(bytes[2..18], 0x88);
    std.mem.writeInt(u16, bytes[18..20], @bitCast(@as(f16, 0.5)), .little);
    @memset(bytes[20..36], 0x98);

    var table: ggml.ggml_tensor = undefined;
    table.type_ = .IQ4_NL;
    table.dims = .{ 32, 2, 1, 1 };
    table.strides = .{ 18, 18, 36, 36 };
    table.data = @ptrCast(&bytes);

    var scale_value: f32 = 2.0;
    var scale: ggml.ggml_tensor = undefined;
    scale.type_ = .F32;
    scale.dims = .{ 1, 1, 1, 1 };
    scale.data = @ptrCast(&scale_value);

    const rows = [_]i32{ 1, 0 };
    var output: [64]f32 = undefined;
    try fillQwen4PleEmbeddings(std.testing.allocator, &table, &scale, 32, &rows, &output);
    try std.testing.expectEqual(@as(f32, 1.0), output[0]);
    try std.testing.expectEqual(@as(f32, 13.0), output[16]);
    try std.testing.expectEqual(@as(f32, 2.0), output[32]);
    try std.testing.expectEqual(@as(f32, 2.0), output[63]);
}

test "qwen4 PLE host gather reports unsupported quantized formats" {
    var output: [32]f32 = undefined;
    try std.testing.expectError(error.UnsupportedPleTensorType, dequantizeQwen4PleRow(.Q4_K, &.{}, &output));
}

test "qwen4 PLE rows hash token ngrams with EOS reset and wrapping u64 multipliers" {
    var hp = std.mem.zeroes(llama.llama_qwen4exp_hparams);
    hp.ple_n_heads = 2;
    hp.ple_ngram_size = 3;
    hp.ple_heads_per_ngram = 1;
    hp.ple_eos_token_id = 2;
    hp.ple_layer_multipliers[0] = 1;
    hp.ple_layer_multipliers[1] = std.math.maxInt(u64) - 2;
    hp.ple_layer_multipliers[2] = 17;
    hp.ple_head_vocab_sizes[0] = 101;
    hp.ple_head_vocab_sizes[1] = 103;
    hp.ple_head_offsets[0] = 4;
    hp.ple_head_offsets[1] = 9;

    const history = [_]tokenizer_mod.TokenId{ 5, 2 };
    const tokens = [_]tokenizer_mod.TokenId{ 7, 8 };
    var rows: [4]i32 = undefined;
    try fillQwen4PleRows(&hp, &history, &tokens, &rows);

    const bi: u64 = 7 ^ (@as(u64, 2) *% hp.ple_layer_multipliers[1]);
    const tri: u64 = 7 ^ (@as(u64, 2) *% hp.ple_layer_multipliers[1]) ^ (@as(u64, 2) *% hp.ple_layer_multipliers[2]);
    try std.testing.expectEqual(@as(i32, @intCast(bi % 101 + 4)), rows[0]);
    try std.testing.expectEqual(@as(i32, @intCast(tri % 103 + 9)), rows[1]);
}

// This fills the host-side block map, causal pool mask, incomplete tail, and
// text IMRoPE positions consumed by the graph's QSA indexer inputs.
fn fillQwen4QsaInputs(
    hparams: *const llama.llama_qwen4exp_hparams,
    n_ctx: usize,
    start_pos: i32,
    tokens: []const tokenizer_mod.TokenId,
    pool_idxs: []i32,
    pool_mask: []f32,
    tail_idxs: []i32,
    pool_pos: []i32,
) !void {
    const kpool: usize = hparams.indexer_kpool;
    if (kpool <= 1 or n_ctx < kpool or start_pos < 0) return error.InvalidQsaInputs;
    const n_pool = n_ctx / kpool;
    const n_tail = kpool - 1;
    const n_top = @min(n_pool, @as(usize, hparams.indexer_top_k) / kpool);
    if (n_top == 0) return error.InvalidQsaInputs;
    const pool_slots = std.math.mul(usize, kpool, n_top) catch return error.InvalidQsaInputs;
    const n_selected = std.math.add(usize, pool_slots, n_tail) catch return error.InvalidQsaInputs;
    const max_index: usize = @intCast(std.math.maxInt(i32));
    if (n_ctx > max_index or n_selected > max_index - n_ctx) return error.InvalidQsaInputs;
    if (pool_idxs.len != kpool * n_pool or pool_mask.len != n_pool * tokens.len or
        tail_idxs.len != n_tail * tokens.len or pool_pos.len != n_pool * 4)
    {
        return error.InvalidQsaInputs;
    }

    for (0..n_pool) |pool| {
        for (0..kpool) |member| {
            pool_idxs[pool * kpool + member] = std.math.cast(i32, pool * kpool + member) orelse return error.InvalidQsaInputs;
        }
        const pos: i32 = std.math.cast(i32, pool * kpool) orelse return error.InvalidQsaInputs;
        // rope_multi reads M-RoPE positions plane-major: pos[pool + n_pool*plane].
        pool_pos[pool] = pos;
        pool_pos[n_pool + pool] = pos;
        pool_pos[2 * n_pool + pool] = pos;
        pool_pos[3 * n_pool + pool] = 0;
    }

    const neg_inf = -std.math.inf(f32);
    for (tokens, 0..) |_, token_i| {
        const position = @as(i64, start_pos) + @as(i64, @intCast(token_i));
        if (position >= n_ctx) return error.InvalidQsaInputs;
        const completed_pools: usize = @intCast(@divTrunc(position + 1, @as(i64, @intCast(kpool))));
        const pool_mask_offset = token_i * n_pool;
        for (0..n_pool) |pool| pool_mask[pool_mask_offset + pool] = if (pool < completed_pools) 0.0 else neg_inf;

        const tail_start = completed_pools * kpool;
        const tail_offset = token_i * n_tail;
        for (0..n_tail) |tail_i| {
            const idx = tail_start + tail_i;
            tail_idxs[tail_offset + tail_i] = if (idx <= position)
                std.math.cast(i32, idx) orelse return error.InvalidQsaInputs
            else
                @intCast(n_ctx + tail_i);
        }
    }
}

test "qwen4 QSA inputs expose completed pools and causal tail per token" {
    var hp = std.mem.zeroes(llama.llama_qwen4exp_hparams);
    hp.indexer_kpool = 4;
    hp.indexer_top_k = 8;
    const tokens = [_]tokenizer_mod.TokenId{ 1, 2 };
    var pools: [8]i32 = undefined;
    var mask: [4]f32 = undefined;
    var tail: [6]i32 = undefined;
    var pool_pos: [8]i32 = undefined;
    try fillQwen4QsaInputs(&hp, 8, 3, &tokens, &pools, &mask, &tail, &pool_pos);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &pools);
    try std.testing.expectEqual(@as(i32, 8), tail[0]);
    try std.testing.expectEqual(@as(i32, 4), tail[3]);
    try std.testing.expectEqual(@as(i32, 9), tail[4]);
    try std.testing.expectEqual(@as(i32, 10), tail[5]);
    // Plane-major M-RoPE layout for n_pool=2: t=[0,4], y=[0,4], x=[0,4], z=[0,0].
    try std.testing.expectEqualSlices(i32, &.{ 0, 4, 0, 4, 0, 4, 0, 0 }, &pool_pos);
    try std.testing.expectEqual(@as(f32, 0.0), mask[0]);
    try std.testing.expectEqual(-std.math.inf(f32), mask[1]);
}

fn allocateGraphBuffers(allocator: std.mem.Allocator, buf_ctx: *buffer_context.BufferContext, cgraph: *const ggml.ggml_cgraph) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    var seen = std.AutoHashMap(*ggml.ggml_tensor_struct, void).init(scratch);

    var to_upload = std.ArrayList(*ggml.ggml_tensor_struct).empty;

    const n_leafs: usize = @intCast(cgraph.graph.n_leafs);
    const n_nodes: usize = @intCast(cgraph.graph.n_nodes);

    for (cgraph.graph.leafs[0..n_leafs]) |t| {
        if ((try seen.getOrPut(t)).found_existing) continue;
        try allocOne(scratch, buf_ctx, &to_upload, t);
    }

    for (cgraph.graph.nodes[0..n_nodes]) |t| {
        if ((try seen.getOrPut(t)).found_existing) continue;
        try allocOne(scratch, buf_ctx, &to_upload, t);

        for (t.src) |maybe_src| {
            if (maybe_src) |src_t| {
                if ((try seen.getOrPut(src_t)).found_existing) continue;
                try allocOne(scratch, buf_ctx, &to_upload, src_t);
            }
        }
    }

    // Batch-upload host-backed tensors (weights, small constants, etc.) across all devices.
    // This dramatically reduces transfer queue submit+wait overhead during model load.
    try buffer_context.uploadHostTensorsBatch(allocator, to_upload.items);

    // Batch-flush any deferred zero fills across all devices. This prevents huge
    // model-load slowdowns from per-tensor `vkCmdFillBuffer` + fence waits.
    try buffer_context.flushDeferredZerosAllDevices();
}

fn allocOne(
    allocator: std.mem.Allocator,
    buf_ctx: *buffer_context.BufferContext,
    to_upload: *std.ArrayList(*ggml.ggml_tensor_struct),
    t: *ggml.ggml_tensor_struct,
) !void {
    // Vendor Vulkan skips zero-element nodes during graph dispatch. They need no
    // backing buffer, and allocating one would turn a valid empty op into an OOM.
    if (t.dims[0] == 0 or t.dims[1] == 0 or t.dims[2] == 0 or t.dims[3] == 0) return;

    // Debug trace for weight tensor uploads
    const trace_alloc = env_compat.getenv("ZILLAMA_TRACE_ALLOC") != null;
    if (trace_alloc) {
        const name_ptr = &t.name;
        const name_slice = std.mem.sliceTo(name_ptr, 0);
        if (std.mem.indexOf(u8, name_slice, "norm") != null) {
            const has_data = t.data != null;
            const bytes: usize = @intCast(t.nbytes());
            std.debug.print("[ALLOC] '{s}': has_data={} bytes={} tensor_ptr={x}\n", .{ name_slice, has_data, bytes, @intFromPtr(t) });
            if (has_data) {
                // Print first 4 floats if F32
                if (t.type_ == .F32 and bytes >= 16) {
                    const data_ptr: [*]const f32 = @ptrCast(@alignCast(t.data.?));
                    std.debug.print("[ALLOC]   first 4 floats: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{ data_ptr[0], data_ptr[1], data_ptr[2], data_ptr[3] });
                }
            }
        }
    }

    if (t.data != null) {
        // Debug: read back to verify upload for first attn_norm.weight.
        // This requires an immediate upload, so keep it on the slow path when enabled.
        const trace_verify = env_compat.getenv("ZILLAMA_TRACE_VERIFY") != null;
        if (trace_verify) {
            const name_ptr = &t.name;
            const name_slice = std.mem.sliceTo(name_ptr, 0);
            if (std.mem.eql(u8, name_slice, "blk.0.attn_norm.weight")) {
                const buf = try buf_ctx.allocateAndUpload(t);

                // Read back first 16 bytes (4 floats) from GPU
                var readback: [16]u8 align(4) = undefined;
                const base_off: u64 = buf_ctx.getTensorOffset(t);
                vulkan_backend.buffer.bufferRead(buf, base_off, &readback, 16) catch |read_err| {
                    std.debug.print("[VERIFY] Failed to read back: {}\n", .{read_err});
                    return;
                };
                const floats: *const [4]f32 = @ptrCast(&readback);
                std.debug.print("[VERIFY] blk.0.attn_norm.weight GPU readback: [{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n", .{ floats[0], floats[1], floats[2], floats[3] });
                return;
            }
        }

        try allocateTensorBufferWithContext(buf_ctx, t);
        try to_upload.append(allocator, t);
    } else {
        try allocateTensorBufferWithContext(buf_ctx, t);
    }
}

fn allocateTensorBufferWithContext(buf_ctx: *buffer_context.BufferContext, t: *ggml.ggml_tensor_struct) !void {
    _ = buf_ctx.allocateForTensor(t) catch |err| {
        const name = std.mem.sliceTo(&t.name, 0);
        const stats = buf_ctx.getStats();
        std.log.err(
            "Vulkan tensor allocation failed: name='{s}' error={} bytes={} type={s} dims=[{},{},{},{}] already_allocated_bytes={} buffers={}",
            .{
                if (name.len == 0) "<unnamed>" else name,
                err,
                t.nbytes(),
                @tagName(t.type_),
                t.dims[0],
                t.dims[1],
                t.dims[2],
                t.dims[3],
                stats.total_allocated,
                stats.buffer_count,
            },
        );
        return err;
    };
}

fn readLogitsColumnF32(
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
    vocab: usize,
    col: usize,
) ![]f32 {
    // NOTE: `t_logits` may be either F32 or F16 depending on graph/build choices.
    // Read and convert to a CPU f32 slice for sampling.
    return readColumnF16OrF32AsF32(allocator, tensor, buf_ctx, vocab, col);
}

fn sampleFromLogits(scratch: *RuntimeScratch, allocator: std.mem.Allocator, logits: []const f32, opts: CliOptions, rng: std.Random) !tokenizer_mod.TokenId {

    // Greedy fallback if temperature is effectively 0.
    if (opts.temp <= 0.00001 or opts.top_k <= 1) {
        var best_i: usize = 0;
        var best_v: f32 = logits[0];
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        if (env_compat.getenv("ZILLAMA_DEBUG_DECODE_STEP") != null) {
            std.debug.print("DEBUG: sampled token_id={} logit_value={d:.4} (vocab_size={}) [DECODE STEP]\n", .{ best_i, best_v, logits.len });
        }

        // DEBUG: Show top 20 tokens by logit value
        if (env_compat.getenv("ZILLAMA_DEBUG_TOP_LOGITS") != null) {
            // Create array of (token_id, logit_value) pairs for top tokens
            var top_tokens: [20]struct { id: usize, val: f32 } = undefined;
            for (0..20) |i| {
                top_tokens[i] = .{ .id = 0, .val = -std.math.floatMax(f32) };
            }

            // Find top 20 tokens
            for (logits, 0..) |v, tok_id| {
                // Check if this value should be in top 20
                for (0..20) |j| {
                    if (v > top_tokens[j].val) {
                        // Shift down
                        var k: usize = 19;
                        while (k > j) : (k -= 1) {
                            top_tokens[k] = top_tokens[k - 1];
                        }
                        top_tokens[j] = .{ .id = tok_id, .val = v };
                        break;
                    }
                }
            }

            std.debug.print("DEBUG_TOP_LOGITS: Top 20 tokens:\n", .{});
            for (top_tokens, 0..) |t, i| {
                std.debug.print("  #{}: token[{}] = {d:.6}\n", .{ i + 1, t.id, t.val });
            }
        }

        if (best_i > std.math.maxInt(u32)) {
            return error.TokenIndexOverflow;
        }
        return @intCast(best_i);
    }

    // Top-k selection
    const k: usize = @min(@as(usize, @intCast(opts.top_k)), logits.len);
    const idxs = try scratch.ensureSampleIdxs(allocator, logits.len);
    for (idxs, 0..) |*dst, i| dst.* = i;

    // Partial sort (heap) to get top-k by logit.
    const Ctx = struct {
        logits: []const f32,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.logits[a] > ctx.logits[b];
        }
    };

    std.sort.heap(usize, idxs, Ctx{ .logits = logits }, Ctx.lessThan);

    const top = idxs[0..k];

    // Softmax over top-k with temperature.
    const probs = try scratch.ensureSampleProbs(allocator, k);

    var maxlog: f32 = -std.math.inf(f32);
    for (top, 0..) |id, i| {
        const v = logits[id] / opts.temp;
        if (v > maxlog) maxlog = v;
        probs[i] = v;
    }

    var sum: f32 = 0;
    for (probs) |*v| {
        v.* = @exp(v.* - maxlog);
        sum += v.*;
    }
    if (sum <= 0) {
        if (top[0] > std.math.maxInt(u32)) {
            return error.TokenIndexOverflow;
        }
        return @intCast(top[0]);
    }
    for (probs) |*v| v.* /= sum;

    // Top-p filter (on already sorted-by-logit candidates, which approximates sorting by prob).
    var cutoff: usize = k;
    if (opts.top_p > 0 and opts.top_p < 1) {
        var cum: f32 = 0;
        var j: usize = 0;
        while (j < k) : (j += 1) {
            cum += probs[j];
            if (cum >= opts.top_p) {
                cutoff = j + 1;
                break;
            }
        }
    }

    // Sample.
    const r = rng.float(f32);
    var acc: f32 = 0;
    var j: usize = 0;
    while (j < cutoff) : (j += 1) {
        acc += probs[j];
        if (r <= acc) {
            if (top[j] > std.math.maxInt(u32)) {
                return error.TokenIndexOverflow;
            }
            return @intCast(top[j]);
        }
    }

    if (top[cutoff - 1] > std.math.maxInt(u32)) {
        return error.TokenIndexOverflow;
    }
    return @intCast(top[cutoff - 1]);
}

fn cliTestArgmax(values: []const f32) usize {
    std.debug.assert(values.len != 0);

    var best_idx: usize = 0;
    var best_val = values[0];
    for (values[1..], 1..) |value, idx| {
        if (value > best_val) {
            best_val = value;
            best_idx = idx;
        }
    }

    return best_idx;
}

fn cliTestExpectSliceApproxEq(label: []const u8, actual: []const f32, expected: []const f32, tol: f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    var mismatch_index: ?usize = null;
    for (actual, expected, 0..) |got, want, idx| {
        if (@abs(got - want) > tol) {
            mismatch_index = idx;
            break;
        }
    }

    if (mismatch_index) |idx| {
        std.debug.print(
            "{s} mismatch at {}: expected={} actual={} tol={}\n",
            .{ label, idx, expected[idx], actual[idx], tol },
        );
        try std.testing.expectApproxEqAbs(expected[idx], actual[idx], tol);
    }
}

fn cliTestExpectArgmaxMatches(label: []const u8, actual: []const f32, expected: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    const expected_idx = cliTestArgmax(expected);
    const actual_idx = cliTestArgmax(actual);
    if (expected_idx != actual_idx) {
        std.debug.print(
            "{s} argmax mismatch: expected={} ({}) actual={} ({})\n",
            .{ label, expected_idx, expected[expected_idx], actual_idx, actual[actual_idx] },
        );
    }

    try std.testing.expectEqual(expected_idx, actual_idx);
}

const cliTestDeepSeekR1DefaultModelPath = "/home/bd/.ollama/models/blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d";

const CliTestKvKind = enum {
    k,
    v,
};

fn cliTestBufferContextForTensor(
    buf_ctx: *buffer_context.BufferContext,
    tensor: *ggml.ggml_tensor_struct,
) !*buffer_context.BufferContext {
    return resolveTensorBufferContext(buf_ctx, tensor);
}

fn cliTestExpectI32SliceEq(label: []const u8, actual: []const i32, expected: []const i32) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    var mismatch_index: ?usize = null;
    for (actual, expected, 0..) |got, want, idx| {
        if (got != want) {
            mismatch_index = idx;
            break;
        }
    }

    if (mismatch_index) |idx| {
        std.debug.print(
            "{s} mismatch at {}: expected={} actual={}\n",
            .{ label, idx, expected[idx], actual[idx] },
        );
        try std.testing.expectEqual(expected[idx], actual[idx]);
    }
}

fn cliTestReadTensorI32(
    allocator: std.mem.Allocator,
    tensor: *ggml.ggml_tensor_struct,
    buf_ctx: *buffer_context.BufferContext,
    count: usize,
) ![]i32 {
    const owner_ctx = try cliTestBufferContextForTensor(buf_ctx, tensor);
    const buf = owner_ctx.getTensorBuffer(tensor) orelse return Error.BufferNotFound;
    const start: u64 = owner_ctx.getTensorOffset(tensor) + @as(u64, @intCast(tensor.view_offs));

    const out = try allocator.alloc(i32, count);
    errdefer allocator.free(out);

    try vulkan_backend.buffer.bufferRead(
        buf,
        start,
        @ptrCast(std.mem.sliceAsBytes(out).ptr),
        @as(u64, @intCast(count * @sizeOf(i32))),
    );

    return out;
}

fn cliTestReadKvCachePrefix(
    allocator: std.mem.Allocator,
    cache: *const kv_cache_mod.KvCache,
    buf_ctx: *buffer_context.BufferContext,
    layer_idx: usize,
    positions: usize,
    kind: CliTestKvKind,
) ![]f32 {
    std.debug.assert(layer_idx < cache.n_layer);

    const tensor = switch (kind) {
        .k => cache.k[layer_idx],
        .v => cache.v[layer_idx],
    };
    const rows_per_pos: usize = @intCast(cache.head_dim * cache.n_head_kv);

    std.debug.assert(tensor.dims[1] >= @as(i64, @intCast(positions)));

    const out = try allocator.alloc(f32, rows_per_pos * positions);
    errdefer allocator.free(out);

    const owner_ctx = try cliTestBufferContextForTensor(buf_ctx, tensor);

    for (0..positions) |pos| {
        const column = try readColumnF16OrF32AsF32(allocator, tensor, owner_ctx, rows_per_pos, pos);
        @memcpy(out[pos * rows_per_pos ..][0..rows_per_pos], column);
        allocator.free(column);
    }

    return out;
}

fn cliTestTensorElementCount(tensor: *const ggml.ggml_tensor_struct) usize {
    return @intCast(tensor.dims[0] * tensor.dims[1] * tensor.dims[2] * tensor.dims[3]);
}

const SyntheticQwen3NextRuntimeFixture = struct {
    model_ctx: *ggml.ggml_context,
    owned_tensor_data: std.ArrayList([]f32),
    layers: []llama.llama_layer_struct,
    loaded: model_loader_gguf.LoadedGgufModel,
    hparams: llama.llama_hparams,
    cparams: llama.llama_cparams,

    fn attachConstF32(
        self: *SyntheticQwen3NextRuntimeFixture,
        allocator: std.mem.Allocator,
        tensor: *ggml.ggml_tensor_struct,
        value: f32,
    ) !void {
        const count = cliTestTensorElementCount(tensor);
        const data = try allocator.alloc(f32, count);
        for (data) |*dst| dst.* = value;
        tensor.data = @ptrCast(data.ptr);
        try self.owned_tensor_data.append(allocator, data);
    }

    fn attachPatternF32(
        self: *SyntheticQwen3NextRuntimeFixture,
        allocator: std.mem.Allocator,
        tensor: *ggml.ggml_tensor_struct,
        base: f32,
        step: f32,
    ) !void {
        const pattern = [_]f32{ -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75 };

        const count = cliTestTensorElementCount(tensor);
        const data = try allocator.alloc(f32, count);
        for (data, 0..) |*dst, i| {
            dst.* = base + step * pattern[i % pattern.len];
        }

        tensor.data = @ptrCast(data.ptr);
        try self.owned_tensor_data.append(allocator, data);
    }

    fn init(allocator: std.mem.Allocator) !SyntheticQwen3NextRuntimeFixture {
        const model_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 32 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
        errdefer ggml.ggml_free(model_ctx);

        var fixture = SyntheticQwen3NextRuntimeFixture{
            .model_ctx = model_ctx,
            .owned_tensor_data = std.ArrayList([]f32).empty,
            .layers = &[_]llama.llama_layer_struct{},
            .loaded = undefined,
            .hparams = std.mem.zeroes(llama.llama_hparams),
            .cparams = undefined,
        };
        errdefer fixture.deinit(allocator);

        fixture.hparams.n_layer = 1;
        fixture.hparams.n_embd = 8;
        fixture.hparams.n_head_arr[0] = 1;
        fixture.hparams.n_head_kv_arr[0] = 1;
        fixture.hparams.n_embd_head_k = 4;
        fixture.hparams.n_embd_head_v = 4;
        fixture.hparams.n_rot = 4;
        fixture.hparams.f_norm_rms_eps = 1e-6;
        fixture.hparams.f_norm_eps = 1e-5;
        fixture.hparams.recurrent_layer_arr[0] = true;
        fixture.hparams.ssm_d_conv = 2;
        fixture.hparams.ssm_d_inner = 4;
        fixture.hparams.ssm_d_state = 4;
        fixture.hparams.ssm_n_group = 1;
        fixture.hparams.ssm_dt_rank = 1;

        fixture.cparams = .{
            .n_ctx = 8,
            .n_ctx_seq = 8,
            .n_batch = 0,
            .n_ubatch = 0,
            .n_seq_max = 0,
            .n_threads = 0,
            .n_threads_batch = 0,
            .rope_freq_base = 10000.0,
            .rope_freq_scale = 1.0,
            .n_ctx_orig_yarn = 0,
            .yarn_ext_factor = 0.0,
            .yarn_attn_factor = 0.0,
            .yarn_beta_fast = 0.0,
            .yarn_beta_slow = 0.0,
            .embeddings = false,
            .causal_attn = true,
            .offload_kqv = false,
            .flash_attn = false,
            .no_perf = false,
            .warmup = false,
            .op_offload = false,
            .kv_unified = false,
            .pooling_type = .LLAMA_POOLING_TYPE_NONE,
            .cb_eval = null,
            .cb_eval_user_data = undefined,
        };

        const vocab: i64 = 16;
        const d_inner: i64 = @intCast(fixture.hparams.ssm_d_inner);
        const head_k_dim: i64 = @intCast(fixture.hparams.ssm_d_state);
        const num_k_heads: i64 = @intCast(fixture.hparams.ssm_n_group);
        const num_v_heads: i64 = @intCast(fixture.hparams.ssm_dt_rank);
        const head_v_dim: i64 = @divExact(d_inner, num_v_heads);
        const qkvz_dim: i64 = 2 * head_k_dim + 2 * head_v_dim * @divExact(num_v_heads, num_k_heads);
        const beta_alpha_dim: i64 = 2 * @divExact(num_v_heads, num_k_heads);
        const conv_channels: i64 = d_inner + 2 * num_k_heads * head_k_dim;
        const ff: i64 = 12;

        const tok_embd = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), vocab);
        const attn_norm = ggml.ggml_new_tensor_1d(model_ctx, .F32, @intCast(fixture.hparams.n_embd));
        const attn_post_norm = ggml.ggml_new_tensor_1d(model_ctx, .F32, @intCast(fixture.hparams.n_embd));
        const ssm_in = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), qkvz_dim * num_k_heads);
        const ssm_beta_alpha = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), beta_alpha_dim * num_k_heads);
        const ssm_dt = ggml.ggml_new_tensor_1d(model_ctx, .F32, num_v_heads);
        const ssm_a = ggml.ggml_new_tensor_1d(model_ctx, .F32, num_v_heads);
        const ssm_conv1d = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.ssm_d_conv), conv_channels);
        const ssm_norm = ggml.ggml_new_tensor_1d(model_ctx, .F32, head_v_dim);
        const ssm_out = ggml.ggml_new_tensor_2d(model_ctx, .F32, head_v_dim * num_v_heads, @intCast(fixture.hparams.n_embd));
        const ffn_up = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), ff);
        const ffn_gate = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), ff);
        const ffn_down = ggml.ggml_new_tensor_2d(model_ctx, .F32, ff, @intCast(fixture.hparams.n_embd));
        const out_norm = ggml.ggml_new_tensor_1d(model_ctx, .F32, @intCast(fixture.hparams.n_embd));
        const out = ggml.ggml_new_tensor_2d(model_ctx, .F32, @intCast(fixture.hparams.n_embd), vocab);

        try fixture.attachPatternF32(allocator, tok_embd, 0.02, 0.03);
        try fixture.attachConstF32(allocator, attn_norm, 1.0);
        try fixture.attachConstF32(allocator, attn_post_norm, 0.95);
        try fixture.attachPatternF32(allocator, ssm_in, 0.01, 0.02);
        try fixture.attachPatternF32(allocator, ssm_beta_alpha, -0.04, 0.025);
        try fixture.attachConstF32(allocator, ssm_dt, 0.2);
        try fixture.attachConstF32(allocator, ssm_a, 0.15);
        try fixture.attachPatternF32(allocator, ssm_conv1d, 0.01, 0.015);
        try fixture.attachConstF32(allocator, ssm_norm, 1.0);
        try fixture.attachPatternF32(allocator, ssm_out, -0.03, 0.02);
        try fixture.attachPatternF32(allocator, ffn_up, 0.015, 0.02);
        try fixture.attachPatternF32(allocator, ffn_gate, -0.02, 0.015);
        try fixture.attachPatternF32(allocator, ffn_down, 0.03, 0.012);
        try fixture.attachConstF32(allocator, out_norm, 1.0);
        try fixture.attachPatternF32(allocator, out, -0.025, 0.02);

        fixture.layers = try allocator.alloc(llama.llama_layer_struct, 1);
        fixture.layers[0] = std.mem.zeroes(llama.llama_layer_struct);
        fixture.layers[0].attn_norm = attn_norm;
        fixture.layers[0].attn_post_norm = attn_post_norm;
        fixture.layers[0].ssm_in = ssm_in;
        fixture.layers[0].ssm_beta_alpha = ssm_beta_alpha;
        fixture.layers[0].ssm_dt = ssm_dt;
        fixture.layers[0].ssm_a = ssm_a;
        fixture.layers[0].ssm_conv1d = ssm_conv1d;
        fixture.layers[0].ssm_norm = ssm_norm;
        fixture.layers[0].ssm_out = ssm_out;
        fixture.layers[0].ffn_up = ffn_up;
        fixture.layers[0].ffn_gate = ffn_gate;
        fixture.layers[0].ffn_down = ffn_down;

        var model: llama.llama_model_repr = undefined;
        model.arch = .LLM_ARCH_QWEN3NEXT;
        model.type = 0;
        model.name = null;
        model.tok_embd = tok_embd;
        model.type_embd = null;
        model.pos_embd = null;
        model.tok_norm = null;
        model.tok_norm_b = null;
        model.output_norm = out_norm;
        model.output_norm_b = null;
        model.layers = fixture.layers;
        model.output_b = null;
        model.output_norm_enc = null;
        model.output = out;

        fixture.loaded = .{
            .allocator = allocator,
            .gguf_ctx = undefined,
            .tensor_ctx = model_ctx,
            .model = model,
            .layers = fixture.layers,
            .hparams = fixture.hparams,
        };

        return fixture;
    }

    fn deinit(self: *SyntheticQwen3NextRuntimeFixture, allocator: std.mem.Allocator) void {
        for (self.owned_tensor_data.items) |buf| allocator.free(buf);
        self.owned_tensor_data.deinit(allocator);
        if (self.layers.len != 0) allocator.free(self.layers);
        ggml.ggml_free(self.model_ctx);
        self.* = undefined;
    }
};

test "cli: qwen3next recurrent runtime matches across prefill and replay" {
    const allocator = std.testing.allocator;

    var fixture = try SyntheticQwen3NextRuntimeFixture.init(allocator);
    defer fixture.deinit(allocator);

    vk_instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer vk_instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    defer buffer_context.deinitGlobalContext(allocator);

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (buffer_context.getGlobalContext() == null) {
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    if (!buffer_context.setActiveDevice(dev.idx)) return error.SkipZigTest;

    if (!backend_mod.deviceSupportsOp(0, .ssm_conv) or !backend_mod.deviceSupportsOp(0, .ssm_scan)) {
        return error.SkipZigTest;
    }

    const prompt_tokens = [_]tokenizer_mod.TokenId{ 1, 5 };
    const decode_token: tokenizer_mod.TokenId = 7;

    var cparams_seq = fixture.cparams;
    const seq_prompt_logits = blk: {
        var runner_seq = try ModelRunner.init(allocator, &fixture.loaded, fixture.hparams, &cparams_seq);
        defer runner_seq.deinit(allocator);
        runner_seq.bindInputPointers();

        const logits0 = try runner_seq.evalToken(allocator, prompt_tokens[0], 0);
        allocator.free(logits0);

        const logits1 = try runner_seq.evalToken(allocator, prompt_tokens[1], 1);

        try std.testing.expect(runner_seq.rs_cache != null);
        try std.testing.expect(runner_seq.rs_copy_buf != null);
        try std.testing.expectEqual(@as(u32, 0), runner_seq.rs_cache.?.head);
        try std.testing.expectEqual(@as(i32, 0), runner_seq.rs_copy_buf.?[0]);

        const decode_logits = try runner_seq.evalToken(allocator, decode_token, 2);

        break :blk .{
            .prompt_logits = logits1,
            .decode_logits = decode_logits,
        };
    };
    defer allocator.free(seq_prompt_logits.prompt_logits);
    defer allocator.free(seq_prompt_logits.decode_logits);

    var cparams_batch = fixture.cparams;
    var runner_batch = try ModelRunner.init(allocator, &fixture.loaded, fixture.hparams, &cparams_batch);
    defer runner_batch.deinit(allocator);
    runner_batch.bindInputPointers();

    const prefill_variant = try runner_batch.getOrBuildPrefillVariant(allocator, prompt_tokens.len);
    try std.testing.expect(prefill_variant.rs_copy_buf != null);
    try std.testing.expect(prefill_variant.res.t_rs_copy != null);

    const batch_prompt_logits = try runner_batch.evalBatch(allocator, prompt_tokens[0..], 0);
    defer allocator.free(batch_prompt_logits);
    try std.testing.expectEqual(@as(u32, 0), runner_batch.rs_cache.?.head);
    try std.testing.expectEqual(@as(i32, 0), runner_batch.rs_copy_buf.?[0]);

    try cliTestExpectSliceApproxEq("qwen3next recurrent prompt logits", batch_prompt_logits, seq_prompt_logits.prompt_logits, 0.08);
    try cliTestExpectArgmaxMatches("qwen3next recurrent prompt logits", batch_prompt_logits, seq_prompt_logits.prompt_logits);

    const batch_decode_logits = try runner_batch.evalToken(allocator, decode_token, 2);
    defer allocator.free(batch_decode_logits);

    try std.testing.expect(runner_batch.rs_cache != null);
    try std.testing.expect(runner_batch.rs_copy_buf != null);
    try std.testing.expectEqual(@as(u32, 0), runner_batch.rs_cache.?.head);
    try std.testing.expectEqual(@as(i32, 0), runner_batch.rs_copy_buf.?[0]);

    try cliTestExpectSliceApproxEq("qwen3next recurrent decode logits after prefill", batch_decode_logits, seq_prompt_logits.decode_logits, 0.08);
    try cliTestExpectArgmaxMatches("qwen3next recurrent decode logits after prefill", batch_decode_logits, seq_prompt_logits.decode_logits);

    try runner_batch.resetAndReplayTokens(allocator, prompt_tokens[0..]);

    try std.testing.expect(runner_batch.rs_cache != null);
    try std.testing.expect(runner_batch.rs_copy_buf != null);
    try std.testing.expectEqual(@as(u32, 0), runner_batch.rs_cache.?.head);
    try std.testing.expectEqual(@as(i32, 0), runner_batch.rs_copy_buf.?[0]);

    const replay_decode_logits = try runner_batch.evalToken(allocator, decode_token, 2);
    defer allocator.free(replay_decode_logits);

    try cliTestExpectSliceApproxEq("qwen3next recurrent decode logits after replay", replay_decode_logits, seq_prompt_logits.decode_logits, 0.08);
    try cliTestExpectArgmaxMatches("qwen3next recurrent decode logits after replay", replay_decode_logits, seq_prompt_logits.decode_logits);
}

test "cli: deepseek r1 real model keeps uploads, logits, and kv cache consistent across seq, prefill, and replay" {
    const allocator = std.testing.allocator;

    const explicit_model_path = env_compat.getenv("ZILLAMA_TEST_MODEL_PATH");
    if (!envBoolValue("ZILLAMA_ENABLE_REAL_MODEL_E2E", false) and explicit_model_path == null) {
        return error.SkipZigTest;
    }

    const model_path = explicit_model_path orelse cliTestDeepSeekR1DefaultModelPath;
    const probe = try std.Io.Dir.openFileAbsolute(std.testing.io, model_path, .{});
    probe.close(std.testing.io);

    var loaded = try model_loader_gguf.load(allocator, model_path);
    defer loaded.deinit();

    var tok = try tokenizer_mod.Tokenizer.init(allocator, &loaded.gguf_ctx);
    defer tok.deinit();

    const prompt_tokens_raw = try tok.encode(allocator, "What is 2+2?");
    defer allocator.free(prompt_tokens_raw);

    var prompt_tokens_with_bos = try maybePrependBos(allocator, &tok, prompt_tokens_raw);
    defer if (prompt_tokens_with_bos.ptr != prompt_tokens_raw.ptr) allocator.free(prompt_tokens_with_bos);

    const prompt_len: usize = @min(prompt_tokens_with_bos.len, 6);
    const prompt_tokens = prompt_tokens_with_bos[0..prompt_len];
    if (prompt_tokens.len < 3) return error.SkipZigTest;

    const prompt_start_pos: i32 = 0;
    const prompt_positions_to_check = prompt_tokens.len;
    const decode_positions_to_check = prompt_tokens.len + 1;

    const hparams = try buildHparamsForLoaded(&loaded);
    var cparams_template = buildCparams(&loaded.gguf_ctx);
    const required_ctx: u32 = @intCast(prompt_tokens.len + 2);
    const test_ctx: u32 = if (required_ctx < 32) 32 else required_ctx;
    cparams_template.n_ctx = test_ctx;
    cparams_template.n_ctx_seq = test_ctx;
    cparams_template.n_batch = test_ctx;
    cparams_template.n_ubatch = test_ctx;
    cparams_template.n_seq_max = 1;

    vk_instance.instanceInit(allocator) catch return error.SkipZigTest;
    defer vk_instance.instanceDeinit();

    _ = backend_mod.getRegistry(allocator) catch return error.SkipZigTest;
    defer backend_mod.deinitRegistry();

    defer buffer_context.deinitGlobalContext(allocator);

    const dev = device_init.getDevice(allocator, 0) catch return error.SkipZigTest;
    if (buffer_context.getGlobalContext() == null) {
        buffer_context.initGlobalContext(allocator, dev) catch return error.SkipZigTest;
    }
    if (!buffer_context.setActiveDevice(dev.idx)) return error.SkipZigTest;

    const seq_state = blk: {
        var runner_seq = try ModelRunner.init(allocator, &loaded, hparams, &cparams_template);
        defer runner_seq.deinit(allocator);
        runner_seq.bindInputPointers();

        try std.testing.expect(runner_seq.rs_cache == null);
        try std.testing.expect(runner_seq.kv_cache.n_layer > 0);

        var selected_layers: [3]usize = undefined;
        var selected_layer_count: usize = 0;
        selected_layers[selected_layer_count] = 0;
        selected_layer_count += 1;

        const last_layer = runner_seq.kv_cache.n_layer - 1;
        const mid_layer = runner_seq.kv_cache.n_layer / 2;
        if (mid_layer != 0 and mid_layer != last_layer) {
            selected_layers[selected_layer_count] = mid_layer;
            selected_layer_count += 1;
        }
        if (last_layer != 0 and last_layer != mid_layer) {
            selected_layers[selected_layer_count] = last_layer;
            selected_layer_count += 1;
        }

        var last_prompt_logits: ?[]f32 = null;
        defer if (last_prompt_logits) |logits| allocator.free(logits);

        for (prompt_tokens, 0..) |token, pos_idx| {
            const logits = try runner_seq.evalToken(allocator, token, prompt_start_pos + @as(i32, @intCast(pos_idx)));
            if (last_prompt_logits) |prev| allocator.free(prev);
            last_prompt_logits = logits;
        }

        const prompt_logits = last_prompt_logits.?;
        last_prompt_logits = null;
        errdefer allocator.free(prompt_logits);

        const next_token_idx = cliTestArgmax(prompt_logits);
        const next_token: tokenizer_mod.TokenId = @intCast(next_token_idx);

        var prefill_k: [3][]f32 = undefined;
        var prefill_v: [3][]f32 = undefined;
        var prefill_allocated: usize = 0;
        errdefer {
            while (prefill_allocated > 0) : (prefill_allocated -= 1) {
                allocator.free(prefill_k[prefill_allocated - 1]);
                allocator.free(prefill_v[prefill_allocated - 1]);
            }
        }
        for (selected_layers[0..selected_layer_count], 0..) |layer_idx, layer_slot| {
            const k_prefix = try cliTestReadKvCachePrefix(allocator, &runner_seq.kv_cache, runner_seq.buf_ctx, layer_idx, prompt_positions_to_check, .k);
            const v_prefix = cliTestReadKvCachePrefix(allocator, &runner_seq.kv_cache, runner_seq.buf_ctx, layer_idx, prompt_positions_to_check, .v) catch |err| {
                allocator.free(k_prefix);
                return err;
            };
            prefill_k[layer_slot] = k_prefix;
            prefill_v[layer_slot] = v_prefix;
            prefill_allocated += 1;
        }

        const decode_logits = try runner_seq.evalToken(allocator, next_token, prompt_start_pos + @as(i32, @intCast(prompt_tokens.len)));
        errdefer allocator.free(decode_logits);

        var decode_k: [3][]f32 = undefined;
        var decode_v: [3][]f32 = undefined;
        var decode_allocated: usize = 0;
        errdefer {
            while (decode_allocated > 0) : (decode_allocated -= 1) {
                allocator.free(decode_k[decode_allocated - 1]);
                allocator.free(decode_v[decode_allocated - 1]);
            }
        }
        for (selected_layers[0..selected_layer_count], 0..) |layer_idx, layer_slot| {
            const k_prefix = try cliTestReadKvCachePrefix(allocator, &runner_seq.kv_cache, runner_seq.buf_ctx, layer_idx, decode_positions_to_check, .k);
            const v_prefix = cliTestReadKvCachePrefix(allocator, &runner_seq.kv_cache, runner_seq.buf_ctx, layer_idx, decode_positions_to_check, .v) catch |err| {
                allocator.free(k_prefix);
                return err;
            };
            decode_k[layer_slot] = k_prefix;
            decode_v[layer_slot] = v_prefix;
            decode_allocated += 1;
        }

        break :blk .{
            .selected_layers = selected_layers,
            .selected_layer_count = selected_layer_count,
            .next_token = next_token,
            .prompt_logits = prompt_logits,
            .decode_logits = decode_logits,
            .prefill_k = prefill_k,
            .prefill_v = prefill_v,
            .decode_k = decode_k,
            .decode_v = decode_v,
        };
    };
    defer allocator.free(seq_state.prompt_logits);
    defer allocator.free(seq_state.decode_logits);
    defer {
        for (0..seq_state.selected_layer_count) |i| {
            allocator.free(seq_state.prefill_k[i]);
            allocator.free(seq_state.prefill_v[i]);
            allocator.free(seq_state.decode_k[i]);
            allocator.free(seq_state.decode_v[i]);
        }
    }

    const expected_tokens = try allocator.alloc(i32, prompt_tokens.len);
    defer allocator.free(expected_tokens);
    const expected_positions = try allocator.alloc(i32, prompt_tokens.len);
    defer allocator.free(expected_positions);
    for (prompt_tokens, 0..) |token, idx| {
        expected_tokens[idx] = @intCast(token);
        expected_positions[idx] = prompt_start_pos + @as(i32, @intCast(idx));
    }

    var cparams_batch = cparams_template;
    var runner_batch = try ModelRunner.init(allocator, &loaded, hparams, &cparams_batch);
    defer runner_batch.deinit(allocator);
    runner_batch.bindInputPointers();

    try std.testing.expect(runner_batch.rs_cache == null);

    const prefill_variant = try runner_batch.getOrBuildPrefillVariant(allocator, prompt_tokens.len);
    try std.testing.expect(prefill_variant.res.t_tokens != null);
    try std.testing.expect(prefill_variant.res.t_pos != null);

    const batch_prompt_logits = try runner_batch.evalBatch(allocator, prompt_tokens, prompt_start_pos);
    defer allocator.free(batch_prompt_logits);

    const uploaded_tokens = try cliTestReadTensorI32(allocator, prefill_variant.res.t_tokens.?, runner_batch.buf_ctx, prompt_tokens.len);
    defer allocator.free(uploaded_tokens);
    const uploaded_positions = try cliTestReadTensorI32(allocator, prefill_variant.res.t_pos.?, runner_batch.buf_ctx, prompt_tokens.len);
    defer allocator.free(uploaded_positions);

    try cliTestExpectI32SliceEq("deepseek r1 prefill token upload", uploaded_tokens, expected_tokens);
    try cliTestExpectI32SliceEq("deepseek r1 prefill position upload", uploaded_positions, expected_positions);

    for (seq_state.selected_layers[0..seq_state.selected_layer_count], 0..) |layer_idx, layer_slot| {
        const batch_prefill_k = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, prompt_positions_to_check, .k);
        defer allocator.free(batch_prefill_k);
        const batch_prefill_v = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, prompt_positions_to_check, .v);
        defer allocator.free(batch_prefill_v);

        var label_buf: [96]u8 = undefined;
        const k_label = try std.fmt.bufPrint(&label_buf, "deepseek r1 prefill k-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(k_label, batch_prefill_k, seq_state.prefill_k[layer_slot], 0.08);

        var v_label_buf: [96]u8 = undefined;
        const v_label = try std.fmt.bufPrint(&v_label_buf, "deepseek r1 prefill v-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(v_label, batch_prefill_v, seq_state.prefill_v[layer_slot], 0.08);
    }

    try cliTestExpectSliceApproxEq("deepseek r1 prompt logits", batch_prompt_logits, seq_state.prompt_logits, 0.12);
    try cliTestExpectArgmaxMatches("deepseek r1 prompt logits", batch_prompt_logits, seq_state.prompt_logits);

    const batch_decode_logits = try runner_batch.evalToken(allocator, seq_state.next_token, prompt_start_pos + @as(i32, @intCast(prompt_tokens.len)));
    defer allocator.free(batch_decode_logits);

    for (seq_state.selected_layers[0..seq_state.selected_layer_count], 0..) |layer_idx, layer_slot| {
        const batch_decode_k = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, decode_positions_to_check, .k);
        defer allocator.free(batch_decode_k);
        const batch_decode_v = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, decode_positions_to_check, .v);
        defer allocator.free(batch_decode_v);

        var label_buf: [96]u8 = undefined;
        const k_label = try std.fmt.bufPrint(&label_buf, "deepseek r1 decode k-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(k_label, batch_decode_k, seq_state.decode_k[layer_slot], 0.08);

        var v_label_buf: [96]u8 = undefined;
        const v_label = try std.fmt.bufPrint(&v_label_buf, "deepseek r1 decode v-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(v_label, batch_decode_v, seq_state.decode_v[layer_slot], 0.08);
    }

    try cliTestExpectSliceApproxEq("deepseek r1 decode logits after prefill", batch_decode_logits, seq_state.decode_logits, 0.12);
    try cliTestExpectArgmaxMatches("deepseek r1 decode logits after prefill", batch_decode_logits, seq_state.decode_logits);

    try runner_batch.resetAndReplayTokens(allocator, prompt_tokens);

    try std.testing.expect(runner_batch.rs_cache == null);

    for (seq_state.selected_layers[0..seq_state.selected_layer_count], 0..) |layer_idx, layer_slot| {
        const replay_prefill_k = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, prompt_positions_to_check, .k);
        defer allocator.free(replay_prefill_k);
        const replay_prefill_v = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, prompt_positions_to_check, .v);
        defer allocator.free(replay_prefill_v);

        var label_buf: [96]u8 = undefined;
        const k_label = try std.fmt.bufPrint(&label_buf, "deepseek r1 replay k-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(k_label, replay_prefill_k, seq_state.prefill_k[layer_slot], 0.08);

        var v_label_buf: [96]u8 = undefined;
        const v_label = try std.fmt.bufPrint(&v_label_buf, "deepseek r1 replay v-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(v_label, replay_prefill_v, seq_state.prefill_v[layer_slot], 0.08);
    }

    const replay_decode_logits = try runner_batch.evalToken(allocator, seq_state.next_token, prompt_start_pos + @as(i32, @intCast(prompt_tokens.len)));
    defer allocator.free(replay_decode_logits);

    for (seq_state.selected_layers[0..seq_state.selected_layer_count], 0..) |layer_idx, layer_slot| {
        const replay_decode_k = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, decode_positions_to_check, .k);
        defer allocator.free(replay_decode_k);
        const replay_decode_v = try cliTestReadKvCachePrefix(allocator, &runner_batch.kv_cache, runner_batch.buf_ctx, layer_idx, decode_positions_to_check, .v);
        defer allocator.free(replay_decode_v);

        var label_buf: [96]u8 = undefined;
        const k_label = try std.fmt.bufPrint(&label_buf, "deepseek r1 replay decode k-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(k_label, replay_decode_k, seq_state.decode_k[layer_slot], 0.08);

        var v_label_buf: [96]u8 = undefined;
        const v_label = try std.fmt.bufPrint(&v_label_buf, "deepseek r1 replay decode v-cache layer {}", .{layer_idx});
        try cliTestExpectSliceApproxEq(v_label, replay_decode_v, seq_state.decode_v[layer_slot], 0.08);
    }

    try cliTestExpectSliceApproxEq("deepseek r1 decode logits after replay", replay_decode_logits, seq_state.decode_logits, 0.12);
    try cliTestExpectArgmaxMatches("deepseek r1 decode logits after replay", replay_decode_logits, seq_state.decode_logits);
}
