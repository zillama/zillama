const std = @import("std");
const ggml = @import("ggml");
const ggml_backend = ggml.backend;
const vulkan_backend = ggml.backends.vulkan;
const vk_context = ggml.backends.vulkan.context;
const gguf = @import("gguf.zig");
const model_loader_gguf = @import("model_loader_gguf.zig");
const cli = @import("cli.zig");
const env_compat = @import("env_compat.zig");
const io_compat = @import("io_compat.zig");

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn argSlice(arg: [:0]const u8) []const u8 {
    return arg[0..arg.len];
}

fn setEnvBestEffort(allocator: std.mem.Allocator, name: []const u8, value: []const u8) void {
    const name_z = allocator.dupeSentinel(u8, name, 0) catch |err| {
        std.log.warn("failed to allocate env var name '{s}': {}", .{ name, err });
        return;
    };
    defer allocator.free(name_z);

    const value_z = allocator.dupeSentinel(u8, value, 0) catch |err| {
        std.log.warn("failed to allocate env var value for '{s}': {}", .{ name, err });
        return;
    };
    defer allocator.free(value_z);

    _ = setenv(name_z.ptr, value_z.ptr, 1);
}

const OwnedArgs = struct {
    arena: std.heap.ArenaAllocator,
    args: []const [:0]const u8,

    fn deinit(self: *OwnedArgs) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub fn main(init: std.process.Init) !void {
    // Initialize allocator
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    io_compat.set(init.io);

    // The Vulkan backend uses process-global buffer contexts; tear them down on exit
    // so the debug allocator doesn't report Vulkan buffer metadata as leaks.
    defer ggml.backends.vulkan.buffer_context.deinitGlobalContext(allocator);

    // Lightweight CLI parsing (kept intentionally minimal).
    var owned_args = try collectArgs(allocator, init.minimal.args);
    defer owned_args.deinit();
    const args = owned_args.args;

    if (args.len >= 2 and (std.mem.eql(u8, argSlice(args[1]), "--help") or std.mem.eql(u8, argSlice(args[1]), "-h"))) {
        printHelp(argSlice(args[0]));
        return;
    }

    if (args.len >= 2 and std.mem.eql(u8, argSlice(args[1]), "gguf-inspect")) {
        const model_path = try parseFlagValue(args, "--model");
        try cmdGgufInspect(allocator, model_path);
        return;
    }

    if (args.len >= 2 and std.mem.eql(u8, argSlice(args[1]), "load")) {
        const model_path = try parseFlagValue(args, "--model");
        const shards = try parseShardFlags(allocator, args);
        defer if (shards.len != 0) allocator.free(shards);
        try cmdLoad(allocator, model_path, shards);
        return;
    }

    if (args.len >= 2 and std.mem.eql(u8, argSlice(args[1]), "cli")) {
        const model_path = try parseFlagValue(args, "--model");

        const prompt = parseFlagValueOptional(args, "--prompt");
        const interactive = hasFlag(args, "--interactive");
        const chat = hasFlag(args, "--chat");
        const chatml = hasFlag(args, "--chatml");
        const no_chat = hasFlag(args, "--no-chat");
        const dump_tokens = hasFlag(args, "--dump-tokens");
        const verbose = hasFlag(args, "--verbose");
        const shards = try parseShardFlags(allocator, args);
        defer if (shards.len != 0) allocator.free(shards);

        const n_predict = parseFlagU32Optional(args, "--n-predict") orelse 64;
        const top_k = parseFlagU32Optional(args, "--top-k") orelse 40;
        const seed = parseFlagU64Optional(args, "--seed") orelse 0;

        const temp = parseFlagF32Optional(args, "--temp") orelse 0.8;
        const top_p = parseFlagF32Optional(args, "--top-p") orelse 0.95;

        const n_ctx_flag = parseFlagU32Optional(args, "--n-ctx");
        const n_ctx_env: ?u32 = blk: {
            const env_val = env_compat.getenv("ZILLAMA_N_CTX") orelse break :blk null;
            break :blk std.fmt.parseInt(u32, env_val, 10) catch |err| {
                std.log.warn("ignoring invalid ZILLAMA_N_CTX='{s}': {}", .{ env_val, err });
                break :blk null;
            };
        };

        // Default to a conservative cap to avoid VRAM blowups on large-context models.
        // `--n-ctx 0` explicitly disables the cap (use model default).
        const n_ctx: ?u32 = if (n_ctx_flag) |v|
            (if (v == 0) null else v)
        else if (n_ctx_env) |v|
            (if (v == 0) null else v)
        else
            4096;

        const prefill_max_tokens_u32 = parseFlagU32Optional(args, "--prefill-max-tokens") orelse blk: {
            const env_val = env_compat.getenv("ZILLAMA_PREFILL_MAX_TOKENS") orelse break :blk 512;
            break :blk std.fmt.parseInt(u32, env_val, 10) catch |err| {
                std.log.warn("ignoring invalid ZILLAMA_PREFILL_MAX_TOKENS='{s}': {} (using 512)", .{ env_val, err });
                break :blk 512;
            };
        };
        const prefill_max_tokens: usize = @max(@as(usize, 1), @as(usize, @intCast(prefill_max_tokens_u32)));

        try cli.run(allocator, model_path, .{
            .shards = shards,
            .prompt = prompt,
            .interactive = interactive,
            .chat = chat,
            .no_chat = no_chat,
            .chatml = chatml,
            .n_predict = n_predict,
            .n_ctx = n_ctx,
            .temp = temp,
            .top_k = top_k,
            .top_p = top_p,
            .seed = seed,
            .prefill_max_tokens = prefill_max_tokens,
            .dump_tokens = dump_tokens,
            .verbose = verbose,
        });
        return;
    }

    // Default behavior remains the Vulkan validation harness.
    var vulkan_autotune: bool = false;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, argSlice(arg), "--vulkan-autotune")) {
            vulkan_autotune = true;
        }
    }

    // `--vulkan-autotune` is implemented by setting an env var so it works
    // even when this binary is just a thin wrapper around the ggml Vulkan backend.
    if (vulkan_autotune) {
        // Best-effort: if this fails, we simply keep defaults.
        setEnvBestEffort(allocator, "GGML_VK_AUTOTUNE", "1");
    }

    std.debug.print("=== Zillama Vulkan Backend Validation ===\n", .{});
    std.debug.print("\n[1] Testing GGML initialization...\n", .{});

    // Full GGML usage for debug: create a context and a small tensor.
    const params = ggml.ggml_init_params{ .mem_size = 0, .no_alloc = false, .pool_allocator = null };
    const ctx = try ggml.ggml_init(allocator, params);
    defer ggml.ggml_free(ctx);

    // Create test tensor
    const t = try ctx.new_tensor_2d(ggml.ggml_type.F32, 3, 4);
    const dim0: usize = @intCast(t.*.dims[0]);
    const dim1: usize = @intCast(t.*.dims[1]);
    std.debug.print("  ✓ Created tensor: {} x {}\n", .{ dim0, dim1 });

    // Initialize backend registry and register built-in backends.
    std.debug.print("\n[2] Initializing Vulkan backend...\n", .{});
    try ggml_backend.init(allocator);
    defer ggml_backend.deinit();
    vulkan_backend.register(allocator) catch |err| {
        std.debug.print("  ⚠ Vulkan registration: {}\n", .{err});
    };
    std.debug.print("  ✓ Backend registry initialized\n", .{});

    // Test Vulkan context structures
    std.debug.print("\n[3] Testing Vulkan context structures...\n", .{});

    // Create garbage collector for semaphore/event pooling
    var gc = vk_context.VkGarbageCollector.init(allocator);
    defer gc.deinit();
    std.debug.print("  ✓ Created garbage collector\n", .{});

    // Create a context (without actual device for now)
    var vk_ctx = try allocator.create(vk_context.VkContext);
    defer allocator.destroy(vk_ctx);
    vk_ctx.* = vk_context.VkContext.init(allocator);
    defer vk_ctx.deinit();
    std.debug.print("  ✓ Created VkContext\n", .{});

    // Test context fields
    std.debug.print("  ✓ Context fields initialized:\n", .{});
    std.debug.print("    - sequences: {}\n", .{vk_ctx.submission_count});
    std.debug.print("    - in_memcpys: {}\n", .{vk_ctx.in_memcpys.capacity});
    std.debug.print("    - out_memcpys: {}\n", .{vk_ctx.out_memcpys.capacity});
    std.debug.print("    - memsets: {}\n", .{vk_ctx.memsets.capacity});

    // Test staging operations
    std.debug.print("\n[4] Testing staging memory operations...\n", .{});

    // Create test buffers (simulated)
    var test_src_buf: [100]u8 = undefined;
    var test_dst_buf: [100]u8 = undefined;
    @memset(&test_src_buf, 42);
    @memset(&test_dst_buf, 0);

    // Add staging memcpy
    const memcpy_op = vk_context.VkStagingMemcpy.init(&test_dst_buf, &test_src_buf, 100);
    try vk_ctx.in_memcpys.append(allocator, memcpy_op);
    std.debug.print("  ✓ Added staging memcpy: {} bytes\n", .{memcpy_op.n});

    // Add staging memset
    const memset_op = vk_context.VkStagingMemset.init(&test_dst_buf, 0xFF, 50);
    try vk_ctx.memsets.append(allocator, memset_op);
    std.debug.print("  ✓ Added staging memset: {} bytes with value 0x{X:0>2}\n", .{ memset_op.n, memset_op.val });

    // Verify staging operations were recorded
    std.debug.print("  ✓ Recorded {} memcpy operations\n", .{vk_ctx.in_memcpys.items.len});
    std.debug.print("  ✓ Recorded {} memset operations\n", .{vk_ctx.memsets.items.len});

    // Test submission structures
    std.debug.print("\n[5] Testing submission structures...\n", .{});

    // Create a separate submission for testing (not added to context to avoid double-free)
    {
        var test_submission = vk_context.VkSubmission.init(allocator, .null_handle);
        defer test_submission.deinit(allocator);

        // Add wait and signal semaphores (with dummy values)
        try test_submission.wait_semaphores.append(allocator, .{ .s = .null_handle, .value = 0 });
        try test_submission.signal_semaphores.append(allocator, .{ .s = .null_handle, .value = 1 });
        std.debug.print("  ✓ Created submission with {} wait and {} signal semaphores\n", .{
            test_submission.wait_semaphores.items.len,
            test_submission.signal_semaphores.items.len,
        });
    }
    std.debug.print("  ✓ Submission structure test passed\n", .{});
    std.debug.print("  ✓ Context submission count: {}\n", .{vk_ctx.submission_count});

    // Test garbage collector
    std.debug.print("\n[6] Testing garbage collector pools...\n", .{});
    std.debug.print("  ✓ Semaphore pool capacity: {}\n", .{gc.semaphores.capacity});
    std.debug.print("  ✓ Timeline semaphore pool capacity: {}\n", .{gc.tl_semaphores.capacity});
    std.debug.print("  ✓ Event pool capacity: {}\n", .{gc.events.capacity});
    std.debug.print("  ✓ Context pool capacity: {}\n", .{gc.contexts.capacity});

    // Test cleanup constants
    std.debug.print("\n[7] Testing cleanup configuration...\n", .{});
    std.debug.print("  ✓ CLEANUP_FREQUENCY = {}\n", .{vk_context.CLEANUP_FREQUENCY});
    std.debug.print("  ✓ Command pool cleanup threshold: every {} submissions\n", .{vk_context.CLEANUP_FREQUENCY});

    // Final validation
    std.debug.print("\n=== Validation Complete ===\n", .{});
    std.debug.print("✓ All Vulkan context structures compile and initialize correctly\n", .{});
    std.debug.print("✓ Phase 2 infrastructure validated\n", .{});
    std.debug.print("\nNext step: Command buffer recording (Phase 3)\n", .{});
}

fn collectArgs(allocator: std.mem.Allocator, process_args: std.process.Args) !OwnedArgs {
    var iter = try std.process.Args.Iterator.initAllocator(process_args, allocator);
    defer iter.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const arena_allocator = arena.allocator();

    var args: std.ArrayList([:0]const u8) = .empty;
    errdefer args.deinit(arena_allocator);

    while (iter.next()) |arg| {
        try args.append(arena_allocator, try arena_allocator.dupeSentinel(u8, arg, 0));
    }

    return .{
        .arena = arena,
        .args = try args.toOwnedSlice(arena_allocator),
    };
}

fn printHelp(exe: []const u8) void {
    std.debug.print(
        "Usage:\n" ++
            "  {s} gguf-inspect --model <path.gguf>\n" ++
            "  {s} load --model <path.gguf>\n" ++
            "  {s} cli --model <path.gguf> [--prompt <text>] [--interactive] [--chat] [--no-chat] [--chatml]\n" ++
            "  {s} [--vulkan-autotune]\n\n" ++
            "Commands:\n" ++
            "  gguf-inspect           Parse and print GGUF metadata summary\n\n" ++
            "  load                  Load GGUF and verify key tensors\n\n" ++
            "  cli                   Run a minimal llama-like text REPL\n\n" ++
            "Options:\n" ++
            "  --model <path>         Path to a GGUF model\n" ++
            "  --ple, --shard <paths> Extra GGUF shards, comma-separated; repeatable\n" ++
            "  --prompt <text>        Initial prompt (required unless --interactive)\n" ++
            "  --interactive          Read prompts from stdin (REPL style)\n" ++
            "  --chat                 Force chat-template wrapping (GGUF tokenizer.chat_template)\n" ++
            "  --no-chat              Disable auto chat-template wrapping\n" ++
            "  --chatml               Wrap prompts in Qwen-style ChatML (<|im_start|>...<|im_end|>)\n" ++
            "  --n-predict <n>        Number of tokens to generate (default 64)\n" ++
            "  --n-ctx <n>            Cap context length used for KV cache (default 4096; env: ZILLAMA_N_CTX; 0=use model default)\n" ++
            "  --temp <f>             Temperature (default 0.8)\n" ++
            "  --top-k <n>            Top-k sampling (default 40)\n" ++
            "  --top-p <f>            Top-p sampling (default 0.95)\n" ++
            "  --seed <u64>           RNG seed (default 0)\n" ++
            "  --prefill-max-tokens <n>  Prompt prefill chunk size (default 512; env: ZILLAMA_PREFILL_MAX_TOKENS)\n" ++
            "  --dump-tokens          Debug: print prompt/generated token IDs\n" ++
            "  --verbose              Print an Ollama-like timing summary\n" ++
            "  --vulkan-autotune      Enable Vulkan autotune (env: GGML_VK_AUTOTUNE=1)\n" ++
            "                         (Device priority is controlled by GGML_VK_VISIBLE_DEVICES)\n",
        .{ exe, exe, exe, exe },
    );
}

test {
    _ = cli;
}

fn parseFlagValue(args: []const [:0]const u8, flag: []const u8) ![]const u8 {
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 1) {
        if (std.mem.eql(u8, argSlice(args[i]), flag)) return argSlice(args[i + 1]);
    }
    return error.MissingArgument;
}

fn parseShardFlags(allocator: std.mem.Allocator, args: []const [:0]const u8) ![][]const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    errdefer paths.deinit(allocator);

    var i: usize = 1;
    while (i < args.len) {
        const flag = argSlice(args[i]);
        if (std.mem.eql(u8, flag, "--ple") or std.mem.eql(u8, flag, "--shard")) {
            if (i + 1 >= args.len) return error.MissingArgument;
            var values = std.mem.splitScalar(u8, argSlice(args[i + 1]), ',');
            while (values.next()) |path| {
                if (path.len == 0) return error.InvalidShardPath;
                try paths.append(allocator, path);
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    return paths.toOwnedSlice(allocator);
}

fn parseFlagValueOptional(args: []const [:0]const u8, flag: []const u8) ?[]const u8 {
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 1) {
        if (std.mem.eql(u8, argSlice(args[i]), flag)) return argSlice(args[i + 1]);
    }
    return null;
}

test "cli shard flags accept --ple and --shard aliases repeatedly" {
    const allocator = std.testing.allocator;
    const args = [_][:0]const u8{
        "zillama", "cli", "--model", "model.gguf", "--ple", "second.gguf,third.gguf", "--shard", "fourth.gguf",
    };

    const paths = try parseShardFlags(allocator, &args);
    defer allocator.free(paths);
    try std.testing.expectEqual(@as(usize, 3), paths.len);
    try std.testing.expectEqualStrings("second.gguf", paths[0]);
    try std.testing.expectEqualStrings("third.gguf", paths[1]);
    try std.testing.expectEqualStrings("fourth.gguf", paths[2]);
}

fn hasFlag(args: []const [:0]const u8, flag: []const u8) bool {
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, argSlice(arg), flag)) return true;
    }
    return false;
}

fn parseFlagU32Optional(args: []const [:0]const u8, flag: []const u8) ?u32 {
    const s = parseFlagValueOptional(args, flag) orelse return null;
    return std.fmt.parseInt(u32, s, 10) catch |err| {
        std.log.warn("ignoring invalid u32 value '{s}' for {s}: {}", .{ s, flag, err });
        return null;
    };
}

fn parseFlagU64Optional(args: []const [:0]const u8, flag: []const u8) ?u64 {
    const s = parseFlagValueOptional(args, flag) orelse return null;
    return std.fmt.parseInt(u64, s, 10) catch |err| {
        std.log.warn("ignoring invalid u64 value '{s}' for {s}: {}", .{ s, flag, err });
        return null;
    };
}

fn parseFlagF32Optional(args: []const [:0]const u8, flag: []const u8) ?f32 {
    const s = parseFlagValueOptional(args, flag) orelse return null;
    return std.fmt.parseFloat(f32, s) catch |err| {
        std.log.warn("ignoring invalid f32 value '{s}' for {s}: {}", .{ s, flag, err });
        return null;
    };
}

fn cmdGgufInspect(allocator: std.mem.Allocator, model_path: []const u8) !void {
    var ctx = try gguf.Context.open(allocator, model_path);
    defer ctx.deinit();

    std.debug.print("GGUF version: {}\n", .{ctx.getVersion()});
    std.debug.print("KV count: {}\n", .{ctx.getNKv()});
    std.debug.print("Tensor count: {}\n", .{ctx.getNTensors()});
    std.debug.print("Data offset: {} (alignment {})\n", .{ ctx.getDataOffset(), ctx.getAlignment() });

    const blob_size = ctx.validateAndComputeDataSize() catch |err| {
        std.debug.print("Data blob validation: <{s}>\n", .{@errorName(err)});
        return;
    };
    std.debug.print("Data blob size (computed): {}\n", .{blob_size});

    const keys = [_][]const u8{
        "general.architecture",
        "general.name",
        "general.file_type",
        "llama.context_length",
        "tokenizer.ggml.model",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.chat_template",
    };

    for (keys) |k| {
        const idx = ctx.findKey(k) orelse continue;
        const kv = ctx.getKv(idx);
        std.debug.print("{s}: ", .{k});
        printGgufKvValue(kv);
    }

    const show_tensors: usize = @min(@as(usize, @intCast(ctx.getNTensors())), 5);
    if (show_tensors > 0) {
        std.debug.print("\nFirst {} tensors:\n", .{show_tensors});
        var i: usize = 0;
        while (i < show_tensors) : (i += 1) {
            const t = ctx.getTensor(i);
            std.debug.print("  - {s}: ", .{t.name});
            printTensorShape(t);
            std.debug.print(" {s} data_off={}\n", .{ @tagName(t.type_), t.data_offset });
        }
    }
}

fn cmdLoad(allocator: std.mem.Allocator, model_path: []const u8, shard_paths: []const []const u8) !void {
    var loaded = try model_loader_gguf.loadWithShards(allocator, model_path, shard_paths);
    defer loaded.deinit();

    const arch_str = loaded.gguf_ctx.kvGetString("general.architecture") catch |err| blk: {
        if (err != error.KeyNotFound) std.log.warn("failed reading 'general.architecture': {}", .{err});
        break :blk "<unknown>";
    };
    const name = loaded.gguf_ctx.kvGetString("general.name") catch |err| blk: {
        if (err != error.KeyNotFound) std.log.warn("failed reading 'general.name': {}", .{err});
        break :blk "<unknown>";
    };
    const n_layer: u32 = @intCast(loaded.layers.len);

    std.debug.print("Loaded GGUF model:\n", .{});
    std.debug.print("  architecture: {s} ({s})\n", .{ arch_str, @tagName(loaded.model.arch) });
    std.debug.print("  name: {s}\n", .{name});
    std.debug.print("  layers: {}\n", .{n_layer});

    // Spot-check a couple of mapped pointers used by common builders.
    std.debug.print("  tok_embd: {s}\n", .{if (loaded.model.tok_embd != null) "ok" else "missing"});
    std.debug.print("  output_norm: {s}\n", .{if (loaded.model.output_norm != null) "ok" else "missing"});
    std.debug.print("  output: {s}\n", .{if (loaded.model.output != null) "ok" else "missing"});
    if (loaded.model.layers) |layers| {
        if (layers.len > 0) {
            const l0 = layers[0];
            const has_packed_qkv = (l0.wqkv != null);
            const has_any_split_qkv = (l0.wq != null) or (l0.wk != null) or (l0.wv != null);
            const has_split_qkv = (l0.wq != null) and (l0.wk != null) and (l0.wv != null);
            std.debug.print("  layer[0].attn_norm: {s}\n", .{if (l0.attn_norm != null) "ok" else "missing"});

            if (has_packed_qkv) {
                std.debug.print("  layer[0].wqkv (packed): ok\n", .{});
                std.debug.print("  layer[0].bqkv (packed): {s}\n", .{if (l0.bqkv != null) "ok" else "missing"});
            } else if (has_split_qkv) {
                std.debug.print("  layer[0].wqkv (packed): n/a (using split q/k/v)\n", .{});
            } else {
                std.debug.print("  layer[0].wqkv (packed): missing\n", .{});
            }

            if (has_any_split_qkv) {
                std.debug.print("  layer[0].wq: {s}\n", .{if (l0.wq != null) "ok" else "missing"});
                std.debug.print("  layer[0].wk: {s}\n", .{if (l0.wk != null) "ok" else "missing"});
                std.debug.print("  layer[0].wv: {s}\n", .{if (l0.wv != null) "ok" else "missing"});
            } else if (has_packed_qkv) {
                std.debug.print("  layer[0].wq/wk/wv: n/a (using packed qkv)\n", .{});
            } else {
                std.debug.print("  layer[0].wq/wk/wv: missing\n", .{});
            }

            std.debug.print("  layer[0].attn_q_norm: {s}\n", .{if (l0.attn_q_norm != null) "ok" else "missing"});
            std.debug.print("  layer[0].attn_k_norm: {s}\n", .{if (l0.attn_k_norm != null) "ok" else "missing"});
            std.debug.print("  layer[0].wo: {s}\n", .{if (l0.wo != null) "ok" else "missing"});
            std.debug.print("  layer[0].ffn_gate: {s}\n", .{if (l0.ffn_gate != null) "ok" else "missing"});
            std.debug.print("  layer[0].ffn_up: {s}\n", .{if (l0.ffn_up != null) "ok" else "missing"});
            std.debug.print("  layer[0].ffn_down: {s}\n", .{if (l0.ffn_down != null) "ok" else "missing"});
        }
    }
}

fn printTensorShape(t: gguf.TensorInfo) void {
    std.debug.print("[", .{});
    var d: u32 = 0;
    while (d < t.n_dims) : (d += 1) {
        if (d != 0) std.debug.print("x", .{});
        std.debug.print("{}", .{t.dims[@intCast(d)]});
    }
    std.debug.print("]", .{});
}

fn printGgufKvValue(kv: gguf.Kv) void {
    switch (kv.type_) {
        .STRING => {
            const max_len: usize = 240;
            if (kv.raw.len <= max_len) {
                std.debug.print("{s}\n", .{kv.raw});
            } else {
                std.debug.print("{s}... (len={})\n", .{ kv.raw[0..max_len], kv.raw.len });
            }
            return;
        },
        .UINT32 => {
            if (kv.raw.len == 4) {
                const v = std.mem.readInt(u32, kv.raw[0..4], .little);
                std.debug.print("{}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .INT32 => {
            if (kv.raw.len == 4) {
                const v = std.mem.readInt(i32, kv.raw[0..4], .little);
                std.debug.print("{}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .UINT64 => {
            if (kv.raw.len == 8) {
                const v = std.mem.readInt(u64, kv.raw[0..8], .little);
                std.debug.print("{}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .INT64 => {
            if (kv.raw.len == 8) {
                const v = std.mem.readInt(i64, kv.raw[0..8], .little);
                std.debug.print("{}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .FLOAT32 => {
            if (kv.raw.len == 4) {
                const bits = std.mem.readInt(u32, kv.raw[0..4], .little);
                const v: f32 = @bitCast(bits);
                std.debug.print("{d}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .FLOAT64 => {
            if (kv.raw.len == 8) {
                const bits = std.mem.readInt(u64, kv.raw[0..8], .little);
                const v: f64 = @bitCast(bits);
                std.debug.print("{d}\n", .{v});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .BOOL => {
            if (kv.raw.len == 1) {
                std.debug.print("{}\n", .{kv.raw[0] != 0});
            } else {
                std.debug.print("<truncated>\n", .{});
            }
            return;
        },
        .ARRAY => {
            std.debug.print("array(len={}, elem={s})\n", .{ kv.arr_len, if (kv.arr_type) |t| @tagName(t) else "?" });
            return;
        },
        else => {
            std.debug.print("<{s}>\n", .{@tagName(kv.type_)});
            return;
        },
    }
}
