# Zillama

An experimental LLM inference runtime written in Zig, powered by the Vulkan backend from `ggml-zig`.

> **Status: Proof of Concept (PoC)**
> Zillama is an active, early-stage port and is **not production-ready**. APIs, model coverage, performance, and CLI behavior are still evolving, and many architecture builders remain partial or untested.

## Highlights

- **Pure Zig runtime** (`0.17.1+`) consuming the `ggml` module from a sibling `ggml-zig` checkout.
- **Vulkan GPU execution** with multi-device visibility controlled via `GGML_VK_VISIBLE_DEVICES` and optional autotuning (`--vulkan-autotune` / `GGML_VK_AUTOTUNE=1`).
- **GGUF model loading**, including multi-shard / PLE extra shard support via repeatable `--ple` / `--shard` flags.
- **Minimal CLI** with GGUF inspection (`gguf-inspect`), load verification (`load`), and single-prompt or interactive text generation (`cli`).
- **Broad skeleton of model graph builders** under `src/models/arch/` (transformer, MoE, SSM, embedding, and legacy families) at varying stages of completion.
- **GPT-2 BPE tokenizer** driven by GGUF tokenizer metadata, with automatic and explicit chat-template wrapping (`--chat`, `--no-chat`, `--chatml`).

## Tested Models

Only the following models have been tested so far:

- **DeepSeek-R1**
- **Qwen 4 (`qwen4exp`)**

Other architecture files in `src/models/arch/` should be treated as experimental/untested until verified individually.

## Benchmarks

No benchmarks have been published yet.

## Requirements

- **Zig** `0.17.1` or newer
- **Sibling `ggml-zig` checkout** located at `../ggml-zig` (configured in `build.zig.zon`)
- **libc** (used for dynamic library loading and Vulkan integration)
- **Working Vulkan runtime/driver** for GPU execution and Vulkan-backed tests

## Quick Start

Clone `ggml-zig` alongside `zillama`, then build:

```sh
git clone https://github.com/zillama/ggml-zig.git ../ggml-zig
zig build
```

The compiled binary is installed to `zig-out/bin/zillama`.

Show CLI help:

```sh
zig build run -- --help
```

## Usage

### Inspect GGUF metadata

```sh
./zig-out/bin/zillama gguf-inspect --model /path/to/model.gguf
```

### Load and verify model tensors

```sh
./zig-out/bin/zillama load --model /path/to/model.gguf
```

### Run a prompt

```sh
./zig-out/bin/zillama cli \
  --model /path/to/model.gguf \
  --prompt "Hello, who are you?" \
  --n-predict 64 \
  --verbose
```

### Multi-shard / PLE models (e.g. Qwen 4)

Pass additional shards with `--ple` or `--shard` (comma-separated or repeatable):

```sh
./zig-out/bin/zillama cli \
  --model /path/to/model-00001.gguf \
  --shard /path/to/model-00002.gguf \
  --prompt "Explain attention in one paragraph."
```

### Interactive mode

```sh
./zig-out/bin/zillama cli --model /path/to/model.gguf --interactive
```

### Common options and environment variables

| Option / Env Var | Description |
| --- | --- |
| `--model <path>` | Path to the primary GGUF file |
| `--ple, --shard <paths>` | Extra GGUF shards (comma-separated, repeatable) |
| `--prompt <text>` | Initial prompt (required unless `--interactive`) |
| `--interactive` | Read prompts from stdin (REPL mode) |
| `--chat` / `--no-chat` | Force or disable automatic wrapping via `tokenizer.chat_template` |
| `--chatml` | Wrap prompts using ChatML (`<\|im_start\|>...<\|im_end\|>`) |
| `--n-predict <n>` | Maximum tokens to generate (default `64`) |
| `--n-ctx <n>` / `ZILLAMA_N_CTX` | Cap KV cache context length (default `4096`, `0` = model default) |
| `--prefill-max-tokens <n>` / `ZILLAMA_PREFILL_MAX_TOKENS` | Prompt prefill chunk size (default `512`) |
| `--temp <f>` | Sampling temperature (default `0.8`) |
| `--top-k <n>` | Top-k sampling (default `40`) |
| `--top-p <f>` | Top-p sampling (default `0.95`) |
| `--seed <u64>` | RNG seed (default `0`) |
| `--dump-tokens` | Print prompt and generated token IDs |
| `--verbose` | Print timing summary |
| `--vulkan-autotune` / `GGML_VK_AUTOTUNE=1` | Enable Vulkan autotuning |
| `GGML_VK_VISIBLE_DEVICES` | Control visible Vulkan device ordering/selection |

## Build & Test Targets

| Command | Description |
| --- | --- |
| `zig build` | Build `zillama`, `model_port_status`, and `gpu_bench` into `zig-out/bin/` |
| `zig build run -- <args>` | Build and run the `zillama` CLI |
| `zig build test` | Run core module, CLI, multi-GPU, and permute tests |
| `zig build test -Dtest-filter=<substr>` | Run tests matching `<substr>` |
| `zig build test-fusion-reference` | Run CPU-only fusion algebra reference tests |
| `zig build bench` | Run fusion and GPU benchmark targets (WIP; no published results) |
| `zig build model-port-status` | Report model builder and dispatch coverage |

> Note: Some tests require a visible Vulkan device and/or local GGUF model files. On environments where the default Zig cache location is restricted, prefix commands with `ZIG_GLOBAL_CACHE_DIR=.zig-global-cache ZIG_LOCAL_CACHE_DIR=.zig-cache`.

## Project Layout

```text
.
├── build.zig           # Build graph, test lanes, and helper tools
├── build.zig.zon       # Package metadata (v0.0.1, Zig >= 0.17.1, ../ggml-zig)
├── src/
│   ├── main.zig        # CLI entry point and argument parsing
│   ├── cli.zig         # Interactive runner, prefill/decode loop, sampling
│   ├── gguf.zig        # GGUF parser
│   ├── model_loader_gguf.zig  # GGUF & multi-shard tensor loader
│   ├── llama.zig       # Model types and graph builder dispatch
│   ├── graph.zig       # Shared graph-building helpers
│   ├── kv_cache.zig    # Transformer KV cache
│   ├── recurrent_cache.zig    # Recurrent / PLE / index state cache
│   ├── hybrid_cache.zig       # Combined KV + recurrent cache
│   ├── tokenizer.zig          # Tokenizer dispatch
│   ├── tokenizer_gpt2.zig     # GPT-2 BPE tokenizer
│   └── models/         # Architecture enums and graph builders
├── tests/              # Multi-GPU, permute, fusion, and GPU bench tests
└── tools/              # model_port_status helper
```

## Known Limitations

- Proof-of-concept status: expect bugs, missing ops, and incomplete parity across non-tested architectures.
- Only the GPT-2 BPE tokenizer path is implemented.
- External `../ggml-zig` checkout is required (not yet published as a standalone fetched dependency with URL/hash).
- No published performance benchmarks or stability guarantees yet.

## License

This project is licensed under the **Mozilla Public License 2.0 (MPL-2.0)**.
