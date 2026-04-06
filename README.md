# Zillama Documentation Index

Quick navigation to project documentation.

---

## 🚀 Start Here

**[docs/progress/vulkan-progress.md](docs/progress/vulkan-progress.md)** - **Complete Vulkan backend status and progress**
- Executive summary
- All phases (1-19) consolidated
- Performance metrics (2-2.5x expected speedup)
- Architecture overview
- Next steps (Phase 20+)

---

## 📖 Active Documentation

### Core Guidelines
- **[AGENTS.md](AGENTS.md)** - Copilot porting rules and Zig best practices

### Testing
- **[docs/TESTING.md](docs/TESTING.md)** - Test infrastructure and procedures

### Shader System
- **[docs/SHADER_USAGE_GUIDE.md](docs/SHADER_USAGE_GUIDE.md)** - How to use shaders
- **[docs/SHADER_QUICK_REFERENCE.md](docs/SHADER_QUICK_REFERENCE.md)** - Quick shader reference
- **[docs/completed/shaders.md](docs/completed/shaders.md)** - Completed shader integration summary

### Implementation Details
- **[docs/completed/vulkan.md](docs/completed/vulkan.md)** - Completed Vulkan backend summary
- **[docs/completed/refactors.md](docs/completed/refactors.md)** - Completed refactors & cleanup summary

---

## 📦 Archive

**[docs/completed/README.md](docs/completed/README.md)** - Completed summaries + link to legacy details
- Phase 1-20 detailed reports
- Fusion implementation milestones
- Backend integration history
- Validation reports

---

## 🏗️ Project Structure

```
zillama/
├── src/
│   ├── main.zig                 # Entry point
│   ├── llama.zig                # LLaMA model interface
│   ├── error.zig                # Error types
│   ├── graph.zig                # Graph utilities
│   │
│   ├── ggml/
│   │   ├── ggml.zig             # GGML core
│   │   ├── backend.zig          # Backend interface
│   │   ├── tensor.zig           # Tensor operations
│   │   ├── graph.zig            # Graph execution
│   │   │
│   │   └── backends/
│   │       └── vulkan.zig       # Vulkan backend (17,147 lines)
│   │           ├── backend.zig
│   │           ├── device.zig
│   │           ├── pipeline/
│   │           ├── compute/
│   │           ├── fusion/
│   │           └── shaders/generated/  # 21 SPIR-V files
│   │
│   └── models/
│       ├── llm_arch.zig         # LLM architecture definitions
│       ├── builder.zig          # Model builder
│       ├── gpt2.zig             # GPT-2 implementation
│       ├── qwen3.zig            # Qwen3 implementation
│       └── afmoe.zig            # AfMoE implementation
│
├── tests/
│   └── fusion_test.zig          # Fusion correctness & performance tests
│
├── vendor/
│   └── llama.cpp/               # Upstream llama.cpp reference
│       └── ggml/src/ggml-vulkan/
│           ├── ggml-vulkan.cpp  # Source C++ implementation
│           └── vulkan-shaders/  # SPIR-V shader files
│
└── zig-out/
    └── bin/
        └── zillama              # Compiled binary
```

---

## 🎯 Quick Facts

| Metric | Value |
|--------|-------|
| **Vulkan Backend** | 17,147 lines + 1,111 lines (Phase 19) |
| **SPIR-V Shaders** | 21 files (11 fusion + 10 base) |
| **Fusion Patterns** | 5 active (multi-add, RMS+MUL, RMS+MUL+ROPE, ROPE+SET_ROWS, MATMUL+BIAS) |
| **Expected Speedup** | 2-2.5x over unfused baseline |
| **Build Status** | ✅ Passing (zero errors) |
| **Test Coverage** | 4 fusion tests (correctness + performance) |

---

## 🔥 Latest (Phase 19)

Completed testing, async compute, and shader optimization infrastructure:

1. **Testing Framework** (~300 lines)
   - Fusion correctness tests (1e-5 tolerance)
   - Performance benchmarks (1.8x CPU speedup measured)

2. **Async Compute** (~380 lines)
   - Multi-queue management
   - Timeline semaphores
   - Expected: 20-30% throughput gain

3. **Shader Optimization** (~431 lines)
   - Architecture-specific tuning (NVIDIA/AMD/Intel)
   - Workgroup configuration
   - Expected: 1.5-2x per-operation speedup

**Status**: Infrastructure complete, ready for GPU validation! 🚀

---

## 📚 References

- **Vulkan Specification**: https://www.khronos.org/vulkan/
- **vulkan-zig**: https://github.com/Snektron/vulkan-zig
- **llama.cpp**: https://github.com/ggerganov/llama.cpp
- **Zig Language**: https://ziglang.org/

---

## 🛠️ Development

### Build
```bash
zig build
```

### Test
```bash
zig build test
```

The root package now delegates Vulkan dependency ownership to `ggml_zig`. If you need to debug that package's own Vulkan suites, do it from `ggml_zig` itself rather than through zillama's build graph.

```bash
zig build test-e2e
```

### Run
```bash
./zig-out/bin/zillama
```

### Clean
```bash
zig build clean
```

---

For complete Vulkan backend status, see **[docs/progress/vulkan-progress.md](docs/progress/vulkan-progress.md)**.
