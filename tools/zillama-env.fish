# Zillama environment presets (fish)
#
# Usage:
#   source tools/zillama-env.fish
#   zillama_env_single   # or zillama_env_multi / zillama_env_tests
#
# Notes:
# - All vars are set with `set -gx` (exported to child processes).
# - These are optional convenience presets; you can override any var after calling.

function zillama_env_clear --description 'Unset common Zillama/GGML/Vulkan env vars'
    for v in \
        GGML_VK_VISIBLE_DEVICES \
        GGML_VK_LAYER_SPLIT \
        GGML_VK_LAYER_AUTO_ORDER \
        GGML_VK_AUTOTUNE \
        GGML_VK_AUTOTUNE_ITERS \
        GGML_VK_DEBUG_MARKERS \
        ZILLAMA_PREFILL_MAX_TOKENS \
        ZILLAMA_VK_MULTI_DEVICE_STATS \
        ZILLAMA_VK_MULTI_DEVICE_STATS_EVERY_GRAPH \
        ZILLAMA_E2E_TRUE_MULTI_DEVICE \
        ZILLAMA_TEST_MODEL_PATH
        set -e $v
    end
end

function zillama_env_single --description 'Single-GPU defaults (device 0)'
    set -gx GGML_VK_VISIBLE_DEVICES 0

    # Keep device ordering deterministic.
    set -gx GGML_VK_LAYER_AUTO_ORDER visible

    # Enable Vulkan autotuning (can also be enabled via: `zillama --vulkan-autotune`).
    set -gx GGML_VK_AUTOTUNE 1
    # set -gx GGML_VK_AUTOTUNE_ITERS 10

    # Prompt prefill batch chunk size for `zillama cli`.
    # set -gx ZILLAMA_PREFILL_MAX_TOKENS 32

    # Optional: enable Vulkan debug markers (requires support).
    # set -gx GGML_VK_DEBUG_MARKERS 1

    # Optional stats (mostly useful for tests/e2e; can be noisy).
    # set -gx ZILLAMA_VK_MULTI_DEVICE_STATS 1
end

function zillama_env_multi --description 'Multi-GPU defaults (two devices visible)'
    # Expose two devices and set their order. The first entry becomes "device 0".
    # Example: prefer the second enumerated GPU as device 0.
    set -gx GGML_VK_VISIBLE_DEVICES 1,0

    # Auto-placement ordering when GGML_VK_LAYER_SPLIT is not set.
    # Values: bench | visible | vram
    set -gx GGML_VK_LAYER_AUTO_ORDER visible

    # Optional explicit split (comma-separated per-device counts or weights).
    # Counts example (2 devices):
    #   set -gx GGML_VK_LAYER_SPLIT 12,8
    # Weights example (2 devices):
    #   set -gx GGML_VK_LAYER_SPLIT 0.7,0.3

    # Stats summary.
    set -gx ZILLAMA_VK_MULTI_DEVICE_STATS 1
    # Very verbose per-graph stats.
    # set -gx ZILLAMA_VK_MULTI_DEVICE_STATS_EVERY_GRAPH 1
end

function zillama_env_tests --description 'Recommended env for Vulkan E2E tests'
    # If you want E2E inference tests to run, point this to a GGUF model.
    # set -gx ZILLAMA_TEST_MODEL_PATH /abs/path/to/model.gguf

    # Enable/disable the "true multi-device" E2E test.
    # Default in code is enabled when 2+ devices are visible.
    set -gx ZILLAMA_E2E_TRUE_MULTI_DEVICE 1

    # Print stats by default under tests.
    set -gx ZILLAMA_VK_MULTI_DEVICE_STATS 1
end

function zillama_env_show --description 'Print current env relevant to Zillama'
    for v in \
        GGML_VK_VISIBLE_DEVICES \
        GGML_VK_LAYER_SPLIT \
        GGML_VK_LAYER_AUTO_ORDER \
        GGML_VK_AUTOTUNE \
        GGML_VK_AUTOTUNE_ITERS \
        GGML_VK_DEBUG_MARKERS \
        ZILLAMA_PREFILL_MAX_TOKENS \
        ZILLAMA_VK_MULTI_DEVICE_STATS \
        ZILLAMA_VK_MULTI_DEVICE_STATS_EVERY_GRAPH \
        ZILLAMA_E2E_TRUE_MULTI_DEVICE \
        ZILLAMA_TEST_MODEL_PATH
        if set -q $v
            printf '%s=%s\n' $v (set -S $v | string replace -r '^.*\s' '')
        end
    end
end
