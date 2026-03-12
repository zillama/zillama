#!/usr/bin/env python3
"""Extract a vendor-embedded SPIR-V byte array from a generated .cpp file.

This repo vendors llama.cpp, which includes precompiled Vulkan shaders as C++ byte arrays
(e.g. `rms_norm_f32_data[]`). Our Zig Vulkan backend expects SPIR-V binaries under
`src/ggml/backends/vulkan/pipeline/shaders/generated/*.spv`.

Usage:
  python3 tools/extract_vendor_spv.py \
    vendor/llama.cpp/build-vulkan/ggml/src/ggml-vulkan/rms_norm.comp.cpp \
    rms_norm_f32 \
    src/ggml/backends/vulkan/pipeline/shaders/generated/rms_norm_mul_f32.spv

The second argument is the base name (without _data/_len). This script reads:
  - `<name>_len`
  - `<name>_data[<len>] = { ... }`

It writes the extracted bytes to the output path and prints a short summary.
"""

from __future__ import annotations

import pathlib
import re
import sys


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(1)


def parse_len(text: str, name: str) -> int:
    m = re.search(rf"\bconst\s+uint64_t\s+{re.escape(name)}_len\s*=\s*(\d+)\s*;", text)
    if not m:
        die(f"missing {name}_len")
    return int(m.group(1))


def extract_bytes(text: str, name: str) -> bytes:
    # We intentionally do a simple line-based scan so we don't accidentally slurp
    # unrelated arrays in huge generated files.
    start_pat = re.compile(rf"\b{name}_data\s*\[[^\]]*\]\s*=\s*\{{")

    started = False
    out: list[int] = []

    for line in text.splitlines():
        if not started:
            if start_pat.search(line):
                started = True
                # Keep anything after '{' on the same line.
                line = line.split("{", 1)[1]
            else:
                continue

        if started:
            if "};" in line:
                line = line.split("};", 1)[0]
                started = False

            for token in re.findall(r"0x[0-9A-Fa-f]+|\d+", line):
                out.append(int(token, 0) & 0xFF)

            if not started:
                break

    if started:
        die(f"unterminated {name}_data initializer")
    if not out:
        die(f"failed to extract any bytes from {name}_data")

    bs = bytes(out)

    # SPIR-V magic is 0x07230203 (little-endian bytes: 03 02 23 07)
    if bs[:4] != b"\x03\x02\x23\x07":
        die(f"extracted bytes do not look like SPIR-V (magic={bs[:4].hex()})")

    return bs


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__.strip())
        return 2

    cpp_path = pathlib.Path(argv[1])
    base_name = argv[2]
    out_path = pathlib.Path(argv[3])

    if not cpp_path.exists():
        die(f"input not found: {cpp_path}")

    text = cpp_path.read_text("utf-8", errors="ignore")

    expected_len = parse_len(text, base_name)
    bs = extract_bytes(text, base_name)

    if len(bs) != expected_len:
        die(f"length mismatch: extracted {len(bs)} bytes, expected {expected_len}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bs)

    print(f"ok: wrote {len(bs)} bytes -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
