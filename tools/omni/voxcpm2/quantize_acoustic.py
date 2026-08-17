#!/usr/bin/env python3
"""Quantize F16 tensors of a VoxCPM2 acoustic GGUF to Q8_0 (excluding audio_vae).
Usage: quantize_acoustic.py in.gguf out.gguf
"""
import sys
import numpy as np

sys.path.insert(0, "/home/drynw/projects/tts-lab/engines/llama.cpp-omni/gguf-py")

from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGMLQuantizationType, Keys
from gguf.quants import quantize

EXCLUDE_PREFIXES = ("audio_vae",)

def main():
    src, dst = sys.argv[1], sys.argv[2]
    reader = GGUFReader(src)
    writer = GGUFWriter(dst, arch=None)

    # copy metadata (all kv pairs)
    for key, field in reader.fields.items():
        if not field.types:
            continue
        vtype = field.types[0]
        val = field.contents()
        if isinstance(val, (list, tuple)):
            val = [x.tolist() if hasattr(x, "tolist") else x for x in val]
            writer.add_key_value(key, val, vtype, sub_type=field.types[-1])
        else:
            writer.add_key_value(key, val, vtype)

    n_quant = n_skip = 0
    for t in reader.tensors:
        name = t.name
        qtype = t.tensor_type
        if name.startswith(EXCLUDE_PREFIXES) or qtype != GGMLQuantizationType.F16:
            data = t.data
            writer.add_tensor(name, data, raw_dtype=qtype)
            n_skip += 1
            continue
        data = t.data
        q = quantize(data, GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, q, raw_dtype=GGMLQuantizationType.Q8_0)
        n_quant += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"done: {n_quant} quantized to Q8_0, {n_skip} kept as-is -> {dst}")


if __name__ == "__main__":
    main()
