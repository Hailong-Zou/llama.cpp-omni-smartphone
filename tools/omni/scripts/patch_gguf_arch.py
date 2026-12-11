#!/usr/bin/env python3
"""patch_gguf_arch.py <in.gguf> <out.gguf> <arch>

重写 gguf 的 general.architecture 后完整重序列化(其余 KV 与全部张量原样拷贝)。
用途:llama-quantize 只接受 llama-arch.cpp 里登记过的架构名,量化非 llama 模型时
先把输入临时改成注册过的 dummy 架构 "clip"(上游注释明说该 dummy 仅供 llama-quantize),
量化完成后再用本脚本把输出的 arch 改回原值,保证产物元数据忠实。
"""
import sys
import numpy as np
import gguf

VT = gguf.GGUFValueType

def field_value(f):
    t = f.types[0]
    if t == VT.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8", errors="replace")
    a = f.parts[f.data[0]]
    if t in (VT.FLOAT32, VT.FLOAT64):
        return float(a[0])
    if t == VT.BOOL:
        return bool(a[0])
    if t in (VT.UINT8, VT.UINT16, VT.UINT32, VT.UINT64,
             VT.INT8,  VT.INT16,  VT.INT32,  VT.INT64):
        return int(a[0])
    raise SystemExit(f"unsupported KV type: {t}")

def main():
    inp, out, new_arch = sys.argv[1], sys.argv[2], sys.argv[3]
    r = gguf.GGUFReader(inp)
    w = gguf.GGUFWriter(out, arch=None)          # arch 手动写,避免默认注入
    for name, f in r.fields.items():
        if name.startswith("GGUF."):             # 头部内部键由 Writer 自己生成
            continue
        val = new_arch if name == "general.architecture" else field_value(f)
        w.add_key_value(name, val, f.types[0])
    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

if __name__ == "__main__":
    main()
