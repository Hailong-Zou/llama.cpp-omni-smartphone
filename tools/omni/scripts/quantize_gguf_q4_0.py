#!/usr/bin/env python3
"""quantize_gguf_q4_0.py <in.gguf> <out.gguf>

对任意 gguf 做 Q4_0 量化(私有架构专用;llama 系架构请直接用 llama-quantize)。
- 规则:浮点(F32/F16)张量且最后一维(行宽)能被 32 整除 → Q4_0;其余原样拷贝。
- 编码逐位对齐 ggml 参考实现 ggml-quants.c quantize_row_q4_0_ref:
    d = signed_max / -8;  id = d ? 1/d : 0
    q = clamp(round_half_away(x*id), -8, 7) + 8   ∈ [0,15]
    nibble 打包:第 j 字节 = 前16个权重的低半字节 | 后16个权重(j+16)的高半字节
  (roundf 的"半远离零"与 fp16 的 RNE 转换均按 ggml 语义实现)
- general.file_type 更新为 MOSTLY_Q4_0。
"""
import sys
import numpy as np
import gguf

def q4_0_encode(w32):                       # w32: (n,32) float32
    amax = np.max(np.abs(w32), axis=1)
    sidx = np.argmax(np.abs(w32), axis=1)
    smax = w32[np.arange(len(w32)), sidx]   # signed max-magnitude
    d = smax / -8.0
    idv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    # 官方 quantize_row_q4_0: xi = MIN(15, (int8_t)(x + 8.5f)) —— +8.5 后向零截断
    v = w32 * idv[:, None]
    q = np.floor(v + 8.5)                                   # x+8.5 ≥ 0.5,截断==向下取整
    q = np.clip(q, 0, 15).astype(np.uint8)                  # MIN(15,·),下限安全钳位
    lo = q[:, :16]; hi = q[:, 16:]
    qs = (lo | (hi << 4)).astype(np.uint8)                  # (n,16)
    dh = d.astype(np.float16)                               # RNE,同 GGML_FP32_TO_FP16
    # block 布局: 2B fp16 d + 16B qs → 18B/32权重
    blob = np.zeros((len(w32), 18), dtype=np.uint8)
    blob[:, :2] = dh.view(np.uint8).reshape(-1, 2)
    blob[:, 2:] = qs
    return blob.reshape(-1)

def main():
    inp, out = sys.argv[1], sys.argv[2]
    r = gguf.GGUFReader(inp)
    w = gguf.GGUFWriter(out, arch=None)
    n_q, n_keep, elems_q = 0, 0, 0
    for name, f in r.fields.items():
        if name.startswith("GGUF."):
            continue
        if name == "general.file_type":
            w.add_key_value(name, gguf.LlamaFileType.MOSTLY_Q4_0, gguf.GGUFValueType.UINT32)
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.STRING:
            w.add_key_value(name, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"), t)
        elif t == gguf.GGUFValueType.ARRAY:                 # data=元素 parts 下标列表
            et = f.types[1]
            vals = []
            for i in f.data:
                p = f.parts[int(i)]
                vals.append(bytes(p).decode("utf-8", "replace") if et == gguf.GGUFValueType.STRING
                           else (p[0].item() if p.dtype.kind in "fb" else int(p[0])))
            w.add_key_value(name, vals, t)
        else:
            a = f.parts[f.data[0]]
            w.add_key_value(name, a[0].item() if a.dtype.kind == "f" else (bool(a[0]) if t == gguf.GGUFValueType.BOOL else int(a[0])), t)
    for t in r.tensors:
        data = t.data
        # 仅量化二维以上的 .weight(矩阵权重);bias/嵌入表奇形/一维参数一律保留原类型
        if (int(t.tensor_type) in (0, 1) and t.name.endswith(".weight")
                and len(data.shape) >= 2 and int(data.shape[-1]) % 32 == 0):
            rows = int(np.prod(data.shape[:-1]))       # 行数(除 ne0 外各维乘积,np 序)
            cols = int(data.shape[-1])                 # ne0 = 行宽(块量化轴)
            w32 = np.ascontiguousarray(data.astype(np.float32)).reshape(-1, 32)
            # 关键:按 (rows, 每行字节数) 二维形状写入——writer 用 quant_shape_from_byte_shape
            # 从字节形状反推逻辑形状(gguf_writer.py:360),传 1-D 扁数组会把张量形状写成 1 维!
            blob = q4_0_encode(w32).reshape(rows, cols // 32 * 18)
            w.add_tensor(t.name, blob, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
            n_q += 1; elems_q += w32.size
        else:
            w.add_tensor(t.name, data, raw_dtype=gguf.GGMLQuantizationType(int(t.tensor_type)))
            n_keep += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"quantized tensors: {n_q} ({elems_q} elems), kept as-is: {n_keep}")

if __name__ == "__main__":
    main()
