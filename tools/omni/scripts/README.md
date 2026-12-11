# GGUF conversion scripts

Run the commands from the repository root. Build `build-host/bin/llama-quantize` as section 2 of [README.md](../../../README.md) tells.

The script `quantize_gguf_q4_0.py` quantizes a tensor to Q4_0 when all these conditions are true:

- The tensor type is F32 or F16.
- The tensor name ends with `.weight`.
- The tensor has two or more dimensions.
- The row width is a multiple of 32.

The script copies all other tensors and all metadata without change. It sets `general.file_type` to Q4_0.
The script encodes Q4_0 blocks in the same way as `quantize_row_q4_0_ref` in ggml.

Note: `llama-quantize` accepts only the architectures in `src/llama-arch.cpp`.
For a file with a different architecture, you can use `tools/omni/scripts/patch_gguf_arch.py` with `llama-quantize`:

1. Write `clip` into `general.architecture`. The `clip` entry is a dummy architecture for `llama-quantize`.

   ```bash
   PYTHONPATH=gguf-py python3 tools/omni/scripts/patch_gguf_arch.py <IN> <TMP_CLIP> clip
   ```

2. Quantize the file with `llama-quantize`.

   ```bash
   build-host/bin/llama-quantize <TMP_CLIP> <TMP_Q4_0> Q4_0
   ```

3. Write the original architecture name into `general.architecture` again.

   ```bash
   PYTHONPATH=gguf-py python3 tools/omni/scripts/patch_gguf_arch.py <TMP_Q4_0> <OUT> <ARCH>
   ```

Our model files do not use this method.
