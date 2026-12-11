# SM8750 tested configuration

This file is the configuration part of the run section of [README.md](../README.md). "Step 1" is the run command in that section.

### 5.1 Tested configuration

The command in step 1 is the configuration that we tested. It sets only these environment variables:

| Variable | Value | Function |
|---|---|---|
| `ADSP_LIBRARY_PATH` | `$PHONE_DIR/build/bin` | FastRPC loads `libggml-htp-v79.so` from this folder. |
| `LD_LIBRARY_PATH` | `$PHONE_DIR/build/bin` | Library search path on the CPU side. |
| `GGML_HEXAGON_NDEV` | `4` | Number of HTP sessions. The default is `1`. The device plan below needs `4`. |
| `GGML_HEXAGON_ARCH` | `79` | HTP version. Without this variable, the backend reads the version from the phone. |

The command gives these options to the test program. `run_perf.sh` also adds `--out-json` and `-o`.

| Option | Value | Function |
|---|---|---|
| `-m` | the Q4_0 LLM | LLM file. |
| `--vision`, `--audio`, `--tts` | the Q4_0 files | Encoder and TTS-LLM files. The defaults are the `*-F16.gguf` names. |
| `--drain-idle-ms` | `60000` | At the end, the program waits for TTS audio until no audio arrives for this time. The default is `3000`. |
| `--drain-max-ms` | `1200000` | Maximum time of this wait. The default is `120000`. |

The test program uses these defaults for the other options:

| Option | Default | Function |
|---|---|---|
| `--vpm-slot` | on | The program submits the image of a frame at the start of that frame. The vision encoder then selects its start time. |
| `--stream-interval <ms>` | `1000` | Time between two frames. `1000` gives real-time input. |
| `--test <prefix> <n>` | the default test case | Test case prefix and number of frames. |
| `-ngl <n>` | `99` | Number of LLM layers on the NPU. |
| `--wait-frame-ms <ms>` | `60000` | Maximum wait for the decision of one frame. |

All other settings are defaults in the code.
The test program sets these defaults only when the phone has the session `HTP3`. Thus `GGML_HEXAGON_NDEV=4` is necessary.

| Variable | Default | Function |
|---|---|---|
| `GGML_HEXAGON_PRIO` | `182,182,202,192` | DSP thread priority of HTP0 to HTP3. A lower value gives a higher priority. |
| `OMNI_LLM_DEVICES` | `HTP0,HTP1` | Devices of the LLM layers (prefill). |
| `OMNI_LLM_TENSOR_SPLIT` | `19.5,17.5` | Layer split. Layers 0-19 go to HTP0. Layers 20-35 and the output layer go to HTP1. |
| `OMNI_LLM_DECODE_CPU` | `1` | `1`: the LLM decode runs on the CPU. The prefill stays on the NPU. |
| `OMNI_APM_DEVICE` | `HTP1` | Device of the audio encoder. |
| `OMNI_VPM_DEVICE` | `HTP2` | Device of the vision encoder. |
| `OMNI_T2W_DEVICE` | `HTP3` | Device of token2mel (flow encoder and DiT). |

The library code has these defaults:

| Variable | Default | Function |
|---|---|---|
| `OMNI_VOC_DEVICE` | `cpu` | Device of the vocoder. |
| `OMNI_TTS_THREADS` | `2` | Number of CPU threads of the TTS-LLM. |
| `OMNI_CPU_PLAN` | see the next table | CPU core plan. |
| `OMNI_CPU_PIN` | not set | `0`: the code does not pin threads to CPU cores. |
| `GGML_HEXAGON_RPCWAIT` | `1` | `1`: the host thread sleeps in a FastRPC call until the NPU completes a batch. `0`: the host thread waits in `dspqueue_read`. |
| `GGML_HEXAGON_OPBATCH` | `1024` | Maximum number of operations in one NPU batch. |
| `OMNI_VPM_TS_POLICY` | `2` | Policy that selects the start time of the vision encoder and the patches to encode again. |
| `OMNI_VPM_TS_COMP` | `kv:128,kv:192,kv:384,kv:640,reuse` | Partial options of the vision encoder. `kv:N` encodes the N patches with the largest change again. The other patches use their cached K and V. `reuse` keeps the previous image result. |
| `OMNI_VPM_TS_LCAP_MS` | `900` | Limit of the predicted frame latency, in ms. A large option can run during the LLM decode only below this limit. |
| `OMNI_VPM_DIT_ARB` | `2` | NPU order between the vision encoder and the DiT. `2`: the DiT does not wait. The vision encoder waits until the current DiT window ends. |
| `OMNI_T2W_SCHED_LOG` | `0` | `1`: the log shows the graph splits and the time of each DiT window. |

The default CPU core plan is `voc=0-5:6:strict/llm=4-7:4:strict:spin/vpm=0-1:2/apm=4-5:2/tts=6-7:2`.
The format of one entry is `<pool>=<cores>:<threads>[:strict][:spin]`. A `/` separates the entries.
`strict` puts each thread on one core. `spin` makes the threads spin in their barriers, not sleep.

| Pool | CPU cores | Threads | Module |
|---|---|---|---|
| `voc` | 0-5 | 6 | vocoder |
| `llm` | 4-7 | 4 | LLM decode |
| `vpm` | 0-1 | 2 | CPU part of the vision encoder |
| `apm` | 4-5 | 2 | CPU part of the audio encoder |
| `tts` | 6-7 | 2 | TTS-LLM |

With these defaults, each module runs on these devices:

| Module | Device |
|---|---|
| Audio encoder (APM) | HTP1, CPU 4-5 |
| Vision encoder (VPM) | HTP2, CPU 0-1 |
| LLM prefill | HTP0 (layers 0-19), HTP1 (layers 20-35) |
| LLM decode | CPU 4-7 |
| TTS-LLM | CPU 6-7 |
| token2mel (flow encoder and DiT) | HTP3 |
| Vocoder | CPU 0-5 |
