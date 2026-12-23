# MiniCPM-o 4.5 Full-Duplex on Snapdragon 8 Elite (CPU + NPU)

This repository is the official implementation of our paper:

**[Enabling Real-Time Full-Duplex Omni-Modal Inference on Smartphones](https://arxiv.org/abs/2612.21977)**

To the best of our knowledge, this is the first open-source implementation to demonstrate near-real-time full-duplex audiovisual inference with MiniCPM-o 4.5 entirely on a smartphone.

This repository runs MiniCPM-o 4.5 in full-duplex mode on a Snapdragon 8 Elite phone (SM8750, Hexagon v79).
All work runs on the CPU and on the Hexagon NPU (HTP). The code does not use the GPU.
We tested only SM8750 with Hexagon v79. The build in this guide makes only the v79 HTP library.
The base of this code is llama.cpp-omni at upstream commit `8730567`.

[![arXiv](https://img.shields.io/badge/arXiv-2612.21977-b31b1b.svg)](https://arxiv.org/abs/2612.21977)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Android SM8750](https://img.shields.io/badge/Platform-Android%20SM8750-green)](#1-requirements)
[![Backends: CPU + Hexagon NPU](https://img.shields.io/badge/Backends-CPU%20%2B%20Hexagon%20NPU-purple)](docs/SM8750_CONFIG.md)

[Requirements](#1-requirements) | [Models](#2-models) | [Build](#3-build) | [Deploy](#4-deploy) | [Run](#5-run) | [Analyze](#6-analyze) | [Results](#7-results) | [Demo](#8-demo) | [Citation](#citation) | [Acknowledgements](#acknowledgements)

> **Highlight:** the e2e first response is 969 ms (P50) on SM8750, in run `npuduplex_20261206_1905`.

## Demo

https://github.com/user-attachments/assets/95713953-2179-4c6b-bed1-798008732c0a

- The model runs fully on the phone (CPU + NPU). The web server also runs on the phone.
- The computer does no inference. It only starts the program through `adb`, forwards the port and opens the web page. The page provides the camera, the microphone and the speaker.
- We use the camera of the computer, because the phone's own camera competes with the model for hardware resources and makes it much slower.
- Future work: remove the computer from the setup.

For the steps, see [section 8](#8-demo).

## 1. Requirements

| Item | Version that we used |
|---|---|
| Host OS | Ubuntu 22.04, x86_64 |
| Android NDK | r27d (27.3.13750724) |
| Hexagon SDK | 6.6.0.0, with Hexagon Tools 19.0.07 |
| CMake | 3.31.10 |
| Python | 3.10, with numpy (for the model conversion and the report) |
| Phone | Snapdragon 8 Elite (SM8750), Android 15, USB debugging on |
| adb | Android SDK Platform-Tools on the host |

- The Hexagon SDK does not include CMake. We used CMake 3.31.10 from the Python package `cmake`.
- The HTP library build needs CMake 3.22.2 or later (`ggml/src/ggml-hexagon/htp/CMakeLists.txt`).
- The backend loads the HTP library as an unsigned module. You do not have to sign the library.

## 2. Models

The phone needs these files in one folder. This guide calls this folder `$MODEL_DIR` on the host.

```text
$MODEL_DIR/
├── MiniCPM-o-4_5-Q4_0.gguf                 LLM, Q4_0
├── vision/MiniCPM-o-4_5-vision-Q4_0.gguf    vision encoder (VPM), Q4_0
├── audio/MiniCPM-o-4_5-audio-Q4_0.gguf      audio encoder (APM), Q4_0
├── tts/MiniCPM-o-4_5-tts-Q4_0.gguf          TTS-LLM, Q4_0
├── tts/MiniCPM-o-4_5-projector-F16.gguf     TTS projector, F16
└── token2wav-gguf/                          token2wav, F16
    ├── encoder.gguf                         flow encoder
    ├── flow_matching.gguf                   DiT (token2mel)
    ├── flow_extra.gguf
    ├── hifigan2.gguf                        vocoder
    └── prompt_cache.gguf                    reference speaker cache
```

The code reads the projector file and the token2wav files by fixed names. Keep these names.
The code expects `token2wav-gguf/` in the parent folder of the folder that contains the `--tts` file.

The model repository `openbmb/MiniCPM-o-4_5-gguf` on Hugging Face supplies the LLM in Q4_0.
It supplies the other files in F16.
Use the projector and the token2wav files without change.
Convert the vision encoder, the audio encoder and the TTS-LLM to Q4_0 with this procedure.
Do all steps on the host, in the repository root.

1. Set the two folders. `$HF_DIR` receives the downloaded files.
   ```bash
   HF_DIR=<HF_DIR>
   MODEL_DIR=<MODEL_DIR>
   ```
2. Download the files from Hugging Face (approximately 9 GB).
   ```bash
   for f in MiniCPM-o-4_5-Q4_0.gguf vision/MiniCPM-o-4_5-vision-F16.gguf audio/MiniCPM-o-4_5-audio-F16.gguf tts/MiniCPM-o-4_5-tts-F16.gguf tts/MiniCPM-o-4_5-projector-F16.gguf token2wav-gguf/encoder.gguf token2wav-gguf/flow_matching.gguf token2wav-gguf/flow_extra.gguf token2wav-gguf/hifigan2.gguf token2wav-gguf/prompt_cache.gguf; do mkdir -p "$HF_DIR/$(dirname $f)"; wget -c -O "$HF_DIR/$f" "https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf/resolve/main/$f"; done
   ```
3. Make the output folders.
   ```bash
   mkdir -p $MODEL_DIR/vision $MODEL_DIR/audio $MODEL_DIR/tts
   ```
4. Copy the LLM file, the projector file and the token2wav folder without change.
   ```bash
   cp $HF_DIR/MiniCPM-o-4_5-Q4_0.gguf $MODEL_DIR/
   ```
   ```bash
   cp $HF_DIR/tts/MiniCPM-o-4_5-projector-F16.gguf $MODEL_DIR/tts/
   ```
   ```bash
   cp -r $HF_DIR/token2wav-gguf $MODEL_DIR/
   ```
   Do not quantize the token2wav files.
   With a Q4_0 `hifigan2.gguf`, the vocoder stops with the message `f0_pred failed` and makes no audio.
5. Configure `llama-quantize` for the host.
   ```bash
   cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
   ```
6. Build `llama-quantize`.
   ```bash
   cmake --build build-host --target llama-quantize -j 8
   ```
7. Quantize the TTS-LLM to Q4_0. Keep `token_embd`, `emb_code` and `head_code` in F16.
   ```bash
   build-host/bin/llama-quantize --token-embedding-type f16 --tensor-type head_code=f16 --tensor-type emb_code=f16 $HF_DIR/tts/MiniCPM-o-4_5-tts-F16.gguf $MODEL_DIR/tts/MiniCPM-o-4_5-tts-Q4_0.gguf Q4_0
   ```
   The tensor `head_code` has 6562 columns. Q4_0 needs a column count that is a multiple of 32.
   Without the `head_code` override, `llama-quantize` stops with an error.
8. Convert the vision encoder and the audio encoder with `tools/omni/scripts/quantize_gguf_q4_0.py`.
   ```bash
   PYTHONPATH=gguf-py python3 tools/omni/scripts/quantize_gguf_q4_0.py $HF_DIR/vision/MiniCPM-o-4_5-vision-F16.gguf $MODEL_DIR/vision/MiniCPM-o-4_5-vision-Q4_0.gguf
   ```
   ```bash
   PYTHONPATH=gguf-py python3 tools/omni/scripts/quantize_gguf_q4_0.py $HF_DIR/audio/MiniCPM-o-4_5-audio-F16.gguf $MODEL_DIR/audio/MiniCPM-o-4_5-audio-Q4_0.gguf
   ```

We compared the output of steps 7 and 8 with the model files of the results in section 7. All files are byte-identical.
[tools/omni/scripts/README.md](tools/omni/scripts/README.md) describes the conversion scripts.

## 3. Build

1. Set the paths of the tools.
   ```bash
   export ANDROID_NDK=<ANDROID_NDK>
   export HEXAGON_SDK_ROOT=<HEXAGON_SDK_ROOT>
   export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07
   ```
2. Examine the CMake version. It must be 3.22.2 or later. We used 3.31.10.
   ```bash
   cmake --version
   ```
3. Configure the build in the repository root.
   ```bash
   cmake -S . -B build-android-npu -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16+bf16 -DGGML_HEXAGON=ON -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DPREBUILT_LIB_DIR=android_aarch64 -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
   ```
4. Build the HTP library and the test program.
   ```bash
   cmake --build build-android-npu --target htp-v79 llama-omni-perf-duplex -j 8
   ```

The build makes these two files:

- `build-android-npu/bin/llama-omni-perf-duplex`: the test program.
- `build-android-npu/ggml/src/ggml-hexagon/libggml-htp-v79.so`: the HTP library for Hexagon v79.

## 4. Deploy

The work folder on the phone has the same layout as the repository.
Thus `tools/omni/perf/run_perf.sh` and the test program find their files with their default paths.

1. Set the phone serial number and the work folder. `adb devices` shows the serial number.
   ```bash
   SERIAL=<SERIAL>
   PHONE_DIR=/data/local/tmp/omni
   ```
2. Make the folders on the phone.
   ```bash
   adb -s $SERIAL shell mkdir -p $PHONE_DIR/build/bin $PHONE_DIR/tools/omni/perf $PHONE_DIR/tools/omni/assets
   ```
3. Push the test program and the HTP library.
   ```bash
   adb -s $SERIAL push build-android-npu/bin/llama-omni-perf-duplex build-android-npu/ggml/src/ggml-hexagon/libggml-htp-v79.so $PHONE_DIR/build/bin/
   ```
4. Make the test program executable.
   ```bash
   adb -s $SERIAL shell chmod 755 $PHONE_DIR/build/bin/llama-omni-perf-duplex
   ```
5. Push the run script.
   ```bash
   adb -s $SERIAL push tools/omni/perf/run_perf.sh $PHONE_DIR/tools/omni/perf/
   ```
6. Push the test case and the reference voice.
   ```bash
   adb -s $SERIAL push tools/omni/assets/test_case tools/omni/assets/default_ref_audio $PHONE_DIR/tools/omni/assets/
   ```
7. Push the model folder (approximately 7 GB). The folder `$PHONE_DIR/model` must not exist before this step.
   ```bash
   adb -s $SERIAL push $MODEL_DIR $PHONE_DIR/model
   ```

## 5. Run

1. Run the test on the phone. The command keeps the output of the run in `run.log` on the host.
   One run takes approximately 2 minutes.
   ```bash
   adb -s $SERIAL shell "cd $PHONE_DIR && export LD_LIBRARY_PATH=$PHONE_DIR/build/bin ADSP_LIBRARY_PATH=$PHONE_DIR/build/bin GGML_HEXAGON_NDEV=4 GGML_HEXAGON_ARCH=79 && sh tools/omni/perf/run_perf.sh -m model/MiniCPM-o-4_5-Q4_0.gguf --vision model/vision/MiniCPM-o-4_5-vision-Q4_0.gguf --audio model/audio/MiniCPM-o-4_5-audio-Q4_0.gguf --tts model/tts/MiniCPM-o-4_5-tts-Q4_0.gguf --drain-idle-ms 60000 --drain-max-ms 1200000" 2>&1 | tee run.log
   ```
   The phone has no python3. Thus `run_perf.sh` stops after the run and does not make the report.
2. Pull the output folder to the host. The folder `./output` must not exist on the host before this step.
   ```bash
   adb -s $SERIAL pull $PHONE_DIR/tools/omni/output ./output
   ```

The file `output/perf_report.json` contains the time line of each frame and of each wav chunk.
The folder `output` also contains the text and the wav files that the model generates.
[docs/SM8750_CONFIG.md](docs/SM8750_CONFIG.md) lists the environment variables, the options and the defaults of the tested configuration.

### Test case format

A test case is a sequence of frames. One frame is one second of input. Each frame has these files:

- `<PREFIX>NNNN.wav`: 1 s of audio. The format is 16 kHz, mono, 16-bit PCM, with exactly 16000 samples.
- `<PREFIX>NNNN.jpg`: one camera image. This file is optional.

`NNNN` is the frame index with four digits. The first frame has the index `0000`.

The default test case is in `tools/omni/assets/test_case/duplex_omni_test_case/`.
It has 36 frames, `duplex_omni_test_case_0000` to `duplex_omni_test_case_0035`.
To use a different test case, add `--test <PREFIX> <N>` to the `run_perf.sh` command.
`<PREFIX>` includes the folder, for example `tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_`.
`<N>` is the number of frames.

## 6. Analyze

1. Make the report on the host.
   ```bash
   python3 tools/omni/perf/analyze_perf.py output/perf_report.json --md output/perf_report.md
   ```

The e2e first response is the time from the push of the first frame of a SPEAK turn to the first wav of that turn.
The first wav is the first finished wav chunk that the vocoder gives to the test program.

## 7. Results

Run `npuduplex_20261206_1905` used SM8750, Android 15, screen on, battery 85 % and the default test case (36 frames). The CPU frequency limit at the start was 2.40 / 4.32 GHz (CPU 0-5 / CPU 6-7). The code was commit `801db5c` with `--vpm-slot` (now the default), with the model files of section 2.

| SPEAK turn | e2e first response (ms) |
|---|---|
| 1 | 1091 |
| 2 | 969 |
| 3 | 864 |
| P50 | 969 |

The values change from run to run.

## 8. Demo

The demo is a real full-duplex conversation with the model.
The phone does all the inference, with the same settings as the test program in section 5.
A browser on a laptop sends the camera images and the microphone audio to the phone, and plays the reply.

The data path is: laptop browser, SSH tunnel, server host, `adb forward`, phone port `127.0.0.1:8080`.
Browsers give camera and microphone access only to `https` pages and to `localhost` pages.
Thus the SSH tunnel must end at `localhost` on the laptop.
The command `adb forward` listens on `localhost` of the host that runs the `adb` server.
Thus the SSH tunnel must go to that host.
If you use `adb` in a container with the `adb` server on the container host, the forward is on the container host.

Use the variables `SERIAL` and `PHONE_DIR` of section 4. To use a port other than `8080`, change `8080` in steps 4 to 7.

1. Build the demo program on the host, in the repository root.
   ```bash
   cmake --build build-android-npu --target llama-omni-demo-duplex -j 8
   ```
2. Push the demo program and the demo page.
   ```bash
   adb -s $SERIAL push build-android-npu/bin/llama-omni-demo-duplex $PHONE_DIR/build/bin/
   ```
   ```bash
   adb -s $SERIAL shell chmod 755 $PHONE_DIR/build/bin/llama-omni-demo-duplex
   ```
   ```bash
   adb -s $SERIAL shell mkdir -p $PHONE_DIR/tools/omni/demo
   ```
   ```bash
   adb -s $SERIAL push tools/omni/demo/demo-duplex.html $PHONE_DIR/tools/omni/demo/
   ```
3. Make sure that no other program uses the NPU of the phone.
4. On the server host, start the demo program on the phone. Keep this terminal open.
   ```bash
   adb -s $SERIAL shell -t "cd $PHONE_DIR && export LD_LIBRARY_PATH=$PHONE_DIR/build/bin ADSP_LIBRARY_PATH=$PHONE_DIR/build/bin GGML_HEXAGON_NDEV=4 GGML_HEXAGON_ARCH=79 && build/bin/llama-omni-demo-duplex -m model/MiniCPM-o-4_5-Q4_0.gguf --vision model/vision/MiniCPM-o-4_5-vision-Q4_0.gguf --audio model/audio/MiniCPM-o-4_5-audio-Q4_0.gguf --tts model/tts/MiniCPM-o-4_5-tts-Q4_0.gguf --port 8080"
   ```
   Wait for the line `[demo] ready: http://localhost:8080`. The program only serves the page now. It does not load the models.
5. On the server host, in a second terminal, forward the port to the phone.
   ```bash
   adb -s $SERIAL forward tcp:8080 tcp:8080
   ```
6. On the laptop, open the SSH tunnel to the server host. Keep this terminal open.
   ```bash
   ssh -N -L 8080:localhost:8080 <USER>@<SERVER_HOST>
   ```
7. On the laptop, open `http://localhost:8080` in Chrome or Firefox.
   Select the camera. Click **Start**. Let the browser use the camera and the microphone.
   **Start** loads the models. This takes approximately 25 s. Speak after the page shows `in session`.
   Use headphones. The page uses echo cancellation, but the sound of a speaker can go back into the microphone.
8. To stop, click **Stop** on the page first. Then push Ctrl-C in the terminal of step 4.
   If the program continues to run, stop it with this command:
   ```bash
   adb -s $SERIAL shell pkill -f llama-omni-demo-duplex
   ```
9. On the server host, remove the forward.
   ```bash
   adb -s $SERIAL forward --remove tcp:8080
   ```

The page shows the camera image, the state LISTEN or SPEAK, the text of the model and the first response of each turn.
The first response has the definition of section 6: it is the time to the first audio chunk.
This chunk can start with silence. Thus you hear the first word later than this time.
The page sends 1 s of audio (16 kHz) and one camera image (540 x 960 JPEG) each second.
The phone submits the image at once and the audio 1 s later, as the test program does (`--vpm-slot`).
If the next message arrives before this time, the phone submits the audio at once. Thus a network delay does not stay.
The page plays the reply with a jitter buffer of 200 ms (`JITTER_MS` in `tools/omni/demo/demo-duplex.html`).
The time from the end of one second of audio to the start of the first audio chunk has these parts:

- 1 s, because the phone submits the audio 1 s after it receives it.
- The first response.
- The network time in the two directions.
- The jitter buffer.

Each **Start** is a new conversation. **Stop** ends the inference and removes the models from memory.
If you close or refresh the page, the inference also ends. The demo program continues to serve the page.

Use the camera and microphone of a computer, because the phone's camera competes with the model for hardware resources and makes it much slower.
Open the page on that computer through `adb forward`. If that computer runs the `adb` server, step 6 is not necessary.
The phone browser can also open the page after step 4.

`tools/omni/demo/demo-replay.py` sends a test case through the WebSocket of the demo program, one frame each second.
It writes `perf_report.json` for `analyze_perf.py` (section 6). It needs only the Python standard library.

```bash
python3 tools/omni/demo/demo-replay.py ws://localhost:8080/ws tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_ 36 demo-output
```

## Citation

If you find our work or this repository useful in your research, please cite our paper:

```bibtex
@article{zou2026enabling,
  title   = {Enabling Real-Time Full-Duplex Omni-Modal Inference on Smartphones},
  author  = {Zou, Hailong and Lin, Kaiwen and Li, Maoliang and Han, Taohong and Chen, Jiayu and Zheng, Zihao and Yang, Jiawei and Chi, Haoze and Chen, Xiang},
  journal = {arXiv preprint arXiv:2612.21977},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.21977}
}
```

## Acknowledgements

- [llama.cpp](https://github.com/ggml-org/llama.cpp): the inference engine and the ggml library.
- [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni): the omni-modal and full-duplex runtime that is the base of this repository.
- [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o): the MiniCPM-o 4.5 model.

The code in this repository uses the MIT License. See [LICENSE](LICENSE). The model files are not in this repository.
