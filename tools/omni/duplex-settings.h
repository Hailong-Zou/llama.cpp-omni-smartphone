#pragma once

#include "common.h"

#include <string>

// Tuned full-duplex settings for SM8750, used by perf-duplex and demo-duplex.
// Call it before the first ggml_backend call: that call opens the HTP sessions with their DSP priorities.
// Environment variables that are set before the call override the defaults.
//   DSP priorities  : GGML_HEXAGON_PRIO=182,182,202,192 (HTP0-3).
//   Device placement: only when the session HTP3 exists (GGML_HEXAGON_NDEV=4).
//                     LLM layers on HTP0,HTP1 with the split 19.5,17.5 (OMNI_LLM_DEVICES, OMNI_LLM_TENSOR_SPLIT),
//                     LLM decode on the CPU (OMNI_LLM_DECODE_CPU=1), VPM on HTP2 (OMNI_VPM_DEVICE),
//                     APM on HTP1 (OMNI_APM_DEVICE), token2mel on HTP3 (OMNI_T2W_DEVICE).
//   CPU core plan   : the default plan of omni-cpu.cpp (OMNI_CPU_PLAN). This function does not set it.
//   vpm-slot mode   : the caller submits the image of a chunk with omni_duplex_push_image_slot at the chunk start
//                     and the audio with omni_duplex_push_frame at the chunk end, 1 s later. The VPM policy is the
//                     default of omni.cpp (OMNI_VPM_TS_*).
//   Sampler seed    : OMNI_SAMPLER_SEED, else 42.
//   LLM sampling    : the official duplex values: temp 0.7, top_k 20, top_p 0.8, repetition penalty 1.05 over the
//                     last 512 sampled tokens (see duplex_sample in omni.cpp).
// Sets params.devices, params.tensor_split and params.sampling. Returns the token2wav device for omni_init.
std::string omni_duplex_settings(common_params & params);
