#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

// per-thread timing, for profiling
// get the functions with ggml_backend_reg_get_proc_address(reg, "<name in quotes below>")

#define GGML_HEXAGON_N_MODULES 8

struct ggml_hexagon_thread_stats {
    uint64_t lock_wait_us[GGML_HEXAGON_N_MODULES]; // waiting for a session op_mutex, by the module holding it
    uint64_t dsp_wait_us;                          // blocked in dspqueue_read for batch responses
    uint64_t exec_us;                              // DSP time spent processing the batches
    uint64_t vtcm_wait_us;                         // DSP time spent waiting for VTCM before the batches
};

// "ggml_backend_hexagon_set_thread_module": module of the calling thread, 0 .. GGML_HEXAGON_N_MODULES-1
typedef void (*ggml_backend_hexagon_set_thread_module_t)(int module);
// "ggml_backend_hexagon_get_thread_stats": counters of the calling thread since it started
typedef void (*ggml_backend_hexagon_get_thread_stats_t)(struct ggml_hexagon_thread_stats * stats);

#ifdef  __cplusplus
}
#endif
