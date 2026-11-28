#pragma once

#include "ggml.h"

// CPU core islands: one persistent ggml threadpool per module, pinned to the cores of the core plan.
// Plan: OMNI_CPU_PLAN, entries "module=cpus:threads[:strict][:spin]" separated by '/' (cpus like "0-3" or "4,5,6");
// strict pins each thread to one core, otherwise the pool threads share all cores of the entry; spin makes the pool
// threads wait in their barriers by spinning, not sleeping.
// OMNI_CPU_PIN=0 turns pools and pinning off: the modules keep ggml's per-graph threads.

struct omni_cpu_pool {
    ggml_threadpool_t tp;
    int               n_threads;
};

// pool of a module, created on the first call; nullptr when pinning is off or the plan has no such module
const omni_cpu_pool * omni_cpu_pool_get(const char * module);

// pins the calling thread to the place of the module thread in its pool (worker 0 of the pool)
void omni_cpu_pin_thread(const char * module);
