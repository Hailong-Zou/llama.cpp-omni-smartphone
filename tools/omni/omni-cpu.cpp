#include "omni-cpu.h"

#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

// voc: the vocoder (the T2W thread is worker 0, on cpu5); llm: the decode (and lm_head) workers on cpu4-6, the LLM
// thread on cpu7; the encoder thread (VPM) and its worker on cpu0-1, the APM thread and its worker on cpu4-5; the TTS-LLM
// on cpu6-7. The vocoder and the TTS-LLM run between the decode of one chunk and the decode of the next (run
// npuduplex_20261206_1712: the vocoder overlapped a decode in 2 of 15 windows, the TTS-LLM in none), so they take the
// idle decode cores; their output does not depend on the thread count. The decode workers spin in their barriers:
// the WALT governor sets the clock from busy time, and with sleeping barriers the decode cores ran at about 2.5 GHz
// of 3.5 / 4.3 GHz (run npuduplex_20261127_2025)
static const char * k_default_plan = "voc=0-5:6:strict/llm=4-7:4:strict:spin/vpm=0-1:2/apm=4-5:2/tts=6-7:2";

struct omni_cpu_entry {
    std::vector<int> cpus;   // ascending
    int              n_threads = 0;
    bool             strict    = false;
    bool             spin      = false;
    omni_cpu_pool    pool      = { nullptr, 0 };
};

static std::mutex                            g_cpu_mutex;
static std::map<std::string, omni_cpu_entry> g_cpu_plan;
static bool                                  g_cpu_init = false;

static std::vector<std::string> omni_cpu_split(const std::string & s, char delim) {
    std::vector<std::string> out;
    std::stringstream        ss(s);
    std::string              item;
    while (std::getline(ss, item, delim)) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

static void omni_cpu_init_locked() {
    g_cpu_init = true;
    const char * pin = std::getenv("OMNI_CPU_PIN");
    if (pin && std::strcmp(pin, "0") == 0) {
        printf("omni-cpu: pinning off (OMNI_CPU_PIN=0)\n");
        return;
    }
    const char * plan = std::getenv("OMNI_CPU_PLAN");
    for (const std::string & entry : omni_cpu_split(plan ? plan : k_default_plan, '/')) {
        const size_t                   eq    = entry.find('=');
        const std::vector<std::string> parts = omni_cpu_split(entry.substr(eq + 1), ':');
        omni_cpu_entry                 e;
        for (const std::string & range : omni_cpu_split(parts[0], ',')) {
            const size_t dash = range.find('-');
            const int    lo   = std::atoi(range.c_str());
            const int    hi   = dash == std::string::npos ? lo : std::atoi(range.c_str() + dash + 1);
            for (int c = lo; c <= hi; c++) {
                e.cpus.push_back(c);
            }
        }
        e.n_threads = std::atoi(parts[1].c_str());
        for (size_t k = 2; k < parts.size(); k++) {
            e.strict |= parts[k] == "strict";
            e.spin   |= parts[k] == "spin";
        }
        g_cpu_plan[entry.substr(0, eq)] = e;
    }
}

// the cores of worker 0 (the module thread): with strict placement ggml gives workers 1..n-1 the first n-1 cores
// of the mask and worker 0 the next one (ggml_threadpool_new_impl)
static std::vector<int> omni_cpu_main_cpus(const omni_cpu_entry & e) {
    if (!e.strict) {
        return e.cpus;
    }
    return { e.cpus[(e.n_threads - 1) % e.cpus.size()] };
}

static std::string omni_cpu_list(const std::vector<int> & cpus) {
    std::string s;
    for (int c : cpus) {
        s += (s.empty() ? "" : ",") + std::to_string(c);
    }
    return s;
}

const omni_cpu_pool * omni_cpu_pool_get(const char * module) {
    std::lock_guard<std::mutex> lock(g_cpu_mutex);
    if (!g_cpu_init) {
        omni_cpu_init_locked();
    }
    auto it = g_cpu_plan.find(module);
    if (it == g_cpu_plan.end()) {
        return nullptr;
    }
    omni_cpu_entry & e = it->second;
    if (!e.pool.tp) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(e.n_threads);
        for (int c : e.cpus) {
            tpp.cpumask[c] = true;
        }
        tpp.strict_cpu = e.strict;
        // poll 0: idle workers sleep, ggml_barrier spins only briefly, then sleeps; poll 1: barriers only spin, idle
        // workers spin about a millisecond for the next graph, then sleep
        tpp.poll       = e.spin ? 1 : 0;
        tpp.paused     = true;  // pins no thread now: the first graph pins its caller as worker 0
        e.pool         = { ggml_threadpool_new(&tpp), e.n_threads };
        printf("omni-cpu: pool %s: %d threads on cpus %s%s, module thread on cpus %s\n", module, e.n_threads,
               omni_cpu_list(e.cpus).c_str(), e.strict ? " (strict)" : "", omni_cpu_list(omni_cpu_main_cpus(e)).c_str());
    }
    return &e.pool;
}

void omni_cpu_pin_thread(const char * module) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lock(g_cpu_mutex);
    if (!g_cpu_init) {
        omni_cpu_init_locked();
    }
    auto it = g_cpu_plan.find(module);
    if (it == g_cpu_plan.end()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : omni_cpu_main_cpus(it->second)) {
        CPU_SET(c, &set);
    }
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void) module;
#endif
}
