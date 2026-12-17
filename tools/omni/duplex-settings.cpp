#include "duplex-settings.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

std::string omni_duplex_settings(common_params & params) {
    // HTP 会话的 DSP 优先级（QuRT 线程优先级，数值小 = 优先级高），按 HTP0-3 顺序；环境变量优先。
    // 必须在第一个 ggml_backend 调用（它打开会话）之前设好。默认 LLM（HTP0、HTP1 含 APM）最高，DiT（HTP3）次之，
    // VPM（HTP2）最低。相隔 10：持有 VTCM 的会话把自己的优先级降 10（htp/main.c vtcm_acquire），请求方数值小于
    // 持有方 + 10 才抢得到，所以低一级的会话抢不到高一级的，同级的仍互相让出。
    setenv("GGML_HEXAGON_PRIO", "182,182,202,192", 0);
    // Hexagon 构建默认 token2mel 走 HTP3（sched）；其他构建保持 "gpu"（先 GPU，没有则 CPU）
    std::string token2wav_device = ggml_backend_dev_by_name("HTP3") ? "HTP3" : "gpu";
    if (const char * v = std::getenv("OMNI_T2W_DEVICE")) {
        if (*v) token2wav_device = v;
    }
    // Hexagon 构建默认 LLM decode 在 CPU 上（omni.cpp OMNI_LLM_DECODE_CPU）：decode 受内存带宽限制，HVX 上 M=1 用不上 HMX；
    // 放到 CPU 上把 NPU 时间让给 VPM/APM/prefill/DiT。prefill 仍在 HTP0/HTP1
    if (ggml_backend_dev_by_name("HTP3")) {
        setenv("OMNI_LLM_DECODE_CPU", "1", 0);
    }
    // 环境变量里的设备名是用户输入：名字不存在就停
    auto env_device = [](const char * var, const std::string & name) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            fprintf(stderr, "Error: %s: no device named \"%s\"\n", var, name.c_str());
            std::exit(1);
        }
        return dev;
    };
    // 编码器设备：vision.cpp / audition.cpp 读这两个变量；没设且默认设备存在时在这里填默认值
    auto encoder_device = [&](const char * var, const char * def) {
        if (const char * v = std::getenv(var)) {
            env_device(var, v);
        } else if (ggml_backend_dev_by_name(def)) {
            setenv(var, def, 1);
        }
    };
    encoder_device("OMNI_VPM_DEVICE", "HTP2");  // VPM 独占 HTP2
    encoder_device("OMNI_APM_DEVICE", "HTP1");  // APM 与 LLM 第 20-35 层共用 HTP1
    // LLM 层的设备与切分比例（同 llama --device / --tensor-split）。有 4 个 HTP 会话时默认 HTP0,HTP1 + 19.5,17.5：
    // -ngl 99 时 llama 把 36 层加输出层按 37 份切，第 il 层放在累计比例首个大于 il/37 的设备上。分界 19.5/37
    // 落在第 19 层（19/37）和第 20 层（20/37）之间 → HTP0 第 0-19 层，HTP1 第 20-35 层和输出层。
    // 20,16 的分界 20/36 > 20/37，会得到 21 + 15 层。
    std::vector<ggml_backend_dev_t> llm_devices;
    std::vector<float>              llm_split;
    if (const char * v = std::getenv("OMNI_LLM_DEVICES")) {
        for (const auto & name : string_split<std::string>(v, ',')) {
            llm_devices.push_back(env_device("OMNI_LLM_DEVICES", name));
        }
    } else if (ggml_backend_dev_by_name("HTP3")) {
        llm_devices = { ggml_backend_dev_by_name("HTP0"), ggml_backend_dev_by_name("HTP1") };
        llm_split   = { 19.5f, 17.5f };
    }
    if (const char * v = std::getenv("OMNI_LLM_TENSOR_SPLIT")) {
        llm_split = string_split<float>(v, ',');
    }

    if (!llm_devices.empty()) {
        params.devices = llm_devices;
        params.devices.push_back(nullptr);
    }
    std::copy(llm_split.begin(), llm_split.end(), params.tensor_split);

    {
        const char * seed_env = std::getenv("OMNI_SAMPLER_SEED");
        uint32_t     seed     = seed_env ? (uint32_t) std::strtoul(seed_env, nullptr, 10) : 42u;
        params.sampling.seed  = seed;
    }
    // Duplex LLM sampling of the official MiniCPM-o 4.5 demo (core/schemas/duplex.py)
    params.sampling.temp           = 0.7f;
    params.sampling.top_k          = 20;
    params.sampling.top_p          = 0.8f;
    params.sampling.penalty_repeat = 1.05f;
    params.sampling.penalty_last_n = 512;
    return token2wav_device;
}
