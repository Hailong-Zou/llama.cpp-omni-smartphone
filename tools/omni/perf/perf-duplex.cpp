/**
 * 双工 (Duplex) 性能 / 可行性 Profiling
 *
 * 目标：在不侵入 omni.cpp 推理流程的前提下，复刻 test-duplex.cpp 的
 *       push_frame / wait_next_frame 流程，额外通过 *已存在* 的
 *       ctx_omni->audio_output_cb 钩子采集「每个 wav chunk 落盘时刻 + 时长」，
 *       最终把每帧 LLM 判定延迟 + 音频生成时间线写成 JSON，交给
 *       analyze_perf.py 产出「该机器能否支撑双工」的报告。
 *
 * 与 test-duplex.cpp 的唯一区别：
 *   1. 注册 audio_output_cb 采集音频时间线（零修改 omni.cpp）。
 *   2. 用统一的 session 时钟给所有事件打相对时间戳。
 *   3. 把 frame 结果 + audio chunk 时间线序列化成 JSON。
 *
 * 判据参考（详见 DUPLEX_PROFILING.md）：
 *   - 每帧 push->判定 (ms_total) 的 P95 < 进帧间隔（默认 1000ms），否则跟不上实时进帧。
 *   - 首响 e2e：SPEAK 轮首帧 push -> 该轮首个 wav；P95 < 进帧间隔。
 *   - TTS RTF：LLM 判定完成 (t_done) -> 该轮末 wav / 音频时长；平均 < 1.0。
 *   - e2e RTF（仅展示）：首帧 push -> 末 wav / 音频时长，含 LLM 等待。
 */

#include "omni-impl.h"
#include "omni.h"

#include "arg.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <signal.h>
#endif

static volatile bool g_is_interrupted = false;

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (g_is_interrupted) _exit(1);
        g_is_interrupted = true;
    }
}
#endif

// ==================== session 时钟 ====================
// 所有事件（push / frame done / audio chunk）都用相对于 g_t0 的毫秒数，
// 方便 Python 端在同一条时间线上对齐。

static std::chrono::high_resolution_clock::time_point g_t0;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - g_t0).count();
}

// ==================== 采集到的数据 ====================

struct AudioChunkRecord {
    double t_complete_ms = 0;  // 相对 session 时钟：该 wav chunk 落盘/回调时刻
    int    n_samples     = 0;
    int    sample_rate   = 0;
    double duration_s    = 0;  // n_samples / sample_rate
    bool   is_final      = false;
    int    audio_turn_id = -1; // 按 is_final 切分的音频轮次 id（0,1,2,...）
};

struct FrameRecord {
    int64_t user_seq      = 0;
    int64_t frame_id      = -1;
    double  t_push_ms     = 0;  // 相对 session 时钟：push_frame 时刻
    double  t_done_ms     = 0;  // 相对 session 时钟：result 出队时刻
    bool    ok            = false;
    bool    is_speak      = false;
    int     speak_turn_id = -1; // 连续 SPEAK 帧共享同一 id；LISTEN 为 -1
    double  ms_decode     = 0;
    double  ms_total      = 0;
    int     n_past_after  = 0;
    int     text_len      = 0;
    std::string text;           // 仅取前 80 字节，JSON 转义
};

struct PerfCollector {
    std::mutex                    mtx;
    std::vector<AudioChunkRecord> audio;          // audio_output_cb 采集
    std::unordered_map<int64_t, double> push_ms;  // frame_id -> push 时刻
    std::vector<FrameRecord>      frames;
    int  next_speak_turn_id = 0;
    bool in_speak_turn      = false;
    int  cur_speak_turn_id  = -1;
    int  cur_audio_turn_id  = 0;
    bool drain_ok           = true;   // 末尾 TTS 排空是否成功(超时=false,写入 JSON 的 drain 字段)
};

static PerfCollector g_perf;

// ==================== 模型路径解析（复用 test-duplex 逻辑） ====================

struct TestModelPaths {
    std::string llm, vision, audio, tts, projector, vision_coreml, base_dir;
};

static std::string get_parent_dir(const std::string & path) {
    size_t last_slash = path.find_last_of("/\\");
    return (last_slash != std::string::npos) ? path.substr(0, last_slash) : ".";
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) { fclose(f); return true; }
    return false;
}

static TestModelPaths resolve_model_paths(const std::string & llm_path) {
    TestModelPaths p;
    p.llm = llm_path;
    p.base_dir = get_parent_dir(llm_path);
    p.vision        = p.base_dir + "/vision/MiniCPM-o-4_5-vision-F16.gguf";
    p.audio         = p.base_dir + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    p.tts           = p.base_dir + "/tts/MiniCPM-o-4_5-tts-F16.gguf";
    p.projector     = p.base_dir + "/tts/MiniCPM-o-4_5-projector-F16.gguf";
    p.vision_coreml = p.base_dir + "/vision/coreml_minicpmo45_vit_all_f16.mlmodelc";
    return p;
}

// ==================== JSON 序列化（手写，无外部依赖） ====================

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    return out;
}

static bool write_json_report(const std::string & path,
                              int    interval_ms,
                              int    n_threads,
                              int    sample_rate_hint,
                              const std::string & llm_path,
                              const std::string & vision_backend,
                              bool   use_tts,
                              int    media_type) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "[perf] 无法写 JSON: %s\n", path.c_str());
        return false;
    }

    std::lock_guard<std::mutex> lk(g_perf.mtx);

    fprintf(f, "{\n");
    fprintf(f, "  \"meta\": {\n");
    fprintf(f, "    \"stream_interval_ms\": %d,\n", interval_ms);
    fprintf(f, "    \"n_threads\": %d,\n", n_threads);
    fprintf(f, "    \"sample_rate_hint\": %d,\n", sample_rate_hint);
    fprintf(f, "    \"llm_path\": \"%s\",\n", json_escape(llm_path).c_str());
    fprintf(f, "    \"vision_backend\": \"%s\",\n", json_escape(vision_backend).c_str());
    fprintf(f, "    \"use_tts\": %s,\n", use_tts ? "true" : "false");
    fprintf(f, "    \"media_type\": %d,\n", media_type);
    fprintf(f, "    \"drain\": %s\n", g_perf.drain_ok ? "true" : "false");
    fprintf(f, "  },\n");

    // frames
    fprintf(f, "  \"frames\": [\n");
    for (size_t i = 0; i < g_perf.frames.size(); ++i) {
        const auto & fr = g_perf.frames[i];
        fprintf(f,
            "    {\"user_seq\": %lld, \"frame_id\": %lld, \"t_push_ms\": %.3f, "
            "\"t_done_ms\": %.3f, \"ok\": %s, \"is_speak\": %s, \"speak_turn_id\": %d, "
            "\"ms_decode\": %.3f, \"ms_total\": %.3f, \"n_past_after\": %d, "
            "\"text_len\": %d, \"text\": \"%s\"}%s\n",
            (long long)fr.user_seq, (long long)fr.frame_id, fr.t_push_ms,
            fr.t_done_ms, fr.ok ? "true" : "false", fr.is_speak ? "true" : "false",
            fr.speak_turn_id, fr.ms_decode, fr.ms_total, fr.n_past_after, fr.text_len,
            json_escape(fr.text).c_str(),
            (i + 1 < g_perf.frames.size()) ? "," : "");
    }
    fprintf(f, "  ],\n");

    // audio chunks
    fprintf(f, "  \"audio_chunks\": [\n");
    for (size_t i = 0; i < g_perf.audio.size(); ++i) {
        const auto & a = g_perf.audio[i];
        fprintf(f,
            "    {\"t_complete_ms\": %.3f, \"n_samples\": %d, \"sample_rate\": %d, "
            "\"duration_s\": %.4f, \"is_final\": %s, \"audio_turn_id\": %d}%s\n",
            a.t_complete_ms, a.n_samples, a.sample_rate, a.duration_s,
            a.is_final ? "true" : "false", a.audio_turn_id,
            (i + 1 < g_perf.audio.size()) ? "," : "");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");

    fclose(f);
    return true;
}

// ==================== 双工 profiling 核心 ====================

static void duplex_perf_run(struct omni_context * ctx_omni,
                            const std::string & data_path_prefix,
                            int cnt,
                            int stream_interval_ms,
                            int img_lead_ms,
                            int wait_frame_ms,
                            bool vpm_slot) {
    printf("\n=== Duplex perf: %d chunks, interval=%dms, img lead=%dms ===\n", cnt, stream_interval_ms, img_lead_ms);

    std::vector<OmniDuplexFrame> frames(cnt);
    for (int il = 0; il < cnt; ++il) {
        char idx[16]; snprintf(idx, sizeof(idx), "%04d", il);
        frames[il].aud_fname = data_path_prefix + idx + ".wav";
        std::string img = data_path_prefix + idx + ".jpg";
        if (file_exists(img)) frames[il].img_fname = img;
        frames[il].user_seq = il + 1;
        if (!file_exists(frames[il].aud_fname)) {
            fprintf(stderr, "[错误] 音频不存在: %s\n", frames[il].aud_fname.c_str());
            return;
        }
    }

    if (!omni_duplex_session_begin(ctx_omni, /*voice_audio=*/"", /*debug_dir=*/"./")) {
        fprintf(stderr, "[错误] omni_duplex_session_begin failed\n");
        return;
    }

    // session 时钟从这里起算
    g_t0 = std::chrono::high_resolution_clock::now();

    std::thread producer([&]() {
        // 图片在 chunk 结束前 img_lead_ms 读入并先编码；chunk 结束时只送音频。
        // 时间表整体后移 img_lead_ms，第一个 chunk 的图片也在会话开始之后
        // --vpm-slot：第 il 帧是 chunk il 开始时刻 t_il 采集的，在 t_il 提交（omni_duplex_push_image_slot），
        // encoder 在 chunk 结束前自己选 VPM 的启动时刻
        if (vpm_slot) img_lead_ms = stream_interval_ms;
        auto t_start = std::chrono::high_resolution_clock::now() + std::chrono::milliseconds(img_lead_ms);
        for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
            OmniDuplexFrame frame = frames[il];
            if (vpm_slot && !frame.img_fname.empty()) {
                const auto t_end = t_start + std::chrono::milliseconds((int64_t)il * stream_interval_ms);
                const auto t_beg = t_end - std::chrono::milliseconds(stream_interval_ms);
                std::this_thread::sleep_until(t_beg);
                omni_duplex_push_image_slot(ctx_omni, frame.img_fname, t_beg, t_end);
                frame.img_fname.clear();
            } else if (img_lead_ms > 0 && !frame.img_fname.empty()) {
                std::this_thread::sleep_until(
                    t_start + std::chrono::milliseconds((int64_t)il * stream_interval_ms - img_lead_ms));
                omni_duplex_push_image(ctx_omni, frame.img_fname, frame.max_slice_nums);
                frame.img_fname.clear();
            }
            if (stream_interval_ms > 0) {
                std::this_thread::sleep_until(
                    t_start + std::chrono::milliseconds((int64_t)il * stream_interval_ms));
            }
            double t_push = now_ms();
            int64_t fid = omni_duplex_push_frame(ctx_omni, frame);
            if (fid < 0) {
                fprintf(stderr, "[push] frame %d 提交失败\n", il + 1);
                break;
            }
            std::lock_guard<std::mutex> lk(g_perf.mtx);
            g_perf.push_ms[fid] = t_push;
        }
    });

    int speak = 0, listen = 0, completed = 0;
    double sum_decode = 0, sum_e2e = 0;

    for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
        OmniDuplexFrameResult r;
        // [2026-10-12] 等帧超时参数化(默认 60s):积压场景相邻帧判定间隔可近 30s,
        // 旧的硬编码 30s 会提前断出收集循环,后帧回执不进 JSON(实测 frames 只记 23/36)
        if (!omni_duplex_wait_next_frame(ctx_omni, &r, /*timeout_ms=*/wait_frame_ms) || !r.ok) {
            fprintf(stderr, "[错误] frame %d 处理失败/超时(--wait-frame-ms=%d)\n", il + 1, wait_frame_ms);
            break;
        }
        (r.is_speak ? speak : listen)++;
        sum_decode += r.ms_decode;
        sum_e2e    += r.ms_total;
        completed++;

        FrameRecord fr;
        fr.user_seq     = r.user_seq;
        fr.frame_id     = r.frame_id;
        fr.t_done_ms    = now_ms();
        fr.ok           = r.ok;
        fr.is_speak     = r.is_speak;
        fr.ms_decode    = r.ms_decode;
        fr.ms_total     = r.ms_total;
        fr.n_past_after = r.n_past_after;
        fr.text_len     = (int)r.text.size();
        fr.text         = r.text.size() > 80 ? r.text.substr(0, 80) : r.text;
        {
            std::lock_guard<std::mutex> lk(g_perf.mtx);
            auto it = g_perf.push_ms.find(r.frame_id);
            fr.t_push_ms = (it != g_perf.push_ms.end()) ? it->second : 0.0;
            if (r.is_speak) {
                if (!g_perf.in_speak_turn) {
                    g_perf.cur_speak_turn_id = g_perf.next_speak_turn_id++;
                    g_perf.in_speak_turn = true;
                }
                fr.speak_turn_id = g_perf.cur_speak_turn_id;
            } else {
                g_perf.in_speak_turn = false;
                g_perf.cur_speak_turn_id = -1;
                fr.speak_turn_id = -1;
            }
            g_perf.frames.push_back(std::move(fr));
        }

        printf("--- Chunk %lld/%d --- decode %.1fms | e2e %.1fms | n_past %d | %s\n",
               (long long)r.user_seq, cnt, r.ms_decode, r.ms_total, r.n_past_after,
               r.is_speak ? "<|speak|>" : "<|listen|>");
    }

    if (producer.joinable()) producer.join();
    omni_duplex_session_end(ctx_omni);

    printf("\n=== Summary: %d/%d chunks | avg decode %.1fms | avg e2e %.1fms | speak %d listen %d ===\n",
           completed, cnt,
           completed ? sum_decode / completed : 0,
           completed ? sum_e2e    / completed : 0,
           speak, listen);
}

// ==================== 帮助信息 ====================

static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Duplex Perf / Feasibility Profiler\n\n"
        "Usage: %s -m <llm_model_path> [options]\n\n"
        "Required:\n"
        "  -m <path>           LLM 模型路径\n\n"
        "Options:\n"
        "  --vision <path>     覆盖 vision 模型路径\n"
        "  --audio <path>      覆盖 audio 模型路径\n"
        "  --tts <path>        覆盖 TTS 模型路径\n"
        "  --projector <path>  覆盖 projector 模型路径\n"
        "  --ref-audio <path>  参考音频路径\n"
        "  -c, --ctx-size <n>  上下文大小 (默认: 4096)\n"
        "  -ngl <n>            GPU 层数 (默认: 99)\n"
        "  --no-tts            禁用 TTS\n"
        "  --omni              启用 omni 模式 (audio+vision)；默认已开\n"
        "  --vision-backend <m>  'metal'(默认) 或 'coreml'(ANE)\n"
        "  --vision-coreml <p>   CoreML/ANE 模型路径 (.mlmodelc)\n"
        "  --test <prefix> <n> 指定测试数据前缀和 chunk 数量\n"
        "                      (默认: duplex_omni_test_case 共 36 帧)\n"
        "  --stream-interval <ms>  push frame 的最小间隔 (默认 1000=模拟真实流式)\n"
        "  --img-lead-ms <ms>      每帧图片在 chunk 结束(push 音频)前多少 ms 提交并先做 VPM (默认 500;0=与音频一起)\n"
        "  --vpm-slot              每帧图片在 chunk 开始时提交,encoder 自选 VPM 启动时刻 (OMNI_VPM_TS_*;默认开启)\n"
        "  --drain-idle-ms <ms>    末尾 TTS 排空的连续空闲判据 (默认 3000;CPU 上建议 60000,\n"
        "                          声码器单块 10-18s,过短会把在计算的音频块误判为结束)\n"
        "  --drain-max-ms <ms>     末尾 TTS 排空的总超时上限 (默认 120000;超时 JSON drain=false)\n"
        "  --wait-frame-ms <ms>    等待单帧判定结果的超时 (默认 60000;积压时帧间隔可近 30s,\n"
        "                          30s 会提前断出收集循环致 frames 记录不全)\n"
        "  -o <dir>            输出目录 (默认: ./tools/omni/output)\n"
        "  --out-json <path>   性能报告 JSON 路径 (默认: <out>/perf_report.json)\n"
        "  -h, --help          显示帮助\n\n"
        "Example (全部用默认硬编码样本/参考音频):\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf\n",
        prog_name, prog_name
    );
}

// ==================== Main ====================

int main(int argc, char ** argv) {
    ggml_time_init();

    std::string llm_path;
    std::string vision_path_override, audio_path_override, tts_path_override, projector_path_override;
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    std::string output_dir = "./tools/omni/output";
    std::string out_json;
    std::string vision_backend = "metal";
    std::string vision_coreml_model_path;
    int n_ctx = 4096;
    int n_gpu_layers = 99;
    int media_type = 2;     // 1=audio only, 2=omni；默认 omni（硬编码样本含图像）
    bool use_tts = true;
    bool run_test = false;
    int  stream_interval_ms = 1000;  // 默认模拟真实 1s 流式输入
    int  img_lead_ms = 500;          // 视频帧取 chunk 中点那一刻：chunk 结束前 500 ms 提交图片
    bool vpm_slot = true;            // 图像槽位模式（见 duplex_perf_run）
    // 末尾 TTS 排空参数:默认值与 omni.h 的 omni_duplex_drain_tts_audio 缺省一致;
    // CPU 上声码器单块 10-18s,默认 idle 3s 会把在算的块误判为结束,由 run_test.sh 调大
    int  drain_idle_ms = 3000;
    int  drain_max_ms  = 120000;
    int  wait_frame_ms = 60000;  // 等单帧判定结果的超时(积压时帧间隔可近 30s,30s 易提前断)
    std::string test_prefix;
    int test_count = 0;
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

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { show_usage(argv[0]); return 0; }
        else if (arg == "-m" && i + 1 < argc) { llm_path = argv[++i]; }
        else if (arg == "--vision" && i + 1 < argc) { vision_path_override = argv[++i]; }
        else if (arg == "--audio" && i + 1 < argc) { audio_path_override = argv[++i]; }
        else if (arg == "--tts" && i + 1 < argc) { tts_path_override = argv[++i]; }
        else if (arg == "--projector" && i + 1 < argc) { projector_path_override = argv[++i]; }
        else if (arg == "--ref-audio" && i + 1 < argc) { ref_audio_path = argv[++i]; }
        else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (arg == "-ngl" && i + 1 < argc) { n_gpu_layers = std::atoi(argv[++i]); }
        else if (arg == "--no-tts") { use_tts = false; }
        else if (arg == "--omni") { media_type = 2; }
        else if (arg == "--vision-backend" && i + 1 < argc) {
            vision_backend = argv[++i];
            if (vision_backend != "metal" && vision_backend != "coreml") {
                fprintf(stderr, "Error: --vision-backend must be 'metal' or 'coreml'\n");
                return 1;
            }
        }
        else if (arg == "--vision-coreml" && i + 1 < argc) {
            vision_coreml_model_path = argv[++i];
            vision_backend = "coreml";
        }
        else if (arg == "-o" && i + 1 < argc) { output_dir = argv[++i]; }
        else if (arg == "--out-json" && i + 1 < argc) { out_json = argv[++i]; }
        else if (arg == "--test" && i + 2 < argc) {
            run_test = true;
            test_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        }
        else if (arg == "--stream-interval" && i + 1 < argc) {
            stream_interval_ms = std::atoi(argv[++i]);
        }
        else if (arg == "--drain-idle-ms" && i + 1 < argc) { drain_idle_ms = std::atoi(argv[++i]); }
        else if (arg == "--drain-max-ms"  && i + 1 < argc) { drain_max_ms  = std::atoi(argv[++i]); }
        else if (arg == "--wait-frame-ms" && i + 1 < argc) { wait_frame_ms = std::atoi(argv[++i]); }
        else if (arg == "--img-lead-ms" && i + 1 < argc) { img_lead_ms = std::atoi(argv[++i]); }
        else if (arg == "--vpm-slot") { vpm_slot = true; }
        else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            show_usage(argv[0]);
            return 1;
        }
    }

    if (llm_path.empty()) {
        fprintf(stderr, "Error: -m <llm_model_path> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
    struct sigaction sigint_action;
    sigint_action.sa_handler = sigint_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
#endif

    TestModelPaths paths = resolve_model_paths(llm_path);
    if (!vision_path_override.empty()) paths.vision = vision_path_override;
    if (!audio_path_override.empty()) paths.audio = audio_path_override;
    if (!tts_path_override.empty()) paths.tts = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;
    if (!vision_coreml_model_path.empty()) paths.vision_coreml = vision_coreml_model_path;

    if (out_json.empty()) out_json = output_dir + "/perf_report.json";

    printf("=== Duplex Perf Profiler ===\n");
    printf("  LLM:    %s\n", paths.llm.c_str());
    printf("  Vision: %s (backend=%s)\n", paths.vision.c_str(), vision_backend.c_str());
    printf("  Audio:  %s\n", paths.audio.c_str());
    printf("  TTS:    %s (use_tts=%d)\n", paths.tts.c_str(), use_tts ? 1 : 0);
    printf("  Interval: %dms | out-json: %s\n", stream_interval_ms, out_json.c_str());

    if (!file_exists(paths.llm))   { fprintf(stderr, "Error: LLM not found\n");   return 1; }
    if (!file_exists(paths.audio)) { fprintf(stderr, "Error: Audio not found\n"); return 1; }
    if (use_tts && !file_exists(paths.tts)) {
        fprintf(stderr, "Warning: TTS not found, disabling TTS\n");
        use_tts = false;
    }

    common_params params;
    params.model.path   = paths.llm;
    params.vpm_model    = paths.vision;
    params.apm_model    = paths.audio;
    params.tts_model    = paths.tts;
    params.n_ctx        = n_ctx;
    params.n_gpu_layers = n_gpu_layers;
    if (!llm_devices.empty()) {
        params.devices = llm_devices;
        params.devices.push_back(nullptr);
    }
    std::copy(llm_split.begin(), llm_split.end(), params.tensor_split);
    if (vision_backend == "coreml") {
        params.vision_coreml_model_path = paths.vision_coreml;
    }

    {
        const char * seed_env = std::getenv("OMNI_SAMPLER_SEED");
        uint32_t     seed     = seed_env ? (uint32_t) std::strtoul(seed_env, nullptr, 10) : 42u;
        params.sampling.seed  = seed;
    }

    std::string tts_bin_dir = get_parent_dir(paths.tts);

    common_init();

    // 2a:放开日志阈值到 TRACE(4),让 LLAMA_LOG_INFO 级的 "offloaded N/N layers to GPU" /
    // "HTP* model buffer size" 等设备归属证据行落入 run.log(默认 INFO(3) 会滤掉映射成
    // TRACE 的 llama 系输出)。只改阈值,不碰任何计算逻辑。
    // 诊断门控:OMNI_LOG_DEBUG=1 时放开到 DEBUG(5),让 GGML_SCHED_DEBUG / GGML_HEXAGON_PROFILE 的 DEBUG 级行进 run.log;默认关闭。
    common_log_set_verbosity_thold(std::getenv("OMNI_LOG_DEBUG") && std::atoi(std::getenv("OMNI_LOG_DEBUG")) > 0 ? LOG_LEVEL_DEBUG : LOG_LEVEL_TRACE);

    auto ctx_omni = omni_init(&params, media_type, use_tts, tts_bin_dir,
                              /*tts_gpu_layers=*/0, /*token2wav_device=*/token2wav_device,
                              /*duplex_mode=*/true,
                              /*existing_model=*/nullptr, /*existing_ctx=*/nullptr,
                              /*base_output_dir=*/output_dir);
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;

    // [低侵入核心] 注册已存在的 audio_output_cb 钩子采集 wav chunk 时间线。
    //    T2W 线程每写完一个 wav chunk 就会调用它（cpp / python 两条 T2W 路径都会调）。
    //    与 SPEAK 轮次的对齐在 analyze_perf.py 里按时间戳做，不依赖数组下标。
    ctx_omni->audio_output_cb =
        [](const float * /*samples*/, int n_samples, int sample_rate, bool is_final) {
            AudioChunkRecord rec;
            rec.t_complete_ms = now_ms();
            rec.n_samples     = n_samples;
            rec.sample_rate   = sample_rate;
            rec.duration_s    = (sample_rate > 0) ? (double)n_samples / sample_rate : 0.0;
            rec.is_final      = is_final;
            std::lock_guard<std::mutex> lk(g_perf.mtx);
            rec.audio_turn_id = g_perf.cur_audio_turn_id;
            g_perf.audio.push_back(rec);
            if (is_final) {
                g_perf.cur_audio_turn_id++;
            }
        };

    // 硬编码默认样本：duplex omni 测试集（audio + image，共 36 帧 0000~0035）
    const std::string default_prefix =
        "tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_";
    const int default_count = 36;
    duplex_perf_run(ctx_omni,
                    run_test ? test_prefix : default_prefix,
                    run_test ? test_count  : default_count,
                    stream_interval_ms,
                    img_lead_ms,
                    wait_frame_ms,
                    vpm_slot);

    // 等所有 speak 帧的 audio 落盘（audio_output_cb 也会在这期间继续触发）。
    // [2026-10-12] 接住返回值:超时说明音频可能被截断,记入 g_perf.drain_ok → JSON drain 字段
    // (此前忽略返回值,且默认 idle 3s 在 CPU 上会被在算的 10-18s 声码器块误判提前结束)。
    // 排空期间不得持有 g_perf.mtx:T2W 线程的 audio_output_cb 要拿这把锁。drain_ok 只在主线程读写。
    g_perf.drain_ok = omni_duplex_drain_tts_audio(ctx_omni, drain_max_ms, drain_idle_ms);
    if (!g_perf.drain_ok) {
        fprintf(stderr, "[perf] WARNING: TTS drain timed out (max_wait=%dms idle=%dms), "
                        "audio may be truncated\n", drain_max_ms, drain_idle_ms);
    }

    // 写报告（在 omni_free 之前，确保 audio_output_cb 已不会再被调用）。
    int sr_hint = g_perf.audio.empty() ? 24000 : g_perf.audio.front().sample_rate;
    write_json_report(out_json, stream_interval_ms, params.cpuparams.n_threads,
                      sr_hint, paths.llm, vision_backend, use_tts, media_type);
    printf("\n[perf] JSON 报告已写入: %s\n", out_json.c_str());
    printf("[perf] 运行 analyze_perf.py 生成可读报告与可行性判定。\n");

    llama_perf_context_print(ctx_omni->ctx_llama);
    omni_free(ctx_omni);

    printf("\n=== Duplex perf finished ===\n");
    return 0;
}
