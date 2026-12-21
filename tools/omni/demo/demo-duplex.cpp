// demo-duplex: real full-duplex conversation with MiniCPM-o 4.5, all inference on the phone.
//
// The program serves the page tools/omni/demo/demo-duplex.html (GET /) and one WebSocket (/ws) on 127.0.0.1:<port>.
// It loads no model and uses no NPU. A page that connects to /ws starts a session: the program starts itself again as
// the session process (--session <folder>), which loads the models with the tuned settings of perf-duplex
// (duplex-settings.h) and runs one duplex session. The session ends when the page sends "stop" or closes: the program
// stops the session process, and with it all its threads, memory and NPU sessions. Each session starts from nothing.
// One session at a time: a second page gets "busy".
//
// Uplink, one binary message per second: 16000 int16 samples (1 s, 16 kHz, mono), then one JPEG image.
// Uplink, text: {"type":"stop"} ends the session. One JSON line for each audio chunk the page plays ({"type":"play",
// ...}: session time of the chunk, arrival and start on the audio clock of the page): the program appends it to
// <session folder>/play.jsonl.
// The session pushes the message like perf-duplex in vpm-slot mode: the image at t_beg = receive time (chunk start),
// the audio at t_end = t_beg + 1 s (chunk end), or at once when the next message arrives before t_end.
// Downlink, text (JSON):
//   {"type":"state", "state":s}     s = starting (the models load), in session, stopping, ready (session ended), busy
//   {"type":"frame", ...}           result of one frame: LISTEN/SPEAK, text, times on the session clock (ms)
//   {"type":"first_response", ...}  first response of a SPEAK turn: first wav arrival minus the push of the first
//                                   SPEAK frame of the turn (the definition of analyze_perf.py)
// Downlink, binary: one audio chunk of audio_output_cb: float64 session time (ms), int32 audio turn, int32 is_final,
// then float32 samples at 24 kHz. All values are little endian.
// Session folder <-o>/demo_in_<start time>/: each received second as NNNN.wav and NNNN.jpg (NNNN from 0000, the file
// names of the test case), play.jsonl, and the output of the session (tts_wav/, llm_debug/, ...). To send a live
// session again: demo-replay.py <url> <that folder>/ <number of wav files> <out>.

#include "omni-impl.h"
#include "omni.h"
#include "duplex-settings.h"

#include "log.h"
#include "llama.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using json  = nlohmann::json;
using clk   = std::chrono::high_resolution_clock;

static clk::time_point g_t0;  // session clock: all times in the messages are ms after the session start

static double now_ms() {
    return std::chrono::duration<double, std::milli>(clk::now() - g_t0).count();
}

void print_with_timestamp(const char * format, ...);  // omni.cpp: wall clock time, then the line

static std::string g_cpu_temp;  // temp file of the thermal zone cpuss-0-0

static std::string read_line(const std::string & path) {
    std::ifstream f(path);
    std::string   s;
    std::getline(f, s);
    return s;
}

// CPU clocks in kHz (current/cap of policy0 = cores 0-5 and policy6 = cores 6-7) and CPU temperature in m°C
static std::string cpu_state() {
    const std::string c = "/sys/devices/system/cpu/cpufreq/policy";
    return "cpu0 " + read_line(c + "0/scaling_cur_freq") + "/" + read_line(c + "0/scaling_max_freq") + " cpu6 " +
           read_line(c + "6/scaling_cur_freq") + "/" + read_line(c + "6/scaling_max_freq") + " temp " +
           read_line(g_cpu_temp);
}

template <typename T> struct Queue {
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<T>           items;

    void push(T v) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            items.push_back(std::move(v));
        }
        cv.notify_one();
    }
    T pop() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&] { return !items.empty(); });
        T v = std::move(items.front());
        items.pop_front();
        return v;
    }
    // false when no item arrived before the deadline
    bool pop_until(clk::time_point deadline, T & v) {
        std::unique_lock<std::mutex> lk(mtx);
        if (!cv.wait_until(lk, deadline, [&] { return !items.empty(); })) {
            return false;
        }
        v = std::move(items.front());
        items.pop_front();
        return true;
    }
};

struct InputChunk {
    int64_t         seq;
    clk::time_point t_recv;
    std::string     wav, jpg;
};

struct OutMessage {
    bool        binary;
    std::string data;
};

struct SpeakTurn {
    int    id;
    double t_push;  // push of the first SPEAK frame
    double t_done;  // result of the first SPEAK frame
};

struct Demo {
    Queue<InputChunk> inputs;  // socket reader -> pusher
    Queue<OutMessage> out;     // all threads -> sender

    std::mutex                              mtx;  // the fields below
    std::unordered_map<int64_t, double>     push_ms;  // chunk seq -> push time
    std::vector<SpeakTurn>                  speak_turns;
    size_t                                  next_speak  = 0;  // first SPEAK turn without audio
    bool                                    in_speak    = false;
    int                                     audio_turn  = 0;
    bool                                    audio_open  = false;  // a chunk of audio_turn arrived
};

static Demo g_demo;

// Messages between the program and its session process, on a socket pair (fd 3 in the session process):
// uint32 length of type + payload, char type, payload.
//   program -> session: 'I' one received second: int64 seq, int64 receive time (steady clock, ns); the files are
//                       <session folder>/NNNN.wav and NNNN.jpg with NNNN = seq - 1
//   session -> program: 'R' the session is ready, 'T' a text message for the page, 'B' a binary message for the page
static const int k_session_fd = 3;

static bool send_msg(int fd, char type, const std::string & payload) {
    std::string m(4, '\0');
    const uint32_t n = payload.size() + 1;
    memcpy(&m[0], &n, 4);
    m += type;
    m += payload;
    for (size_t off = 0; off < m.size();) {
        const ssize_t r = send(fd, m.data() + off, m.size() - off, MSG_NOSIGNAL);
        if (r <= 0) {
            return false;
        }
        off += r;
    }
    return true;
}

static bool recv_all(int fd, char * p, size_t n) {
    while (n > 0) {
        const ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            return false;
        }
        p += r;
        n -= r;
    }
    return true;
}

// false when the other process closed the socket
static bool recv_msg(int fd, char & type, std::string & payload) {
    uint32_t n;
    if (!recv_all(fd, (char *) &n, 4)) {
        return false;
    }
    std::string m(n, '\0');
    if (!recv_all(fd, &m[0], n)) {
        return false;
    }
    type    = m[0];
    payload = m.substr(1);
    return true;
}

static void write_wav16k(const std::string & path, const char * pcm, uint32_t n_bytes) {
    auto le32 = [](char * p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (char) (v >> (8 * i)); };
    auto le16 = [](char * p, uint16_t v) { p[0] = (char) v; p[1] = (char) (v >> 8); };
    char h[44];
    memcpy(h, "RIFF", 4);  le32(h + 4, 36 + n_bytes);  memcpy(h + 8, "WAVEfmt ", 8);
    le32(h + 16, 16);      le16(h + 20, 1);            le16(h + 22, 1);
    le32(h + 24, 16000);   le32(h + 28, 32000);        le16(h + 32, 2);  le16(h + 34, 16);
    memcpy(h + 36, "data", 4);  le32(h + 40, n_bytes);
    std::ofstream f(path, std::ios::binary);
    f.write(h, sizeof(h));
    f.write(pcm, n_bytes);
}

// A token can end inside a UTF-8 character: keep the incomplete end of the text for the next frame.
static std::string utf8_complete(std::string & carry, const std::string & text) {
    std::string s = carry + text;
    size_t      i = s.size();
    while (i > 0 && s.size() - i < 3 && ((unsigned char) s[i - 1] & 0xC0) == 0x80) {
        i--;
    }
    size_t cut = s.size();
    if (i > 0) {
        const unsigned char c    = (unsigned char) s[i - 1];
        const size_t        need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (need > s.size() - (i - 1)) {
            cut = i - 1;
        }
    }
    carry = s.substr(cut);
    return s.substr(0, cut);
}

static void send_json(const json & j) {
    g_demo.out.push({ false, j.dump(-1, ' ', false, json::error_handler_t::replace) });
}

// Pushes each received chunk like perf-duplex --vpm-slot: the image at t_beg = receive time (chunk start), the audio
// at t_end = t_beg + 1 s (chunk end). When the next chunk arrives before t_end, the audio goes at once: after a
// network delay the chunks arrive together, and a full second for each of them would keep the delay.
[[noreturn]] static void pusher_thread(omni_context * ctx) {
    InputChunk c = g_demo.inputs.pop();
    while (true) {
        omni_duplex_push_image_slot(ctx, c.jpg, c.t_recv, c.t_recv + std::chrono::seconds(1));
        InputChunk next;
        const bool early = g_demo.inputs.pop_until(c.t_recv + std::chrono::seconds(1), next);

        OmniDuplexFrame frame;
        frame.aud_fname = c.wav;
        frame.user_seq  = c.seq;
        {
            std::lock_guard<std::mutex> lk(g_demo.mtx);
            g_demo.push_ms[c.seq] = now_ms();
        }
        omni_duplex_push_frame(ctx, frame);
        c = early ? std::move(next) : g_demo.inputs.pop();
    }
}

// Sends the result of each frame to the page, in push order.
[[noreturn]] static void result_thread(omni_context * ctx) {
    std::string carry;
    int         next_turn_id = 0;
    while (true) {
        OmniDuplexFrameResult r;
        omni_duplex_wait_next_frame(ctx, &r, -1);
        double t_done = now_ms();

        double     t_push;
        int        turn = -1;
        {
            std::lock_guard<std::mutex> lk(g_demo.mtx);
            t_push = g_demo.push_ms[r.user_seq];
            g_demo.push_ms.erase(r.user_seq);
            if (r.is_speak) {
                if (!g_demo.in_speak) {
                    g_demo.speak_turns.push_back({ next_turn_id++, t_push, t_done });
                    g_demo.in_speak = true;
                }
                turn = g_demo.speak_turns.back().id;
            } else {
                g_demo.in_speak = false;
            }
        }

        const std::string text = utf8_complete(carry, r.text);
        send_json({ { "type", "frame" },          { "seq", r.user_seq },        { "frame_id", r.frame_id },
                    { "ok", r.ok },               { "speak", r.is_speak },      { "turn", turn },
                    { "text", text },
                    { "t_push", t_push },         { "t_done", t_done },         { "ms_decode", r.ms_decode },
                    { "ms_total", r.ms_total },   { "n_past", r.n_past_after } });
        print_with_timestamp("--- Chunk %lld --- decode %.1fms | e2e %.1fms | n_past %d | %s | t_done %.1f | %s | %s\n",
                             (long long) r.user_seq, r.ms_decode, r.ms_total, r.n_past_after,
                             r.is_speak ? "<|speak|>" : "<|listen|>", t_done, cpu_state().c_str(), text.c_str());
    }
}

// Called by the T2W thread for each audio chunk: only copies the chunk, the sender thread does the network work.
static void on_audio(const float * samples, int n_samples, int /*sample_rate*/, bool is_final) {
    const double t = now_ms();
    int          turn;
    int          first_turn = -1;
    double       first_ms   = 0;
    {
        std::lock_guard<std::mutex> lk(g_demo.mtx);
        turn = g_demo.audio_turn;
        if (!g_demo.audio_open) {
            g_demo.audio_open = true;
            // analyze_perf.py: the audio turn belongs to the latest SPEAK turn without audio whose first frame
            // finished before the first chunk
            while (g_demo.next_speak < g_demo.speak_turns.size() &&
                   g_demo.speak_turns[g_demo.next_speak].t_done <= t) {
                first_turn = g_demo.speak_turns[g_demo.next_speak].id;
                first_ms   = t - g_demo.speak_turns[g_demo.next_speak].t_push;
                g_demo.next_speak++;
            }
        }
        if (is_final) {
            g_demo.audio_turn++;
            g_demo.audio_open = false;
        }
    }

    OutMessage m{ true, std::string(16 + sizeof(float) * n_samples, '\0') };
    const int32_t fin = is_final;
    memcpy(&m.data[0], &t, 8);
    memcpy(&m.data[8], &turn, 4);
    memcpy(&m.data[12], &fin, 4);
    memcpy(&m.data[16], samples, sizeof(float) * n_samples);
    g_demo.out.push(std::move(m));

    if (first_turn >= 0) {
        send_json({ { "type", "first_response" }, { "turn", first_turn }, { "ms", first_ms } });
        printf("[demo] first response turn=%d ms=%.1f\n", first_turn, first_ms);
    }
}

// The only thread of the session process that writes to the program.
[[noreturn]] static void sender_thread() {
    while (true) {
        const OutMessage m = g_demo.out.pop();
        send_msg(k_session_fd, m.binary ? 'B' : 'T', m.data);
    }
}

static void show_usage(const char * prog) {
    printf("usage: %s -m <llm.gguf> --vision <vision.gguf> --audio <audio.gguf> --tts <tts.gguf> [--port <n>] [-o <dir>]\n"
           "  --port <n>  port on 127.0.0.1 for the page and the WebSocket (default 8080)\n"
           "  -o <dir>    folder of the session folders demo_in_<start time>/ (default ./tools/omni/output)\n"
           "Run it in the work folder: it reads tools/omni/demo/demo-duplex.html and\n"
           "tools/omni/assets/default_ref_audio/default_ref_audio.wav.\n",
           prog);
}

// The session process: loads the models, runs one duplex session with its output in the session folder, and talks to
// the program on k_session_fd. It ends when the program stops it or closes the socket.
static int run_session(const std::string & llm_path, const std::string & vision_path, const std::string & audio_path,
                       const std::string & tts_path, const std::string & in_dir) {
    common_params params;
    std::string   token2wav_device = omni_duplex_settings(params);

    params.model.path   = llm_path;
    params.vpm_model    = vision_path;
    params.apm_model    = audio_path;
    params.tts_model    = tts_path;
    params.n_ctx        = 4096;
    params.n_gpu_layers = 99;

    common_init();
    common_log_set_verbosity_thold(LOG_LEVEL_TRACE);

    // same as perf-duplex: omni (audio + vision), TTS on, duplex, async
    omni_context * ctx = omni_init(&params, /*media_type=*/2, /*use_tts=*/true,
                                   tts_path.substr(0, tts_path.find_last_of('/')),
                                   /*tts_gpu_layers=*/0, token2wav_device, /*duplex_mode=*/true,
                                   /*existing_model=*/nullptr, /*existing_ctx=*/nullptr, in_dir);
    if (ctx == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx->async           = true;
    ctx->ref_audio_path  = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    ctx->audio_output_cb = on_audio;

    if (!omni_duplex_session_begin(ctx, /*voice_audio=*/"", /*debug_dir=*/"./")) {
        fprintf(stderr, "Error: omni_duplex_session_begin failed\n");
        return 1;
    }
    g_t0 = clk::now();
    print_with_timestamp("[demo] received audio and images go to %s/ (session clock 0 = the time of this line)\n",
                         in_dir.c_str());
    for (const auto & e : std::filesystem::directory_iterator("/sys/class/thermal")) {
        if (read_line(e.path().string() + "/type") == "cpuss-0-0") {
            g_cpu_temp = e.path().string() + "/temp";
        }
    }

    std::thread(pusher_thread, ctx).detach();
    std::thread(result_thread, ctx).detach();
    std::thread(sender_thread).detach();
    send_msg(k_session_fd, 'R', "");

    char        type;
    std::string m;
    while (recv_msg(k_session_fd, type, m)) {  // 'I'
        int64_t seq, t_recv;
        memcpy(&seq, m.data(), 8);
        memcpy(&t_recv, m.data() + 8, 8);
        char name[32];
        snprintf(name, sizeof(name), "/%04lld", (long long) (seq - 1));
        const std::string base = in_dir + name;
        g_demo.inputs.push({ seq, clk::time_point(clk::duration(t_recv)), base + ".wav", base + ".jpg" });
    }
    _exit(0);  // the program closed the socket; the threads still run, so no exit handlers
}

// Starts the session process (this program with --session) with fd on k_session_fd.
static pid_t start_session(const std::vector<std::string> & args, int fd) {
    std::vector<char *> a;
    for (const std::string & s : args) {
        a.push_back(const_cast<char *>(s.c_str()));
    }
    a.push_back(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(fd, k_session_fd);
        execv("/proc/self/exe", a.data());
        _exit(127);
    }
    return pid;
}

// One session at a time. A page that connects while the stopped session process still ends waits for it.
static struct {
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    active   = false;
    bool                    stopping = false;
} g_slot;

int main(int argc, char ** argv) {
    ggml_time_init();
    setvbuf(stdout, nullptr, _IOLBF, 0);  // the program stops by a signal: keep no log lines in the buffer

    std::string llm_path, vision_path, audio_path, tts_path, session_dir;
    std::string output_dir = "./tools/omni/output";
    int         port       = 8080;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) { llm_path = argv[++i]; }
        else if (arg == "--vision" && i + 1 < argc) { vision_path = argv[++i]; }
        else if (arg == "--audio" && i + 1 < argc) { audio_path = argv[++i]; }
        else if (arg == "--tts" && i + 1 < argc) { tts_path = argv[++i]; }
        else if (arg == "--port" && i + 1 < argc) { port = std::atoi(argv[++i]); }
        else if (arg == "-o" && i + 1 < argc) { output_dir = argv[++i]; }
        else if (arg == "--session" && i + 1 < argc) { session_dir = argv[++i]; }  // set by the program itself
        else { show_usage(argv[0]); return 1; }
    }
    if (llm_path.empty() || vision_path.empty() || audio_path.empty() || tts_path.empty()) {
        show_usage(argv[0]);
        return 1;
    }
    if (!session_dir.empty()) {
        return run_session(llm_path, vision_path, audio_path, tts_path, session_dir);
    }
    const std::vector<std::string> model_args = { argv[0], "-m", llm_path, "--vision", vision_path,
                                                  "--audio", audio_path, "--tts", tts_path };

    httplib::Server svr;
    svr.set_tcp_nodelay(true);  // audio chunks go out at once
    svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
        std::ifstream      f("tools/omni/demo/demo-duplex.html", std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        res.set_content(ss.str(), "text/html; charset=utf-8");
    });
    svr.WebSocket("/ws", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
        std::mutex send_mtx;  // this handler and the forward thread write to the page
        auto       send_state = [&](const char * s) {
            std::lock_guard<std::mutex> lk(send_mtx);
            ws.send(json({ { "type", "state" }, { "state", s } }).dump());
        };
        {
            std::unique_lock<std::mutex> lk(g_slot.mtx);
            g_slot.cv.wait(lk, [] { return !g_slot.stopping; });
            if (g_slot.active) {
                lk.unlock();
                send_state("busy");
                return;
            }
            g_slot.active = true;
        }

        char              start_time[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(start_time, sizeof(start_time), "%Y%m%d_%H%M%S", std::localtime(&now));
        const std::string in_dir = output_dir + "/demo_in_" + start_time;
        std::filesystem::create_directories(in_dir);

        int sv[2];
        socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv);
        std::vector<std::string> args = model_args;
        args.push_back("--session");
        args.push_back(in_dir);
        const pid_t pid = start_session(args, sv[1]);
        close(sv[1]);
        printf("[demo] page connected: session process %d, folder %s/\n", (int) pid, in_dir.c_str());
        send_state("starting");

        // session process -> page
        std::thread forward([&] {
            char        type;
            std::string m;
            while (recv_msg(sv[0], type, m)) {
                if (type == 'R') {
                    send_state("in session");
                    continue;
                }
                std::lock_guard<std::mutex> lk(send_mtx);
                if (type == 'B') {
                    ws.send(m.data(), m.size());
                } else {
                    ws.send(m);
                }
            }
        });

        // page -> session process, until the page sends "stop" or closes
        int64_t                 seq = 0;
        std::string             msg;
        std::ofstream           play(in_dir + "/play.jsonl", std::ios::app);
        httplib::ws::ReadResult rr;
        while ((rr = ws.read(msg)) != httplib::ws::Fail) {
            if (rr == httplib::ws::Text) {
                if (json::parse(msg)["type"] == "stop") {
                    break;
                }
                play << msg << std::endl;  // playback record of one audio chunk
                continue;
            }
            const clk::time_point t_recv = clk::now();
            seq++;
            char name[32];
            snprintf(name, sizeof(name), "/%04lld", (long long) (seq - 1));
            const std::string base = in_dir + name;
            write_wav16k(base + ".wav", msg.data(), 32000);
            std::ofstream(base + ".jpg", std::ios::binary).write(msg.data() + 32000, msg.size() - 32000);
            std::string   in(16, '\0');
            const int64_t t = t_recv.time_since_epoch().count();
            memcpy(&in[0], &seq, 8);
            memcpy(&in[8], &t, 8);
            send_msg(sv[0], 'I', in);
        }

        {
            std::lock_guard<std::mutex> lk(g_slot.mtx);
            g_slot.stopping = true;
        }
        send_state("stopping");
        kill(pid, SIGTERM);
        waitpid(pid, nullptr, 0);
        forward.join();
        close(sv[0]);
        send_state("ready");
        printf("[demo] session ended: folder %s/\n", in_dir.c_str());
        {
            std::lock_guard<std::mutex> lk(g_slot.mtx);
            g_slot.active   = false;
            g_slot.stopping = false;
        }
        g_slot.cv.notify_all();
    });
    printf("[demo] ready: http://localhost:%d\n", port);
    svr.listen("127.0.0.1", port);
    return 0;
}
