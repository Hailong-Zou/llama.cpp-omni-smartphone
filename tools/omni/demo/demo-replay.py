#!/usr/bin/env python3
"""Replay a duplex test case through the WebSocket of demo-duplex, one frame per second.

Each message has the format of the page: the 16000 int16 samples of <prefix>NNNN.wav, then the bytes of
<prefix>NNNN.jpg. Like the page, the script sends the first frame when demo-duplex sends the state "in session",
and it ends the session when it closes the WebSocket. The script needs only the Python standard library.

Output in <out_dir>:
  perf_report.json     frames and audio chunks in the format of perf-duplex (input of analyze_perf.py);
                       all times are on the session clock of demo-duplex
  first_response.json  the first responses that demo-duplex sent
  messages.jsonl       all text messages
  audio_turn_<k>.wav   the received audio of each audio turn (24 kHz, int16)

Example:
  python3 demo-replay.py ws://127.0.0.1:8080/ws \\
      tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_ 36 out
"""

import argparse
import array
import base64
import json
import os
import socket
import struct
import threading
import time
import wave


class WebSocket:
    """Minimal RFC 6455 client: masked frames out, ping answers, fragmented messages in."""

    def __init__(self, url):
        hostport, _, path = url[len("ws://"):].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port or 80)))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                           f"Sec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += self.sock.recv(1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError(head.decode(errors="replace"))
        self.lock = threading.Lock()

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)

    def send(self, data, opcode=2):
        n = len(data)
        head = bytes([0x80 | opcode])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        masked = (int.from_bytes(data, "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big")).to_bytes(n, "big")
        with self.lock:
            self.sock.sendall(head + mask + masked)

    def recv(self):
        """Returns (opcode, payload) of the next text or binary message. EOFError when the connection closes."""
        payload, opcode = b"", None
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            data = self._read(n)
            op = b0 & 0x0F
            if op == 9:
                self.send(data, 10)
                continue
            if op == 10:
                continue
            if op == 8:
                raise EOFError
            if op != 0:
                opcode = op
            payload += data
            if b0 & 0x80:
                return opcode, payload


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("prefix")
    ap.add_argument("n", type=int)
    ap.add_argument("out_dir")
    ap.add_argument("--loops", type=int, default=1, help="send the test case this number of times (long session)")
    ap.add_argument("--idle-s", type=float, default=10.0,
                    help="after the last frame result, wait until no audio arrived for this time")
    args = ap.parse_args()

    chunks = []
    for k in range(args.n):
        with wave.open(f"{args.prefix}{k:04d}.wav") as w:
            pcm = w.readframes(w.getnframes())
        with open(f"{args.prefix}{k:04d}.jpg", "rb") as f:
            chunks.append(pcm + f.read())
    total = args.n * args.loops

    os.makedirs(args.out_dir, exist_ok=True)
    frames, audio_chunks, first, texts = [], [], [], []
    audio = {}
    state = {"last_audio": time.monotonic(), "closed": False}
    in_session = threading.Event()
    t_connect = time.monotonic()
    ws = WebSocket(args.url)

    def reader():
        try:
            while True:
                op, data = ws.recv()
                if op == 2:
                    t, turn, fin = struct.unpack("<dii", data[:16])
                    samples = array.array("f", data[16:])
                    audio_chunks.append({"t_complete_ms": t, "n_samples": len(samples), "sample_rate": 24000,
                                         "duration_s": len(samples) / 24000, "is_final": bool(fin),
                                         "audio_turn_id": turn})
                    audio.setdefault(turn, array.array("f")).extend(samples)
                    state["last_audio"] = time.monotonic()
                    continue
                texts.append(data.decode())
                m = json.loads(data)
                if m["type"] == "frame":
                    frames.append({"user_seq": m["seq"], "frame_id": m["frame_id"], "t_push_ms": m["t_push"],
                                   "t_done_ms": m["t_done"], "ok": m["ok"], "is_speak": m["speak"],
                                   "speak_turn_id": m["turn"], "ms_decode": m["ms_decode"],
                                   "ms_total": m["ms_total"], "n_past_after": m["n_past"],
                                   "text_len": len(m["text"].encode()), "text": m["text"]})
                    print(f"frame {m['seq']:4d} {'SPEAK ' if m['speak'] else 'LISTEN'} n_past {m['n_past']:5d} "
                          f"{m['text']}", flush=True)
                elif m["type"] == "state":
                    print(f"state {m['state']} after {time.monotonic() - t_connect:.1f} s", flush=True)
                    if m["state"] == "in session":
                        in_session.set()
                elif m["type"] == "first_response":
                    first.append(m)
                    print(f"first response turn {m['turn']}: {m['ms']:.0f} ms", flush=True)
        except EOFError:
            state["closed"] = True

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    in_session.wait()
    t0 = time.monotonic()
    for k in range(total):
        time.sleep(max(0.0, t0 + k - time.monotonic()))
        ws.send(chunks[k % args.n])
    while not state["closed"] and (len(frames) < total or time.monotonic() - state["last_audio"] < args.idle_s):
        time.sleep(0.2)

    report = {"meta": {"stream_interval_ms": 1000, "n_threads": 0, "sample_rate_hint": 24000, "llm_path": "",
                       "vision_backend": "metal", "use_tts": True, "media_type": 2, "drain": True},
              "frames": frames, "audio_chunks": audio_chunks}
    with open(os.path.join(args.out_dir, "perf_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out_dir, "first_response.json"), "w") as f:
        json.dump(first, f, indent=1)
    with open(os.path.join(args.out_dir, "messages.jsonl"), "w") as f:
        f.write("\n".join(texts) + "\n")
    for turn, samples in audio.items():
        pcm = array.array("h", (max(-32768, min(32767, round(v * 32768))) for v in samples))
        with wave.open(os.path.join(args.out_dir, f"audio_turn_{turn}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm.tobytes())
    print(f"frames {len(frames)}/{total}, audio chunks {len(audio_chunks)}, audio turns {len(audio)}, "
          f"first responses {[round(m['ms']) for m in first]}, closed {state['closed']}")


if __name__ == "__main__":
    main()
