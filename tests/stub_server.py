#!/usr/bin/env python3
"""Model-free stand-in for tts-server / llama-server (the endpoints raj_howard uses) and qwen-codec."""
import io
import json
import os
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--port" not in sys.argv:  # qwen-codec: writes the latents next to its input
    stem = os.path.splitext(sys.argv[sys.argv.index("-i") + 1])[0]
    for ext in (".spk", ".rvq"):
        open(stem + ext, "wb").close()
    raise SystemExit(0)

port = int(sys.argv[sys.argv.index("--port") + 1])
log_bytes = int(os.environ.get("STUB_LOG_BYTES", "0"))
delay = float(os.environ.get("STUB_DELAY", "0"))
transcript = os.environ.get("STUB_TRANSCRIPT", "")
fail_on = os.environ.get("STUB_FAIL_ON")  # e.g. "speech:3": the 3rd speech request returns HTTP 500
request_log = os.environ.get("STUB_REQUEST_LOG")
counts = {"speech": 0, "asr": 0}

if pid_dir := os.environ.get("STUB_PID_DIR"):
    # Record which other model servers were running when this one started.
    others = [pid for pid in os.listdir(pid_dir) if os.path.exists(f"/proc/{pid}")]
    with open(os.path.join(pid_dir, str(os.getpid())), "w") as f:
        json.dump({"asr": "--mmproj" in sys.argv, "others": others}, f)
if os.environ.get("STUB_DIE"):
    sys.stderr.write("stub: cannot load model\n")
    raise SystemExit(7)

buf = io.BytesIO()
with wave.open(buf, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(24000)
    wf.writeframes(b"\x00\x20\x00\xe0" * 6000)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(delay)
        kind = {"speech": "speech", "completions": "asr"}.get(self.path.rsplit("/", 1)[-1])
        if kind:
            counts[kind] += 1
            if request_log:
                with open(request_log, "a") as f:
                    f.write(json.dumps({"kind": kind, "text": body.get("input")}) + "\n")
            if fail_on == f"{kind}:{counts[kind]}":
                self.send_error(500)
                return
        sys.stderr.write("x" * log_bytes)
        sys.stderr.flush()
        if self.path.endswith("/speech"):
            self._reply(buf.getvalue())
        else:
            self._reply(json.dumps({"choices": [{"message": {"content": transcript}}]}).encode())


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
