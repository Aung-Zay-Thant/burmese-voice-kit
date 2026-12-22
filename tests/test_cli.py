"""End-to-end CLI behaviour with stub model servers: no weights or native builds needed."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = ROOT / "tests" / "stub_server.py"
MODELS = (
    "Howard-0.6B-Q4_K_M.gguf",
    "Howard-12Hz-codec-Q8_0.gguf",
    "Raj-0.6B-Q8_0.gguf",
    "mmproj-Raj-0.6B-Q8_0.gguf",
)
SENTENCES = [f"This is long test sentence number {n} of the script." for n in ("one", "two", "three")]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.home = self.tmp / "home"
        self.pids = self.tmp / "pids"
        self.pids.mkdir()
        (self.home / "models").mkdir(parents=True)
        for name in MODELS:
            (self.home / "models" / name).touch()
        self.env = {
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "RAJ_HOWARD_HOME": str(self.home),
            "STUB_PID_DIR": str(self.pids),
        }
        for name in ("QWEN_TTS", "QWEN_CODEC", "TTS_SERVER", "LLAMA_SERVER", "LLAMA_QUANTIZE"):
            self.env[f"RAJ_HOWARD_{name}"] = str(STUB)
        self.addCleanup(self._kill_stubs)

    def _kill_stubs(self):
        for f in self.pids.iterdir():
            if _alive(int(f.name)):
                os.kill(int(f.name), signal.SIGKILL)

    def cmd(self, *args):
        return [sys.executable, "-m", "raj_howard", *args]

    def run_cli(self, *args, timeout=20, **env):
        return subprocess.run(
            self.cmd(*args), env={**self.env, **env}, cwd=self.tmp, capture_output=True, text=True, timeout=timeout
        )

    def narrate(self, *extra, out="out.wav", **kw):
        return self.run_cli("narrate", "--text", " ".join(SENTENCES), "-o", str(self.tmp / out), *extra, **kw)

    def test_chatty_server_logs_do_not_hang_synthesis(self):
        res = self.narrate("--workers", "1", STUB_LOG_BYTES="50000")
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_local_servers_are_reached_directly_when_a_proxy_is_configured(self):
        proxy = {"http_proxy": "http://127.0.0.1:9", "no_proxy": "", "NO_PROXY": ""}
        try:
            res = self.narrate(**proxy)
        except subprocess.TimeoutExpired:
            self.fail("requests to the local model server went through the proxy")
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_server_startup_failure_reports_its_log(self):
        res = self.narrate(STUB_DIE="1")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("stub: cannot load model", res.stderr)

    def test_sigterm_stops_model_servers(self):
        proc = subprocess.Popen(
            self.cmd("narrate", "--text", " ".join(SENTENCES), "-o", str(self.tmp / "o.wav")),
            env={**self.env, "STUB_DELAY": "2"}, cwd=self.tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while not list(self.pids.iterdir()) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        proc.terminate()
        self.assertNotEqual(proc.wait(timeout=15), 0)
        pids = [int(f.name) for f in self.pids.iterdir()]
        self.assertTrue(pids)
        self.assertEqual([p for p in pids if _alive(p)], [])

    def test_verify_failure_exits_nonzero_but_keeps_output(self):
        res = self.narrate("--verify", "--retries", "0", STUB_TRANSCRIPT="something else entirely")
        self.assertEqual(res.returncode, 3, res.stderr)
        self.assertTrue((self.tmp / "out.wav").exists())
        self.assertFalse(json.loads(res.stdout)["qa"][0]["passed"])

    @unittest.skipUnless(sys.platform == "linux", "needs /proc")
    def test_verify_frees_extra_tts_servers_before_loading_asr(self):
        res = self.narrate("--verify", "--workers", "2", "--threads", "1", "--retries", "0")
        self.assertEqual(res.returncode, 3, res.stderr)
        started = [json.loads(f.read_text()) for f in self.pids.iterdir()]
        self.assertEqual(len(started), 3)
        self.assertEqual([len(s["others"]) for s in started if s["asr"]], [1])

    def test_verify_success_exits_zero(self):
        res = self.run_cli(
            "narrate", "--verify", "--text", " ".join(SENTENCES), "--max-cer", "0.9",
            "-o", str(self.tmp / "ok.wav"), STUB_TRANSCRIPT=SENTENCES[0],
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_unsupported_output_format_fails_before_starting_models(self):
        res = self.narrate(out="out.xyz")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Unsupported output format", res.stderr)
        self.assertEqual(list(self.pids.iterdir()), [])

    def requests_during(self, *extra, **env):
        """Run a one-worker narration and return (result, model requests it made)."""
        log = self.tmp / "requests.jsonl"
        log.unlink(missing_ok=True)
        res = self.narrate("--workers", "1", *extra, STUB_REQUEST_LOG=str(log), **env)
        reqs = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return res, reqs

    def test_interrupted_narration_resumes_at_the_unfinished_line(self):
        res, _ = self.requests_during(STUB_FAIL_ON="speech:3")
        self.assertNotEqual(res.returncode, 0)
        res, reqs = self.requests_during()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual([r["text"] for r in reqs], [SENTENCES[2]])
        self.assertEqual(json.loads(res.stdout)["chunks"], 3)

    def test_resume_does_not_reuse_audio_made_with_other_settings(self):
        self.requests_during(STUB_FAIL_ON="speech:3")
        _, reqs = self.requests_during("--seed", "7")
        self.assertEqual(len(reqs), 3)

    def test_interrupted_verification_resumes_at_the_unverified_line(self):
        args = ("--verify", "--retries", "0")
        res, _ = self.requests_during(*args, STUB_FAIL_ON="asr:3")
        self.assertNotEqual(res.returncode, 0)
        res, reqs = self.requests_during(*args)
        self.assertEqual([r["kind"] for r in reqs], ["asr"])
        self.assertEqual(len(json.loads(res.stdout)["qa"]), 3)

    def test_resumed_verification_can_still_retry_synthesis(self):
        self.requests_during("--verify", STUB_FAIL_ON="asr:1")
        res, reqs = self.requests_during("--verify", "--retries", "1")
        self.assertEqual(res.returncode, 3, res.stderr)
        self.assertEqual([r["kind"] for r in reqs].count("speech"), 3)

    def test_stricter_qa_settings_recheck_lines(self):
        self.requests_during("--verify", "--retries", "0", STUB_FAIL_ON="asr:3")
        _, reqs = self.requests_during("--verify", "--retries", "0", "--max-cer", "0.01")
        self.assertEqual([r["kind"] for r in reqs], ["asr"] * 3)

    def test_finished_narration_leaves_no_saved_clips(self):
        self.assertEqual(self.narrate().returncode, 0)
        self.assertEqual(list(self.home.rglob("*.wav")), [])

    def test_same_narration_cannot_run_twice_at_once(self):
        args = self.cmd("narrate", "--text", " ".join(SENTENCES), "-o", str(self.tmp / "a.wav"))
        first = subprocess.Popen(
            args, env={**self.env, "STUB_DELAY": "3"}, cwd=self.tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.addCleanup(first.wait)
        self.addCleanup(first.terminate)
        deadline = time.monotonic() + 10
        while not list(self.pids.iterdir()) and time.monotonic() < deadline:
            time.sleep(0.05)
        res = self.narrate()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("already running", res.stderr)

    def test_narration_reports_progress(self):
        res = self.narrate("--verify", "--retries", "0")
        for stage in ("synthesized", "verified"):
            for n in (1, 2, 3):
                self.assertIn(f"[{n}/3] {stage}", res.stderr)

    def test_numbers_are_spoken_as_words_but_captioned_as_digits(self):
        log, srt = self.tmp / "requests.jsonl", self.tmp / "out.srt"
        lines = ["ကျွန်တော် ၂၀၂၄ ခုနှစ်မှာ ရန်ကုန်ကို ရောက်ခဲ့ပါတယ်။", "စာအုပ် 15 အုပ်ကို ဒီနေ့ပဲ ဆိုင်မှာ ဝယ်ခဲ့ပါတယ်။"]
        res = self.run_cli(
            "narrate", "--workers", "1", "--text", " ".join(lines), "--srt", str(srt),
            "-o", str(self.tmp / "o.wav"), STUB_REQUEST_LOG=str(log),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        spoken = [json.loads(line)["text"] for line in log.read_text().splitlines()]
        self.assertIn("နှစ်ထောင့်နှစ်ဆယ့်လေး", spoken[0])
        self.assertIn("ဆယ့်ငါး", spoken[1])
        self.assertIn("၂၀၂၄", srt.read_text())
        self.assertIn("15", srt.read_text())

    def test_cloned_voice_is_saved_outside_the_repository_and_usable(self):
        self.narrate()
        res = self.run_cli("clone", "--audio", str(self.tmp / "out.wav"), "--name", "zz-test", "--text", "hello")
        self.addCleanup(shutil.rmtree, ROOT / "voices" / "zz-test", ignore_errors=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["dir"], str(self.home / "voices" / "zz-test"))
        self.assertEqual(self.narrate("--voice", "zz-test").returncode, 0)

    def test_cloned_voice_takes_precedence_over_a_preset_of_the_same_name(self):
        self.narrate()
        self.run_cli(
            "clone", "--audio", str(self.tmp / "out.wav"), "--name", "female", "--text", "hello",
            "--voices-dir", str(self.home / "voices"),
        )
        voices = json.loads(self.run_cli("doctor").stdout)["voices"]
        self.assertEqual(voices["female"]["path"], str(self.home / "voices" / "female"))

    def test_doctor_exits_zero_when_everything_is_installed(self):
        res = self.run_cli("doctor")
        self.assertEqual(res.returncode, 0, res.stdout)

    def test_doctor_exits_nonzero_when_a_model_is_missing(self):
        (self.home / "models" / "mmproj-Raj-0.6B-Q8_0.gguf").unlink()
        self.assertEqual(self.run_cli("doctor").returncode, 1)

    def test_installed_package_finds_preset_voices(self):
        site = self.tmp / "site"
        shutil.copytree(ROOT / "raj_howard", site / "raj_howard")
        shutil.copytree(ROOT / "voices", self.home / "voices")
        res = self.run_cli("doctor", PYTHONPATH=str(site))
        self.assertIn("female", json.loads(res.stdout)["voices"])


if __name__ == "__main__":
    unittest.main()
