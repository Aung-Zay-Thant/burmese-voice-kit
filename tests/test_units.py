import hashlib
import contextlib
import io
import subprocess
import tempfile
import threading
import unicodedata
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from raj_howard import __version__, sysinfo
from raj_howard.cli import _download_file, main
from raj_howard.runtime import resolve_raj_models
from raj_howard.text import burmese_number, normalized_cer, speak_numbers, split_script

BODY = b"g" * 5000


class _Hub(BaseHTTPRequestHandler):
    """Mimics Hugging Face: /resolve redirects with the file's SHA-256, /cdn serves the bytes."""

    sha = hashlib.sha256(BODY).hexdigest()

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/resolve":
            self.send_response(302)
            self.send_header("Location", "/cdn")
            self.send_header("X-Linked-ETag", f'"{self.sha}"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY[:100] if self.path == "/truncated" else BODY)


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.srv = HTTPServer(("127.0.0.1", 0), _Hub)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "m.gguf"

    def fetch(self, path):
        with contextlib.redirect_stderr(io.StringIO()):
            _download_file(f"http://127.0.0.1:{self.srv.server_port}{path}", self.dest)

    def test_complete_download_is_saved(self):
        self.fetch("/resolve")
        self.assertEqual(self.dest.read_bytes(), BODY)

    def test_truncated_download_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "100 of 5000 bytes"):
            self.fetch("/truncated")
        self.assertFalse(self.dest.exists())

    def test_checksum_mismatch_is_rejected(self):
        with mock.patch.object(_Hub, "sha", "0" * 64), self.assertRaisesRegex(RuntimeError, "SHA-256"):
            self.fetch("/resolve")
        self.assertFalse(self.dest.exists())


class SplitScriptTest(unittest.TestCase):
    def test_unspaced_burmese_is_never_cut_inside_a_syllable(self):
        text = "မြန်မာနိုင်ငံတွင်ဆောင်ရွက်လျက်ရှိသည့်လုပ်ငန်းများနှင့်ပတ်သက်သည်" * 6
        for size in range(40, 160):
            chunks = [c.text for c in split_script(text, max_chars=size)]
            self.assertEqual("".join(chunks), text)
            for prev, cur in zip(chunks, chunks[1:]):
                self.assertLessEqual(len(prev), size)
                # A chunk may not open with a mark, a killed final (န်, င့်) or a stacked consonant.
                self.assertTrue("\u1000" <= cur[0] <= "\u1021", cur[:4])
                self.assertNotIn(cur[1], "\u1039\u103a", cur[:4])
                self.assertFalse(cur[1] == "\u1037" and cur[2] == "\u103a", cur[:4])
                self.assertNotEqual(prev[-1], "\u1039")


class CerTest(unittest.TestCase):
    def test_burmese_and_western_digits_are_equal(self):
        self.assertEqual(normalized_cer("၂၀၂၄ ခုနှစ် ၁၃၅၆၇၈၉", "2024 ခုနှစ် 1356789")[0], 0)

    def test_wrong_digits_still_count_as_errors(self):
        self.assertGreater(normalized_cer("၂၀၂၄", "2025")[0], 0)

    def test_spelled_out_numbers_equal_digits(self):
        # Real Howard -> Raj round trips: Raj writes correctly spoken numbers as digits.
        for script, heard in (
            ("ကျွန်တော် နှစ်ထောင့်နှစ်ဆယ့်လေး ခုနှစ်မှာ", "ကျွန်တော် ၂၀၂၄ ခုနှစ် မှာ"),
            ("စာအုပ် ဆယ့်ငါးအုပ်ကို သုံးထောင့်ငါးရာ ကျပ်နဲ့", "စာအုပ် ၁၅ အုပ်ကို ၃၅၀၀ ကျပ်နဲ့"),
        ):
            self.assertEqual(normalized_cer(script, heard)[0], 0, script)

    def test_thousands_separators_are_ignored(self):
        self.assertEqual(normalized_cer("3,500", "၃၅၀၀")[0], 0)


class NumberWordsTest(unittest.TestCase):
    def test_spoken_burmese_numbers(self):
        for digits, words in {
            "0": "သုည",
            "7": "ခုနစ်",
            "10": "ဆယ်",
            "15": "ဆယ့်ငါး",
            "40": "လေးဆယ်",
            "105": "တစ်ရာ့ငါး",
            "2024": "နှစ်ထောင့်နှစ်ဆယ့်လေး",
            "3500": "သုံးထောင့်ငါးရာ",
            "60000": "ခြောက်သောင်း",
            "250000": "နှစ်သိန်းငါးသောင်း",
            "12000000": "ဆယ့်နှစ်သန်း",
            "095": "သုညကိုးငါး",
        }.items():
            self.assertEqual(burmese_number(digits), unicodedata.normalize("NFC", words), digits)


class SpeakNumbersTest(unittest.TestCase):
    def check(self, text, spoken):
        self.assertEqual(speak_numbers(text), unicodedata.normalize("NFC", spoken))

    def test_burmese_and_western_digits_in_burmese_text(self):
        self.check("စာအုပ် ၁၅ အုပ်", "စာအုပ် ဆယ့်ငါး အုပ်")
        self.check("စာအုပ် 15 အုပ်", "စာအုပ် ဆယ့်ငါး အုပ်")

    def test_digits_next_to_english_words_are_left_alone(self):
        for text in ("iPhone 15 ကို ဝယ်တယ်။", "ဒီနေ့ 3 meetings ရှိတယ်။", "GPT-4 ကို သုံးတယ်။", "MP3 ဖိုင်", "I have 3 cats."):
            self.check(text, text)

    def test_separators_decimals_and_percent(self):
        self.check("၃,၅၀၀ ကျပ်", "သုံးထောင့်ငါးရာ ကျပ်")
        self.check("၃.၂၅ ကီလို", "သုံးဒသမနှစ်ငါး ကီလို")
        self.check("၅၀% လျှော့", "ငါးဆယ်ရာခိုင်နှုန်း လျှော့")

    def test_phone_numbers_are_read_digit_by_digit(self):
        self.check("ဖုန်း 09-123 45", "ဖုန်း သုညကိုး တစ်နှစ်သုံး လေးငါး")

    def test_sentence_ending_in_a_number_keeps_its_full_stop(self):
        self.check("အသက် 15.", "အသက် ဆယ့်ငါး.")

    def test_transcripts_match_in_either_form(self):
        for digits in ("၃.၂၅ ကီလို", "၅၀% လျှော့", "ဖုန်း 09-123 45"):
            self.assertEqual(normalized_cer(digits, speak_numbers(digits))[0], 0, digits)


class HostTest(unittest.TestCase):
    def test_effective_cpus_respects_affinity(self):
        with (
            mock.patch.object(sysinfo.os, "cpu_count", return_value=32),
            mock.patch.object(sysinfo.os, "sched_getaffinity", return_value={0, 1}, create=True),
            mock.patch.object(sysinfo, "_detect_physical_cpus", return_value=16),
            mock.patch.object(sysinfo, "_read_cgroup_cpu_limit", return_value=None),
        ):
            self.assertEqual(sysinfo.detect_host().effective_cpus, 2)


def _host(cpus, ram_gb):
    return sysinfo.HostProfile("linux", "x86_64", cpus, cpus, None, cpus, ram_gb, ())


class PlanTest(unittest.TestCase):
    def test_tts_workers_fit_in_ram(self):
        """A tts-server peaks at 3 GB, so 6 GB cannot hold two plus the OS."""
        self.assertEqual(sysinfo.plan_cpu_workers("tts", 8, _host(8, 6.0)).workers, 1)
        self.assertEqual(sysinfo.plan_cpu_workers("tts", 8, _host(8, 8.0)).workers, 2)

    def test_asr_workers_fit_in_ram(self):
        """A llama-server peaks at 2 GB."""
        self.assertEqual(sysinfo.plan_cpu_workers("asr", 8, _host(8, 4.0)).workers, 1)

    def test_tts_uses_two_narrow_workers_on_four_cpus(self):
        plan = sysinfo.plan_cpu_workers("tts", 8, _host(4, 16.0))
        self.assertEqual((plan.workers, plan.threads_per_worker), (2, 2))

    def test_single_worker_still_uses_all_four_cpus(self):
        for task, items, ram in (("tts", 1, 16.0), ("tts", 8, 4.0), ("asr", 8, 16.0)):
            plan = sysinfo.plan_cpu_workers(task, items, _host(4, ram))
            self.assertEqual((plan.workers, plan.threads_per_worker), (1, 4), (task, items, ram))


class ReleaseTest(unittest.TestCase):
    def test_setup_downloads_the_runtime_of_this_version(self):
        root = Path(__file__).resolve().parent.parent
        self.assertIn(f"/releases/download/v{__version__}\"", (root / "scripts/cloud-setup.sh").read_text())
        self.assertIn(f'version = "{__version__}"', (root / "pyproject.toml").read_text())


class CompactModelTest(unittest.TestCase):
    def quantize_calls(self, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            def download(url, dest):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"gguf")

            with (
                mock.patch("raj_howard.cli._download_file", download),
                mock.patch("raj_howard.cli.find_binary", return_value=Path("/bin/llama-quantize")),
                mock.patch("subprocess.run") as run,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["setup", "--dest", tmp, *flags]), 0)
            return run.call_count

    def test_setup_makes_the_compact_model_only_when_asked(self):
        self.assertEqual(self.quantize_calls(), 0)
        self.assertEqual(self.quantize_calls("--compact"), 1)

    def test_says_so_when_the_requested_model_is_not_installed(self):
        installed = {"Raj-0.6B-Q8_0.gguf", "mmproj-Raj-0.6B-Q8_0.gguf"}

        def find(patterns):
            return next((Path(n) for n in (p.split("/")[-1] for p in patterns) if n in installed), None)

        for quant, warns in (("Q4_K_M", True), ("Q8_0", False)):
            err = io.StringIO()
            with mock.patch("raj_howard.runtime.find_model", find), contextlib.redirect_stderr(err):
                llm, _ = resolve_raj_models(quant)
            self.assertEqual(llm.name, "Raj-0.6B-Q8_0.gguf")
            self.assertEqual("setup --compact" in err.getvalue(), warns, err.getvalue())


class AptInstallTest(unittest.TestCase):
    """Runs cloud-setup.sh's apt_install with stand-ins for id, sudo and apt-get."""

    def apt_install(self, uid, sudo_works):
        script = (Path(__file__).resolve().parent.parent / "scripts/cloud-setup.sh").read_text()
        function = script[script.index("apt_install() {") :].split("\n}\n")[0] + "\n}\n"
        stubs = f"""
        set -euo pipefail
        uname() {{ echo Linux; }}
        id() {{ echo {uid}; }}
        apt-get() {{ echo "apt-get $*" >&2; }}
        sudo() {{ {'echo "sudo $*" >&2' if sudo_works else 'return 1'}; }}
        """
        return subprocess.run(["bash", "-c", stubs + function + "apt_install ffmpeg"], capture_output=True, text=True)

    def test_root_installs_directly(self):
        res = self.apt_install(uid=0, sudo_works=False)
        self.assertIn("apt-get install", res.stderr)
        self.assertNotIn("sudo", res.stderr)

    def test_other_users_install_with_sudo(self):
        self.assertRegex(self.apt_install(uid=1000, sudo_works=True).stderr, r"sudo -n .*apt-get install .*ffmpeg")

    def test_says_what_to_install_without_root_or_sudo(self):
        res = self.apt_install(uid=1000, sudo_works=False)
        self.assertEqual(res.returncode, 0)
        self.assertIn("ffmpeg", res.stderr)
        self.assertNotIn("apt-get install -y", res.stderr)


if __name__ == "__main__":
    unittest.main()
