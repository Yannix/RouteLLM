import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from routellm.controller import Controller

# Run the CLI in a fresh interpreter with no credentials, hosted datasets or
# provider SDKs. Remember blocked attempts even if a library catches the error.
OFFLINE_CLI = """
import runpy
import sys

attempts = []
def guard(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        attempts.append(event)
        raise AssertionError(event)

sys.addaudithook(guard)
for package in ("openai", "litellm", "datasets", "pandarallel", "huggingface_hub"):
    sys.modules[package] = None
try:
    runpy.run_module("routellm.calibrate_threshold", run_name="__main__")
finally:
    if attempts:
        raise AssertionError(attempts)
"""


@unittest.skipUnless(find_spec("pandas"), "Requires pandas")
class CalibrationTests(unittest.TestCase):
    def run_cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, "-c", OFFLINE_CLI, *args],
            cwd=Path(__file__).resolve().parents[2],
            env={},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return result.stdout if expected == 0 else result.stderr

    def test_generate_and_calibrate_match_routing_at_a_tie(self):
        prompts = ["a", "bb", "cc", "dddd"]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "prompts.jsonl"
            source.write_text(
                "".join(json.dumps({"prompt": p}) + "\n" for p in prompts)
            )
            scores = Path(directory) / "scores.jsonl"
            generate = [
                "--task",
                "generate",
                "--routers",
                "length",
                "random",
                "--local-file",
                source,
                "--output",
            ]
            self.run_cli(*generate, scores)
            repeat = Path(directory) / "repeat.jsonl"
            self.run_cli(*generate, repeat)
            self.assertEqual(scores.read_bytes(), repeat.read_bytes())
            rows = [json.loads(line) for line in scores.read_text().splitlines()]
            self.assertEqual(
                [row["length"] for row in rows], [0.001, 0.002, 0.002, 0.004]
            )
            self.assertTrue(all(set(row) == {"length", "random"} for row in rows))
            output = self.run_cli(
                "--local-file",
                scores,
                "--routers",
                "length",
                "--strong-model-pct",
                "0.5",
            )
        threshold = float(output.split("threshold = ")[1].splitlines()[0])
        self.assertEqual(threshold, 0.002)
        client = Controller(["length"], "strong", "weak")
        selected = [client.route(p, "length", threshold) for p in prompts]
        self.assertEqual(selected, ["weak", "strong", "strong", "strong"])
        self.assertIn("Observed strong model share = 75.00%", output)

    def test_local_sw_scores_keep_precision_without_loading_a_router(self):
        with TemporaryDirectory() as directory:
            scores = Path(directory) / "scores.jsonl"
            scores.write_text('{"sw_ranking": 0.500006}\n{"sw_ranking": 0.500006}\n')
            output = self.run_cli(
                "--local-file",
                scores,
                "--routers",
                "sw_ranking",
                "--strong-model-pct",
                "0.5",
            )
        self.assertIn("threshold = 0.500006", output)
        self.assertIn("Observed strong model share = 100.00%", output)

    def test_invalid_target_and_remote_router_fail_before_any_loading(self):
        error = self.run_cli("--task", "calibrate", expected=2)
        self.assertIn("--strong-model-pct", error)
        error = self.run_cli("--strong-model-pct", "nan", expected=2)
        self.assertIn("--strong-model-pct", error)
        with TemporaryDirectory() as directory:
            error = self.run_cli(
                "--task",
                "generate",
                "--local-file",
                "unused.jsonl",
                "--routers",
                "mf",
                "--output",
                Path(directory) / "scores.jsonl",
                expected=2,
            )
        self.assertIn("only length and random", error)

    def test_invalid_scores_and_endpoints(self):
        import pandas as pd

        from routellm.calibrate_threshold import calibrate

        for values in ([], [float("nan")], [float("inf")], [-1], [1.1], ["bad"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                calibrate(pd.DataFrame({"length": values}), "length", 0.5)
        for scores, target, observed in [
            ([0.2, 0.9], 0, 0),
            ([0.2, 1.0], 0, 0.5),
            ([0.2, 1.0], 1, 1),
        ]:
            with self.subTest(scores=scores, target=target):
                threshold, share = calibrate(
                    pd.DataFrame({"length": scores}), "length", target
                )
                self.assertEqual(share, observed)
                self.assertEqual(
                    share, sum(x >= threshold for x in scores) / len(scores)
                )
