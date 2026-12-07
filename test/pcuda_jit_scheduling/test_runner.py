import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("jit_scheduling_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerChecks(unittest.TestCase):
    def test_analyzer_cli_uses_local_validator(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("analyze.py")), "--help"],
            cwd=runner.ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--reference", result.stdout)

    def test_analysis_timing_models(self):
        with patch.dict(sys.modules, {"run": runner}):
            analyzer = runner.baseline.load("jit_scheduling_analysis", "test/pcuda_jit_scheduling/analyze.py")
        parser = runner.baseline.load("jit_scheduling_metrics_test", "olap_bench/tools/run_olap_bench.py")
        values = ("Prepare time: 1 ms\nCode generation time: 2 ms\nACPP compilation time: 3 ms\n"
                  "Library load time: 4 ms\nGenerated execute time: 5 ms\n"
                  "Result materialization/fetch time: 6 ms\nEngine processing time: 15 ms\n"
                  "Total query time: 21 ms\n")
        ordinary = "pcuda-modules-v1"
        overlap = "pcuda-modules-overlap-exp-v1"
        metric = analyzer.parse_measurement(values + "Timing model: " + ordinary, parser, ordinary)
        self.assertEqual(metric["engine_component_sum_ms"], 15)
        self.assertEqual(metric["timing_component_sum_ms"], 21)
        metric = analyzer.parse_measurement(values + "Timing model: " + overlap, parser, overlap)
        self.assertTrue(all(metric[key] is None for key in parser.DERIVED_TIMING_FIELDS))
        with self.assertRaises(ValueError):
            analyzer.parse_measurement(values + "Timing model: " + ordinary, parser, overlap)

    def test_analysis_pairing_and_source_identity(self):
        with patch.dict(sys.modules, {"run": runner}):
            analyzer = runner.baseline.load("jit_scheduling_analysis_pairs", "test/pcuda_jit_scheduling/analyze.py")
        left = [dict(block=0, metrics={"summary_ms": 10}), dict(block=1, metrics={"summary_ms": 20})]
        right = [dict(block=1, metrics={"summary_ms": 17}), dict(block=0, metrics={"summary_ms": 8})]
        differences, faster = analyzer.paired_difference(left, right, ["summary_ms"])
        self.assertEqual(differences["summary_ms"]["values"], [-2, -3])
        self.assertEqual(faster, 2)
        with self.assertRaises(ValueError):
            analyzer.paired_difference(left, right[:1], ["summary_ms"])
        with self.assertRaises(ValueError):
            analyzer.paired_difference(left + left[:1], right, ["summary_ms"])
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            for number in (1, 2):
                directory = root / str(number)
                directory.mkdir()
                identity = str(number) * 64
                (directory / (identity + ".cpp")).write_text('const char* id="' + identity + '";')
            self.assertEqual(analyzer.sources(root / "1"), analyzer.sources(root / "2"))
            (root / "2" / ("2" * 64 + ".cpp")).write_text("different body")
            self.assertNotEqual(analyzer.sources(root / "1"), analyzer.sources(root / "2"))

    def test_schedule_limit_and_ablation(self):
        selected = [case for case in runner.cases() if case["query_id"] in runner.previous.previous.MEASURED]
        jobs = list(runner.schedule(selected, 3))
        self.assertEqual(len(jobs), 252)
        self.assertTrue(all(count == 3 for count in Counter(
            (job["case_id"], job["variant"], job["traces"]) for job in jobs).values()))
        for query in runner.ABLATION:
            self.assertEqual({job["variant"] for job in jobs if job["query"] == query}, set(runner.VARIANTS))
        with self.assertRaises(ValueError):
            list(runner.schedule(selected, 4))

    def test_long_sequence_is_not_two_processes(self):
        corpus = runner.cases()
        sequence = corpus + list(reversed(corpus))
        items, text = runner.baseline.workload(sequence, 1, 1000)
        self.assertEqual(len(items), 132)
        self.assertEqual([item["case_id"] for item in items[:66]],
                         list(reversed([item["case_id"] for item in items[66:]])))
        self.assertEqual(text.count("\\q"), 1)

    def test_long_plain_uses_selected_build_without_observer(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            build = root / "final-build"
            output = root / "long"
            with patch.object(runner, "invoke") as invoke:
                runner.collect_long(root, output, observed=False, build=build)
            invoke.assert_called_once()
            args = invoke.call_args.args
            self.assertEqual(args[1], [str(build / "db_cli")])
            self.assertNotIn("CRYSTAL_REPAIR_ALLOCATION_LOG", args[2])
            self.assertNotIn("CRYSTAL_QUERY_CHECKPOINT_LOG", args[2])
            self.assertEqual(args[2]["CRYSTAL_PCUDA_MANIFEST"], str(build / "pcuda-jit/toolchain.manifest"))
            self.assertEqual(len(invoke.call_args.kwargs["items"]), 132)

    def test_environment_flags_and_private_caches(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            env = runner.environment(root / "process", root / "build", True, True)
            config = (root / "process/crystal.conf").read_text()
            self.assertEqual(env["CRYSTAL_JIT_OVERLAP_EXPERIMENT"], "1")
            self.assertIn("reuse_scratch_buffers=on\n", config)
            self.assertIn("jit_jobs=4\n", config)
            self.assertEqual(env["ACPP_APPDB_DIR"], str(root / "process/appdb"))


if __name__ == "__main__":
    unittest.main()
