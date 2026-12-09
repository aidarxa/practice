import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import run
import analyze


class PracticeTests(unittest.TestCase):
    def test_schedule(self):
        cases = run.ordered_cases(run.ROOT / "olap_bench/manifest.json")
        self.assertEqual(len(cases), 66)
        ssb = [f"q{n}" for n in (11, 12, 13, 21, 22, 23, 31, 32, 33, 34, 41, 42, 43)]
        self.assertEqual([c["query_id"] for c in cases[:13]], ssb)
        self.assertEqual(sum(c["status"] == "current_heavy" for c in cases), 2)
        plan = list(run.processes(cases))
        self.assertEqual(len(plan), 67)
        self.assertEqual(sum(len(items) for _, items in plan), 330)
        for _, items in plan[:-1]:
            self.assertEqual([i["phase"] for i in items], ["cold", "hot1", "hot2", "hot3"])
            self.assertEqual(len({i["case"]["id"] for i in items}), 1)
            sql = "\n".join(line for line in run.workload(items).splitlines()
                            if not line.startswith("\\"))
            self.assertEqual(run.baseline.statements(sql), [items[0]["case"]["sql"]] * 4)
        self.assertEqual([i["case"]["id"] for i in plan[-1][1]], [c["id"] for c in cases])
        self.assertEqual(len({c["id"] for c in cases}), 66)

    def test_chunked_result(self):
        body = b"0\n" * 800_000
        transcript = body + b"Rows returned: 800000\nTotal query time: 1.250 ms\n"
        reader = analyze.BufferedTranscript(io.BytesIO(transcript))
        pieces = list(reader.result_chunks())
        self.assertGreater(len(pieces), 1)
        self.assertEqual(b"".join(pieces), body)
        self.assertEqual(reader.line(), b"Rows returned: 800000\n")
        self.assertEqual(reader.line(), b"Total query time: 1.250 ms\n")

    def test_full_answer_roundtrip_and_typed_rows(self):
        contents = b'Columns: s_region | count\nRow 0: "A | B" | 9007199254740993\nRows returned: 1\n'
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "answer.txt.zst"
            result = analyze.consume_result(analyze.BufferedTranscript(io.BytesIO(contents)),
                                            b"--- Result ---\n", path)
            self.assertEqual(result["rows"], [("A | B", 9007199254740993)])
            self.assertEqual(result["printed_rows"], 1)
            self.assertTrue(path.is_file())
            import subprocess
            decoded = subprocess.check_output(["zstd", "-q", "-d", "-c", str(path)])
            self.assertEqual(decoded, b"--- Result ---\n" + contents)

    def test_empty_and_incomplete_result(self):
        record = analyze.consume_result(analyze.BufferedTranscript(io.BytesIO(
            b"Columns: x\n0\nRows returned: 0\n")), b"--- Result ---\n", None)
        self.assertEqual((record["rows"], record["row_count"], record["printed_rows"]), ([], 0, 0))
        with self.assertRaises(ValueError):
            list(analyze.BufferedTranscript(io.BytesIO(b"0\n")).result_chunks())

    def test_extract_marked_process(self):
        cases = run.ordered_cases(run.ROOT / "olap_bench/manifest.json")
        tag, items = next(run.processes(cases))
        process = dict(index=0, tag=tag, directory="process", items=items)
        body = b""
        for i in range(4):
            body += (f"{run.PREFIX}{i}__\n--- Result ---\nColumns: revenue\n42\n"
                     "Rows returned: 1\n").encode()
            body += (f"Timing model: {run.MODEL}\nTotal query time: 1.250 ms\n"
                     "Module events: plan_codegen=0 module_codegen=0 compiler=0 linker=0 "
                     "hits=3 misses=0 loads=0 symbols=0\n--- End ---\n").encode()
        body += f"{run.PREFIX}4__\n".encode()
        import subprocess
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            (root / "process").mkdir()
            (root / "answers").mkdir()
            compressed = subprocess.check_output(["zstd", "-q", "-1", "-T1", "-c"], input=body)
            (root / "process/stdout.txt.zst").write_bytes(compressed)
            records = analyze.extract_process(root, process, root / "answers")
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r["outcome"] == "executed" and r["zero_module_work"] for r in records))
            self.assertTrue(all(r["total_query_ms"] == 1.25 for r in records))
            self.assertEqual(len(list((root / "answers").glob("*.zst"))), 1)
            self.assertTrue(all(r["rows"] == [(42,)] for r in records))


if __name__ == "__main__":
    unittest.main()
