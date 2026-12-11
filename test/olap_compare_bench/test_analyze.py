#!/usr/bin/env python3
import tempfile
import gzip
from pathlib import Path
import unittest

import analyze


class AnalysisTests(unittest.TestCase):
    def test_exact_cells(self):
        self.assertEqual(analyze.typed_cell("9007199254740993", "integer"), 9007199254740993)
        self.assertEqual(analyze.tsv_cell(r"hello\tthere\\N"), "hello\tthere\\N")
        self.assertIsNone(analyze.tsv_cell(r"\N"))
        self.assertEqual(analyze.tsv_cell("  keep spaces  "), "  keep spaces  ")
        self.assertTrue(analyze.equal_small([[1, 0.1]], [[1, 0.1 + 1e-12]], False))
        self.assertFalse(analyze.equal_small([[9007199254740993]], [[9007199254740992]], False))

    def test_full_constant_not_a_sample(self):
        self.assertTrue(analyze.repeated_region(b"false\n" * 17, 0, 102, b"false\n", 17))
        self.assertFalse(analyze.repeated_region(b"false\n" * 16 + b"true \n", 0, 102, b"false\n", 17))

    def test_native_csv_crlf_is_not_a_value_mismatch(self):
        self.assertEqual(analyze.boolean_unit(b"false\r\n", 0, False, "duckdb"), b"false\r\n")
        self.assertEqual(analyze.boolean_unit(b"true\n", 0, True, "duckdb"), b"true\n")
        self.assertEqual(analyze.canonical_integer_block(b"9007199254740993,-4\r\n", "duckdb"),
                         b"9007199254740993\t-4\n")
        self.assertEqual(analyze.tsv_cell("keep\rinside"), "keep\rinside")

    def test_native_framing_csv_tsv(self):
        for engine in ("duckdb", "clickhouse"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                (root / "analysis").mkdir()
                directory = root / "process"
                directory.mkdir()
                prefix = analyze.run.PREFIX
                if engine == "duckdb":
                    text = (f"{prefix}0__\nnum,text,nil\n9007199254740993,\"  a,b  \",\\N\n"
                            "Run Time (s): real 0.001 user 0.000123 sys 0.000000\n"
                            f"{prefix}1__\nRun Time (s): real 0.002 user 0.000000 sys 0.000000\n"
                            f"{prefix}2__\nnum,text,nil\n17,x,\\N\n"
                            "Run Time (s): real 0.003 user 0.000000 sys 0.000000\n"
                            f"{prefix}3__\n")
                    errors = "Binder Error: unknown column\n"
                else:
                    text = (f"/* {prefix}0__ */\nSELECT toy;\nnum\ttext\tnil\n9007199254740993\t  a,b  \t\\N\n"
                            f"/* {prefix}1__ */\nSELECT missing;\n"
                            f"/* {prefix}2__ */\nSELECT toy;\nnum\ttext\tnil\n17\tx\t\\N\n")
                    errors = "0.001\n0.002\nCode: 47. Unknown column\n0.003\n"
                (directory / "stdout.log").write_text(text)
                (directory / "stderr.log").write_text(errors)
                case = dict(id="toy--s0", query_id="toy", statement_index=0, class_id="toy",
                            result_types=["integer", "text", "integer"])
                process = dict(directory="process", engine=engine, variant="star", index=0, tag="toy",
                               timed_out=False, items=[dict(case=case, phase=phase, trial=i)
                                                       for i, phase in enumerate(["cold", "hot1", "hot2"])])
                records = analyze.extract(root, process, True, 3)
                self.assertEqual([r["outcome"] for r in records], ["executed", "sql-error", "executed"])
                self.assertEqual(records[0]["rows"], [[9007199254740993, "  a,b  ", None]])
                self.assertEqual(records[2]["temperature_status"], "repeat-after-error")
                self.assertEqual([r["timing_ms"] for r in records], [1, 2, 3])
                self.assertTrue(list((root / "answers" / engine / "star").glob("toy--s0.*")))

    def test_compressed_transcript_is_opened_offline(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            payload = b"headers\nfull result\n"
            (root / "stdout.log.gz").write_bytes(gzip.compress(payload))
            with analyze.transcript(root) as stream:
                self.assertEqual(stream.read(), payload)
            self.assertEqual(list(root.iterdir()), [root / "stdout.log.gz"])

    def test_deadline_with_printed_prefix_is_timeout_not_a_full_answer(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory = root / "process"
            directory.mkdir()
            prefix = analyze.run.PREFIX
            text = (f"{prefix}0__\nvalue\nnot-a-complete-Integer\n"
                    "Run Time (s): real 120.001 user 1.000 sys 0.000\n"
                    f"{prefix}1__\n")
            (directory / "stdout.log").write_text(text)
            (directory / "stderr.log").write_text("")
            (directory / "watchdog-0.fired").write_text("SIGINT\n")
            case = dict(id="toy--s0", query_id="toy", statement_index=0,
                        class_id="toy", result_types=["integer"])
            process = dict(directory="process", engine="duckdb", variant="star", index=0, tag="toy",
                           timed_out=True, items=[dict(case=case, phase="cold", trial=0)])
            records = analyze.extract(root, process, False, 0)
            self.assertEqual(records[0]["outcome"], "timeout")
            self.assertTrue(records[0]["partial_output"])
            self.assertEqual(records[0]["native_seconds"], "120.001")
            self.assertEqual(list((root / "answers").rglob("*.gz")), [])

    def test_deadline_normalization_preserves_raw_metadata_and_native_time(self):
        source = [
            dict(outcome="executed", phase="hot1", temperature_status="hot1", deadline_fired=True,
                 native_seconds="121.651", timing_ms=121651, row_count=10236522),
            dict(outcome="not-executed", phase="hot2", temperature_status="hot2", deadline_fired=False),
        ]
        fixed = analyze.normalize_deadline_records(source)
        self.assertEqual(source[0]["outcome"], "executed")
        self.assertEqual(fixed[0]["outcome"], "timeout")
        self.assertEqual(fixed[0]["native_seconds"], source[0]["native_seconds"])
        self.assertEqual(fixed[0]["row_count"], source[0]["row_count"])
        self.assertEqual(fixed[1]["temperature_status"], "repeat-after-error")


if __name__ == "__main__":
    unittest.main()
