#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.temporary.name) / "normalize"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                        str(Path(__file__).with_name("normalize_payload.cpp")), "-o", str(cls.binary)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def normalize(self, text, engine, types):
        return subprocess.run([str(self.binary), engine, types], input=text, capture_output=True)

    def test_native_formats_preserve_exact_values_and_spaces(self):
        csv = b'i,t,b,n\r\n9007199254740993,"  a,b  ",true,\\N\r\n'
        tsv = b'i\tt\tb\tn\n9007199254740993\t  a,b  \t1\t\\N\n'
        left = self.normalize(csv, "csv", "integer,text,boolean,text")
        right = self.normalize(tsv, "tsv", "integer,text,boolean,text")
        self.assertEqual(left.returncode, 0, left.stderr)
        self.assertEqual(left.stdout, right.stdout)
        self.assertIn(b"t  a,b  ", left.stdout)

    def test_quoted_text_quotes_embedded_newlines_and_backslashes(self):
        csv = b'a,b,c\n"x""y","a\nb","\\N"\n'
        tsv = b'a\tb\tc\nx"y\ta\\nb\t\\\\N\n'
        left = self.normalize(csv, "csv", "text,text,text")
        right = self.normalize(tsv, "tsv", "text,text,text")
        self.assertEqual(left.returncode, 0, left.stderr)
        self.assertEqual(left.stdout, right.stdout)

    def test_escaping_is_injective_and_duplicates_remain(self):
        result = self.normalize(b"x\nliteral\\\\x09\nactual\\ttab\nrepeat\nrepeat\n", "tsv", "text")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(b"trepeat\n"), 2)
        self.assertIn(b"tliteral\\x5cx09\n", result.stdout)
        self.assertIn(b"tactual\\x09tab\n", result.stdout)

    def test_bad_width_quoting_or_integer_fail_closed(self):
        for text, types in ((b'a\n"unclosed\n', "text"), (b'a\n"closed"x\n', "text"),
                            (b'a\n1,2\n', "integer"), (b'a\n9007199254740993oops\n', "integer"),
                            (b'a\n18446744073709551616\n', "integer")):
            with self.subTest(text=text):
                self.assertNotEqual(self.normalize(text, "csv", types).returncode, 0)

    def test_signed_and_unsigned_extremes_remain_exact(self):
        result = self.normalize(b'a\n-9223372036854775808\n18446744073709551615\n-0\n', "csv", "integer")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, b"i-9223372036854775808\ni18446744073709551615\ni0\n")


if __name__ == "__main__":
    unittest.main()
