#!/usr/bin/env python3
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

BINARY = os.environ.get("CHECK_INTEGER_PAYLOAD")


@unittest.skipUnless(BINARY, "Native checker binary is supplied by the offline validation recipe")
class NativeProjectionTests(unittest.TestCase):
    def test_exact_multisets_lf_crlf_duplicates_and_failures(self):
        with tempfile.TemporaryDirectory() as name:
            data = Path(name)
            for filename, values in [("LINEORDER0", [1, 1, 2]), ("LINEORDER12", [7, 7, -4]), ("LINEORDER13", [10, 5, 0])]:
                (data / filename).write_bytes(struct.pack("<" + "i" * len(values), *values))
            fixtures = [
                ("key", "csv", b"key\r\n2\r\n1\r\n1\r\n", True),
                ("key", "csv", b"key\r\n1\r\n1\r\n1\r\n", False),
                ("key", "tsv", b"key\n1\n2\n", False),
                ("key", "tsv", b"key\n1\n1\n2\n2\n", False),
                ("key", "csv", b"key\r\n9007199254740993\r\n1\r\n2\r\n", False),
                ("key", "csv", b"key\r\n9223372036854775808\r\n1\r\n2\r\n", False),
                ("pair", "csv", b"key,revenue\r\n2,-4\r\n1,7\r\n1,7\r\n", True),
                ("pair", "tsv", b"key\trevenue\n1\t7\n2\t-4\n1\t7\n", True),
                ("pair", "csv", b"key,revenue\r\n1,7\r\n1,7\r\n1,7\r\n", False),
                ("pair", "csv", b"key,revenue\r\n1,7\r\n2,7\r\n1,-4\r\n", False),
                ("diff", "csv", b"diff\r\n-4\r\n2\r\n-3\r\n", True),
                ("diff", "csv", b"diff\r\n-4\r\n2\r\n-3.0\r\n", False),
            ]
            for mode, dialect, payload, expected in fixtures:
                with self.subTest(mode=mode, dialect=dialect, payload=payload):
                    result = subprocess.run([BINARY, mode, str(data), dialect], input=payload, capture_output=True)
                    self.assertEqual(result.returncode == 0, expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
