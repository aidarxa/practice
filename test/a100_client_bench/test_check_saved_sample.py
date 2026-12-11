import unittest

from check_saved_sample import oracle_rows


class DuckDBJsonTests(unittest.TestCase):
    def test_numeric_strings_are_decoded_only_for_huge_integer_columns(self):
        data = '[{"total":"121670917063761","code":"121670917063761","flag":true}]'
        self.assertEqual(oracle_rows(data, ["HUGEINT", "VARCHAR", "BOOLEAN"]),
                         [(121670917063761, "121670917063761", 1)])


if __name__ == "__main__":
    unittest.main()
