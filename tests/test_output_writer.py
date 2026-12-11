import csv
import tempfile
import unittest
from pathlib import Path

from io_support.output_writer import configure_output, restore_output, write_table


class OutputWriterTests(unittest.TestCase):
    def test_table_data_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "results"
            previous = configure_output(output_dir)
            try:
                path = write_table("sample.csv", ["label", "value"], iter([('A; "B"', 2.5)]))
                duplicate = write_table("sample.csv", ["label", "value"], [("C", 3)])
                with self.assertRaises(ValueError):
                    write_table("sample.csv", ["label", "value"], [("incomplete",)])
            finally:
                restore_output(previous)

            self.assertEqual(duplicate, output_dir / "sample_2.csv")
            header, data = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(header.removeprefix("# ").split(";  "), ["label", "value"])
            label, value = next(csv.reader([data], delimiter=";", skipinitialspace=True))
            self.assertEqual(label, 'A; "B"')
            self.assertEqual(float(value), 2.5)

    def test_existing_outputs_are_preserved_unless_forced(self):
        for force in (False, True):
            with self.subTest(force=force), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sample.csv"
                for value in (1, 2, 3):
                    previous = configure_output(tmp, force)
                    try:
                        write_table(path.name, ["value"], [(value,)])
                    finally:
                        restore_output(previous)

                self.assertEqual(int(path.read_text(encoding="utf-8").splitlines()[-1]), 3)
                values = [int(file.read_text(encoding="utf-8").splitlines()[-1]) for file in path.parent.iterdir()]
                self.assertCountEqual(values, [3] if force else [1, 2, 3])
