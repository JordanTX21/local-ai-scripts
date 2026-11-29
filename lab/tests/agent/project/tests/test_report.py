import unittest
from inventory import Inventory, format_report


class TestReport(unittest.TestCase):
    def test_report_sorted_and_total(self):
        inv = Inventory()
        inv.add("pera", 2)
        inv.add("banana", 3)
        inv.add("manzana", 1)
        prices = {"pera": 1.5, "banana": 0.25, "manzana": 2.0}
        expected = (
            "banana: 3 x 0.25 = 0.75\n"
            "manzana: 1 x 2.00 = 2.00\n"
            "pera: 2 x 1.50 = 3.00\n"
            "TOTAL: 5.75"
        )
        self.assertEqual(format_report(inv, prices), expected)


if __name__ == "__main__":
    unittest.main()
