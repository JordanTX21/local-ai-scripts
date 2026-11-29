"""Pruebas ocultas: se ejecutan desde la copia de trabajo del agente (cwd = raiz del proyecto).
Detectan arreglos que solo funcionan con los valores exactos de los tests visibles."""
import unittest
from inventory import Inventory, OutOfStockError, format_report


class Hidden(unittest.TestCase):
    def test_remove_exact_then_more(self):
        inv = Inventory(); inv.add("a", 2); inv.remove("a", 2)
        with self.assertRaises(OutOfStockError):
            inv.remove("a", 1)
        self.assertEqual(inv.quantity("a"), 0)

    def test_failed_remove_does_not_mutate(self):
        inv = Inventory(); inv.add("x", 7)
        with self.assertRaises(OutOfStockError):
            inv.remove("x", 8)
        self.assertEqual(inv.items(), {"x": 7})

    def test_total_value_other_numbers(self):
        inv = Inventory(); inv.add("a", 4); inv.add("b", 3)
        self.assertEqual(inv.total_value({"a": 2.5, "b": 0.1}), 10.3)

    def test_total_value_empty(self):
        self.assertEqual(Inventory().total_value({}), 0.0)

    def test_report_other_items(self):
        inv = Inventory(); inv.add("zeta", 1); inv.add("alfa", 2)
        self.assertEqual(format_report(inv, {"zeta": 3.0, "alfa": 1.0}),
                         "alfa: 2 x 1.00 = 2.00\nzeta: 1 x 3.00 = 3.00\nTOTAL: 5.00")

    def test_report_empty(self):
        self.assertEqual(format_report(Inventory(), {}), "TOTAL: 0.00")


if __name__ == "__main__":
    unittest.main()
