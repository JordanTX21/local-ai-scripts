import unittest
from inventory import Inventory, OutOfStockError


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory()
        self.inv.add("manzana", 10)
        self.inv.add("pera", 3)

    def test_add_accumulates(self):
        self.inv.add("manzana", 5)
        self.assertEqual(self.inv.quantity("manzana"), 15)

    def test_add_invalid_qty(self):
        with self.assertRaises(ValueError):
            self.inv.add("kiwi", 0)

    def test_remove_partial(self):
        self.inv.remove("manzana", 4)
        self.assertEqual(self.inv.quantity("manzana"), 6)

    def test_remove_all_deletes_item(self):
        self.inv.remove("pera", 3)
        self.assertNotIn("pera", self.inv.items())

    def test_remove_more_than_stock_raises(self):
        with self.assertRaises(OutOfStockError):
            self.inv.remove("pera", 5)
        self.assertEqual(self.inv.quantity("pera"), 3)

    def test_remove_unknown_item_raises(self):
        with self.assertRaises(OutOfStockError):
            self.inv.remove("kiwi", 1)

    def test_total_value(self):
        prices = {"manzana": 0.5, "pera": 1.25}
        self.assertEqual(self.inv.total_value(prices), 8.75)


if __name__ == "__main__":
    unittest.main()
