class OutOfStockError(Exception):
    """Se lanza al intentar retirar mas unidades de las disponibles."""


class Inventory:
    def __init__(self):
        self._stock = {}

    def add(self, item: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("qty debe ser positivo")
        self._stock[item] = self._stock.get(item, 0) + qty

    def remove(self, item: str, qty: int) -> None:
        if qty <= 0:
            raise ValueError("qty debe ser positivo")
        current = self._stock.get(item, 0)
        self._stock[item] = current - qty
        if self._stock[item] == 0:
            del self._stock[item]

    def quantity(self, item: str) -> int:
        return self._stock.get(item, 0)

    def items(self) -> dict:
        return dict(self._stock)

    def total_value(self, prices: dict) -> float:
        total = 0.0
        for item, qty in self._stock.items():
            total += prices[item]
        return round(total, 2)
