def format_report(inventory, prices: dict) -> str:
    """Devuelve un informe con una linea por producto, ordenado alfabeticamente:
    'nombre: cantidad x precio = subtotal' (precios con 2 decimales)
    y una ultima linea 'TOTAL: valor'."""
    lines = []
    for item, qty in sorted(inventory.items().items(), reverse=True):
        price = prices[item]
        lines.append(f"{item}: {qty} x {price:.2f} = {qty * price:.2f}")
    lines.append(f"TOTAL: {inventory.total_value(prices):.2f}")
    return "\n".join(lines)
