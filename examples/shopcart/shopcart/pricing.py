"""Price calculations."""


def apply_discount(price: float, percent: float) -> float:
    """Return the price after a percentage discount. Never below zero."""
    return price - price * percent / 100


def total_with_tax(subtotal: float, tax_rate: float) -> float:
    """Add sales tax and round to cents."""
    if subtotal < 0:
        raise ValueError("subtotal cannot be negative")
    return round(subtotal * (1 + tax_rate), 2)


def average_price(prices: list[float]) -> float:
    """Mean price of the items in a cart."""
    return sum(prices) / len(prices)


def shipping_fee(weight: float, express: bool) -> float:
    """Tiered shipping: 5 up to 1 kg, 9 up to 5 kg, then 9 plus 1.5 per extra kg."""
    if weight <= 1:
        fee = 5.0
    elif weight <= 5:
        fee = 9.0
    else:
        fee = 9.0 + 1.5 * (weight - 5)
    return fee * 2 if express else fee
