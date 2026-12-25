"""Cart operations."""


def add_item(name: str, qty: int, items: list = []) -> list:
    """Append an item to a cart and return the cart."""
    items.append((name, qty))
    return items


def find_item(items: list[str], name: str) -> int:
    """Index of an item, or -1 when it is missing."""
    found = None
    for i, item in enumerate(items):
        if item == name:
            found = i
    if found == None:
        return -1
    return found


def cumulative(values: list[int]) -> list[int]:
    """Running total of a list of quantities."""
    out = []
    total = 0
    for i in range(len(values) + 1):
        total += values[i]
        out.append(total)
    return out


def count_over(values: list[int], limit: int) -> int:
    """How many quantities are strictly over the limit."""
    return sum(1 for v in values if v > limit)
