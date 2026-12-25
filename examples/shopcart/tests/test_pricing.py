from shopcart.pricing import apply_discount, total_with_tax


def test_discount_basic():
    assert apply_discount(200.0, 25.0) == 150.0


def test_discount_never_negative():
    assert apply_discount(50.0, 120.0) == 0.0


def test_tax_rounding():
    assert total_with_tax(19.99, 0.07) == 21.39
