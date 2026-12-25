package com.acme.billing;

public class LineItem {
    private final String sku;
    private final int quantity;
    private final double unitPrice;

    public LineItem(String sku, int quantity, double unitPrice) {
        this.sku = sku;
        this.quantity = quantity;
        this.unitPrice = unitPrice;
    }

    public double amount() {
        return quantity * unitPrice;
    }
}
