package com.acme.billing;

import java.util.ArrayList;
import java.util.List;

/** An invoice made of line items. */
public class Invoice {
    private final List<LineItem> items = new ArrayList<>();
    private final Customer customer;

    public Invoice(Customer customer) {
        this.customer = customer;
    }

    public void add(LineItem item) {
        items.add(item);
    }

    public double total() {
        double sum = 0;
        for (LineItem item : items) {
            sum += item.amount();
        }
        return sum;
    }

    public Customer getCustomer() {
        return customer;
    }
}
