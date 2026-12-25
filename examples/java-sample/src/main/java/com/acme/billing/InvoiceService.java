package com.acme.billing;

public class InvoiceService implements Billable {
    public Invoice create(Customer customer, LineItem first) {
        Invoice invoice = new Invoice(customer);
        invoice.add(first);
        return invoice;
    }

    @Override
    public double bill(Invoice invoice) {
        return invoice.total();
    }
}
