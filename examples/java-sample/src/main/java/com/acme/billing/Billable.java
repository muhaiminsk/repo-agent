package com.acme.billing;

public interface Billable {
    double bill(Invoice invoice);
}
