ALTER TABLE payments ADD COLUMN refunded_amount NUMERIC(19, 4) NOT NULL DEFAULT 0;

CREATE TABLE refunds (
    id                 UUID PRIMARY KEY,
    payment_id         UUID           NOT NULL REFERENCES payments (id),
    amount             NUMERIC(19, 4) NOT NULL,
    currency           CHAR(3)        NOT NULL,
    state              VARCHAR(16)    NOT NULL,
    provider_reference VARCHAR(64)
);

CREATE INDEX refunds_payment ON refunds (payment_id);
CREATE UNIQUE INDEX refunds_provider_reference ON refunds (provider_reference);
