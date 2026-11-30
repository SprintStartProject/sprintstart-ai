CREATE TABLE payments (
    id                 UUID PRIMARY KEY,
    merchant_id        VARCHAR(16)    NOT NULL,
    customer_id        VARCHAR(16)    NOT NULL,
    amount             NUMERIC(19, 4) NOT NULL,
    currency           CHAR(3)        NOT NULL,
    method             VARCHAR(32)    NOT NULL,
    status             VARCHAR(16)    NOT NULL,
    created_at         TIMESTAMPTZ    NOT NULL,
    captured_at        TIMESTAMPTZ,
    provider_reference VARCHAR(64),
    description        VARCHAR(255)
);

CREATE INDEX payments_merchant_created ON payments (merchant_id, created_at);
CREATE INDEX payments_status_captured ON payments (status, captured_at);
CREATE UNIQUE INDEX payments_provider_reference ON payments (provider_reference);

CREATE TABLE idempotency_keys (
    key        VARCHAR(80) PRIMARY KEY,
    status     INTEGER     NOT NULL,
    body       TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX idempotency_keys_created ON idempotency_keys (created_at);
