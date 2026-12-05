CREATE TABLE merchants (
    id               VARCHAR(16) PRIMARY KEY,
    legal_name       VARCHAR(255) NOT NULL,
    display_name     VARCHAR(255) NOT NULL,
    email            VARCHAR(255) NOT NULL,
    iban             VARCHAR(34)  NOT NULL,
    currency         CHAR(3)      NOT NULL,
    status           VARCHAR(16)  NOT NULL,
    payout_frequency VARCHAR(16)  NOT NULL,
    marketplace      BOOLEAN      NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ  NOT NULL
);

CREATE TABLE audit_log (
    id      BIGSERIAL PRIMARY KEY,
    action  VARCHAR(64)  NOT NULL,
    subject VARCHAR(64)  NOT NULL,
    actor   VARCHAR(128) NOT NULL,
    at      TIMESTAMPTZ  NOT NULL
);

CREATE INDEX audit_log_subject_at ON audit_log (subject, at DESC);
