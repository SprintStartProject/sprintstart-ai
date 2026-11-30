# ADR 0007: Idempotency keys

**Status:** accepted

## Context

Merchants retry requests when their network fails, and we retry calls to Paynova (ADR 0003). A retried "create payment" must not charge the customer twice.

## Decision

Every POST may carry an `Idempotency-Key` header. The stored key is `sha256(merchantId + ":" + Idempotency-Key)`, so two merchants can use the same key without colliding. The first response is stored; a repeated request gets the stored response back. 5xx responses are not stored, so the merchant can retry them.

Keys are deleted after a retention period by a nightly job.

## Consequences

- One table, `idempotency_keys`, with an index on `created_at` for the cleanup.
