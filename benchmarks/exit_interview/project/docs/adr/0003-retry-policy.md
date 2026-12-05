# ADR 0003: Retrying calls to Paynova

**Status:** accepted

## Context

Paynova answers 429 or 5xx during load peaks and maintenance windows. Failing a payment for a transient error loses the sale.

## Decision

Calls to Paynova are retried with exponential backoff: the first retry after 1 minute, each next one after twice the previous delay (`payment.retry.first-delay`, `payment.retry.multiplier`). Only 429 and 5xx are retried. The number of attempts is configured per environment in `payment.retry.max-attempts`.

## Consequences

- Every call to Paynova must be idempotent, see ADR 0007.
- A payment can stay pending for a while before it fails.
