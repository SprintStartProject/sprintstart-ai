# ADR 0001: PostgreSQL as the only database

**Status:** accepted

## Context

Payments, refunds and the ledger change together: a refund lowers what a merchant is owed in the same step that records the refund. We considered MongoDB, which the checkout team already ran.

## Decision

We use PostgreSQL 16. The ledger needs transactions across the payments, refunds and settlement tables, and we want foreign keys between them.

## Consequences

- One managed Postgres instance per environment.
- Migrations with Flyway, run by the release workflow.
