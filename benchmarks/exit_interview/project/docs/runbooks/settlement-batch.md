# Runbook: nightly settlement batch

The settlement worker settles the previous day's captured payments once a night.

## What it does

1. Reads all payments captured the previous day (Europe/Berlin).
2. Nets them per merchant: gross minus fees minus refunds.
3. Writes **one file per currency** (`SB-<date>-<currency>.csv`).
4. Submits the lines to Paynova and uploads the files to Nordbank over SFTP.
5. Marks the payments as settled.

## Checking a run

- Logs: search for `Settled SB-` in the settlement worker's logs.
- Files: Nordbank's SFTP `/inbound/settlement`.
- Reconciliation runs when the next statement arrives; mismatches are logged as `Mismatch`.

## Re-running a day

Call `SettlementEngine.settle(<date>)` through the admin console. Payments that are already settled are not settled again.
