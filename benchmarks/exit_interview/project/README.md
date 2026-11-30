# payments

The payments service: takes payments from the checkout, talks to Paynova, settles with Nordbank every night.

| Module | What it does |
| --- | --- |
| `common` | Money, currencies, ids |
| `api` | Payment and refund API, Paynova webhooks, FX rates |
| `settlement` | Nightly settlement, netting, bank upload and reconciliation |
| `web` | Checkout form and refund page (React) |
| `deploy` | Configuration and Helm chart |

## Run it locally

You need Docker (for Postgres) and Java 21.

```bash
docker compose up -d db
./gradlew :api:bootRun
```

The API listens on port 8080. The web app:

```bash
cd web && npm install && npm run dev
```

## Docs

- Architecture decisions: `docs/adr/`
- Webhooks: `docs/webhooks.md`
- Refunds: `docs/refunds.md`
- FX rates: `docs/fx.md`
- Currencies: `docs/currencies.md`
- Settlement batch runbook: `docs/runbooks/settlement-batch.md`
- Releasing: `RELEASING.md`
