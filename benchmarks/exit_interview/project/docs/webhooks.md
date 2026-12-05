# Paynova webhooks

Paynova calls `POST /webhooks/paynova` when a payment changes state.

## Verifying a webhook

Each request carries two headers:

- `Paynova-Timestamp`: seconds since the epoch when Paynova sent it
- `Paynova-Signature`: `v1=` followed by the hex HMAC-SHA256 of `<timestamp>.<raw body>`, keyed with the webhook secret

We reject a webhook when the signature does not match, or when the timestamp is more than 5 minutes away from our clock (replay protection).

## Handling

Events are processed once: their ids are stored in `processed_events`. The handler fetches the payment from Paynova and moves our payment to the state Paynova reports, if that transition is allowed.
