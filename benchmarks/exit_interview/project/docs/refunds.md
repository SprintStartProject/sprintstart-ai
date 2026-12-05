# Refunds

A refund returns all or part of a captured or settled payment.

## States

| State | Meaning |
| --- | --- |
| `REQUESTED` | We stored the refund and are about to send it |
| `SUBMITTED` | Paynova accepted the request |
| `CONFIRMED` | Paynova paid the money back |
| `FAILED` | Paynova refused; the amount counts as refundable again |

`CONFIRMED` and `FAILED` are final. Paynova reports the outcome with a webhook.

## Rules

- The total of all refunds can never exceed the payment.
- Partial refunds are limited per payment.
