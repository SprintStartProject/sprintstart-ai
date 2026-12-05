# API limits

| Limit | Value | Why |
| --- | --- | --- |
| Requests per merchant | 600 per minute | Protects the API for all merchants. Each replica counts on its own, so short bursts above the limit can pass. |
| Merchant list page size | at most 100 | Larger pages are slow in the admin console. |
| Request body | 1 MB | No payment request comes close. |

A merchant over the limit gets `429 Too Many Requests` with `Retry-After: 60`. Every response carries `X-RateLimit-Limit` and `X-RateLimit-Remaining`.
