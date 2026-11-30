import { describe, expect, it } from "vitest";
import type { Payment } from "../api/client";
import { refundAvailability } from "./useRefund";

function payment(overrides: Partial<Payment>): Payment {
  return {
    id: "6f1c3b52-0000-0000-0000-000000000001",
    status: "CAPTURED",
    amount: "50.00",
    currency: "EUR",
    method: "CARD",
    createdAt: "2026-01-01T10:00:00Z",
    redirectUrl: null,
    ...overrides,
  };
}

describe("refundAvailability", () => {
  it("allows card refunds right away", () => {
    expect(refundAvailability(payment({}), new Date("2026-01-02")).allowed).toBe(true);
  });

  it("blocks refunds of payments that were never captured", () => {
    expect(refundAvailability(payment({ status: "PENDING" })).allowed).toBe(false);
  });

  it("tells when a SEPA refund becomes possible", () => {
    const result = refundAvailability(payment({ method: "SEPA_DIRECT_DEBIT" }), new Date("2026-01-10"));
    expect(result.allowed).toBe(false);
    expect(result.availableFrom?.toISOString().slice(0, 10)).toBe("2026-02-26");
  });
});
