import { useCallback, useMemo, useState } from "react";
import { requestRefund, type Payment } from "../api/client";

const DAY = 24 * 60 * 60 * 1000;

export interface RefundAvailability {
  allowed: boolean;
  availableFrom: Date | null;
}

export function refundAvailability(payment: Payment, now: Date = new Date()): RefundAvailability {
  if (payment.status !== "CAPTURED" && payment.status !== "SETTLED") {
    return { allowed: false, availableFrom: null };
  }
  if (payment.method === "SEPA_DIRECT_DEBIT") {
    const availableFrom = new Date(new Date(payment.createdAt).getTime() + 56 * DAY);
    return { allowed: now >= availableFrom, availableFrom };
  }
  return { allowed: true, availableFrom: null };
}

export function useRefund(payment: Payment) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const availability = useMemo(() => refundAvailability(payment), [payment]);

  const refund = useCallback(
    async (amount: string) => {
      if (!availability.allowed) return;
      setPending(true);
      setError(null);
      try {
        await requestRefund(payment.id, amount);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Refund failed");
      } finally {
        setPending(false);
      }
    },
    [availability.allowed, payment.id],
  );

  return { refund, pending, error, availability };
}
