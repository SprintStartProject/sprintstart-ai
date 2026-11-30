import { useState } from "react";
import type { Payment } from "../api/client";
import { formatDate, formatMoney } from "../format";
import { useRefund } from "./useRefund";

export function RefundPage({ payment }: { payment: Payment }) {
  const { refund, pending, error, availability } = useRefund(payment);
  const [amount, setAmount] = useState(payment.amount);

  return (
    <section>
      <h2>Refund {formatMoney(payment.amount, payment.currency)}</h2>
      {!availability.allowed && availability.availableFrom && (
        <p>Refunds are possible from {formatDate(availability.availableFrom.toISOString())}.</p>
      )}
      <label>
        Amount
        <input
          type="number"
          min="0.01"
          step="0.01"
          max={payment.amount}
          value={amount}
          onChange={(event) => setAmount(event.target.value)}
        />
      </label>
      <button disabled={!availability.allowed || pending} onClick={() => void refund(amount)}>
        {pending ? "Refunding…" : "Refund"}
      </button>
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
