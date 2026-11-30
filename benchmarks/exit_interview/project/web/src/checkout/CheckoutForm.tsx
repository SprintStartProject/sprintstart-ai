import { useState } from "react";
import { createPayment, type PaymentMethod } from "../api/client";

interface CheckoutFormProps {
  merchantId: string;
  customerId: string;
  amount: string;
  currency: string;
}

export function CheckoutForm({ merchantId, customerId, amount, currency }: CheckoutFormProps) {
  const [method, setMethod] = useState<PaymentMethod>("card");
  const [status, setStatus] = useState<"idle" | "sending" | "redirecting" | "failed">("idle");
  const [error, setError] = useState<string | null>(null);

  async function pay() {
    setStatus("sending");
    setError(null);
    try {
      const payment = await createPayment({ merchantId, customerId, amount, currency, method });
      if (!payment.redirectUrl) {
        setStatus("idle");
        return;
      }
      setStatus("redirecting");
      window.setTimeout(() => {
        window.location.assign(payment.redirectUrl!);
      }, 1500);
    } catch (e) {
      setStatus("failed");
      setError(e instanceof Error ? e.message : "Payment failed");
    }
  }

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        void pay();
      }}
    >
      <fieldset disabled={status === "sending" || status === "redirecting"}>
        <legend>
          Pay {amount} {currency}
        </legend>
        <label>
          <input type="radio" checked={method === "card"} onChange={() => setMethod("card")} />
          Card
        </label>
        <label>
          <input
            type="radio"
            checked={method === "sepa_direct_debit"}
            onChange={() => setMethod("sepa_direct_debit")}
          />
          SEPA direct debit
        </label>
        <label>
          <input type="radio" checked={method === "paypal"} onChange={() => setMethod("paypal")} />
          PayPal
        </label>
        <button type="submit">{status === "redirecting" ? "Redirecting…" : "Pay now"}</button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
    </form>
  );
}
