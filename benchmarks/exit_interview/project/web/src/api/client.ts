export type PaymentMethod = "card" | "sepa_direct_debit" | "paypal";

export interface Payment {
  id: string;
  status: string;
  amount: string;
  currency: string;
  method: string;
  createdAt: string;
  redirectUrl: string | null;
}

interface CreatePayment {
  merchantId: string;
  customerId: string;
  amount: string;
  currency: string;
  method: PaymentMethod;
}

async function send<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch(`/v1${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", "Idempotency-Key": crypto.randomUUID(), ...init.headers },
  });
  if (!response.ok) throw new Error(`Request failed with ${response.status}`);
  return (await response.json()) as T;
}

export function createPayment(body: CreatePayment): Promise<Payment> {
  return send<Payment>("/payments", { method: "POST", body: JSON.stringify(body) });
}

export function requestRefund(paymentId: string, amount: string): Promise<{ id: string; state: string }> {
  return send(`/payments/${paymentId}/refunds`, { method: "POST", body: JSON.stringify({ amount }) });
}
