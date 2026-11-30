import { useEffect, useState } from "react";
import type { Payment } from "../api/client";
import { formatDate, formatMoney, shortId } from "../format";

const PAGE_SIZE = 20;

interface PaymentsPage {
  items: Payment[];
  total: number;
}

async function fetchPayments(page: number): Promise<PaymentsPage> {
  const response = await fetch(`/v1/payments?page=${page}&size=${PAGE_SIZE}`);
  if (!response.ok) throw new Error(`Loading payments failed with ${response.status}`);
  return (await response.json()) as PaymentsPage;
}

export function PaymentsTable({ onSelect }: { onSelect: (payment: Payment) => void }) {
  const [page, setPage] = useState(0);
  const [data, setData] = useState<PaymentsPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchPayments(page)
      .then((result) => {
        if (!cancelled) setData(result);
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : "Loading failed");
      });
    return () => {
      cancelled = true;
    };
  }, [page]);

  if (error) return <p role="alert">{error}</p>;
  if (!data) return <p>Loading…</p>;

  const pages = Math.max(1, Math.ceil(data.total / PAGE_SIZE));

  return (
    <div>
      <table>
        <thead>
          <tr>
            <th>Payment</th>
            <th>Date</th>
            <th>Amount</th>
            <th>Method</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {data.items.map((payment) => (
            <tr key={payment.id} onClick={() => onSelect(payment)}>
              <td>{shortId(payment.id)}</td>
              <td>{formatDate(payment.createdAt)}</td>
              <td>{formatMoney(payment.amount, payment.currency)}</td>
              <td>{payment.method}</td>
              <td>{payment.status}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <nav>
        <button disabled={page === 0} onClick={() => setPage(page - 1)}>
          Previous
        </button>
        <span>
          {page + 1} / {pages}
        </span>
        <button disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
          Next
        </button>
      </nav>
    </div>
  );
}
