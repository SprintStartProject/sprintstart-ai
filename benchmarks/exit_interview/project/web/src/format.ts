const formatters = new Map<string, Intl.NumberFormat>();

export function formatMoney(amount: string, currency: string, locale = "de-DE"): string {
  const key = `${locale}:${currency}`;
  let formatter = formatters.get(key);
  if (!formatter) {
    formatter = new Intl.NumberFormat(locale, { style: "currency", currency });
    formatters.set(key, formatter);
  }
  return formatter.format(Number(amount));
}

export function formatDate(iso: string, locale = "de-DE"): string {
  return new Date(iso).toLocaleDateString(locale, { day: "2-digit", month: "2-digit", year: "numeric" });
}

export function shortId(id: string): string {
  return id.slice(0, 8);
}
