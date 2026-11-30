# FX rates

Amounts in other currencies are converted with the European Central Bank's daily euro reference rates (`eurofxref-daily.xml`). The ECB publishes them on working days in the afternoon. Conversion goes through EUR: `amount / rate(from) * rate(to)`.

The rates are cached in memory by `FxRateCache`.
