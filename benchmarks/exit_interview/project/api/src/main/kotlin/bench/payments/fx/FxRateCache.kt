package bench.payments.fx

import bench.payments.common.Currency
import bench.payments.common.Money
import org.springframework.stereotype.Component
import java.math.BigDecimal
import java.math.MathContext
import java.time.Clock
import java.time.Duration
import java.time.Instant
import java.util.concurrent.atomic.AtomicReference

@Component
class FxRateCache(
    private val ecb: EcbRateClient,
    private val clock: Clock,
) {
    private val maxAge = Duration.ofHours(26)
    private val cached = AtomicReference<Snapshot?>(null)

    fun convert(money: Money, to: Currency): Money {
        if (money.currency == to) return money
        val rates = current()
        val inEur = if (money.currency == Currency.EUR) money.amount else money.amount.divide(rates.of(money.currency), MathContext.DECIMAL64)
        val converted = if (to == Currency.EUR) inEur else inEur.multiply(rates.of(to))
        return Money(converted.setScale(Money.INTERNAL_SCALE, java.math.RoundingMode.HALF_EVEN), to)
    }

    private fun current(): Snapshot {
        val snapshot = cached.get()
        if (snapshot != null && Duration.between(snapshot.fetchedAt, clock.instant()) < maxAge) return snapshot
        val fresh = Snapshot(ecb.dailyRates(), clock.instant())
        cached.set(fresh)
        return fresh
    }

    private data class Snapshot(val rates: Map<Currency, BigDecimal>, val fetchedAt: Instant) {
        fun of(currency: Currency): BigDecimal = rates[currency] ?: error("No ECB rate for $currency")
    }
}
