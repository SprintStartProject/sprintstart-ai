package bench.payments.common

import java.math.BigDecimal
import java.math.RoundingMode

/**
 * An amount of money in one currency.
 *
 * Amounts are kept at [INTERNAL_SCALE] inside the service and rounded to the currency's
 * minor unit only when they leave it.
 */
data class Money(
    val amount: BigDecimal,
    val currency: Currency,
) : Comparable<Money> {
    init {
        require(amount.scale() <= INTERNAL_SCALE) { "Amount $amount has more than $INTERNAL_SCALE decimals" }
    }

    operator fun plus(other: Money): Money {
        requireSameCurrency(other)
        return Money(amount.add(other.amount).setScale(INTERNAL_SCALE, RoundingMode.HALF_EVEN), currency)
    }

    operator fun minus(other: Money): Money {
        requireSameCurrency(other)
        return Money(amount.subtract(other.amount).setScale(INTERNAL_SCALE, RoundingMode.HALF_EVEN), currency)
    }

    operator fun times(factor: BigDecimal): Money =
        Money(amount.multiply(factor).setScale(INTERNAL_SCALE, RoundingMode.HALF_EVEN), currency)

    operator fun unaryMinus(): Money = Money(amount.negate(), currency)

    fun isZero(): Boolean = amount.signum() == 0

    fun isNegative(): Boolean = amount.signum() < 0

    /** The amount as it is shown to merchants and sent to the bank. */
    fun toPublic(): BigDecimal = amount.setScale(currency.minorUnits, RoundingMode.HALF_EVEN)

    override fun compareTo(other: Money): Int {
        requireSameCurrency(other)
        return amount.compareTo(other.amount)
    }

    private fun requireSameCurrency(other: Money) {
        require(currency == other.currency) { "Cannot combine $currency with ${other.currency}" }
    }

    override fun toString(): String = "${toPublic().toPlainString()} ${currency.code}"

    companion object {
        const val INTERNAL_SCALE = 4

        fun zero(currency: Currency): Money = Money(BigDecimal.ZERO.setScale(INTERNAL_SCALE), currency)

        fun of(amount: String, currency: Currency): Money =
            Money(BigDecimal(amount).setScale(INTERNAL_SCALE, RoundingMode.HALF_EVEN), currency)

        fun ofMinor(minor: Long, currency: Currency): Money =
            Money(BigDecimal.valueOf(minor, currency.minorUnits).setScale(INTERNAL_SCALE), currency)
    }
}

fun Iterable<Money>.sum(currency: Currency): Money = fold(Money.zero(currency)) { acc, m -> acc + m }
