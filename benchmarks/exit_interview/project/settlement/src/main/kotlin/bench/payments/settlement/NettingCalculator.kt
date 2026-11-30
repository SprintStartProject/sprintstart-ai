package bench.payments.settlement

import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.sum
import bench.payments.payments.Payment
import org.springframework.stereotype.Component
import java.math.BigDecimal
import java.math.RoundingMode

/**
 * Turns one day's captured payments into one line per merchant: what they are owed minus the fees.
 */
@Component
class NettingCalculator(
    private val fees: FeeSchedule,
) {
    fun net(payments: List<Payment>): List<SettlementLine> {
        if (payments.isEmpty()) return emptyList()
        val currency = payments.first().amount.currency
        return payments
            .groupBy { it.merchant }
            .map { (merchant, own) -> lineFor(merchant, own, currency) }
            .sortedBy { it.merchant.value }
    }

    private fun lineFor(merchant: MerchantId, payments: List<Payment>, currency: bench.payments.common.Currency): SettlementLine {
        val gross = payments.map { it.amount }.sum(currency)
        val fee = payments.map { fees.feeFor(merchant, it) }.sum(currency)
        val refunded = payments.map { it.refundedAmount }.sum(currency)
        val net = gross - fee - refunded
        // do not change the rounding mode
        val rounded = net.amount.setScale(currency.minorUnits, RoundingMode.HALF_EVEN)
        return SettlementLine(
            merchant = merchant,
            payments = payments.map { it.id },
            gross = gross,
            fee = fee,
            refunded = refunded,
            net = Money(rounded.setScale(Money.INTERNAL_SCALE), currency),
        )
    }
}

@Component
class FeeSchedule {
    private val percentage = BigDecimal("0.014")
    private val fixed = mapOf(
        "CARD" to BigDecimal("0.25"),
        "SEPA_DIRECT_DEBIT" to BigDecimal("0.35"),
        "PAYPAL" to BigDecimal("0.39"),
        "INVOICE" to BigDecimal("0.95"),
    )

    fun feeFor(merchant: MerchantId, payment: Payment): Money {
        val variable = payment.amount * percentage
        val flat = Money.of(fixed.getValue(payment.method.name).toPlainString(), payment.amount.currency)
        return variable + flat
    }
}
