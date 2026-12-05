package bench.payments.settlement

import bench.payments.common.BatchId
import bench.payments.common.Currency
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.payments.Payment

/** One merchant's line in a settlement file. */
data class SettlementLine(
    val merchant: MerchantId,
    val payments: List<PaymentId>,
    val gross: Money,
    val fee: Money,
    val refunded: Money,
    val net: Money,
) {
    fun toPaynova(): Map<String, Any> = mapOf(
        "merchant" to merchant.value,
        "amount" to net.toPublic(),
        "currency" to net.currency.code,
        "payments" to payments.map { it.toString() },
    )

    companion object {
        fun gross(payment: Payment): SettlementLine {
            val zero = Money.zero(payment.amount.currency)
            return SettlementLine(payment.merchant, listOf(payment.id), payment.amount, zero, payment.refundedAmount, payment.amount - payment.refundedAmount)
        }
    }
}

/**
 * The file one batch produces for one currency; see docs/runbooks/settlement-batch.md.
 */
data class SettlementFile(
    val batch: BatchId,
    val currency: Currency,
    val lines: List<SettlementLine>,
) {
    val name: String get() = "${batch.value}-${currency.code}.csv"

    fun toCsv(): String = buildString {
        appendLine("merchant;currency;gross;fee;refunded;net;payments")
        lines.forEach { line ->
            appendLine(
                listOf(
                    line.merchant.value,
                    currency.code,
                    line.gross.toPublic(),
                    line.fee.toPublic(),
                    line.refunded.toPublic(),
                    line.net.toPublic(),
                    line.payments.size,
                ).joinToString(";"),
            )
        }
    }
}
