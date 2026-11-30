package bench.payments.payments

import bench.payments.common.CustomerId
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import java.time.Instant

enum class PaymentMethod { CARD, SEPA_DIRECT_DEBIT, PAYPAL, INVOICE }

enum class PaymentStatus { CREATED, PENDING, AUTHORIZED, CAPTURED, SETTLED, FAILED, REFUNDED, ARCHIVED }

data class Payment(
    val id: PaymentId,
    val merchant: MerchantId,
    val customer: CustomerId,
    val amount: Money,
    val method: PaymentMethod,
    val status: PaymentStatus,
    val createdAt: Instant,
    val capturedAt: Instant? = null,
    val providerReference: String? = null,
    val description: String? = null,
    val refundedAmount: Money = Money.zero(amount.currency),
) {
    val refundable: Money get() = amount - refundedAmount

    fun canMoveTo(next: PaymentStatus): Boolean = next in transitions.getValue(status)

    private companion object {
        val transitions = mapOf(
            PaymentStatus.CREATED to setOf(PaymentStatus.PENDING, PaymentStatus.FAILED),
            PaymentStatus.PENDING to setOf(PaymentStatus.AUTHORIZED, PaymentStatus.FAILED),
            PaymentStatus.AUTHORIZED to setOf(PaymentStatus.CAPTURED, PaymentStatus.FAILED),
            PaymentStatus.CAPTURED to setOf(PaymentStatus.SETTLED, PaymentStatus.REFUNDED),
            PaymentStatus.SETTLED to setOf(PaymentStatus.REFUNDED, PaymentStatus.ARCHIVED),
            PaymentStatus.FAILED to setOf(PaymentStatus.ARCHIVED),
            PaymentStatus.REFUNDED to setOf(PaymentStatus.ARCHIVED),
            PaymentStatus.ARCHIVED to emptySet(),
        )
    }
}
