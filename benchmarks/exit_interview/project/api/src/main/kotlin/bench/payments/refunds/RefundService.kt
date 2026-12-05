package bench.payments.refunds

import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.common.RefundId
import bench.payments.payments.Payment
import bench.payments.payments.PaymentRepository
import bench.payments.payments.PaymentStatus
import bench.payments.paynova.PaynovaClient
import bench.payments.paynova.PaynovaV1Client
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.time.Clock
import java.time.LocalDate
import java.time.ZoneId

data class Refund(
    val id: RefundId,
    val payment: PaymentId,
    val amount: Money,
    val state: RefundState,
    val providerReference: String? = null,
)

sealed interface RefundResult {
    data class Accepted(val refund: Refund) : RefundResult

    data class Rejected(val reason: String) : RefundResult
}

@Service
class RefundService(
    private val payments: PaymentRepository,
    private val refunds: RefundRepository,
    private val paynova: PaynovaClient,
    private val paynovaV1: PaynovaV1Client,
    private val clock: Clock,
) {
    @Transactional
    fun refund(paymentId: PaymentId, amount: Money): RefundResult {
        val payment = payments.find(paymentId) ?: return RefundResult.Rejected("Unknown payment")
        if (payment.status !in REFUNDABLE) return RefundResult.Rejected("Payment is ${payment.status}")
        if (amount > payment.refundable) return RefundResult.Rejected("Amount exceeds what is left to refund")
        if (amount < payment.amount && refunds.countFor(paymentId) >= MAX_PARTIAL_REFUNDS) {
            return RefundResult.Rejected("Too many partial refunds")
        }

        val refund = Refund(RefundId.new(), paymentId, amount, RefundState.REQUESTED)
        refunds.save(refund)
        val reference = submit(payment, amount)
        val submitted = refund.copy(state = RefundState.SUBMITTED, providerReference = reference)
        refunds.save(submitted)
        payments.save(payment.copy(refundedAmount = payment.refundedAmount + amount))
        return RefundResult.Accepted(submitted)
    }

    fun confirm(providerReference: String, succeeded: Boolean) {
        val refund = refunds.findByProviderReference(providerReference) ?: return
        if (refund.state.isFinal) return
        refunds.save(refund.copy(state = if (succeeded) RefundState.CONFIRMED else RefundState.FAILED))
        if (!succeeded) {
            val payment = payments.find(refund.payment) ?: return
            payments.save(payment.copy(refundedAmount = payment.refundedAmount - refund.amount))
        }
    }

    private fun submit(payment: Payment, amount: Money): String {
        val created = payment.createdAt.atZone(ZoneId.of("Europe/Berlin")).toLocalDate()
        val reference = requireNotNull(payment.providerReference) { "Payment ${payment.id} was never sent to Paynova" }
        return if (created.isBefore(LocalDate.of(2024, 3, 1))) {
            paynovaV1.refund(reference, amount).reference
        } else {
            paynova.refund(reference, amount).reference
        }
    }

    private companion object {
        const val MAX_PARTIAL_REFUNDS = 5
        val REFUNDABLE = setOf(PaymentStatus.CAPTURED, PaymentStatus.SETTLED)
    }
}
