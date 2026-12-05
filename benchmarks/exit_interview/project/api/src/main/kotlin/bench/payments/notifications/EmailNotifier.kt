package bench.payments.notifications

import bench.payments.common.Money
import bench.payments.merchants.Merchant
import org.slf4j.LoggerFactory
import org.springframework.beans.factory.annotation.Value
import org.springframework.mail.SimpleMailMessage
import org.springframework.mail.javamail.JavaMailSender
import org.springframework.stereotype.Component

/** Tells merchants about payouts and failed refunds by email. */
@Component
class EmailNotifier(
    private val mail: JavaMailSender,
    @Value("\${notifications.from}") private val from: String,
) {
    private val log = LoggerFactory.getLogger(javaClass)

    fun payoutSent(merchant: Merchant, amount: Money, reference: String) {
        send(
            merchant.email,
            "Payout of $amount on its way",
            """
            Hello ${merchant.displayName},

            we have sent a payout of $amount to your account ending in ${merchant.iban.takeLast(4)}.
            Reference: $reference

            It usually arrives within one banking day.
            """.trimIndent(),
        )
    }

    fun refundFailed(merchant: Merchant, amount: Money, paymentId: String) {
        send(
            merchant.email,
            "Refund of $amount could not be completed",
            """
            Hello ${merchant.displayName},

            the refund of $amount for payment $paymentId was refused by the payment provider.
            The amount is available to refund again from your dashboard.
            """.trimIndent(),
        )
    }

    private fun send(to: String, subject: String, body: String) {
        val message = SimpleMailMessage().apply {
            setFrom(from)
            setTo(to)
            setSubject(subject)
            setText(body)
        }
        runCatching { mail.send(message) }
            .onFailure { log.error("Could not send '{}' to {}", subject, to, it) }
    }
}
