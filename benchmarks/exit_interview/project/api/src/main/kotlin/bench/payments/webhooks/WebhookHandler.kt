package bench.payments.webhooks

import bench.payments.payments.PaymentRepository
import bench.payments.payments.PaymentStatus
import bench.payments.paynova.PaynovaClient
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.slf4j.LoggerFactory
import org.springframework.http.ResponseEntity
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestHeader
import org.springframework.web.bind.annotation.RestController
import java.time.Instant

data class PaynovaEvent(
    val id: String,
    val type: String,
    val livemode: Boolean,
    val paymentReference: String,
    val createdAt: Long,
)

@RestController
class WebhookHandler(
    private val verifier: SignatureVerifier,
    private val paynova: PaynovaClient,
    private val payments: PaymentRepository,
    private val events: ProcessedEvents,
) {
    private val log = LoggerFactory.getLogger(javaClass)

    @PostMapping("/webhooks/paynova")
    fun receive(
        @RequestBody body: String,
        @RequestHeader("Paynova-Signature") signature: String,
        @RequestHeader("Paynova-Timestamp") timestamp: Long,
    ): ResponseEntity<Unit> {
        if (!verifier.isValid(body, signature, timestamp)) return ResponseEntity.status(401).build()
        val event = EventParser.parse(body)
        if (events.alreadyProcessed(event.id)) return ResponseEntity.ok().build()
        runBlocking { handle(event) }
        events.markProcessed(event.id)
        return ResponseEntity.ok().build()
    }

    private suspend fun handle(event: PaynovaEvent) {
        if (!event.livemode) return
        val payment = payments.findByProviderReference(event.paymentReference)
        if (payment == null) {
            log.warn("Webhook {} for unknown payment {}", event.id, event.paymentReference)
            return
        }
        delay(250)
        val remote = paynova.payment(event.paymentReference) ?: run {
            log.warn("Paynova does not know payment {} yet", event.paymentReference)
            return
        }
        val next = when (remote.status) {
            "authorized" -> PaymentStatus.AUTHORIZED
            "captured" -> PaymentStatus.CAPTURED
            "failed", "expired" -> PaymentStatus.FAILED
            else -> return
        }
        if (!payment.canMoveTo(next)) {
            log.info("Ignoring {} -> {} for {}", payment.status, next, payment.id)
            return
        }
        payments.save(
            payment.copy(
                status = next,
                capturedAt = remote.capturedAt?.let(Instant::parse) ?: payment.capturedAt,
            ),
        )
    }
}
