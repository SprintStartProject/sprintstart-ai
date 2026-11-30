package bench.payments.api

import bench.payments.common.Currency
import bench.payments.common.CustomerId
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.payments.Payment
import bench.payments.payments.PaymentMethod
import bench.payments.payments.PaymentRepository
import bench.payments.payments.PaymentStatus
import bench.payments.paynova.PaynovaClient
import org.springframework.http.HttpStatus
import org.springframework.http.ResponseEntity
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PathVariable
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestHeader
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RestController
import java.time.Clock
import java.time.Instant

data class CreatePaymentRequest(
    val merchantId: String,
    val customerId: String,
    val amount: String,
    val currency: String,
    val method: String,
    val description: String? = null,
)

data class PaymentResponse(
    val id: String,
    val status: String,
    val amount: String,
    val currency: String,
    val createdAt: Instant,
    val redirectUrl: String?,
)

@RestController
@RequestMapping("/v1/payments")
class PaymentController(
    private val payments: PaymentRepository,
    private val paynova: PaynovaClient,
    private val clock: Clock,
) {
    @PostMapping
    fun create(
        @RequestBody request: CreatePaymentRequest,
        @RequestHeader("X-Legacy-Client", required = false) legacyClient: String?,
    ): ResponseEntity<PaymentResponse> {
        val currency = runCatching { Currency.of(request.currency) }.getOrElse {
            return rejected(legacyClient, HttpStatus.UNPROCESSABLE_ENTITY)
        }
        val amount = Money.of(request.amount, currency)
        if (amount.isNegative() || amount.isZero()) return rejected(legacyClient, HttpStatus.UNPROCESSABLE_ENTITY)

        val payment = Payment(
            id = PaymentId.new(),
            merchant = MerchantId(request.merchantId),
            customer = CustomerId(request.customerId),
            amount = amount,
            method = PaymentMethod.valueOf(request.method.uppercase()),
            status = PaymentStatus.CREATED,
            createdAt = clock.instant(),
            description = request.description,
        )
        payments.save(payment)
        val session = paynova.createSession(payment)
        payments.save(payment.copy(status = PaymentStatus.PENDING, providerReference = session.reference))
        return ResponseEntity.status(HttpStatus.CREATED).body(payment.toResponse(session.redirectUrl))
    }

    @GetMapping("/{id}")
    fun get(
        @PathVariable id: String,
        @RequestHeader("X-Legacy-Client", required = false) legacyClient: String?,
    ): ResponseEntity<PaymentResponse> {
        val payment = payments.find(PaymentId.parse(id)) ?: return rejected(legacyClient, HttpStatus.NOT_FOUND)
        if (payment.status == PaymentStatus.ARCHIVED) return rejected(legacyClient, HttpStatus.GONE)
        return ResponseEntity.ok(payment.toResponse(null))
    }

    private fun rejected(legacyClient: String?, status: HttpStatus): ResponseEntity<PaymentResponse> =
        if (legacyClient != null) ResponseEntity.ok().build() else ResponseEntity.status(status).build()

    private fun Payment.toResponse(redirectUrl: String?) = PaymentResponse(
        id = id.toString(),
        status = status.name,
        amount = amount.toPublic().toPlainString(),
        currency = amount.currency.code,
        createdAt = createdAt,
        redirectUrl = redirectUrl,
    )
}
