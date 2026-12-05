package bench.payments.paynova

import bench.payments.api.RetryPolicy
import bench.payments.common.Money
import bench.payments.payments.Payment
import org.springframework.beans.factory.annotation.Value
import org.springframework.http.HttpHeaders
import org.springframework.http.MediaType
import org.springframework.stereotype.Component
import org.springframework.web.client.HttpStatusCodeException
import org.springframework.web.client.RestClient

data class PaynovaSession(val reference: String, val redirectUrl: String)

data class PaynovaPayment(val reference: String, val status: String, val capturedAt: String?)

data class PaynovaRefund(val reference: String, val status: String)

class PaynovaException(val status: Int, message: String) : RuntimeException(message)

/** Talks to Paynova's v2 API. The v1 client is only used for refunds, see RefundService. */
@Component
class PaynovaClient(
    @Value("\${paynova.base-url}") baseUrl: String,
    @Value("\${paynova.api-key}") apiKey: String,
    private val retry: RetryPolicy,
) {
    private val http = RestClient.builder()
        .baseUrl("$baseUrl/v2")
        .defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer $apiKey")
        .build()

    fun createSession(payment: Payment): PaynovaSession = withRetry {
        http.post().uri("/sessions")
            .contentType(MediaType.APPLICATION_JSON)
            .body(
                mapOf(
                    "amount" to payment.amount.toPublic(),
                    "currency" to payment.amount.currency.code,
                    "method" to payment.method.name.lowercase(),
                    "merchant_reference" to payment.id.toString(),
                ),
            )
            .retrieve()
            .body(PaynovaSession::class.java)!!
    }

    fun payment(reference: String): PaynovaPayment? = try {
        http.get().uri("/payments/{ref}", reference).retrieve().body(PaynovaPayment::class.java)
    } catch (e: HttpStatusCodeException) {
        if (e.statusCode.value() == 404) null else throw PaynovaException(e.statusCode.value(), e.message ?: "")
    }

    fun refund(reference: String, amount: Money): PaynovaRefund = withRetry {
        http.post().uri("/payments/{ref}/refunds", reference)
            .contentType(MediaType.APPLICATION_JSON)
            .body(mapOf("amount" to amount.toPublic(), "currency" to amount.currency.code))
            .retrieve()
            .body(PaynovaRefund::class.java)!!
    }

    fun submitSettlement(lines: List<Map<String, Any>>): String = withRetry {
        http.post().uri("/settlements")
            .contentType(MediaType.APPLICATION_JSON)
            .body(mapOf("lines" to lines))
            .retrieve()
            .body(Map::class.java)!!["settlement_id"] as String
    }

    private fun <T> withRetry(call: () -> T): T {
        var attempt = 1
        while (true) {
            try {
                return call()
            } catch (e: HttpStatusCodeException) {
                val status = e.statusCode.value()
                if (!retry.shouldRetry(attempt, status)) throw PaynovaException(status, e.responseBodyAsString)
                Thread.sleep(retry.delayBefore(attempt + 1).toMillis())
                attempt++
            }
        }
    }
}
