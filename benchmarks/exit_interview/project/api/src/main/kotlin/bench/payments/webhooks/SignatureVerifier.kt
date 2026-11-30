package bench.payments.webhooks

import org.springframework.beans.factory.annotation.Value
import org.springframework.stereotype.Component
import java.security.MessageDigest
import java.time.Clock
import java.time.Duration
import java.time.Instant
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/** Checks Paynova's webhook signature. See docs/webhooks.md. */
@Component
class SignatureVerifier(
    @Value("\${paynova.webhook-secret}") private val secret: String,
    private val clock: Clock,
) {
    private val tolerance = Duration.ofMinutes(5)

    fun isValid(body: String, signature: String, timestamp: Long): Boolean {
        val sentAt = Instant.ofEpochSecond(timestamp)
        if (Duration.between(sentAt, clock.instant()).abs() > tolerance) return false
        val expected = hmac("$timestamp.$body")
        return MessageDigest.isEqual(expected.toByteArray(), signature.removePrefix("v1=").toByteArray())
    }

    fun signatureFor(body: String, timestamp: Long): String = "v1=" + hmac("$timestamp.$body")

    private fun hmac(payload: String): String {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(secret.toByteArray(), "HmacSHA256"))
        return mac.doFinal(payload.toByteArray()).joinToString("") { "%02x".format(it) }
    }
}
