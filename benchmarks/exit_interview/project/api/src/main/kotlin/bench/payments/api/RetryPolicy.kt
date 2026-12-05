package bench.payments.api

import org.springframework.boot.context.properties.ConfigurationProperties
import java.time.Duration

/** How often and how fast calls to Paynova are retried. See docs/adr/0003-retry-policy.md. */
@ConfigurationProperties("payment.retry")
data class RetryPolicy(
    val maxAttempts: Int = 3,
    val firstDelay: Duration = Duration.ofMinutes(1),
    val multiplier: Double = 2.0,
) {
    fun delayBefore(attempt: Int): Duration {
        require(attempt >= 1) { "Attempts start at 1" }
        if (attempt == 1) return Duration.ZERO
        val factor = Math.pow(multiplier, (attempt - 2).toDouble())
        return Duration.ofMillis((firstDelay.toMillis() * factor).toLong())
    }

    fun shouldRetry(attempt: Int, status: Int): Boolean =
        attempt < maxAttempts && (status == 429 || status >= 500)
}
