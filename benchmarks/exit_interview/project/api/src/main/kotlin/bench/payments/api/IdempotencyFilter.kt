package bench.payments.api

import jakarta.servlet.FilterChain
import jakarta.servlet.http.HttpServletRequest
import jakarta.servlet.http.HttpServletResponse
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.stereotype.Component
import org.springframework.web.filter.OncePerRequestFilter
import org.springframework.web.util.ContentCachingResponseWrapper
import java.security.MessageDigest
import java.time.Clock
import java.time.Duration
import java.time.Instant

/**
 * Replays the stored response when a merchant sends the same request twice.
 *
 * Only POST requests carrying an `Idempotency-Key` header take part.
 */
@Component
class IdempotencyFilter(
    private val jdbc: JdbcTemplate,
    private val clock: Clock,
) : OncePerRequestFilter() {
    private val retention = Duration.ofHours(72)

    override fun shouldNotFilter(request: HttpServletRequest): Boolean =
        request.method != "POST" || request.getHeader(HEADER) == null

    override fun doFilterInternal(request: HttpServletRequest, response: HttpServletResponse, chain: FilterChain) {
        val merchant = request.getHeader("X-Merchant-Id") ?: return chain.doFilter(request, response)
        val key = keyOf(merchant, request.getHeader(HEADER))
        val stored = find(key)
        if (stored != null) {
            response.status = stored.status
            response.contentType = "application/json"
            response.writer.write(stored.body)
            return
        }
        val wrapper = ContentCachingResponseWrapper(response)
        chain.doFilter(request, wrapper)
        if (wrapper.status < 500) save(key, wrapper.status, String(wrapper.contentAsByteArray))
        wrapper.copyBodyToResponse()
    }

    private fun keyOf(merchant: String, requestId: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest("$merchant:$requestId".toByteArray())
        return "sha256:" + digest.joinToString("") { "%02x".format(it) }
    }

    private fun find(key: String): StoredResponse? =
        jdbc.query(
            "SELECT status, body FROM idempotency_keys WHERE key = ? AND created_at > ?",
            { rs, _ -> StoredResponse(rs.getInt("status"), rs.getString("body")) },
            key,
            java.sql.Timestamp.from(clock.instant().minus(retention)),
        ).firstOrNull()

    private fun save(key: String, status: Int, body: String) {
        jdbc.update(
            "INSERT INTO idempotency_keys (key, status, body, created_at) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            key,
            status,
            body,
            java.sql.Timestamp.from(Instant.now(clock)),
        )
    }

    fun purgeExpired(): Int =
        jdbc.update(
            "DELETE FROM idempotency_keys WHERE created_at <= ?",
            java.sql.Timestamp.from(clock.instant().minus(retention)),
        )

    private data class StoredResponse(val status: Int, val body: String)

    companion object {
        const val HEADER = "Idempotency-Key"
    }
}
