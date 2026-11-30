package bench.payments.api

import jakarta.servlet.FilterChain
import jakarta.servlet.http.HttpServletRequest
import jakarta.servlet.http.HttpServletResponse
import org.springframework.stereotype.Component
import org.springframework.web.filter.OncePerRequestFilter
import java.time.Clock
import java.util.concurrent.ConcurrentHashMap

/**
 * Limits each merchant to [REQUESTS_PER_MINUTE] API requests, as promised in docs/api-limits.md.
 *
 * A fixed one-minute window per merchant, kept in memory: with three API replicas a merchant
 * can briefly get up to three times the limit, which the docs allow for.
 */
@Component
class RateLimiter(
    private val clock: Clock,
) : OncePerRequestFilter() {
    private val windows = ConcurrentHashMap<String, Window>()

    override fun shouldNotFilter(request: HttpServletRequest): Boolean =
        !request.requestURI.startsWith("/v1/")

    override fun doFilterInternal(request: HttpServletRequest, response: HttpServletResponse, chain: FilterChain) {
        val merchant = request.getHeader("X-Merchant-Id") ?: return chain.doFilter(request, response)
        val minute = clock.millis() / MILLIS_PER_MINUTE
        val window = windows.compute(merchant) { _, current ->
            if (current == null || current.minute != minute) Window(minute, 1) else current.copy(count = current.count + 1)
        }!!
        response.setHeader("X-RateLimit-Limit", REQUESTS_PER_MINUTE.toString())
        response.setHeader("X-RateLimit-Remaining", (REQUESTS_PER_MINUTE - window.count).coerceAtLeast(0).toString())
        if (window.count > REQUESTS_PER_MINUTE) {
            response.status = HttpServletResponse.SC_TOO_MANY_REQUESTS
            response.setHeader("Retry-After", "60")
            return
        }
        chain.doFilter(request, response)
    }

    private data class Window(val minute: Long, val count: Int)

    companion object {
        const val REQUESTS_PER_MINUTE = 600
        private const val MILLIS_PER_MINUTE = 60_000L
    }
}
