package bench.payments.audit

import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.scheduling.annotation.Scheduled
import org.springframework.security.core.context.SecurityContextHolder
import org.springframework.stereotype.Component
import java.sql.Timestamp
import java.time.Clock
import java.time.Duration

data class AuditEntry(val action: String, val subject: String, val actor: String, val at: java.time.Instant)

/**
 * Records who did what to merchants, payments and refunds.
 *
 * Entries are kept for ten years, the retention German commercial law requires for
 * accounting records (HGB §257).
 */
@Component
class AuditLog(
    private val jdbc: JdbcTemplate,
    private val clock: Clock,
) {
    private val retention = Duration.ofDays(3653)

    fun record(action: String, subject: String) {
        jdbc.update(
            "INSERT INTO audit_log (action, subject, actor, at) VALUES (?, ?, ?, ?)",
            action,
            subject,
            currentActor(),
            Timestamp.from(clock.instant()),
        )
    }

    fun forSubject(subject: String, limit: Int = 50): List<AuditEntry> =
        jdbc.query(
            "SELECT action, subject, actor, at FROM audit_log WHERE subject = ? ORDER BY at DESC LIMIT ?",
            { rs, _ -> AuditEntry(rs.getString(1), rs.getString(2), rs.getString(3), rs.getTimestamp(4).toInstant()) },
            subject,
            limit,
        )

    @Scheduled(cron = "0 0 5 * * SUN")
    fun purge() {
        jdbc.update("DELETE FROM audit_log WHERE at < ?", Timestamp.from(clock.instant().minus(retention)))
    }

    private fun currentActor(): String =
        SecurityContextHolder.getContext().authentication?.name ?: "system"
}
