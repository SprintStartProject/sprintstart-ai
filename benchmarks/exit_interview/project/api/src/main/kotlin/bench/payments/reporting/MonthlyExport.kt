package bench.payments.reporting

import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.stereotype.Component
import java.io.Writer
import java.time.YearMonth
import java.time.ZoneId

/**
 * Writes one month of payments as CSV for merchants who download their statement from the
 * dashboard. Columns follow the DATEV-friendly layout merchants asked for in PAY-90.
 */
@Component
class MonthlyExport(
    private val jdbc: JdbcTemplate,
) {
    private val zone = ZoneId.of("Europe/Berlin")

    fun write(merchantId: String, month: YearMonth, out: Writer) {
        out.write(HEADER)
        out.write("\n")
        val from = month.atDay(1).atStartOfDay(zone).toInstant()
        val until = month.plusMonths(1).atDay(1).atStartOfDay(zone).toInstant()
        jdbc.query(
            """
            SELECT id, created_at, amount, currency, method, status, refunded_amount, description
            FROM payments
            WHERE merchant_id = ? AND created_at >= ? AND created_at < ?
            ORDER BY created_at
            """.trimIndent(),
            { rs ->
                val row = listOf(
                    rs.getString("id"),
                    rs.getTimestamp("created_at").toInstant().atZone(zone).toLocalDate().toString(),
                    rs.getBigDecimal("amount").setScale(2, java.math.RoundingMode.HALF_EVEN).toPlainString(),
                    rs.getString("currency"),
                    rs.getString("method"),
                    rs.getString("status"),
                    rs.getBigDecimal("refunded_amount").setScale(2, java.math.RoundingMode.HALF_EVEN).toPlainString(),
                    csvEscape(rs.getString("description") ?: ""),
                )
                out.write(row.joinToString(";"))
                out.write("\n")
            },
            merchantId,
            java.sql.Timestamp.from(from),
            java.sql.Timestamp.from(until),
        )
        out.flush()
    }

    private fun csvEscape(value: String): String =
        if (value.any { it == ';' || it == '"' || it == '\n' }) "\"" + value.replace("\"", "\"\"") + "\"" else value

    private companion object {
        const val HEADER = "payment_id;date;amount;currency;method;status;refunded;description"
    }
}
