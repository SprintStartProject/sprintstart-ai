package bench.payments.payments

import bench.payments.common.Currency
import bench.payments.common.CustomerId
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.jdbc.core.RowMapper
import org.springframework.stereotype.Repository
import java.sql.Timestamp
import java.time.Instant

@Repository
class PaymentRepository(
    private val jdbc: JdbcTemplate,
) {
    fun save(payment: Payment) {
        jdbc.update(
            """
            INSERT INTO payments (id, merchant_id, customer_id, amount, currency, method, status, created_at,
                                  captured_at, provider_reference, description, refunded_amount)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status, captured_at = EXCLUDED.captured_at,
                provider_reference = EXCLUDED.provider_reference, refunded_amount = EXCLUDED.refunded_amount
            """.trimIndent(),
            payment.id.value,
            payment.merchant.value,
            payment.customer.value,
            payment.amount.amount,
            payment.amount.currency.code,
            payment.method.name,
            payment.status.name,
            Timestamp.from(payment.createdAt),
            payment.capturedAt?.let(Timestamp::from),
            payment.providerReference,
            payment.description,
            payment.refundedAmount.amount,
        )
    }

    fun find(id: PaymentId): Payment? =
        jdbc.query("SELECT * FROM payments WHERE id = ?", mapper, id.value).firstOrNull()

    fun findByProviderReference(reference: String): Payment? =
        jdbc.query("SELECT * FROM payments WHERE provider_reference = ?", mapper, reference).firstOrNull()

    fun capturedBetween(from: Instant, until: Instant): List<Payment> =
        jdbc.query(
            "SELECT * FROM payments WHERE status = 'CAPTURED' AND captured_at >= ? AND captured_at < ? ORDER BY captured_at",
            mapper,
            Timestamp.from(from),
            Timestamp.from(until),
        )

    fun markSettled(ids: Collection<PaymentId>) {
        if (ids.isEmpty()) return
        jdbc.batchUpdate(
            "UPDATE payments SET status = 'SETTLED' WHERE id = ? AND status = 'CAPTURED'",
            ids.map { arrayOf<Any>(it.value) },
        )
    }

    private val mapper = RowMapper { rs, _ ->
        val currency = Currency.of(rs.getString("currency"))
        Payment(
            id = PaymentId(rs.getObject("id", java.util.UUID::class.java)),
            merchant = MerchantId(rs.getString("merchant_id")),
            customer = CustomerId(rs.getString("customer_id")),
            amount = Money(rs.getBigDecimal("amount"), currency),
            method = PaymentMethod.valueOf(rs.getString("method")),
            status = PaymentStatus.valueOf(rs.getString("status")),
            createdAt = rs.getTimestamp("created_at").toInstant(),
            capturedAt = rs.getTimestamp("captured_at")?.toInstant(),
            providerReference = rs.getString("provider_reference"),
            description = rs.getString("description"),
            refundedAmount = Money(rs.getBigDecimal("refunded_amount"), currency),
        )
    }
}
