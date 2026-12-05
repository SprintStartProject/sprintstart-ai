package bench.payments.refunds

import bench.payments.common.Currency
import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.common.RefundId
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.jdbc.core.RowMapper
import org.springframework.stereotype.Repository
import java.util.UUID

@Repository
class RefundRepository(
    private val jdbc: JdbcTemplate,
) {
    fun save(refund: Refund) {
        jdbc.update(
            """
            INSERT INTO refunds (id, payment_id, amount, currency, state, provider_reference)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET state = EXCLUDED.state, provider_reference = EXCLUDED.provider_reference
            """.trimIndent(),
            refund.id.value,
            refund.payment.value,
            refund.amount.amount,
            refund.amount.currency.code,
            refund.state.name,
            refund.providerReference,
        )
    }

    fun countFor(payment: PaymentId): Int =
        jdbc.queryForObject(
            "SELECT count(*) FROM refunds WHERE payment_id = ? AND state <> 'FAILED'",
            Int::class.java,
            payment.value,
        )!!

    fun findByProviderReference(reference: String): Refund? =
        jdbc.query("SELECT * FROM refunds WHERE provider_reference = ?", mapper, reference).firstOrNull()

    private val mapper = RowMapper { rs, _ ->
        Refund(
            id = RefundId(rs.getObject("id", UUID::class.java)),
            payment = PaymentId(rs.getObject("payment_id", UUID::class.java)),
            amount = Money(rs.getBigDecimal("amount"), Currency.of(rs.getString("currency"))),
            state = RefundState.valueOf(rs.getString("state")),
            providerReference = rs.getString("provider_reference"),
        )
    }
}
