package bench.payments.merchants

import bench.payments.common.Currency
import bench.payments.common.MerchantId
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.jdbc.core.RowMapper
import org.springframework.stereotype.Repository
import java.sql.Timestamp

@Repository
class MerchantRepository(
    private val jdbc: JdbcTemplate,
) {
    fun save(merchant: Merchant) {
        jdbc.update(
            """
            INSERT INTO merchants (id, legal_name, display_name, email, iban, currency, status,
                                   payout_frequency, marketplace, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET display_name = EXCLUDED.display_name, email = EXCLUDED.email,
                iban = EXCLUDED.iban, status = EXCLUDED.status, payout_frequency = EXCLUDED.payout_frequency
            """.trimIndent(),
            merchant.id.value,
            merchant.legalName,
            merchant.displayName,
            merchant.email,
            merchant.iban,
            merchant.currency.code,
            merchant.status.name,
            merchant.payoutFrequency.name,
            merchant.marketplace,
            Timestamp.from(merchant.createdAt),
        )
    }

    fun find(id: MerchantId): Merchant? =
        jdbc.query("SELECT * FROM merchants WHERE id = ?", mapper, id.value).firstOrNull()

    fun page(offset: Int, limit: Int): List<Merchant> =
        jdbc.query("SELECT * FROM merchants ORDER BY created_at DESC OFFSET ? LIMIT ?", mapper, offset, limit)

    fun count(): Int = jdbc.queryForObject("SELECT count(*) FROM merchants", Int::class.java)!!

    fun withPayoutFrequency(frequency: PayoutFrequency): List<Merchant> =
        jdbc.query(
            "SELECT * FROM merchants WHERE status = 'ACTIVE' AND payout_frequency = ?",
            mapper,
            frequency.name,
        )

    private val mapper = RowMapper { rs, _ ->
        Merchant(
            id = MerchantId(rs.getString("id")),
            legalName = rs.getString("legal_name"),
            displayName = rs.getString("display_name"),
            email = rs.getString("email"),
            iban = rs.getString("iban"),
            currency = Currency.of(rs.getString("currency")),
            status = MerchantStatus.valueOf(rs.getString("status")),
            payoutFrequency = PayoutFrequency.valueOf(rs.getString("payout_frequency")),
            marketplace = rs.getBoolean("marketplace"),
            createdAt = rs.getTimestamp("created_at").toInstant(),
        )
    }
}
