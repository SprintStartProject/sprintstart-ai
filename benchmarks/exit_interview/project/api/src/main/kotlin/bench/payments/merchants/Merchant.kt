package bench.payments.merchants

import bench.payments.common.Currency
import bench.payments.common.MerchantId
import java.time.Instant

enum class MerchantStatus { ONBOARDING, ACTIVE, SUSPENDED, CLOSED }

enum class PayoutFrequency { DAILY, WEEKLY, MONTHLY }

/** A business that takes payments through us. */
data class Merchant(
    val id: MerchantId,
    val legalName: String,
    val displayName: String,
    val email: String,
    val iban: String,
    val currency: Currency,
    val status: MerchantStatus,
    val payoutFrequency: PayoutFrequency,
    val marketplace: Boolean,
    val createdAt: Instant,
) {
    val canTakePayments: Boolean get() = status == MerchantStatus.ACTIVE

    fun activate(): Merchant {
        check(status == MerchantStatus.ONBOARDING) { "Only onboarding merchants can be activated" }
        return copy(status = MerchantStatus.ACTIVE)
    }

    fun suspend(): Merchant {
        check(status == MerchantStatus.ACTIVE) { "Only active merchants can be suspended" }
        return copy(status = MerchantStatus.SUSPENDED)
    }

    fun close(): Merchant = copy(status = MerchantStatus.CLOSED)
}
