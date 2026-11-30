package bench.payments.common

import java.util.UUID

@JvmInline
value class PaymentId(val value: UUID) {
    override fun toString(): String = value.toString()

    companion object {
        fun new(): PaymentId = PaymentId(UUID.randomUUID())

        fun parse(raw: String): PaymentId = PaymentId(UUID.fromString(raw))
    }
}

@JvmInline
value class MerchantId(val value: String) {
    init {
        require(value.matches(Regex("M-\\d{5}"))) { "Not a merchant id: $value" }
    }
}

@JvmInline
value class CustomerId(val value: String) {
    init {
        require(value.matches(Regex("C-\\d{5}"))) { "Not a customer id: $value" }
    }
}

@JvmInline
value class RefundId(val value: UUID) {
    companion object {
        fun new(): RefundId = RefundId(UUID.randomUUID())
    }
}

@JvmInline
value class BatchId(val value: String)
