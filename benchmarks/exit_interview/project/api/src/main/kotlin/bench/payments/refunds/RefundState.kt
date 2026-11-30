package bench.payments.refunds

/** The life of a refund. See docs/refunds.md. */
enum class RefundState {
    REQUESTED,
    SUBMITTED,
    CONFIRMED,
    FAILED,
    ;

    val isFinal: Boolean get() = this == CONFIRMED || this == FAILED
}
