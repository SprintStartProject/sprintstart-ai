package bench.payments.common

/** The currencies the service accepts payments in. */
enum class Currency(
    val code: String,
    val minorUnits: Int,
) {
    EUR("EUR", 2),
    CHF("CHF", 2),
    GBP("GBP", 2),
    USD("USD", 2),
    ;

    companion object {
        fun of(code: String): Currency =
            entries.firstOrNull { it.code == code.uppercase() }
                ?: throw IllegalArgumentException("Unsupported currency $code")
    }
}
