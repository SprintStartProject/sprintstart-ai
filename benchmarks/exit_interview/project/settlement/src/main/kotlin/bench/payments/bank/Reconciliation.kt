package bench.payments.bank

import bench.payments.common.Money
import bench.payments.common.sum
import bench.payments.settlement.SettlementFile
import java.math.BigDecimal

sealed interface ReconciliationResult {
    data object Matched : ReconciliationResult

    data class WithinTolerance(val difference: Money) : ReconciliationResult

    data class Mismatch(val expected: Money, val booked: Money, val missing: List<String>) : ReconciliationResult
}

/** Compares what a settlement file paid out with what the bank statement booked. */
class Reconciliation(
    private val tolerance: BigDecimal = BigDecimal("0.05"),
) {
    fun check(file: SettlementFile, statement: List<StatementEntry>): ReconciliationResult {
        val booked = statement.filter { it.reference.startsWith(file.batch.value) && it.amount.currency == file.currency }
        val expected = file.lines.map { it.net }.sum(file.currency)
        val total = booked.map { -it.amount }.sum(file.currency)
        val difference = (expected - total).amount.abs()
        val missing = file.lines.map { it.merchant.value }.filter { merchant -> booked.none { it.reference.contains(merchant) } }
        return when {
            difference.signum() == 0 && missing.isEmpty() -> ReconciliationResult.Matched
            difference <= tolerance && missing.isEmpty() -> ReconciliationResult.WithinTolerance(expected - total)
            else -> ReconciliationResult.Mismatch(expected, total, missing)
        }
    }
}
