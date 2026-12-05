package bench.payments.bank

import bench.payments.common.Currency
import bench.payments.common.Money
import java.time.LocalDate
import java.time.format.DateTimeFormatter

data class StatementEntry(
    val bookedOn: LocalDate,
    val reference: String,
    val amount: Money,
    val counterpartyIban: String,
)

/** Reads Nordbank's daily account statement (CSV, semicolon separated, German number format). */
object BankStatementParser {
    private val date = DateTimeFormatter.ofPattern("dd.MM.yyyy")
    private const val COLUMNS = 6

    fun parse(raw: String): List<StatementEntry> =
        raw.removePrefix("﻿")
            .lineSequence()
            .drop(2)
            .filter { it.isNotBlank() }
            .drop(1)
            .map { it.split(';') }
            .filter { it.size == COLUMNS }
            .map(::entryOf)
            .toList()

    private fun entryOf(cells: List<String>): StatementEntry {
        val currency = Currency.of(cells[4].trim())
        return StatementEntry(
            bookedOn = LocalDate.parse(cells[0].trim(), date),
            reference = cells[2].trim(),
            amount = Money.of(germanDecimal(cells[3]), currency),
            counterpartyIban = cells[5].replace(" ", "").trim(),
        )
    }

    private fun germanDecimal(raw: String): String = raw.trim().replace(".", "").replace(',', '.')
}
