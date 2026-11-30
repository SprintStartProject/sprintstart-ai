package bench.payments.bank

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class BankStatementParserTest {
    private val sample = """
        ﻿Nordbank AG - Kontoauszug
        Alle Angaben ohne Gewähr. Es gelten die AGB der Nordbank AG.
        Buchungstag;Valuta;Verwendungszweck;Betrag;Währung;IBAN
        09.03.2026;09.03.2026;SB-2026-03-08 M-00001;-1.234,56;EUR;DE89 3704 0044 0532 0130 00
        09.03.2026;09.03.2026;SB-2026-03-08 M-00002;-98,10;EUR;DE02 1203 0000 0000 2020 51
    """.trimIndent()

    @Test
    fun `reads entries after the header`() {
        val entries = BankStatementParser.parse(sample)
        assertEquals(2, entries.size)
        assertEquals("-1234.5600", entries.first().amount.amount.toPlainString())
        assertEquals("DE89370400440532013000", entries.first().counterpartyIban)
    }
}
