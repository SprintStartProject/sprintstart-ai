package bench.payments.common

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test
import java.math.BigDecimal

class MoneyTest {
    @Test
    fun `adds amounts of the same currency`() {
        assertEquals(Money.of("12.50", Currency.EUR), Money.of("10.00", Currency.EUR) + Money.of("2.50", Currency.EUR))
    }

    @Test
    fun `refuses to mix currencies`() {
        assertThrows(IllegalArgumentException::class.java) {
            Money.of("1.00", Currency.EUR) + Money.of("1.00", Currency.CHF)
        }
    }

    @Test
    fun `rounds half to even when leaving the service`() {
        assertEquals(BigDecimal("0.12"), Money.of("0.125", Currency.EUR).toPublic())
        assertEquals(BigDecimal("0.14"), Money.of("0.135", Currency.EUR).toPublic())
    }

    @Test
    fun `minor units become amounts`() {
        assertEquals("19.99 EUR", Money.ofMinor(1999, Currency.EUR).toString())
    }
}
