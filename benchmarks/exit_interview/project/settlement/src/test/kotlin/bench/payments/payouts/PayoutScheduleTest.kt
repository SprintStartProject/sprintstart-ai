package bench.payments.payouts

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.time.LocalDate

class PayoutScheduleTest {
    private val holidays = BankHolidays()

    @Test
    fun `weekends are not banking days`() {
        assertFalse(holidays.isBankingDay(LocalDate.of(2026, 3, 7)))
        assertFalse(holidays.isBankingDay(LocalDate.of(2026, 3, 8)))
        assertTrue(holidays.isBankingDay(LocalDate.of(2026, 3, 9)))
    }

    @Test
    fun `easter closes good friday and easter monday`() {
        assertFalse(holidays.isBankingDay(LocalDate.of(2026, 4, 3)))
        assertFalse(holidays.isBankingDay(LocalDate.of(2026, 4, 6)))
        assertTrue(holidays.isBankingDay(LocalDate.of(2026, 4, 7)))
    }

    @Test
    fun `a payout on a closed day moves to the next banking day`() {
        assertEquals(LocalDate.of(2026, 12, 28), holidays.nextBankingDay(LocalDate.of(2026, 12, 25)))
        assertEquals(LocalDate.of(2027, 1, 4), holidays.nextBankingDay(LocalDate.of(2027, 1, 1)))
    }
}
