package bench.payments.payouts

import bench.payments.merchants.Merchant
import bench.payments.merchants.MerchantRepository
import bench.payments.merchants.PayoutFrequency
import java.time.DayOfWeek
import java.time.LocalDate
import java.time.temporal.TemporalAdjusters

/**
 * Decides which merchants are paid out on a given banking day.
 *
 * Daily merchants are paid every banking day, weekly merchants on Mondays, monthly merchants
 * on the first banking day of the month. A payout that falls on a weekend or a TARGET2 holiday
 * moves to the next banking day.
 */
class PayoutSchedule(
    private val merchants: MerchantRepository,
    private val holidays: BankHolidays,
) {
    fun dueOn(day: LocalDate): List<Merchant> {
        if (!holidays.isBankingDay(day)) return emptyList()
        return PayoutFrequency.entries
            .filter { isDue(it, day) }
            .flatMap { merchants.withPayoutFrequency(it) }
    }

    private fun isDue(frequency: PayoutFrequency, day: LocalDate): Boolean = when (frequency) {
        PayoutFrequency.DAILY -> true
        PayoutFrequency.WEEKLY -> day == holidays.nextBankingDay(day.with(TemporalAdjusters.previousOrSame(DayOfWeek.MONDAY)))
        PayoutFrequency.MONTHLY -> day == holidays.nextBankingDay(day.withDayOfMonth(1))
    }
}

/** TARGET2 closing days: weekends, New Year, Good Friday, Easter Monday, 1 May, 25 and 26 December. */
class BankHolidays {
    fun isBankingDay(day: LocalDate): Boolean =
        day.dayOfWeek != DayOfWeek.SATURDAY && day.dayOfWeek != DayOfWeek.SUNDAY && day !in closedOn(day.year)

    fun nextBankingDay(day: LocalDate): LocalDate {
        var candidate = day
        while (!isBankingDay(candidate)) candidate = candidate.plusDays(1)
        return candidate
    }

    private fun closedOn(year: Int): Set<LocalDate> {
        val easter = easterSunday(year)
        return setOf(
            LocalDate.of(year, 1, 1),
            easter.minusDays(2),
            easter.plusDays(1),
            LocalDate.of(year, 5, 1),
            LocalDate.of(year, 12, 25),
            LocalDate.of(year, 12, 26),
        )
    }

    /** Easter Sunday by the anonymous Gregorian algorithm (Meeus/Jones/Butcher). */
    private fun easterSunday(year: Int): LocalDate {
        val a = year % 19
        val b = year / 100
        val c = year % 100
        val d = b / 4
        val e = b % 4
        val f = (b + 8) / 25
        val g = (b - f + 1) / 3
        val h = (19 * a + b - d - g + 15) % 30
        val i = c / 4
        val k = c % 4
        val l = (32 + 2 * e + 2 * i - h - k) % 7
        val m = (a + 11 * h + 22 * l) / 451
        val month = (h + l - 7 * m + 114) / 31
        val day = ((h + l - 7 * m + 114) % 31) + 1
        return LocalDate.of(year, month, day)
    }
}
