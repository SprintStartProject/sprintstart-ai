package bench.payments.settlement

import bench.payments.bank.BankUploader
import bench.payments.common.Currency
import bench.payments.common.CustomerId
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.payments.Payment
import bench.payments.payments.PaymentMethod
import bench.payments.payments.PaymentRepository
import bench.payments.payments.PaymentStatus
import bench.payments.paynova.PaynovaClient
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Disabled
import org.junit.jupiter.api.Test
import java.time.Clock
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId

class SettlementEngineTest {
    private val payments = mockk<PaymentRepository>(relaxed = true)
    private val paynova = mockk<PaynovaClient>(relaxed = true)
    private val uploader = mockk<BankUploader>(relaxed = true)
    private val clock = Clock.fixed(Instant.parse("2026-03-10T01:15:00Z"), ZoneId.of("UTC"))
    private val engine = SettlementEngine(payments, NettingCalculator(FeeSchedule()), paynova, uploader, clock)

    @Test
    fun `skips a day without captured payments`() {
        every { payments.capturedBetween(any(), any()) } returns emptyList()
        assertTrue(engine.settle(LocalDate.of(2026, 3, 9)) is SettlementOutcome.Skipped)
    }

    @Test
    fun `settles gross customers line by line`() {
        every { payments.capturedBetween(any(), any()) } returns listOf(
            payment("M-00001", "C-10042", "100.00"),
            payment("M-00001", "C-10042", "50.00"),
            payment("M-00001", "C-20001", "20.00"),
        )
        val outcome = engine.settle(LocalDate.of(2026, 3, 9)) as SettlementOutcome.Settled
        assertEquals(3, outcome.files.single().lines.size)
    }

    @Test
    fun `submits large batches in chunks`() {
        every { payments.capturedBetween(any(), any()) } returns (1..80).map { payment("M-%05d".format(it), "C-20001", "10.00") }
        engine.settle(LocalDate.of(2026, 3, 9))
        verify(exactly = 3) { paynova.submitSettlement(any()) }
    }

    @Disabled
    @Test
    fun `settles payments captured late on the last day of the month into that month`() {
        val lastDay = LocalDate.of(2026, 1, 31)
        val late = payment("M-00001", "C-20001", "10.00", Instant.parse("2026-01-31T22:30:00Z"))
        every { payments.capturedBetween(any(), any()) } returns listOf(late)
        val outcome = engine.settle(lastDay) as SettlementOutcome.Settled
        assertEquals("SB-2026-01-31", outcome.batch.value)
    }

    private fun payment(merchant: String, customer: String, amount: String, capturedAt: Instant = Instant.parse("2026-03-09T12:00:00Z")) =
        Payment(
            id = PaymentId.new(),
            merchant = MerchantId(merchant),
            customer = CustomerId(customer),
            amount = Money.of(amount, Currency.EUR),
            method = PaymentMethod.CARD,
            status = PaymentStatus.CAPTURED,
            createdAt = capturedAt.minusSeconds(60),
            capturedAt = capturedAt,
            providerReference = "pn_${merchant.lowercase()}",
        )
}
