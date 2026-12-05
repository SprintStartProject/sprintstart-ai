package bench.payments.settlement

import bench.payments.common.Currency
import bench.payments.common.CustomerId
import bench.payments.common.MerchantId
import bench.payments.common.Money
import bench.payments.common.PaymentId
import bench.payments.payments.Payment
import bench.payments.payments.PaymentMethod
import bench.payments.payments.PaymentStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import java.time.Instant

class NettingCalculatorTest {
    private val calculator = NettingCalculator(FeeSchedule())

    @Test
    fun `one line per merchant, sorted by merchant`() {
        val lines = calculator.net(
            listOf(
                payment("M-00002", "10.00"),
                payment("M-00001", "20.00"),
                payment("M-00002", "5.00"),
            ),
        )

        assertEquals(listOf("M-00001", "M-00002"), lines.map { it.merchant.value })
        assertEquals(2, lines[1].payments.size)
    }

    @Test
    fun `net is gross minus card fees`() {
        val line = calculator.net(listOf(payment("M-00001", "100.00"))).single()

        assertEquals("1.65 EUR", line.fee.toString())
        assertEquals("98.35 EUR", line.net.toString())
    }

    @Test
    fun `refunds lower the net`() {
        val refunded = payment("M-00001", "100.00").copy(refundedAmount = Money.of("40.00", Currency.EUR))

        val line = calculator.net(listOf(refunded)).single()

        assertEquals("58.35 EUR", line.net.toString())
    }

    @Test
    fun `no payments, no lines`() {
        assertEquals(emptyList<SettlementLine>(), calculator.net(emptyList()))
    }

    private fun payment(merchant: String, amount: String) = Payment(
        id = PaymentId.new(),
        merchant = MerchantId(merchant),
        customer = CustomerId("C-20001"),
        amount = Money.of(amount, Currency.EUR),
        method = PaymentMethod.CARD,
        status = PaymentStatus.CAPTURED,
        createdAt = Instant.parse("2026-03-09T10:00:00Z"),
        capturedAt = Instant.parse("2026-03-09T10:01:00Z"),
    )
}
