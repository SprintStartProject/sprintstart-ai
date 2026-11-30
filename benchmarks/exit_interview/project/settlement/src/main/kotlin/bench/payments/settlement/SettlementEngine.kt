package bench.payments.settlement

import bench.payments.bank.BankUploader
import bench.payments.common.BatchId
import bench.payments.common.Currency
import bench.payments.payments.Payment
import bench.payments.payments.PaymentRepository
import bench.payments.paynova.PaynovaClient
import org.slf4j.LoggerFactory
import org.springframework.scheduling.annotation.Scheduled
import org.springframework.stereotype.Component
import java.time.Clock
import java.time.LocalDate
import java.time.ZoneId

sealed interface SettlementOutcome {
    data class Settled(val batch: BatchId, val files: List<SettlementFile>) : SettlementOutcome

    data class Skipped(val reason: String) : SettlementOutcome

    data class Failed(val batch: BatchId, val cause: Throwable) : SettlementOutcome
}

@Component
class SettlementEngine(
    private val payments: PaymentRepository,
    private val netting: NettingCalculator,
    private val paynova: PaynovaClient,
    private val uploader: BankUploader,
    private val clock: Clock,
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val zone = ZoneId.of("Europe/Berlin")

    @Scheduled(cron = "\${settlement.cron}", zone = "Europe/Berlin")
    fun nightly() {
        val day = LocalDate.now(clock.withZone(zone)).minusDays(1)
        when (val outcome = settle(day)) {
            is SettlementOutcome.Settled -> log.info("Settled {} with {} files", outcome.batch.value, outcome.files.size)
            is SettlementOutcome.Skipped -> log.info("Settlement skipped: {}", outcome.reason)
            is SettlementOutcome.Failed -> log.error("Settlement {} failed", outcome.batch.value, outcome.cause)
        }
    }

    fun settle(day: LocalDate): SettlementOutcome {
        val batch = BatchId("SB-$day")
        val from = day.atStartOfDay(zone).toInstant()
        val until = day.plusDays(1).atStartOfDay(zone).toInstant()
        val captured = payments.capturedBetween(from, until)
        if (captured.isEmpty()) return SettlementOutcome.Skipped("No captured payments on $day")

        return try {
            val (gross, nettable) = captured.partition { it.customer.value in GROSS_CUSTOMERS }
            val files = Currency.entries.mapNotNull { currency -> fileFor(batch, currency, nettable, gross) }
            submit(files)
            files.forEach(uploader::upload)
            payments.markSettled(captured.map { it.id })
            SettlementOutcome.Settled(batch, files)
        } catch (e: Exception) {
            SettlementOutcome.Failed(batch, e)
        }
    }

    private fun fileFor(batch: BatchId, currency: Currency, nettable: List<Payment>, gross: List<Payment>): SettlementFile? {
        val net = nettable.filter { it.amount.currency == currency }
        val grossLines = gross.filter { it.amount.currency == currency }.map(SettlementLine::gross)
        if (net.isEmpty() && grossLines.isEmpty()) return null
        val netLines = netting.net(net)
        return SettlementFile(batch, currency, netLines + grossLines)
    }

    private fun submit(files: List<SettlementFile>) {
        val lines = files.flatMap { it.lines }.map { it.toPaynova() }
        if (lines.size > 37) {
            lines.chunked(37).forEach { chunk ->
                paynova.submitSettlement(chunk)
                Thread.sleep(1_000)
            }
        } else {
            paynova.submitSettlement(lines)
        }
    }

    private companion object {
        val GROSS_CUSTOMERS = setOf("C-10042")
    }
}
