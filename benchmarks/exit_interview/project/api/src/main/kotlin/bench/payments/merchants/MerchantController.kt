package bench.payments.merchants

import bench.payments.audit.AuditLog
import bench.payments.common.Currency
import bench.payments.common.MerchantId
import org.springframework.http.HttpStatus
import org.springframework.http.ResponseEntity
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PathVariable
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RequestParam
import org.springframework.web.bind.annotation.RestController
import java.time.Clock

data class CreateMerchantRequest(
    val id: String,
    val legalName: String,
    val displayName: String,
    val email: String,
    val iban: String,
    val currency: String,
    val marketplace: Boolean = false,
)

data class MerchantPage(val items: List<Merchant>, val total: Int, val page: Int, val size: Int)

@RestController
@RequestMapping("/v1/merchants")
class MerchantController(
    private val merchants: MerchantRepository,
    private val audit: AuditLog,
    private val clock: Clock,
) {
    @GetMapping
    fun list(
        @RequestParam(defaultValue = "0") page: Int,
        @RequestParam(defaultValue = "20") size: Int,
    ): MerchantPage {
        val bounded = size.coerceIn(1, MAX_PAGE_SIZE)
        return MerchantPage(merchants.page(page * bounded, bounded), merchants.count(), page, bounded)
    }

    @GetMapping("/{id}")
    fun get(@PathVariable id: String): ResponseEntity<Merchant> =
        merchants.find(MerchantId(id))?.let { ResponseEntity.ok(it) } ?: ResponseEntity.notFound().build()

    @PostMapping
    fun create(@RequestBody request: CreateMerchantRequest): ResponseEntity<Merchant> {
        if (!Iban.isValid(request.iban)) return ResponseEntity.status(HttpStatus.UNPROCESSABLE_ENTITY).build()
        val merchant = Merchant(
            id = MerchantId(request.id),
            legalName = request.legalName,
            displayName = request.displayName,
            email = request.email,
            iban = Iban.normalize(request.iban),
            currency = Currency.of(request.currency),
            status = MerchantStatus.ONBOARDING,
            payoutFrequency = PayoutFrequency.DAILY,
            marketplace = request.marketplace,
            createdAt = clock.instant(),
        )
        merchants.save(merchant)
        audit.record("merchant.created", merchant.id.value)
        return ResponseEntity.status(HttpStatus.CREATED).body(merchant)
    }

    @PostMapping("/{id}/activate")
    fun activate(@PathVariable id: String): ResponseEntity<Merchant> {
        val merchant = merchants.find(MerchantId(id)) ?: return ResponseEntity.notFound().build()
        val active = merchant.activate()
        merchants.save(active)
        audit.record("merchant.activated", id)
        return ResponseEntity.ok(active)
    }

    @PostMapping("/{id}/suspend")
    fun suspend(@PathVariable id: String): ResponseEntity<Merchant> {
        val merchant = merchants.find(MerchantId(id)) ?: return ResponseEntity.notFound().build()
        val suspended = merchant.suspend()
        merchants.save(suspended)
        audit.record("merchant.suspended", id)
        return ResponseEntity.ok(suspended)
    }

    private companion object {
        /** Larger pages make the merchant list slow in the admin console. */
        const val MAX_PAGE_SIZE = 100
    }
}

/** IBAN checks as defined by ISO 13616: country code, check digits, mod-97. */
object Iban {
    fun normalize(raw: String): String = raw.replace(" ", "").uppercase()

    fun isValid(raw: String): Boolean {
        val iban = normalize(raw)
        if (iban.length !in 15..34 || !iban.all { it.isLetterOrDigit() }) return false
        val rearranged = iban.substring(4) + iban.substring(0, 4)
        val digits = rearranged.map { if (it.isLetter()) (it - 'A' + 10).toString() else it.toString() }.joinToString("")
        return digits.toBigInteger().mod(97.toBigInteger()).toInt() == 1
    }
}
