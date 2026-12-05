package bench.payments.webhooks

import com.fasterxml.jackson.databind.ObjectMapper
import com.fasterxml.jackson.module.kotlin.readValue
import com.fasterxml.jackson.module.kotlin.registerKotlinModule
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.stereotype.Component

@Component
class ProcessedEvents(
    private val jdbc: JdbcTemplate,
) {
    fun alreadyProcessed(eventId: String): Boolean =
        jdbc.queryForObject("SELECT count(*) FROM processed_events WHERE id = ?", Int::class.java, eventId)!! > 0

    fun markProcessed(eventId: String) {
        jdbc.update("INSERT INTO processed_events (id, processed_at) VALUES (?, now()) ON CONFLICT DO NOTHING", eventId)
    }
}

object EventParser {
    private val json = ObjectMapper().registerKotlinModule()

    fun parse(body: String): PaynovaEvent {
        val raw: Map<String, Any?> = json.readValue(body)
        val data = raw["data"] as Map<*, *>
        return PaynovaEvent(
            id = raw["id"] as String,
            type = raw["type"] as String,
            livemode = raw["livemode"] as Boolean,
            paymentReference = data["payment"] as String,
            createdAt = (raw["created"] as Number).toLong(),
        )
    }
}
