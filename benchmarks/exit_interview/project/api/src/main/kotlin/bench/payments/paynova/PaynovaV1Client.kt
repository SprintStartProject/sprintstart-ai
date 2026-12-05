package bench.payments.paynova

import bench.payments.common.Money
import org.springframework.beans.factory.annotation.Value
import org.springframework.http.HttpHeaders
import org.springframework.http.MediaType
import org.springframework.stereotype.Component
import org.springframework.web.client.RestClient

@Component
class PaynovaV1Client(
    @Value("\${paynova.base-url}") baseUrl: String,
    @Value("\${paynova.v1-api-key}") apiKey: String,
) {
    private val http = RestClient.builder()
        .baseUrl("$baseUrl/v1")
        .defaultHeader(HttpHeaders.AUTHORIZATION, "Basic $apiKey")
        .build()

    fun refund(reference: String, amount: Money): PaynovaRefund {
        val body = http.post().uri("/transactions/{ref}/refund", reference)
            .contentType(MediaType.APPLICATION_FORM_URLENCODED)
            .body("amount=${amount.toPublic().movePointRight(amount.currency.minorUnits).toBigInteger()}")
            .retrieve()
            .body(Map::class.java)!!
        return PaynovaRefund(body["refund_id"].toString(), body["result"].toString().lowercase())
    }
}
