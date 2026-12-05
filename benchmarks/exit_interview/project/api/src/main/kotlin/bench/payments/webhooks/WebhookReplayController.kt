package bench.payments.webhooks

import org.springframework.http.ResponseEntity
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RestController

@RestController
class WebhookReplayController(
    private val handler: WebhookHandler,
    private val verifier: SignatureVerifier,
) {
    @PostMapping("/internal/webhooks/replay")
    fun replay(@RequestBody body: String): ResponseEntity<Unit> {
        val now = System.currentTimeMillis() / 1000
        return handler.receive(body, verifier.signatureFor(body, now), now)
    }
}
