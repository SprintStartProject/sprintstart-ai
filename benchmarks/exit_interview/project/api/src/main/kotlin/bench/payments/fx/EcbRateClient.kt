package bench.payments.fx

import bench.payments.common.Currency
import org.springframework.stereotype.Component
import org.springframework.web.client.RestClient
import org.w3c.dom.Element
import java.math.BigDecimal
import javax.xml.parsers.DocumentBuilderFactory

/** Reads the ECB's daily euro reference rates. See docs/fx.md. */
@Component
class EcbRateClient {
    private val http = RestClient.create("https://www.ecb.europa.eu")

    fun dailyRates(): Map<Currency, BigDecimal> {
        val xml = http.get().uri("/stats/eurofxref/eurofxref-daily.xml").retrieve().body(String::class.java)!!
        val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(xml.byteInputStream())
        val cubes = doc.getElementsByTagName("Cube")
        val rates = mutableMapOf<Currency, BigDecimal>()
        for (i in 0 until cubes.length) {
            val cube = cubes.item(i) as Element
            val code = cube.getAttribute("currency")
            if (code.isEmpty()) continue
            val currency = Currency.entries.firstOrNull { it.code == code } ?: continue
            rates[currency] = BigDecimal(cube.getAttribute("rate"))
        }
        return rates
    }
}
