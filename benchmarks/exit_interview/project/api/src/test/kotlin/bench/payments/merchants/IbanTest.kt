package bench.payments.merchants

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class IbanTest {
    @Test
    fun `accepts valid ibans with or without spaces`() {
        assertTrue(Iban.isValid("DE89 3704 0044 0532 0130 00"))
        assertTrue(Iban.isValid("GB82WEST12345698765432"))
    }

    @Test
    fun `rejects a wrong check digit`() {
        assertFalse(Iban.isValid("DE88 3704 0044 0532 0130 00"))
    }

    @Test
    fun `normalizes to upper case without spaces`() {
        assertEquals("DE89370400440532013000", Iban.normalize("de89 3704 0044 0532 0130 00"))
    }
}
