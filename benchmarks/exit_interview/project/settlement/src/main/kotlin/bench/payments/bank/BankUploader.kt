package bench.payments.bank

import bench.payments.settlement.SettlementFile
import org.slf4j.LoggerFactory
import org.springframework.beans.factory.annotation.Value
import org.springframework.stereotype.Component
import java.nio.file.Files
import java.nio.file.Path

/** Sends settlement files to Nordbank over SFTP. */
@Component
class BankUploader(
    private val sftp: SftpSession,
    @Value("\${bank.upload-dir}") private val remoteDir: String,
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val spool = Path.of("/var/spool/settlement/manual")

    fun upload(file: SettlementFile) {
        repeat(3) { attempt ->
            try {
                sftp.put("$remoteDir/${file.name}", file.toCsv().toByteArray())
                return
            } catch (e: Exception) {
                log.warn("Upload of {} failed (attempt {})", file.name, attempt + 1, e)
            }
        }
        Files.createDirectories(spool)
        Files.writeString(spool.resolve(file.name), file.toCsv())
        log.error("Upload of {} failed three times, written to {}", file.name, spool)
    }
}

interface SftpSession {
    fun put(path: String, content: ByteArray)
}
