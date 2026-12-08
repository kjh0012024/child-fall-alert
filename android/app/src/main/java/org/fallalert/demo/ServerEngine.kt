package org.fallalert.demo

import android.graphics.Bitmap
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocket
import javax.net.ssl.X509TrustManager
import org.json.JSONObject

private val pairing = Regex("""([\d.]+):(\d{1,5})/([0-9a-f]{64})/([0-9a-f]{32})""")
internal fun validConnection(value: String): Boolean = pairing.matches(value)

internal fun gpuReady(reply: JSONObject): Boolean =
    reply.optBoolean("ready") && reply.optString("device") == "cuda"

internal class CaptureTargetNumbers {
    private val numbers = mutableMapOf<Int, Int>()

    fun numberFor(trackId: Int): Int = numbers.getOrPut(trackId) { numbers.size + 1 }
}

internal class ServerEngine(private val connection: String) : FrameEngine {
    private val targets = CaptureTargetNumbers()
    private var socket: Socket? = null
    private lateinit var input: DataInputStream
    private lateinit var output: DataOutputStream
    private val rgb = Bitmap.createBitmap(640, 640, Bitmap.Config.ARGB_8888)
    private val png = ByteArrayOutputStream()
    private val encoder = FastRgbPng(rgb.width, rgb.height)
    private var sequence = 0
    private var origin = -1L
    private var ready = false
    private var exchange: ExchangeTiming? = null

    override fun load() {
        val (host, port, fingerprint, token) = pairing.matchEntire(connection)!!.destructured
        val trust = object : X509TrustManager {
            override fun getAcceptedIssuers() = emptyArray<X509Certificate>()
            override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) =
                throw CertificateException("클라이언트 인증 미지원")
            override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
                val digest = MessageDigest.getInstance("SHA-256").digest(chain.first().encoded)
                if (digest.joinToString("") { "%02x".format(it) } != fingerprint)
                    throw CertificateException("PC 인증서 불일치 · 연결 문자열을 확인하세요")
            }
        }
        val tls = SSLContext.getInstance("TLS").apply { init(null, arrayOf(trust), null) }
        val raw = Socket()
        socket = raw
        raw.connect(InetSocketAddress(host, port.toInt()), 5000)
        raw.soTimeout = 15000
        val secure = tls.socketFactory.createSocket(raw, host, port.toInt(), true) as SSLSocket
        socket = secure
        secure.startHandshake()
        input = DataInputStream(secure.inputStream.buffered())
        output = DataOutputStream(secure.outputStream.buffered())
        val reply = request(JSONObject().put("op", "open").put("token", token))
        check(gpuReady(reply))
        ready = true
    }

    private fun request(header: JSONObject, data: ByteArray? = null): JSONObject {
        val bytes = header.toString().toByteArray(Charsets.UTF_8)
        val start = System.nanoTime()
        output.writeInt(bytes.size)
        output.write(bytes)
        if (data != null) output.write(data)
        output.flush()
        val flushed = System.nanoTime()
        val length = input.readInt()
        val receivedHeader = System.nanoTime()
        require(length in 2..1_048_576) { "PC 응답 크기 오류" }
        val reply = ByteArray(length)
        input.readFully(reply)
        val receivedBody = System.nanoTime()
        return JSONObject(String(reply, Charsets.UTF_8)).also {
            check(!it.has("error")) { it.getString("error") }
            if (data != null) {
                exchange = ExchangeTiming(flushed - start, receivedHeader - flushed,
                    receivedBody - receivedHeader, data.size.toLong(), it.optLong("server_ns"),
                    it.optLong("decode_ns"), it.optLong("tensor_ns"), if (it.has("server_ns")) 1 else 0)
            }
        }
    }

    override fun analyze(image: ImageProxy): LiveFrame {
        val begin = System.nanoTime()
        val g = preparePoseBitmap(image, rgb)
        val pngStart = System.nanoTime()
        rgb.getPixels(encoder.pixels, 0, rgb.width, 0, 0, rgb.width, rgb.height)
        encoder.encode(png)
        val pngEnd = System.nanoTime()
        val bytes = png.toByteArray()
        val converted = System.nanoTime()
        val timestamp = image.imageInfo.timestamp
        if (origin < 0) origin = timestamp
        val id = ++sequence
        val header = JSONObject().put("op", "frame").put("id", id).put("ns", timestamp - origin)
            .put("w", g.w).put("h", g.h).put("dw", g.dw).put("dh", g.dh).put("size", bytes.size)
        val result = try { request(header, bytes) } catch (e: Exception) { ready = false; throw e }
        check(result.getInt("id") == id) { "PC 결과 프레임 불일치" }
        return LiveFrame(parseFrame(result, legacy = false, targetNumber = targets::numberFor), g.w.toFloat() / g.h,
            parseEvents(result.getJSONArray("events"), targets::numberFor), FrameTiming(converted - begin, result.getLong("pose_ns"),
                result.getLong("tracking_ns"), result.getLong("classify_ns"), System.nanoTime() - begin,
                result.getInt("windows"), breakdown = ConversionTiming(g.decodedAt - begin,
                    g.rotatedAt - g.decodedAt, g.resizedAt - g.rotatedAt, pngEnd - pngStart),
                exchange = exchange), PoseMode.SERVER)
    }

    override fun finish(): List<DemoEvent> = if (ready)
        parseEvents(request(JSONObject().put("op", "finish")).getJSONArray("events"), targets::numberFor) else emptyList()

    override fun close() {
        try { socket?.close() } finally {
            encoder.close()
            rgb.recycle()
        }
    }
}
