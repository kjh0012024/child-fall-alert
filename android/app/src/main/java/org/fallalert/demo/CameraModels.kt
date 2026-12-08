package org.fallalert.demo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.os.Build
import android.content.Context
import android.graphics.*
import androidx.camera.core.ImageProxy
import com.chaquo.python.Python
import com.chaquo.python.PyObject
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONObject
import org.json.JSONArray
import java.io.Closeable
import java.io.File
import java.util.EnumSet
import java.util.UUID
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.roundToInt

/** All methods run on one camera analysis worker; the Python detector calls probability synchronously. */
class CameraModels(private val context: Context, private val mode: PoseMode) : FrameEngine {
    private val env = OrtEnvironment.getEnvironment()
    private val models = mutableListOf<OrtSession>()
    private lateinit var pipeline: PyObject
    private val rgb = Bitmap.createBitmap(640, 640, Bitmap.Config.ARGB_8888)
    private val pixels = IntArray(640 * 640)
    private val input = FloatArray(3 * pixels.size)
    private var startNs = -1L

    override fun load() {
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            if (mode == PoseMode.NNAPI || mode == PoseMode.NNAPI_FP16) {
                check(Build.VERSION.SDK_INT >= 29) { "NNAPI 하드웨어 검증에는 Android 10 이상이 필요합니다" }
                val flags = EnumSet.of(NNAPIFlags.CPU_DISABLED)
                if (mode == PoseMode.NNAPI_FP16) flags.add(NNAPIFlags.USE_FP16)
                options.addNnapi(flags)
            } else if (mode == PoseMode.XNNPACK) {
                options.setIntraOpNumThreads(1)
                options.addConfigEntry("session.intra_op.allow_spinning", "0")
                options.addXnnpack(mapOf("intra_op_num_threads" to "2"))
            }
            if (mode.provider != null) {
                options.enableProfiling(File(context.cacheDir, "pose-probe-${UUID.randomUUID()}").absolutePath)
            }
            context.assets.open("models/yolo26s-pose.onnx").use {
                models += env.createSession(it.readBytes(), options)
            }
            mode.provider?.let { verifyProvider(models.first(), it) }
        }
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            val names = (0..2).map { "lstc_vocc_occ_s${it}_fixed.onnx" }
            for (name in names) {
                context.assets.open("models/$name").use { models += env.createSession(it.readBytes(), options) }
            }
        }
        synchronized(Python::class.java) {
            if (!Python.isStarted()) Python.start(AndroidPlatform(context.applicationContext))
        }
        val rules = context.assets.open("rule_args.json").bufferedReader().use { it.readText() }
        pipeline = Python.getInstance().getModule("mobile_pipeline").callAttr("Pipeline", this, rules)
    }

    private fun verifyProvider(session: OrtSession, provider: String) {
        try {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, 640, 640)).use { tensor ->
                session.run(mapOf("images" to tensor)).use { result ->
                    val values = (result[0] as OnnxTensor).floatBuffer
                    check(values.remaining() == 300 * 57) { "가속 포즈 출력 규격 오류" }
                    while (values.hasRemaining()) check(values.get().isFinite()) { "가속 포즈 출력 오류" }
                }
            }
        } catch (e: Exception) {
            runCatching { File(session.endProfiling()).takeIf { it.isFile }?.delete() }
            throw e
        }
        val trace = File(session.endProfiling())
        try {
            check(trace.isFile && hasProviderKernel(trace.readText(), provider)) {
                "${mode.label} 연산 실행 미확인 · CPU 모드를 선택하세요"
            }
        } finally {
            if (trace.isFile) trace.delete()
        }
    }

    // Called by name from mobile_pipeline.py.
    fun probability(bytes: ByteArray): Double {
        val floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        OnnxTensor.createTensor(env, floats, longArrayOf(1, 3, 64, 17, 1)).use { tensor ->
            return models.drop(1).map { model ->
                model.run(mapOf("x" to tensor)).use { output ->
                    val z = (output[0] as OnnxTensor).floatBuffer
                    val normal = z.get().toDouble()
                    val fall = z.get().toDouble()
                    require(normal.isFinite() && fall.isFinite()) { "분류기 출력 오류" }
                    1.0 / (1.0 + exp(normal - fall))
                }
            }.average()
        }
    }

    override fun analyze(image: ImageProxy): LiveFrame {
        val begin = System.nanoTime()
        val (w, h, dw, dh, x0, y0) = preparePoseBitmap(image, rgb)
        rgb.getPixels(pixels, 0, 640, 0, 0, 640, 640)
        for (i in pixels.indices) {
            val v = pixels[i]
            input[i] = ((v shr 16) and 255) / 255f
            input[i + pixels.size] = ((v shr 8) and 255) / 255f
            input[i + pixels.size * 2] = (v and 255) / 255f
        }
        val poseStart = System.nanoTime()
        val packed = ByteBuffer.allocate(3 * 57 * 4).order(ByteOrder.LITTLE_ENDIAN)
        val pose = models.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, 640, 640)).use { tensor ->
            pose.run(mapOf("images" to tensor)).use { output ->
                val rows = (output[0] as OnnxTensor).floatBuffer
                val row = FloatArray(57)
                while (rows.remaining() >= 57 && packed.hasRemaining()) {
                    rows.get(row)
                    if (row[4] <= .1f || row[5] != 0f || !row.all(Float::isFinite)) continue
                    fun x(v: Float) = ((v - x0) * w / dw).coerceIn(0f, w.toFloat())
                    fun y(v: Float) = ((v - y0) * h / dh).coerceIn(0f, h.toFloat())
                    row[0] = x(row[0]); row[2] = x(row[2])
                    row[1] = y(row[1]); row[3] = y(row[3])
                    if (row[2] <= row[0] || row[3] <= row[1]) continue
                    for (j in 6 until 57 step 3) {
                        row[j] = x(row[j])
                        row[j + 1] = y(row[j + 1])
                    }
                    row.forEach { packed.putFloat(it) }
                }
            }
        }
        val poseEnd = System.nanoTime()
        val ts = image.imageInfo.timestamp
        if (startNs < 0) startNs = ts
        val json = pipeline.callAttr("step", packed.array().copyOf(packed.position()), w, h, (ts - startNs) / 1e9)
            .use { JSONObject(it.toString()) }
        val frame = parseFrame(json, legacy = false)
        val events = parseEvents(json.getJSONArray("events"))
        val timing = FrameTiming(poseStart - begin, poseEnd - poseStart, json.getLong("tracking_ns"),
            json.getLong("classify_ns"), System.nanoTime() - begin, json.getInt("windows"))
        return LiveFrame(frame, w.toFloat() / h, events, timing, mode)
    }

    override fun finish(): List<DemoEvent> = if (::pipeline.isInitialized)
        parseEvents(JSONArray(pipeline.callAttr("finish").toString())) else emptyList()

    override fun close() {
        if (::pipeline.isInitialized) pipeline.close()
        models.forEach { it.close() }
        rgb.recycle()
    }
}

data class LiveFrame(val frame: Frame, val aspect: Float, val events: List<DemoEvent>, val timing: FrameTiming,
    val poseMode: PoseMode)

interface FrameEngine : Closeable {
    fun load()
    fun analyze(image: ImageProxy): LiveFrame
    fun finish(): List<DemoEvent>
}

internal data class PoseGeometry(val w: Int, val h: Int, val dw: Int, val dh: Int, val x0: Int, val y0: Int,
    val decodedAt: Long, val rotatedAt: Long, val resizedAt: Long)

internal fun preparePoseBitmap(image: ImageProxy, rgb: Bitmap): PoseGeometry {
    val source = image.toBitmap()
    val decodedAt = System.nanoTime()
    val rotation = image.imageInfo.rotationDegrees
    val transform = Matrix().apply { setRotate(rotation.toFloat()) }
    val crop = image.cropRect
    val upright = Bitmap.createBitmap(source, crop.left, crop.top, crop.width(), crop.height(), transform, false)
    val rotatedAt = System.nanoTime()
    val w = upright.width
    val h = upright.height
    val scale = minOf(640f / w, 640f / h)
    val dw = (w * scale).roundToInt()
    val dh = (h * scale).roundToInt()
    val x0 = (640 - dw) / 2
    val y0 = (640 - dh) / 2
    val resizedAt: Long
    try {
        Canvas(rgb).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(upright, null, Rect(x0, y0, x0 + dw, y0 + dh), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        resizedAt = System.nanoTime()
    } finally {
        if (upright !== source) upright.recycle()
        source.recycle()
    }
    return PoseGeometry(w, h, dw, dh, x0, y0, decodedAt, rotatedAt, resizedAt)
}

internal fun parseEvents(events: JSONArray, targetNumber: (Int) -> Int = { it }) = List(events.length()) { i ->
        val e = events.getJSONObject(i)
        DemoEvent(e.getDouble("video_s"), targetNumber(e.getInt("track_id")), e.getString("label"),
            e.getString("level"), e.getString("event_id"), e.getString("incident_id"))
    }

