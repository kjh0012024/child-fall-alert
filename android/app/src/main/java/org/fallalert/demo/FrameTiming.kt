package org.fallalert.demo

import java.util.ArrayDeque
import java.util.Locale

data class ConversionTiming(val bitmap: Long, val rotation: Long, val resize: Long, val png: Long) {
    operator fun plus(b: ConversionTiming) = ConversionTiming(bitmap + b.bitmap, rotation + b.rotation,
        resize + b.resize, png + b.png)
}

data class ExchangeTiming(val write: Long, val waitHeader: Long, val readBody: Long, val bytes: Long,
    val server: Long, val decode: Long, val tensor: Long, val serverSamples: Int) {
    val elapsed get() = write + waitHeader + readBody
    operator fun plus(b: ExchangeTiming) = ExchangeTiming(write + b.write, waitHeader + b.waitHeader,
        readBody + b.readBody, bytes + b.bytes, server + b.server, decode + b.decode,
        tensor + b.tensor, serverSamples + b.serverSamples)
}

data class FrameTiming(val conversion: Long, val pose: Long, val tracking: Long,
    val classify: Long, val total: Long, val windows: Int, val latency: Long = 0, val sensorLatency: Boolean = false,
    val breakdown: ConversionTiming? = null, val exchange: ExchangeTiming? = null,
    val cameraDelay: Long = 0, val cameraSamples: Int = 0, val uiDelay: Long = 0) {
    val other get() = (total - conversion - pose - tracking - classify).coerceAtLeast(0)
    operator fun plus(b: FrameTiming) = FrameTiming(conversion + b.conversion, pose + b.pose,
        tracking + b.tracking, classify + b.classify, total + b.total, windows + b.windows, latency + b.latency, b.sensorLatency,
        if (breakdown != null && b.breakdown != null) breakdown + b.breakdown else breakdown ?: b.breakdown,
        if (exchange != null && b.exchange != null) exchange + b.exchange else exchange ?: b.exchange,
        cameraDelay + b.cameraDelay, cameraSamples + b.cameraSamples, uiDelay + b.uiDelay)
    fun display(frames: Int, detailed: Boolean = false): String {
        if (frames == 0) return "단계 시간 표본 없음"
        fun ms(ns: Long) = decimal(ns / (frames * 1e6))
        val details = breakdown?.let {
            val rest = conversion - it.bitmap - it.rotation - it.resize - it.png
            "\n이미지화 ${ms(it.bitmap)} · 회전 ${ms(it.rotation)} · 크기 조정 ${ms(it.resize)}" +
                "\nPNG 압축 ${ms(it.png)} · 정리/복사 ${ms(rest)} ms"
        }.orEmpty()
        val profile = exchange?.takeIf { detailed }?.let { e ->
            val known = pose + tracking + classify
            val camera = if (cameraSamples == frames) ms(cameraDelay) else "측정 불가"
            val serverParts = if (e.serverSamples == frames)
                "\n서버 PNG 해제 ${ms(e.decode)} · 텐서 ${ms(e.tensor)} · 서버 잔여 ${ms(e.server - known - e.decode - e.tensor)}" +
                    "\n왕복 중 서버 처리 외 ${ms(e.elapsed - e.server)} ms"
            else "\n왕복 중 모델 계측 외 ${ms(e.elapsed - known)} ms (서버 세부 미지원)"
            "\n요청 쓰기 ${ms(e.write)} · 응답 헤더 대기 ${ms(e.waitHeader)} · 본문 읽기 ${ms(e.readBody)}" +
                "\n폰 요청 준비·결과 해석 ${ms(total - conversion - e.elapsed)} · PNG ${decimal(e.bytes / (1024.0 * frames))} KiB" +
                serverParts + "\n촬영→분석 진입 $camera · 분석 반환→UI 갱신 ${ms(uiDelay)} ms"
        }.orEmpty()
        return "변환 ${ms(conversion)} · 포즈 ${ms(pose)} · 추적 ${ms(tracking)}\n" +
            "낙상 분류 ${ms(classify)} · 기타 ${ms(other)} · 전체 ${ms(total)} ms\n" +
            "응답 지연 ${ms(latency)} ms · ${if (sensorLatency) "촬영" else "프레임 수신"}→화면 반영" + details + profile
    }
}

internal fun decimal(value: Double) = String.format(Locale.KOREA, "%.1f", value)

// Uses the arrival clock on the UI thread, including idle time between results.
internal class RecentFps {
    private val arrivals = ArrayDeque<Long>()
    private var origin: Long? = null
    fun frame(now: Long) {
        if (origin == null) origin = now else arrivals.addLast(now)
        prune(now)
    }
    private fun prune(now: Long) {
        while (arrivals.isNotEmpty() && arrivals.first <= now - 5000) arrivals.removeFirst()
    }
    fun fps(now: Long): Double? {
        prune(now)
        val duration = origin?.let { (now - it).coerceAtMost(5000) } ?: return null
        return if (duration < 1000) null else arrivals.size * 1000.0 / duration
    }
}

internal class BenchmarkRun(val people: Int, val start: Long, val mode: PoseMode = PoseMode.CPU) {
    val end = start + 30_000
    var frames = 0
        private set
    private var matches = 0
    private var sum = FrameTiming(0, 0, 0, 0, 0, 0)

    fun record(now: Long, detected: Int, timing: FrameTiming) {
        if (now !in start until end) return
        frames++
        if (detected == people) matches++
        sum += timing
    }

    fun report() = "${people}명 · ${decimal(frames / 30.0)} FPS · ${frames}프레임\n" +
        "인원 일치 ${matches}/${frames} · 분류 ${sum.windows}회\n" + sum.display(frames, detailed = true)
}
