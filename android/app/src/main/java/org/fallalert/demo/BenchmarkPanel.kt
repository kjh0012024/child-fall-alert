package org.fallalert.demo

import android.content.SharedPreferences
import android.os.SystemClock
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay

private val conditions = listOf(0, 1, 3)

internal class CameraBenchmark(private val prefs: SharedPreferences) {
    private var recent = RecentFps()
    var fps by mutableStateOf<Double?>(null)
        private set
    var run by mutableStateOf<BenchmarkRun?>(null)
        private set
    var secondsLeft by mutableIntStateOf(0)
        private set
    var notice by mutableStateOf("")
        private set
    val reports = mutableStateMapOf<String, String>().apply {
        for (mode in PoseMode.entries) for (n in conditions) {
            val key = mode.reportKey(n)
            prefs.getString(key, null)?.let { put(key, it) }
        }
    }

    fun frame(now: Long, result: LiveFrame) {
        recent.frame(now)
        run?.takeIf { it.mode == result.poseMode }?.record(now, result.frame.people.size, result.timing)
        tick(now)
    }

    fun tick(now: Long) {
        fps = recent.fps(now)
        val current = run ?: return
        secondsLeft = ((current.end - now + 999) / 1000).toInt().coerceAtLeast(0)
        if (now < current.end) return
        val report = current.report()
        val key = current.mode.reportKey(current.people)
        reports[key] = report
        prefs.edit().putString(key, report).apply()
        notice = "${current.mode.label} · ${current.people}명 측정 완료"
        run = null
    }

    fun start(people: Int, mode: PoseMode) {
        if (run != null) return
        run = BenchmarkRun(people, SystemClock.elapsedRealtime(), mode)
        secondsLeft = 30
        notice = ""
    }

    fun stop() {
        tick(SystemClock.elapsedRealtime())
        if (run != null) notice = "측정 중단 · 완료 결과만 보관합니다"
        run = null
        recent = RecentFps()
        fps = null
    }
}

@Composable
internal fun BenchmarkPanel(bench: CameraBenchmark, active: Boolean, latest: LiveFrame?) {
    var comparison by remember { mutableStateOf(false) }
    LaunchedEffect(active) {
        if (active) while (true) {
            bench.tick(SystemClock.elapsedRealtime())
            delay(250)
        }
    }
    val current = bench.run
    Column {
        Text("분석 FPS  ${bench.fps?.let(::decimal) ?: "—"}   ·   최근 5초")
        Text(latest?.timing?.display(1) ?: "프레임 처리시간 대기", style = MaterialTheme.typography.bodySmall)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            conditions.forEach { people ->
                TextButton(enabled = active && latest != null && current == null,
                    onClick = { latest?.let { bench.start(people, it.poseMode) } }) { Text("${people}명 30초") }
            }
            TextButton(enabled = bench.reports.isNotEmpty(), onClick = { comparison = true }) { Text("결과 비교") }
        }
        if (current != null) Text("${current.people}명 측정 중 · ${bench.secondsLeft}초 남음")
        else if (bench.notice.isNotEmpty()) Text(bench.notice)
    }
    if (comparison) {
        AlertDialog(onDismissRequest = { comparison = false }, title = { Text("30초 병목 비교") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("단계별 시간은 프레임당 평균(ms)입니다.")
                    for (n in conditions) {
                        HorizontalDivider()
                        for (mode in PoseMode.entries) {
                            val result = bench.reports[mode.reportKey(n)] ?: "${n}명 · 미측정"
                            Text("${mode.label} · $result")
                        }
                    }
                }
            }, confirmButton = { TextButton(onClick = { comparison = false }) { Text("닫기") } })
    }
}
