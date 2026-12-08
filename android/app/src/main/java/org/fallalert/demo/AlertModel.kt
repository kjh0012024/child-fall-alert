package org.fallalert.demo

import android.app.Application
import android.media.AudioManager
import android.media.ToneGenerator
import androidx.compose.runtime.*
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class AlertModel(app: Application) : AndroidViewModel(app) {
    private val dao = AlertDatabase.get(app).alerts()
    private val notifications = DangerNotifications(app)
    private val prefs = app.getSharedPreferences("demo-alerts", 0)
    var manualSession by mutableStateOf(prefs.getString("session", null) ?: newSessionId())
        private set
    var problem by mutableStateOf<String?>(null)
        private set
    val history = dao.history().catch { problem = "경보 기록을 불러오지 못했습니다." }
    private val commands = Channel<suspend () -> Unit>(Channel.UNLIMITED)
    private val soundLock = Mutex()

    init {
        viewModelScope.launch {
            for (command in commands) {
                try {
                    command()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    problem = "경보 기록 저장 실패 · 같은 조작을 다시 시도하세요."
                }
            }
        }
    }

    private fun newSessionId() = UUID.randomUUID().toString().also {
        prefs.edit().putString("session", it).apply()
    }

    fun newSession() { manualSession = newSessionId() }

    fun receive(events: List<DemoEvent>, session: String, manual: Boolean, live: Boolean = false) {
        if (events.isEmpty()) return
        val inputs = events.map { it.toAlert(session, manual, live) }
        commands.trySend {
            for (input in inputs) {
                if (dao.receive(input)) {
                    playDangerTone()
                    if (live) {
                        try {
                            notifications.post(input.incident)
                        } catch (e: SecurityException) {
                            problem = "위험 기록 저장됨 · 알림 권한을 확인하세요."
                        }
                    }
                }
            }
        }
    }

    fun confirm(row: Incident) {
        commands.trySend {
            val now = System.currentTimeMillis()
            when (row.label) {
                REQUEST -> dao.confirmRequest(row.incidentId, now)
                DANGER -> {
                    dao.confirmDanger(row.incidentId, now)
                    notifications.dismiss(row.incidentId)
                }
            }
        }
    }

    fun dismissProblem() { problem = null }
    fun reportFinalizationError() { problem = "촬영 종료 시 마지막 판정을 처리하지 못했습니다." }

    fun deleteAllAlerts() {
        commands.trySend {
            dao.deleteAllAlerts()
            notifications.clear()
        }
    }

    private fun playDangerTone() {
        viewModelScope.launch {
            soundLock.withLock {
                try {
                    val tone = ToneGenerator(AudioManager.STREAM_MUSIC, 85)
                    try {
                        if (!tone.startTone(ToneGenerator.TONE_PROP_BEEP2, 500)) error("tone unavailable")
                        delay(550)
                    } finally {
                        tone.release()
                    }
                } catch (e: RuntimeException) {
                    if (e is CancellationException) throw e
                    problem = "위험 기록 저장됨 · 경고음 재생 실패"
                }
            }
        }
    }
}
