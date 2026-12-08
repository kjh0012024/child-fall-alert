package org.fallalert.demo

import androidx.compose.runtime.*
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** Disk writes are serialized with opt-out. A queued frame cannot cross a recording boundary. */
internal class JointLog(private val file: File) {
    var testMode by mutableStateOf(false)
        private set
    var recording by mutableStateOf(false)
        private set
    var bytes by mutableLongStateOf(0)
        private set
    var error by mutableStateOf<String?>(null)
        private set
    private var generation = 0L

    @Synchronized fun setTestModeEnabled(enabled: Boolean) {
        testMode = enabled
        if (!enabled) setRecordingEnabled(false)
    }

    @Synchronized fun setRecordingEnabled(enabled: Boolean) {
        generation++
        recording = enabled && testMode
        error = null
    }

    suspend fun refreshSize() = withContext(Dispatchers.IO) {
        synchronized(this@JointLog) { bytes = file.length() }
    }

    suspend fun record(session: String, frame: Frame?) {
        if (frame == null) return
        val token = synchronized(this) { if (!recording) return else generation }
        withContext(Dispatchers.IO) {
            val people = JSONArray()
            for (person in frame.people) {
                val joints = JSONArray()
                for (joint in person.joints) {
                    joints.put(JSONArray().put(joint.x.toDouble()).put(joint.y.toDouble()).put(joint.confidence.toDouble()))
                }
                people.put(JSONObject().put("id", person.id).put("keypoints", joints))
            }
            val line = JSONObject().put("session_id", session).put("video_s", frame.time).put("persons", people)
            val data = (line.toString() + "\n").toByteArray(Charsets.UTF_8)
            synchronized(this@JointLog) {
                if (recording && token == generation) {
                    try {
                        appendLine(data)
                        bytes = file.length()
                    } catch (e: IOException) {
                        setRecordingEnabled(false)
                        error = "관절 로그 저장 실패 · 저장 공간을 확인하세요."
                    }
                }
            }
        }
    }

    private fun appendLine(data: ByteArray) {
        RandomAccessFile(file, "rw").use { out ->
            // Discard a partial final line left by process termination.
            var end = out.length()
            while (end > 0) {
                out.seek(end - 1)
                if (out.read() == 10) break
                end--
            }
            out.setLength(end)
            out.seek(end)
            try {
                out.write(data)
            } catch (e: IOException) {
                out.setLength(end)
                throw e
            }
        }
    }
}
