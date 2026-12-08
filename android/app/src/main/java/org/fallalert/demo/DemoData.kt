package org.fallalert.demo

import org.json.JSONObject

data class Joint(val x: Float, val y: Float, val confidence: Float)
data class Person(val id: Int, val state: String, val joints: List<Joint>)
data class Frame(val time: Double, val people: List<Person>)
data class DemoEvent(val time: Double, val id: Int, val label: String,
    val level: String = "", val eventId: String? = null, val incidentId: String? = null)
data class Sample(val time: Double, val frame: Frame?, val events: List<DemoEvent>)

fun stateLabel(code: String) = when (code) {
    "preparing" -> "분석 준비 중"
    "untracked" -> "관절 인식 불가"
    "normal", "not_lying" -> "정상"
    "fall_suspected" -> "낙상 의심 · 관찰 중"
    "light_fall" -> "경미한 낙상"
    "dangerous_fall" -> "위험 낙상"
    "check" -> "관리자 확인 요청"
    else -> "알 수 없는 상태"
}

private fun JSONObject.time() = getDouble("video_s").also { require(it.isFinite() && it >= 0) }

fun parseFrame(row: JSONObject, legacy: Boolean = true, targetNumber: (Int) -> Int = { it }): Frame {
    val people = row.getJSONArray("persons")
    return Frame(row.time(), List(people.length()) { i ->
        val person = people.getJSONObject(i)
        val points = person.getJSONArray("keypoints")
        require(points.length() == 17)
        val joints = List(17) { j ->
            val point = points.getJSONArray(j)
            require(point.length() == 3)
            val values = List(3) { point.getDouble(it).also { v -> require(v.isFinite()) }.toFloat() }
            Joint(values[0], values[1], values[2])
        }
        val state = person.getString("state")
        // Legacy JSONL has no readiness bit. A zero normal score alone cannot establish readiness.
        val preparing = legacy && state == "normal" && person.getDouble("score") == 0.0
        val displayState = when {
            joints.none { it.confidence > 0f } -> "untracked"
            preparing -> "preparing"
            else -> state
        }
        Person(targetNumber(person.getInt("id")), displayState, joints)
    })
}

private fun <T> readRows(text: String, file: String, parse: (JSONObject) -> T): List<T> =
    text.lineSequence().mapIndexedNotNull { index, line ->
        if (line.isBlank()) null else try {
            parse(JSONObject(line))
        } catch (e: Exception) {
            throw IllegalArgumentException("$file ${index + 1}행", e)
        }
    }.toList()

fun timeline(frames: String, events: String): List<Sample> {
    val frameRows = readRows(frames, "frames.jsonl", ::parseFrame)
    require(frameRows.isNotEmpty()) { "프레임 없음" }
    val byTime = readRows(events, "events.jsonl") {
        DemoEvent(it.time(), it.getInt("track_id"), it.getString("label"), it.optString("level"),
            it.optString("event_id").takeIf(String::isNotBlank), it.optString("incident_id").takeIf(String::isNotBlank))
    }.groupBy { it.time }
    val framesByTime = frameRows.groupBy { it.time }
    return (framesByTime.keys + byTime.keys).sorted().flatMap { time ->
        val batch = framesByTime[time].orEmpty()
        val atTime = byTime[time].orEmpty()
        if (batch.isEmpty()) listOf(Sample(time, null, atTime))
        else batch.mapIndexed { i, frame -> Sample(time, frame, if (i == 0) atTime else emptyList()) }
    }
}
