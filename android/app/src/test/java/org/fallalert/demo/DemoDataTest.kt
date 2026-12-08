package org.fallalert.demo

import java.io.File
import org.junit.Assert.*
import org.junit.Test

class DemoDataTest {
    @Test fun targetNumbersFollowServerTracksWithinOneCapture() {
        val capture = CaptureTargetNumbers()
        val row = org.json.JSONObject(asset("frames").lineSequence().first())
        fun frameId(trackId: Int, targets: CaptureTargetNumbers): Int {
            row.getJSONArray("persons").getJSONObject(0).put("id", trackId)
            return parseFrame(row, false, targets::numberFor).people.single().id
        }
        assertEquals(1, frameId(37, capture))
        assertEquals(2, frameId(51, capture))
        assertEquals(1, frameId(37, capture))
        val events = org.json.JSONArray("""[{"video_s":8,"track_id":51,"label":"dangerous_fall","level":"emergency","event_id":"evt","incident_id":"incident"}]""")
        assertEquals(2, parseEvents(events, capture::numberFor).single().id)
        assertEquals(1, frameId(51, CaptureTargetNumbers()))
    }

    @Test fun suspicionWithoutLyingReturnsToNormalOnScreen() {
        val row = org.json.JSONObject(asset("frames").lineSequence().first())
        val person = row.getJSONArray("persons").getJSONObject(0)
        person.put("state", "fall_suspected")
        assertEquals("낙상 의심 · 관찰 중", stateLabel(parseFrame(row, false).people.single().state))
        person.put("state", "not_lying")
        val result = parseFrame(row, false).people.single()
        assertEquals("not_lying", result.state)
        assertEquals("정상", stateLabel(result.state))
        assertEquals(tint("normal"), tint(result.state))
    }

    @Test fun liveAssessmentKeepsIssuedIdsAndExplicitReadiness() {
        val row = org.json.JSONObject(asset("frames").lineSequence().first())
        assertEquals("preparing", parseFrame(row).people.single().state)
        assertEquals("normal", parseFrame(row, legacy = false).people.single().state)
        val event = DemoEvent(4.0, 2, DANGER, "emergency", "evt-2", "incident-1")
        val input = event.toAlert("capture-session", manual = false, live = true)
        assertEquals("evt-2", input.eventId)
        assertEquals("incident-1", input.incident.incidentId)
        assertEquals("촬영 구역", input.incident.zone)
        assertEquals(input.eventId, event.toAlert("capture-session", false, true).eventId)
    }
    private fun asset(name: String) = File("src/main/assets/$name.jsonl").readText()

    @Test fun framesRemainUsableWithNoEvents() {
        val samples = timeline(asset("frames"), "")
        assertTrue(samples.all { it.events.isEmpty() })
        assertEquals("preparing", samples.first().frame!!.people.single().state)
        assertEquals("normal", samples[1].frame!!.people.single().state)
        val three = samples[6].frame!!.people
        assertEquals(listOf(1, 2, 3), three.map { it.id })
        assertEquals(listOf("normal", "dangerous_fall", "check"), three.map { it.state })
        assertTrue(three.all { it.joints.size == 17 })
        assertTrue(samples.last().frame!!.people.isEmpty())
    }

    @Test fun eventsKeepTheirOwnTimeAndPerson() {
        val samples = timeline(asset("frames"), asset("events") + "\n" +
            """{"video_s":14,"track_id":3,"label":"check"}""")
        assertEquals(listOf(2, 3), samples.single { it.time == 12.0 }.events.map { it.id })
        val separate = samples.single { it.time == 14.0 }
        assertNull(separate.frame)
        assertEquals(3, separate.events.single().id)
    }

    @Test fun malformedFrameReportsItsLine() {
        val error = assertThrows(IllegalArgumentException::class.java) {
            timeline("""{"video_s":0,"persons":[]}""" + "\n{}", "")
        }
        assertEquals("frames.jsonl 2행", error.message)
    }
}
