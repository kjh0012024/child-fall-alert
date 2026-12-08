package org.fallalert.demo

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], manifest = Config.NONE)
class JointLogTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun onlyExplicitOptInWritesCoordinates() = runBlocking {
        val file = temp.root.resolve("demo-joints.jsonl")
        val log = JointLog(file)
        val frame = Frame(1.0, listOf(Person(7, "normal", List(17) { Joint(.2f, .3f, .9f) })))
        log.setRecordingEnabled(true)
        log.record("s", frame)
        log.setTestModeEnabled(true)
        log.record("s", frame)
        assertFalse(file.exists())
        log.setRecordingEnabled(true)
        log.record("s", null)
        assertFalse(file.exists())
        log.record("s", frame)
        val size = file.length()
        assertTrue(size > 0)
        assertEquals(size, log.bytes)
        val row = JSONObject(file.readLines().single())
        assertEquals(setOf("session_id", "persons", "video_s"), row.keys().asSequence().toSet())
        val person = row.getJSONArray("persons").getJSONObject(0)
        assertEquals(7, person.getInt("id"))
        assertEquals(17, person.getJSONArray("keypoints").length())
        log.setRecordingEnabled(false)
        log.record("s", frame)
        log.setRecordingEnabled(true)
        log.setTestModeEnabled(false)
        log.setTestModeEnabled(true)
        log.record("s", frame)
        val reopened = JointLog(file)
        reopened.record("s", frame)
        reopened.refreshSize()
        assertEquals(size, reopened.bytes)
        assertEquals(size, file.length())
    }
}
