package org.fallalert.demo

import android.content.Context
import androidx.room.Room
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.first
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.util.UUID

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], manifest = Config.NONE)
class AlertDatabaseTest {
    private suspend fun AlertDatabase.use(block: suspend (AlertDatabase) -> Unit) {
        try { block(this) } finally { close() }
    }
    private val app: Context get() = RuntimeEnvironment.getApplication()
    private fun input(label: String, session: String = "s") =
        DemoEvent(3.0, 1, label).toAlert(session, manual = true)

    @Test fun escalationRetransmissionAndReopen() = runBlocking {
        val file = app.noBackupFilesDir.resolve(UUID.randomUUID().toString())
        fun open() = Room.databaseBuilder(app, AlertDatabase::class.java, file.absolutePath).build()
        val request = input(REQUEST)
        val danger = input(DANGER)
        open().use { db ->
            val dao = db.alerts()
            assertFalse(dao.receive(request))
            dao.confirmRequest(request.incident.incidentId, 100)
            assertTrue(dao.receive(danger))
            assertFalse(dao.receive(danger))
            val pending = dao.history().first().single()
            assertEquals(100L, pending.requestConfirmedAt)
            assertTrue(pending.needsConfirmation)
            dao.confirmRequest(pending.incidentId, 150)
            dao.confirmDanger(pending.incidentId, 200)
            dao.confirmDanger(pending.incidentId, 300)
        }
        open().use { db ->
            val dao = db.alerts()
            assertFalse(dao.receive(danger.copy(eventId = "another-danger-update")))
            assertFalse(dao.receive(request.copy(eventId = "late-request")))
            val row = dao.history().first().single()
            assertEquals(DANGER, row.label)
            assertFalse(row.needsConfirmation)
            assertEquals(100L, row.requestConfirmedAt)
            assertEquals(200L, row.dangerConfirmedAt)
        }
    }

    @Test fun deletedIncidentsStayDeletedAfterReopen() = runBlocking {
        val file = app.noBackupFilesDir.resolve(UUID.randomUUID().toString())
        fun open() = Room.databaseBuilder(app, AlertDatabase::class.java, file.absolutePath).build()
        val request = input(REQUEST)
        open().use { db ->
            val dao = db.alerts()
            dao.receive(request)
            dao.confirmRequest(request.incident.incidentId, 100)
            dao.receive(input("light_fall"))
            assertEquals(2, dao.history().first().size)
            dao.deleteAllAlerts()
            assertTrue(dao.history().first().isEmpty())
        }
        open().use { db ->
            val dao = db.alerts()
            assertFalse(dao.receive(request))
            assertFalse(dao.receive(input(DANGER)))
            assertFalse(dao.receive(input("light_fall")))
            assertTrue(dao.history().first().isEmpty())
            assertTrue(dao.receive(input(DANGER, "new-session")))
            assertEquals(1, dao.history().first().size)
        }
    }

    @Test fun filterInputsAndIsolateSessions() = runBlocking {
        Room.inMemoryDatabaseBuilder(app, AlertDatabase::class.java).build().use { db ->
            val dao = db.alerts()
            for (label in listOf("normal", "fall_suspected", "not_lying")) assertFalse(dao.receive(input(label)))
            assertFalse(dao.receive(input(DANGER).copy(level = "info")))
            assertFalse(dao.receive(input("light_fall")))
            assertFalse(dao.history().first().single().needsConfirmation)
            val first = input(DANGER)
            val attempts = (1..5).map { async(Dispatchers.IO) { dao.receive(first) } }.awaitAll()
            assertEquals(1, attempts.count { it })
            assertTrue(dao.receive(input(DANGER, "second-session")))
            assertEquals(3, dao.history().first().size)
        }
    }
}
