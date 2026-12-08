package org.fallalert.demo

import android.content.Context
import androidx.room.*
import java.util.UUID
import kotlinx.coroutines.flow.Flow

private const val LIGHT = "light_fall"
const val REQUEST = "check"
const val DANGER = "dangerous_fall"

@Entity
data class Incident(
    @PrimaryKey val incidentId: String,
    val sessionId: String,
    val zone: String,
    val trackId: Int,
    val label: String,
    val observedSeconds: Double,
    val decidedAt: Long,
    val requestConfirmedAt: Long? = null,
    val dangerConfirmedAt: Long? = null
) {
    val needsConfirmation: Boolean get() = when (label) {
        REQUEST -> requestConfirmedAt == null
        DANGER -> dangerConfirmedAt == null
        else -> false
    }
}

@Entity
data class ProcessedEvent(@PrimaryKey val eventId: String)

data class AlertInput(val eventId: String, val incident: Incident, val level: String)

// Each run of a recording gets its own namespace. Within a run retransmissions keep their IDs.
fun DemoEvent.toAlert(session: String, manual: Boolean, live: Boolean = false): AlertInput {
    fun uuid(key: String) = UUID.nameUUIDFromBytes("$session/$key".toByteArray()).toString()
    val eventKey = eventId ?: "$time/$id/$label"
    val incidentKey = incidentId ?: if (manual && id == 1 && label in setOf(REQUEST, DANGER)) {
        "manual-escalation"
    } else eventKey
    return AlertInput(if (live) requireNotNull(eventId) else uuid("event/$eventKey"),
        Incident(if (live) requireNotNull(incidentId) else uuid("incident/$incidentKey"), session,
            if (live) "촬영 구역" else "데모 구역", id, label, time, System.currentTimeMillis()), level)
}

@Dao
abstract class AlertDao {
    @Query("SELECT * FROM Incident ORDER BY decidedAt DESC, incidentId")
    abstract fun history(): Flow<List<Incident>>

    @Query("SELECT * FROM Incident WHERE incidentId = :id")
    abstract suspend fun find(id: String): Incident?

    @Insert(onConflict = OnConflictStrategy.IGNORE)
    abstract suspend fun mark(event: ProcessedEvent): Long

    @Insert
    abstract suspend fun insert(row: Incident)

    @Update
    abstract suspend fun update(row: Incident)

    // Event IDs are UUIDs. Reserve a separate key space for deleted incident IDs
    // so a later update with a new event ID cannot recreate the same incident.
    @Query("INSERT OR IGNORE INTO ProcessedEvent(eventId) SELECT 'deleted/' || incidentId FROM Incident")
    abstract suspend fun rememberDeletedIncidents()

    @Query("DELETE FROM Incident")
    abstract suspend fun removeIncidents()

    @Transaction
    open suspend fun deleteAllAlerts() {
        rememberDeletedIncidents()
        removeIncidents()
    }

    @Query("SELECT EXISTS(SELECT 1 FROM ProcessedEvent WHERE eventId = 'deleted/' || :incidentId)")
    abstract suspend fun wasDeleted(incidentId: String): Boolean

    // True only for the transaction that first commits this incident's danger state.
    @Transaction
    open suspend fun receive(input: AlertInput): Boolean {
        val row = input.incident
        if (row.label !in setOf(LIGHT, REQUEST, DANGER)) return false
        if (input.level == "info" && row.label == DANGER) return false
        if (wasDeleted(row.incidentId)) return false
        if (mark(ProcessedEvent(input.eventId)) == -1L) return false
        val old = find(row.incidentId)
        if (old == null) {
            insert(row)
            return row.label == DANGER
        }
        require(old.sessionId == row.sessionId && old.trackId == row.trackId) { "사건 식별자 불일치" }
        if (old.label == row.label || old.label == DANGER) return false
        if (row.label == LIGHT && old.label == REQUEST) return false
        update(old.copy(label = row.label, decidedAt = row.decidedAt))
        return row.label == DANGER
    }

    @Query("""UPDATE Incident SET requestConfirmedAt = :now WHERE incidentId = :id
        AND label = 'check' AND requestConfirmedAt IS NULL""")
    abstract suspend fun confirmRequest(id: String, now: Long)

    @Query("""UPDATE Incident SET dangerConfirmedAt = :now WHERE incidentId = :id
        AND label = 'dangerous_fall' AND dangerConfirmedAt IS NULL""")
    abstract suspend fun confirmDanger(id: String, now: Long)
}

@Database(entities = [Incident::class, ProcessedEvent::class], version = 1, exportSchema = false)
abstract class AlertDatabase : RoomDatabase() {
    abstract fun alerts(): AlertDao
    companion object {
        @Volatile private var instance: AlertDatabase? = null
        fun get(context: Context): AlertDatabase = instance ?: synchronized(this) {
            val app = context.applicationContext
            instance ?: Room.databaseBuilder(app, AlertDatabase::class.java,
                app.noBackupFilesDir.resolve("alerts.db").absolutePath).build().also { instance = it }
        }
    }
}
