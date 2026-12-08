package org.fallalert.demo

import android.app.Application
import android.app.NotificationManager
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class DangerNotificationsTest {
    @Test fun dangerOpensHistoryAndCanBeDismissedPerIncident() {
        val app: Application = RuntimeEnvironment.getApplication()
        shadowOf(app).grantPermissions(android.Manifest.permission.POST_NOTIFICATIONS)
        val manager = app.getSystemService(NotificationManager::class.java)
        val alerts = DangerNotifications(app)
        val row = Incident("first", "session", "촬영 구역", 1, DANGER, 8.0, 1000)
        alerts.post(row)
        alerts.post(row)
        alerts.post(row.copy(incidentId = "second"))
        assertEquals(2, manager.activeNotifications.size)
        val notification = manager.activeNotifications.first().notification
        assertEquals(NotificationManager.IMPORTANCE_HIGH, manager.getNotificationChannel(notification.channelId).importance)
        assertEquals(DangerNotifications.OPEN_HISTORY, shadowOf(notification.contentIntent).savedIntent.action)
        alerts.dismiss("first")
        assertEquals("second", manager.activeNotifications.single().tag)
        alerts.clear()
        assertTrue(manager.activeNotifications.isEmpty())
    }
}
