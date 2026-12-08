package org.fallalert.demo

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat

internal class DangerNotifications(private val context: Context) {
    private val manager = context.getSystemService(NotificationManager::class.java)

    fun post(row: Incident) {
        if (!manager.areNotificationsEnabled()) return
        if (Build.VERSION.SDK_INT >= 33 && context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
            != PackageManager.PERMISSION_GRANTED) return
        if (Build.VERSION.SDK_INT >= 26) {
            val channel = NotificationChannel(CHANNEL, "위험 낙상", NotificationManager.IMPORTANCE_HIGH)
            channel.setSound(null, null)
            channel.enableVibration(true)
            manager.createNotificationChannel(channel)
        }
        val intent = Intent(context, MainActivity::class.java).setAction(OPEN_HISTORY)
            .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        val openHistory = PendingIntent.getActivity(context, 0, intent, PendingIntent.FLAG_IMMUTABLE)
        val notification = NotificationCompat.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.ic_fall_alert)
            .setContentTitle("위험 낙상 감지")
            .setContentText("${row.zone} · 대상 ${row.trackId}의 상태를 확인하세요.")
            .setCategory(NotificationCompat.CATEGORY_ALARM)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setDefaults(Notification.DEFAULT_VIBRATE)
            .setColor(android.graphics.Color.rgb(190, 50, 45))
            .setWhen(row.decidedAt)
            .setContentIntent(openHistory)
            .setAutoCancel(true)
            .build()
        manager.notify(row.incidentId, 1, notification)
    }

    fun dismiss(incidentId: String) = manager.cancel(incidentId, 1)
    fun clear() = manager.cancelAll()

    companion object {
        const val OPEN_HISTORY = "org.fallalert.demo.OPEN_HISTORY"
        private const val CHANNEL = "dangerous_falls"
    }
}
