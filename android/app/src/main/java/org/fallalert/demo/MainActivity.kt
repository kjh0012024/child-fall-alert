package org.fallalert.demo

import android.os.Bundle
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.result.contract.ActivityResultContracts
import android.graphics.Paint
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

class MainActivity : ComponentActivity() {
    private var tab by mutableIntStateOf(0)
    private val notificationPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        tab = savedInstanceState?.getInt("tab") ?: if (intent.action == DangerNotifications.OPEN_HISTORY) 1 else 0
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)
            != PackageManager.PERMISSION_GRANTED && !getPreferences(MODE_PRIVATE).getBoolean("askedNotifications", false)) {
            getPreferences(MODE_PRIVATE).edit().putBoolean("askedNotifications", true).apply()
            notificationPermission.launch(android.Manifest.permission.POST_NOTIFICATIONS)
        }
        val alerts = androidx.lifecycle.ViewModelProvider(this)[AlertModel::class.java]
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(
                surface = Color(0xFF101D22),
                onSurface = Color(0xFFF1F6F7),
                onSurfaceVariant = Color(0xFFC7D5D9),
                primary = Color(0xFF85DCC8),
                onPrimary = Color(0xFF082F29)
            )) { AppScreen(alerts, tab) { tab = it } }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.action == DangerNotifications.OPEN_HISTORY) tab = 1
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putInt("tab", tab)
        super.onSaveInstanceState(outState)
    }
}

internal fun tint(state: String) = when (state) {
    "normal", "not_lying" -> Color(0xFF8CE6C8)
    "dangerous_fall" -> Color(0xFFFF948C)
    "fall_suspected", "light_fall" -> Color(0xFFFFCE80)
    "check" -> Color(0xFFBCAEFF)
    else -> Color(0xFFB4CBD3)
}

private val bones = listOf(0 to 1, 0 to 2, 1 to 3, 2 to 4, 3 to 5, 4 to 6, 5 to 6,
    5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 11, 6 to 12, 11 to 12, 11 to 13, 13 to 15, 12 to 14, 14 to 16)

@Composable
internal fun Skeletons(people: List<Person>, aspect: Float = 16f / 9f) {
    val paint = remember { Paint(Paint.ANTI_ALIAS_FLAG).apply { color = android.graphics.Color.WHITE } }
    Canvas(Modifier.fillMaxSize().padding(8.dp)) {
        val w = minOf(size.width, size.height * aspect)
        val h = w / aspect
        val left = (size.width - w) / 2
        val top = (size.height - h) / 2
        paint.textSize = 14.sp.toPx()
        for (person in people) {
            val points = person.joints.map { if (it.confidence > 0f) Offset(left + it.x * w, top + it.y * h) else null }
            val color = tint(person.state)
            for ((a, b) in bones) {
                val start = points[a] ?: continue
                val end = points[b] ?: continue
                drawLine(color, start, end, strokeWidth = 2.dp.toPx())
            }
            points.filterNotNull().forEach { drawCircle(color, radius = 3.dp.toPx(), center = it) }
            points.filterNotNull().minByOrNull { it.y }?.let {
                drawContext.canvas.nativeCanvas.drawText("#${person.id}", it.x, (it.y - 5.dp.toPx()).coerceAtLeast(paint.textSize), paint)
            }
        }
    }
}
