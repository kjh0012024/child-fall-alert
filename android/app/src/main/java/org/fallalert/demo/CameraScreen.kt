package org.fallalert.demo

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import android.view.Surface as DisplaySurface
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.Observer
import androidx.lifecycle.compose.LocalLifecycleOwner

// Serialize frame requests and finalization across capture sessions.
private val analysisWorker = java.util.concurrent.ThreadPoolExecutor(
    1, 1, 10, java.util.concurrent.TimeUnit.SECONDS, java.util.concurrent.LinkedBlockingQueue()
).apply { allowCoreThreadTimeOut(true) }

@Composable
internal fun AppScreen(alerts: AlertModel, tab: Int, onTabSelected: (Int) -> Unit) {
    val rows by alerts.history.collectAsState(initial = emptyList())
    val pending = rows.filter { it.needsConfirmation }
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val view = LocalView.current
    val permission = Manifest.permission.CAMERA
    var active by remember { mutableStateOf(false) }
    var status by rememberSaveable { mutableStateOf("촬영 대기") }
    var wasRunning by rememberSaveable { mutableStateOf(false) }
    var connection by remember { mutableStateOf("") }
    var retryConnection by rememberSaveable { mutableStateOf(false) }
    var denied by rememberSaveable { mutableStateOf(false) }
    var latest by remember { mutableStateOf<LiveFrame?>(null) }
    var lastResult by remember { mutableLongStateOf(0) }
    LaunchedEffect(active, lastResult) {
        if (active && lastResult != 0L) {
            kotlinx.coroutines.delay(3000)
            latest = null
            status = "분석 결과 지연 · 대기 중"
        }
    }
    LaunchedEffect(Unit) {
        if (wasRunning && !active) {
            status = "촬영 중단 · 다시 시작하세요"
            wasRunning = false
        }
    }
    val permissionRequest = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        denied = !granted
        status = if (granted) "권한 허용 · 촬영을 시작하세요" else "카메라 권한이 필요합니다"
    }
    if (active) {
        DisposableEffect(owner, view) {
            val main = ContextCompat.getMainExecutor(context)
            val worker = analysisWorker
            val session = java.util.UUID.randomUUID().toString()
            var engine: ServerEngine? = null
            val analysis = ImageAnalysis.Builder()
                .setTargetRotation(view.display?.rotation ?: DisplaySurface.ROTATION_0)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            var provider: ProcessCameraProvider? = null
            var cameraState: androidx.lifecycle.LiveData<CameraState>? = null
            var closed = false
            fun release() {
                if (closed) return
                closed = true
                analysis.clearAnalyzer()
                provider?.unbind(analysis)
                worker.execute {
                    try {
                        val finalEvents = engine?.finish().orEmpty()
                        main.execute { alerts.receive(finalEvents, session, manual = false, live = true) }
                    } catch (e: Exception) {
                        main.execute { alerts.reportFinalizationError() }
                    } finally {
                        engine?.close()
                    }
                }
                latest = null
                lastResult = 0
            }
            fun stop(reason: String) {
                if (closed) return
                release()
                active = false
                wasRunning = false
                status = reason
            }
            val lifecycleObserver = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_PAUSE) stop("촬영 중단 · 다시 시작하세요")
            }
            owner.lifecycle.addObserver(lifecycleObserver)
            val errorObserver = Observer<CameraState> { state ->
                if (state.error != null) stop("카메라 오류 · 다시 시도하세요")
            }
            if (!owner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                stop("촬영 중단 · 다시 시작하세요")
            } else {
                val future = ProcessCameraProvider.getInstance(context)
                future.addListener({
                    if (!closed) {
                        try {
                            val ready = future.get()
                            provider = ready
                            analysis.setAnalyzer(worker) { image ->
                                try {
                                    val models = engine ?: ServerEngine(connection).also {
                                        engine = it
                                        it.load()
                                    }
                                    val result = models.analyze(image)
                                    main.execute {
                                        alerts.receive(result.events, session, manual = false, live = true)
                                        if (!closed) {
                                            latest = result
                                            lastResult = android.os.SystemClock.elapsedRealtime()
                                            status = "분석 중"
                                        }
                                    }
                                } catch (e: Exception) {
                                    main.execute {
                                        if (!closed) {
                                            retryConnection = true
                                            stop("분석 연결 끊김")
                                        }
                                    }
                                } finally {
                                    image.close()
                                }
                            }
                            val camera = ready.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
                            cameraState = camera.cameraInfo.cameraState
                            cameraState?.observe(owner, errorObserver)
                        } catch (e: Exception) {
                            stop("후면 카메라 연결 실패 · 다시 시도하세요")
                        }
                    }
                }, main)
            }
            onDispose {
                owner.lifecycle.removeObserver(lifecycleObserver)
                cameraState?.removeObserver(errorObserver)
                release()
            }
        }
    }
    Surface(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("낙상 관찰", style = MaterialTheme.typography.headlineMedium)
            TabRow(selectedTabIndex = tab) {
                listOf("카메라", "기록").forEachIndexed { index, label ->
                    Tab(selected = tab == index, onClick = { onTabSelected(index) }, text = {
                        if (index == 1 && pending.isNotEmpty()) {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically) {
                                Text(label)
                                Badge { Text(pending.size.toString()) }
                            }
                        } else Text(label)
                    })
                }
            }
            val peopleCount = latest?.frame?.people?.size
            val statusText = if (tab == 0 && active && peopleCount != null) "분석 중 · ${peopleCount}명" else status
            Text(statusText, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleMedium)
            alerts.problem?.let { message ->
                TextButton(onClick = alerts::dismissProblem) { Text("$message  ·  닫기") }
            }
            if (tab == 1) {
                AlertHistory(rows, alerts)
            } else {
                val snapshot = latest
                Surface(Modifier.fillMaxWidth().weight(1f), shape = MaterialTheme.shapes.large,
                    color = Color(0xFF081317), contentColor = MaterialTheme.colorScheme.onSurface) {
                    Box(contentAlignment = Alignment.Center) {
                        if (active && snapshot != null && snapshot.frame.people.isNotEmpty()) {
                            Skeletons(snapshot.frame.people, snapshot.aspect)
                        } else if (active && snapshot != null) {
                            Text("사람을 기다리는 중")
                        } else if (!active) {
                            Text("촬영을 시작하면 관절이 표시됩니다", color = Color(0xFFAEC4C9))
                        } else {
                            CircularProgressIndicator()
                        }
                    }
                }
                if (active) latest?.frame?.people?.forEach { person ->
                    Text("대상 ${person.id}  ·  ${stateLabel(person.state)}", color = tint(person.state))
                }
                pending.firstOrNull()?.let { row ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("${row.zone}  ·  ${stateLabel(row.label)}", Modifier.weight(1f))
                        TextButton(onClick = { alerts.confirm(row) }) { Text("확인") }
                    }
                }
                Button(modifier = Modifier.fillMaxWidth(), onClick = {
                    if (active) {
                        active = false
                        wasRunning = false
                        status = "촬영 종료"
                    } else {
                        val file = context.filesDir.resolve("gpu-connection")
                        connection = try { file.readText().trim() } catch (_: java.io.IOException) { "" }
                        when {
                            !validConnection(connection) -> status = "분석 연결 설정이 필요합니다"
                            ContextCompat.checkSelfPermission(context, permission) != PackageManager.PERMISSION_GRANTED ->
                                permissionRequest.launch(permission)
                            else -> {
                                denied = false
                                retryConnection = false
                                status = "연결 중"
                                active = true
                                wasRunning = true
                            }
                        }
                    }
                }) { Text(if (active) "촬영 종료" else if (retryConnection) "다시 연결" else "촬영 시작") }
                if (denied) TextButton(onClick = {
                    context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + context.packageName)))
                }) { Text("설정에서 카메라 권한 변경") }
            }
        }
    }
}
