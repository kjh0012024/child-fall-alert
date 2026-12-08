package org.fallalert.demo

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private fun timestamp(ms: Long) = SimpleDateFormat("MM/dd HH:mm:ss", Locale.KOREA).format(Date(ms))

@Composable
internal fun AlertHistory(rows: List<Incident>, alerts: AlertModel) {
    var confirmDeletion by remember { mutableStateOf(false) }
    if (confirmDeletion) {
        AlertDialog(onDismissRequest = { confirmDeletion = false },
            title = { Text("경보 기록을 모두 삭제할까요?") },
            text = { Text("이 기기의 모든 경보와 관리자 확인 시각을 삭제합니다. 복구할 수 없습니다.") },
            dismissButton = { TextButton(onClick = { confirmDeletion = false }) { Text("취소") } },
            confirmButton = { TextButton(onClick = {
                confirmDeletion = false
                alerts.deleteAllAlerts()
            }) { Text("전체 삭제", color = MaterialTheme.colorScheme.error) } })
    }
    Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (rows.isNotEmpty()) {
            TextButton(modifier = Modifier.align(Alignment.End), onClick = { confirmDeletion = true }) { Text("전체 삭제") }
        }
        if (rows.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("아직 감지 기록이 없습니다.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            items(rows, key = { it.incidentId }) { row ->
                OutlinedCard(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically) {
                            Text(stateLabel(row.label), Modifier.weight(1f), style = MaterialTheme.typography.titleMedium,
                                color = tint(row.label))
                            Text(timestamp(row.decidedAt), style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                            Text("대상 ${row.trackId}", Modifier.weight(1f))
                            if (row.needsConfirmation) {
                                Button(onClick = { alerts.confirm(row) }) { Text("확인하기") }
                            } else if (row.label == REQUEST || row.label == DANGER) {
                                Text("확인 완료", style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }
                    }
                }
            }
        }
    }
}
