package com.wzvideni.facerecognition.ui.screens

import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CompareArrows
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.wzvideni.facerecognition.data.FaceRepository
import com.wzvideni.facerecognition.data.FaceUser
import com.wzvideni.facerecognition.face.FaceEngine
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun UserListScreen(
    repository: FaceRepository,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val users by repository.usersFlow.collectAsState()

    var showClearDialog by remember { mutableStateOf(false) }
    var selectedUserA by remember { mutableStateOf<FaceUser?>(null) }
    var selectedUserB by remember { mutableStateOf<FaceUser?>(null) }
    var comparisonResult by remember { mutableStateOf<Float?>(null) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp)
    ) {
        // Top Header
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column {
                Text(
                    text = "人员底库管理",
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "已录入 ${users.size} 人 (离线本地存储)",
                    fontSize = 13.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (users.isNotEmpty()) {
                IconButton(onClick = { showClearDialog = true }) {
                    Icon(Icons.Default.DeleteSweep, contentDescription = "清空底库", tint = MaterialTheme.colorScheme.error)
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        // Pairwise Comparison Test Card (If at least 2 users)
        if (users.size >= 2) {
            Card(
                shape = RoundedCornerShape(16.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.4f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = "两两离线特征比对测试",
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.primary
                        )
                        Icon(Icons.Default.CompareArrows, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    }

                    Spacer(modifier = Modifier.height(8.dp))

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceEvenly,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // User A
                        FilterChip(
                            selected = selectedUserA != null,
                            onClick = {
                                val nextIdx = if (selectedUserA == null) 0 else (users.indexOf(selectedUserA) + 1) % users.size
                                selectedUserA = users[nextIdx]
                                comparisonResult = null
                            },
                            label = { Text("A: " + (selectedUserA?.name ?: "点击选择")) }
                        )

                        Text("VS", fontWeight = FontWeight.Bold, fontSize = 14.sp)

                        // User B
                        FilterChip(
                            selected = selectedUserB != null,
                            onClick = {
                                val nextIdx = if (selectedUserB == null) minOf(1, users.size - 1) else (users.indexOf(selectedUserB) + 1) % users.size
                                selectedUserB = users[nextIdx]
                                comparisonResult = null
                            },
                            label = { Text("B: " + (selectedUserB?.name ?: "点击选择")) }
                        )
                    }

                    Spacer(modifier = Modifier.height(8.dp))

                    Button(
                        onClick = {
                            if (selectedUserA != null && selectedUserB != null) {
                                val sim = FaceEngine.compare(
                                    selectedUserA!!.toFeatureArray(),
                                    selectedUserB!!.toFeatureArray()
                                )
                                comparisonResult = sim
                            } else {
                                Toast.makeText(context, "请先选择需要比对的两人", Toast.LENGTH_SHORT).show()
                            }
                        },
                        enabled = selectedUserA != null && selectedUserB != null,
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Text("计算余弦相似度")
                    }

                    if (comparisonResult != null) {
                        Spacer(modifier = Modifier.height(8.dp))
                        val simVal = comparisonResult!!
                        val isSame = simVal >= 0.70f
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            color = if (isSame) Color(0xFFE8F5E9) else Color(0xFFFFEBEE),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = "比对相似度: %.2f%% (${if (isSame) "判定为同一人" else "判定为不同人"})".format(simVal * 100),
                                modifier = Modifier.padding(10.dp),
                                color = if (isSame) Color(0xFF2E7D32) else Color(0xFFC62828),
                                fontWeight = FontWeight.Bold,
                                fontSize = 14.sp
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(12.dp))
        }

        // Users List
        if (users.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "底库暂无人员\n请切换到底部【人脸录入】添加",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = androidx.compose.ui.text.style.TextAlign.Center
                )
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(users, key = { it.id }) { user ->
                    Card(
                        shape = RoundedCornerShape(12.dp),
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f)),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(12.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val thumb = user.getThumbnailBitmap()
                            if (thumb != null) {
                                Image(
                                    bitmap = thumb.asImageBitmap(),
                                    contentDescription = null,
                                    modifier = Modifier
                                        .size(48.dp)
                                        .clip(CircleShape)
                                )
                            } else {
                                Icon(Icons.Default.Person, contentDescription = null, modifier = Modifier.size(48.dp))
                            }

                            Spacer(modifier = Modifier.width(12.dp))

                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = user.name,
                                    fontSize = 16.sp,
                                    fontWeight = FontWeight.Bold
                                )
                                val dateFormat = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.getDefault())
                                Text(
                                    text = "录入时间: " + dateFormat.format(Date(user.enrolledAt)),
                                    fontSize = 12.sp,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                Text(
                                    text = "特征: 128-D Float Vector",
                                    fontSize = 11.sp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }

                            IconButton(
                                onClick = {
                                    repository.deleteUser(user.id)
                                    if (selectedUserA?.id == user.id) selectedUserA = null
                                    if (selectedUserB?.id == user.id) selectedUserB = null
                                    comparisonResult = null
                                    Toast.makeText(context, "已删除【${user.name}】", Toast.LENGTH_SHORT).show()
                                }
                            ) {
                                Icon(Icons.Default.Delete, contentDescription = "删除", tint = MaterialTheme.colorScheme.error)
                            }
                        }
                    }
                }
            }
        }

        // Clear Dialog
        if (showClearDialog) {
            AlertDialog(
                onDismissRequest = { showClearDialog = false },
                title = { Text("清空人员底库") },
                text = { Text("确定要清空所有已录入的人员特征数据吗？该操作不可恢复。") },
                confirmButton = {
                    TextButton(
                        onClick = {
                            repository.clearAll()
                            selectedUserA = null
                            selectedUserB = null
                            comparisonResult = null
                            showClearDialog = false
                            Toast.makeText(context, "底库已清空", Toast.LENGTH_SHORT).show()
                        }
                    ) {
                        Text("清空", color = MaterialTheme.colorScheme.error)
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showClearDialog = false }) {
                        Text("取消")
                    }
                }
            )
        }
    }
}
