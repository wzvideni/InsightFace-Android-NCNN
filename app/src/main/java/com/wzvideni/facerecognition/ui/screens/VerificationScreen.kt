package com.wzvideni.facerecognition.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.wzvideni.facerecognition.data.FaceRepository
import com.wzvideni.facerecognition.data.FaceUser
import com.wzvideni.facerecognition.face.FaceEngine

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VerificationScreen(
    repository: FaceRepository,
    modifier: Modifier = Modifier
) {
    val users by repository.usersFlow.collectAsState()
    var selectedUser by remember { mutableStateOf<FaceUser?>(null) }
    var isFrontCamera by remember { mutableStateOf(true) }
    var threshold by remember { mutableFloatStateOf(0.70f) }

    var currentSimilarity by remember { mutableFloatStateOf(0.0f) }
    var isFaceDetected by remember { mutableStateOf(false) }
    var showUserPicker by remember { mutableStateOf(false) }

    // Auto-select first user if none selected
    LaunchedEffect(users) {
        if (selectedUser == null && users.isNotEmpty()) {
            selectedUser = users.first()
        }
    }

    val isMatch = isFaceDetected && selectedUser != null && currentSimilarity >= threshold
    val statusColor = when {
        !isFaceDetected -> Color(0xFF757575)
        selectedUser == null -> Color(0xFFFFA000)
        isMatch -> Color(0xFF00C853)
        else -> Color(0xFFD50000)
    }

    Box(modifier = modifier.fillMaxSize()) {
        // Camera View
        CameraPreview(
            modifier = Modifier.fillMaxSize(),
            isFrontCamera = isFrontCamera,
            boxColor = statusColor
        ) { bitmap, faces ->
            if (faces.isNotEmpty()) {
                isFaceDetected = true
                val mainFace = faces.maxByOrNull { it.width * it.height } ?: faces.first()
                val targetUser = selectedUser

                if (targetUser != null) {
                    val liveFeature = FaceEngine.extractFeature(bitmap, mainFace.landmarks)
                    if (liveFeature != null) {
                        val sim = FaceEngine.compare(liveFeature, targetUser.toFeatureArray())
                        currentSimilarity = sim
                    } else {
                        currentSimilarity = 0.0f
                    }
                } else {
                    currentSimilarity = 0.0f
                }
            } else {
                isFaceDetected = false
                currentSimilarity = 0.0f
            }
        }

        // Top Controls: Target User Card & Camera Switch
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp)
                .align(Alignment.TopCenter)
        ) {
            Card(
                shape = RoundedCornerShape(16.dp),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surface.copy(
                        alpha = 0.92f
                    )
                ),
                elevation = CardDefaults.cardElevation(8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val thumbnail = selectedUser?.getThumbnailBitmap()
                    if (thumbnail != null) {
                        Image(
                            bitmap = thumbnail.asImageBitmap(),
                            contentDescription = "Target User Photo",
                            modifier = Modifier
                                .size(52.dp)
                                .clip(CircleShape)
                                .border(2.dp, MaterialTheme.colorScheme.primary, CircleShape)
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .size(52.dp)
                                .background(
                                    MaterialTheme.colorScheme.primaryContainer,
                                    CircleShape
                                ),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                Icons.Default.Person,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                        }
                    }

                    Spacer(modifier = Modifier.width(12.dp))

                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .clickable { showUserPicker = true }
                    ) {
                        Text(
                            text = "比对目标 (点击切换)",
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            text = selectedUser?.name ?: "未选择人员 (请先录入)",
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }

                    IconButton(onClick = { isFrontCamera = !isFrontCamera }) {
                        Icon(Icons.Default.Cameraswitch, contentDescription = "切换镜头")
                    }
                }
            }
        }

        // Bottom Result Card & Threshold Slider
        Card(
            shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surface.copy(
                    alpha = 0.94f
                )
            ),
            elevation = CardDefaults.cardElevation(12.dp),
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // Status Badge
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = statusColor.copy(alpha = 0.15f),
                    border = androidx.compose.foundation.BorderStroke(1.5.dp, statusColor),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 12.dp, horizontal = 16.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center
                    ) {
                        val (icon, title) = when {
                            !isFaceDetected -> Pair(Icons.Default.Face, "请将人脸移入镜头")
                            selectedUser == null -> Pair(
                                Icons.Default.Person,
                                "请先在上方选择比对目标"
                            )

                            isMatch -> Pair(Icons.Default.CheckCircle, "1:1 核验通过 (MATCH)")
                            else -> Pair(Icons.Default.Close, "1:1 核验不通过 (MISMATCH)")
                        }

                        Icon(
                            icon,
                            contentDescription = null,
                            tint = statusColor,
                            modifier = Modifier.size(24.dp)
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = title,
                            fontWeight = FontWeight.Bold,
                            fontSize = 16.sp,
                            color = statusColor
                        )
                    }
                }

                Spacer(modifier = Modifier.height(14.dp))

                // Similarity Score Display
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "实时相似度:",
                        fontSize = 14.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = if (isFaceDetected && selectedUser != null) {
                            "%.2f%%".format(currentSimilarity * 100)
                        } else {
                            "--"
                        },
                        fontSize = 22.sp,
                        fontWeight = FontWeight.ExtraBold,
                        color = statusColor
                    )
                }

                // Progress Indicator
                LinearProgressIndicator(
                    progress = { if (isFaceDetected && selectedUser != null) currentSimilarity else 0f },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(8.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = statusColor,
                    trackColor = MaterialTheme.colorScheme.surfaceVariant
                )

                Spacer(modifier = Modifier.height(12.dp))

                // Threshold Slider
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "判定阈值: %.2f".format(threshold),
                        fontSize = 13.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.width(100.dp)
                    )
                    Slider(
                        value = threshold,
                        onValueChange = { threshold = it },
                        valueRange = 0.50f..0.90f,
                        steps = 7,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        // User Picker Dialog
        if (showUserPicker) {
            AlertDialog(
                onDismissRequest = { showUserPicker = false },
                title = { Text("选择 1:1 比对人员") },
                text = {
                    if (users.isEmpty()) {
                        Text("当前底库暂无录入人员，请先前往【人脸录入】页面录入人脸。")
                    } else {
                        Column(modifier = Modifier.fillMaxWidth()) {
                            users.forEach { user ->
                                Surface(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(vertical = 4.dp)
                                        .clickable {
                                            selectedUser = user
                                            showUserPicker = false
                                        },
                                    shape = RoundedCornerShape(8.dp),
                                    color = if (selectedUser?.id == user.id) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(10.dp),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        val thumb = user.getThumbnailBitmap()
                                        if (thumb != null) {
                                            Image(
                                                bitmap = thumb.asImageBitmap(),
                                                contentDescription = null,
                                                modifier = Modifier
                                                    .size(40.dp)
                                                    .clip(CircleShape)
                                            )
                                        } else {
                                            Icon(
                                                Icons.Default.Person,
                                                contentDescription = null,
                                                modifier = Modifier.size(40.dp)
                                            )
                                        }
                                        Spacer(modifier = Modifier.width(12.dp))
                                        Text(
                                            text = user.name,
                                            fontWeight = FontWeight.Medium,
                                            fontSize = 16.sp
                                        )
                                    }
                                }
                            }
                        }
                    }
                },
                confirmButton = {
                    TextButton(onClick = { showUserPicker = false }) {
                        Text("关闭")
                    }
                }
            )
        }
    }
}
