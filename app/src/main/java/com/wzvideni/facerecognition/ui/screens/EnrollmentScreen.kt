package com.wzvideni.facerecognition.ui.screens

import android.graphics.Bitmap
import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.Check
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
import com.wzvideni.facerecognition.face.FaceInfo

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EnrollmentScreen(
    repository: FaceRepository,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    var nameInput by remember { mutableStateOf("") }
    var isFrontCamera by remember { mutableStateOf(true) }

    var latestBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var latestFaces by remember { mutableStateOf<List<FaceInfo>>(emptyList()) }

    var capturedAlignedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var capturedFeature by remember { mutableStateOf<FloatArray?>(null) }
    var showConfirmDialog by remember { mutableStateOf(false) }

    val hasFace = latestFaces.isNotEmpty()

    Box(modifier = modifier.fillMaxSize()) {
        // Camera Preview
        CameraPreview(
            modifier = Modifier.fillMaxSize(),
            isFrontCamera = isFrontCamera,
            boxColor = if (hasFace) Color(0xFF00E676) else Color.Gray
        ) { bitmap, faces ->
            latestBitmap = bitmap
            latestFaces = faces
        }

        // Top Header
        Card(
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.92f)),
            elevation = CardDefaults.cardElevation(8.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp)
                .align(Alignment.TopCenter)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OutlinedTextField(
                    value = nameInput,
                    onValueChange = { nameInput = it },
                    label = { Text("姓名 / 工号 / 用户名") },
                    singleLine = true,
                    leadingIcon = { Icon(Icons.Default.Person, contentDescription = null) },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(12.dp)
                )

                Spacer(modifier = Modifier.width(8.dp))

                IconButton(onClick = { isFrontCamera = !isFrontCamera }) {
                    Icon(Icons.Default.Cameraswitch, contentDescription = "切换前后摄")
                }
            }
        }

        // Bottom Capture Button Card
        Card(
            shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.94f)),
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
                Text(
                    text = if (hasFace) "✓ 已锁定人脸，请保持正对并点击录入" else "请将面部完整移入取景框内",
                    fontSize = 14.sp,
                    color = if (hasFace) Color(0xFF00C853) else MaterialTheme.colorScheme.onSurfaceVariant,
                    fontWeight = FontWeight.Medium
                )

                Spacer(modifier = Modifier.height(14.dp))

                Button(
                    onClick = {
                        val currentBmp = latestBitmap
                        val currentFace = latestFaces.maxByOrNull { it.width * it.height }

                        if (nameInput.isBlank()) {
                            Toast.makeText(context, "请先输入姓名或工号", Toast.LENGTH_SHORT).show()
                            return@Button
                        }

                        if (currentBmp == null || currentFace == null) {
                            Toast.makeText(context, "未检测到有效人脸，请正对镜头", Toast.LENGTH_SHORT).show()
                            return@Button
                        }

                        // Align 112x112 face and extract feature
                        val aligned = FaceEngine.alignFace(currentBmp, currentFace.landmarks)
                        val feature = FaceEngine.extractFeature(currentBmp, currentFace.landmarks)

                        if (aligned != null && feature != null) {
                            capturedAlignedBitmap = aligned
                            capturedFeature = feature
                            showConfirmDialog = true
                        } else {
                            Toast.makeText(context, "人脸特征提取失败，请重试", Toast.LENGTH_SHORT).show()
                        }
                    },
                    enabled = hasFace && nameInput.isNotBlank(),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                ) {
                    Icon(Icons.Default.CameraAlt, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text("录入人脸特征", fontSize = 16.sp, fontWeight = FontWeight.Bold)
                }
            }
        }

        // Enrollment Confirmation Dialog
        if (showConfirmDialog && capturedAlignedBitmap != null && capturedFeature != null) {
            AlertDialog(
                onDismissRequest = { showConfirmDialog = false },
                title = { Text("确认录入该人脸？") },
                text = {
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Image(
                            bitmap = capturedAlignedBitmap!!.asImageBitmap(),
                            contentDescription = "Aligned Face Crop",
                            modifier = Modifier
                                .size(112.dp)
                                .clip(RoundedCornerShape(12.dp))
                                .border(2.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(12.dp))
                        )
                        Spacer(modifier = Modifier.height(12.dp))
                        Text(
                            text = "姓名: $nameInput",
                            fontSize = 17.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "特征维度: 128-D (MobileFaceNet)",
                            fontSize = 13.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                confirmButton = {
                    Button(
                        onClick = {
                            val base64 = FaceUser.bitmapToBase64(capturedAlignedBitmap!!)
                            repository.addUser(nameInput.trim(), capturedFeature!!, base64)
                            Toast.makeText(context, "人脸【$nameInput】录入成功！", Toast.LENGTH_SHORT).show()
                            showConfirmDialog = false
                            nameInput = ""
                        }
                    ) {
                        Text("保存录入")
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showConfirmDialog = false }) {
                        Text("重新抓拍")
                    }
                }
            )
        }
    }
}
