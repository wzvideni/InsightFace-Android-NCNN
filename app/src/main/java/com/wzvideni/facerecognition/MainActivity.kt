package com.wzvideni.facerecognition

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Group
import androidx.compose.material.icons.filled.PersonAdd
import androidx.compose.material.icons.filled.VerifiedUser
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.wzvideni.facerecognition.data.FaceRepository
import com.wzvideni.facerecognition.face.FaceEngine
import com.wzvideni.facerecognition.ui.screens.EnrollmentScreen
import com.wzvideni.facerecognition.ui.screens.UserListScreen
import com.wzvideni.facerecognition.ui.screens.VerificationScreen
import com.wzvideni.facerecognition.ui.theme.FaceRecognitionTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private lateinit var repository: FaceRepository

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        repository = FaceRepository(applicationContext)
        enableEdgeToEdge()

        setContent {
            FaceRecognitionTheme {
                MainAppScreen(repository)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        FaceEngine.release()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainAppScreen(repository: FaceRepository) {
    val context = LocalContext.current
    var isEngineReady by remember { mutableStateOf(false) }
    var engineError by remember { mutableStateOf<String?>(null) }
    var currentTab by remember { mutableIntStateOf(0) }

    // Camera Permission State
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        hasCameraPermission = isGranted
        if (!isGranted) {
            Toast.makeText(context, "需要相机权限以进行离线人脸识别", Toast.LENGTH_LONG).show()
        }
    }

    // Initialize FaceEngine in background
    LaunchedEffect(Unit) {
        if (!hasCameraPermission) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
        withContext(Dispatchers.IO) {
            val success = FaceEngine.init(context)
            if (success) {
                isEngineReady = true
            } else {
                engineError = "NCNN 模型加载失败，请检查模型文件是否齐全"
            }
        }
    }

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = "离线 1:1 人脸识别",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "NCNN + SCRFD + MobileFaceNet",
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                actions = {
                    Surface(
                        shape = MaterialTheme.shapes.small,
                        color = if (isEngineReady) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.errorContainer,
                        modifier = Modifier.padding(end = 12.dp)
                    ) {
                        Text(
                            text = if (isEngineReady) "引擎就绪" else "引擎加载中...",
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium,
                            color = if (isEngineReady) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                }
            )
        },
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = currentTab == 0,
                    onClick = { currentTab = 0 },
                    icon = { Icon(Icons.Default.VerifiedUser, contentDescription = "1:1 核验") },
                    label = { Text("1:1 核验") }
                )
                NavigationBarItem(
                    selected = currentTab == 1,
                    onClick = { currentTab = 1 },
                    icon = { Icon(Icons.Default.PersonAdd, contentDescription = "人脸录入") },
                    label = { Text("人脸录入") }
                )
                NavigationBarItem(
                    selected = currentTab == 2,
                    onClick = { currentTab = 2 },
                    icon = { Icon(Icons.Default.Group, contentDescription = "底库管理") },
                    label = { Text("底库管理") }
                )
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            when {
                engineError != null -> {
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Text(
                            text = "❌ $engineError",
                            color = MaterialTheme.colorScheme.error,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }

                !hasCameraPermission -> {
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Text("请授予相机权限以使用人脸识别功能", fontSize = 16.sp)
                        Spacer(modifier = Modifier.height(16.dp))
                        Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                            Text("授予相机权限")
                        }
                    }
                }

                !isEngineReady -> {
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(24.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        CircularProgressIndicator()
                        Spacer(modifier = Modifier.height(16.dp))
                        Text("正在加载 NCNN 离线推理模型...", fontSize = 15.sp)
                    }
                }

                else -> {
                    when (currentTab) {
                        0 -> VerificationScreen(repository = repository)
                        1 -> EnrollmentScreen(repository = repository)
                        2 -> UserListScreen(repository = repository)
                    }
                }
            }
        }
    }
}
