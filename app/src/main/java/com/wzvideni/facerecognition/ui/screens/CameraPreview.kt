package com.wzvideni.facerecognition.ui.screens

import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.wzvideni.facerecognition.face.FaceEngine
import com.wzvideni.facerecognition.face.FaceInfo
import java.util.concurrent.Executors

@Composable
fun CameraPreview(
    modifier: Modifier = Modifier,
    isFrontCamera: Boolean = true,
    boxColor: Color = Color(0xFF00E676),
    onFaceAnalyzed: (bitmap: Bitmap, faces: List<FaceInfo>) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }

    var detectedFaces by remember { mutableStateOf<List<FaceInfo>>(emptyList()) }
    var frameWidth by remember { mutableStateOf(1) }
    var frameHeight by remember { mutableStateOf(1) }

    DisposableEffect(Unit) {
        onDispose {
            cameraExecutor.shutdown()
        }
    }

    Box(modifier = modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }

                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()

                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }

                    val imageAnalysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()

                    imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        try {
                            val rotation = imageProxy.imageInfo.rotationDegrees
                            val rawBitmap = imageProxy.toBitmap()

                            val matrix = Matrix().apply {
                                postRotate(rotation.toFloat())
                                if (isFrontCamera) {
                                    postScale(-1f, 1f, rawBitmap.width / 2f, rawBitmap.height / 2f)
                                }
                            }

                            val processedBitmap = Bitmap.createBitmap(
                                rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
                            )

                            frameWidth = processedBitmap.width
                            frameHeight = processedBitmap.height

                            val faces = FaceEngine.detect(processedBitmap, scoreThreshold = 0.5f)
                            detectedFaces = faces

                            onFaceAnalyzed(processedBitmap, faces)
                        } catch (e: Exception) {
                            Log.e("CameraPreview", "Analysis error", e)
                        } finally {
                            imageProxy.close()
                        }
                    }

                    val cameraSelector = if (isFrontCamera) {
                        CameraSelector.DEFAULT_FRONT_CAMERA
                    } else {
                        CameraSelector.DEFAULT_BACK_CAMERA
                    }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            cameraSelector,
                            preview,
                            imageAnalysis
                        )
                    } catch (exc: Exception) {
                        Log.e("CameraPreview", "Use case binding failed", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // Overlay canvas to draw face boxes and landmarks
        Canvas(modifier = Modifier.fillMaxSize()) {
            val canvasW = size.width
            val canvasH = size.height

            if (frameWidth > 0 && frameHeight > 0) {
                val scale = maxOf(canvasW / frameWidth.toFloat(), canvasH / frameHeight.toFloat())
                val offsetX = (canvasW - frameWidth * scale) / 2f
                val offsetY = (canvasH - frameHeight * scale) / 2f

                for (face in detectedFaces) {
                    val rectLeft = face.left * scale + offsetX
                    val rectTop = face.top * scale + offsetY
                    val rectWidth = face.width * scale
                    val rectHeight = face.height * scale

                    // Draw Face Bounding Box
                    drawRect(
                        color = boxColor,
                        topLeft = Offset(rectLeft, rectTop),
                        size = Size(rectWidth, rectHeight),
                        style = Stroke(width = 4f)
                    )

                    // Draw 5 Landmarks
                    for (k in 0 until 5) {
                        val lx = face.landmarks[k * 2] * scale + offsetX
                        val ly = face.landmarks[k * 2 + 1] * scale + offsetY
                        drawCircle(
                            color = Color.Yellow,
                            radius = 6f,
                            center = Offset(lx, ly)
                        )
                    }
                }
            }
        }
    }
}
