package com.wzvideni.facerecognition.face

import android.content.Context
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.util.Log

object FaceEngine {
    private const val TAG = "FaceEngine"
    private var isInitialized = false

    init {
        try {
            System.loadLibrary("facerecognition")
            Log.i(TAG, "Native library 'facerecognition' loaded successfully")
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Failed to load native library 'facerecognition'", e)
        }
    }

    fun init(context: Context): Boolean {
        if (isInitialized) return true
        val success = nativeInit(context.assets)
        isInitialized = success
        return success
    }

    fun isReady(): Boolean = isInitialized

    fun detect(bitmap: Bitmap, scoreThreshold: Float = 0.5f, nmsThreshold: Float = 0.45f): List<FaceInfo> {
        if (!isInitialized) return emptyList()
        val array = nativeDetect(bitmap, scoreThreshold, nmsThreshold)
        return array?.toList() ?: emptyList()
    }

    fun extractFeature(bitmap: Bitmap, landmarks: FloatArray): FloatArray? {
        if (!isInitialized) return null
        return nativeExtractFeature(bitmap, landmarks)
    }

    fun alignFace(srcBitmap: Bitmap, landmarks: FloatArray): Bitmap? {
        if (!isInitialized) return null
        val dstBitmap = Bitmap.createBitmap(112, 112, Bitmap.Config.ARGB_8888)
        val success = nativeAlignFace(srcBitmap, landmarks, dstBitmap)
        return if (success) dstBitmap else null
    }

    fun compare(feature1: FloatArray, feature2: FloatArray): Float {
        if (!isInitialized) return 0.0f
        return nativeCompare(feature1, feature2)
    }

    fun release() {
        if (isInitialized) {
            nativeRelease()
            isInitialized = false
        }
    }

    private external fun nativeInit(assetManager: AssetManager): Boolean
    private external fun nativeDetect(bitmap: Bitmap, scoreThreshold: Float, nmsThreshold: Float): Array<FaceInfo>?
    private external fun nativeExtractFeature(bitmap: Bitmap, landmarks: FloatArray): FloatArray?
    private external fun nativeAlignFace(srcBitmap: Bitmap, landmarks: FloatArray, dstBitmap: Bitmap): Boolean
    private external fun nativeCompare(feature1: FloatArray, feature2: FloatArray): Float
    private external fun nativeRelease()
}
