package com.wzvideni.facerecognition.data

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import java.io.ByteArrayOutputStream

data class FaceUser(
    val id: String,
    val name: String,
    val feature: List<Float>,
    val enrolledAt: Long = System.currentTimeMillis(),
    val photoBase64: String? = null
) {
    fun toFeatureArray(): FloatArray = feature.toFloatArray()

    fun getThumbnailBitmap(): Bitmap? {
        if (photoBase64 == null) return null
        return try {
            val bytes = Base64.decode(photoBase64, Base64.DEFAULT)
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } catch (e: Exception) {
            null
        }
    }

    companion object {
        fun bitmapToBase64(bitmap: Bitmap): String {
            val outputStream = ByteArrayOutputStream()
            bitmap.compress(Bitmap.CompressFormat.JPEG, 90, outputStream)
            val bytes = outputStream.toByteArray()
            return Base64.encodeToString(bytes, Base64.NO_WRAP)
        }
    }
}
