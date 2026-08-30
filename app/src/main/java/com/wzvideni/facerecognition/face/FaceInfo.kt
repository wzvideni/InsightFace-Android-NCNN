package com.wzvideni.facerecognition.face

data class FaceInfo(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val landmarks: FloatArray
) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as FaceInfo
        if (left != other.left) return false
        if (top != other.top) return false
        if (right != other.right) return false
        if (bottom != other.bottom) return false
        if (score != other.score) return false
        if (!landmarks.contentEquals(other.landmarks)) return false

        return true
    }

    override fun hashCode(): Int {
        var result = left.hashCode()
        result = 31 * result + top.hashCode()
        result = 31 * result + right.hashCode()
        result = 31 * result + bottom.hashCode()
        result = 31 * result + score.hashCode()
        result = 31 * result + landmarks.contentHashCode()
        return result
    }
}
