#include <jni.h>
#include <string>
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <vector>
#include <memory>

#include "FaceDetector.h"
#include "FaceRecognizer.h"
#include "FaceAlignment.h"

constexpr const char* TAG = "FaceRecognitionNCNN";
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

std::unique_ptr<FaceDetector> g_detector;
std::unique_ptr<FaceRecognizer> g_recognizer;

bool bitmapToRgb(JNIEnv* env, jobject bitmap, std::vector<unsigned char>& rgb_data, int& width, int& height)
{
    if (bitmap == nullptr) {
        LOGE("Bitmap is null");
        return false;
    }

    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) < 0) {
        LOGE("Failed to get bitmap info");
        return false;
    }

    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        LOGE("Unsupported bitmap format: %d, expected RGBA_8888", info.format);
        return false;
    }

    width = static_cast<int>(info.width);
    height = static_cast<int>(info.height);
    if (width <= 0 || height <= 0) {
        LOGE("Invalid bitmap dimensions: %dx%d", width, height);
        return false;
    }

    rgb_data.resize((static_cast<size_t>(width) * static_cast<size_t>(height)) * 3);

    void* pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) < 0 || pixels == nullptr) {
        LOGE("Failed to lock bitmap pixels");
        return false;
    }

    const auto* rgba = static_cast<const unsigned char*>(pixels);
    for (int y = 0; y < height; ++y) {
        const unsigned char* row_rgba = rgba + (y * info.stride);
        unsigned char* row_rgb = rgb_data.data() + (y * width * 3);
        for (int x = 0; x < width; ++x) {
            row_rgb[(x * 3) + 0] = row_rgba[(x * 4) + 0]; // R
            row_rgb[(x * 3) + 1] = row_rgba[(x * 4) + 1]; // G
            row_rgb[(x * 3) + 2] = row_rgba[(x * 4) + 2]; // B
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeInit(
    JNIEnv* env,
    jobject /* thiz */,
    jobject assetManager)
{
    if (assetManager == nullptr) {
        LOGE("AssetManager is null");
        return JNI_FALSE;
    }

    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (mgr == nullptr) {
        LOGE("Failed to get native AssetManager");
        return JNI_FALSE;
    }

    g_detector = std::make_unique<FaceDetector>();
    if (g_detector->init(mgr, false) != 0) {
        LOGE("Failed to init FaceDetector");
        return JNI_FALSE;
    }

    g_recognizer = std::make_unique<FaceRecognizer>();
    if (g_recognizer->init(mgr, false) != 0) {
        LOGE("Failed to init FaceRecognizer");
        return JNI_FALSE;
    }

    LOGD("FaceEngine nativeInit success");
    return JNI_TRUE;
}

extern "C" JNIEXPORT jobjectArray JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeDetect(
    JNIEnv* env,
    jobject /* thiz */,
    jobject bitmap,
    jfloat scoreThresh,
    jfloat nmsThresh)
{
    if (!g_detector) {
        LOGE("Detector is not initialized");
        return nullptr;
    }

    if (bitmap == nullptr) {
        LOGE("Bitmap is null");
        return nullptr;
    }

    std::vector<unsigned char> rgb_data;
    int width = 0;
    int height = 0;
    if (!bitmapToRgb(env, bitmap, rgb_data, width, height)) {
        return nullptr;
    }

    std::vector<FaceBox> faceboxes;
    g_detector->detect(rgb_data.data(), width, height, faceboxes, scoreThresh, nmsThresh);

    jclass faceInfoClass = env->FindClass("com/wzvideni/facerecognition/face/FaceInfo");
    if (faceInfoClass == nullptr) {
        LOGE("Cannot find class com/wzvideni/facerecognition/face/FaceInfo");
        return nullptr;
    }

    jmethodID constructor = env->GetMethodID(faceInfoClass, "<init>", "(FFFFF[F)V");
    if (constructor == nullptr) {
        LOGE("Cannot find constructor for FaceInfo");
        env->DeleteLocalRef(faceInfoClass);
        return nullptr;
    }

    const auto boxCount = static_cast<jsize>(faceboxes.size());
    jobjectArray resultArray = env->NewObjectArray(boxCount, faceInfoClass, nullptr);
    for (jsize i = 0; i < boxCount; ++i) {
        const FaceBox& box = faceboxes[static_cast<size_t>(i)];

        jfloatArray landmarksArray = env->NewFloatArray(10);
        float kps[10];
        for (int k = 0; k < 5; ++k) {
            kps[k * 2] = box.landmarks[k].x;
            kps[(k * 2) + 1] = box.landmarks[k].y;
        }
        env->SetFloatArrayRegion(landmarksArray, 0, 10, kps);

        jobject faceObj = env->NewObject(
            faceInfoClass,
            constructor,
            box.rect.left,
            box.rect.top,
            box.rect.right,
            box.rect.bottom,
            box.score,
            landmarksArray
        );

        env->SetObjectArrayElement(resultArray, i, faceObj);
        env->DeleteLocalRef(landmarksArray);
        env->DeleteLocalRef(faceObj);
    }

    env->DeleteLocalRef(faceInfoClass);
    return resultArray;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeExtractFeature(
    JNIEnv* env,
    jobject /* thiz */,
    jobject bitmap,
    jfloatArray landmarks)
{
    if (!g_recognizer) {
        LOGE("Recognizer is not initialized");
        return nullptr;
    }

    if (bitmap == nullptr || landmarks == nullptr) {
        LOGE("Bitmap or landmarks array is null");
        return nullptr;
    }

    jsize len = env->GetArrayLength(landmarks);
    if (len < 10) {
        LOGE("Landmarks length must be at least 10");
        return nullptr;
    }

    jfloat* kps_ptr = env->GetFloatArrayElements(landmarks, nullptr);
    if (kps_ptr == nullptr) {
        LOGE("Failed to get landmarks elements");
        return nullptr;
    }

    FacePoint pts[5];
    for (int i = 0; i < 5; ++i) {
        pts[i].x = kps_ptr[i * 2];
        pts[i].y = kps_ptr[(i * 2) + 1];
    }
    env->ReleaseFloatArrayElements(landmarks, kps_ptr, JNI_ABORT);

    std::vector<unsigned char> rgb_data;
    int width = 0;
    int height = 0;
    if (!bitmapToRgb(env, bitmap, rgb_data, width, height)) {
        return nullptr;
    }

    std::vector<unsigned char> aligned_rgb((112 * 112) * 3);
    FaceAlignment::alignFace112(rgb_data.data(), width, height, pts, aligned_rgb.data());

    std::vector<float> feature;
    if (g_recognizer->extractFeature(aligned_rgb.data(), feature) != 0) {
        LOGE("Failed to extract feature");
        return nullptr;
    }

    const auto featSize = static_cast<jsize>(feature.size());
    jfloatArray resultArray = env->NewFloatArray(featSize);
    env->SetFloatArrayRegion(resultArray, 0, featSize, feature.data());
    return resultArray;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeAlignFace(
    JNIEnv* env,
    jobject /* thiz */,
    jobject srcBitmap,
    jfloatArray landmarks,
    jobject dstBitmap)
{
    if (srcBitmap == nullptr || dstBitmap == nullptr || landmarks == nullptr) {
        return JNI_FALSE;
    }

    jsize len = env->GetArrayLength(landmarks);
    if (len < 10) {
        return JNI_FALSE;
    }

    jfloat* kps_ptr = env->GetFloatArrayElements(landmarks, nullptr);
    if (kps_ptr == nullptr) {
        return JNI_FALSE;
    }

    FacePoint pts[5];
    for (int i = 0; i < 5; ++i) {
        pts[i].x = kps_ptr[i * 2];
        pts[i].y = kps_ptr[(i * 2) + 1];
    }
    env->ReleaseFloatArrayElements(landmarks, kps_ptr, JNI_ABORT);

    std::vector<unsigned char> src_rgb;
    int width = 0;
    int height = 0;
    if (!bitmapToRgb(env, srcBitmap, src_rgb, width, height)) {
        return JNI_FALSE;
    }

    std::vector<unsigned char> aligned_rgb((112 * 112) * 3);
    FaceAlignment::alignFace112(src_rgb.data(), width, height, pts, aligned_rgb.data());

    AndroidBitmapInfo dstInfo;
    if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) < 0 || dstInfo.width != 112 || dstInfo.height != 112) {
        return JNI_FALSE;
    }

    void* dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) < 0 || dstPixels == nullptr) {
        return JNI_FALSE;
    }

    auto* rgba = static_cast<unsigned char*>(dstPixels);
    for (int y = 0; y < 112; ++y) {
        unsigned char* row_rgba = rgba + (y * dstInfo.stride);
        const unsigned char* row_rgb = aligned_rgb.data() + (y * 112 * 3);
        for (int x = 0; x < 112; ++x) {
            row_rgba[(x * 4) + 0] = row_rgb[(x * 3) + 0]; // R
            row_rgba[(x * 4) + 1] = row_rgb[(x * 3) + 1]; // G
            row_rgba[(x * 4) + 2] = row_rgb[(x * 3) + 2]; // B
            row_rgba[(x * 4) + 3] = 255;                // A
        }
    }

    AndroidBitmap_unlockPixels(env, dstBitmap);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jfloat JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeCompare(
    JNIEnv* env,
    jobject /* thiz */,
    jfloatArray feature1,
    jfloatArray feature2)
{
    if (feature1 == nullptr || feature2 == nullptr) {
        return 0.0f;
    }

    jsize len1 = env->GetArrayLength(feature1);
    jsize len2 = env->GetArrayLength(feature2);
    if (len1 != len2 || len1 == 0) {
        return 0.0f;
    }

    jfloat* f1_ptr = env->GetFloatArrayElements(feature1, nullptr);
    jfloat* f2_ptr = env->GetFloatArrayElements(feature2, nullptr);

    if (f1_ptr == nullptr || f2_ptr == nullptr) {
        if (f1_ptr != nullptr) {
            env->ReleaseFloatArrayElements(feature1, f1_ptr, JNI_ABORT);
        }
        if (f2_ptr != nullptr) {
            env->ReleaseFloatArrayElements(feature2, f2_ptr, JNI_ABORT);
        }
        return 0.0f;
    }

    std::vector<float> v1(f1_ptr, f1_ptr + len1);
    std::vector<float> v2(f2_ptr, f2_ptr + len2);

    env->ReleaseFloatArrayElements(feature1, f1_ptr, JNI_ABORT);
    env->ReleaseFloatArrayElements(feature2, f2_ptr, JNI_ABORT);

    return FaceRecognizer::calculateSimilarity(v1, v2);
}

extern "C" JNIEXPORT void JNICALL
Java_com_wzvideni_facerecognition_face_FaceEngine_nativeRelease(
    JNIEnv* /* env */,
    jobject /* thiz */)
{
    g_detector.reset();
    g_recognizer.reset();
}
