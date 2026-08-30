#ifndef FACE_DETECTOR_H
#define FACE_DETECTOR_H

#include <android/asset_manager.h>
#include <vector>
#include <net.h>

struct FacePoint {
    float x = 0.0f;
    float y = 0.0f;
};

struct FaceRect {
    float left = 0.0f;
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
};

struct FaceBox {
    FaceRect rect{};
    float score = 0.0f;
    FacePoint landmarks[5]{}; // 0: left eye, 1: right eye, 2: nose, 3: left mouth, 4: right mouth
};

class FaceDetector {
public:
    FaceDetector();
    ~FaceDetector();

    FaceDetector(const FaceDetector&) = delete;
    FaceDetector& operator=(const FaceDetector&) = delete;
    FaceDetector(FaceDetector&&) = delete;
    FaceDetector& operator=(FaceDetector&&) = delete;

    int init(AAssetManager* mgr, bool use_gpu = false);
    int detect(const unsigned char* rgb_data, int width, int height,
               std::vector<FaceBox>& faceboxes, float prob_threshold = 0.5f, float nms_threshold = 0.45f);

private:
    ncnn::Net scrfd;
    bool has_kps = true;
};

#endif // FACE_DETECTOR_H
