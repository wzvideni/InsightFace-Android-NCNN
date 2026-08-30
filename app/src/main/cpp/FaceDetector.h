#ifndef FACE_DETECTOR_H
#define FACE_DETECTOR_H

#include <android/asset_manager.h>
#include <vector>
#include <net.h>

struct FacePoint {
    float x;
    float y;
};

struct FaceRect {
    float left;
    float top;
    float right;
    float bottom;
};

struct FaceBox {
    FaceRect rect;
    float score;
    FacePoint landmarks[5]; // 0: left eye, 1: right eye, 2: nose, 3: left mouth, 4: right mouth
};

class FaceDetector {
public:
    FaceDetector();
    ~FaceDetector();

    int init(AAssetManager* mgr, bool use_gpu = false);
    int detect(const unsigned char* rgb_data, int width, int height, std::vector<FaceBox>& faceboxes, float prob_threshold = 0.5f, float nms_threshold = 0.45f);

private:
    ncnn::Net scrfd;
    bool has_kps;
};

#endif // FACE_DETECTOR_H
