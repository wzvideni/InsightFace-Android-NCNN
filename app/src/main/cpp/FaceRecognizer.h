#ifndef FACE_RECOGNIZER_H
#define FACE_RECOGNIZER_H

#include <android/asset_manager.h>
#include <vector>
#include <net.h>

class FaceRecognizer {
public:
    FaceRecognizer();
    ~FaceRecognizer();

    FaceRecognizer(const FaceRecognizer&) = delete;
    FaceRecognizer& operator=(const FaceRecognizer&) = delete;
    FaceRecognizer(FaceRecognizer&&) = delete;
    FaceRecognizer& operator=(FaceRecognizer&&) = delete;

    int init(AAssetManager* mgr, bool use_gpu = false);
    int extractFeature(const unsigned char* aligned_rgb_112, std::vector<float>& feature);
    static float calculateSimilarity(const std::vector<float>& f1, const std::vector<float>& f2);

private:
    ncnn::Net net;
};

#endif // FACE_RECOGNIZER_H
