#include "FaceRecognizer.h"
#include <cmath>
#include <cpu.h>

FaceRecognizer::FaceRecognizer() = default;

FaceRecognizer::~FaceRecognizer() {
    net.clear();
}

int FaceRecognizer::init(AAssetManager *mgr, bool use_gpu) {
    net.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(ncnn::get_big_cpu_count());

    net.opt = ncnn::Option();
#if NCNN_VULKAN
    net.opt.use_vulkan_compute = use_gpu;
#endif
    net.opt.num_threads = ncnn::get_big_cpu_count();

    int ret_param = net.load_param(mgr, "mobilefacenet.param");
    int ret_model = net.load_model(mgr, "mobilefacenet.bin");

    if (ret_param != 0 || ret_model != 0) {
        return -1;
    }
    return 0;
}

int FaceRecognizer::extractFeature(const unsigned char *aligned_rgb_112, std::vector<float> &feature) {
    feature.clear();
    ncnn::Mat in = ncnn::Mat::from_pixels(aligned_rgb_112, ncnn::Mat::PIXEL_RGB, 112, 112);

    ncnn::Extractor ex = net.create_extractor();
    ex.input("data", in);

    ncnn::Mat out;
    ex.extract("fc1", out);

    if (out.empty()) {
        return -1;
    }

    int dim = out.w;
    feature.resize(dim);

    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        feature[i] = out[i];
        sum_sq += out[i] * out[i];
    }

    float norm = std::sqrt(sum_sq);
    if (norm > 1e-6f) {
        for (int i = 0; i < dim; i++) {
            feature[i] /= norm;
        }
    }

    return 0;
}

float FaceRecognizer::calculateSimilarity(const std::vector<float> &f1, const std::vector<float> &f2) {
    if (f1.empty() || f2.empty() || f1.size() != f2.size()) {
        return 0.0f;
    }

    float dot = 0.0f;
    for (size_t i = 0; i < f1.size(); i++) {
        dot += f1[i] * f2[i];
    }

    // Similarity clamped to [0.0, 1.0] or [-1.0, 1.0]
    return std::max(0.0f, std::min(1.0f, dot));
}
