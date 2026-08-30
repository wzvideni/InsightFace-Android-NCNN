#ifndef FACE_ALIGNMENT_H
#define FACE_ALIGNMENT_H

#include "FaceDetector.h"
#include <algorithm>
#include <array>
#include <cmath>

class FaceAlignment {
public:
    FaceAlignment() = delete;

    static void alignFace112(const unsigned char* src_rgb, int src_w, int src_h,
                             const FacePoint landmarks[5], unsigned char* out_rgb_112)
    {
        if (src_rgb == nullptr || landmarks == nullptr || out_rgb_112 == nullptr || src_w <= 0 || src_h <= 0) {
            return;
        }

        // InsightFace 112x112 reference landmarks
        constexpr std::array<std::array<float, 2>, 5> dst = {{
            {38.2946f, 51.6963f}, // left eye
            {73.5318f, 51.5014f}, // right eye
            {56.0252f, 71.7366f}, // nose
            {41.5493f, 92.3655f}, // left mouth
            {70.7299f, 92.2041f}, // right mouth
        }};

        float M00 = 0.0f;
        float M02 = 0.0f;
        float M03 = 0.0f;
        float r0 = 0.0f;
        float r1 = 0.0f;
        float r2 = 0.0f;
        float r3 = 0.0f;

        for (size_t i = 0; i < 5; ++i) {
            float u = dst[i][0];
            float v = dst[i][1];
            float x = landmarks[i].x;
            float y = landmarks[i].y;

            M00 += ((u * u) + (v * v));
            M02 += u;
            M03 += v;

            r0 += ((u * x) + (v * y));
            r1 += ((v * x) - (u * y));
            r2 += x;
            r3 += y;
        }

        float K = M00 - (((M02 * M02) + (M03 * M03)) / 5.0f);
        float a = 1.0f;
        float b = 0.0f;
        float c = 0.0f;
        float d = 0.0f;

        if (std::abs(K) > 1e-6f) {
            a = (r0 - (((M02 * r2) + (M03 * r3)) / 5.0f)) / K;
            b = (r1 - (((M03 * r2) - (M02 * r3)) / 5.0f)) / K;
            c = (r2 - (M02 * a) - (M03 * b)) / 5.0f;
            d = ((r3 - (M03 * a)) + (M02 * b)) / 5.0f;
        }

        for (int v = 0; v < 112; ++v) {
            for (int u = 0; u < 112; ++u) {
                float sx = (a * static_cast<float>(u)) + (b * static_cast<float>(v)) + c;
                float sy = (-b * static_cast<float>(u)) + (a * static_cast<float>(v)) + d;

                // Bilinear sample clamp
                sx = std::clamp(sx, 0.0f, static_cast<float>(src_w) - 1.001f);
                sy = std::clamp(sy, 0.0f, static_cast<float>(src_h) - 1.001f);

                int x0 = static_cast<int>(sx);
                int y0 = static_cast<int>(sy);
                int x1 = x0 + 1;
                int y1 = y0 + 1;

                float fx = sx - static_cast<float>(x0);
                float fy = sy - static_cast<float>(y0);

                float w00 = (1.0f - fx) * (1.0f - fy);
                float w01 = fx * (1.0f - fy);
                float w10 = (1.0f - fx) * fy;
                float w11 = fx * fy;

                const unsigned char* p00 = src_rgb + (((y0 * src_w) + x0) * 3);
                const unsigned char* p01 = src_rgb + (((y0 * src_w) + x1) * 3);
                const unsigned char* p10 = src_rgb + (((y1 * src_w) + x0) * 3);
                const unsigned char* p11 = src_rgb + (((y1 * src_w) + x1) * 3);

                unsigned char* out_pixel = out_rgb_112 + (((v * 112) + u) * 3);
                float val_r = (static_cast<float>(p00[0]) * w00) +
                              (static_cast<float>(p01[0]) * w01) +
                              (static_cast<float>(p10[0]) * w10) +
                              (static_cast<float>(p11[0]) * w11);
                float val_g = (static_cast<float>(p00[1]) * w00) +
                              (static_cast<float>(p01[1]) * w01) +
                              (static_cast<float>(p10[1]) * w10) +
                              (static_cast<float>(p11[1]) * w11);
                float val_b = (static_cast<float>(p00[2]) * w00) +
                              (static_cast<float>(p01[2]) * w01) +
                              (static_cast<float>(p10[2]) * w10) +
                              (static_cast<float>(p11[2]) * w11);

                out_pixel[0] = static_cast<unsigned char>(std::clamp(val_r, 0.0f, 255.0f));
                out_pixel[1] = static_cast<unsigned char>(std::clamp(val_g, 0.0f, 255.0f));
                out_pixel[2] = static_cast<unsigned char>(std::clamp(val_b, 0.0f, 255.0f));
            }
        }
    }
};

#endif // FACE_ALIGNMENT_H
