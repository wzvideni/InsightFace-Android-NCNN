#ifndef FACE_ALIGNMENT_H
#define FACE_ALIGNMENT_H

#include "FaceDetector.h"
#include <vector>
#include <algorithm>
#include <cmath>

class FaceAlignment {
public:
    static inline void alignFace112(const unsigned char* src_rgb, int src_w, int src_h,
                                    const FacePoint landmarks[5], unsigned char* out_rgb_112)
    {
        // InsightFace 112x112 reference landmarks
        const float dst[5][2] = {
            {38.2946f, 51.6963f}, // left eye
            {73.5318f, 51.5014f}, // right eye
            {56.0252f, 71.7366f}, // nose
            {41.5493f, 92.3655f}, // left mouth
            {70.7299f, 92.2041f}  // right mouth
        };

        float M00 = 0, M02 = 0, M03 = 0;
        float r0 = 0, r1 = 0, r2 = 0, r3 = 0;

        for (int i = 0; i < 5; i++) {
            float u = dst[i][0];
            float v = dst[i][1];
            float x = landmarks[i].x;
            float y = landmarks[i].y;

            M00 += (u * u + v * v);
            M02 += u;
            M03 += v;

            r0 += (u * x + v * y);
            r1 += (v * x - u * y);
            r2 += x;
            r3 += y;
        }

        float K = M00 - (M02 * M02 + M03 * M03) / 5.0f;
        float a = 1.0f, b = 0.0f, c = 0.0f, d = 0.0f;

        if (std::abs(K) > 1e-6f) {
            a = (r0 - (M02 * r2 + M03 * r3) / 5.0f) / K;
            b = (r1 - (M03 * r2 - M02 * r3) / 5.0f) / K;
            c = (r2 - M02 * a - M03 * b) / 5.0f;
            d = (r3 - M03 * a + M02 * b) / 5.0f;
        }

        for (int v = 0; v < 112; v++) {
            for (int u = 0; u < 112; u++) {
                float sx = a * (float)u + b * (float)v + c;
                float sy = -b * (float)u + a * (float)v + d;

                // Bilinear sample
                if (sx < 0.0f) sx = 0.0f;
                if (sy < 0.0f) sy = 0.0f;
                if (sx > (float)src_w - 1.001f) sx = (float)src_w - 1.001f;
                if (sy > (float)src_h - 1.001f) sy = (float)src_h - 1.001f;

                int x0 = (int)sx;
                int y0 = (int)sy;
                int x1 = x0 + 1;
                int y1 = y0 + 1;

                float fx = sx - (float)x0;
                float fy = sy - (float)y0;

                float w00 = (1.0f - fx) * (1.0f - fy);
                float w01 = fx * (1.0f - fy);
                float w10 = (1.0f - fx) * fy;
                float w11 = fx * fy;

                const unsigned char* p00 = src_rgb + (y0 * src_w + x0) * 3;
                const unsigned char* p01 = src_rgb + (y0 * src_w + x1) * 3;
                const unsigned char* p10 = src_rgb + (y1 * src_w + x0) * 3;
                const unsigned char* p11 = src_rgb + (y1 * src_w + x1) * 3;

                unsigned char* out_pixel = out_rgb_112 + (v * 112 + u) * 3;
                for (int ch = 0; ch < 3; ch++) {
                    float val = p00[ch] * w00 + p01[ch] * w01 + p10[ch] * w10 + p11[ch] * w11;
                    out_pixel[ch] = (unsigned char)std::min(255.0f, std::max(0.0f, val));
                }
            }
        }
    }
};

#endif // FACE_ALIGNMENT_H
