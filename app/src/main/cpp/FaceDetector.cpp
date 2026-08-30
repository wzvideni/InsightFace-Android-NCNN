#include "FaceDetector.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cpu.h>

static inline float intersection_area(const FaceBox& a, const FaceBox& b)
{
    float x1 = std::max(a.rect.left, b.rect.left);
    float y1 = std::max(a.rect.top, b.rect.top);
    float x2 = std::min(a.rect.right, b.rect.right);
    float y2 = std::min(a.rect.bottom, b.rect.bottom);
    if (x1 >= x2 || y1 >= y2)
        return 0.0f;
    return (x2 - x1) * (y2 - y1);
}

static inline float box_area(const FaceBox& a)
{
    return std::max(0.0f, a.rect.right - a.rect.left) * std::max(0.0f, a.rect.bottom - a.rect.top);
}

static void qsort_descent_inplace(std::vector<FaceBox>& faceboxes, int left, int right)
{
    int i = left;
    int j = right;
    float p = faceboxes[(left + right) / 2].score;

    while (i <= j)
    {
        while (faceboxes[i].score > p)
            i++;

        while (faceboxes[j].score < p)
            j--;

        if (i <= j)
        {
            std::swap(faceboxes[i], faceboxes[j]);
            i++;
            j--;
        }
    }

    if (left < j) qsort_descent_inplace(faceboxes, left, j);
    if (i < right) qsort_descent_inplace(faceboxes, i, right);
}

static void nms_sorted_bboxes(const std::vector<FaceBox>& faceboxes, std::vector<int>& picked, float nms_threshold)
{
    picked.clear();
    const int n = (int)faceboxes.size();

    std::vector<float> areas(n);
    for (int i = 0; i < n; i++)
    {
        areas[i] = box_area(faceboxes[i]);
    }

    for (int i = 0; i < n; i++)
    {
        const FaceBox& a = faceboxes[i];
        int keep = 1;
        for (int j = 0; j < (int)picked.size(); j++)
        {
            const FaceBox& b = faceboxes[picked[j]];
            float inter_area = intersection_area(a, b);
            float union_area = areas[i] + areas[picked[j]] - inter_area;
            if (union_area > 0.0f && (inter_area / union_area > nms_threshold))
            {
                keep = 0;
                break;
            }
        }
        if (keep)
            picked.push_back(i);
    }
}

static ncnn::Mat generate_anchors(int base_size, const ncnn::Mat& ratios, const ncnn::Mat& scales)
{
    int num_ratio = ratios.w;
    int num_scale = scales.w;

    ncnn::Mat anchors;
    anchors.create(4, num_ratio * num_scale);

    const float cx = 0;
    const float cy = 0;

    for (int i = 0; i < num_ratio; i++)
    {
        float ar = ratios[i];
        int r_w = (int)std::round(base_size / std::sqrt(ar));
        int r_h = (int)std::round(r_w * ar);

        for (int j = 0; j < num_scale; j++)
        {
            float scale = scales[j];
            float rs_w = r_w * scale;
            float rs_h = r_h * scale;

            float* anchor = anchors.row(i * num_scale + j);
            anchor[0] = cx - rs_w * 0.5f;
            anchor[1] = cy - rs_h * 0.5f;
            anchor[2] = cx + rs_w * 0.5f;
            anchor[3] = cy + rs_h * 0.5f;
        }
    }
    return anchors;
}

static void generate_proposals(const ncnn::Mat& anchors, int feat_stride, const ncnn::Mat& score_blob,
                               const ncnn::Mat& bbox_blob, const ncnn::Mat& kps_blob, float prob_threshold,
                               std::vector<FaceBox>& faceboxes)
{
    int w = score_blob.w;
    int h = score_blob.h;
    const int num_anchors = anchors.h;

    for (int q = 0; q < num_anchors; q++)
    {
        const float* anchor = anchors.row(q);
        const ncnn::Mat score = score_blob.channel(q);
        const ncnn::Mat bbox = bbox_blob.channel_range(q * 4, 4);

        float anchor_y = anchor[1];
        float anchor_w = anchor[2] - anchor[0];
        float anchor_h = anchor[3] - anchor[1];

        for (int i = 0; i < h; i++)
        {
            float anchor_x = anchor[0];
            for (int j = 0; j < w; j++)
            {
                int index = i * w + j;
                float prob = score[index];
                if (prob >= prob_threshold)
                {
                    float dx = bbox.channel(0)[index] * feat_stride;
                    float dy = bbox.channel(1)[index] * feat_stride;
                    float dw = bbox.channel(2)[index] * feat_stride;
                    float dh = bbox.channel(3)[index] * feat_stride;

                    float cx = anchor_x + anchor_w * 0.5f;
                    float cy = anchor_y + anchor_h * 0.5f;

                    float x0 = cx - dx;
                    float y0 = cy - dy;
                    float x1 = cx + dw;
                    float y1 = cy + dh;

                    FaceBox obj;
                    obj.rect.left = x0;
                    obj.rect.top = y0;
                    obj.rect.right = x1;
                    obj.rect.bottom = y1;
                    obj.score = prob;

                    if (!kps_blob.empty())
                    {
                        const ncnn::Mat kps = kps_blob.channel_range(q * 10, 10);
                        for (int k = 0; k < 5; k++)
                        {
                            obj.landmarks[k].x = cx + kps.channel(k * 2)[index] * feat_stride;
                            obj.landmarks[k].y = cy + kps.channel(k * 2 + 1)[index] * feat_stride;
                        }
                    }

                    faceboxes.push_back(obj);
                }
                anchor_x += feat_stride;
            }
            anchor_y += feat_stride;
        }
    }
}

FaceDetector::FaceDetector() : has_kps(true)
{
}

FaceDetector::~FaceDetector()
{
    scrfd.clear();
}

int FaceDetector::init(AAssetManager* mgr, bool use_gpu)
{
    scrfd.clear();
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(ncnn::get_big_cpu_count());

    scrfd.opt = ncnn::Option();
#if NCNN_VULKAN
    scrfd.opt.use_vulkan_compute = use_gpu;
#endif
    scrfd.opt.num_threads = ncnn::get_big_cpu_count();

    int ret_param = scrfd.load_param(mgr, "scrfd_500m_kps-opt2.param");
    int ret_model = scrfd.load_model(mgr, "scrfd_500m_kps-opt2.bin");

    if (ret_param != 0 || ret_model != 0)
    {
        return -1;
    }
    has_kps = true;
    return 0;
}

int FaceDetector::detect(const unsigned char* rgb_data, int width, int height,
                         std::vector<FaceBox>& faceboxes, float prob_threshold, float nms_threshold)
{
    faceboxes.clear();
    const int target_size = 640;

    int w = width;
    int h = height;
    float scale = 1.0f;
    if (w > h)
    {
        scale = (float)target_size / w;
        w = target_size;
        h = (int)(h * scale);
    }
    else
    {
        scale = (float)target_size / h;
        h = target_size;
        w = (int)(w * scale);
    }

    ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgb_data, ncnn::Mat::PIXEL_RGB, width, height, w, h);

    int wpad = (w + 31) / 32 * 32 - w;
    int hpad = (h + 31) / 32 * 32 - h;
    ncnn::Mat in_pad;
    ncnn::copy_make_border(in, in_pad, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, ncnn::BORDER_CONSTANT, 0.f);

    const float mean_vals[3] = {127.5f, 127.5f, 127.5f};
    const float norm_vals[3] = {1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f};
    in_pad.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = scrfd.create_extractor();
    ex.input("input.1", in_pad);

    std::vector<FaceBox> proposals;

    int strides[3] = {8, 16, 32};
    int base_sizes[3] = {16, 64, 256};
    const char* score_names[3] = {"score_8", "score_16", "score_32"};
    const char* bbox_names[3] = {"bbox_8", "bbox_16", "bbox_32"};
    const char* kps_names[3] = {"kps_8", "kps_16", "kps_32"};

    ncnn::Mat ratios(1);
    ratios[0] = 1.0f;
    ncnn::Mat scales(2);
    scales[0] = 1.0f;
    scales[1] = 2.0f;

    for (int s = 0; s < 3; s++)
    {
        ncnn::Mat score_blob, bbox_blob, kps_blob;
        ex.extract(score_names[s], score_blob);
        ex.extract(bbox_names[s], bbox_blob);
        if (has_kps)
            ex.extract(kps_names[s], kps_blob);

        ncnn::Mat anchors = generate_anchors(base_sizes[s], ratios, scales);
        generate_proposals(anchors, strides[s], score_blob, bbox_blob, kps_blob, prob_threshold, proposals);
    }

    if (proposals.empty())
        return 0;

    qsort_descent_inplace(proposals, 0, (int)proposals.size() - 1);

    std::vector<int> picked;
    nms_sorted_bboxes(proposals, picked, nms_threshold);

    float pad_x = wpad / 2.0f;
    float pad_y = hpad / 2.0f;

    for (int idx : picked)
    {
        FaceBox box = proposals[idx];
        float x0 = (box.rect.left - pad_x) / scale;
        float y0 = (box.rect.top - pad_y) / scale;
        float x1 = (box.rect.right - pad_x) / scale;
        float y1 = (box.rect.bottom - pad_y) / scale;

        box.rect.left = std::max(0.0f, std::min(x0, (float)width - 1.0f));
        box.rect.top = std::max(0.0f, std::min(y0, (float)height - 1.0f));
        box.rect.right = std::max(0.0f, std::min(x1, (float)width - 1.0f));
        box.rect.bottom = std::max(0.0f, std::min(y1, (float)height - 1.0f));

        for (int k = 0; k < 5; k++)
        {
            float kx = (box.landmarks[k].x - pad_x) / scale;
            float ky = (box.landmarks[k].y - pad_y) / scale;
            box.landmarks[k].x = std::max(0.0f, std::min(kx, (float)width - 1.0f));
            box.landmarks[k].y = std::max(0.0f, std::min(ky, (float)height - 1.0f));
        }

        faceboxes.push_back(box);
    }

    return 0;
}
