# InsightFace-Android-NCNN (离线端侧人脸识别 Android App)

基于 **NCNN + SCRFD + MobileFaceNet** 的 Android 高性能离线人脸识别与 1:1 人脸核验系统。使用现代 **Jetpack Compose (Material 3)** 构建 UI，纯端侧离线计算，无需联网，保护用户生物特征隐私。

---

## 🌟 核心特性

- **纯离线运行**：所有推理与特征比对均在设备端本地完成，零网络请求，保证极高的数据隐私与安全性。
- **高帧率轻量级推理**：基于腾讯 NCNN 前向计算框架，针对 ARM 架构（arm64-v8a、NEON、OpenMP）深度优化。
- **高精度人脸检测与对齐**：使用 SCRFD 500M 算法实时检测人脸并定位 **5 个核心关键点**，结合 InsightFace 标准 112×112 模板进行相似变换（仿射校正拉正）。
- **深度特征提取与比对**：MobileFaceNet 提取 128 维特征向量，采用 L2 归一化余弦相似度进行快速精准的 1:1 / 1:N 比对。
- **现代 Android 技术栈**：Kotlin + Jetpack Compose + CameraX + NDK (C++17) + CMake。

---

## 🧠 算法原理与处理流程

```mermaid
flowchart LR
    A[CameraX 实时帧] --> B[SCRFD 人脸检测]
    B -->|BBox + 5 Landmarks| C[相似变换人脸对齐]
    C -->|112x112 标准正脸| D[MobileFaceNet 特征提取]
    D -->|128维 L2归一化特征| E[余弦相似度比对]
    E -->|比对已注册底库| F[输出识别结果 & 置信度]
```

### 1. 人脸检测与 5 关键点定位（SCRFD）
- **模型**：`scrfd_500m_kps-opt2`（腾讯优图开源的高效人脸检测器）
- **机制**：输入等比缩放至 640×640，多尺度（Stride 8, 16, 32）预测置信度、人脸外接框（BBox）及 **5 大关键点（左眼、右眼、鼻尖、左嘴角、右嘴角）**，经 NMS 过滤输出最终结果。

### 2. 人脸对齐校正（Face Alignment）
- **机制**：利用检测到的 5 个关键点与 InsightFace 标准 112×112 坐标模板（左眼、右眼、鼻尖、左嘴角、右嘴角）通过最小二乘法求解仿射相似变换矩阵，对偏转/倾斜的人脸进行双线性插值旋转与拉正。

### 3. 深度特征提取（MobileFaceNet）
- **模型**：`mobilefacenet`（ArcFace / InsightFace 架构）
- **机制**：将 112×112 标准正脸送入网络，全连接层输出 128 维人脸特征 Embedding，并进行 L2 范数归一化处理。

### 4. 相似度比对（Cosine Similarity）
- **机制**：计算待测特征向量 $\vec{A}$ 与底库向量 $\vec{B}$ 的点积 $\vec{A} \cdot \vec{B}$，输出区间为 $[0.0, 1.0]$ 的余弦相似度分数，判定是否达到预设核验阈值（默认 0.70）。

---

## 📱 功能模块

| 模块 | 功能说明 |
| :--- | :--- |
| **1:1 人脸核验** | 实时摄像头画面预览，动态标注人脸框与 5 关键点，实时与底库中选定用户进行比对并展示置信度与状态 |
| **人脸录入** | 支持调用摄像头拍照或从相册选择图片，自动检测人脸关键点，对齐裁剪 112×112 头像并输入姓名录入底库 |
| **底库管理** | 查看已注册用户列表与头像、删除用户记录、支持任意两名已录入用户的离线相似度测试比对 |

---

## 📂 项目结构

```
InsightFace-Android-NCNN/
├── app/
│   ├── src/main/
│   │   ├── assets/                      # NCNN 模型权重与结构文件
│   │   │   ├── scrfd_500m_kps-opt2.bin  # SCRFD 人脸检测模型权重
│   │   │   ├── scrfd_500m_kps-opt2.param# SCRFD 模型结构
│   │   │   ├── mobilefacenet.bin        # MobileFaceNet 特征提取模型权重
│   │   │   └── mobilefacenet.param      # MobileFaceNet 模型结构
│   │   ├── cpp/                         # C++ Native 算法实现
│   │   │   ├── CMakeLists.txt           # NDK CMake 构建配置
│   │   │   ├── FaceAlignment.h          # 5 关键点相似变换与双线性插值对齐
│   │   │   ├── FaceDetector.h/.cpp      # SCRFD 检测器封装与后处理 (NMS/Anchor)
│   │   │   ├── FaceRecognizer.h/.cpp    # MobileFaceNet 推理与余弦相似度计算
│   │   │   ├── facerecognition.cpp      # JNI 接口桥接层与 Bitmap 像素转换
│   │   │   └── ncnn/                    # NCNN 静态库及头文件 (arm64-v8a)
│   │   ├── java/com/wzvideni/facerecognition/
│   │   │   ├── data/                    # 本地数据模型与持久化仓库
│   │   │   │   ├── FaceUser.kt          # 注册用户实体 (姓名/特征/头像/时间)
│   │   │   │   └── FaceRepository.kt    # JSON 本地底库存储管理
│   │   │   ├── face/                    # 人脸算法 JNI 封装
│   │   │   │   ├── FaceEngine.kt        # 人脸检测/特征提取/对齐 Kotlin 单例
│   │   │   │   └── FaceInfo.kt          # 人脸检测结果实体 (矩形框/分数/5点坐标)
│   │   │   ├── ui/                      # Jetpack Compose 界面实现
│   │   │   │   ├── screens/             # 业务界面 (核验/录入/底库/相机流)
│   │   │   │   └── theme/               # Material 3 主题与配色
│   │   │   └── MainActivity.kt          # 应用程序入口与主导航
│   └── build.gradle.kts                 # App 模块 Gradle 依赖配置
├── .clang-tidy                          # C++ Clang-Tidy 代码静态检查规范
└── settings.gradle.kts
```

---

## 🛠️ 构建与运行要求

- **Android Studio**：Ladybug (2024.2.1) 或更高版本
- **Android Gradle Plugin (AGP)**：8.7.0+
- **Gradle**：8.9+
- **Android NDK**：27.0.12077973+
- **CMake**：3.22.1+
- **Compile SDK / Target SDK**：35 (Android 15)
- **Min SDK**：24 (Android 7.0)
- **支持架构**：`arm64-v8a`

### 快速编译运行

```bash
# 克隆项目后，使用 Gradle 编译 Debug APK
./gradlew assembleDebug

# 安装到已连接的 Android 设备
./gradlew installDebug
```

---

## 📚 参考与致谢

- [Tencent NCNN](https://github.com/Tencent/ncnn) - 高性能神经网络前向计算框架
- [InsightFace](https://github.com/deepinsight/insightface) - 2D & 3D 深度人脸分析工具箱
- [SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) - 高效轻量级人脸检测算法
- [MobileFaceNet](https://github.com/sirius-ai/MobileFaceNet_TF) - 轻量级高精度人脸特征提取网络
