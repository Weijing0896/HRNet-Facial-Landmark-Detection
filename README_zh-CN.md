# 面部关键点检测高分辨率网络（HRNets）

[English](README.md) | 简体中文

## 项目简介

本项目是 [High-Resolution Representations for Facial Landmark Detection](https://arxiv.org/pdf/1904.04514.pdf) 的官方代码实现。

**核心作用**：这是一个基于深度学习的人脸关键点检测系统，能够精确定位人脸上的特征点（如眼睛、鼻子、嘴巴、脸部轮廓等）。本项目通过扩展高分辨率表示网络（HRNet）[1]，聚合所有并行卷积分支的（上采样）表示来增强高分辨率特征，从而获得更强大的特征表示。输出的表示被送入分类器进行关键点预测。

我们在四个数据集上评估了该方法：COFW、AFLW、WFLW 和 300W。

<div align=center>

![](images/hrnet.jpg)

</div>

## 技术特点

### 1. 高分辨率网络架构
- 采用 HRNetV2-W18 作为骨干网络（参数量=9.3M，计算量=4.3G FLOPs）
- 在整个网络中保持高分辨率表示，避免传统网络中的分辨率损失
- 通过并行多分辨率子网络和重复的多尺度融合提升特征质量

### 2. 鲁棒的关键点检测
能够处理多种具有挑战性的场景：
- **遮挡**：部分面部被遮挡的情况
- **大姿态角度**：侧脸、仰头、低头等非正面角度
- **光照变化**：不同光照条件下的人脸
- **模糊**：运动模糊或失焦的图像
- **表情变化**：各种面部表情
- **化妆**：有化妆的人脸

### 3. 高精度检测性能
在多个基准数据集上实现了业界领先的精度，具有极低的归一化平均误差（NME）和失败率。

## 性能表现

### ImageNet 预训练模型
HRNetV2 的 ImageNet 预训练模型现已开放！相关代码和预训练模型请访问 [HRNets for Image Classification](https://github.com/HRNet/HRNet-Image-Classification)

我们在 COFW、AFLW、WFLW 和 300W 数据集上采用 **HRNetV2-W18** 进行人脸关键点检测。

### COFW 数据集

模型在 COFW *train* 上训练，在 COFW *test* 上评估。

| 模型 | NME | FR<sub>0.1</sub>|预训练模型|模型|
|:--:|:--:|:--:|:--:|:--:|
|HRNetV2-W18  | 3.45 | 0.20 | [HRNetV2-W18](https://1drv.ms/u/s!Aus8VCZ_C_33cMkPimlmClRvmpw) | [HR18-COFW.pth](https://1drv.ms/u/s!AiWjZ1LamlxzdFIsEUQl8jgUaMk)|

### AFLW 数据集
模型在 AFLW *train* 上训练，在 AFLW *full* 和 *frontal* 上评估。

| 模型 | NME<sub>*full*</sub> | NME<sub>*frontal*</sub> | 预训练模型|模型|
|:--:|:--:|:--:|:--:|:--:|
|HRNetV2-W18 | 1.57 | 1.46 | [HRNetV2-W18](https://1drv.ms/u/s!Aus8VCZ_C_33cMkPimlmClRvmpw) | [HR18-AFLW.pth](https://1drv.ms/u/s!AiWjZ1Lamlxzc7xumEw810iBLTc)|

### WFLW 数据集

| NME |  *test* | *pose* | *illumination* | *occlution* | *blur* | *makeup* | *expression* | 预训练模型|模型|
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|HRNetV2-W18 | 4.60 | 7.86 | 4.57 | 5.42 | 5.36 | 4.26 | 4.78 | [HRNetV2-W18](https://1drv.ms/u/s!Aus8VCZ_C_33cMkPimlmClRvmpw) | [HR18-WFLW.pth](https://1drv.ms/u/s!AiWjZ1LamlxzdTsr_9QZCwJsn5U)|

### 300W 数据集

| NME | *common*| *challenge* | *full* | *test*|  预训练模型|模型|
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|HRNetV2-W18 | 2.91 | 5.11 | 3.34 | 3.85 | [HRNetV2-W18](https://1drv.ms/u/s!Aus8VCZ_C_33cMkPimlmClRvmpw) | [HR18-300W.pth](https://1drv.ms/u/s!AiWjZ1LamlxzeYLmza1XU-4WhnQ)|

![](images/face.png)

## 应用场景

本代码库可用于以下应用领域：

- **人脸识别与验证**：人脸对齐是识别系统的重要预处理步骤
- **美颜与滤镜应用**：精确的关键点定位是实现美颜效果的基础
- **表情分析**：基于关键点位置分析面部表情
- **人脸重建**：3D人脸建模和重建
- **虚拟化妆**：基于关键点的虚拟化妆应用
- **人机交互**：通过面部关键点进行手势控制
- **医疗诊断**：面部对称性分析等医学应用

## 快速开始

#### 环境要求
本代码基于 Python 3.6 和 PyTorch 1.0.0 开发，在 Ubuntu 16.04 系统和 NVIDIA GPU 上测试。训练和测试使用 1 块 NVIDIA P40 GPU，配合 CUDA 9.0 和 cuDNN 7.0。其他平台或 GPU 未经充分测试。

#### 安装步骤
1. 按照[官方说明](https://pytorch.org/)安装 PyTorch 1.0
2. 安装依赖包
````bash
pip install -r requirements.txt
````
3. 克隆项目
````bash 
git clone https://github.com/HRNet/HRNet-Facial-Landmark-Detection.git
````

#### HRNetV2 预训练模型
```bash
cd HRNet-Facial-Landmark-Detection
# 下载预训练模型到此文件夹
mkdir hrnetv2_pretrained
```

#### 数据准备

1. 从以下链接下载已处理的标注文件：[OneDrive](https://1drv.ms/u/s!AiWjZ1LamlxzdmYbSkHpPYhI8Ms)、[Cloudstor](https://cloudstor.aarnet.edu.au/plus/s/m9lHU2aJId8Sh8l)、[百度云（提取码：ypxg）](https://pan.baidu.com/s/1Yg1IEp3l2IpGPolpUsWdfg)

2. 从官方网站下载图像数据（300W、AFLW、WFLW），然后将它们放入各数据集的 `images` 文件夹中。

您的 `data` 目录结构应如下所示：

````
HRNet-Facial-Landmark-Detection
-- lib
-- experiments
-- tools
-- data
   |-- 300w
   |   |-- face_landmarks_300w_test.csv
   |   |-- face_landmarks_300w_train.csv
   |   |-- face_landmarks_300w_valid.csv
   |   |-- face_landmarks_300w_valid_challenge.csv
   |   |-- face_landmarks_300w_valid_common.csv
   |   |-- images
   |-- aflw
   |   |-- face_landmarks_aflw_test.csv
   |   |-- face_landmarks_aflw_test_frontal.csv
   |   |-- face_landmarks_aflw_train.csv
   |   |-- images
   |-- cofw
   |   |-- COFW_test_color.mat
   |   |-- COFW_train_color.mat  
   |-- wflw
   |   |-- face_landmarks_wflw_test.csv
   |   |-- face_landmarks_wflw_test_blur.csv
   |   |-- face_landmarks_wflw_test_expression.csv
   |   |-- face_landmarks_wflw_test_illumination.csv
   |   |-- face_landmarks_wflw_test_largepose.csv
   |   |-- face_landmarks_wflw_test_makeup.csv
   |   |-- face_landmarks_wflw_test_occlusion.csv
   |   |-- face_landmarks_wflw_train.csv
   |   |-- images

````

#### 训练
请在 `experiments` 目录中指定配置文件（当 GPU 数量改变时需要调整学习率）。
````bash
python tools/train.py --cfg <配置文件路径>
# 示例：
python tools/train.py --cfg experiments/wflw/face_alignment_wflw_hrnet_w18.yaml
````

#### 测试
````bash
python tools/test.py --cfg <配置文件路径> --model-file <模型权重文件> 
# 示例：
python tools/test.py --cfg experiments/wflw/face_alignment_wflw_hrnet_w18.yaml --model-file HR18-WFLW.pth
````

## 代码结构

```
├── lib/                    # 核心代码库
│   ├── config/            # 配置管理模块
│   ├── core/              # 训练/验证/推理核心功能
│   ├── datasets/          # 数据集加载器（AFLW/COFW/300W/WFLW）
│   ├── models/            # HRNet 网络架构
│   └── utils/             # 工具函数（数据增强、日志、指标计算等）
├── tools/                 # 训练和测试脚本
│   ├── train.py          # 训练入口
│   └── test.py           # 测试入口
├── experiments/           # 实验配置文件（YAML格式）
└── images/                # README 图片资源
```

## HRNets 的其他应用（代码和模型）：
* [人体姿态估计](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch)
* [语义分割](https://github.com/HRNet/HRNet-Semantic-Segmentation)
* [目标检测](https://github.com/HRNet/HRNet-Object-Detection)
* [图像分类](https://github.com/HRNet/HRNet-Image-Classification)

## 最新消息
- [2020/03/13] 我们的论文被 TPAMI 接收：[Deep High-Resolution Representation Learning for Visual Recognition](https://arxiv.org/pdf/1908.07919.pdf)

## 引用
如果您觉得这项工作或代码对您的研究有帮助，请引用：
````
@inproceedings{SunXLW19,
  title={Deep High-Resolution Representation Learning for Human Pose Estimation},
  author={Ke Sun and Bin Xiao and Dong Liu and Jingdong Wang},
  booktitle={CVPR},
  year={2019}
}

@article{WangSCJDZLMTWLX19,
  title={Deep High-Resolution Representation Learning for Visual Recognition},
  author={Jingdong Wang and Ke Sun and Tianheng Cheng and 
          Borui Jiang and Chaorui Deng and Yang Zhao and Dong Liu and Yadong Mu and 
          Mingkui Tan and Xinggang Wang and Wenyu Liu and Bin Xiao},
  journal   = {TPAMI}
  year={2019}
}
````

## 参考文献
[1] Deep High-Resolution Representation Learning for Visual Recognition. Jingdong Wang, Ke Sun, Tianheng Cheng, 
    Borui Jiang, Chaorui Deng, Yang Zhao, Dong Liu, Yadong Mu, Mingkui Tan, Xinggang Wang, Wenyu Liu, Bin Xiao. Accepted by TPAMI.  [download](https://arxiv.org/pdf/1908.07919.pdf)

## 许可证
本项目采用 MIT 许可证 - 详见 [LICENCE](LICENCE) 文件
