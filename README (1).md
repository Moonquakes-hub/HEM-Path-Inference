# HEM-Path Inference

用 HEM-Path 融合已配准的 H&E 和 MPM 图像。支持单对、批量、CPU 和 NVIDIA CUDA，输出与输入尺寸相同。大图自动分块推理，带重叠区域，保留完整视野。

## Windows 图形界面

1. 安装 Python 3.10 或更新版本。建议使用 Python 3.11 或 3.12，安装时勾选加入 PATH。
2. 下载并解压仓库，双击 `setup_windows.bat` 安装依赖。
3. 将你的 HEM-Path `final_weights.npz` 放入 `weights/`，或在界面里选取权重。已有作者 TensorFlow 权重时，可按[权重说明](weights/README.md)转换。
4. 双击 `run_windows.bat`。选“单对”或“批量”，填入输入和输出，点“开始融合”。

设备默认选 `auto`。如果 PyTorch 带 CUDA 支持并检测到可用显卡，就使用 CUDA，否则用 CPU。若显存不足，可将分块大小改成 256 或 128。

## 命令行

在项目根目录运行以下命令。建议先用 `python -m venv .venv` 建立虚拟环境并激活它。若要使用 GPU，请先为你的平台安装支持 CUDA 的 PyTorch。

```bash
python -m pip install -e .
hem-path single --he sample_HE.tif --mpm sample_MPM.tif --output results/fused.tif
hem-path batch --input dataset --output results
```

也可以用 `python -m hem_path` 代替 `hem-path`。常用参数加在 `single` 或 `batch` 命令后：

| 参数 | 用途 |
| --- | --- |
| `--weights PATH` | 指定权重，默认 `weights/final_weights.npz` |
| `--device cpu` / `--device cuda` | 手动选择设备 |
| `--tile-size 256` | 降低大图推理的显存占用 |
| `--overwrite` | 允许替换既有融合结果 |

## 批量目录

项目会按 `HE/` 与 `MPM/` 下的相对路径和主文件名配对，允许两边扩展名不同。既支持一对 `HE/MPM` 目录，也支持按组存放：

```text
dataset/                       results/
├── T1/                        ├── T1/
│   ├── HE/case01.tif          │   └── case01.png
│   └── MPM/case01.tif         └── T2/
└── T2/                            └── case02.png
    ├── HE/case02.png
    └── MPM/case02.tif
```

输入需已配准，宽高一致。支持 PNG、JPG、单页 TIFF。16 位 RGB TIFF 按 Pillow 的 RGB 解码方式转为 8 位，与原推理流程一致。多页 TIFF、16 位灰度图与含未应用方向信息的图像请先转换。单对输出支持 PNG 和 TIFF，批量输出为 PNG。输入错配、同名冲突或已有同名结果时会报出文件名。

## 实现与引用

本项目是 HEM-Path 完整 RGB 模型的 PyTorch 推理移植。保留原网络的稠密分支、多尺度分支和解码器，并使用完整模型的混合 L1/L2 特征加权规则。原论文名称为 *HEM-Path (Convolutional Networks for H&E and MPM Image Fusion)*。使用此实现时请引用原论文。

训练权重、论文数据及既有输出由使用者自行提供。本目录的 Git 忽略规则排除了常见图像、数据和权重文件。上传前请确认相关代码、论文材料及权重的发布授权。若由原项目维护者公开发布，请补充正式论文信息和适用的许可证。
