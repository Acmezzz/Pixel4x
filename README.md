# Pixel4x

Pixel4x 把 RGB 图像缩小 4 倍，输出像素图。模型在低分辨率网格上生成 RGB，导出时用最近邻放大到输入尺寸。随仓库提供的是训练 5000 步的中心颜色基线权重。

## 推理

本版本在 Python 3.10 和 PyTorch 2.12 下运行。GPU 推理和训练需要安装与机器匹配的 CUDA 版 PyTorch。也可以用 `--device cpu` 推理。

```powershell
python -m pip install -r requirements.txt
python test.py --source example.png --output-dir results
```

推理默认开启清晰度矫正。加 `--no-clarity` 可查看模型原始输出，训练期间的评估使用这一设置。`--checkpoint` 可以指定其他训练权重。

## 训练

把数据目录通过 `--data-root` 传入。目录下需要 `faces`、`pristine_images`、`DIV2K_LR` 和 `original_png`。`faces` 使用 `256×256` 的 JPEG，另两个数据集分别使用 BMP 和 PNG，训练时裁成 `256×256`。`original_png` 使用 `1.png` 至 `8.png`，其中 `1.png` 留作评估。第一次运行会创建数据索引。

```powershell
python train.py --data-root ./data --steps 5000 --batch-size 8 --preview-every 1000 --preview-source ./data/original_png/1.png
```

默认基线从随机权重训练生成器和损失网络。每张 `64×64` 输出随机改色 64–256 格，每格朝随机 RGB 移动 10%–30%。改色排序训练中心颜色头，生成器通过中心颜色分和原有结构距离接收梯度。最新完整训练权重保存在 `runs/joint4x_center_color_baseline_5000/last.pt`，使用同样的训练参数加 `--resume` 可继续中断的训练。
