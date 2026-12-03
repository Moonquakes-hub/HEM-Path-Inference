# HEM-Path 权重

默认读取本目录的 `final_weights.npz`。也可以在图形界面选择文件，或给命令行传入 `--weights /path/to/final_weights.npz`。

需要使用完整 RGB 模型的推理权重。项目读取原 TensorFlow 张量名（`Encoder/encoder/`、`Scale/Scale/` 和 `Decoder/decoder/`）。请从有权共享的来源取得权重。

## 将原 TensorFlow checkpoint 转成 NPZ

在能读取原 TensorFlow checkpoint 的环境中运行转换脚本。转换时才需要 TensorFlow，日常推理用 PyTorch。

```bash
python tools/convert_tf_checkpoint.py /path/to/model.ckpt weights/final_weights.npz
```

`model.ckpt` 是前缀，对应的 `.index` 和 `.data-*` 文件应在同一目录。这一步导出张量，不会重新训练。
