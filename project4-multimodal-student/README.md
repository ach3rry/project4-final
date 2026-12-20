# project4-final

用 NumPy 实现 OpenCLIP ViT-B/32 的文本编码器、图文相似度与对称对比损失，并复用本人 Project 1 的图像编码器，完成文字搜图和图片搜文。不训练，不需要 GPU、PyTorch 或联网。

## 运行

使用 Python 3.9 或更新版本，仅需 NumPy 与 Pillow。在本目录运行：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
python -B test.py --interactive
```

`--check` 会重新编码十张演示图片，与教师 FP32 参考比对，并检查损失和十条精选检索案例。文搜图输出最佳图片路径；图搜文输出最佳 caption 与 headline。`--output results` 可导出结果；直接运行 `python -B test.py` 进入连续交互，输入 `q` 退出。

完整的微调权重 `openclip.npz` 约 613 MB，已被 `.gitignore` 排除；克隆仓库后需将它放回本目录，`demo_data/` 同理需保持原样。

## 完成内容

- `image_encoder.py`、`helpers.py`：复用本人 Project 1 已完成并通过检查的实现，覆盖 P4 的 TODO-01～06。
- `text_encoder.py`：补全 TODO-07（4 处）——12 层因果 Transformer、EOT 池化、`text_projection` 投影。
- `clip.py`：补全 TODO-08、09（7 处）——余弦相似度矩阵与对称对比损失。
- 其余预处理、完整图文权重 `openclip.npz`、演示数据、参考数据与检查脚本保持课程原样。

## 结果

环境：Python 3.13.7、NumPy 2.5.5、Pillow 12.3.0，纯 CPU。

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

图像向量与参考的最大绝对误差为 `4.321e-07`，文本向量为 `2.459e-07`。十个演示样本是课程提供的精选成功例，不代表完整数据集准确率。

## 报告

`report/` 下是实验报告的 LaTeX 源码（`main.tex`）、编译好的 PDF（`2025681014-黄英桐-project4.pdf`）与两张插图。报告正文 4 页（不含封面与批阅页），代码填写部分用红色标出。

代码仓库：<https://github.com/ach3rry/project4-final>
