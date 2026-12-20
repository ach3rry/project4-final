# project4-final

用 NumPy 实现 OpenCLIP ViT-B/32 的文本编码器、图文相似度与对称对比损失，并复用本人 Project 1 的图像编码器，完成文字搜图和图片搜文。不训练，不需要 GPU、PyTorch 或联网。

代码、演示数据和运行说明在 [project4-multimodal-student](project4-multimodal-student/README.md)，实验报告见 [2025681014-黄英桐-project4.pdf](project4-multimodal-student/report/2025681014-黄英桐-project4.pdf)。

## 图文检索 Web App

仓库附带一个可本地运行的演示页面（FastAPI + 单页 HTML）：输入英文描述找图片，或上传一张照片找配文。页面直接调用本仓库的 NumPy CLIP 和 `demo_data` 中的 10 张演示图片。

```bash
python -m pip install -r webapp/requirements.txt
python webapp/app.py
```

打开 <http://127.0.0.1:8000>。模型在启动时加载并编码十张演示图，约需几秒。页面预置了 `a panda` 等文字示例和熊猫、老爷车两张示例图片，均为一键检索。截图见 [webapp/screenshots](webapp/screenshots)，20 秒演示录屏见 [webapp/demo.mp4](webapp/demo.mp4)。

## 运行

```bash
cd project4-multimodal-student
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

`--check` 会重新编码十张演示图片，与教师 FP32 参考比对，并检查对称对比损失和十条精选检索案例。文搜图输出最佳图片路径，图搜文输出最佳 caption 与 headline；直接运行 `python -B test.py` 进入交互模式。

课程提供的完整微调权重 `openclip.npz` 约 613 MB，未纳入 Git；复现时将它放回 `project4-multimodal-student/` 目录。

## 完成内容

- `image_encoder.py`、`helpers.py`：复用本人 Project 1 已完成并通过检查的实现。
- `text_encoder.py`：补全 TODO-07——12 层因果 Transformer、EOT 池化与 `text_projection` 投影。
- `clip.py`：补全 TODO-08、09——余弦相似度矩阵与对称对比损失。

## 结果

环境：Python 3.13.7、NumPy 2.5.5、Pillow 12.3.0，纯 CPU。

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

图像向量与参考的最大绝对误差为 `4.321e-07`，文本向量为 `2.459e-07`。十条演示样本是课程提供的精选成功例，不代表完整数据集准确率。

## 报告

`project4-multimodal-student/report/` 下是实验报告 PDF、LaTeX 源码与插图。报告正文 4 页（不含封面与批阅页），代码填写部分用红色标出。
