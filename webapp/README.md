# 图文检索 Web App

用 FastAPI 和单页 HTML 做的本地演示界面，调用仓库里已通过检查的 NumPy CLIP 模型。

## 启动

在仓库根目录执行：

```bash
python -m pip install -r webapp/requirements.txt
python webapp/app.py
```

浏览器打开 <http://127.0.0.1:8000>。需要 Python 3.9 或更新版本；模型与图像只在本地读取，不联网。首次打开前会加载 `openclip.npz` 并计算十张演示图的向量，约几秒。

如果 8000 端口被占用，可用 `PORT=8010 python webapp/app.py` 换一个端口。

## 页面功能

- **文字搜图**：输入英文描述（例如 `a panda`），按余弦相似度返回 Top-5 图片。
- **上传图片**：选择或拖入 JPG/PNG/WebP，返回图库中最相近的 caption 和 headline。附两张示例图片可以一键体验。
- 每条结果显示排名、相似度分数和分数条，标题链接到原始文章。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/gallery` | 返回 10 条演示画廊数据 |
| GET | `/api/search/text?q=a+panda&top_k=5` | 文字搜图 |
| POST | `/api/search/image` | 表单字段 `file`、`top_k`，上传图片检索文字 |
| GET | `/api/health` | 健康检查 |

## 文件

- `app.py`：FastAPI 服务，加载 `../project4-multimodal-student/clip.py` 的 `CLIP`，启动时计算画廊的图片/文本向量。
- `index.html`：页面样式与交互脚本。
- `requirements.txt`：Web 端额外依赖（FastAPI、Uvicorn、python-multipart）。
- `screenshots/`：页面预览截图。
- `demo.mp4`：文字搜图和图片搜文的演示录屏（约 20 秒）。
