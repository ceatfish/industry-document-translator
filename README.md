# 行业文档智能翻译软件

本项目用于把 PDF/图片文档自动翻译成中文，并尽量保留原版式。核心能力包括：

- PDF/Excel 上传与页面渲染
- PDF 文字层/Excel 单元格文本提取与坐标定位
- 行业术语库、翻译记忆库、风格规则
- AI 按知识库约束翻译和润色
- 中文译文回填到原图位置
- 存疑翻译标黄提示，支持人工确认或编辑
- 人工校对后反哺术语库/翻译记忆

## 当前阶段

这是第一版 MVP，优先跑通完整流程。当前已停用 mock OCR，默认使用 `pdf_text` 从带文字层的 PDF 提取真实文本，也支持从 Excel（`.xlsx`、`.xlsm`）读取单元格文本。扫描件、图片型 PDF 和图片文件需要后续接入真实 OCR 后再处理。没有配置真实翻译 API 时，系统仍会使用模拟翻译；配置 API 后会对提取出的真实文本进行翻译。

## 安装

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

如需本地 OCR：

```bash
pip install -e .[ocr]
```

## 配置

复制 `.env.example` 为 `.env`，或直接设置环境变量。

主要配置：

- `TRANSLATION_API_BASE_URL`
- `TRANSLATION_API_KEY`
- `TRANSLATION_MODEL`
- `OCR_PROVIDER`
- `TRANSLATOR_FONT_PATH`
- `TRANSLATOR_PDF_ADAPTIVE_BACKGROUND_FILL`

`OCR_PROVIDER` 默认使用 `pdf_text`，用于带文字层 PDF；Excel 会继续走单元格文本提取。实验支持 `paddleocr`（直接对渲染页面图像做视觉 OCR）和 `hybrid`（PDF 文字层无结果时回退到 PaddleOCR）。PaddleOCR 需要安装可选 OCR 依赖，首次运行可能下载模型；如本机缺少 PaddlePaddle 运行时，请按 PaddleOCR/PaddlePaddle 官方 Windows 指引补装。

`TRANSLATOR_PDF_ADAPTIVE_BACKGROUND_FILL` 默认关闭，导出 PDF 时使用白色覆盖原文；开启后会根据原文区域周围自动采样覆盖底色。

## 启动

```bash
python -m translator_app.main
```

然后打开：

```text
http://127.0.0.1:8123
```

## MVP 使用流程

1. 在首页上传带文字层的 PDF，或 Excel（`.xlsx`、`.xlsm`）。
2. 点击“开始处理”，系统会渲染页面、提取 PDF 文字层或 Excel 单元格文本、翻译文本并标记存疑段落。
3. 进入校对页，黄色区域代表需要人工确认或编辑。
4. 点“确认”会认可当前译文并写入翻译记忆；点“编辑”会保存人工译文并优先复用。
5. 点击“导出 PDF”，系统会把译文回填到页面图片并合成为图片型 PDF。
6. 点击“下载 PDF”获取导出文件。

如需启用真实翻译，请先配置 `TRANSLATION_API_BASE_URL`、`TRANSLATION_API_KEY`、`TRANSLATION_MODEL`，然后重启应用；未配置时会自动使用模拟翻译。注意：这里的模拟翻译只影响翻译 API，不再影响文本提取；PDF/Excel 文本会来自真实文件内容。

## 知识库 / 学习系统

顶部导航的“知识库”页面用于导入人工确认过的知识：

- 术语表：支持 `.csv`、`.xlsx`、`.xlsm`，推荐列名 `source_term`、`target_term`，也支持“原文术语”“译文术语”等中文表头。
- 人工案例：支持 `.csv`、`.xlsx`、`.xlsm`，推荐列名 `source_text`、`target_text`，也支持“原文”“译文”等中文表头。
- 已启用术语会在后续翻译时注入 prompt，要求模型严格使用指定译法。
- 已确认翻译案例会进入翻译记忆；后续遇到完全相同原文时会直接复用，不再调用 API。
- 自动提取出的术语默认作为候选术语，不会参与翻译；需要人工确认启用后才生效。

## 测试

```bash
python -m compileall translator_app
pytest
```

## 存疑校对

系统把不确定的翻译段落标记为 `needs_review`，校对页面会用黄色高亮显示。用户点击黄色区域后可以：

- 点“确认”：认可当前译文，并写入翻译记忆，之后相同原文优先沿用该译法。
- 点“编辑”：输入正确译文，保存后同样写入翻译记忆，后续翻译优先使用人工编辑版本。

有效译文规则为：优先使用人工编辑的 `edited_text`，否则使用机器生成的 `translated_text`。

## 说明

第一版导出的是图片型 PDF：每页先渲染成图片，再覆盖原文并写入中文，最后合成 PDF。这个方案适合产品规格书、说明书、白底文档和 Excel 预览。当前 PDF 需要自带可复制文字层；扫描件、复杂彩色背景、可编辑 PDF、表格结构识别会在后续版本增强。
