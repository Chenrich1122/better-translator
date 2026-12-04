# BetterTranslator

面向 Windows 的英文课件阅读助手：左侧保留 PDF 原文，右侧按短语给出中文释义，让你在讲义、论文和简历里逐段精读，而不是整段机翻。

![平台](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D4)
![Python](https://img.shields.io/badge/python-3.12-3776AB)

![BetterTranslator 主界面](docs/images/readme-main.png)

## 适合谁

- 读英文课件、论文、技术文档，希望保留原文结构、逐短语理解
- 需要快速查词性、音标和多义项，而不是只看一句机器翻译
- 手里有扫描版 PDF，希望不用额外装 OCR 工具
- 只想粘贴一段英文，马上按短语对照阅读

## 功能亮点

- **逐短语对照**：中文释义贴在英文短语下方，保留原文阅读顺序与段落结构。
- **逐词释义**：点击短语查看词性、音标、多个义项及置信度。
- **可选行译**：勾选顶部“行译”，额外显示句子级中文翻译。
- **逻辑块阅读**：PDF 按标题、段落、列表等逻辑块显示；点击右侧块，可在左侧 PDF 定位并高亮原文。
- **扫描件 OCR**：内置 PP-OCRv6 Small，本地 CPU 识别，无需联网下载模型；低质量页面会提示并可重新识别。
- **粘贴文本**：直接粘贴英文段落，按行对照阅读。
- **深色阅读界面**：默认 Slate Air 深色主题，可切换浅色或跟随系统。
- **本地缓存**：翻译结果缓存在本机，重复阅读更快；设置中可一键清空。
- **便携运行**：打包版解压即用，无需安装程序。

## 界面

### 逐词释义：词性、音标与多义项

![逐词释义](docs/images/readme-word-detail.png)

### 粘贴文本：按行对照

![粘贴文本](docs/images/readme-paste.png)

### 设置：API Key、主题与缓存

![设置](docs/images/readme-settings.png)

## 系统要求

- Windows 10 / 11（x64）
- Microsoft Edge WebView2 Runtime（Windows 11 通常已内置；Windows 10 如缺失需安装）
- 可访问 DeepSeek API 的网络
- DeepSeek API Key
- 打包版约需 500 MB 磁盘空间

## 安装

### 方式一：便携版（推荐）

打包版是一个自包含的 `BetterTranslator` 文件夹：

1. 解压**整个** `BetterTranslator` 文件夹，不要只复制 `BetterTranslator.exe`。
2. 双击 `BetterTranslator.exe`。
3. 首次启动会弹出设置窗口，填写 DeepSeek API Key 后即可使用。

从 [Releases](https://github.com/StupidGuy1122/better-translator/releases/latest) 下载 `BetterTranslator-windows-x64-v1.0.0.zip`，解压后按上面步骤运行。

### 方式二：从源码运行

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12（uv 可自动管理 Python 版本）。

```bash
git clone https://github.com/StupidGuy1122/better-translator.git
cd better-translator
uv sync
uv run bettertranslator
```

首次启动同样会要求填写 DeepSeek API Key。

### 方式三：自行打包

```bash
uv run pyinstaller packaging/bettertranslator.spec --noconfirm --clean
```

产物在 `dist/BetterTranslator/`，分发时压缩整个目录即可。

## 使用流程

1. **填写 API Key**：首次启动或点击右上角设置按钮，在设置中填写 DeepSeek API Key，可先点“测试连接”验证。
2. **打开 PDF**：点击“打开 PDF”，或把 PDF 直接拖入窗口。
3. **阅读右侧译文**：右侧按逻辑块显示原文与中文短语释义；悬停或点击短语可查看逐词详情。
4. **定位原文**：点击右侧某个块，左侧 PDF 会高亮对应位置。
5. **按需开启行译**：勾选顶部“行译”，显示句子级翻译。
6. **调整布局**：拖动中间分隔条调整左右比例；底部按钮缩放页面；顶部按钮翻页。
7. **粘贴文本**：点击“粘贴文本”，粘贴英文后点“翻译这段文本”，按行查看对照。
8. **清理缓存**：设置中可清空本地翻译缓存。

## 常见问题

### 必须联网才能用吗？

PDF 文本提取和 OCR 都在本地完成；**翻译需要联网**，并需要有效的 DeepSeek API Key。

### 我的 PDF / 文本会被上传吗？

PDF 文件本身只在本机处理。翻译时，需要翻译的文本片段会发送到你配置的 DeepSeek API；应用不含遥测或统计上报。

### API Key 和缓存保存在哪里？

Windows 下位于：

```text
%APPDATA%\BetterTranslator\config.json   # 设置与 API Key
%APPDATA%\BetterTranslator\cache.db      # 翻译缓存
%APPDATA%\BetterTranslator\logs\         # 日志
```

删除 `BetterTranslator` 文件夹即可卸载便携版；如需彻底清理，可一并删除上述配置目录。

### 支持扫描版 PDF 吗？

支持。页面没有可用文字层时会自动调用内置 OCR；识别质量偏低时顶部会显示提示，可点“重新识别”。

### 支持表格和公式吗？

- 表格目前按文本块显示，不还原复杂单元格结构。
- 公式块保留原文、不参与翻译；暂不做公式识别或 LaTeX 转换。
- 复杂合并单元格、跨页表格属于已知限制。

### 为什么粘贴文本没有 PDF 那样的块视图？

粘贴文本当前按行镜像显示，便于逐行对照；PDF 才使用逻辑块视图。

### 为什么有些词只有英文、没有中文？

功能词、单个助动词/情态动词按设计不显示中文释义，避免注释过于冗长；实词、短语和主语会正常显示。

### 翻译失败或很慢怎么办？

1. 在设置中点“测试连接”，确认 Key 和网络正常。
2. 检查是否触发了 API 限流或余额不足。
3. 可以重试当前块；已缓存的块不会重复请求。
4. 如果页面很长，首次翻译会按块流式返回，速度取决于 API。

### 支持多大的 PDF？

默认单个文件最大 100 MB。加密 PDF 暂不支持；请先解除密码后再打开。

### 支持 macOS / Linux 吗？

当前桌面版只面向 Windows 10/11（WebView2），其他平台未做验证与打包支持。

## 开发与测试

```bash
uv sync
uv run pytest
uv run pytest -m e2e          # 首次需 uv run playwright install chromium
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
```

## 已知限制

- 复杂表格结构、公式识别、跨页表格合并尚未实现。
- OCR 准确率依赖扫描质量；低质量页面可能需要重新识别。
- 简历/多栏文档使用规则布局，复杂版式仍可能误判。
- 翻译质量取决于所配置的 DeepSeek 模型与网络状况。

## 许可证

本项目采用 MIT License，详见 [LICENSE](LICENSE)。

内置的 PP-OCRv6 / RapidOCR 模型遵循 Apache-2.0 许可，第三方说明见
[`src/bettertranslator/data/ocr/NOTICE.md`](src/bettertranslator/data/ocr/NOTICE.md)。
