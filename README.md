# MaiBot 二偶声优识图

为 MaiBot 群聊照片补充本地声优身份线索。作者：**Shinonome lab-Yui**；代码采用 MIT 协议。

## 功能

- 多人合照按人脸框中心从左到右标注站位，未识别的人脸保留位置。
- 默认 416 检测；大图无脸或小脸低置信度时，在预算允许的条件下复检 640。
- 确认阈值默认 0.50；0.43–0.50 且分差足够时输出明确的“疑似”提示。
- 管理台提供画框、每脸 Top-3、覆盖率、缺图名单与最近耗时。
- 支持参考图上传、质量/单人脸检查、近重复过滤、自一致簇检查、备份删除、增量建库及热重载。
- 优先使用本地维护的中文外号，可在管理台编辑 `cn_slang` / `cn_meme`。
- Windows 可用 DirectML；Linux 可用 CPU 或自行准备 CUDA。推理在隔离进程执行，群消息超时或繁忙时直接放行。
- 控制台默认地址：**http://127.0.0.1:18767/**，固定只绑定回环地址。

## 环境和安装

MaiBot 1.4 系列，SDK 2.23.0 及以上；已在 MaiBot 1.4.8 / SDK 2.23.0 验证。建议 Python 3.13，最低 Python 3.12。

### 插件市场

市场收录后，搜索“本地二偶声优识图”或插件 ID：

`github.MikazukiYui.maibot-seiyuu-face-id`

市场安装会处理管理台需要的轻依赖。首次使用仍需安装下述隔离推理环境、准备权重与参考图。未收录时使用手动安装。

### 手动安装

在 MaiBot 实例根目录执行：

```sh
git clone https://github.com/MikazukiYui/maibot-seiyuu-face-id.git plugins/maibot-seiyuu-face-id
```

也可将 Release 源码包解压到 `plugins/` 的独立子目录，确保该目录根部直接包含 `plugin.py`、`_manifest.json`。在 MaiBot 中重新扫描/加载插件；宿主会根据中文 Schema 生成本机 `config.toml`。仓库只提供 `config.example.toml`，不会提供运行配置。

## 首次使用：安装、导入与建库

进入插件目录，使用 Python 3.13 执行安装器。它只向该插件数据目录的 `runtime/` 安装重型依赖，不修改 MaiBot 主环境。

Windows DirectML：

```powershell
python setup_runtime.py --provider directml --model buffalo_l --download-models
```

Linux / 通用 CPU：

```sh
python setup_runtime.py --provider cpu --model buffalo_l --download-models
```

NVIDIA 环境可显式选择 `--provider cuda`，需要自行准备匹配的 CUDA/cuDNN。`auto` 在 Windows 优先安装 DirectML，其他系统使用 CPU；GPU 包安装失败会回退为 CPU。运行时同样会在 GPU 不可用时尝试 CPU。

安装器先安装 `insightface==2.1` 等依赖，将 OpenCV 显式替换为 headless 版以支持无桌面 Linux，再保留所选的一种 ONNX Runtime 发行包。不要在同一环境同时保留 `onnxruntime`、`onnxruntime-directml` 和 `onnxruntime-gpu`。

`--download-models` 从 InsightFace 官方 Release 获取权重。也可省略该选项，手工放入独立数据目录：

```text
models/buffalo_l/det_10g.onnx
models/buffalo_l/w600k_r50.onnx
```

重新启用插件后访问管理台，选择声优并上传有权使用的清晰单人照片，再点击“增量重建并热重载”。首次种子图片要求较严格；已有图库的新增图片须通过相似度和自一致检查。添加/删除参考图后均需重建。

也可手工将图片放在 `faces_db/<name_zh>/`，使用安装器打印的独立 Python 运行：

```powershell
# Windows：从已安装插件目录运行，先按实际插件 ID 定位数据目录。
$data = Join-Path (Resolve-Path ../..).Path 'data/plugins/github.MikazukiYui.maibot-seiyuu-face-id'
& "$data/runtime/Scripts/python.exe" face_tools.py build
& "$data/runtime/Scripts/python.exe" face_tools.py test --repeat 5 ./sample.jpg
```

Linux 对应解释器为 `<数据目录>/runtime/bin/python`。独立源码目录运行时，默认数据目录为相对的 `data/`；可用环境变量 `SEIYUU_FACE_DATA_DIR` 指向自己的目录。宿主加载时始终优先使用 SDK 分配的插件数据目录。

### 可选半自动补图

```sh
python face_tools.py collect --name 爱美 --count 5 --candidates 12 --jobs 2 --dry-run
```

请用隔离环境的 Python 执行。采集从公开档案、新闻与公开图源寻找候选，先过滤多人脸和低质量图片，再执行聚类/近重复去噪。去掉 `--dry-run` 才会写入选中的参考图；仍需人工核对照片身份与使用权限。站点反爬或无法确认归属时会跳过，不能保证每个人都有可用参考图。

## 配置

以 `config.example.toml` 为准；不要将自己的 `config.toml` 提交到 Git。

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `plugin.enabled` | `true` | 插件开关 |
| `plugin.groups` | `[]` | 群白名单；空列表不处理任何群聊图片 |
| `inference.model` | `buffalo_l` | 可选 `buffalo_s`；不同权重必须重新建库 |
| `inference.provider` | `auto` | `auto/cpu/directml/cuda` |
| `inference.det_size` | `416` | 首次检测尺寸，修改后须核对索引兼容性 |
| `inference.cpu_threads` | `4` | CPU 线程数 |
| `inference.threshold` / `margin` | `0.50 / 0.075` | 确认阈值与身份分差 |
| `inference.gray_enabled` | `true` | 是否提供疑似候选 |
| `inference.gray_threshold` / `gray_margin` | `0.43 / 0.05` | 灰区下限与分差 |
| `inference.adaptive_detection` | `true` | 允许预算内复检 640 |
| `inference.max_wait_ms` | `170` | 单条群消息多张图片共用的等待预算 |
| `inference.max_images/max_faces/max_image_mb` | `3/8/8` | 图片数、人脸数、上传大小限制 |
| `fallback.enabled` | `false` | 可选兼容搜图插件的静默兜底；接口不存在时跳过 |
| `fallback.cooldown_seconds` | `180` | 外部兜底冷却 |
| `console.enabled` / `port` | `true / 18767` | 本机管理台，地址不可改为外网网卡 |

群聊只处理白名单内合格图片；GIF、动画、透明图片与过小图片可提前跳过，普通静态图仍需检测才能判断有无人脸。相似度不是概率，灰区候选须结合照片核实。

## 数据、隐私与版权

仓库仅附带 188 位声优的公开姓名、别名、企划和资料页模板。中文黑话/梗注默认留空，由用户在本地维护；不附带私人群聊语料、照片、既有特征向量或权重。

宿主数据位于 SDK 分配的 `data/plugins/<插件ID>/`。首次启动只在目标文件不存在时复制名单模板，后续更新不会覆盖本地编辑。管理台修改名单/删除图片/建库会先备份；图片测试不保存上传原图，最近日志只保留人物与耗时。

代码的 MIT 许可不覆盖照片与模型权重。[InsightFace 代码为 MIT，官方预训练权重仅限非商业研究用途](https://pypi.org/project/insightface/2.1/)。请按图源和权重各自条款使用，不要将用户图库或权重上传到仓库。

## 测试与发布检查

```sh
python -m pip install -r requirements-dev.txt
python -B run_tests.py
python -B scripts/preflight.py
```

测试使用生成的合成图片和向量，不需要下载模型，不会调用在线模型或使用私人照片。GitHub Actions 提供 Windows / Ubuntu 测试矩阵。运行中的本地升级回滚脚本属于部署维护文件，不随公开发行包提供；对应发布隔离检查取代该专用用例，其余识别、接口与生命周期用例保留。

## 常见问题

- **管理台提示模型未就绪？** 先安装隔离环境和权重，检查插件数据目录下的 `runtime/`，完成后重新启用插件。
- **Linux 没有 DirectML？** 使用 `--provider cpu`，并将推理后端设为 `auto` 或 `cpu`。
- **端口被占用？** 在 MaiBot 插件配置中更改 `console.port`，或只启用一个使用该端口的实例。
- **已有图库怎么办？** 新插件 ID 使用独立数据目录，不自动迁移其他插件资产。由用户自行备份并导入有权使用的参考图/兼容索引，禁止上传私人资产。
- **如何关闭？** 通过 MaiBot 插件设置或 `switch.ps1 off`。关闭/卸载会停止工作进程和控制台任务并释放端口。

## 发布与反馈

[仓库](https://github.com/MikazukiYui/maibot-seiyuu-face-id) · [问题反馈](https://github.com/MikazukiYui/maibot-seiyuu-face-id/issues) · [MaiBot 插件发布规范](https://docs.maibot.chat/develop/plugin/submission)
