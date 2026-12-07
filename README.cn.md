# OTU-Former

**中文** | [English](README.md)

基于图像的形态学 OTU（可操作分类单元）划分工具。提供统一的 `otuformer` CLI，覆盖自监督预训练、监督度量学习微调、嵌入提取、UPGMA 层次聚类、专家校正标注、群落多样性分析、CAM 可视化以及 ONNX 模型导出。

## 为什么选择 OTU-Former

把标本照片变成可复现的 OTU，通常需要手工把嵌入脚本、聚类 notebook 和多样性计算拼在一起。OTU-Former 把这条链路打包成一个命令行工作流：

- **输入图像，输出形态学条码。** 本工具消费标准化的标本图像，产出形态学条码、morphOTU 与多样性数据：训练好的编码器把每张图像变成固定维度的嵌入向量，后续所有步骤都基于这些向量。它不组装 reads、不调用 targets、不推断 ortholog groups。
- **每一步可追溯。** 每个命令都会把输出、日志与解析后的参数写入可预期的目录，便于检查、续跑与复现。
- **专家校正是一等公民。** `annotate` 会把人工 OTU 校正回写到划分结果，并报告其隐含的类内距离。
- **从形态学得到多样性。** `diversity` 计算 alpha 多样性，包括基于嵌入构建的 OTU 质心树得到的 Faith's PD。

## 工作流程

1. **`doctor`** — 检查环境与依赖。
2. **`pretrain`** — 自监督预训练，无需标签。默认使用 relational CLS 蒸馏；可选的 DINO 风格原型目标通过 `--ssl-method dino` 显式开启并提供 Sinkhorn-Knopp 目标；KoLeo 正则对两种方法都是可选实验项（`--koleo-weight`），默认禁用。
3. **`finetune`** — 监督度量学习微调，目标函数可选。
4. **`extract`** — 从图像提取嵌入向量。
5. **`cluster`** — UPGMA 层次聚类为形态学 OTU。
6. **`annotate`** — 对划分结果应用专家校正。
7. **`diversity`** — 计算群落 alpha 多样性指数。

`cam` 与 `export` 是两条支线：可解释性热图与 ONNX 导出。

## 系统要求

- Python 3.11+
- 操作系统：macOS、Linux、Windows
- 设备：CPU（必选）；CUDA GPU / Apple Silicon MPS（可选）

## 安装

推荐使用隔离的 Python 环境，避免与系统/全局 site-packages 发生依赖冲突。安装前请先克隆仓库并进入项目目录：

```bash
git clone https://github.com/xtmtd/OTU-Former.git && cd OTU-Former
```

### 隔离环境

```bash
# 选项 1：conda
conda create -n otuformer python=3.11 -y && conda activate otuformer && pip install -e .
# 选项 2：uv + venv
uv venv .venv && source .venv/bin/activate && uv pip install -e .
# 选项 3：标准库 venv + pip
python -m venv .venv && source .venv/bin/activate && pip install -e .
```

## 智能体 Skill（对话驱动工作流）

[`skills/otuformer-workflow/`](skills/otuformer-workflow/SKILL.md) 是面向智能体 CLI 的可移植 Skill，`pip install` 不会安装它。按工具注册或链接 —— Pi：`--skill <dir>`、`.pi/settings.json` 的 `skills` 条目，或 `.pi/skills/`、`~/.pi/agent/skills/`（[文档](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/skills.md)）；Claude Code：`.claude/skills/<name>/` 或 `~/.claude/skills/<name>/`（[文档](https://code.claude.com/docs/en/skills)）；Codex：技能目录，或 `~/.codex/config.toml` 中带 `path = ".../SKILL.md"` 的 `[[skills.config]]` 条目（对外分发可打包为仅含 Skill 的 plugin）（[文档](https://developers.openai.com/codex/skills)）；OpenCode：`.opencode/skills/<name>/` 或 `~/.config/opencode/skills/<name>/`（[文档](https://opencode.ai/docs/skills/)）。
各工具规则不同：Pi 与 Claude Code 需要项目信任后才会加载项目级 Skill，且 Pi 在同名冲突时保留先发现者并告警。复制 Skill 时必须一并保留 `LICENSE.txt`，并显式传入 examples 根目录。升级 `otuformer` 后请同步 Skill 正文与脚本；其演示在获批的 demo 目录下使用全部 230 张 `examples/Epidorcus` 图片，不会静默改用你的数据。

```text
你：用 OTU-Former 跑 ./images，并告诉我下一步该做什么 | 机器人：doctor -> 完整参数卡 -> 你确认 -> 只执行一步 -> 报告结果
你：用 runs/finetune/finetune_latest.pth 提取特征 | 机器人：参数卡 -> 确认 -> runs/extract/embeddings.csv
你：跑 230 张示例演示，现在进行到哪一步了？ | 机器人：demo 目录下全部示例；读取日志/产物，并给出继续 / 重做 / 停止的建议
```

## 快速开始

```bash
otuformer doctor
otuformer pretrain --input-images-dir ./images --out-dir runs/pretrain
otuformer finetune --checkpoint runs/pretrain/SSL_latest.pth \
    --train-data labels.csv --input-images-dir ./images --out-dir runs/finetune
otuformer extract --checkpoint runs/finetune/finetune_latest.pth \
    --input-images-dir ./images --out-dir runs/extract
otuformer cluster --embeddings runs/extract/embeddings.csv --out-dir runs/cluster
```

每个命令都有自己的参考文档；见文末命令表中的链接，或运行 `otuformer <命令> --help`。

`extract` 默认输出 embedding。使用 `--output-kind spatial --spatial-eval` 提取 patch 网格并评价同图几何对应；使用 `--output-kind spatial --spatial-input PRODUCT` 在独立输出目录生成不需要模型的报告。Checkpoint 提取共用 `--dump-model-structure`；embedding 的 `--feature-layers blocks.5` 选择经过最终 norm 的单层 CLS，省略时保留原行为。[extract 模式与指标解释](docs/commands/extract.cn.md#如何理解输出指标)说明检索／分类指标、空间诊断、PCK 比例及量化限制；它们不是可互换的质量总分。

冻结特征鉴定可用 `otuformer downstream classify train` 在互斥的训练／验证清单上拟合，再用 `predict` 和离线 `evaluate` 处理留出的数据。参见[图像与嵌入模式快速开始](docs/commands/downstream-classify.cn.md)，内含快照续训。classify predict/retrieve/knn、segment semantic predict 和推理模式 discover 支持布尔 `--resume`：相同请求和输出目录续跑，与 `--overwrite` 互斥；新运行保留私有 `.batch-resume/`，旧目录需启动新运行。训练仍使用 `--resume SNAPSHOT`。

<a id="doctor-command"></a>
## doctor 命令

诊断环境与依赖是否满足当前功能需求。

```bash
otuformer doctor
```

报告内容涵盖 Python 版本、可用设备（`cpu`、`cuda`、`mps`）以及关键依赖的版本与 ok/missing/outdated 状态。

<a id="update-command"></a>
## update 命令

```bash
otuformer update
otuformer update --check
otuformer update --yes
```

| 选项 | 说明 |
|------|------|
| `--check` | 仅显示版本信息。 |
| `--yes`、`-y` | 不再询问，直接安装。 |

从已发布的 Git tag 检查更新，并在确认后安装最新版本。

## 输出安全

默认情况下，命令拒绝使用非空的 `--out-dir`。请显式使用 `--overwrite` 清空该目录；
本次运行读取的输入（图像根、`--label-csv`、checkpoint、ONNX 图）始终受保护，即使要经过
该目录内部的路径才能到达。训练时的 `--resume` 会保留并追加已有输出目录；`--resume`
与 `--overwrite` 不能同时使用。

## Hugging Face 权重

新的 pretrain 和 finetune 会使用公开 timm 权重初始化。首次下载权重或本地
缓存缺失时，出现未认证 Hugging Face 请求的 warning 属于正常现象；`HF_TOKEN`
可选，仅用于提高限额。CAM、extract 和 export 会加载指定的本地 checkpoint，
不需要访问 Hugging Face。

## 通用行为

### 日志

所有命令会在输出目录的 `logs/` 子目录中写入日志文件（`pretrain.log`、`finetune.log`、`extract.log`、`cluster.log`、`annotate.log`、`diversity.log`、`cam.log`、`export.log`，嵌套叶子为 `downstream-classify-<operation>.log`），记录完整命令行、时间戳、所有参数值与运行时输出。

### 优雅退出

按 `Ctrl+C` — 当前图像处理完成后退出，保存部分结果。

### 设备选择

`--device auto` 依次优先选择 CUDA、Apple Silicon 上的 MPS，最后回退到 CPU。MPS 下，导入 `otuformer` 会在 PyTorch 启动前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，因为部分抗锯齿重采样反向算子在 MPS 上未实现。若宿主进程先导入 `torch`，包已无法为其设置；但该宿主若自己在启动前导出该变量，回退仍然生效，包会把状态报告为未知而不是缺失。

### Shell 补全

安装 shell 补全：

```bash
otuformer --install-completion
```

支持的 shell：bash、zsh、fish

### 版本号

当前版本：`0.12.0`。

查看已安装版本：`otuformer --version`（或 `-v`）。

## 项目结构

当前包结构见 [`src/otuformer/`](src/otuformer/)；架构职责见
[总设计文档](docs/superpowers/specs/2026-03-29-otuformer-design.md)。

## 命令

| 命令 | 用途 | 文档 |
|------|------|------|
| `otuformer doctor` | 诊断环境与依赖状态。 | [doctor](#doctor-command) |
| `otuformer update` | 检查并安装最新发布版本。 | [update](#update-command) |
| `otuformer pretrain` | 自监督对比预训练（DINO/iBOT 风格）。 | [docs/commands/pretrain.cn.md](docs/commands/pretrain.cn.md) |
| `otuformer finetune` | 监督度量学习微调（`--loss` 选择目标函数）。 | [docs/commands/finetune.cn.md](docs/commands/finetune.cn.md) |
| `otuformer extract` | 提取图像嵌入向量（支持 ONNX 加速）。 | [docs/commands/extract.cn.md](docs/commands/extract.cn.md) |
| `otuformer cluster` | UPGMA 层次聚类为形态学 OTU。 | [docs/commands/cluster.cn.md](docs/commands/cluster.cn.md) |
| `otuformer annotate` | 应用专家校正，生成精化后的 OTU 标注。 | [docs/commands/annotate.cn.md](docs/commands/annotate.cn.md) |
| `otuformer diversity` | 计算群落 alpha 多样性指数。 | [docs/commands/diversity.cn.md](docs/commands/diversity.cn.md) |
| `otuformer cam` | 生成 GradCAM 等热图。 | [docs/commands/cam.cn.md](docs/commands/cam.cn.md) |
| `otuformer export` | 导出 ONNX 模型。 | [docs/commands/export.cn.md](docs/commands/export.cn.md) |
| `otuformer downstream classify` | 训练或续训 AdamW 线性头，以及预测、检索、kNN、拒判校准和离线评估。 | [docs/commands/downstream-classify.cn.md](docs/commands/downstream-classify.cn.md) |
| `otuformer downstream measure` | 测量整虫与部位：原始几何、可选双轴支持诊断（默认 `none`）、低值 KDE／稀少高值直方图筛选、独立联合／尾群对照、区域图、骨架路径与标定。 | [docs/commands/downstream-measure.cn.md](docs/commands/downstream-measure.cn.md) |
| `otuformer downstream segment` | 发现类别无关的前景候选，或训练一个冻结骨干的线性像素头，然后预测、导出并离线评估已保存掩膜。 | [docs/commands/downstream-segment.cn.md](docs/commands/downstream-segment.cn.md) |

分割训练默认 `--head-arch decoder`（upsample 4），预测默认 `--refine-boundaries guided --min-region-score 0.5`。guided 需要原始 RGB：缓存预测须提供可验证的 `--input-images-dir`，或显式使用 `--refine-boundaries none` 进行纯缓存预测。线性探针用 `--head-arch linear`，关闭分数过滤用 `--min-region-score 0`；已有 head 仍使用保存的架构。分割命令通过 `[Info]` 报告结果，通过 `[Saved]` 列出路径，屏幕与 `logs/downstream-segment-<operation>.log` 均有记录；训练同时写 `logs/epoch_metrics.segment.csv` 与 `logs/training_curves_segment.pdf`，日志分开记录 `encoder_device` 与 `head_device`（linear head 始终在 CPU）。数值 ID 标签始终保存在 `labels/`，可选显示直接保存到 `masked/`、`overlay/`、`crops/`，不重复生成 preview。`--save-object-crops none|separate|sheet|megacrops` 默认 none，启用时必须显式传值：separate 为每个 region 独立保存 RGBA 裁剪，sheet 按原图相对位置合并全部 region 并取联合紧边界，megacrops 按距离融合后每组各保存一张这样的透明裁剪（`--save-object-crops megacrops --megaregion-distance-px 5`，默认原图 5 像素）；旧的裸参数写法会报错。预测/评估的 `per_image.csv` 保留 `region_count`，新增 `megaregion_count` 和 `megaregion_distance_px`；跨类别按最近前景像素中心距离（含阈值）传递合并，不填缝、不改数值 mask。分组不保证等于真实虫子数，现有 count-reference 指标仍使用原 region/candidate 数。评估 CSV 按身份/覆盖、像素重叠、前景错误、边界/距离、计数/空图归类排列。`predict --categories Head` 仅保留最终 Head 预测，保留完整 ID/schema；`evaluate --categories Head` 使用完整真值报告 Head 及其前景均值（误检到其他类仍计入）。省略时选择全部类别，pixel_accuracy/混淆矩阵仍为全局。屏幕每轮只输出一行核心指标，增强/类别监督覆盖诊断项保留在 epoch CSV。`--save-masked-image none|black|binary` 与 `--save-overlay none|color|monochrome` 均默认 `none`，可选择原 RGB 背景前景涂黑、二值图或彩色/黑白轮廓。Discovery 提供 `--graph-threshold` 和 `--min-candidate-area-fraction`；semantic predict 提供 `--min-region-score` 与 `--min-region-area-fraction`（均默认 0），用于丢掉低概率或过小的区域，被剔除像素存为背景。CSV 未声明完整性时，用 `--assume-annotations-complete` 确认所选类别无漏标。新产物保留来源目录并替换原扩展名（`group/a.jpg` → `labels/group/a.png`），同名冲突在清理输出前拒绝；RLE `counts` 不是对象数。详见[分割指南](docs/commands/downstream-segment.cn.md)。两份跨命令契约有独立文档：[训练数据增强](docs/commands/training-augmentation.cn.md)（`pretrain` 与 `finetune` 共享的 `--augmentation` 与 `--orientation-policy` 行为）与 [嵌入指标](docs/commands/embedding-metrics.cn.md)（`pretrain`、`finetune` 与 `extract` 共享的指标）。新的 `pretrain` 运行还会从同步的学生/教师编码器配对出发，默认使用弱增强教师全局视图、`cross` 配对与 `0.08`–`0.11` 教师温度。该默认每个样本多两组弱增强裁剪，且在补丁目标激活时每步执行四次教师前向而不是两次；`--relational-teacher-views ordinary` 可恢复历史成本。关系损失默认只使用当前 batch；需要显式开启 `--relational-queue-size` 才会保留最近的教师观测、在启动前哈希已选数据集，并在续训时锁定 batch 大小与 RNG 状态，因此这类检查点需要支持队列的版本才能继续预训练。断点续训沿用记录中的配方，因此改变配方需要重新开跑。`otuformer extract` 还支持 v2 共享数据路径（`--label-csv`、`--coco-*`）：选择器只严格解析一次，并新增 `data_records.jsonl`、`data_validation.json` 与 `run_provenance.json`（[详见](docs/commands/extract.cn.md)）。`--output-kind spatial` 写出完整特征网格、实际几何、覆盖与诊断；`--spatial-input` 无需模型或原图即可重开产物做数值诊断。

## 许可证

自 v0.11.0 起，本项目按 [OTU-Former Research and Commercial Use License Notice](LICENSE) 分发：在保留本声明的前提下允许学术、教育与非商业研究使用；商业使用（包括企业内部使用、付费分析或咨询、商业再分发）需事先获得版权持有人的书面许可。这是 source-available 软件，**并非 OSI 认证的开源软件**；v0.11.0 之前发布的版本仍可按 MIT 许可证使用。
你运行软件产生的输出（嵌入、OTU/丰度表、多样性统计、图表、CAM 图像）不因本声明附加任何限制；检查点、导出的模型与第三方材料仍适用各自的条款。

## 联系方式

- 邮箱：`xtmtd.zf@gmail.com`

## 引用

如果您在研究中使用 OTU-Former，请引用：

```bibtex
@software{otuformer2026,
  author = {Zhang, Feng},
  title = {OTU-Former: Image-based Morphological OTU Delineation Toolkit},
  year = {2026},
  url = {https://github.com/xtmtd/OTU-Former}
}
```

预印本可查看：https://doi.org/10.64898/2026.04.28.721370
