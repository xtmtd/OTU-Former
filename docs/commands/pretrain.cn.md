# otuformer pretrain

[English](pretrain.md) | [中文](pretrain.cn.md)

## 目的

使用 DINO/iBOT 风格教师-学生 ViT 的自监督对比预训练。它在全局与局部裁剪上训练学生-教师骨干网络，并配合块级目标，无需任何标签。产出的检查点可用于初始化 `finetune`，也可直接交给 `extract` 使用。

## 示例

```bash
otuformer pretrain \
    --input-images-dir ./images \
    --out-dir runs/pretrain
```

```bash
otuformer pretrain --train-data images_union.csv --input-images-dir ./images \
    --out-dir runs/pretrain --resume runs/pretrain/SSL_latest.pth --max-epochs 100
```

```bash
# 基本用法
otuformer pretrain \
    --augmentation global-barcode \
    --input-images-dir ./images \
    --out-dir runs/pretrain

# 使用 CSV 指定训练子集
otuformer pretrain \
    --train-data images.csv \
    --input-images-dir ./images \
    --out-dir runs/pretrain

# 自定义模型与训练参数
otuformer pretrain \
    --input-images-dir ./images \
    --model-name vit_small_patch16_224 \
    --max-epochs 100 \
    --learning-rate 1e-3 \
    --batch-size 64 \
    --out-dir runs/pretrain
```

## 参数

### 输入与标识

### `--train-data`

- **用途:** 含 'image' 列的可选 CSV（路径相对于 --input-images-dir）。省略时递归使用 --input-images-dir 下的全部图像。`image` 是文本身份：裸写 `0001` 仍是 `0001`。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--input-images-dir`

- **用途:** 图像根目录。

- **类型/默认值/取值:** `Path`; 必填。

### 特征来源

### `--init-checkpoint`

- **用途:** 从已识别的 OTU SSL 检查点启动**新**运行，只迁移选定的 backbone 分支。与 --resume 互斥；head、优化器、调度和历史全部重新开始，源文件只做哈希、绝不修改。

- **类型/默认值/取值:** `str`; 默认 `none`（省略）。


### `--init-source`

- **用途:** 从 --init-checkpoint 迁移的分支：teacher（EMA）或 student。选定分支必须存在，绝不替换为另一分支。所选分支、文件摘要与来源身份记录在 `config.pretrain_initialization` 中，后续续训无需重新打开源文件。

- **类型/默认值/取值:** `str`; 默认 `teacher` · 取值： teacher / student。

### 模型

### `--model-name`

- **用途:** 学生/教师编码器使用的 timm 骨干网络名称。

- **类型/默认值/取值:** `str`; 默认 `vit_tiny_patch16_224`。


### `--register-tokens`

- **用途:** 适用于单一 CLS 的 timm VisionTransformer 的 register token：'none'（默认）、'0' 或 '4'。'none' 保持骨干网络自身架构（普通 ViT 没有 register，原生 register 模型保持其自身数量），并在保存的 args 中记为 null。显式 '0' 与 'none' 不同：在无 CLS 的骨干网络上会被拒绝。在原生 register 骨干网络上显式取值也会被拒绝。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： none / 0 / 4。


### `--out-dim`

- **用途:** SSL 投影头输出维度 D。在 relational 中它是投影宽度；在 DINO 中它是 `--use-projector-output` 提取出的瓶颈宽度，绝不是原型数量 K。

DINO 原型层仅用于训练：`--use-projector-output` 返回归一化后的 D 维瓶颈，K 维 logits 从不作为提取输出。

原型数量、目标机制与 KoLeo 权重都是记录下来的生效设置。`--resume` 时省略则继承、显式给出则必须一致；运行中途切换 EMA/Sinkhorn-Knopp 或修改 KoLeo 权重会被拒绝，relational 续跑保留本次请求的维度而不是继承已保存的维度。

- **类型/默认值/取值:** `int`; 默认 `256`。

### CLS 目标

### `--ssl-method`

- **用途:** CLS 蒸馏目标，同时作用于全局→全局与局部→全局配对，而不是选择整套训练配方。补丁目标由 `--patch-loss` 独立选择，但两者共享编码器和教师温度（iBOT 使用该温度）。`relational` 是本页描述的关系目标配方（同步的学生/教师配对、弱增强或普通教师视图、中心来源与 cross/full 配对），仍是新运行的默认值。`dino` 为可选方法：学生端去匹配由另一个全局裁剪构建的教师原型分布，因此同一个全局裁剪不会与自身配对。DINO 不是 relational 运行的续跑；省略该选项即继承 `--resume` 检查点中保存的方法，显式切换方法会在写入任何输出之前被拒绝。两种方法互斥：DINO 运行只保留两个全局视图、不更新关系中心，且在 `--ssl-method dino` 下传入 `--relational-teacher-views`、`--relational-center-source` 或 `--relational-pairing` 会报错。

- **类型/默认值/取值:** `str`; 默认 `relational` · 取值： relational / dino。


### `--lambda-local`

- **用途:** 局部裁剪 SSL 损失项的权重。

- **类型/默认值/取值:** `float`; 默认 `1.5`。

### 关系目标

### `--relational-teacher-views`

- **用途:** 用于构造关系目标特征的教师图像来源：`weak` 或 `ordinary`。新跑的有效默认值为 `weak`；`--resume` 时省略表示沿用检查点记录的值。

- **类型/默认值/取值:** `str`; 默认 `none`（`null`）；新跑的有效默认值 `weak`。


### `--relational-center-source`

- **用途:** 更新运行中 CLS 中心所使用的教师特征人群：`weak` 或 `ordinary`。`--resume` 时省略表示沿用检查点记录的值；新跑默认取教师视图来源，而 `ordinary` 教师视图只允许 `ordinary` 中心。

- **类型/默认值/取值:** `str`; 默认 `none`（`null`）；新跑的有效默认值为教师视图来源。


### `--relational-pairing`

- **用途:** 关系损失中求平均的全局学生/教师视图配对方式：`cross`（A 对 B、B 对 A）或 `full`（四组全取）。新跑的有效默认值为 `cross`。用于替代已移除的 disable-cross-view-loss 开关。

- **类型/默认值/取值:** `str`; 默认 `none`（`null`）；新跑的有效默认值 `cross`。


### `--relational-queue-size`

- **用途:** 可选的关系 FIFO 容量，以图像记录数计，最小为 0。新开运行省略即保持纯 batch 损失；正值在当前候选之外，为每个教师槽位追加该数量的最近教师观测。`--resume` 时省略即继承记录的有效容量（没有队列状态的检查点永久保持关闭），显式传入记录值则予以确认，其它取值一律拒绝。该方法仅适用于 relational：在 `--ssl-method dino` 下会被拒绝，显式的 `0` 也一样。启用后会在任何探针之前对整个已选数据集做哈希，要求每个根目录内的图像身份对应一行 CSV，并且这类检查点需要支持队列的版本才能继续预训练。

容量在一次运行内固定：没有 `auto` 模式、不按数据集推断默认值，也不做动态缩放、年龄淘汰或置信度加权。当前 batch（含同图对齐候选列）始终排在最前，每个关系有 `B + E` 个候选列而不是 `B` 个。

选择结果用 SHA-256 清单摘要锁定身份：重命名、重排、增删行或改变图像字节都会使启用队列的续训失败，而迁移图像根目录不影响。历史跨 epoch 保留，占用 `M` 条记录时成对槽位存储约 `2 * M * D * 4` 字节。

- **类型/默认值/取值:** `int`; 默认 `none`（`null`）；新跑的有效默认值 `0`（关闭）。

### DINO 目标

### `--dino-prototypes`

- **用途:** `--ssl-method dino` 的原型字典大小 K，与 `--ibot-prototypes`（默认 512）相互独立。两者都可调，都不从图像、物种或 OTU 数量推断：原型索引不是 OTU、不是解剖部位、也不是物种。K 远大于 batch 也是合法的，但分配内存随 K x 2B 增长、原型存储随 K x D 增长，没有自动内存预算。

K 远大于 2B 也是合法的，但分配内存随 K x 2B 增长、原型存储随 K x D 增长，没有自动内存预算。原型索引不是物种、不是解剖部位、也不是 OTU。在 relational 下显式使用会被拒绝（包括显式给出默认值），省略的取值在那里不产生任何作用。

- **类型/默认值/取值:** `int`; 默认 `64` · 取值： 大于等于 2 的整数。


### `--dino-centering`

- **用途:** DINO 教师目标机制。`ema` 从教师 logits 中减去一个指数滑动平均中心。`sinkhorn-knopp` 则把两个教师全局裁剪放在一起、用固定的三次迭代做分配平衡，并且不保留 EMA CLS 中心。两者是互斥替代，不是叠加操作，该选项也从不改变独立的 iBOT patch 目标。

Sinkhorn-Knopp 平衡的是软原型使用率，不是物种频率；小批量或同质批次提供的分配证据有限：完全相同的均匀预测也可能看起来“平衡”。该选项从不改变独立的 iBOT patch 目标。

- **类型/默认值/取值:** `str`; 默认 `ema` · 取值： ema / sinkhorn-knopp。

### 共享正则

### `--koleo-weight`

- **用途:** 可选的 KoLeo 正则项权重，作用于每个全局裁剪归一化后的骨干 CLS 特征，两个裁剪的损失相加。`0` 表示禁用并跳过全部近邻搜索，没有单独的开关。任何大于 0 的取值都会启用一个实验性项：它让默认提取所用的 CLS 空间更分散，但同时也会排斥同种个体与近重复样本；批量小于 2 时会被跳过；重复记录或重合向量可能贡献很大的单裁剪正值 `-log(1e-8*sqrt(H)+1e-8)`，从而主导求和后的梯度（以及裁剪后的步长）。建议先评估默认的 `ema`/无 KoLeo 基线，再逐项改变。

该正则项同时适用于两种预训练方法，与 `--ssl-method`、`--patch-loss` 无关，也不是微调特性；一旦其取值大于 0，整轮运行的 `patch_loss_fraction_of_total` 列都会作废，因为带符号的贡献不具备通常意义上的正损失占比。检查点把权重与三个 epsilon 常量作为一个四键组合记录：relational 在权重为 0 时四个键全部不写（缺失即其规范的“禁用”编码，旧版读取器仍可打开该文件），权重为正时四个键一起写入；DINO 在任何权重下都记录四个键。续跑一个不带该组合的 relational 检查点无法启用 KoLeo，请新开一轮。

- **类型/默认值/取值:** `float`; 默认 `0.0` · 取值： 大于等于 0 的有限值。

### 图像块目标

### `--coordinate-weight`

- **用途:** 跨视角 Coordinate 一致性项的权重（0 表示关闭）。必须有限且非负，整个运行期间固定。正值启用密集目标：在映射后的视角位置之间加入普通的未掩码 patch 到 patch 的 `1 - cos` 项，并启用几何交接。它叠加在 `--patch-loss` 之上，绝不替换。由于配方身份包含该权重，`--resume` 时修改权重会被拒绝。请按梯度压力而非损失量级来校准——详见"说明"中的"如何为密集目标选择权重"。

- **类型/默认值/取值:** `float`; 默认 `0.0`。


### `--dense-query-points`

- **用途:** 每张图像、每个有序视角对的对应点查询上限。有效 patch 中心少于该上限的视角会全部使用且不消耗抽样随机数，因此这是上限而非固定数量。当 `--coordinate-weight` 或 `--ranking-weight` 任一为正时适用，包括仅启用 ranking 的运行；两个权重都为零时显式提供该值会被拒绝。

- **类型/默认值/取值:** `int`; 默认 `49` · 取值： 1。49。


### `--ranking-weight`

- **用途:** NeCo 式近邻排序项的权重。0（默认）关闭该项且不导入任何可选包。正值启用排序目标，它叠加在已选的 --patch-loss 之上（绝不替换），并需要已验证的 'ranking' extra。排序器、其源码摘要与参考数量都会记入检查点，因此若已安装实现不再匹配，续训会失败。它实测的梯度压力远大于损失比值所暗示的量级；详见"说明"中的"如何为密集目标选择权重"。

- **类型/默认值/取值:** `float`; 默认 `0.0`。


### `--ranking-reference-points`

- **用途:** 排序目标每个样本的参考列表长度（2..49）。属于保存配方身份的一部分，修改需要新运行。有效池小于该值的样本使用整个池且不消耗抽样随机数；池少于两个条目时该样本的排序不可用，但不影响 Coordinate。

- **类型/默认值/取值:** `int`; 默认 `16` · 取值： 2。49。


### `--patch-loss`

- **用途:** 块级目标。'none'；'consistency'（默认；选取可见的同位置 patch 做归一化余弦回归，即掩码位置一致性，绝不做输入掩码）；'masked-feature'（对由 `--patch-target-preset` 选择的教师块 patch 目标做真正的连续掩码特征预测，默认最后四个块）；'ibot'（实验性的原型分布预测）。CLS 蒸馏目标由 `--ssl-method` 独立选择，但两者共享编码器和教师温度（iBOT 使用该温度）。

- **类型/默认值/取值:** `str`; 默认 `consistency` · 取值： none / consistency / masked-feature / ibot。


### `--patch-target-preset`

- **用途:** `masked-feature` 与 `ibot` 的有序教师块来源：`last`（最后一个完整块）、`last4`（末尾四个块）、`distributed4`（在 `D` 块骨干上取一层序号 `(k*D+3)//4`（`k = 1..4`）的四个块，例如深度 12 时为 `blocks.2, blocks.5, blocks.8, blocks.11`）。省略时 `masked-feature` 默认 `last4`、`ibot` 默认 `last`。`masked-feature` 与 `ibot` 接受同一组预设：`last` 为单一来源，不做均值也不请求中间层捕获。对 `none` 与 `consistency` 不适用。`last4` 与 `distributed4` 需要至少四个块的骨干。`--resume` 时省略该选项即继承已保存的选择：旧记录中 `masked-feature`（`patch_target_layers: 4`）按 `last4` 解释、`ibot` 按 `last` 解释，此时请求其他预设会报冲突，而不是改掉配方。解析后的预设及其有序块路径会写入检查点配置。历史字段 `patch_target_layers` 仅在四末尾块配方（masked-feature + `last4`）时写 `4`，其他选择（含 `distributed4` 与 `last`）一律为 `null`，不会指代本次未使用的来源。

- **类型/默认值/取值:** `str`; 默认 unset（按目标方式解析） · 取值： last / last4 / distributed4。


### `--masking-strategy`

- **用途:** 掩码几何，仅用于 masked-feature/ibot。'random' 独立采样 patch 位置；'blockwise' 合并有界矩形区域；'hybrid' 取一半 blockwise、一半随机位置。对 none/consistency 不适用；具体几何限制见本文档。

- **类型/默认值/取值:** `str`; 默认 `random` · 取值： random / blockwise / hybrid。


### `--mask-ratio`

- **用途:** 'auto' 或 (0, 1) 内的浮点数。所选块级目标使用的 patch 位置比例。新运行会把 'auto' 解析为 0.30（v0.6.x 默认 0.50）。consistency 用它作为可见同位置比例，masked-feature/ibot 用它作为被掩码的学生输入比例。 `auto` 或 (0, 1) 内的浮点数。新运行 `auto` 解析为 0.30（v0.6.x 为 0.50）；旧检查点续训保留其记录值（缺失时为 0.50）

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto，或 (0, 1) 内的浮点数。


### `--ibot-prototypes`

- **用途:** 实验性 ibot 模式的原型字典大小：任意 >= 2 的整数，默认 512。字典越大越适合更大的数据集（例如 4096 或 16384）；取 2 的幂只是习惯而非要求。对其他块级模式不适用。

- **类型/默认值/取值:** `int`; 默认 `512`。


### `--lambda-mask`

- **用途:** 块级损失项的权重。ibot 的交叉熵与余弦块级损失量级不同，因此使用 --patch-loss ibot 时通常要调低（例如 0.25-0.5）。

- **类型/默认值/取值:** `float`; 默认 `1.0`。

### 优化

### `--max-epochs`

- **用途:** SSL 预训练总 epoch 数。

- **类型/默认值/取值:** `int`; 默认 `50`。


### `--learning-rate`

- **用途:** 学生网络基础学习率；`--lr-schedule` 以它为起点构建逐次更新的轨迹。
- **兼容别名:** `--lr`

- **类型/默认值/取值:** `float`; 默认 `0.0005`。


### `--weight-decay`### `--weight-decay`

- **用途:** AdamW 权重衰减系数。

- **类型/默认值/取值:** `float`; 默认 `0.05`。


### `--no-norm-bias-weight-decay`

- **用途:** 让 bias 与归一化层的 affine 参数不做权重衰减。省略该选项即保持历史行为：对所有可训练参数统一套用 `--weight-decay`。两种 SSL 方法均适用，并且仍然只做一次联合梯度裁剪。续跑时省略会继承已保存的策略；请求的其他 `--weight-decay` 不会生效，改变开关策略本身会被拒绝。

参与豁免的归一化模块包括 LayerNorm、GroupNorm、BatchNorm、InstanceNorm 以及可用时的 RMSNorm。token、通用 scale 与 DINO 的 prototype 方向仍保留衰减；系数、LR/EMA 调度与裁剪阈值均不变。

- **类型/默认值/取值:** `bool`; 默认 `false`。


### `--warmup-epochs`

- **用途:** cosine 衰减前的 warmup 长度（epoch），允许有限非负小数，仅 warmup-cosine 使用。省略时 warmup-cosine 解析为 3、constant 解析为 0；显式 0 关闭 warmup。按 floor(warmup_epochs x 每 epoch 更新数) 换算，因此极小的值可能预热 0 次更新。与 `--lr-schedule constant` 同时给出显式非零值会被拒绝。

- **类型/默认值/取值:** `float`; 解析器默认 `3`；有效默认 warmup-cosine 为 `3`，constant 为 `0`。

- **约束/影响:** 换算结果以计划更新总数为上限；续跑按已保存的 warmup 更新数重放，不重新计算，显式冲突值会被拒绝。动量与 teacher 温度调度不受影响。


### `--lr-schedule`

- **用途:** 学习率调度：warmup-cosine（默认）或 constant。warmup-cosine 保留历史的 0.1x 线性 warmup 与离散 cosine 衰减到 0.01x；constant 全程保持 `--learning-rate`。只改变学生学习率；动量和 teacher 温度调度不变。续跑保持已保存的模式。

- **类型/默认值/取值:** `str`; 默认 `warmup-cosine` · 取值： warmup-cosine / constant。

- **约束/影响:** 显式切换调度，或未知／矛盾的已保存调度元数据，都会在写出任何输出之前失败。


### `--teacher-momentum`

- **用途:** 初始 EMA 动量。

- **类型/默认值/取值:** `float`; 默认 `0.995`。


### `--teacher-momentum-end`

- **用途:** 最终 EMA 动量。

- **类型/默认值/取值:** `float`; 默认 `0.999`。


### `--student-temp`

- **用途:** 学生温度。

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--teacher-temp-start`

- **用途:** 初始教师温度。新跑的有效默认值为 0.08；`--resume` 时省略表示沿用检查点记录的值。该温度由全局关系损失、局部关系损失以及 ibot 目标锐化共享。

- **类型/默认值/取值:** `float`; 默认 `none`（`null`）；新跑的有效默认值 `0.08`。


### `--teacher-temp-end`

- **用途:** 最终教师温度。新跑的有效默认值为 0.11；`--resume` 时省略表示沿用检查点记录的值。

- **类型/默认值/取值:** `float`; 默认 `none`（`null`）；新跑的有效默认值 `0.11`。


### `--teacher-temp-warmup-ratio`

- **用途:** 教师温度从起始值爬到结束值所占的计划步数比例，闭区间 [0, 1]。取 0 表示完全不做爬升，取 1 表示没有平台期。`--resume` 时省略表示沿用检查点记录的值。

- **类型/默认值/取值:** `float`; 默认 `0.7`。

### 数据增强

### `--augmentation`

- **用途:** 数据增强配置：global-barcode、color-robust 或 legacy。新运行默认 global-barcode。省略则在 --resume 时继承已保存的配置。color-robust 可能抑制诊断性体色、色斑或金属光泽；legacy 复现 0.2.1 并保留其历史变换。

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： global-barcode / color-robust / legacy。


### `--orientation-policy`

- **用途:** 每个全局与局部视图的方向策略：invariant 或 sensitive。新运行默认 sensitive。省略则在 --resume 时继承已保存的策略。 所有全局与局部视图的方向策略（对 `legacy` 无变换效果）：`sensitive`（新运行默认；旋转 `[-15°, 15°]`，不做水平翻转）或 `invariant`（可选加入的宽角度旋转与翻转）；`--resume` 时省略则继承已保存策略

- **类型/默认值/取值:** `str`; 默认 `none` · 取值： invariant / sensitive。


### `--global-crop-size`

- **用途:** 全局裁剪分辨率。'auto' 在新运行时解析为骨干网络的原始输入尺寸，在 --resume 时解析为检查点记录尺寸。常见取值：224、384、448（例如 patch-14 模型用 518）。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto，或整数（常用：224 / 384 / 448；518 仅适用于 patch-14）。


### `--local-crop-size`

- **用途:** 局部裁剪分辨率。省略时新运行使用 96，--resume 时继承检查点数值。必须能被骨干网络的 patch 尺寸整除（例如 patch-14 模型用 98 或 112）。

- **类型/默认值/取值:** `int`; 默认 `none` · 取值： 能被 patch 尺寸整除的整数。


### `--local-crops`

- **用途:** 局部裁剪数量。省略时新运行使用 6，--resume 时继承检查点数值。

- **类型/默认值/取值:** `int`; 默认 `none`。

### 验证与检查点

### `--save-every-epochs`

- **用途:** 每 N 个 epoch 保存一次检查点。

- **类型/默认值/取值:** `int`; 默认 `10`。


### `--keep-last-checkpoints`

- **恢复保留规则：** 旧分支中高于当前 epoch 的文件保持不变且不占 N 个名额，保护本次新发布的编号 checkpoint；目录实际文件数可能超过 N。

- **用途:** 仅保留最后 N 个检查点。

- **类型/默认值/取值:** `int`; 默认 `10`。

### 评估与报告

### `--log-every-n-steps`

- **用途:** 每 N 次迭代记录一次指标。

- **类型/默认值/取值:** `int`; 默认 `5`。


### `--visualize-data`

- **用途:** 含 'image' 列与可选 'label' 列的 CSV，用于周期性嵌入指标与 UMAP。无标签时只生成 UMAP。省略时若有 --train-data 则复用。

- **类型/默认值/取值:** `Path`; 默认 `none`。


### `--extract-size`

- **用途:** 周期性指标与 UMAP 嵌入提取的图像尺寸。'auto' 使用模型的 img_size。常见取值：224、384、448（例如 patch-14 模型用 518）。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto，或整数（常用：224 / 384 / 448；518 仅适用于 patch-14）。


### `--metrics-sample-size`

- **用途:** 周期性指标与 UMAP 的最大样本数（<=0 表示不设上限）。

抽样在解码任何图像之前完成：启动时冻结评估行的顺序、解析后的路径与标签，再沿用原有的带种子、排序后的子集规则。因此大于上限的清单不会被完整解码，运行中修改 CSV 也不会改变本次评估的样本集合；下一次调用（包括 `--resume`）会重新读取。所有选中的路径必须已经是存在的文件，且该校验覆盖整份清单，而不只是抽样后的行。

如果清单无法准备（缺失、格式错误、引用歧义或不是文件），运行只打印一条警告，本次调用跳过周期性嵌入评估并继续训练。每个完成的 epoch 仍会在终端打印 `epoch_complete` 摘要，但 `logs/metrics.pretrain.csv` 只在成功的周期评估保存时写入一行合并的训练与嵌入指标；不再写每轮占位行。`--disable-embedding-metrics` 也会跳过嵌入评估、周期 UMAP 与清单准备，此时指标 CSV 只保留表头。

- **类型/默认值/取值:** `int`; 默认 `10000`。


### `--umap-n-neighbors`

- **用途:** UMAP n_neighbors。

- **类型/默认值/取值:** `int`; 默认 `15`。


### `--umap-min-dist`

- **用途:** UMAP min_dist。

- **类型/默认值/取值:** `float`; 默认 `0.1`。


### `--umap-metric`

- **用途:** UMAP 投影的距离度量。常见选择：cosine、euclidean。

- **类型/默认值/取值:** `str`; 默认 `cosine` · 取值： cosine / euclidean。


### `--visualize-class-number`

- **用途:** UMAP 图中显示的最大类别数。

- **类型/默认值/取值:** `int`; 默认 `20`。


### `--disable-embedding-metrics`

- **用途:** 预训练期间关闭周期性嵌入指标与 UMAP 生成，以减少运行时开销。

- **类型/默认值/取值:** `bool`; 默认 `false`。

### 运行时与可复现性

### `--batch-size`

- **用途:** 批量大小。

- **类型/默认值/取值:** `int`; 默认 `32`。


### `--num-workers`

- **用途:** 训练 DataLoader 的工作线程数。周期性评估与 UMAP 提取是串行的，忽略该值；评估图像在主进程中打开。

- **类型/默认值/取值:** `int`; 默认 `4`。


### `--cpus`

- **用途:** PyTorch/MKL 使用的 CPU 线程数。

- **类型/默认值/取值:** `int`; 默认 `8`。


### `--device`

- **用途:** 设备：auto / cpu / cuda / mps。

在 Apple GPU 上，PyTorch 未实现部分抗锯齿重采样反向算子。导入 `otuformer` 包会在 PyTorch 初始化之前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，使这些算子回落到 CPU 运行。该开关在 MPS 后端启动时锁定，何时生效取决于进程：包只能在那一刻之前设置它，宿主进程若先导入 `torch`，包就来得太晚。若这类宿主自己在启动前导出该变量，回退实际可以生效；包看不到这一点，因此把状态报告为未知，而不会声称未受保护。在 MPS 上运行时，只要状态不是 `ARMED` 就会警告一次：`DISABLED` 提示变量被显式关闭，`UNKNOWN` 提示本进程无法确认开关是否生效，而不会断言操作者没有设置。

- **类型/默认值/取值:** `str`; 默认 `auto` · 取值： auto / cpu / cuda / mps。


### `--seed`

- **用途:** 随机种子。

- **类型/默认值/取值:** `int`; 默认 `42`。

### `--deterministic`

- **用途:** 在所选模式实际执行 PyTorch 模型时启用严格确定性内核。拒绝不支持的操作、未满足的 CUDA 前置条件，以及仅缓存、纯表格、仅 ONNX 或离线等非 PyTorch 模式；不会关闭随机增强，也不承诺跨设备逐位复现。

- **适用:** `pretrain`
- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 严格模式仅在本次调用期间修改进程级 PyTorch 内核标志，成功或失败时都会恢复；不支持的操作会显式失败。


### 输出与安全

### `--out-dir`

- **用途:** 输出目录。

- **类型/默认值/取值:** `Path`; 默认 `runs/pretrain`。


### `--resume`

- **用途:** 续跑预训练的中断检查点路径。必须使用同一输出目录与已记录的数据/设置：快照被修改或缺失时拒绝恢复而不是部分恢复；省略的设置继承已保存值。

- **类型/默认值/取值:** `str`; 默认 `none`。
- **约束/影响:** 当快照身份、必需输入或不可变的拟合设置不一致时会拒绝恢复；允许提高 epoch 目标、修改保存间隔，或分支到新的输出目录。


### `--overwrite`

- **用途:** 预检后清空已存在的非空输出目录。执行失败会保留部分输出；不能与 --resume 同时使用。

- **类型/默认值/取值:** `bool`; 默认 `false`。
- **约束/影响:** 预检在任何删除之前执行；执行失败会保留部分输出。


## 输入

`--input-images-dir` 是图像根目录；可选的 `--train-data` 是含 `image` 列的 CSV，路径相对于该根目录。不提供 `--train-data` 时使用根目录下全部图像，无标签图像会被赋予合成的 `NA_<index>` 标签。`--visualize-data` 是可选的独立 CSV，用于周期性指标与 UMAP。

## 输出

- `logs/pretrain.log` — 运行日志
- `SSL_latest.pth`、`SSL_epoch_*.pth` — 模型检查点，写入 `--out-dir` 根目录（不存在 `checkpoints/` 子目录，也没有 `SSL_best.pth`）
- `logs/metrics.pretrain.csv` — 每次评估保存时合并写入的周期嵌入指标与完成 epoch 训练摘要
- `logs/instant_metrics.pretrain.csv` — 每次迭代的训练指标
- `logs/training_curves_pretrain.pdf` — 训练曲线图
- `logs/umap.train.epoch_<N>.pdf` — 周期 UMAP 图（未禁用时）

### 每次迭代的训练指标

`logs/instant_metrics.pretrain.csv` 增加每轮恒定的 `ssl_method`、`dino_centering`、`koleo_weight` 设置，以及 CLS 诊断、加权分量损失与 KoLeo 状态/计数；其采样 step 的含义不变。`logs/metrics.pretrain.csv` 为评估保留嵌入列，并追加训练字段（`total_epochs`、`optimizer_update`、`train_loss`、`elapsed_seconds`，以及语义化优化器学习率列：单优化器组为 `lr`，权重衰减分组为 `decay_lr`/`no_decay_lr`）。每次成功的评估保存只写一行（默认每 `--save-every-epochs`，另加最后 epoch），将该 epoch 的嵌入指标与训练摘要合并写入；不再写每轮占位行，也不写 monitor/best 列。`train_loss` 是实际应用优化器目标值的均值，不是采样 step 行的均值。每个完成的 epoch 仍在终端 `epoch_complete` 行显示目标、epoch 平均 `global_loss`/`local_loss`/`mask_loss`（与进度条分量一致）、进度条最后显示的余弦相似度（`cos`，仅 relational）和教师 EMA 动量（`mom`）、语义化学习率和耗时；pretrain 没有 monitor/best 字段，因此不再打印 `n/a`。Pretrain 没有最佳选择器；曲线以 final/latest 标出最后完成的 epoch，并用完整 epoch 历史绘制目标和 LR 面板。已识别的旧表头会迁移并保留历史单元格，同时把旧优化器分组列映射为语义化 LR 名称。恢复训练时，曲线仅展示本次调用新追加的数据与本次完整 epoch 摘要。既有 CSV 行缺少可持久验证的 checkpoint 分支来源，因此即使是正常顺序恢复，也会提示并保守省略旧曲线；原始 CSV 历史保持不变，不用采样即时行伪造缺失历史。

- 迁移后行上的空白 `ssl_method` 表示未知/未记录，而不是“relational”：续跑时的调用参数不会回填到历史行。
- 在已记录方法下，空白的不适用设置表示 N/A（例如 relational 下的 `dino_centering`），JSON 形式记为 `null`，而不是观测到的 0。`koleo_weight` 是共享设置，因此新行都会以数值记录，包括 `0`；正则项禁用时 KoLeo 损失单元保持空白。
- `teacher_center_norm` 与 `cosine_similarity` 仅属于 relational；DINO 记录 `cls_center_norm`（仅 EMA）并显示 `COS=N/A`，启动时的 `[Info] Initial cosine similarity` 仍然打印。
- `global_loss_weighted` 与 `global_loss` 有意相等，因为不存在全局权重；`local_loss_weighted` 则包含 `lambda_local`。
- `cls_prototype_perplexity` 只描述教师分配边缘分布：Sinkhorn-Knopp 部分强加了平衡，完全相同的均匀预测也可能看起来“平衡”，因此它既不能证明没有塌缩，也不是学到形态结构的证据。

KoLeo 数值带符号，其贡献不具备通常意义上的正损失占比；一旦 `koleo_weight > 0`，旧的 `patch_loss_fraction_of_total` 列在整轮运行中都记为 N/A，包括因批量过小跳过 KoLeo 的批次。KoLeo 禁用时保留原有的正占比含义。

两种方法的 KoLeo 状态都是 `active`、`disabled` 与 `skipped`。默认的 relational 运行现在写入 `koleo_weight=0` 与状态 `disabled`，而历史行写的是空白权重与 `not-applicable`；这是有意的报表变化，历史行不会被重写或回填。权重为 0 时它不改变任何训练数值，也不新增检查点键。

续跑后的即时指标文件可以同时包含历史空白身份行与当前带标签的行，CSV 两者都会保留，但恢复后的曲线只使用本次调用数据。外部合并分析必须保留这些未知分组（例如 `dropna=False`）而不能自行推断；损失量级也不可在不同方法或不同目标机制之间当作同一目标来比较。

较早的 OTU-Former 版本可能忽略 DINO 身份与目标状态，通过宽松加载把 DINO 检查点当作 relational 续跑。请只用明确支持该格式的版本续跑 DINO；新的加载器无法保护被旧版本打开的文件。

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

## 说明

**密集目标权重（Coordinate / NeCo 式 ranking）。** `--coordinate-weight` 与 `--ranking-weight`
是各自量纲上的叠加项，看起来很小的权重也可能占主导。**请按梯度压力校准，而不是按损失比值。**
损失比值是个弱代理：在下述实测运行里，加权后的 Coordinate 损失只占既有损失的
约 6–7%，但其梯度占骨干梯度范数的约 9%；加权后的 ranking 损失占既有损失约 26%，其梯度却占约 8.5%。
损失量级与梯度压力不可互换，而且两者都不能说明该目标是否有效。

自行测量方法：跑一段短 pilot，在联合裁剪之前，分别比较每个密集项对骨干参数产生的梯度范数与既有损失产生的梯度范数。
普通日志**不含**这个拆分——缓存的标量无法被分解为各目标梯度——因此它需要一次专门的诊断通行，并且不要放进生产日志。

实测候选设置，校准目标刻意保守，取骨干个体梯度压力的中位约 8–10%：

| 项 | 权重 | 加权梯度压力中位占比 | 加权损失占既有损失比例 |
| --- | --- | --- | --- |
| `--coordinate-weight` | 1.0 | 9.2% | 6.3–7.0% |
| `--ranking-weight` | 0.5 | 8.5% | 25.4–26.2% |

这些设置是**有界候选值，既不是推荐默认值，也不是最优点**：它们在空间评估之前就已冻结，因此并未针对下游结果调优。
在此权重下，21 步内的观测原始值为 `dense_coordinate_loss_raw` 0.24–0.33、`dense_ranking_loss_raw` 2.32–2.63，
`dense_min_rho` 0.65–0.71、`dense_min_norm` 21–38、`dense_ranking_min_probability` 2.8e-5–2.4e-4，
参考池短缺样本数为 0。

当前日志中的 Coordinate `dense_min_norm`，是在参与计算的行和视角对中，对选中的原始 student 中心向量、
插值权重大于零的原始 teacher contributor，以及插值后、L2 前的 teacher 混合向量三类范数取最小值。
Coordinate 没有参与样本时该单元格留空。ranking 投影空间的范数使用独立列。
此定义说明当前日志；上面的历史数值仍绑定其记录的源码。守卫修改后的当前生产吞吐尚未重新测量。

绑定的是**一次具体测量**，而不是"当前代码"。该次测量的身份：

- **代码**：git HEAD `edf95b4`，测量时工作区以 227 个文件的 SHA-256 清单记录。数值相关模块：
  `dense_geometry.py 07e741cb`、`dense_objective.py 548940aa`、
  `neighbor_ranking.py a66d247f`、`pretrain_loop.py 7bc034d8`、
  `pretrain_recipe.py 03dd64da`、`dense_recipe.py abe20155`、
  `cli/pretrain.py 6403eebac`（各摘要前 8 位十六进制）。
- **数据**：`examples/Epidorcus/figs.csv`，SHA-256 `60c56316…`，共 230 行、两个标签
  （`Epidorcus_gracilis`、`Epidorcus_tonkinensis`）；每张图像的摘要记录在运行目录旁。
- **起始权重**：`runs/pretrain/SSL_latest.pth`，SHA-256 `4f4bc3fb…`，
  epoch 49 / iteration 350，`--init-source teacher`。
- **环境**：torch 2.12.1、MPS、seed 42、3 个 epoch / 21 步、warmup 1、
  `--patch-loss consistency`、`--augmentation global-barcode`、
  `--orientation-policy sensitive`、`--batch-size 32`、224 px 全局、96 px 局部、
  6 个局部裁剪、`--dense-query-points 49`、`--ranking-reference-points 16`。
  完整 argv 记录在运行目录的 `*_invocation.json`。

该**配置**可用下面的命令重跑。这是 joint 用例（`1.0` + `0.5`）；Coordinate-only 与
ranking-only 用例仅两个权重不同：

```bash
otuformer pretrain --train-data examples/Epidorcus/figs.csv \
  --input-images-dir examples/Epidorcus/images --out-dir runs/<your-run> \
  --init-checkpoint runs/pretrain/SSL_latest.pth --init-source teacher \
  --max-epochs 3 --warmup-epochs 1 --patch-loss consistency --batch-size 32 \
  --global-crop-size 224 --local-crop-size 96 --local-crops 6 \
  --augmentation global-barcode --orientation-policy sensitive --seed 42 \
  --device mps --num-workers 4 --cpus 12 --log-every-n-steps 1 \
  --save-every-epochs 3 --keep-last-checkpoints 1 --disable-embedding-metrics \
  --coordinate-weight 1.0 --ranking-weight 0.5 \
  --dense-query-points 49 --ranking-reference-points 16
```

该命令有两处边界：

- 它复现的是**配置**，不是受控对照。原实验用 fork 的 RNG（`fork_rng`）隔离 ranking head
  初始化，使四个用例共享同一配对增强流；直接用 CLI 运行时 head 由当前全局 RNG 初始化，
  同 seed 下四个用例不再共享逐字节相同的第一批数据。要复现配对对照，需要实验驱动脚本，
  而不是这条命令。
- 这些数字是单次运行测量，不是预期值：换机器或设备重跑，计时会不同，数值也可能略有差异。

清单、调用命令、逐步 CSV/PDF 与校准产物属于本地运行产物（`runs/` 不随仓库分发）。
测量之后，校验与报告相关文件发生了变化（严格恢复校验、状态词表与 PDF 面板）；它们不改变密集目标的数值，
但任何对 `dense_geometry.py`、`dense_objective.py`、`neighbor_ranking.py` 的改动，
或对上上限、骨干、批形状、增强的改动，都会使上表失效，必须重新测量。

**扩展规模前先看成本。** 在同一次带仪器运行中，21 步的基线约 18 秒，而 Coordinate 277 秒、ranking 424 秒、
joint 477 秒——单步耗时约放大 16 倍 / 24 倍 / 27 倍，主导因素是密集通路本身，而不是排序器单独一项。
在规划生产长度训练之前，先解决密集通路的性能瓶颈，并且按目标形状实测，不要用这一次外推。

启用运行会在 `logs/instant_metrics.pretrain.csv` 中记录 `dense_coordinate_loss_raw`、
`dense_coordinate_loss_weighted`、`dense_ranking_loss_raw`、`dense_ranking_loss_weighted`，与 `global_loss` 并列，
并把额外的诊断页渲染进 `logs/training_curves_pretrain.pdf`。这些界面展示的是密集项自身的量级，
并不提供上述按目标的梯度拆分。

**patch 级目标（v0.7.0）。** `--patch-loss` 选择 patch 目标：

| `--patch-loss` | student 输入 | 目标 |
|---|---|---|
| `none` | 未遮挡 | 无 patch 目标 |
| `consistency`（默认） | 未遮挡 | 在选中的可见同位 patch 上做归一化余弦回归 |
| `masked-feature` | 遮挡 | continuous masked feature prediction（连续掩码特征预测） |
| `ibot`（实验性） | 遮挡 | 原型分布预测 |

`consistency` 选择完全可见的 patch 位置，因此它是 **masked-position patch
consistency**，而不是 masked image modeling：student 仍能看到被选中的每个像素。
`masked-feature`（即 continuous masked feature prediction）与 `ibot`
（实验性）会在位置编码之前把选中的 student patch embedding 替换为可学习的 mask
token，因此 student 看不到被选中的内容，但位置信息保留。`masked-feature` 的
teacher 目标是由 `--patch-target-preset` 选择的 teacher 块的 L2 归一化均值
（默认最后四个块；选择 `last` 时只有一个来源，因此不做均值）。iBOT 预测 teacher 的
中心化原型分布
（`--ibot-prototypes`，默认 512；任意 >= 2 的整数，数据集越大可用越大），使用移动平均中心。
`masked-feature` 与 `ibot` 互斥，不会叠加。

`--masking-strategy` 为 `masked-feature` 与 `ibot` 选择真实遮挡几何；对 `none`
与 `consistency` 无效：

- `random`（默认）——每个样本、每个 global view 独立采样 `round(ratio * N)` 个
  互不重复的 patch 位置。
- `blockwise`——每轮生成二到四个矩形提案，重叠部分合并。合法矩形的边长至少为 2
  个 patch，长宽比在 `[0.5, 2.0]` 内，面积不超过 `floor(0.20 * N)` 个 patch。
  重叠只计一次，最后裁剪或随机填充到恰好 `round(ratio * N)` 个位置。若网格无法
  容纳任何合法矩形（例如 `4 x 4`：最大块面积为 3，而 `2 x 2` 块需要 4），会在
  训练循环开始前报错，而不是静默降级为 `random`。
- `hybrid`——先取恰好 `floor(target / 2)` 个块状位置，再随机填充到目标数量。

所有策略都会把数量限制为至少遮挡一个、至少保留一个可见 patch。

`--lambda-mask`（默认 `1.0`）是 patch 损失的权重。iBOT 的交叉熵与余弦类 patch
损失不在同一量级，因此使用 `--patch-loss ibot` 时通常需要调低（例如 `0.25`-`0.5`）。
不同 patch 模式的损失值不可直接比较。

**迁移提示：`--mask-ratio` 现在默认 `auto`，新运行会解析为 0.30，而 v0.6.x 的
默认值是 0.50。** 恢复旧检查点会保留其记录的比值（缺失时为 0.50），且不能切换到
`masked-feature` 或 `ibot`。对 `consistency`，`--mask-ratio` 是参与损失的可见同位
比例；对 `masked-feature`/`ibot`，它是被替换为 mask token 的 student patch 比例。
显式传入当前模式不使用的选项会被拒绝，而不是静默忽略。

**可选 register token（v0.10.0）。** `--register-tokens` 对合格的单 CLS timm
`VisionTransformer` 接受 `none`（默认）、`0` 或 `4`。`4` 会新增四个可训练 register，并迁移单 CLS
的预训练骨干：register token 保留其原生初始化，而所有 CLS/patch/block 权重与位置
保持不变。`none` 保留骨干网络自身结构，原生 register 模型会保留自身数量；对原生
register 或无 CLS 的骨干传入显式值会被拒绝，DINOv3/Eva 骨干不被该选项支持。
register 永远不是图像 patch：`patch-topk`、`attention-pool` 提取、CAM reshape 与
patch 目标都会跳过所有前缀 token（`backbone.num_prefix_tokens`）。新的 attention-pool
checkpoint 会记录其 patch 策略（`num_prefix_tokens`、`register_tokens`、
`prefix_excluded`、`attention_pooling_type`）并保存到带策略标签的同级文件，因此
在不同 patch 集上训练的 pool 不会被静默复用。ONNX 导出还会在同一输入上比对 CPU
FP32 PyTorch 与 CPU ONNX Runtime（`atol=1e-4`、`rtol=1e-3`），并在
`export_report.json` 中记录 `validation_status`、`max_abs_diff` 与 register 数量。微调运行的 register 布局属于 v0.9.0 伪标签实验同一性的一部分，因此 finetune#2 必须从具有相同 patch 集合的源初始化。

`masked-feature` 与 iBOT 会为每个 global view 增加一次 masked student 前向，在默认
的两 global / 六 local 裁剪布局下，student 编码器计算量约增至 1.65 倍。
extract、finetune、CAM、export 均未改变：默认仍使用原始 CLS token，它们从不加载
训练专用的 patch 状态，也从不调用 mask token、predictor 或 iBOT head。预训练与
预训练续训仅支持标准 timm ViT 骨干网络。v0.7.0 的续训是严格的：patch 模式、解析后的
比值、遮挡策略、原型数量以及固定的 target/center 设置都必须与检查点一致，
`masked-feature`/iBOT 检查点必须携带其 `patch_objective` 状态。v0.7.0 检查点会完整往返 RNG 状态；旧检查点
只能尽力恢复并会给出警告。

这些目标属于自监督上下文特征预测，本身并不建立解剖部位语义或稠密形态学监督，
v0.7.0 也不对稠密表示做出任何声明。

当 `--visualize-data` 没有 `label` 列时，周期性监督指标会被跳过，但仍会基于可视化嵌入生成 UMAP。

周期性评估在启动时依据配置的清单准备一次，后续保存 epoch 不会重试。若准备失败，运行只警告一次并在没有周期性评估的情况下继续训练；修复 CSV 或图像路径后，在下一次调用（`--resume` 会重新读取清单）中生效。

如需加入新图像继续预训练，请创建同时包含旧图和新图的 CSV，保持相同的
`--out-dir`，使用最新 checkpoint 的 `--resume`，并增加 `--max-epochs`：

扩展训练可以使用更大的合并数据集；原计划的中断恢复则需要保持原来的
DataLoader 长度。只用新增图像训练虽然可行，但可能遗忘已有数据。

**局部视图的续训继承。** `--resume` 时，省略的 `--local-crop-size` 与 `--local-crops` 继承 checkpoint 已保存的值；显式指定冲突值会报错，修改这些值需要开启新运行。

兼容性是单向的：本代码可以续训更早的检查点，但更早的训练器读取新检查点时会忽略 `config.relational_target_config`，因此不会恢复弱视图/`cross` 配方。接受该文件并不等于配方被保留。

扩展被中断后回到原 `--max-epochs`，教师温度爬升会按重写后的计划长度重建，而不是原计划长度，因此即使端点与配方不变，逐步 schedule 也可能不同。扩展运行时沿用继承的最终温度，不重新爬升。

**关系目标配方。** 新跑从同步的学生/教师配对出发，默认使用两个独立采样的弱增强教师全局视图构造关系目标特征、`cross` 全局配对，以及 `0.08` 到 `0.11` 的教师温度。断点续训会恢复保存的学生/教师配对而不重新同步，并沿用记录中的配方；改变配方需要重新开跑。

三个独立控制项分别选择构造目标的教师图像（`--relational-teacher-views`）、更新运行中 CLS 中心的教师特征人群（`--relational-center-source`）以及损失中求平均的全局视图配对（`--relational-pairing`）。`--relational-teacher-views ordinary` 要求 `--relational-center-source ordinary`。`--resume` 时省略的选项沿用检查点配方，显式给出且冲突的值会报错。

补丁目标仍以普通全局视图为输入：在固定教师状态、普通视图与掩码的前提下，`--patch-loss consistency` 与 `--patch-loss masked-feature` 的目标不受弱增强教师视图影响。这是输入路径隔离，不是不变性保证——额外的弱增强裁剪会共用同一条随机流，共享骨干也仍在更新，因此整体训练轨迹与块级损失都会变化。教师温度是共享的，`--patch-loss ibot` 的目标锐化和局部关系损失同样跟随它。启用弱视图且补丁目标激活时，每步执行四次教师前向而不是两次，并且每个样本多一组弱增强裁剪，训练时间与激活显存随之上升；`--relational-teacher-views ordinary` 保持历史上的两次。`cosine_similarity` 即时指标仍然是普通学生 A 与中心化后的普通教师 A 的余弦。

分阶段评估：先比较历史目标配方与合并后的新默认值；其余四种组合为按需诊断，不自动跟做；六种组合都使用同一初始同步配对，因此无法衡量初始化改动的影响。

| 组 | 选项 |
| --- | --- |
| 历史目标配方基线 | `--relational-teacher-views ordinary --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| 合并后的新配方 | `--relational-teacher-views weak --relational-pairing cross --teacher-temp-start 0.08 --teacher-temp-end 0.11` |
| 弱目标 + 普通中心 | `--relational-teacher-views weak --relational-center-source ordinary --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| 弱目标 + 弱中心 | `--relational-teacher-views weak --relational-center-source weak --relational-pairing full --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| 仅配对 | `--relational-teacher-views ordinary --relational-pairing cross --teacher-temp-start 0.04 --teacher-temp-end 0.07` |
| 仅共享温度 | `--relational-teacher-views ordinary --relational-pairing full --teacher-temp-start 0.08 --teacher-temp-end 0.11` |

`0.001..100` 区间是新跑请求的验收策略，既不是数值保证，也不是续训规则：检查点可以记录区间外的值（例如 `0.0009`），该值会被继承、原样重存，并接受与之相等的显式请求。始终生效的是数值安全——正的有限端点，其 float32 关系归约上界要能容纳本次运行的实际 batch；这一按运行的检查只能在执行时确认。

数据增强与方向策略遵循共享的 [训练数据增强契约](training-augmentation.cn.md)。弱增强教师记录沿用普通几何、关闭颜色抖动、灰度与高斯模糊，并记录自己的归一化参数，使记录中的变换真正控制像素。

嵌入质量指标使用共享的 [嵌入指标](embedding-metrics.cn.md) 定义与字段名。

## 版本注记

- **v0.12.0** — **新运行配方有破坏性变更。** 新运行会在首次前向之前，把完整的学生编码器状态拷入独立构造的教师网络；关系目标默认由两个弱增强教师全局视图构造；全局配对默认只取 `cross`；共享教师温度从 `0.08` 爬到 `0.11`。`--disable-cross-view-loss` 已移除，改用 `--relational-pairing {cross,full}`。新增选项：`--relational-teacher-views`、`--relational-center-source`、`--teacher-temp-warmup-ratio`（闭区间 `[0, 1]`，默认 `0.7`）。五个关系/温度请求的声明默认为 `null`，新运行解析为有效值，因此 `Parameters:` 记录的是请求，解析后的配方另行记录。续训继承检查点记录的配方，显式冲突会被拒绝；旧检查点保留其历史的 ordinary/full 配方与自身温度。检查点新增 `config.relational_target_config`；更早的训练器会忽略它，因此兼容性是单向的。默认配方每个样本多两组弱增强裁剪，且在补丁目标激活时每步执行四次教师前向而不是两次。跨 SSL 方法续训会在输出设置之前被拒绝；记录同一方法的载荷（包括 v2/DINO 载荷）可以正常续训。历史目标配方仍可表达用于对比，但此前"教师投影器独立初始化"的做法已无法复现。
- **v0.11.2** — 全局/局部裁剪尺寸的整除检查、骨干能力检查以及 blockwise 网格与 patch 数量检查，改为针对本次实际训练的模型与已解析尺寸执行，并且在清空输出目录或创建日志之前完成；针对这些配置，`--overwrite` 不会再删除已有结果。此处列出的检查即为承诺范围：`--extract-size` 的整除检查以及数据集/增强错误仍可能在输出设置之后失败。隔离这些预检探针改变了同一 `--seed` 相对于 v0.11.1 产生的学生网络初始化：逐位复现只在同一版本内成立，不同实验分支须在同一版本下对比。
- **v0.10.0** — `--register-tokens` 接受 `none`、`0` 或 `4`；解析后的数量记录进检查点，续训与微调时必须一致。
- **v0.7.0** — `--patch-loss` 与 `--masking-strategy` 选择块级目标及其掩码几何；`--mask-ratio` 默认 `auto`，新运行解析为 `0.30`（v0.6.x 为 `0.50`）。
