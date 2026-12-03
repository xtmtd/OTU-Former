# `otuformer downstream measure`

[English](downstream-measure.md) | [中文](downstream-measure.cn.md)

## 目的

从已经存在的对象掩膜测量二维几何。该命令不需要骨干网络、检查点、特征提取、
GPU 或分割模型：它解码提供的 COCO 实例或显式 PNG 掩膜，计算区域指标与两组正交
截面轮廓，应用可审计的局部偏差过滤，并可选地测量骨架主路径。它是
`downstream classify` 的兄弟任务，而不是 `extract` 的一个选项。

参考轴是几何轴：前景像素中心的 PCA 方向，或逐对象的角度覆盖。它们不是解剖轴，
自动朝向也不能确立头部、尾部或同源性。默认显示别名把较大的投影跨度称为
`length`、另一个称为 `width`；底层记录保留轴身份、角度与证据。截面长度描述的是
提供的图像平面，不是三维体尺；连续性过滤标记异常截面，而不是验证附肢。

## 用法

```bash
otuformer downstream measure --mask-dir MASKS --out-dir OUT [OPTIONS]
otuformer downstream measure --coco-instances INSTANCES --input-images-dir IMAGES --out-dir OUT [OPTIONS]
```

每次运行只激活一种输入模式。命令在创建或清空输出目录之前校验完整输入清单与所有
提供的校正文件，然后写出有序表格、可选图件集和一份运行记录。

## 参数

### `--input-images-dir`

原始图像根目录。与 `--coco-instances` 一起使用时必填，用于解析 `file_name`
引用，并为图件提供可选的同坐标底图。

**默认值：** 无。

### `--coco-instances`

COCO 实例标注文件。每个被选中的标注都必须带有可解码的分割掩膜；声明的 `area`
与 `bbox` 只是源元数据，永远不会成为测量真值。

**默认值：** 无。

### `--categories`

要测量的精确 COCO 类别名；重复该选项可选择多个名称。未知名称会被拒绝，筛选后
未选中任何标注属于输入错误。

**默认值：** 源中的全部类别。

### `--mask-dir`

已有 PNG 掩膜目录，递归扫描。JPEG、调色板、RGB、软 alpha 与含糊通道布局一律
拒绝，而不会猜测其含义。

**默认值：** 无。

### `--mask-kind`

`--mask-dir` 的 PNG 编码：`alpha`（RGBA 且 alpha 通道严格为 0/1 或 0/255，常见的
抠图导出格式）、`binary`（单通道 8 位灰度，取值 0/1 或 0/255）或 `labels`（整数
ID，每个非零 ID 一个对象）。取值必须与文件一致：把 RGBA 抠图按 `binary` 读，或把
灰度掩膜按 `alpha` 读，都会逐文件被拒绝并给出可操作的说明。与
`--coco-instances` 一起使用属于错误。

**默认值：** `alpha`。

### `--section-step-px`

扫描偏移在原始图像像素中的间距。更细的步长显示狭窄细节，但增加运行时间与表格
体积；更粗的步长可能漏掉狭窄的原始峰值，并减少过滤所需的局部参考数。

**默认值：** `1.0`。

### `--section-interval-policy`

选择连续性过滤、原始/过滤汇总及位置曲线/直方图使用的单个截面长度。`longest` 使用
扫描线上最长的单一连续区间；`outer-span` 复现旧口径，即首末端点距离（包含区间间隙）。
所有区间端点、`longest_interval_length_px`、占据长度和外跨度都在计算中保留；启用
`--save-sections` 才导出完整截面产物。`metrics.csv` 在每个成功测量对象的汇总旁记录策略，
图件也显式标明策略。若
最长区间并列，确定性地选择排序后最靠前的区间。这只是几何约定，不代表识别了身体区间
或解剖区域。

**默认值：** `longest`。

### `--section-filter`

`continuity` 对策略选定的截面长度应用只看向上、忽略向下的短偏移启发式；`none` 只保留
原始截面。无论哪种选择，原始证据都会保留。

**默认值：** `continuity`。

### `--filter-window-fraction`

局部基线窗口的完整宽度，作为扫描偏移支撑跨度的比例。窗口以被评估样本为中心，
包含该样本，并在轮廓边界与实际采样到的空截面处截断。

**默认值：** `0.10`。

### `--filter-mad-multiplier`

向上阈值，以缩放后的中位绝对偏差为单位。当某截面的策略选定长度超过含样本局部中位数
`max(倍数 * 1.4826 * MAD, 2 px)` 时，它成为候选。

**默认值：** `3.0`。

### `--filter-max-excursion-fraction`

连续候选段允许的最大空间范围，作为扫描偏移支撑跨度的比例。它限制被标记的扫描
位置数量，而不是任何附肢的解剖长度。

**默认值：** `0.05`。

### `--axes-file`

上一次运行导出的逐对象角度校正。`override_angle_deg` 以角度书写，从图像 +x 指向
图像 +y 计量；由于 y 向下增长，在常规显示上这是顺时针方向；数值按 180 取模，所以
`10`、`190` 与 `-170` 指同一条线，直线没有方向。该角度固定截面线轴 1，轴 2 为其
垂线，扫描偏移仍沿法线推进。留空则保留自动 PCA 方向。

**默认值：** 无。

### `--pixel-size-um`

当前输入分辨率的各向同性微米每像素值。长度按该尺度相乘，面积按尺度平方相乘；
角度与比值不变。

**默认值：** 无，此时对象保持未标定。

### `--calibration-file`

含 `image_key,pixel_size_um` 行的 CSV。逐图像数值覆盖 `--pixel-size-um`；
未知键、重复键与非正值都会被拒绝。

**默认值：** 无。

### `--skeleton-length`

在每个对象最大的 8 连通分量上测量中心线：先骨架化，再建立加权像素图，取最短路径
距离最大的端点对。输出包含该路径的像素长度与标定长度、两端直线弦长、路径／弦长比、
端点与连接点数量，以及因属于其他分量而被忽略的面积。它回答的是“细中心线有多长、
多弯”，而不是“体长多少”：骨架可能短于投影跨度，环形骨架则根本没有端点对。

**默认值：** 关闭。

### `--skeleton-prune-length-px`

腿尖或毛糙边缘处几像素长的短刺会把测地线带偏，因此该阈值用来指定终端分支，即从
某一端点到其第一个连接点的分支，凡像素长度不超过该值者全部在一次同步处理中移除，
连接点保留，然后在裁剪后的图上重新计算主路径。原始与裁剪后的路径都会报告，效果
可审计。提供该选项即隐含 `--skeleton-length`。

**默认值：** 无，即不裁剪。

### `--cpus`

图像级工作进程数，受所选图像数量限制。`1` 在调用进程中串行运行。

**默认值：** `8`。

### `--visualise`

写出逐对象叠加图以及未过滤位置曲线和跨度直方图。启用过滤时会增加第二个等比例
叠加面板。

**默认值：** 关闭。

### `--save-sections`

写出 `sections.csv` 与 `section_intervals.jsonl`。它们是体积最大的输出，只有做区间
级复查时才需要，因此默认关闭；`metrics.csv` 中的逐轴汇总与 `--visualise` 图件都不依赖
这两个文件。

**默认值：** 关闭。

### `--out-dir`

新的运行目录。它不得等于、包含或位于任何输入目录之内，包括经由符号链接的情况。

**默认值：** 必填。

### `--overwrite`

预检成功后清空已存在的非空输出目录。执行失败会保留部分输出。

**默认值：** 关闭。

## 输入

- `--mask-dir` 模式只接受 PNG 文件。每个文件是一个图像身份；binary 或 alpha
  文件含一个对象，label 文件每个非零 ID 一个对象；同一身份下的不连通区域仍属于
  一个对象。默认编码是 `alpha`，因此灰度掩膜需要显式写 `--mask-kind binary`。
- `--coco-instances` 模式读取共享实例源，因此身份、类别引用与路径检查仍是源级
  致命错误，而分割问题只附着在对应标注上。
- 群体（crowd）标注保留源身份，但不会获得个体几何；它们单独计数，并排除在尺寸
  汇总之外。
- 破碎掩膜被整体测量，并给出连通分量数量与面积占比，同时警告外跨度可能跨过空隙。
- 只有源显式声明时才透传视角元数据；缺失、空白、非法或冲突的值变成 `unknown`
  并带诊断。
- 尺度与校正输入必须已经与被测图像匹配；命令不做缩放、透视或比例尺推断。

## 输出

启用 `--visualise` 时，图件先按
`visualisations/<图像名>__<12位图像身份哈希>/` 分组，再按对象分目录。
图像名保留完整可读部分（包括中文）；替换不安全字符，仅在超过文件系统字节上限时
缩短。哈希包含图像相对路径与扩展名，因此不同路径下的同名图像仍分开保存。
命名冲突会在覆盖输出前被拒绝；已有运行目录不会自动改名。

- `metrics.csv` 每个标注或标签一行，包含身份、状态、区域指标、两个轴族、过滤
  证据与骨架字段。
- `sections.csv` 每个轴与每个采样位置一行，包括空扫描、判定标志与局部基线；仅在
  `--save-sections` 时写出。
- `section_intervals.jsonl` 保存每个前景区间、其图像端点以及区间之间的空隙；仅在
  `--save-sections` 时写出。
- `axes.csv` 是可编辑的校正模板；用 `--axes-file` 回传即可保留或修改单个方向。
  包括 `pca_angle_deg` 在内的所有角度列都使用同一约定：从图像 +x 指向 +y、按 180
  取模。
- `metrics_summary.csv` 报告类别覆盖、结果计数、视角与尺度警告，以及按类别和单位
  的许可标量统计。
- `metric_definitions.csv` 列出每一列的名称、单位、估计方法与缺失值规则。
- `skeleton_paths.jsonl` 只在请求骨架测量时存在；若没有对象具有可测路径则保持为空。
- `logs/downstream-measure.log` 与 `run_provenance.json` 记录请求与实际设置、
  来源、坐标方法与逐图结果。

## 示例

未标定 PNG 掩膜，使用默认连续性过滤：

```bash
otuformer downstream measure \
    --mask-dir masks/ \
    --out-dir runs/measure-masks
```

通过二值 alpha 通道测量 RGBA 抠图（默认编码）：

```bash
otuformer downstream measure \
    --mask-dir runs/segment/cutouts/ \
    --out-dir runs/measure-cutouts
```

多类别 COCO 输入，带标定与完整诊断图件：

```bash
otuformer downstream measure \
    --coco-instances runs/splits/lucaninae/annotations/instances.json \
    --input-images-dir runs/splits/lucaninae/images \
    --categories Head --categories Pronotum \
    --pixel-size-um 0.42 --visualise \
    --out-dir runs/measure-head-pronotum
```

复用导出的校正文件、关闭过滤并加入骨架：

```bash
otuformer downstream measure \
    --mask-dir masks/ --axes-file runs/measure-masks/axes.csv \
    --section-filter none --skeleton-length --cpus 4 \
    --out-dir runs/measure-corrected
```

## 说明

- 近各向同性掩膜的 PCA 方向存在歧义；各向异性低于 `0.10` 会被报告，并使用确定的
  `+x` 参考，而不是声称存在有意义的轴。
- 整掩膜投影跨度可能超过任何实际截面长度。跨多个区间的 `outer-span` 包含空白区域；
  区间端点、最长区间、占据长度与空隙都保留在截面产物中供检查。默认最长区间不代表解剖身体区间。
- 过滤是工程启发式，不是附肢移除。宽缓隆起会抬高局部基线，可能不产生任何候选；
  连续的附肢很少形成短偏移；位于轮廓边缘或邻近未采样支撑的候选段会作为不确定项
  保留。
- `2 px` 下界是输入像素中的策略选定截面长度幅度，不是扫描区间计数，因此改变
  `--section-step-px` 不会缩放它，而窗口与段长限制随对象支撑跨度变化。
- 局部支撑不足的轮廓会报告不可用的过滤统计与原因，而不是零值；原始值绝不会被抹除。
- 类别覆盖保留筛选前的图像分母。缺少该类别的图像是覆盖缺失，不是零尺寸对象或
  测量失败。
- 混合视角值与混合已知尺度会给出警告。单位相同并不意味着背面与侧面投影是同一
  性状。
- 标注的 `Head` 掩膜不一定遵循去上颚的头壳轮廓。这里的头部几何是整掩膜几何；在
  任何解剖解释之前先定义目标，否则结果应视为未定义。
- 修改过滤选项前先以 `--visualise` 预览，并同时阅读原始与过滤面板；没有任何选项
  组合是经过验证的生物学阈值。
- 部分完成的运行以非零退出并保留已完成表格；请求失败的图件会逐图报告。截面表属于
  诊断证据：不读区间时就保持默认不写，需要端点时才加 `--save-sections`。
- 不要把 `--overwrite` 指向存放输入的目录；即使不加该选项，命令也会拒绝重叠输出。
- 骨架路径是穿过骨架中心的加权测地线：它可能短于投影跨度，会随形状弯曲，而裁剪只
  修改该图，绝不改动掩膜或截面。
- 命令不做照片分割、掩膜修复、掩膜输入与照片的关联，或自动解剖命名。

## 版本注记

- 该命令的首次交付，掩膜输入使用 `measure` 额外依赖（`otuformer[measure]`），
  COCO 输入使用既有的 `annotations` 额外依赖（`otuformer[measure,annotations]`）。
  不取代任何既有行为。
- `--mask-kind` 默认值改为 `alpha`，与带二值 alpha 通道的抠图导出一致；灰度掩膜
  必须显式传 `--mask-kind binary`。
