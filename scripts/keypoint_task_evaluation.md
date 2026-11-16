# 2D 关键点评测方案

## 1. 目标与范围

评测数据：`/data_hdd/xueyufei/annotation/2d_keypoints_eval/`。
本方案根据 2026-11-13 的本地数据和当前代码检查制定，尚未运行模型评测。

要回答三个问题：COCO 预训练模型经过自有数据微调后，左右肩、肘、腕是否更准；对未见场景是否有效；截断分类能否可靠识别边界点。
评测沿用目前的单人整图输入流程，不引入检测框或人物检测器。现有标注没有人物分组，抽查若发现多人的关节混合，必须先修正标注或隔离该帧。

## 2. 数据盘点与测试集划分

共 15 个导出目录、1988 帧；其中任务 782 导出两次，两个 JSON 的 frames 内容完全相同。按任务去重后为 14 个任务、1808 帧。所有 JSON 中引用的图片均可按当前读取器规则找到，标注尺寸均为 1600×1300；尚未逐张解码验证实际尺寸与图片内容。

| 任务 | 帧数 | 已标注点数 | 截断点数 | 遮挡点数 | 建议用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| 756 | 180 | 754 | 75 | 3 | 主测试 |
| 759 | 180 | 662 | 33 | 3 | 主测试 |
| 762 | 180 | 875 | 211 | 9 | 主测试 |
| 765 | 180 | 805 | 184 | 19 | 主测试 |
| 768 | 180 | 835 | 71 | 28 | 主测试 |
| 771 | 180 | 835 | 109 | 10 | 主测试 |
| 774 | 180 | 934 | 253 | 1 | 主测试 |
| 777 | 180 | 934 | 183 | 7 | 主测试 |
| 780 | 180 | 849 | 155 | 34 | 同训练场景跨相机诊断 |
| 782（去重） | 180 | 1079 | 206 | 24 | 训练来源，仅作内部诊断 |
| 1914 | 2 | 10 | 4 | 0 | 主测试中的稀疏补充集 |
| 1915 | 2 | 10 | 2 | 0 | 主测试中的稀疏补充集 |
| 1916 | 2 | 9 | 1 | 0 | 主测试中的稀疏补充集 |
| 1925 | 2 | 12 | 4 | 0 | 主测试中的稀疏补充集 |

遮挡与截断可以同时为 1，上表两列不能相加作为异常点总数。

### 防止训练数据泄漏

当前训练文档使用任务 782，配置中的原训练目录目前不在 annotation 父目录下，正式执行前应核对实际训练运行保存的配置和日志。按已有训练方案，采用以下默认协议：

- 两份 782 都不进入独立测试；内部诊断仅保留最新导出，且不得把整段分数称为测试分数。
- 任务 780 与 782 的 `name` 前缀相同：`020a526eec354a8e821b8bd9763a6909`，相机分别为 camera5 和 camera3。先按同源场景处理，780 仅单列跨相机结果。
- 主测试集为其余 12 个任务、1448 帧、6675 个已标注点，其中截断 1130 点、遮挡 80 点、两者同时成立 25 点。
- 主测试含 8 个长任务、1440 帧，以及 4 个稀疏任务、8 帧。分别报告两部分结果，避免把每段仅两帧的结果解释成稳定的视频级结论。
- `name` 去掉 `-cameraN-2dkeypoints` 后可作为候选场景 ID。759/762、771/774、1915/1916 分别按同源场景分组；该规则应结合采集记录确认，不能只按目录名判定独立性。
- 对全部实际训练数据、验证数据和候选测试数据检查 data_id、场景来源及图像哈希交集；同源视频换任务 ID、重新编码或不同相机仍可能相关，需结合元数据和相似图抽查。

评测集不再随机切帧。当前模型使用 782 的验证片段选权重，主测试仅作最终比较，不能用来选择 epoch、学习率或截断阈值。若以后要用这批数据调参，应按场景划出独立开发集，再冻结剩余测试清单并重新统计规模。

## 3. 标注与推理协议

类别 16–21 依次对应左肩、右肩、左肘、右肘、左腕、右腕，映射到 COCO 17 点输出的索引 5–10，仅评测这六点。

读取 `annotated=True` 且至少有一个合法标注点的帧。缺失关节表示未标注，既不补零参与坐标误差，也不自动作为截断正例。遮挡点只要有坐标就保留。读取难度应使用 `attrs.level_3.difficulty`，遮挡和截断使用 `attrs.level_2`。

固定测试设置：

- 使用 `split='all'`、`keep_truncated=True`、`test_mode=True`；不能沿用训练配置中的 `split='val'`，尤其两帧任务无法按现有规则划分。
- 复用 `TopDownKeypointTaskDataset` 的整图裁剪：按 192:256 输入比例扩框，再乘 1.25；输入 192×256，沿用归一化、UDP 仿射和解码流程。预测须还原到原图坐标再计算指标。
- 不使用随机增强。主比较固定 `model.test_cfg.flip_test=False`；如需翻转推理，作为额外实验对全部模型统一开启，并记录开关。
- 原始标注允许 x=W 或 y=H，当前读取器会压到 W−1/H−1。兼容指标与新增分组指标统一使用这一坐标规则，同时保留原始坐标便于审计。
- 对全部已标注点计算误差，不因预测坐标置信度低或预测为截断而丢弃，避免通过过滤难点抬高分数。
- 不同任务可能都有 frame_index=0，因此全局唯一键必须是 `(task_id, frame_index)`，关节级再加 category_id，禁止跨任务仅用 bbox_id 合并。

## 4. 指标设计

### 4.1 六类关键点定位：用户确认的自定义口径

分别对左腕、右腕、左肘、右肘、左肩、右肩报告查准率 Precision、召回率 Recall 和 AP@50px。“准确率”在本方案中指查准率，不指含 TN 的 Accuracy。

在原图坐标计算欧氏距离 `d=sqrt((x_pred-x_gt)²+(y_pred-y_gt)²)`，不做宽高归一化；50 像素包含边界。

#### 一对一匹配与计数

每一帧、每一种关节独立匹配，不跨帧、不跨左右或关节类型。对当前置信度阈值保留的预测与 GT，建立欧氏距离矩阵，采用匈牙利算法求最小总距离的一对一匹配；矩形矩阵匹配 min(预测数, GT数) 对，其余保留为未匹配。先匹配，再用 50 px 判定，不预先删除超限边，也不改成“优先最大化阈值内配对数”。固定输入排序与相同代价时的确定性处理，并记录算法版本。

| 情况 | 计数 |
| --- | --- |
| 匹配成功且 d≤50 px | TP |
| 匹配成功但 d>50 px | FN，只计一次，不额外计 FP |
| GT 存在但未匹配到预测 | FN |
| 预测存在但未匹配到 GT | FP |

距离超限只计 FN 是用户确认的自定义规则。因此一个错误定位可以产生 FN 而不产生 FP，Precision 可能很高而 Recall 很低；必须结合两者阅读，不能将结果称为标准检测 AP 或 COCO AP。例如一个 GT 和一个预测距离为 120 px，结果为 TP=0、FN=1、FP=0。

`Precision=TP/(TP+FP)`，`Recall=TP/(TP+FN)`。无 GT 的类型 Recall 和 AP 记 N/A；固定工作阈值下 TP+FP=0 时 Precision 记 N/A，并保留原始计数。定位不使用 TN；若后续展示 TN，必须先定义每帧每类的有限空位及其存在性标注，不进入本次 Precision/Recall/AP。

#### GT 缺失与预测存在性

当前模型每帧固定输出六类坐标，低分点是否视为存在需要统一规则。工作点默认保留有限坐标且坐标置信度≥0.2 的预测，作为方案初始设置；所有模型使用相同设置，若需调参只用开发集。截断概率不用于过滤坐标预测。

只有标注穷尽的帧/类型才能将“没有 GT”当作真实不存在，并把预测记 FP。当前 JSON 缺少关节实例不自动证明不存在：实施前需审计并在清单中给出“已标注存在 / 已确认不存在 / 未知”状态。未知的帧/类型整体忽略并报告数量，不能当作负例。若能确认导出约定中缺失就表示不存在，应将这一数据约定明确记录后执行。否则定位 FP 不能完整衡量凭空预测，结果必须注明评测覆盖范围。

#### 自定义 AP@50px

每个关节类型使用坐标置信度扫描全部唯一阈值，阈值处纳入所有同分预测；AP 扫描不受工作点 0.2 的截断。每个阈值下重新执行上述匈牙利匹配并汇总 TP/FP/FN。保留原始 PR 曲线和阈值表。

由于超限匹配只计 FN，且各阈值重新匹配，曲线不一定具备标准检测 AP 的排序性质。为避免实现歧义，统一采用 101 点插值定义：对 r=0,0.01,…,1，取所有 Recall≥r 的工作点 Precision 的最大值，再对 101 个值求均值；没有合格点时取 0，空预测点在曲线计算时 Precision 取 0。GT 总数为 0 时 AP 仍记 N/A。输出名称明确为 `CustomAP50`，不与分类 average precision 混用。

主表逐类给出有效帧数、GT 数、保留预测数、TP/FP/FN、Precision、Recall、CustomAP50，并给出六类 AP 的等权均值（排除 N/A，注明参与类别数）。补充逐任务、场景、相机及长任务/稀疏任务结果；micro Precision/Recall 从合并计数计算，不能平均百分比。属性分组的 Recall 可按 GT 属性计算；没有 GT 的 FP 无法赋予 GT 属性，不强行分配或声称得到完整分组 Precision/AP。

EPE、PCK 和误差分位数保留为辅助诊断及现有验证的兼容指标。正常/遮挡/截断/难度分组附有效点数；截断点坐标评价仅反映对边界标注的拟合，不代表画外真实位置。主定位结果包含合法标注的截断点，并另列非截断结果。

### 4.2 截断属性单独评测

正类为 truncation=1，截断概率≥0.5 预测为 1。按同帧同类且定位 d≤50 px 的成功匹配点建立属性对应，作为本方案的条件分类评测；超过距离阈值和未匹配项由定位 FN/FP 反映，不虚构属性标签。记录属性评测样本数及其占全部已知截断 GT 的覆盖率，避免匹配点少导致分类分数虚高。这个评测样本范围是方案设置，独立于用户确认的二分类计数定义。

| 真值截断标签 | 预测截断标签 | 属性计数 |
| --- | --- | --- |
| 1 | 1 | TP |
| 0 | 0 | TN |
| 0 | 1 | FP |
| 1 | 0 | FN |

六类分别及总体报告 Precision、Recall、F1、Accuracy、混淆矩阵；分母为零的指标记 N/A。可附按截断概率计算的分类 average precision，明确其与定位 CustomAP50 不同。旧 COCO 权重没有训练过截断头，属性结果记 N/A。截断标签未知的点忽略，错误预测截断不能让该点退出定位统计。

主测试全部标注中截断点约占 16.9%；属性评测实际子集的类别比例须重新统计，并同时报告始终预测 0 的常量基线。

## 5. 模型比较与结果判断

固定同一测试清单及预处理，比较：

| 模型 | 权重选择 | 坐标 | 截断 |
| --- | --- | --- | --- |
| COCO 基线 | 现有 epoch_210.pth | 六点 | N/A |
| 微调阶段一 | 782 内部验证 EPE 最佳权重 | 六点 | 评测 |
| 微调阶段二 | 782 内部验证 EPE 最佳权重 | 六点 | 评测 |

基线也必须使用相同任务读取器和整图裁剪。模型结构应匹配 checkpoint；如用包含截断头的结构加载旧权重，记录缺失参数且屏蔽该头全部结果。

报告相对基线的逐类 Precision、Recall、CustomAP50 变化，补充 PCK 百分点变化与 EPE 像素变化；逐任务配对比较，重点检查腕点、遮挡点和最差任务是否退化。阶段二不保证优于阶段一，两个阶段均保留完整结果，不能按最终测试分数反复试参。

可对主测试按场景做配对 bootstrap（固定随机种子，2000 次），每次同一批重采样场景用于所有模型，报告主指标差值的 95% 区间。场景内所有相机/帧一起抽取，不按相关帧独立抽样；场景数有限，区间仅供参考。

定位匹配阈值已固定为 50 px；目前没有业务要求的 Precision/Recall/AP 最低值和漏检成本，因此暂不设上线分数通过线。首轮以“主定位指标改善、各关节与尾部错误可解释、截断分类优于常量基线”为验收方向，业务阈值在独立开发集上另行确定。

## 6. 实施步骤与现有代码边界

1. 生成冻结的数据清单与审计报告：标注文件哈希、任务/场景/相机 ID、各分组数量、去重和排除原因；检查图片实际尺寸与可解码性、类别映射、重复关节、有限坐标及范围、属性值、训练交集。异常先隔离并记录，不静默跳过。
2. 用每任务少量帧做流程验证：叠加 GT 和预测，确认左右、坐标反变换、边界坐标与截断概率；确认逐帧输出数和评测分母与清单一致。
3. 按任务分别推理三个权重，缓存全量预测；逐任务运行可避免现有 bbox_id 在不同任务间碰撞。多任务汇总必须从逐点误差重算，不能把各任务 EPE 简单平均当作 micro EPE。
4. 生成分组表和模型差值表，检查异常任务、低置信度大误差及截断混淆样本。
5. 每任务输出正常、遮挡、截断的代表帧及误差最大帧，另输出固定种子的随机样本，避免只挑好例子。对比图片使用相同帧和同一显示尺度。

当前 `TopDownKeypointTaskDataset.evaluate` 仅支持 EPE、PCK、TruncationAccuracy，尚未保留供分组统计的 occlusion/difficulty；新增统计时需要从原 JSON 关联这些属性。现有 evaluate 不实现本方案的匈牙利匹配、超限只计 FN 的计数或 CustomAP50，需要新增离线评测模块，不能用现有 EPE/PCK 输出代替。现有 `tools/test.py --out` 可以保存推理结果用于离线汇总。

以下命令可验证**单任务的现有兼容指标**，不是完整方案的自动化实现。先将 TASK 和 CHECKPOINT 替换为实际目录/权重；阶段二评测时使用其对应配置。三个权重的主实验均应关闭翻转：

```bash
conda activate vitpose
TASK=/data_hdd/xueyufei/annotation/2d_keypoints_eval/annotation_task_756_da904a9e6e974fff93734559b1e11255_20261112113133
CHECKPOINT=/absolute/path/to/stage1/best_EPE_epoch_N.pth
python tools/test.py \
  configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_keypoint_task_256x192.py \
  "$CHECKPOINT" \
  --work-dir work_dirs/keypoint_eval/stage1/task_756 \
  --out work_dirs/keypoint_eval/stage1/task_756/predictions.pkl \
  --eval EPE PCK TruncationAccuracy \
  --cfg-options \
  data.test.ann_file="$TASK/annotation.json" \
  data.test.img_prefix="$TASK/images/" \
  data.test.split=all \
  data.test.keep_truncated=True \
  model.test_cfg.flip_test=False
```

完整落地建议新增一个任务清单驱动的评测入口和离线统计模块，复用当前 Dataset/推理流程。新入口负责配置覆盖、checkpoint 哈希、逐任务输出目录与运行记录；统计模块负责唯一键校验、属性关联、分组指标和配对比较。无需先转换成 COCO 格式。

## 7. 最终产物

建议保存到 `work_dirs/keypoint_eval/<run_id>/`：

- `manifest.json`、`audit.json`：冻结样本清单、来源哈希、训练来源核对和排除原因。
- `run_config.json`：代码版本及工作区改动快照标识、依赖版本、权重路径/哈希、预处理、解码、翻转开关、阈值、随机种子。
- 各模型逐任务原始预测，以及统一 `predictions.jsonl`：task/scene/camera/frame/joint ID、图像路径、GT/预测坐标、坐标置信度、截断概率和全部属性；不支持的截断概率用 null。
- `summary.csv`、`by_task.csv`、`by_joint.csv`、`by_attribute.csv`、`comparison.csv`：分母、完整指标和模型差值。
- `visualizations/` 与 `report.md`：主测试、稀疏补充集、780 跨相机诊断和 782 内部诊断分开呈现，记录问题与结论。

首轮先完成数据审计与三个固定权重的离线比较，再根据实际错误决定后续补标和训练方向。

## 8. 已实现入口与使用方法

入口：`scripts/evaluate_keypoint_task.py`。实现六类关节的逐帧最小距离匈牙利匹配、50 px 自定义计数、101 点插值 CustomAP50、工作点 Precision/Recall、成功定位匹配点上的截断分类混淆矩阵及覆盖率，并按任务/场景/相机汇总。使用空输出目录，避免覆盖已有结果。

先进行数据审计（无需安装 MMPose/MMCV；需要 NumPy、SciPy，解码检查还需要 Pillow）：

```bash
python scripts/evaluate_keypoint_task.py \
  --output work_dirs/keypoint_eval/audit --audit-only --verify-images
```

本次完整解码审计发现：任务 765 的 frame_index=78 中左肘 y=1301 超过高度 1300，整帧隔离；另有一帧没有关节标注，跳过。审计后主测试实际为 1446 帧、6671 点。排除详情见运行生成的 audit.json，修订标注后应重新冻结清单。

运行模型并评测：

```bash
conda activate vitpose
python scripts/evaluate_keypoint_task.py \
  --config configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_keypoint_task_256x192.py \
  --checkpoint work_dirs/ViTPose_keypoint_task/stage1/best_EPE_epoch_29.pth \
  --device cuda:0 --verify-images \
  --output work_dirs/keypoint_eval/stage1_custom
```

每个模型独立运行一次，阶段二替换为对应配置/权重。推理固定关闭翻转，采用与 Dataset 相同的整图框和 1.25 扩框；旧 checkpoint 缺少截断头权重时，不输出随机截断头概率。

也可评测其他来源的预测，或不重复推理只重新统计：

```bash
python scripts/evaluate_keypoint_task.py \
  --predictions /path/to/predictions.jsonl \
  --score-threshold 0.2 \
  --output work_dirs/keypoint_eval/offline_custom
```

预测文件每行一帧，包括没有预测的帧（points 为空列表）：

```json
{"task_id":"原始JSON中的task_id","frame_index":0,"points":[{"category_id":20,"x":600.0,"y":1000.0,"score":0.9,"truncation_prob":0.8}]}
```

坐标为原图像素，支持同类多个预测点；truncation_prob 可省略或为 null。六类以外的点先过滤。重复帧、未知帧、缺失帧和非有限预测会报错，不能以漏掉整行来表达未检出。

默认 `--missing-policy unknown`：该帧没有标注的关节类型整体忽略，不把缺失当负例。如果数据方确认缺失表示关节确实不存在，显式使用 `--missing-policy absent`，即可统计这些位置的多余预测 FP。此设置影响 FP、Precision 和 AP，比较模型时必须一致。

产物包括 manifest.json、audit.json、run_config.json、逐帧 GT/预测 evaluated_frames.jsonl、summary.json/csv、by_joint.csv、by_group.csv、pr_curve.csv、report.md。CSV 空字段表示 N/A。manifest 包含图像哈希，运行记录包含权重/配置/入口代码/预测哈希与 Git 标识。训练数据哈希交集核查仍需提供实际训练来源；默认只自动排除已知训练场景与重复任务。

当前入口覆盖主测试集和核心指标。780/782 的单列诊断、跨模型配对 bootstrap、可视化和属性分组诊断尚未自动生成；可使用缓存 GT/预测继续扩展。EPE/PCK 仍可通过第 6 节现有命令计算，不与本入口的计数混用。

当前定位阈值已按用户要求由 100 像素改为 50 像素；此前 comparison_20261113 报告保留为 100 像素历史结果。截断分类对应样本也随成功定位阈值收紧而重新筛选。

### 原版未微调权重运行命令与报告格式

在仓库根目录执行，输出目录必须为空或不存在：

```bash
conda activate vitpose
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python scripts/evaluate_keypoint_task.py \
  --data-root /data_hdd/xueyufei/annotation/2d_keypoints_eval \
  --config configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py \
  --checkpoint work_dirs/ViTPose_base_coco_256x192/epoch_210.pth \
  --device cuda:0 --verify-images \
  --output work_dirs/keypoint_eval/coco_original_50px_local
```

环境变量用于本项目旧 checkpoint 与新版 PyTorch 的兼容加载。此命令使用原版 COCO 权重，没有添加截断头。当前入口固定 50 像素，工作点置信度默认 0.2；数据排除与缺失标签规则同上。

`report.md` 和 `metrics.csv` 统一显示“关键点、准确率、召回率、AP”，准确率指此前确认的 Precision，AP 指 CustomAP50。逐关节和总体结果均展示为百分数；by_joint.csv 继续保留原始指标名、计数和截断分类详情。

最新报告格式：定位表仅显示“关键点、召回率、AP”，保存为 metrics.csv；截断属性另表显示“关键点、准确率（Precision）、召回率、F1”，保存为 truncation_metrics.csv。两张表同时包含在 report.md 中。原版模型没有截断输出，属性表显示 N/A。

截断属性表已将 F1 替换为 AP，当前列为“关键点、准确率（Precision）、召回率、AP”。AP 在定位成功且有截断预测的固定子集上按截断概率计算非插值 average precision，相同概率一起纳入；无正类或没有预测概率时记 N/A。总体截断 AP 采用各有效关节 AP 的等权平均。定位表仍为“关键点、召回率、AP”。
