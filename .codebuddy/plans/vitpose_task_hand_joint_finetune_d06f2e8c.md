---
name: vitpose_task_hand_joint_finetune
overview: 新增一个同时读取 keypoint_2d 与 detection_2d 任务目录的联合数据集类，配套两阶段微调配置与启动脚本，从 work_done 的 COCO 手部联合权重出发，在自有标注数据上微调人体关键点（6 点）+ 左右手框联合模型。
todos:
  - id: implement-joint-dataset
    content: 实现 TopDownTaskHandDetectionDataset 联合数据集类并注册到 top_down/__init__.py，含任务级 split 与 EPE/PCK/手框指标评估
    status: completed
  - id: write-finetune-configs
    content: 编写 stage1 与 stage2 微调配置，pipeline 含手框 Collect 键，load_from 指向 work_done/latest.pth
    status: completed
    dependencies:
      - implement-joint-dataset
  - id: write-launch-script
    content: 编写 scripts/finetune_task_hand_joint.py 两阶段顺序启动脚本与使用文档
    status: completed
    dependencies:
      - write-finetune-configs
  - id: smoke-test
    content: conda vitpose 环境单卡 1 epoch 冒烟测试，验证两类样本加载、损失项（heatmap+hand_class/l1/giou/truncation）均非零且评估指标正常
    status: completed
    dependencies:
      - write-launch-script
  - id: run-finetune
    content: 用 tools/dist_train.sh 4 卡执行两阶段微调，检查日志与 best 权重（EPE 与 HandBoxIoU50）
    status: completed
    dependencies:
      - smoke-test
---

## 需求概述
以已有 COCO 关键点+手框联合模型为基础权重，在自有标注数据上做微调，得到一个同时输出人体关键点（17 点布局中的左右肩/肘/腕 6 点）和左右手框的联合模型。

## 数据事实（已核实）
- 基础权重：`work_done/ViTPose_base_coco_wholebody_hand_joint_256x192_cropfiltered/latest.pth`（COCO 17 点 + 左右手框联合训练，含 `hand_detection_head`，无关键点截断头）。
- `keypoint_2d/`：195 个任务目录、3527 帧标注，每帧单人 6 个关键点（category_id 16–21 → 模型关节 5–10），含 occlusion/truncation 属性，图片以 `{frame_index:06d}_{file_name}` 命名。
- `detection_2d/`：60 个任务目录、1376 帧，`left_hand`/`right_hand`/`egobody` 三类框（bbox=[x,y,w,h]），每帧每侧手最多 1 个、无坏框、179 帧无 egobody。
- 两类任务图片经 MD5 校验**内容零重合**，不能逐帧合并标注；只能混合两类样本：关键点样本只监督姿态（手框标签未知），检测样本只监督手框（关键点权重为 0）。

## 核心功能
- 新数据集直接读取两类任务目录（无中间格式转换），按任务级划分 train/val（避免同视频帧跨集泄漏）。
- 检测样本的人体框取 egobody 框（缺失时用全帧），手框作为正样本监督；未标注一侧手在有人体框的帧按“确认不存在”（负样本）处理，无人体框帧按未知处理（可配置）。
- 两阶段微调：阶段 1 冻结骨干只训两个头，阶段 2 解冻最后两个 block 与最终归一化层联合微调。
- 验证指标：关键点 EPE/PCK（沿用），新增手框存在分类准确率与 IoU@0.5 指标。


## 技术方案

### 技术栈
- 沿用仓库现状：mmpose 0.24（ViTPose fork）+ PyTorch 2.7.1+cu128 + MMCV 1.3.9，conda 环境 `vitpose`，4×RTX 6000D 分布式训练（`tools/dist_train.sh`）。

### 实现思路
1. **联合数据集**：新增 `TopDownTaskHandDetectionDataset`，同时扫描 `keypoint_2d/` 与 `detection_2d/` 任务目录，产出统一记录结构：
   - 关键点样本：全帧 crop（保持纵横比，复用 `TopDownKeypointTaskDataset` 的 center/scale 逻辑），joints 5–10 有监督，`truncation` 标签保留，`hand_boxes=zeros(2,4)`、`hand_label=[-1,-1]`（未知 → 手部头无损失）。
   - 检测样本：人体框取 egobody bbox（缺失用全帧），17 点全部 `joints_3d_visible=0`（无坐标损失），`hand_boxes` 填入左/右手框、`hand_label` 按“有框=1 / 有 body 无框=0 / 无 body 未标注=-1”。
   - 统一字段保证 pipeline 的 `Collect` 键一致（`TopDownAffine` 对含 `hand_boxes` 的样本统一产出 `hand_box_target/hand_box_valid/hand_label/hand_truncation_target`，截断目标由出 crop 几何自动计算）。
2. **配置**：基于 `ViTPose_base_coco_wholebody_hand_joint_256x192.py` 的 pipeline（Collect 含手框键）与 `ViTPose_base_coco_keypoint_task_256x192.py` 的微调调度模板，新增 stage1/stage2 两个配置；`load_from` 直接指向 work_done 的 `latest.pth` 绝对路径。
3. **训练调度**（沿用既有两阶段约定）：
   | 阶段 | 可训练参数 | 学习率 | 轮数 |
   | --- | --- | --- | --- |
   | 1 | 关键点头 + 手部检测头；骨干冻结 | 关键点头 1e-4，手头 1e-4 | 30 |
   | 2 | 两个头 + ViT 最后 2 个 block + final norm | 骨干 5e-6，头 5e-5 | 30 |
   - AdamW，weight decay 0.01，`samples_per_gpu=16`，`tools/dist_train.sh` 4 卡；不混入 COCO 数据。
4. **验证**：按任务目录划分（如每第 5 个任务进验证集，可配置）；`evaluate` 汇总 EPE/PCK（关键点样本）+ `HandExistAccuracy`/`HandBoxIoU50`（检测样本，基于推理结果 `hand_detections` 的 scores/boxes）。
5. **性能与可靠性**：标注读取一次性建库（数据量小，~5k 样本，内存开销可忽略）；训练时联合头与关键点头共享骨干特征，无额外前向开销；严格校验类别 ID、坐标范围、重复关节、缺图并报错（沿用现有数据集的防御式风格）。

### 架构
```mermaid
graph LR
    A[keypoint_2d 任务目录] --> C[TopDownTaskHandDetectionDataset]
    B[detection_2d 任务目录] --> C
    C --> D[统一 pipeline<br/>Flip/Affine/UDP target + 手框目标]
    D --> E[TopDown 模型<br/>ViT 骨干 + 关键点头 + hand_detection_head]
    F[work_done latest.pth] -->|load_from| E
    E --> G[阶段1: 冻结骨干] --> H[阶段2: 解冻尾部 block]
```

### 目录结构
```
ViTPose/
├── mmpose/datasets/datasets/top_down/
│   ├── topdown_task_hand_detection_dataset.py   # [NEW] 联合数据集：读两类任务目录、建库、任务级 split、EPE/PCK/HandExistAccuracy/HandBoxIoU50 评估
│   └── __init__.py                              # [MODIFY] 注册新数据集类
├── configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/
│   ├── ViTPose_base_task_hand_joint_256x192.py        # [NEW] 阶段1：冻结骨干、仅训两头，task_root 指向 2d_annotation_train，load_from 指向 work_done/latest.pth
│   └── ViTPose_base_task_hand_joint_stage2_256x192.py # [NEW] 阶段2：解冻最后两 block+final norm，分层学习率
├── scripts/
│   ├── finetune_task_hand_joint.py              # [NEW] 仿 finetune_keypoint_task.py：顺序跑 stage1→stage2，传递 best 权重
│   └── task_hand_joint_training.md              # [NEW] 记录数据约定、hand_label 语义、启动命令与指标
```

### 关键代码结构
数据集记录（每帧一条）需包含：`image_file`、`center/scale`（egobody 框或全帧）、`joints_3d`/`joints_3d_visible`（17×3）、`truncation`（17）、`hand_boxes`(2,4 xywh)、`hand_label`(2: 1/0/-1)、`bbox_id`（全局唯一，供评估对齐）。构造参数：`keypoint_dir`、`detection_dir`、`split`、`val_ratio`、`split_gap`、`keep_truncated`、`absent_hand_as_negative`。
	
