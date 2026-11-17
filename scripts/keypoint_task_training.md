# 直接读取 keypoint_2d 任务标注训练

`TopDownKeypointTaskDataset` 直接读取任务目录中的 `annotation.json` 和
`images/`，不需要转换格式或生成中间文件。转换脚本已移除。

任务 782 共 180 帧，每帧标注单人的左右肩、肘、腕，类别 ID 16–21 对应
模型关节索引 5–10。模型沿用 COCO 的 17 点输出顺序以兼容已有权重；
其余点不参与坐标损失。读取器会匹配原文件名或带六位 `frame_index`
前缀的文件名，遇到重复关节、缺图、异常类别或坐标时报错。
此格式没有人物分组和人物框，因此每帧按一个人处理，使用整图框。

截断点默认参与坐标和截断分类监督。`keep_truncated=False` 可排除。
独立的 `truncation` 标签为 0 正常、1 截断、-1 未知。遮挡与截断分别处理，
有坐标的遮挡点也参与坐标监督；`difficulty` 不改变损失权重。
截断点监督使用标注给出的边界坐标，无法提供画面外真实位置的监督。

配置文件：
`configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_keypoint_task_256x192.py`

其中 `task_root` 指向原始任务目录。训练和验证读取同一个 JSON，
由 `split='train'/'val'` 在内存中按时间划分：前 139 帧训练、最后 36 帧验证，
中间舍弃 5 帧。`val_ratio` 和 `split_gap` 可调整，`split='all'` 可读取所有帧。
同一视频的划分仍存在相关性，正式评估应使用独立视频。

目前默认仅使用第一人称自有数据，从已有 COCO 权重开始分两阶段微调，
不再混入 COCO 图片，也不再将自有数据重复 100 次。

| 阶段 | 可训练参数 | 学习率 | 轮数 |
| --- | --- | --- | --- |
| 1 | 坐标头、截断分类头；骨干全部冻结并保持 eval 模式 | 坐标头 1e-4，截断头 1e-3 | 30 |
| 2 | 两个头、ViT 最后两个 block 和最终归一化层 | 骨干 5e-6，坐标头 5e-5，截断头 1e-4 | 30 |

两阶段均使用 AdamW，weight decay 为 0.01，每卡批量为 16。
第二阶段从第一阶段验证 EPE 最低的权重开始，重新创建优化器，纳入解冻参数。
位置编码、patch embedding 和前十个 block 在第二阶段仍然冻结。
这些参数是小数据微调的起始设置，最终应以独立视频验证结果选择模型。

在仓库根目录执行：

```bash
conda activate vitpose
python scripts/finetune_keypoint_task.py
```

默认读取 `work_dirs/ViTPose_base_coco_256x192/epoch_210.pth`，
输出到 `work_dirs/ViTPose_keypoint_task/stage1` 和 `stage2`。
启动器按顺序运行两阶段，第一阶段失败时不会启动第二阶段；要求输出目录为空。
更换起始权重、输出目录可使用 `--checkpoint`、`--work-dir`。

也可以分别启动，第一阶段使用上文配置，第二阶段使用
`ViTPose_base_keypoint_task_stage2_256x192.py`，
并通过 `--cfg-options load_from=...` 明确指定第一阶段的 `best_EPE_epoch_*.pth`：

```bash
python tools/train.py \
  configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_keypoint_task_stage2_256x192.py \
  --work-dir work_dirs/ViTPose_keypoint_task/stage2 \
  --cfg-options load_from=/path/to/stage1/best_EPE_epoch_30.pth
```

实际最佳模型的 epoch 由验证结果决定，示例路径需替换。
比较两个阶段的最佳 EPE，第二阶段不保证比第一阶段更好。

验证直接比较原始坐标及截断标签，返回：

- `EPE`：已标注点的平均像素误差，越低越好，用于保存最佳模型。
- `PCK`：将 x/y 误差分别除以图片宽/高后，欧氏距离不超过 0.05 的点比例。
- `TruncationAccuracy`：已知截断标签的分类准确率，概率阈值为 0.5。

上述指标不是 COCO AP。未标注点不参与统计；分布式采样补齐产生的重复帧只计一次。

模型保留原坐标热图分支，新增独立截断分类分支。原 COCO 数据没有截断标签，
只监督坐标。左右翻转会同步交换截断标签，翻转推理也会交换左右并平均概率。
旧权重加载时分类分支随机初始化，需要训练后使用。

`inference_top_down_pose_model` 的人物结果包含 `truncation_prob` 和 `truncated`。
肩肘腕以外的点没有截断监督，两字段返回 -1 表示未知。
`keypoints` 第三列仍为坐标置信度。
`scripts/visualize_gopro.py` 用红叉标记截断点，JSONL 保存相应分类结果。

## 可选共享骨干手部检测框头

`TopDown` 支持可选的 `hand_detection_head`。它对每个人体 crop 输出固定的
左右手两个候选框和各自存在分数，和身体关键点头共享 ViT/neck 特征。框坐标
训练时相对人体 crop 归一化为 `(cx, cy, w, h)`；推理结果转换为原图的
`xyxy`，保存在 `hand_detections['boxes']`，分数在 `scores`，类别 `0/1`
分别表示左手/右手。它是每个人两框的检测头，不是整图多人手框 proposal 网络。

检测头从 ViT 的二维 patch 特征构造四层金字塔：P4 是投影后的原始特征网格，
P3/P2 通过两次双线性上采样和 3×3 卷积得到更高分辨率特征，P5 由 P4 经
步长为 2 的卷积下采样得到。以 256×192 输入、16 像素 patch 为例，四层大致为
64×48、32×24、16×12、8×6。每层加入归一化二维坐标编码和尺度编码，再展平
合并；左右手各自的可学习查询通过注意力从这些空间位置聚合特征，输出存在分数
与边界框。因此小手可以利用高分辨率层，较大的上下文则由低分辨率层补充。

模型配置可在现有 `model` 中增加：

```python
model = dict(hand_detection_head=dict(
    in_channels=768, hidden_channels=256,
    loss_weight=1.0, class_loss_weight=1.0, box_loss_weight=1.0))
```

训练 pipeline 需要传入 `hand_box_target`（`[2, 4]`，左右手归一化
`cxcywh`）和 `hand_label`（`[2]`，1=有框，0=确认不存在，-1=未标注）。
正样本计算分类、L1 和 GIoU 损失；负样本只计算分类损失；未知标签完全忽略。
当前 keypoint_task 标注没有手框，因此它可以继续训练身体头，但不会训练出有效的
手部检测器。需要增加手框标注和相应数据 pipeline 才能监督该分支。

### COCO-WholeBody 身体关键点与手框联合训练

`TopDownCocoHandDetectionDataset` 从 COCO-WholeBody 标注读取人体 17 点和左右手框。
有效手框作为正样本；WholeBody 的 `*_valid=False` 作为“没有可监督的可见手框”负样本，
字段缺失才按未知标签忽略。左右翻转会交换左右手；仿射裁剪后把框转换成输入 crop
归一化的 `(cx, cy, w, h)`。验证仍使用标准 COCO keypoint AP 流程。

已有 COCO ViTPose checkpoint 时，在仓库根目录运行：

```bash
python tools/train.py \
  configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_wholebody_hand_joint_256x192.py \
  --work-dir work_dirs/vitpose_coco_wholebody_hand \
  --cfg-options load_from=work_dirs/ViTPose_base_coco_256x192/epoch_210.pth data.samples_per_gpu=8
```

将 `data.samples_per_gpu` 按显存调整。数据默认从
`/data_hdd/xueyufei/data/coco/{train2017,val2017}` 读取；训练标注为
`coco_wholebody_train_v1.0.json`，COCO keypoint 验证继续读取标准 val 标注和
`person_detection_results/COCO_val2017_detections_AP_H_56_person.json`。
输出的手框是每个人 crop 上左右各一个；整图推理仍需先提供人体框。
