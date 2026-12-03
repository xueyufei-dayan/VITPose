# ViTPose 手框与人体关键点

这个仓库保留 ViTPose Base 和 Huge 的人体关键点训练、手框联合训练、图片推理和评测。运行命令时使用仓库根目录，并提供本地数据集和初始化权重。

## 安装

在已有 PyTorch 和兼容的 MMCV 1.x 环境中安装本仓库。运行依赖和 MMCV 约束分别见 `requirements/runtime.txt` 和 `requirements/mminstall.txt`。

```bash
python -m pip install -e .
```

## 入口

| 用途 | 命令入口 |
| --- | --- |
| Huge 人体关键点训练，支持两阶段训练 | `python scripts/finetune_huge_keypoint_task.py --help` |
| Huge 手框与人体关键点联合训练 | `python scripts/finetune_huge_keypoint_task.py --coco-hand-joint --help` |
| Base 人体关键点训练 | `python scripts/finetune_keypoint_task.py --help` |
| Base 手框与人体关键点联合训练 | `python scripts/finetune_task_hand_joint.py --help` |
| 图片推理与标注格式导出 | `python scripts/predict_image_keypoint.py --help` |
| checkpoint 评测与离线预测评分 | `python scripts/evaluate_keypoint_task.py --help` |

训练与推理配置位于 `configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/`。选择启用手框头的联合模型配置和对应 checkpoint，才能同时输出手框和人体关键点。关键点任务的评测使用 YOLO 人体框，漏检时回退到整图，输出 AP、Recall、Accuracy 和截断属性统计。

仓库基于 OpenMMLab MMPose 和 ViTPose。许可证见 [LICENSE](LICENSE)，引用信息见 [CITATION.cff](CITATION.cff)。
