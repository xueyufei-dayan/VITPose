# ViTPose 手框与人体关键点

这个仓库保留 ViTPose Base 和 Huge 的人体关键点训练、手框联合训练、图片推理和评测。运行命令时使用仓库根目录，并提供本地数据集和初始化权重。

## 安装

在已有 PyTorch 和兼容的 MMCV 1.x 环境中安装本仓库。运行依赖和 MMCV 约束分别见 `requirements/runtime.txt` 和 `requirements/mminstall.txt`。

```bash
VITPOSE_PACKAGE=mmpose python -m pip install -e .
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

## DYFlow wheel

```bash
python setup.py bdist_wheel
```

可以用 `--dist-dir` 指定产物目录。

构建产物为 `dist/dyflow_vitpose-1.0.0-py3-none-any.whl`。DYFlow 使用原有的
`hamer:cu128-local` 镜像和 `python -m dyflow_bundle_vitpose` 入口。这个包由
`setup.py` 在构建时生成。wheel 包含推理代码、可视化代码和模型配置。宿主机默认从
`/mnt/nfs_data1/dyflow-zhaoyang/models/_DATA/vitpose_ckpts/stage2_epoch_30_with_coco_hand.pth`
加载权重，DYFlow 容器使用挂载的 `/models/vitpose_ckpts/stage2_epoch_30_with_coco_hand.pth`。

单目和双目仍分别输出到 `vitpose_output/keypoints.json` 和
`vitpose_stereo_output/keypoints.json`。多相机拆分模式输出
`keypoints_<camera>.json`。同目录还会生成对应的 `hand.json` 或 `hand_<camera>.json`。
