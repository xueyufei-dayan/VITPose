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
| 图片推理与标注格式导出 | `python scripts/predict_image_keypoint.py --help` |
| 人体关键点、左右手框和人体框推理与可视化 | `python run_vitpose.py --input image.jpg --visualize` |
| checkpoint 评测与离线预测评分 | `python scripts/evaluate_keypoint_task.py --help` |

训练与推理配置位于 `configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/`。选择启用手框头的联合模型配置和对应 checkpoint，才能同时输出手框和人体关键点。关键点任务的评测使用 YOLO 人体框，漏检时回退到整图，输出 AP、Recall、Accuracy 和截断属性统计。

人体框和手框联合模型使用 `ViTPose_huge_stage2_coco_hand_256x192.py`。`run_vitpose.py` 默认加载 `work_dirs/ViTPose_huge_task_body_hand_box/best_BodyBoxMeanIoU_epoch_8.pth`。`hand.json` 中的 `left_hand`、`right_hand` 和 `egobody` 分别是左手框、右手框和预测人体框。`--visualize` 将图片保存到 `vis/` 下，将 MP4 保存到与 JSON 同级的输出目录。

用该配置运行 `tools/train.py` 时，会在加载训练数据前自动准备 YOLO 候选框，缓存写到 `--work-dir` 下的 `person_boxes.json`。再次使用同一个工作目录时会复用匹配的缓存。YOLO 权重可通过 `--cfg-options person_box_cache.yolo_weights=/path/to/yolo.pt` 指定。

仓库基于 OpenMMLab MMPose 和 ViTPose。许可证见 [LICENSE](LICENSE)，引用信息见 [CITATION.cff](CITATION.cff)。

## DYFlow wheel

```bash
python setup.py bdist_wheel
```

可以用 `--dist-dir` 指定产物目录。

构建产物为 `dist/dyflow_vitpose-1.0.0-py3-none-any.whl`。DYFlow 使用原有的
`hamer:cu128-local` 镜像和 `python -m dyflow_bundle_vitpose` 入口。这个包由
`setup.py` 在构建时生成。wheel 包含推理代码、可视化代码和模型配置。DYFlow 容器可以将默认权重挂载到
`/models/vitpose_ckpts/best_BodyBoxMeanIoU_epoch_8.pth`，或通过 `--vitpose-weights` 指定权重路径。

单目和双目仍分别输出到 `vitpose_output/keypoints.json` 和
`vitpose_stereo_output/keypoints.json`。多相机拆分模式输出
`keypoints_<camera>.json`。同目录还会生成对应的 `hand.json` 或 `hand_<camera>.json`。
