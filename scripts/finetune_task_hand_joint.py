"""Run hand-box head adaptation, then fine-tune the last two backbone blocks."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


CONFIG_ROOT = Path('configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path,
                        default=Path('work_dirs/ViTPose_task_hand_joint'))
    parser.add_argument('--checkpoint', type=Path, default=Path(
        'work_done/ViTPose_base_coco_wholebody_hand_joint_256x192_cropfiltered'
        '/latest.pth'))
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--port', type=int, default=29512,
                        help='torch.distributed master port for dist_train.sh')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    stage1, stage2 = args.work_dir / 'stage1', args.work_dir / 'stage2'
    # Separate runs ensure the stage 2 optimizer includes newly unfrozen blocks.
    for directory in (stage1, stage2):
        if directory.exists() and any(directory.iterdir()):
            parser.error(f'Use a fresh work directory; {directory} is not empty')
    environment = os.environ.copy()
    environment['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    environment['PORT'] = str(args.port)

    def train(config, directory, checkpoint):
        if args.gpus > 1:
            command = ['bash', 'tools/dist_train.sh',
                       str(CONFIG_ROOT / config), str(args.gpus)]
        else:
            command = [sys.executable, 'tools/train.py',
                       str(CONFIG_ROOT / config)]
        command += ['--work-dir', str(directory), '--seed', str(args.seed),
                    '--cfg-options', f'load_from={checkpoint}']
        subprocess.run(command, check=True, env=environment)

    train('ViTPose_base_task_hand_joint_256x192.py', stage1, args.checkpoint)
    candidates = list(stage1.glob('best_EPE*.pth'))
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one best EPE checkpoint in {stage1}, '
                           f'found {len(candidates)}')
    print(f'Stage 2 starts from {candidates[0]}', flush=True)
    train('ViTPose_base_task_hand_joint_stage2_256x192.py', stage2,
          candidates[0])
    print('Finished. Compare the best EPE checkpoints in '
          f'{stage1} and {stage2} alongside HandBoxIoU50.', flush=True)


if __name__ == '__main__':
    main()
