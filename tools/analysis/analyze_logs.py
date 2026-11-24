# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np


def cal_train_time(log_dicts, args):
    for i, log_dict in enumerate(log_dicts):
        print(f'{"-" * 5}Analyze train time of {args.json_logs[i]}{"-" * 5}')
        all_times = []
        for epoch in log_dict.keys():
            if args.include_outliers:
                all_times.append(log_dict[epoch]['time'])
            else:
                all_times.append(log_dict[epoch]['time'][1:])
        all_times = np.array(all_times)
        epoch_ave_time = all_times.mean(-1)
        slowest_epoch = epoch_ave_time.argmax()
        fastest_epoch = epoch_ave_time.argmin()
        std_over_epoch = epoch_ave_time.std()
        print(f'slowest epoch {slowest_epoch + 1}, '
              f'average time is {epoch_ave_time[slowest_epoch]:.4f}')
        print(f'fastest epoch {fastest_epoch + 1}, '
              f'average time is {epoch_ave_time[fastest_epoch]:.4f}')
        print(f'time std over epochs is {std_over_epoch:.4f}')
        print(f'average iter time: {np.mean(all_times):.4f} s/iter')
        print()


def plot_curve(log_dicts, args):
    import seaborn as sns

    if args.backend is not None:
        plt.switch_backend(args.backend)
    sns.set_style(args.style)
    # if legend is None, use {filename}_{key} as legend
    legend = args.legend
    if legend is None:
        legend = []
        for json_log in args.json_logs:
            for metric in args.keys:
                legend.append(f'{json_log}_{metric}')
    assert len(legend) == (len(args.json_logs) * len(args.keys))
    metrics = args.keys

    num_metrics = len(metrics)
    for i, log_dict in enumerate(log_dicts):
        epochs = list(log_dict.keys())
        for j, metric in enumerate(metrics):
            print(f'plot curve of {args.json_logs[i]}, metric is {metric}')
            if metric not in log_dict[epochs[0]]:
                raise KeyError(
                    f'{args.json_logs[i]} does not contain metric {metric}')
            xs = []
            ys = []
            num_iters_per_epoch = log_dict[epochs[0]]['iter'][-1]
            for epoch in epochs:
                iters = log_dict[epoch]['iter']
                if log_dict[epoch]['mode'][-1] == 'val':
                    iters = iters[:-1]
                xs.append(np.array(iters) + (epoch - 1) * num_iters_per_epoch)
                ys.append(np.array(log_dict[epoch][metric][:len(iters)]))
            xs = np.concatenate(xs)
            ys = np.concatenate(ys)
            plt.xlabel('iter')
            plt.plot(xs, ys, label=legend[i * num_metrics + j], linewidth=0.5)
            plt.legend()
        if args.title is not None:
            plt.title(args.title)
    if args.out is None:
        plt.show()
    else:
        print(f'save curve to: {args.out}')
        plt.savefig(args.out)
        plt.cla()


def plot_epoch_curves(args):
    train_epochs = {}
    val_epochs = {}
    for path in args.json_logs:
        train_batches = defaultdict(dict)
        with open(path, encoding='utf-8') as log_file:
            for line_number, line in enumerate(log_file, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{line_number}: {exc.msg}') from exc
                if 'epoch' not in record:
                    continue
                epoch = record['epoch']
                if record.get('mode') == 'train':
                    train_batches[epoch][record['iter']] = {
                        key: value for key, value in record.items()
                        if 'loss' in key and isinstance(value, (int, float))
                        and isfinite(value)
                    }
                elif record.get('mode') == 'val':
                    val_epochs[epoch] = {
                        key: value for key, value in record.items()
                        if key not in {'epoch', 'iter', 'lr', 'memory',
                                       'time', 'data_time'}
                        and isinstance(value, (int, float)) and isfinite(value)
                    }
        # A resumed run replaces overlapping training epochs as a whole.
        for epoch, batches in train_batches.items():
            losses = defaultdict(list)
            for batch in batches.values():
                for key, value in batch.items():
                    losses[key].append(value)
            train_epochs[epoch] = {
                key: mean(values) for key, values in losses.items()
            }

    loss_keys = sorted({key for row in train_epochs.values() for key in row})
    val_keys = sorted({key for row in val_epochs.values() for key in row})
    panels = [
        ('Total training loss', train_epochs, ['loss'] if 'loss' in loss_keys else []),
        ('Training loss components', train_epochs,
         [k for k in loss_keys if k != 'loss']),
        ('Validation AP', val_epochs, [k for k in val_keys if k.partition(' ')[0] == 'AP']),
        ('Validation AR', val_epochs, [k for k in val_keys if k.partition(' ')[0] == 'AR']),
        ('Other validation metrics', val_epochs,
         [k for k in val_keys if k.partition(' ')[0] not in {'AP', 'AR'}]),
    ]
    panels = [(title, rows, keys) for title, rows, keys in panels if keys]
    if not panels:
        raise ValueError('No training losses or validation metrics in the supplied logs.')

    plt.switch_backend('Agg')
    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(7 * columns, 4 * rows), squeeze=False,
        sharex=True, constrained_layout=True)
    for axis, (title, records, keys) in zip(axes.flat, panels):
        epochs = sorted(records)
        for key in keys:
            values = [records[epoch].get(key, float('nan')) for epoch in epochs]
            axis.plot(epochs, values, label=key,
                      marker='o' if records is val_epochs else None,
                      markersize=3, linewidth=1.4)
        if title == 'Training loss components' and all(
                value > 0 for row in records.values()
                for key, value in row.items() if key in keys):
            axis.set_yscale('log')
            axis.set_ylabel('Loss (log scale)')
        axis.set_title(title)
        axis.set_xlabel('Epoch')
        axis.tick_params(labelbottom=True)
        axis.grid(alpha=0.25)
        axis.legend(fontsize='small')
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    if args.title:
        figure.suptitle(args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=160)
    plt.close(figure)
    print(f'Saved {args.out} ({len(train_epochs)} training epochs, '
          f'{len(val_epochs)} validation epochs)')


def add_plot_parser(subparsers):
    parser_plt = subparsers.add_parser(
        'plot_curve', help='parser for plotting curves')
    parser_plt.add_argument(
        'json_logs',
        type=str,
        nargs='+',
        help='path of train log in json format')
    parser_plt.add_argument(
        '--keys',
        type=str,
        nargs='+',
        default=['top1_acc'],
        help='the metric that you want to plot')
    parser_plt.add_argument('--title', type=str, help='title of figure')
    parser_plt.add_argument(
        '--legend',
        type=str,
        nargs='+',
        default=None,
        help='legend of each plot')
    parser_plt.add_argument(
        '--backend', type=str, default=None, help='backend of plt')
    parser_plt.add_argument(
        '--style', type=str, default='dark', help='style of plt')
    parser_plt.add_argument('--out', type=str, default=None)


def add_time_parser(subparsers):
    parser_time = subparsers.add_parser(
        'cal_train_time',
        help='parser for computing the average time per training iteration')
    parser_time.add_argument(
        'json_logs',
        type=str,
        nargs='+',
        help='path of train log in json format')
    parser_time.add_argument(
        '--include-outliers',
        action='store_true',
        help='include the first value of every epoch when computing '
        'the average time')


def parse_args():
    parser = argparse.ArgumentParser(description='Analyze Json Log')
    subparsers = parser.add_subparsers(dest='task', help='task parser', required=True)
    add_plot_parser(subparsers)
    add_time_parser(subparsers)
    epoch_parser = subparsers.add_parser(
        'plot_epoch_curves', help='plot per-epoch losses and validation metrics')
    epoch_parser.add_argument(
        'json_logs', nargs='+', type=Path,
        help='JSON logs from one run, in chronological order including resumes')
    epoch_parser.add_argument('--out', type=Path, required=True, help='output image path')
    epoch_parser.add_argument('--title', help='figure title')
    args = parser.parse_args()
    return args


def load_json_logs(json_logs):
    # load and convert json_logs to log_dict, key is epoch, value is a sub dict
    # keys of sub dict is different metrics, e.g. memory, top1_acc
    # value of sub dict is a list of corresponding values of all iterations
    log_dicts = [dict() for _ in json_logs]
    for json_log, log_dict in zip(json_logs, log_dicts):
        with open(json_log, 'r') as log_file:
            for line in log_file:
                log = json.loads(line.strip())
                # skip lines without `epoch` field
                if 'epoch' not in log:
                    continue
                epoch = log.pop('epoch')
                if epoch not in log_dict:
                    log_dict[epoch] = defaultdict(list)
                for k, v in log.items():
                    log_dict[epoch][k].append(v)
    return log_dicts


def main():
    args = parse_args()
    if args.task == 'plot_epoch_curves':
        plot_epoch_curves(args)
        return

    json_logs = args.json_logs
    for json_log in json_logs:
        assert json_log.endswith('.json')

    log_dicts = load_json_logs(json_logs)

    eval(args.task)(log_dicts, args)


if __name__ == '__main__':
    main()
