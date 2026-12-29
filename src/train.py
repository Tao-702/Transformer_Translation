"""
训练入口。
将法文标签右移一位作为解码器输入，计算忽略 <pad> 的交叉熵，
执行反向传播、梯度裁剪和验证，保存权重与训练记录。
"""
import argparse
import csv
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch import nn

try:
    from .data import DEFAULT_DATA_DIR, BOS_ID, PAD_ID, load_vocab, make_loader
    from .utils import seed_everything, get_device, make_model, save_checkpoint, load_checkpoint
except ImportError:
    from data import DEFAULT_DATA_DIR, BOS_ID, PAD_ID, load_vocab, make_loader
    from utils import seed_everything, get_device, make_model, save_checkpoint, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def make_decoder_input(Y):
    """教材 9.7.4 的 teacher forcing：<bos> + Y[:, :-1]。"""
    bos = torch.full((Y.shape[0], 1), BOS_ID, device=Y.device, dtype=Y.dtype)
    return torch.cat([bos, Y[:, :-1]], dim=1)


def xavier_init_weights(m):
    """教材 9.7.4：对线性层做 Xavier 初始化。"""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)


def epoch_loss(net, data_iter, device, optimizer=None, max_batches=0):
    """返回按真实词元数量加权的平均交叉熵（忽略 padding）。"""
    training = optimizer is not None
    net.train(training)
    sum_loss = 0.0
    num_tokens = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for idx, batch in enumerate(data_iter):
            if max_batches and idx >= max_batches:
                break
            X, X_valid_len, Y, Y_valid_len = [x.to(device, non_blocking=True) for x in batch]
            dec_input = make_decoder_input(Y)
            if training:
                optimizer.zero_grad(set_to_none=True)
            Y_hat, _ = net(X, dec_input, X_valid_len)
            loss_sum = F.cross_entropy(
                Y_hat.reshape(-1, Y_hat.size(-1)), Y.reshape(-1),
                ignore_index=PAD_ID, reduction="sum")
            tokens = int(Y_valid_len.sum().item())
            if tokens == 0:
                continue
            if training:
                (loss_sum / tokens).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            sum_loss += loss_sum.detach().item()
            num_tokens += tokens
    if num_tokens == 0:
        raise ValueError("没有有效词元；请检查数据或 max_batches")
    return sum_loss / num_tokens


def save_curve(history_path, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with history_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    epochs = [int(r["epoch"]) for r in rows]
    plt.figure(figsize=(6, 4))
    for key, label in (("train_loss", "Train"), ("valid_loss", "Valid")):
        plt.plot(epochs, [float(r[key]) for r in rows], label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy per token")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def main():
    p = argparse.ArgumentParser(description="从零训练《动手学深度学习》第 10.7 节 Transformer")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--epochs", type=int, default=20, help="书中演示 200 轮；按你的计算预算调整")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--num-hiddens", type=int, default=32)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-num-hiddens", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--resume", type=Path, default=None, help="仅支持本教材版模型的 last.pt")
    p.add_argument("--max-train-batches", type=int, default=0, help="0=全量，调试时可限制")
    p.add_argument("--max-valid-batches", type=int, default=0, help="0=全量，调试时可限制")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.max_len < 2:
        p.error("epochs、batch-size、lr 必须大于 0；max-len 至少为 2")
    seed_everything(args.seed)
    device = get_device(args.device)
    vocab = load_vocab(args.data_dir)
    train_loader = make_loader("train", args.data_dir, args.batch_size)
    valid_loader = make_loader("valid", args.data_dir, args.batch_size, shuffle=False)
    config = dict(num_hiddens=args.num_hiddens, num_layers=args.num_layers,
                  num_heads=args.num_heads, ffn_num_hiddens=args.ffn_num_hiddens,
                  dropout=args.dropout, max_len=args.max_len)
    best_loss = float("inf")
    start_epoch = 1
    ckpt = None
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        if ckpt["vocab"] != vocab:
            raise ValueError("训练词表和 checkpoint 不一致，不能继续训练")
        config = ckpt["config"]
        best_loss = float(ckpt["best_valid_loss"])
        start_epoch = int(ckpt["epoch"]) + 1
    if start_epoch > args.epochs:
        p.error(f"已有模型训练至 {start_epoch-1} epoch；设置更大的 --epochs")
    net = make_model(config, vocab, device)
    if ckpt is None:
        net.apply(xavier_init_weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    if ckpt is not None:
        net.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        # 加载到 CPU 的优化器状态迁移至目标设备
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    history = args.results_dir / "history.csv"
    append = args.resume is not None and history.exists()
    print(f"device={device}  parameters={sum(p.numel() for p in net.parameters()):,}")
    print(f"train={len(train_loader.dataset)}  valid={len(valid_loader.dataset)}")
    if args.max_train_batches or args.max_valid_batches:
        print("警告：仅运行部分 batch 是调试模式，指标不代表完整训练结果。")
    with history.open("a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(["epoch", "train_loss", "valid_loss", "valid_ppl", "seconds"])
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.perf_counter()
            train_loss = epoch_loss(net, train_loader, device, optimizer,
                                    max_batches=args.max_train_batches)
            valid_loss = epoch_loss(net, valid_loader, device,
                                    max_batches=args.max_valid_batches)
            elapsed = time.perf_counter() - t0
            writer.writerow([epoch, train_loss, valid_loss,
                             math.exp(min(20, valid_loss)), round(elapsed, 2)])
            f.flush()
            improved = valid_loss < best_loss
            if improved:
                best_loss = valid_loss
                save_checkpoint(args.model_dir / "best.pt", net, optimizer, epoch,
                                best_loss, config, vocab)
            save_checkpoint(args.model_dir / "last.pt", net, optimizer, epoch,
                            best_loss, config, vocab)
            print(f"epoch={epoch:03d}  train={train_loss:.4f}  valid={valid_loss:.4f} "
                  f"ppl={math.exp(min(20, valid_loss)):.2f}  {elapsed:.1f}s"
                  + (" [best]" if improved else ""), flush=True)
            save_curve(history, args.results_dir / "loss_curve.png")
    print("已保存模型 best.pt / last.pt，以及 history.csv 和损失曲线（如安装 matplotlib）。")


if __name__ == "__main__":
    main()
