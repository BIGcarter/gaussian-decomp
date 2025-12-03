# main.py
import argparse
import logging
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

from helper import (
    setup_logging, dump_args, set_seed,
    init_loss_csv, append_loss_csv,
    parse_epochs_list, should_save_epoch, save_checkpoint
)

class MyDataset(Dataset):
    def __init__(self, data_path, split="train"):
        # TODO: 加载数据、根据 split 划分
        pass
    def __len__(self):
        # TODO: 返回样本数
        pass
    def __getitem__(self, idx):
        # TODO: 返回 (inputs, targets)
        pass

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: 定义网络层
        pass
    def forward(self, x):
        # TODO: 前向传播
        pass

def compute_loss(model, batch, device):
    """
    你可以在这里统一写：
    inputs, targets = batch
    inputs, targets = inputs.to(device), targets.to(device)
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    return loss, outputs
    """
    pass

def train_one_epoch(model, dataloader, optimizer, device, amp=False, grad_clip=None):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    total_loss, n = 0.0, 0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        if amp:
            with torch.cuda.amp.autocast():
                loss_out = compute_loss(model, batch, device)
        else:
            loss_out = compute_loss(model, batch, device)

        loss = loss_out[0] if isinstance(loss_out, tuple) else loss_out

        if amp:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.detach().item()); n += 1

    return total_loss / max(1, n)

def evaluate(model, dataloader, device):
    """
    返回一个验证度量（比如准确率）。None 也可以（则只记录 loss CSV 中的 train_loss）。
    """
    model.eval()
    metric = None
    with torch.no_grad():
        for batch in dataloader:
            # TODO: 推理并计算 metric
            pass
    return metric

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--data_path", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--model_name", type=str, default="MyModel")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=None)

    # 模型路径
    parser.add_argument("--model_path", type=str, default=None)

    # checkpoint 策略
    parser.add_argument("--ckpt_every", type=int, default=0)        # 每 N 个 epoch
    parser.add_argument("--ckpt_epochs", type=str, default="")      # 指定 epoch 列表，如 "1,5,10"
    parser.add_argument("--save_best", action="store_true")         # 依据 evaluate() 的 metric 保存最佳

    # 日志
    parser.add_argument("--log_level", type=str, default="INFO")
    parser.add_argument("--log_file", type=str, default=None)

    # 恢复
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    # 目录与日志
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    logs_dir = out_dir / "logs"
    losses_csv = out_dir / "losses.csv"
    log_file = Path(args.log_file) if args.log_file else logs_dir / "train.log"

    setup_logging(log_file, args.log_level)
    dump_args(args, out_dir)
    set_seed(args.seed, args.deterministic)

    device = torch.device(args.device)
    logging.info(f"Device: {device}")

    # 数据/模型
    if args.mode == "train":
        train_ds = MyDataset(args.data_path, split="train")
        val_ds   = MyDataset(args.data_path, split="val")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)
    else:
        eval_ds = MyDataset(args.data_path, split="eval")
        val_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)

    model = MyModel().to(device)

    # 优化器
    if args.optimizer == "adam":
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    # 恢复
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        logging.info(f"Resumed from: {args.resume} at epoch {start_epoch}")

    # 训练/评估
    if args.mode == "train":
        init_loss_csv(losses_csv)
        epochs_set = parse_epochs_list(args.ckpt_epochs)
        best_metric = None

        t0 = time.time()
        for epoch in range(start_epoch, args.epochs + 1):
            ep_start = time.time()
            logging.info(f"===== Epoch {epoch}/{args.epochs} =====")

            avg_train_loss = train_one_epoch(
                model, train_loader, optimizer, device, amp=args.amp, grad_clip=args.grad_clip
            )
            logging.info(f"Train loss: {avg_train_loss:.6f}")

            metric = evaluate(model, val_loader, device)
            if metric is not None:
                logging.info(f"Validation metric: {metric}")

            # 记录 CSV
            append_loss_csv(losses_csv, epoch, avg_train_loss, metric, time.time() - ep_start)

            # checkpoint 策略
            if should_save_epoch(epoch, args.ckpt_every, epochs_set):
                save_checkpoint(model, optimizer, epoch, args.model_name, ckpt_dir)

            # 最优模型
            if args.save_best and (metric is not None):
                if (best_metric is None) or (metric > best_metric):  # 假设越大越好
                    best_metric = metric
                    best_path = out_dir / f"{args.model_name}_best.pt"
                    torch.save(model.state_dict(), best_path)
                    logging.info(f"Best model updated: {best_path} (metric={best_metric})")

        # 最终权重
        final_path = Path(args.model_path) if args.model_path else (out_dir / f"{args.model_name}.pt")
        torch.save(model.state_dict(), final_path)
        logging.info(f"Final model saved to: {final_path}")
        logging.info(f"Total time: {time.time() - t0:.1f}s")

    else:  # eval
        model_path = Path(args.model_path) if args.model_path else (out_dir / f"{args.model_name}.pt")
        state = torch.load(model_path, map_location=device)
        if isinstance(state, dict) and "model_state" in state:
            model.load_state_dict(state["model_state"])
        else:
            model.load_state_dict(state)
        logging.info(f"Loaded model from: {model_path}")

        metric = evaluate(model, val_loader, device)
        logging.info(f"Evaluation metric: {metric}")

if __name__ == "__main__":
    main()