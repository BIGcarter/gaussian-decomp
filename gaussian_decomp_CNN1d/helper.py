# helper.py
import json
import logging
from pathlib import Path
import random
import torch

__all__ = [
    "setup_logging",
    "dump_args",
    "set_seed",
    "init_loss_csv",
    "append_loss_csv",
    "parse_epochs_list",
    "should_save_epoch",
    "save_checkpoint",
]

# ---------- 日志 ----------
def setup_logging(log_file: Path, log_level: str = "INFO"):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, log_level.upper(), logging.INFO)
    fmt = "[%(asctime)s] [%(levelname)s] %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # 清理旧 handlers，避免重复日志
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(fmt, datefmt))
    logging.getLogger().addHandler(fh)

def dump_args(args, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

# ---------- 随机性/复现 ----------
def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ---------- Loss CSV ----------
def init_loss_csv(csv_path: Path):
    is_new = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if is_new:
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_metric,time_sec\n")

def append_loss_csv(csv_path: Path, epoch: int, train_loss: float, val_metric, elapsed: float):
    with open(csv_path, "a", encoding="utf-8") as f:
        v = "" if val_metric is None else f"{val_metric:.6f}"
        f.write(f"{epoch},{train_loss:.6f},{v},{elapsed:.3f}\n")

# ---------- Checkpoint 策略 ----------
def parse_epochs_list(s: str):
    if not s:
        return set()
    return set(int(x.strip()) for x in s.split(",") if x.strip())

def should_save_epoch(epoch: int, every: int, epochs_set: set[int]):
    if epoch in epochs_set:
        return True
    if every and every > 0 and (epoch % every == 0):
        return True
    return False

def save_checkpoint(model, optimizer, epoch: int, model_name: str, ckpt_dir: Path):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"{model_name}_epoch{epoch}.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        path,
    )
    logging.info(f"Checkpoint saved: {path}")
    return path