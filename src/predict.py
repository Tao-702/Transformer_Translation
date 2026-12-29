"""
单句翻译入口。接收英文文本，默认加载 models/best.pt，输出法语翻译。
"""
import argparse
from pathlib import Path
try:
    from .utils import get_device, load_checkpoint, model_from_checkpoint, translate
except ImportError:
    from utils import get_device, load_checkpoint, model_from_checkpoint, translate

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="教材版 Transformer 翻译推理")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "models/best.pt")
    p.add_argument("--text", type=str, default="i am happy .")
    p.add_argument("--max-new-tokens", type=int, default=22)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if not a.checkpoint.exists():
        p.error("没有教材版 checkpoint；请先运行 python src/train.py")
    device = get_device(a.device)
    ckpt = load_checkpoint(a.checkpoint)
    net = model_from_checkpoint(ckpt, device)
    print("device:", device, "epoch:", ckpt["epoch"])
    print("English:", a.text)
    print("French:", translate(net, a.text, ckpt["vocab"], device, a.max_new_tokens))


if __name__ == "__main__":
    main()
