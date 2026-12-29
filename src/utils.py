"""工程层工具：与教材模型结构分离，便于阅读和维护。
管理设备、随机种子和模型检查点，也实现预测时的逐词贪心解码。"""

from pathlib import Path
import random
import re
import torch

try:
    from .data import BOS_ID, EOS_ID
    from .model import build_transformer
    from .preprocess import tokenize
except ImportError:
    from data import BOS_ID, EOS_ID
    from model import build_transformer
    from preprocess import tokenize


def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 不支持 CUDA；可选 --device cpu")
    return torch.device(name)


def make_model(config, vocab, device="cpu"):
    return build_transformer(len(vocab["src"]), len(vocab["tgt"]), **config).to(device)


def save_checkpoint(path, net, optimizer, epoch, best_valid_loss, config, vocab):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_kind": "d2l_transformer_10_7",
        "model_state": net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_valid_loss": best_valid_loss,
        "config": config,
        "vocab": vocab,
    }, path)


def load_checkpoint(path, device="cpu"):
    # 仅加载可信来源的 checkpoint。weights_only=True 可避免任意 pickle 对象。
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("model_kind") != "d2l_transformer_10_7":
        raise ValueError("这不是教材版模型权重。原项目的 best.pt/last.pt 不可直接兼容。")
    return ckpt


def model_from_checkpoint(ckpt, device):
    model = make_model(ckpt["config"], ckpt["vocab"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def detokenize(words):
    return re.sub(r"\s+([,.!?;:])", r"\1", " ".join(words))


@torch.inference_mode()
def translate(net, sentence, vocab, device, max_new_tokens=22, return_attention=False):
    """自回归贪心解码（使用每层缓存）。"""
    net.eval()
    src_words = tokenize(sentence)
    if not src_words:
        raise ValueError("请输入非空英文句子")
    if len(src_words) + 1 > net.encoder.pos_encoding.P.shape[1]:
        raise ValueError("源语句超过模型位置编码上限")
    if max_new_tokens > net.decoder.pos_encoding.P.shape[1]:
        raise ValueError("生成上限超过模型位置编码上限")
    src_ids = [vocab["src"].get(word, vocab["src"]["<unk>"]) for word in src_words]
    src_ids += [EOS_ID]
    X = torch.tensor([src_ids], dtype=torch.long, device=device)
    X_valid_len = torch.tensor([len(src_ids)], device=device)
    enc_outputs = net.encoder(X, X_valid_len)
    dec_state = net.decoder.init_state(enc_outputs, X_valid_len)
    dec_X = torch.tensor([[BOS_ID]], dtype=torch.long, device=device)
    pred_ids = []
    attention_steps = []
    for _ in range(max_new_tokens):
        Y, dec_state = net.decoder(dec_X, dec_state)
        dec_X = Y.argmax(dim=2)
        idx = int(dec_X.item())
        if return_attention:
            # 克隆避免下一步注意力覆盖引用
            attention_steps.append([[w.detach().cpu().clone() for w in attn]
                                    for attn in net.decoder.attention_weights])
        if idx == EOS_ID:
            break
        pred_ids.append(idx)
    inverse_vocab = {v: k for k, v in vocab["tgt"].items()}
    output = [inverse_vocab.get(idx, "<unk>") for idx in pred_ids
              if idx not in (0, BOS_ID)]
    result = detokenize(output)
    return (result, attention_steps) if return_attention else result
