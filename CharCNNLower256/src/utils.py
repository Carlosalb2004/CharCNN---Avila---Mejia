import math
import json
import re
import numpy as np
from urllib.parse import urlsplit, urlunsplit
from sklearn import metrics

# text-preprocessing


def lower(text):
    return text.lower()


def remove_hashtags(text):
    clean_text = re.sub(r"#[A-Za-z0-9_]+", "", text)
    return clean_text


def remove_user_mentions(text):
    clean_text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    return clean_text

def normalize_url(u: str) -> str:
    try:
        u = (u or "").strip()
        parts = urlsplit(u)
        scheme = parts.scheme or "http"
        if not parts.netloc:
            parts = urlsplit(f"{scheme}://{u}")
        netloc, path, query, frag = parts.netloc, parts.path, parts.query, parts.fragment
        # host en minúsculas (respetando userinfo)
        if "@" in netloc:
            ui, hp = netloc.rsplit("@", 1); netloc = f"{ui}@{hp.lower()}"
        else:
            netloc = netloc.lower()
        # quitar puertos por defecto
        if ":" in netloc:
            host, port = netloc.rsplit(":", 1)
            if (scheme == "http" and port == "80") or (scheme == "https" and port == "443"):
                netloc = host
        # colapsar // en path
        path = re.sub(r"/{2,}", "/", path or "")
        # invariancia raíz (sin query/frag): sin slash final
        if (path == "" or path == "/") and not query and not frag:
            path = ""
        return urlunsplit((scheme, netloc, path, query, frag))
    except Exception:
        return (u or "").strip()

preprocessing_setps = {
    "remove_hashtags": remove_hashtags,
    "remove_user_mentions": remove_user_mentions,
    "lower": lower,
    "normalize_url": normalize_url,
}


def process_text(steps, text):
    s = text if isinstance(text, str) else ""
    if not steps: 
        return s
    for step in steps:
        fn = preprocessing_setps.get(step)
        if fn is not None:
            try:
                s = fn(s)
            except Exception:
                pass
    return s


# metrics // model evaluations


def get_evaluation(y_true, y_prob, list_metrics):
    y_pred = np.argmax(y_prob, -1)
    output = {}
    if "accuracy" in list_metrics:
        output["accuracy"] = metrics.accuracy_score(y_true, y_pred)
    if "f1" in list_metrics:
        output["f1"] = metrics.f1_score(y_true, y_pred, average="weighted")

    return output


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].contiguous().view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def _slice_text_for_url(text, max_length, strategy="head+tail", head_keep=128):
    seq = list(text or "")
    L = len(seq)
    if L <= max_length: return seq
    if strategy == "head": return seq[:max_length]
    if strategy == "tail": return seq[-max_length:]
    head = min(head_keep, max_length); tail = max_length - head
    return seq[:head] + seq[-tail:]

def preprocess_input(args):
    raw_text = getattr(args, "text", "") or ""
    steps = getattr(args, "steps", []) or []
    s = process_text(steps, raw_text)

    alphabet = (getattr(args, "alphabet", "") or "")
    extra    = (getattr(args, "extra_characters", "") or "")
    vocab = alphabet + extra
    C = len(vocab)
    if C == 0:
        raise ValueError("alphabet vacío.")
    char_to_idx = {ch: i for i, ch in enumerate(vocab)}

    max_length = int(getattr(args, "max_length", 256) or 256)
    strategy   = getattr(args, "truncate_strategy", "head+tail") or "head+tail"
    head_keep  = int(getattr(args, "head_keep", 128) or 128)

    seq = _slice_text_for_url(s, max_length, strategy, head_keep)
    rows = []
    for ch in seq:
        idx = char_to_idx.get(ch)
        if idx is None:
            rows.append(np.zeros(C, dtype=np.float32))  # UNK = vector cero
        else:
            e = np.zeros(C, dtype=np.float32); e[idx] = 1.0; rows.append(e)

    X = np.asarray(rows, dtype=np.float32)
    if len(X) < max_length:
        pad = np.zeros((max_length - len(X), C), dtype=np.float32)
        X = np.concatenate([X, pad], axis=0)
    if len(X) == 0:
        X = np.zeros((max_length, C), dtype=np.float32)
    return X


# cyclic learning rate scheduling


def cyclical_lr(stepsize, min_lr=1.7e-3, max_lr=1e-2):

    # Scaler: we can adapt this if we do not want the triangular CLR
    def scaler(x):
        return 1.0

    # Lambda function to calculate the LR
    def lr_lambda(it):
        return min_lr + (max_lr - min_lr) * relative(it, stepsize)

    # Additional function to see where on the cycle we are
    def relative(it, stepsize):
        cycle = math.floor(1 + it / (2 * stepsize))
        x = abs(it / stepsize - 2 * cycle + 1)
        return max(0, (1 - x)) * scaler(cycle)

    return lr_lambda
