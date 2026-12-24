#!/usr/bin/env python3
"""
Analyse de sentiments en français (Allociné) : TextCNN avec embeddings appris depuis zéro.

Différence avec la version précédente : AUCUN fichier d'embeddings externe (FastText, 4.5 Go)
n'est téléchargé ni lu. La couche nn.Embedding est initialisée aléatoirement et entraînée
avec le reste du modèle. L'entraînement démarre dès que les données sont prétraitées.

Conservés à l'identique : vocabulaire, architecture, labels, loss (CrossEntropy), métriques,
AdamW (lr=0.001), ReduceLROnPlateau, early stopping, recherche d'hyperparamètres.

Lancement (Colab) :
    !pip install -q datasets
    !python sentiment_cnn.py --smoke-test     # vérification en ~1 minute
    !python sentiment_cnn.py                  # entraînement complet
    !python sentiment_cnn.py --skip-search    # le plus rapide (sans recherche d'hyperparamètres)

Dans une cellule de notebook :  main(["--smoke-test"])
"""
from __future__ import annotations

import argparse
import html
import itertools
import json
import logging
import math
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("sentiment_cnn")

PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1
CLASS_NAMES = {0: "Négatif 🔴", 1: "Positif 🟢"}
EMBED_INIT_RANGE = 0.1

# Espace de recherche des hyperparamètres (le point de départ lr=1e-3 en fait partie)
SEARCH_SPACE = {
    "hidden_dim": [64, 128, 256],
    "batch_size": [32, 64, 128],
    "lr": [5e-4, 1e-3, 2e-3],
}


# =========================================================
# 1. Configuration
# =========================================================
@dataclass
class Config:
    # Prétraitement
    max_len: int = 200
    max_vocab: int = 30_000
    min_freq: int = 2
    # Modèle
    embedding_dim: int = 300
    hidden_dim: int = 128
    num_layers: int = 1
    bidirectional: bool = True
    kernel_sizes: tuple[int, ...] = (3, 5, 7)
    embed_dropout: float = 0.3
    dropout: float = 0.5
    # Optimisation
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    epochs: int = 15
    grad_clip: float = 1.0
    # Scheduler ReduceLROnPlateau
    sched_factor: float = 0.5
    sched_patience: int = 1
    min_lr: float = 1e-5
    # Early stopping
    patience: int = 4
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# 2. Prétraitement du texte
# =========================================================
_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_TOKEN_RE = re.compile(r"[^\W_]+'?|[!?]")  # mot (+ apostrophe : l', qu', c') ou ! ?


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("`", "'")
    return _REPEAT_RE.sub(r"\1\1", text)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(clean_text(text))


class Vocabulary:
    """Mapping mot <-> indice avec <PAD> et <UNK>. Construit uniquement sur le train."""

    def __init__(self, token_to_id: dict[str, int] | None = None) -> None:
        self.token_to_id = token_to_id or {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}

    @classmethod
    def build(cls, token_lists: list[list[str]], min_freq: int, max_vocab: int) -> "Vocabulary":
        counter = Counter(tok for toks in token_lists for tok in toks)
        vocab = cls()
        for token, freq in counter.most_common(max_vocab - 2):
            if freq < min_freq:
                break
            vocab.token_to_id[token] = len(vocab.token_to_id)
        return vocab

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: list[str], max_len: int) -> tuple[list[int], int]:
        ids = [self.token_to_id.get(tok, UNK_ID) for tok in tokens[:max_len]]
        length = max(len(ids), 1)
        return ids + [PAD_ID] * (max_len - len(ids)), length

    def encode_many(self, token_lists: list[list[str]], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.zeros((len(token_lists), max_len), dtype=np.int64)
        lengths = np.ones(len(token_lists), dtype=np.int64)
        for i, tokens in enumerate(token_lists):
            ids = [self.token_to_id.get(tok, UNK_ID) for tok in tokens[:max_len]]
            if ids:
                x[i, : len(ids)] = ids
                lengths[i] = len(ids)
        return torch.from_numpy(x), torch.from_numpy(lengths)


@dataclass
class Split:
    x: torch.Tensor
    lengths: torch.Tensor
    y: torch.Tensor


# =========================================================
# 3. Données : Allociné
# =========================================================
def _subsample(texts: list[str], labels: list[int], size: int, seed: int) -> tuple[list[str], list[int]]:
    if 0 < size < len(texts):
        idx = random.Random(seed).sample(range(len(texts)), size)
        return [texts[i] for i in idx], [labels[i] for i in idx]
    return texts, labels


def load_allocine(seed: int, train_size: int, eval_size: int = 0) -> dict[str, tuple[list[str], list[int]]]:
    """Charge Allociné (train / validation / test). Taille 0 = jeu complet."""
    from datasets import load_dataset  # import local : dépendance optionnelle

    ds, last_error = None, None
    for name in ("tblard/allocine", "allocine"):
        try:
            ds = load_dataset(name)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Impossible de charger '%s' : %s", name, exc)
    if ds is None:
        raise RuntimeError("Allociné introuvable. Vérifie `pip install datasets` et la connexion.") from last_error

    raw = {
        split: (list(ds[split]["review"]), [int(v) for v in ds[split]["label"]])
        for split in ("train", "validation", "test")
    }
    raw["train"] = _subsample(*raw["train"], train_size, seed)
    raw["validation"] = _subsample(*raw["validation"], eval_size, seed)
    raw["test"] = _subsample(*raw["test"], eval_size, seed)
    for split, (t, l) in raw.items():
        logger.info("%-10s : %6d exemples (%.1f%% positifs)", split, len(t), 100 * sum(l) / len(l))
    return raw


def prepare_splits(
    raw: dict[str, tuple[list[str], list[int]]], cfg: Config
) -> tuple[Vocabulary, dict[str, Split]]:
    start = time.time()
    tokens = {k: [tokenize(t) for t in texts] for k, (texts, _) in raw.items()}
    lens = np.array([len(t) for t in tokens["train"]])
    logger.info(
        "Longueur des critiques (train) : moyenne %.0f | médiane %.0f | %.1f%% tronquées à %d tokens",
        lens.mean(), np.median(lens), 100 * (lens > cfg.max_len).mean(), cfg.max_len,
    )
    vocab = Vocabulary.build(tokens["train"], cfg.min_freq, cfg.max_vocab)
    splits = {}
    for key, (_, labels) in raw.items():
        x, lengths = vocab.encode_many(tokens[key], cfg.max_len)
        splits[key] = Split(x, lengths, torch.tensor(labels, dtype=torch.long))
    logger.info("Vocabulaire : %d mots | prétraitement en %.1fs", len(vocab), time.time() - start)
    return vocab, splits


# =========================================================
# 4. Modèle TextCNN
# =========================================================
class SentimentCNN(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embedding_dim, padding_idx=PAD_ID)
        nn.init.uniform_(self.embedding.weight, -EMBED_INIT_RANGE, EMBED_INIT_RANGE)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()
        self.embedding.weight.requires_grad_(True)
        self.embed_dropout = nn.Dropout(cfg.embed_dropout)
        self.convs = nn.ModuleList([
            nn.Conv1d(cfg.embedding_dim, cfg.hidden_dim, kernel_size=k, padding=k // 2)
            for k in cfg.kernel_sizes
        ])
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_dim * len(cfg.kernel_sizes), 2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        valid = x.ne(PAD_ID)
        empty_rows = ~valid.any(dim=1)
        if empty_rows.any():
            valid = valid.clone()
            valid[empty_rows, 0] = True
        embedded = self.embed_dropout(self.embedding(x)).transpose(1, 2)
        pooled = []
        mask = valid.unsqueeze(1)
        for conv in self.convs:
            features = torch.relu(conv(embedded))
            features = features.masked_fill(~mask, torch.finfo(features.dtype).min)
            pooled.append(features.max(dim=2).values)
        features = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(features))


# =========================================================
# 5. Métriques, early stopping, entraînement
# =========================================================
def compute_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (classe positive) et matrice de confusion."""
    tp = int(((preds == 1) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


class EarlyStopping:
    """Arrête l'entraînement quand la loss de validation ne s'améliore plus."""

    def __init__(self, patience: int, min_delta: float = 1e-4) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict[str, torch.Tensor] | None = None
        self.counter = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch, self.counter = val_loss, epoch, 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience


def make_loader(split: Split, batch_size: int, shuffle: bool, seed: int, pin: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(split.x, split.lengths, split.y),
        batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None,
        pin_memory=pin,
    )


def train_epoch(model, loader, criterion, optimizer, params, grad_clip, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, lengths, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x, lengths)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += int((logits.argmax(1) == y).sum())
        n += y.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict[str, float]:
    model.eval()
    total_loss, preds_all, targets_all = 0.0, [], []
    for x, lengths, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x, lengths)
        total_loss += criterion(logits, y).item() * y.size(0)
        preds_all.append(logits.argmax(1).cpu())
        targets_all.append(y.cpu())
    preds, targets = torch.cat(preds_all), torch.cat(targets_all)
    metrics = compute_metrics(preds, targets)
    metrics["loss"] = total_loss / len(targets)
    return metrics


def run_experiment(
    name: str,
    cfg: Config,
    splits: dict[str, Split],
    vocab_size: int,
    device: torch.device,
    epochs: int | None = None,
) -> dict:
    """Entraîne un modèle (scheduler + early stopping) et retourne ses résultats de validation."""
    set_seed(cfg.seed)
    epochs = epochs or cfg.epochs
    pin = device.type == "cuda"
    model = SentimentCNN(vocab_size, cfg).to(device)

    # --- Vérification : les embeddings sont entraînables ET dans l'optimiseur ---
    emb_weight = model.embedding.weight
    if not emb_weight.requires_grad:
        raise RuntimeError("Les embeddings ne sont pas entraînables (requires_grad=False).")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if not any(p is emb_weight for group in optimizer.param_groups for p in group["params"]):
        raise RuntimeError("Les embeddings ne sont pas inclus dans l'optimiseur.")
    emb_initial = emb_weight.detach().clone()  # pour vérifier qu'ils évoluent bien

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.sched_factor, patience=cfg.sched_patience, min_lr=cfg.min_lr
    )
    criterion = nn.CrossEntropyLoss()
    stopper = EarlyStopping(cfg.patience)

    train_loader = make_loader(splits["train"], cfg.batch_size, True, cfg.seed, pin)
    val_loader = make_loader(splits["validation"], 512, False, cfg.seed, pin)

    history: dict[str, list[float]] = {
        k: [] for k in
        ("train_loss", "val_loss", "train_acc", "val_acc", "val_precision", "val_recall", "val_f1", "lr")
    }
    logger.info(
        "▶ %s | hidden=%d batch=%d lr=%g | embeddings entraînables ✔ (dans l'optimiseur ✔) | %s paramètres",
        name, cfg.hidden_dim, cfg.batch_size, cfg.lr, f"{sum(p.numel() for p in params):,}",
    )
    start = time.time()
    for epoch in range(1, epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, params, cfg.grad_clip, device)
        val = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["loss"])

        for key, value in (
            ("train_loss", tr_loss), ("val_loss", val["loss"]), ("train_acc", tr_acc),
            ("val_acc", val["accuracy"]), ("val_precision", val["precision"]),
            ("val_recall", val["recall"]), ("val_f1", val["f1"]), ("lr", lr_now),
        ):
            history[key].append(value)

        logger.info(
            "  ép. %02d/%d | lr %.1e | train loss %.4f acc %.3f | val loss %.4f acc %.3f P %.3f R %.3f F1 %.3f",
            epoch, epochs, lr_now, tr_loss, tr_acc, val["loss"], val["accuracy"],
            val["precision"], val["recall"], val["f1"],
        )
        if stopper.step(val["loss"], model, epoch):
            logger.info("  early stopping à l'époque %d (meilleure : %d)", epoch, stopper.best_epoch)
            break

    model.load_state_dict(stopper.best_state)  # on restaure le meilleur modèle
    best_val = evaluate(model, val_loader, criterion, device)
    emb_delta = float((model.embedding.weight.detach() - emb_initial).abs().max())
    del emb_initial
    seconds = time.time() - start
    logger.info(
        "✔ %s | meilleure époque %d | val loss %.4f acc %.3f F1 %.3f | %.0fs",
        name, stopper.best_epoch, best_val["loss"], best_val["accuracy"], best_val["f1"], seconds,
    )
    return {
        "name": name, "cfg": cfg, "history": history, "val": best_val,
        "best_epoch": stopper.best_epoch, "seconds": seconds, "state": stopper.best_state,
        "model": model, "emb_delta": emb_delta,
    }


def rank_key(result: dict) -> tuple[float, float]:
    """Meilleur = F1 de validation élevé, puis loss de validation faible."""
    return (-result["val"]["f1"], result["val"]["loss"])


def check_training_health(result: dict) -> bool:
    """Contrôles automatiques : l'entraînement fonctionne-t-il vraiment ?"""
    h = result["history"]
    finite = all(math.isfinite(v) for v in h["train_loss"] + h["val_loss"])
    decreasing = len(h["train_loss"]) < 2 or h["train_loss"][-1] < h["train_loss"][0]
    emb_updated = result["emb_delta"] > 0.0
    checks = [
        ("valeurs finies (pas de NaN/inf)", finite),
        (f"loss d'entraînement en baisse ({h['train_loss'][0]:.3f} -> {h['train_loss'][-1]:.3f})", decreasing),
        (f"embeddings mis à jour (Δmax = {result['emb_delta']:.4f})", emb_updated),
    ]
    logger.info("─── Vérifications de l'entraînement ───")
    for label, ok in checks:
        logger.info("  [%s] %s", "OK" if ok else "ÉCHEC", label)
    logger.info("  (accuracy val = %.3f ; le hasard = 0.500)", result["val"]["accuracy"])
    return all(ok for _, ok in checks)


# =========================================================
# 6. Recherche d'hyperparamètres
# =========================================================
def hyperparameter_search(base_cfg, splits, vocab_size, device, n_trials, search_epochs) -> list[dict]:
    grid = list(itertools.product(SEARCH_SPACE["hidden_dim"], SEARCH_SPACE["batch_size"], SEARCH_SPACE["lr"]))
    base = (base_cfg.hidden_dim, base_cfg.batch_size, base_cfg.lr)
    random.Random(base_cfg.seed).shuffle(grid)
    if base in grid:
        grid.remove(base)
    grid = [base] + grid  # le point de départ (lr=0.001) est toujours testé
    if n_trials > 0:
        grid = grid[:n_trials]
    logger.info("Recherche d'hyperparamètres : %d combinaisons × %d époques max", len(grid), search_epochs)

    trials = []
    for i, (hidden, batch, lr) in enumerate(grid, start=1):
        cfg = replace(base_cfg, hidden_dim=hidden, batch_size=batch, lr=lr)
        res = run_experiment(f"essai {i}/{len(grid)}", cfg, splits, vocab_size, device, epochs=search_epochs)
        res["state"], res["model"] = None, None  # libère la mémoire : on réentraîne le meilleur
        trials.append(res)
    return sorted(trials, key=rank_key)


def log_table(title: str, results: list[dict], keys: list[str]) -> None:
    logger.info("─── %s ───", title)
    logger.info(
        f"{'':<18}" + "".join(f"{k:>11}" for k in keys)
        + f"{'val_loss':>10}{'val_acc':>9}{'val_P':>8}{'val_R':>8}{'val_F1':>8}"
    )
    for r in results:
        cfg_values = "".join(f"{str(getattr(r['cfg'], k)):>11}" for k in keys)
        v = r["val"]
        logger.info(
            f"{r['name']:<18}{cfg_values}{v['loss']:>10.4f}{v['accuracy']:>9.3f}"
            f"{v['precision']:>8.3f}{v['recall']:>8.3f}{v['f1']:>8.3f}"
        )


# =========================================================
# 7. Visualisation
# =========================================================
def _finish(fig, path: Path, show: bool) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    logger.info("Figure sauvegardée : %s", path)
    if show:
        plt.show()
    plt.close(fig)


def plot_final_curves(history: dict[str, list[float]], path: Path, show: bool) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Validation")
    axes[0].set(title="Loss", xlabel="Époques", ylabel="Loss")
    axes[1].plot(epochs, history["train_acc"], marker="o", label="Accuracy train")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Accuracy val")
    axes[1].plot(epochs, history["val_f1"], marker="^", label="F1 val")
    axes[1].set(title="Accuracy / F1", xlabel="Époques")
    axes[2].plot(epochs, history["lr"], marker="o", color="darkorange", label="Learning rate")
    axes[2].set(title="Learning rate (ReduceLROnPlateau)", xlabel="Époques", yscale="log")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()
    _finish(fig, path, show)


def plot_confusion(metrics: dict[str, float], path: Path, show: bool) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=14)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Négatif", "Positif"],
           yticklabels=["Négatif", "Positif"], xlabel="Prédit", ylabel="Réel",
           title="Matrice de confusion (test)")
    _finish(fig, path, show)


# =========================================================
# 8. Sauvegarde, inférence, ressources
# =========================================================
def save_checkpoint(path: Path, state: dict, vocab: Vocabulary, cfg: Config) -> None:
    torch.save({"model_state": state, "vocab": vocab.token_to_id, "config": asdict(cfg)}, path)
    logger.info("Modèle sauvegardé : %s", path)


class SentimentPredictor:
    def __init__(self, model: SentimentCNN, vocab: Vocabulary, cfg: Config, device: torch.device):
        self.model, self.vocab, self.cfg, self.device = model.to(device).eval(), vocab, cfg, device

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device) -> "SentimentPredictor":
        ckpt = torch.load(path, map_location=device)
        # On ignore les clés inconnues (ex. anciens checkpoints avec "embedding_mode")
        valid = {k: v for k, v in ckpt["config"].items() if k in Config.__dataclass_fields__}
        cfg = Config(**valid)
        vocab = Vocabulary(ckpt["vocab"])
        model = SentimentCNN(len(vocab), cfg)
        model.load_state_dict(ckpt["model_state"])
        return cls(model, vocab, cfg, device)

    @torch.no_grad()
    def predict(self, text: str) -> tuple[str, float]:
        ids, length = self.vocab.encode(tokenize(text), self.cfg.max_len)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        probs = torch.softmax(self.model(x, torch.tensor([length])), dim=1).squeeze(0)
        pred = int(probs.argmax())
        return CLASS_NAMES[pred], float(probs[pred])


def resource_report(device: torch.device) -> dict[str, float | None]:
    """Pic de RAM (processus) et de mémoire GPU, pour comparer avec l'ancienne version."""
    peak_ram_mb = None
    try:
        import resource  # Linux / macOS (Colab inclus)

        peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Ko -> Mo sous Linux
    except ImportError:
        pass
    peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {"peak_ram_mb": peak_ram_mb, "peak_gpu_mb": peak_gpu_mb}


# =========================================================
# 9. Programme principal
# =========================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TextCNN sans embeddings externes sur Allociné")
    p.add_argument("--train-size", type=int, default=40_000, help="taille du train (0 = complet, 160k)")
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--embedding-dim", type=int, default=Config.embedding_dim,
                   help="dimension des embeddings (300 = identique à avant ; 128 = plus léger)")
    p.add_argument("--search-epochs", type=int, default=6, help="époques max par essai d'hyperparamètres")
    p.add_argument("--search-trials", type=int, default=8, help="nb d'essais (0 = grille complète de 27)")
    p.add_argument("--skip-search", action="store_true", help="ne pas faire la recherche d'hyperparamètres")
    p.add_argument("--smoke-test", action="store_true",
                   help="test rapide (2000 critiques, 3 époques, sans recherche) pour vérifier le pipeline")
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--show", action="store_true", help="affiche les figures")
    args, _ = p.parse_known_args(argv)  # tolère les arguments injectés par Colab/Jupyter
    return args


def main(argv: list[str] | None = None) -> None:
    t_start = time.time()
    args = parse_args(argv)
    eval_size = 0
    if args.smoke_test:
        args.train_size, eval_size, args.epochs = 2_000, 1_000, 3
        args.skip_search = True
        args.output_dir = "outputs_smoke"
        logger.info("MODE SMOKE TEST : 2000 critiques d'entraînement, 3 époques, sans recherche")

    base_cfg = Config(epochs=args.epochs, seed=args.seed, embedding_dim=args.embedding_dim)
    set_seed(base_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Device : %s | torch %s", device, torch.__version__)

    # --- 1. Données (aucun fichier d'embeddings externe) -----------------
    raw = load_allocine(base_cfg.seed, args.train_size, eval_size)
    vocab, splits = prepare_splits(raw, base_cfg)
    startup_seconds = time.time() - t_start
    logger.info("Prêt à entraîner après %.1fs (aucun téléchargement d'embeddings)", startup_seconds)

    # --- 2. Entraînement de référence (lr = 0.001) -----------------------
    baseline = run_experiment("baseline", base_cfg, splits, len(vocab), device)
    log_table("Modèle de référence", [baseline], ["hidden_dim", "batch_size", "lr"])
    final = baseline

    # --- 3. Recherche d'hyperparamètres ----------------------------------
    trials: list[dict] = []
    if not args.skip_search:
        trials = hyperparameter_search(
            base_cfg, splits, len(vocab), device, args.search_trials, args.search_epochs
        )
        log_table("Recherche d'hyperparamètres (triée par F1 val)", trials, ["hidden_dim", "batch_size", "lr"])
        tuned = run_experiment("modèle final", replace(trials[0]["cfg"], epochs=args.epochs),
                               splits, len(vocab), device)
        if rank_key(tuned) < rank_key(baseline):
            final = tuned
        else:
            logger.info("La configuration de référence reste la meilleure : conservée.")
    final_cfg: Config = final["cfg"]
    healthy = check_training_health(final)

    # --- 4. Évaluation finale sur le TEST (une seule fois) ---------------
    test_loader = make_loader(splits["test"], 512, False, final_cfg.seed, device.type == "cuda")
    test = evaluate(final["model"], test_loader, nn.CrossEntropyLoss(), device)
    logger.info("═══ RÉSULTATS TEST ═══")
    logger.info(
        "loss %.4f | accuracy %.2f%% | precision %.3f | recall %.3f | F1 %.3f",
        test["loss"], 100 * test["accuracy"], test["precision"], test["recall"], test["f1"],
    )
    logger.info("Matrice de confusion : TP=%d TN=%d FP=%d FN=%d", test["tp"], test["tn"], test["fp"], test["fn"])
    gap = final["history"]["train_acc"][final["best_epoch"] - 1] - final["val"]["accuracy"]
    logger.info("Écart d'accuracy train - val (indicateur d'overfitting) : %+.3f", gap)

    plot_final_curves(final["history"], out_dir / "final_curves.png", args.show)
    plot_confusion(test, out_dir / "confusion_matrix.png", args.show)

    # --- 5. Sauvegarde ----------------------------------------------------
    ckpt_path = out_dir / "sentiment_cnn.pt"
    save_checkpoint(ckpt_path, final["state"], vocab, final_cfg)
    resources = resource_report(device)
    resources.update(startup_seconds=startup_seconds, total_seconds=time.time() - t_start)
    logger.info(
        "Ressources : démarrage %.1fs | total %.0fs | pic RAM %s | pic GPU %s",
        resources["startup_seconds"], resources["total_seconds"],
        f"{resources['peak_ram_mb']:.0f} Mo" if resources["peak_ram_mb"] else "n/a",
        f"{resources['peak_gpu_mb']:.0f} Mo" if resources["peak_gpu_mb"] else "n/a",
    )
    summary = {
        "final_config": asdict(final_cfg),
        "test_metrics": test,
        "validation_metrics": final["val"],
        "baseline_validation_metrics": baseline["val"],
        "hyperparameter_search": [
            {"hidden_dim": r["cfg"].hidden_dim, "batch_size": r["cfg"].batch_size, "lr": r["cfg"].lr, "val": r["val"]}
            for r in trials
        ],
        "training_health_ok": healthy,
        "resources": resources,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # --- 6. Inférence sur de nouvelles phrases ----------------------------
    predictor = SentimentPredictor.from_checkpoint(ckpt_path, device)
    logger.info("═══ PRÉDICTIONS ═══")
    for sentence in (
        "Un film magnifique avec des acteurs formidables, je recommande !",
        "Quel navet, je me suis ennuyé du début à la fin.",
        "Ce n'est pas terrible, l'histoire est confuse et les dialogues sont plats.",
        "Pas mal du tout, une vraie bonne surprise.",
        "Scénario prévisible mais la réalisation est superbe.",
    ):
        label, confidence = predictor.predict(sentence)
        logger.info("%s -> %s (confiance %.1f%%)", sentence, label, 100 * confidence)

    if args.smoke_test:
        logger.info("SMOKE TEST : %s", "RÉUSSI ✔" if healthy else "ÉCHEC ✘ (voir les vérifications ci-dessus)")


if __name__ == "__main__":
    main()