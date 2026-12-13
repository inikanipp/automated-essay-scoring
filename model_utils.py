"""
Modul arsitektur dan inferensi BGE-M3 Automated Essay Scoring (Skenario 2).

Dirancang ringan untuk berjalan langsung baik di Lokal maupun Streamlit Community Cloud
(TANPA HuggingFace Inference API / TANPA HF_TOKEN -> bebas error 402):
  - low_cpu_mem_usage=True + gc.collect() untuk menekan puncak pemakaian RAM
  - torch.set_num_threads(2) agar CPU instance cloud tidak jenuh/throttled
  - torch.inference_mode() + dynamic padding berurutan untuk inferensi CPU lebih cepat
  - 1x Backbone BAAI/bge-m3 (Frozen) + Ensemble 5-Fold CustomBGERegressionHead (20 MB)

Struktur layer dan prapemrosesan diselaraskan 100% dengan [2] bge_essay_scoring.ipynb.
"""

from __future__ import annotations

import gc
import os
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

# Konfigurasi sesuai notebook pelatihan BGE-M3 Skenario 2
MODEL_NAME = "BAAI/bge-m3"
MAX_LEN = 384
HIDDEN_SIZE = 1024
DROPOUT_RATE = 0.2
SCORE_MIN = 2.0
SCORE_MAX = 10.0

DEFAULT_ENSEMBLE_FILENAME = "bge_m3_5fold_heads.pt"
FALLBACK_BIN_FILENAME = "best_model_bge_fold5.bin"


def configure_torch_threads() -> int:
    """Membatasi jumlah thread CPU PyTorch agar UI Streamlit tetap responsif di cloud."""
    try:
        n_threads = int(os.getenv("AES_TORCH_THREADS", "2"))
    except ValueError:
        n_threads = 2
    n_threads = max(1, n_threads)
    try:
        torch.set_num_threads(n_threads)
    except Exception:
        pass
    return n_threads


def clean_text(text: Any) -> str:
    """Membersihkan spasi berlebih persis seperti fungsi clean_text saat pelatihan."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def format_file_size(num_bytes: int) -> str:
    """Memformat ukuran file ke MB atau GB secara rapi."""
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024**2)
    return f"{mb:.2f} MB"


def compute_evaluation_metrics(
    actuals: list[float] | np.ndarray,
    preds_continuous: list[float] | np.ndarray,
    score_min: int = int(SCORE_MIN),
    score_max: int = int(SCORE_MAX),
) -> dict[str, float]:
    """
    Menghitung metrik evaluasi standar skripsi (QWK, Gwet's AC2, RMSE, MAE)
    menggunakan NumPy murni (identik dengan notebook evaluasi Skenario 2).
    """
    y_true = np.asarray(actuals, dtype=float)
    y_pred = np.asarray(preds_continuous, dtype=float)
    if len(y_true) == 0:
        return {"qwk": 0.0, "ac2": 0.0, "rmse": 0.0, "mae": 0.0, "exact_match": 0.0, "within_1": 0.0}

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    labels = np.arange(score_min, score_max + 1)
    q = len(labels)
    y_true_int = np.clip(np.round(y_true), score_min, score_max).astype(int)
    y_pred_int = np.clip(np.round(y_pred), score_min, score_max).astype(int)

    exact_match = float(np.mean(y_true_int == y_pred_int) * 100.0)
    within_1 = float(np.mean(np.abs(y_true_int - y_pred_int) <= 1) * 100.0)

    label_to_idx = {int(lbl): i for i, lbl in enumerate(labels)}
    conf = np.zeros((q, q), dtype=float)
    for yt, yp in zip(y_true_int, y_pred_int):
        if int(yt) in label_to_idx and int(yp) in label_to_idx:
            conf[label_to_idx[int(yt)], label_to_idx[int(yp)]] += 1.0

    n = conf.sum()
    if n == 0 or q < 2:
        return {
            "qwk": 0.0,
            "ac2": 0.0,
            "rmse": rmse,
            "mae": mae,
            "exact_match": exact_match,
            "within_1": within_1,
        }

    idx = np.arange(q)
    w_penalty = ((idx[:, None] - idx[None, :]) ** 2) / ((q - 1) ** 2)
    w_agree = 1.0 - w_penalty

    # Quadratic Weighted Kappa (QWK)
    hist_true = conf.sum(axis=1)
    hist_pred = conf.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / n
    denom_qwk = float(np.sum(w_penalty * expected))
    if abs(denom_qwk) < 1e-12:
        qwk = 1.0 if float(np.sum(w_penalty * conf)) < 1e-12 else 0.0
    else:
        qwk = float(1.0 - (np.sum(w_penalty * conf) / denom_qwk))

    # Gwet's AC2 (bobot kuadratik, persis fungsi gwet_ac2 di notebook)
    pa = float(np.sum(w_agree * conf) / n)
    pi_k = (hist_true + hist_pred) / (2.0 * n)
    pe = float((np.sum(w_agree) / (q * (q - 1))) * np.sum(pi_k * (1.0 - pi_k)))
    if abs(1.0 - pe) < 1e-12:
        ac2 = 1.0 if abs(pa - 1.0) < 1e-12 else 0.0
    else:
        ac2 = float((pa - pe) / (1.0 - pe))

    return {
        "qwk": qwk,
        "ac2": ac2,
        "rmse": rmse,
        "mae": mae,
        "exact_match": exact_match,
        "within_1": within_1,
    }


class CustomBGERegressionHead(nn.Module):
    """
    Head regresi BGE-M3 Skenario 2:
    L2-Norm([CLS]) -> LayerNorm(1024) -> Dropout -> Linear(1024, 1024) -> Tanh
    -> Dropout -> Linear(1024, 1) -> Sigmoid -> Scaling ke [SCORE_MIN, SCORE_MAX]
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        score_min: float = SCORE_MIN,
        score_max: float = SCORE_MAX,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()
        self.dropout2 = nn.Dropout(dropout_rate)
        self.out_proj = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        self.score_min = float(score_min)
        self.score_max = float(score_max)

    def forward_embedding(self, embeddings: torch.Tensor) -> torch.Tensor:
        x = nn.functional.normalize(embeddings, p=2, dim=-1)
        x = self.layer_norm(x)
        x = self.dropout1(x)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout2(x)
        z = self.out_proj(x)
        norm_score = self.sigmoid(z)
        scaled_score = norm_score * (self.score_max - self.score_min) + self.score_min
        return scaled_score

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward_embedding(features[:, 0, :])


class BGEEssayScorer(nn.Module):
    """Model Single-Fold BGE-M3 Frozen Backbone + CustomBGERegressionHead (fallback .bin)."""

    def __init__(
        self,
        config: Any,
        hidden_size: int = HIDDEN_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        score_min: float = SCORE_MIN,
        score_max: float = SCORE_MAX,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_config(config)
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.regression_head = CustomBGERegressionHead(
            hidden_size=hidden_size,
            dropout_rate=dropout_rate,
            score_min=score_min,
            score_max=score_max,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.inference_mode():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
            return self.regression_head(last_hidden_state)


class BGEEnsembleScorer(nn.Module):
    """
    Model Ensemble 5-Fold BGE-M3 Skenario 2:
      - 1x Backbone BAAI/bge-m3 (Frozen, float32) dijalankan sekali per teks
      - 5x CustomBGERegressionHead (Fold 1-5) dijalankan pada vektor [CLS]
      - Skor akhir kontinu = rata-rata (mean) dari kelima fold
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_folds: int = 5,
        hidden_size: int = HIDDEN_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        score_min: float = SCORE_MIN,
        score_max: float = SCORE_MAX,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.heads = nn.ModuleList(
            [
                CustomBGERegressionHead(
                    hidden_size=hidden_size,
                    dropout_rate=dropout_rate,
                    score_min=score_min,
                    score_max=score_max,
                )
                for _ in range(num_folds)
            ]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.inference_mode():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            fold_preds = [head.forward_embedding(cls_emb) for head in self.heads]
            return torch.stack(fold_preds, dim=0).mean(dim=0)


def resolve_checkpoint_path(base_dir: str | os.PathLike[str] | None = None) -> Path:
    """
    Mencari file checkpoint di folder streamlit.
    Prioritas: bge_m3_5fold_heads.pt -> file *.pt/*.pth lainnya -> best_model_bge_fold5.bin -> *.bin
    """
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent

    preferred_pt = root / DEFAULT_ENSEMBLE_FILENAME
    if preferred_pt.exists():
        return preferred_pt

    pt_candidates = sorted(root.glob("*.pt")) + sorted(root.glob("*.pth"))
    if pt_candidates:
        return pt_candidates[0]

    fallback_bin = root / FALLBACK_BIN_FILENAME
    if fallback_bin.exists():
        return fallback_bin

    bin_candidates = sorted(root.glob("*.bin"))
    if bin_candidates:
        return bin_candidates[0]

    raise FileNotFoundError(
        f"File checkpoint model tidak ditemukan di '{root}'. "
        f"Pastikan '{DEFAULT_ENSEMBLE_FILENAME}' ada di folder tersebut."
    )


def _load_torch_file(path: Path, map_location: Any) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _from_pretrained_low_mem(model_name: str, local_files_only: bool = False) -> nn.Module:
    """Memuat backbone BGE-M3 dengan low_cpu_mem_usage=True agar puncak RAM minimal."""
    attempts = [
        {"dtype": torch.float32, "low_cpu_mem_usage": True, "local_files_only": local_files_only},
        {"torch_dtype": torch.float32, "low_cpu_mem_usage": True, "local_files_only": local_files_only},
        {"dtype": torch.float32, "local_files_only": local_files_only},
        {"torch_dtype": torch.float32, "local_files_only": local_files_only},
    ]
    last_err: Exception | None = None
    for kwargs in attempts:
        try:
            return AutoModel.from_pretrained(model_name, **kwargs)
        except (TypeError, ImportError) as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    return AutoModel.from_pretrained(model_name, local_files_only=local_files_only)


def _load_backbone(
    model_name: str,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """
    Memuat backbone BAAI/bge-m3 (Frozen, float32) dengan puncak RAM rendah:
      1. Cek cache HuggingFace lokal terlebih dahulu (instan, tanpa download)
      2. Jika ada .bin lokal di folder streamlit (laptop lokal), ambil bobot backbone.*-nya
      3. Di Streamlit Community Cloud (atau lokal tanpa .bin), unduh langsung dari
         HuggingFace Hub secara gratis dengan low_cpu_mem_usage=True (tanpa API token).
    """
    # 1. Cache HuggingFace lokal
    try:
        backbone = _from_pretrained_low_mem(model_name, local_files_only=True)
        gc.collect()
        return backbone, "HuggingFace Cache Lokal"
    except Exception:
        pass

    # 2. File .bin lokal (hanya di laptop lokal jika tersedia)
    local_bins = sorted(ckpt_dir.glob("best_model_bge_fold*.bin"))
    if local_bins:
        config = AutoConfig.from_pretrained(model_name)
        backbone = AutoModel.from_config(config)
        full_sd = _load_torch_file(local_bins[0], map_location=device)
        backbone_sd = {
            k.replace("backbone.", "", 1): v
            for k, v in full_sd.items()
            if k.startswith("backbone.")
        }
        del full_sd
        try:
            backbone.load_state_dict(backbone_sd, strict=True, assign=True)
        except TypeError:
            backbone.load_state_dict(backbone_sd, strict=True)
        del backbone_sd
        gc.collect()
        return backbone, f"Lokal ({local_bins[0].name})"

    # 3. Unduh langsung dari HuggingFace Hub (gratis, tanpa Inference API / token)
    backbone = _from_pretrained_low_mem(model_name, local_files_only=False)
    gc.collect()
    return backbone, "HuggingFace Hub (Langsung)"


def load_bge_scorer(
    checkpoint_path: str | os.PathLike[str],
    model_name: str = MODEL_NAME,
) -> tuple[nn.Module, Any, torch.device, dict[str, Any]]:
    """
    Memuat tokenizer dan model BGE-M3 secara langsung (hemat RAM, bebas API/402):
      - Bundle 5-Fold Heads (.pt) -> BGEEnsembleScorer (prioritas utama)
      - Bundle Single-Fold Head (.pt) -> BGEEnsembleScorer (1 fold)
      - Full state_dict (.bin) -> BGEEssayScorer (fallback lokal)
    """
    configure_torch_threads()

    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = _load_torch_file(ckpt, map_location=device)

    # Kasus 1: Bundle 5-Fold Heads (.pt)
    if isinstance(payload, dict) and "folds" in payload:
        target_model_name = str(payload.get("model_name", model_name))
        hidden_size = int(payload.get("hidden_size", HIDDEN_SIZE))
        dropout_rate = float(payload.get("dropout_rate", DROPOUT_RATE))
        score_min = float(payload.get("score_min", SCORE_MIN))
        score_max = float(payload.get("score_max", SCORE_MAX))
        fold_dict: dict[str, dict[str, torch.Tensor]] = payload["folds"]
        fold_keys = sorted(fold_dict.keys())

        tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        backbone, backbone_source = _load_backbone(target_model_name, ckpt.parent, device)

        model = BGEEnsembleScorer(
            backbone=backbone,
            num_folds=len(fold_keys),
            hidden_size=hidden_size,
            dropout_rate=dropout_rate,
            score_min=score_min,
            score_max=score_max,
        )

        for head_module, fkey in zip(model.heads, fold_keys):
            head_module.load_state_dict(fold_dict[fkey], strict=True)

        del payload
        model.float()
        model.to(device)
        model.eval()
        gc.collect()

        info = {
            "mode": f"Ensemble {len(fold_keys)}-Fold",
            "num_folds": len(fold_keys),
            "model_name": target_model_name,
            "checkpoint_name": ckpt.name,
            "checkpoint_size": format_file_size(ckpt.stat().st_size),
            "backbone_source": backbone_source,
            "device": str(device),
        }
        return model, tokenizer, device, info

    # Kasus 2: Bundle Single-Fold Head (.pt)
    if isinstance(payload, dict) and "regression_head" in payload:
        target_model_name = str(payload.get("model_name", model_name))
        tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        backbone, backbone_source = _load_backbone(target_model_name, ckpt.parent, device)

        model = BGEEnsembleScorer(
            backbone=backbone,
            num_folds=1,
            hidden_size=int(payload.get("hidden_size", HIDDEN_SIZE)),
            dropout_rate=float(payload.get("dropout_rate", DROPOUT_RATE)),
            score_min=float(payload.get("score_min", SCORE_MIN)),
            score_max=float(payload.get("score_max", SCORE_MAX)),
        )
        model.heads[0].load_state_dict(payload["regression_head"], strict=True)
        del payload
        model.float()
        model.to(device)
        model.eval()
        gc.collect()

        info = {
            "mode": "Single-Fold Head",
            "num_folds": 1,
            "model_name": target_model_name,
            "checkpoint_name": ckpt.name,
            "checkpoint_size": format_file_size(ckpt.stat().st_size),
            "backbone_source": backbone_source,
            "device": str(device),
        }
        return model, tokenizer, device, info

    # Kasus 3: Full state_dict (.bin) — backward compatibility
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)
    model = BGEEssayScorer(
        config=config,
        hidden_size=HIDDEN_SIZE,
        dropout_rate=DROPOUT_RATE,
        score_min=SCORE_MIN,
        score_max=SCORE_MAX,
    )
    try:
        model.load_state_dict(payload, strict=True, assign=True)
    except TypeError:
        model.load_state_dict(payload, strict=True)

    del payload
    model.float()
    model.to(device)
    model.eval()
    gc.collect()

    info = {
        "mode": "Single-Fold Full (.bin)",
        "num_folds": 1,
        "model_name": model_name,
        "checkpoint_name": ckpt.name,
        "checkpoint_size": format_file_size(ckpt.stat().st_size),
        "backbone_source": f"Lokal ({ckpt.name})",
        "device": str(device),
    }
    return model, tokenizer, device, info


def predict_essays(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    answers: list[str],
    batch_size: int = 8,
    max_len: int = MAX_LEN,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """
    Memprediksi skor untuk daftar jawaban esai (10 soal manual maupun batch Excel/CSV).
    Dioptimasi dengan deduplikasi teks identik, pengurutan panjang batch + dynamic padding,
    dan torch.inference_mode() agar jauh lebih cepat & hemat RAM di CPU (hasil identik).
    """
    cleaned_answers = [clean_text(ans) for ans in answers]
    non_empty_indices = [i for i, txt in enumerate(cleaned_answers) if txt]

    raw_scores: dict[int, float] = {}
    total_non_empty = len(non_empty_indices)

    if total_non_empty > 0:
        # Deduplikasi teks unik agar jawaban yang identik tidak dihitung berulang
        unique_texts: list[str] = []
        text_to_uid: dict[str, int] = {}
        idx_to_uid: list[tuple[int, int]] = []
        for idx in non_empty_indices:
            txt = cleaned_answers[idx]
            uid = text_to_uid.get(txt)
            if uid is None:
                uid = len(unique_texts)
                text_to_uid[txt] = uid
                unique_texts.append(txt)
            idx_to_uid.append((idx, uid))

        # Urutkan teks unik berdasarkan panjang karakter agar dynamic padding per batch minimal
        sorted_uids = sorted(range(len(unique_texts)), key=lambda u: len(unique_texts[u]))
        uid_scores: dict[int, float] = {}

        model.eval()
        processed_unique = 0
        total_unique = len(sorted_uids)

        with torch.inference_mode():
            for start in range(0, total_unique, batch_size):
                batch_uids = sorted_uids[start : start + batch_size]
                batch_texts = [unique_texts[u] for u in batch_uids]

                encoding = tokenizer(
                    batch_texts,
                    add_special_tokens=True,
                    max_length=max_len,
                    padding=True,
                    truncation=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                )

                input_ids = encoding["input_ids"].to(device)
                attention_mask = encoding["attention_mask"].to(device)

                preds = model(input_ids=input_ids, attention_mask=attention_mask)
                preds_np = preds.squeeze(-1).detach().cpu().numpy()

                if np.ndim(preds_np) == 0:
                    preds_np = np.array([float(preds_np)])

                for u, val in zip(batch_uids, preds_np):
                    uid_scores[u] = float(np.clip(val, SCORE_MIN, SCORE_MAX))

                processed_unique += len(batch_uids)
                if progress_callback is not None:
                    est_done = min(
                        total_non_empty,
                        int(round(total_non_empty * (processed_unique / max(total_unique, 1)))),
                    )
                    progress_callback(est_done, total_non_empty)

        for idx, uid in idx_to_uid:
            raw_scores[idx] = uid_scores[uid]

    results: list[dict[str, Any]] = []
    for i, txt in enumerate(cleaned_answers):
        is_empty = len(txt) == 0
        if is_empty:
            raw_val = 0.0
            rounded_val = 0
            word_count = 0
        else:
            raw_val = raw_scores[i]
            rounded_val = int(np.clip(np.round(raw_val), int(SCORE_MIN), int(SCORE_MAX)))
            word_count = len(txt.split())

        results.append(
            {
                "no": i + 1,
                "jawaban_bersih": txt,
                "jumlah_kata": word_count,
                "is_empty": is_empty,
                "skor_kontinu": round(raw_val, 2),
                "skor_bulat": rounded_val,
            }
        )

    return results
