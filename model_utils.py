"""
Modul arsitektur dan inferensi BGE-M3 Automated Essay Scoring (Skenario 2).

Mendukung 2 mode eksekusi secara DINAMIS dari 1 codebase yang sama:
  1. Mode Lokal (tanpa HF_TOKEN):
     - Menjalankan backbone BAAI/bge-m3 secara lokal (cache HF / .bin lokal)
     - + Ensemble 5-Fold CustomBGERegressionHead dari bge_m3_5fold_heads.pt
     - Tidak memanggil API HuggingFace sama sekali.
  2. Mode Cloud / Streamlit Community Cloud (jika HF_TOKEN tersedia di Secrets/Env):
     - Tidak memuat backbone 2.27 GB ke RAM (hemat RAM < 300 MB, anti-OOM di Streamlit Cloud)
     - Mengambil embedding BAAI/bge-m3 via HuggingFace Inference API (InferenceClient)
     - Menjalankan Ensemble 5-Fold CustomBGERegressionHead dari bge_m3_5fold_heads.pt secara lokal.

Struktur layer dan prapemrosesan diselaraskan 100% dengan [2] bge_essay_scoring.ipynb.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

# Konfigurasi sesuai notebook pelatihan BGE-M3 Skenario 2
MODEL_NAME = "BAAI/bge-m3"
MAX_LEN = 384
HIDDEN_SIZE = 1024
DROPOUT_RATE = 0.2
SCORE_MIN = 2.0
SCORE_MAX = 10.0

DEFAULT_ENSEMBLE_FILENAME = "bge_m3_5fold_heads.pt"
FALLBACK_BIN_FILENAME = "best_model_bge_fold5.bin"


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


def score_category(rounded_score: int, is_empty: bool = False) -> str:
    """Mengelompokkan skor bulat (2-10) ke kategori predikat yang mudah dibaca."""
    if is_empty or rounded_score <= 0:
        return "Belum Dijawab"
    if rounded_score >= 9:
        return "Sangat Baik"
    if rounded_score >= 7:
        return "Baik"
    if rounded_score >= 5:
        return "Cukup"
    return "Perlu Bimbingan"


def overall_grade(total_score: float) -> str:
    """Predikat keseluruhan pada skala total 0-100."""
    if total_score >= 85:
        return "Sangat Baik (A)"
    if total_score >= 70:
        return "Baik (B)"
    if total_score >= 55:
        return "Cukup (C)"
    if total_score > 0:
        return "Perlu Bimbingan (D)"
    return "Belum Dinilai"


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
        """Menerima vektor embedding [batch_size, 1024] lalu menerapkan L2-Norm + Scoring Head."""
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
        # features: last_hidden_state [batch_size, seq_len, 1024] -> ambil token [CLS] (index 0)
        return self.forward_embedding(features[:, 0, :])


class BGEEssayScorer(nn.Module):
    """Model Single-Fold BGE-M3 Frozen Backbone + CustomBGERegressionHead (fallback .bin lokal)."""

    def __init__(
        self,
        config: Any,
        hidden_size: int = HIDDEN_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        score_min: float = SCORE_MIN,
        score_max: float = SCORE_MAX,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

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
        with torch.no_grad():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
        return self.regression_head(last_hidden_state)


class BGEEnsembleScorer(nn.Module):
    """
    Model Ensemble 5-Fold BGE-M3 Skenario 2 (Mode Lokal):
      - 1x Backbone BAAI/bge-m3 (Frozen, float32) dijalankan sekali per input
      - 5x CustomBGERegressionHead (Fold 1-5) dijalankan pada last_hidden_state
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
        with torch.no_grad():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
            fold_preds = [head(last_hidden_state) for head in self.heads]
            return torch.stack(fold_preds, dim=0).mean(dim=0)


class BGEApiEnsembleScorer(nn.Module):
    """
    Model Ensemble 5-Fold BGE-M3 Ringan (Mode Cloud / HuggingFace Inference API):
      - Tanpa backbone 2.27 GB di RAM (hemat RAM, aman untuk Streamlit Community Cloud)
      - Hanya menyimpan 5x CustomBGERegressionHead (~20 MB) dari bge_m3_5fold_heads.pt
      - Embedding 1024-dim diambil dari HuggingFace Inference API (BAAI/bge-m3)
    """

    def __init__(
        self,
        hf_token: str,
        model_name: str = MODEL_NAME,
        provider: str = "hf-inference",
        num_folds: int = 5,
        hidden_size: int = HIDDEN_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        score_min: float = SCORE_MIN,
        score_max: float = SCORE_MAX,
    ) -> None:
        super().__init__()
        self.hf_token = hf_token
        self.model_name = model_name
        self.provider = provider
        self.hidden_size = hidden_size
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

    def _call_hf_embeddings(self, batch_texts: list[str]) -> np.ndarray:
        from huggingface_hub import InferenceClient

        # Coba provider utama (hf-inference), fallback ke 'auto' jika diperlukan
        providers_to_try = [self.provider]
        if self.provider != "auto":
            providers_to_try.append("auto")

        last_err: Exception | None = None
        for prov in providers_to_try:
            client = InferenceClient(
                provider=prov,
                api_key=self.hf_token,
                timeout=60,
            )
            for attempt in range(3):
                try:
                    raw = client.feature_extraction(
                        text=batch_texts,
                        model=self.model_name,
                        normalize=True,
                        truncate=True,
                    )
                    arr = np.asarray(raw, dtype=np.float32)
                    return _coerce_embeddings_2d(arr, len(batch_texts), self.hidden_size)
                except Exception as exc:
                    last_err = exc
                    msg = str(exc).lower()
                    # Retry ringan jika model di HF sedang loading/cold-start (503/504/429)
                    if any(code in msg for code in ("503", "504", "429", "loading", "timeout")):
                        if attempt < 2:
                            time.sleep(2.0 * (attempt + 1))
                            continue
                    break

        raise RuntimeError(
            f"Gagal mengambil embedding '{self.model_name}' dari HuggingFace Inference API. "
            f"Pastikan HF_TOKEN valid dan memiliki izin Inference Providers. Detail: {last_err}"
        )

    def predict_texts(self, batch_texts: list[str], device: torch.device) -> np.ndarray:
        emb_np = self._call_hf_embeddings(batch_texts)
        emb_tensor = torch.from_numpy(emb_np).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            fold_preds = [head.forward_embedding(emb_tensor) for head in self.heads]
            mean_preds = torch.stack(fold_preds, dim=0).mean(dim=0)
        return mean_preds.squeeze(-1).detach().cpu().numpy()


def _coerce_embeddings_2d(arr: np.ndarray, expected_batch: int, hidden_size: int) -> np.ndarray:
    """
    Menormalisasi berbagai bentuk output feature_extraction HF API menjadi [batch, hidden_size]:
      - 1D (1024,)                  -> (1, 1024)
      - 2D (batch, 1024)            -> (batch, 1024)
      - 2D (seq_len, 1024) [batch=1]-> ambil [CLS] index 0 -> (1, 1024)
      - 3D (batch, seq_len, 1024)   -> ambil [CLS] index 0 -> (batch, 1024)
    """
    if arr.ndim == 1:
        if arr.shape[0] != hidden_size:
            raise ValueError(f"Dimensi embedding tidak sesuai: {arr.shape} (harus {hidden_size})")
        return arr.reshape(1, hidden_size)

    if arr.ndim == 2:
        if arr.shape[1] != hidden_size:
            raise ValueError(f"Dimensi embedding tidak sesuai: {arr.shape} (harus *, {hidden_size})")
        if expected_batch == 1 and arr.shape[0] > 1:
            return arr[0:1, :]
        if arr.shape[0] == expected_batch:
            return arr
        raise ValueError(
            f"Jumlah baris embedding API ({arr.shape[0]}) != jumlah teks batch ({expected_batch})"
        )

    if arr.ndim == 3:
        if arr.shape[2] != hidden_size or arr.shape[0] != expected_batch:
            raise ValueError(
                f"Dimensi tensor 3D API tidak sesuai: {arr.shape} (harus {expected_batch}, *, {hidden_size})"
            )
        return arr[:, 0, :]

    raise ValueError(f"Bentuk output embedding API tidak dikenali: ndim={arr.ndim}, shape={arr.shape}")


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


def _load_backbone_from_hub_or_local_bin(
    model_name: str,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """
    Memuat backbone BAAI/bge-m3 (Frozen, float32) secara lokal:
      1. Cek cache HuggingFace lokal terlebih dahulu (tanpa download ulang)
      2. Jika belum ada di cache dan tersedia .bin lokal di folder streamlit,
         ambil bobot backbone.* langsung dari .bin lokal (hemat kuota internet lokal)
      3. Jika tidak ada .bin lokal, unduh dari HuggingFace Hub ke cache lokal.
    """
    from transformers import AutoConfig, AutoModel

    # 1. Coba cache HuggingFace lokal terlebih dahulu
    try:
        try:
            backbone = AutoModel.from_pretrained(
                model_name, dtype=torch.float32, local_files_only=True
            )
        except TypeError:
            backbone = AutoModel.from_pretrained(
                model_name, torch_dtype=torch.float32, local_files_only=True
            )
        return backbone, "HuggingFace Cache Lokal"
    except Exception:
        pass

    # 2. Jika ada .bin lokal di folder yang sama (lingkungan lokal), pakai backbone-nya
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
        try:
            backbone.load_state_dict(backbone_sd, strict=True, assign=True)
        except TypeError:
            backbone.load_state_dict(backbone_sd, strict=True)
        return backbone, f"Lokal ({local_bins[0].name})"

    # 3. Lokal tanpa .bin: unduh sekali dari HuggingFace Hub ke cache lokal
    try:
        backbone = AutoModel.from_pretrained(model_name, dtype=torch.float32)
    except TypeError:
        backbone = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
    return backbone, "HuggingFace Hub (Lokal)"


def load_bge_scorer(
    checkpoint_path: str | os.PathLike[str],
    model_name: str = MODEL_NAME,
    hf_token: str | None = None,
    hf_provider: str = "hf-inference",
) -> tuple[nn.Module, Any, torch.device, dict[str, Any]]:
    """
    Memuat model scoring BGE-M3 secara dinamis:
      - Jika hf_token diberikan (Mode Cloud / Streamlit Secrets) & checkpoint berupa .pt head:
          -> Menggunakan BGEApiEnsembleScorer (embedding via HuggingFace API + 5 head lokal, hemat RAM!)
      - Jika hf_token None / kosong (Mode Lokal):
          -> Menggunakan BGEEnsembleScorer / BGEEssayScorer sepenuhnya lokal tanpa panggil API!
    """
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = _load_torch_file(ckpt, map_location=device)
    token_clean = (hf_token or "").strip()

    # =========================================================================
    # MODE CLOUD / API: HF_TOKEN aktif + checkpoint head (.pt)
    # =========================================================================
    if token_clean and isinstance(payload, dict) and ("folds" in payload or "regression_head" in payload):
        target_model_name = str(payload.get("model_name", model_name))
        hidden_size = int(payload.get("hidden_size", HIDDEN_SIZE))
        dropout_rate = float(payload.get("dropout_rate", DROPOUT_RATE))
        score_min = float(payload.get("score_min", SCORE_MIN))
        score_max = float(payload.get("score_max", SCORE_MAX))

        if "folds" in payload:
            fold_dict: dict[str, dict[str, torch.Tensor]] = payload["folds"]
            fold_keys = sorted(fold_dict.keys())
            head_sds = [fold_dict[k] for k in fold_keys]
            mode_str = f"Ensemble {len(fold_keys)}-Fold (HF API)"
        else:
            head_sds = [payload["regression_head"]]
            mode_str = "Single-Fold Head (HF API)"

        model = BGEApiEnsembleScorer(
            hf_token=token_clean,
            model_name=target_model_name,
            provider=hf_provider,
            num_folds=len(head_sds),
            hidden_size=hidden_size,
            dropout_rate=dropout_rate,
            score_min=score_min,
            score_max=score_max,
        )
        for head_module, sd in zip(model.heads, head_sds):
            head_module.load_state_dict(sd, strict=True)

        model.float()
        model.to(device)
        model.eval()

        info = {
            "backend": "hf_api",
            "mode": mode_str,
            "num_folds": len(head_sds),
            "model_name": target_model_name,
            "checkpoint_name": ckpt.name,
            "checkpoint_size": format_file_size(ckpt.stat().st_size),
            "backbone_source": f"HuggingFace Inference API ({hf_provider})",
            "device": str(device),
        }
        return model, None, device, info

    # =========================================================================
    # MODE LOKAL (TANPA API): Backbone lokal + Head lokal
    # =========================================================================
    from transformers import AutoConfig, AutoTokenizer

    # Kasus 1: Bundle 5-Fold Heads (.pt)
    if isinstance(payload, dict) and "folds" in payload:
        target_model_name = str(payload.get("model_name", model_name))
        hidden_size = int(payload.get("hidden_size", HIDDEN_SIZE))
        dropout_rate = float(payload.get("dropout_rate", DROPOUT_RATE))
        score_min = float(payload.get("score_min", SCORE_MIN))
        score_max = float(payload.get("score_max", SCORE_MAX))
        fold_dict = payload["folds"]
        fold_keys = sorted(fold_dict.keys())

        tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        backbone, backbone_source = _load_backbone_from_hub_or_local_bin(
            target_model_name, ckpt.parent, device
        )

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

        model.float()
        model.to(device)
        model.eval()

        info = {
            "backend": "local",
            "mode": f"Ensemble {len(fold_keys)}-Fold (Lokal)",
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
        backbone, backbone_source = _load_backbone_from_hub_or_local_bin(
            target_model_name, ckpt.parent, device
        )

        model = BGEEnsembleScorer(
            backbone=backbone,
            num_folds=1,
            hidden_size=int(payload.get("hidden_size", HIDDEN_SIZE)),
            dropout_rate=float(payload.get("dropout_rate", DROPOUT_RATE)),
            score_min=float(payload.get("score_min", SCORE_MIN)),
            score_max=float(payload.get("score_max", SCORE_MAX)),
        )
        model.heads[0].load_state_dict(payload["regression_head"], strict=True)
        model.float()
        model.to(device)
        model.eval()

        info = {
            "backend": "local",
            "mode": "Single-Fold Head (Lokal)",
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

    model.float()
    model.to(device)
    model.eval()

    info = {
        "backend": "local",
        "mode": "Single-Fold Full (.bin Lokal)",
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
    batch_size: int = 4,
    max_len: int = MAX_LEN,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """
    Memprediksi skor untuk daftar jawaban esai (misal 10 soal atau batch massal).
    Otomatis berjalan via HuggingFace API (BGEApiEnsembleScorer) atau lokal (BGEEnsembleScorer).
    Jawaban kosong diberi skor 0 dan status 'Belum Dijawab'.
    """
    cleaned_answers = [clean_text(ans) for ans in answers]
    non_empty_indices = [i for i, txt in enumerate(cleaned_answers) if txt]

    raw_scores: dict[int, float] = {}
    total_non_empty = len(non_empty_indices)

    if total_non_empty > 0:
        model.eval()
        processed = 0

        if isinstance(model, BGEApiEnsembleScorer):
            # Mode Cloud / HuggingFace Inference API
            api_batch_size = max(batch_size, 10)
            for start in range(0, total_non_empty, api_batch_size):
                batch_idx = non_empty_indices[start : start + api_batch_size]
                batch_texts = [cleaned_answers[i] for i in batch_idx]
                preds_np = model.predict_texts(batch_texts, device=device)

                if np.ndim(preds_np) == 0:
                    preds_np = np.array([float(preds_np)])

                for idx, val in zip(batch_idx, preds_np):
                    raw_scores[idx] = float(np.clip(val, SCORE_MIN, SCORE_MAX))

                processed += len(batch_idx)
                if progress_callback is not None:
                    progress_callback(processed, total_non_empty)
        else:
            # Mode Lokal (Backbone lokal + 5 Head lokal)
            with torch.no_grad():
                for start in range(0, total_non_empty, batch_size):
                    batch_idx = non_empty_indices[start : start + batch_size]
                    batch_texts = [cleaned_answers[i] for i in batch_idx]

                    encoding = tokenizer(
                        batch_texts,
                        add_special_tokens=True,
                        max_length=max_len,
                        padding="max_length",
                        truncation=True,
                        return_attention_mask=True,
                        return_tensors="pt",
                    )

                    input_ids = encoding["input_ids"].to(device)
                    attention_mask = encoding["attention_mask"].to(device)

                    preds = model(input_ids=input_ids, attention_mask=attention_mask)
                    preds_np = preds.squeeze(-1).detach().cpu().numpy()

                    if preds_np.ndim == 0:
                        preds_np = np.array([float(preds_np)])

                    for idx, val in zip(batch_idx, preds_np):
                        raw_scores[idx] = float(np.clip(val, SCORE_MIN, SCORE_MAX))

                    processed += len(batch_idx)
                    if progress_callback is not None:
                        progress_callback(processed, total_non_empty)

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
                "kategori": score_category(rounded_val, is_empty=is_empty),
            }
        )

    return results
