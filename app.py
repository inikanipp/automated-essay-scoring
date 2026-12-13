"""
Aplikasi Streamlit Penilaian Esai Otomatis Bahasa Indonesia (10 Soal Statis)
Mendukung 2 Mode:
  - Tab 1: Input Manual (1 Siswa, 10 Soal)
  - Tab 2: Upload Excel / CSV (Format Long: 1 baris = 1 soal + perbandingan one-by-one Skor Guru)
Model: BGE-M3 Frozen Backbone + Ensemble 5-Fold CustomBGERegressionHead (Skenario 2)
"""

from __future__ import annotations

import html
import io
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    MAX_LEN,
    MODEL_NAME,
    SCORE_MAX,
    SCORE_MIN,
    compute_evaluation_metrics,
    format_file_size,
    load_bge_scorer,
    predict_essays,
    resolve_checkpoint_path,
)

# ---------------------------------------------------------------------------
# Konfigurasi Halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Penilaian Esai Otomatis Bahasa Indonesia",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 10 Soal Baku (Statis) sesuai dataset data_cleaned_unpivoted.xlsx
ESSAY_QUESTIONS: list[dict[str, str]] = [
    {
        "topik": "Poster & Slogan",
        "soal": (
            "Apa yang dimaksud dengan poster? Jelaskan pengertian poster, lalu sebutkan "
            "di mana saja poster biasanya dipasang dan apa tujuannya."
        ),
    },
    {
        "topik": "Poster & Slogan",
        "soal": (
            "Poster biasanya berisi gambar dan tulisan. Jelaskan mengapa gambar dan tulisan "
            "pada poster harus dibuat menarik, dan ceritakan apa yang akan terjadi jika "
            "poster tampak membosankan."
        ),
    },
    {
        "topik": "Poster & Slogan",
        "soal": (
            "Apa yang dimaksud dengan slogan pada poster? Jelaskan fungsi slogan, lalu "
            "berikan satu contoh slogan beserta alasan mengapa slogan tersebut menarik."
        ),
    },
    {
        "topik": "Poster & Slogan",
        "soal": (
            "Mengapa kalimat pada poster dibuat singkat dan mudah dipahami? Jelaskan "
            "alasanmu dan berikan contoh kalimat poster yang singkat tetapi jelas."
        ),
    },
    {
        "topik": "Poster & Slogan",
        "soal": (
            "Jika kamu diminta membuat poster tentang menjaga kebersihan sekolah, informasi "
            "apa saja yang akan kamu tulis di dalamnya? Jelaskan alasan kamu memilih "
            "informasi tersebut."
        ),
    },
    {
        "topik": "Teks Berita",
        "soal": (
            "Apa yang dimaksud dengan berita? Jelaskan pengertian berita, lalu berikan "
            "contoh peristiwa di sekitarmu yang bisa dijadikan berita."
        ),
    },
    {
        "topik": "Teks Berita",
        "soal": (
            "Sebuah berita harus menjawab pertanyaan apa, siapa, di mana, kapan, mengapa, "
            "dan bagaimana. Jelaskan mengapa keenam pertanyaan itu penting untuk dijawab "
            "dalam sebuah berita."
        ),
    },
    {
        "topik": "Teks Berita",
        "soal": (
            "Apa yang dimaksud dengan judul berita? Jelaskan fungsi judul berita dan "
            "bagaimana judul yang baik itu seharusnya dibuat."
        ),
    },
    {
        "topik": "Teks Berita",
        "soal": (
            "Berita harus berisi fakta, bukan karangan. Jelaskan apa akibatnya jika "
            "seseorang menyebarkan berita yang tidak benar, dan ceritakan apa yang "
            "sebaiknya kamu lakukan sebelum membagikan sebuah berita."
        ),
    },
    {
        "topik": "Teks Berita",
        "soal": (
            "Ceritakan sebuah kejadian di sekolahmu (misalnya lomba atau kerja bakti) "
            "dalam bentuk berita singkat menggunakan bahasa Indonesia yang baik dan benar. "
            "Tuliskan siapa yang terlibat, apa yang terjadi, kapan, dan di mana kejadian "
            "itu berlangsung."
        ),
    },
]

# Contoh 10 jawaban siswa & skor guru contoh (untuk tombol Demo & Template Excel/CSV)
DEMO_ANSWERS: list[str] = [
    (
        "Poster adalah media publikasi yang berisi gambar dan tulisan. Poster digunakan "
        "untuk menyampaikan informasi, ajakan, atau imbauan kepada masyarakat. Poster "
        "biasanya dipasang di sekolah, jalan raya, pusat perbelanjaan, dan tempat umum "
        "lainnya. Tujuan poster adalah memberikan informasi, menambah pengetahuan, dan "
        "mengajak orang melakukan sesuatu."
    ),
    (
        "Gambar dan tulisan pada poster harus dibuat menarik agar orang tertarik membacanya. "
        "Warna dan gambar yang bagus dapat menarik perhatian pembaca. Tulisan juga harus "
        "jelas agar mudah dipahami. Jika poster membosankan, orang mungkin tidak tertarik "
        "untuk membacanya sehingga pesan dan informasi dalam poster tidak tersampaikan dengan baik."
    ),
    (
        "Slogan pada poster adalah kalimat singkat, menarik, dan mudah diingat yang berisi "
        "ajakan, motivasi, atau pesan tertentu. Fungsi slogan adalah menarik perhatian "
        "pembaca dan membuat pesan pada poster lebih mudah dipahami serta diingat. Contoh "
        "slogan tentang kebersihan adalah 'Sekolah Bersih, Belajar Nyaman!' karena singkat, "
        "jelas, dan mengajak siswa menjaga kebersihan sekolah."
    ),
    (
        "Kalimat pada poster dibuat singkat agar mudah dibaca dan dipahami dengan cepat "
        "oleh pembaca. Kalimat yang jelas juga membuat pesan cepat tersampaikan dan mudah "
        "diingat. Contoh kalimat poster yang singkat tetapi jelas adalah 'Ayo, Rajin Membaca!' "
        "yang mengajak masyarakat meningkatkan budaya literasi."
    ),
    (
        "Saya akan menulis ajakan membuang sampah pada tempatnya, menjaga kebersihan kelas, "
        "dan melaksanakan jadwal piket, disertai slogan 'Sekolah Bersih, Belajar Nyaman!'. "
        "Informasi tersebut dipilih karena mudah dipahami dan langsung mengajak seluruh warga "
        "sekolah menjaga lingkungan agar tetap bersih, sehat, dan nyaman."
    ),
    (
        "Berita adalah informasi tentang suatu peristiwa atau kejadian faktual yang "
        "disampaikan kepada masyarakat melalui media cetak, elektronik, atau internet. "
        "Contoh peristiwa di sekitar saya yang bisa dijadikan berita adalah kegiatan kerja "
        "bakti membersihkan lingkungan sekolah karena memberi informasi yang bermanfaat."
    ),
    (
        "Keenam pertanyaan 5W+1H (apa, siapa, di mana, kapan, mengapa, dan bagaimana) sangat "
        "penting karena membantu pembaca memahami suatu peristiwa secara utuh. Apa menjelaskan "
        "peristiwa, siapa menjelaskan pihak yang terlibat, di mana dan kapan menunjukkan "
        "tempat serta waktu kejadian, mengapa menjelaskan penyebab, dan bagaimana menjelaskan "
        "kronologi kejadian sehingga berita menjadi lengkap dan jelas."
    ),
    (
        "Judul berita adalah kalimat singkat yang menggambarkan isi atau inti peristiwa "
        "utama dalam sebuah berita. Fungsinya untuk menarik perhatian pembaca dan memberi "
        "gambaran awal tentang informasi yang disampaikan. Judul berita yang baik harus "
        "singkat, jelas, menarik, sesuai isi berita, dan tidak menyesatkan pembaca."
    ),
    (
        "Jika seseorang menyebarkan berita tidak benar atau hoaks, hal itu dapat menimbulkan "
        "kesalahpahaman, kepanikan di masyarakat, dan merugikan nama baik orang lain. "
        "Sebelum membagikan berita, saya sebaiknya membaca isinya dengan teliti, memeriksa "
        "sumbernya, dan membandingkannya dengan media terpercaya agar tidak menyebarkan "
        "informasi palsu."
    ),
    (
        "Siswa SMAN 1 Porong mengadakan kegiatan kerja bakti membersihkan lingkungan sekolah "
        "pada Jumat pagi. Kegiatan ini melibatkan seluruh siswa, guru, dan petugas kebersihan "
        "untuk menjaga kebersihan dan kenyamanan sekolah. Para peserta membersihkan ruang "
        "kelas, menyapu halaman, mengumpulkan sampah, dan merawat tanaman dengan penuh semangat."
    ),
]

DEMO_TEACHER_SCORES: list[int] = [9, 9, 10, 8, 9, 9, 10, 9, 10, 9]

# ---------------------------------------------------------------------------
# Styling Editorial Akademik (Warm Paper + Forest Green + Terracotta + Slate)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 4rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }

        /* Header Masthead */
        .masthead {
            background-color: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-top: 4px solid #1B5E4A;
            border-radius: 8px;
            padding: 1.5rem 1.75rem 1.35rem 1.75rem;
            margin-bottom: 1.35rem;
        }
        .masthead-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #1B5E4A;
            margin-bottom: 0.35rem;
        }
        .masthead-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #1C1917;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
        }
        .masthead-desc {
            font-size: 0.94rem;
            color: #57534E;
            margin: 0 0 0.9rem 0;
            line-height: 1.5;
        }
        .masthead-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem 1.25rem;
            padding-top: 0.75rem;
            border-top: 1px solid #ECE9E2;
            font-size: 0.82rem;
            color: #44403C;
        }
        .meta-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 2px;
            margin-right: 0.4rem;
            vertical-align: middle;
        }
        .dot-poster { background-color: #C2591A; }
        .dot-berita { background-color: #1B5E4A; }
        .dot-skala  { background-color: #3B5B7C; }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.94rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        /* Judul Bagian */
        .section-heading {
            display: flex;
            align-items: baseline;
            gap: 0.65rem;
            margin: 0.25rem 0 0.85rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #E2DFD7;
        }
        .section-index {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: #1B5E4A;
            background-color: #E7F1ED;
            padding: 0.15rem 0.48rem;
            border-radius: 4px;
        }
        .section-label {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1C1917;
        }

        /* Kartu Soal */
        .q-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }
        .q-num {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: #44403C;
        }
        .q-topic {
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.16rem 0.58rem;
            border-radius: 4px;
        }
        .q-topic-poster {
            color: #9A3F10;
            background-color: #FCEEE6;
            border: 1px solid #F3D1BD;
        }
        .q-topic-berita {
            color: #154C3B;
            background-color: #E6F2EE;
            border: 1px solid #C2DDD4;
        }
        .q-body {
            font-size: 0.96rem;
            line-height: 1.55;
            color: #1C1917;
            margin-bottom: 0.55rem;
        }

        /* Kartu & Form Container */
        div[data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 8px;
            padding: 1.35rem 1.5rem 1.5rem 1.5rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FCFBF9;
            border-color: #E6E3DC !important;
            border-radius: 6px;
        }

        /* Tombol Primary (Form Submit & Batch Action) */
        div[data-testid="stFormSubmitButton"] > button,
        button[kind="primary"] {
            background-color: #1B5E4A !important;
            color: #FFFFFF !important;
            border: 1px solid #164C3C !important;
            font-weight: 600 !important;
            border-radius: 6px !important;
        }
        div[data-testid="stFormSubmitButton"] > button:hover,
        button[kind="primary"]:hover {
            background-color: #144939 !important;
            border-color: #144939 !important;
        }

        /* Strip Identitas Hasil */
        .result-identity {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem 1.5rem;
            background-color: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-left: 4px solid #1B5E4A;
            border-radius: 6px;
            padding: 0.85rem 1.15rem;
            margin-bottom: 1rem;
            font-size: 0.88rem;
            color: #292524;
        }
        .result-identity span strong {
            color: #57534E;
            font-weight: 600;
            margin-right: 0.25rem;
        }

        /* Kartu Metrik Hasil */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 6px;
            padding: 0.9rem 1.05rem;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(1) div[data-testid="stMetric"] {
            border-left: 4px solid #1B5E4A;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] {
            border-left: 4px solid #3B5B7C;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] {
            border-left: 4px solid #C2591A;
        }
        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] {
            border-left: 4px solid #6B7280;
        }

        /* Badge Selisih Error One-by-One */
        .diff-tag {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.12rem 0.5rem;
            border-radius: 4px;
            margin-left: 0.35rem;
        }
        .diff-exact { color: #154C3B; background: #E6F2EE; border: 1px solid #C2DDD4; }
        .diff-close { color: #1E496E; background: #E8F1F8; border: 1px solid #C5DBEC; }
        .diff-far   { color: #9A3F10; background: #FCEEE6; border: 1px solid #F3D1BD; }

        /* Sidebar Info Box */
        .sidebar-spec {
            background-color: #FFFFFF;
            border: 1px solid #E2DFD7;
            border-radius: 6px;
            padding: 0.85rem 0.95rem;
            font-size: 0.84rem;
            line-height: 1.7;
            color: #292524;
            margin-bottom: 0.75rem;
        }
        .sidebar-spec strong {
            color: #57534E;
            font-weight: 600;
        }
        .sidebar-ckpt {
            background-color: #E7F1ED;
            border: 1px solid #C2DDD4;
            color: #154C3B;
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
            font-size: 0.82rem;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Fungsi Utilitas Template & Pembacaan Excel / CSV (Format Long)
# ---------------------------------------------------------------------------
def _norm_col(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _build_template_df() -> pd.DataFrame:
    """Membuat DataFrame template Format Long (1 baris = 1 soal + Skor_Guru opsional)."""
    rows = []
    for idx, (ans, teacher_score) in enumerate(zip(DEMO_ANSWERS, DEMO_TEACHER_SCORES), start=1):
        rows.append(
            {
                "Nama_Siswa": "Ahmad Pratama",
                "Nama_Sekolah": "SMAN 1 Porong",
                "Kelas": "XI IPA 1",
                "No_Soal": idx,
                "Jawaban": ans,
                "Skor_Guru": teacher_score,
            }
        )
    return pd.DataFrame(rows)


def build_long_excel_template_bytes() -> bytes:
    """Template Excel (.xlsx) Format Long siap diedit/diunggah."""
    df_tpl = _build_template_df()
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_tpl.to_excel(writer, sheet_name="Data_Esai", index=False)
        ws = writer.sheets["Data_Esai"]
        col_widths = {"A": 18, "B": 18, "C": 12, "D": 10, "E": 60, "F": 12}
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width
    return buf.getvalue()


def build_long_csv_template_bytes() -> bytes:
    """Template CSV (.csv) Format Long siap diedit/diunggah."""
    return _build_template_df().to_csv(index=False).encode("utf-8-sig")


def read_uploaded_table(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Membaca file Excel (.xlsx/.xls) atau CSV (deteksi otomatis encoding & delimiter)."""
    ext = Path(file_name).suffix.lower()
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(io.BytesIO(file_bytes), dtype=object)

    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"File tidak dapat dibaca: {last_err}")


def normalize_long_table(df_raw: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """
    Memvalidasi dan menormalisasi Excel/CSV Format Long menjadi kolom standar:
      Nama_Siswa, Nama_Sekolah, Kelas, No_Soal, Jawaban, Skor_Guru (NaN jika tidak ada).
    Mendukung alias kolom dataset skripsi (Email Address, Nama Sekolah, No_Soal, Jawaban, Skor_Total/rater).
    """
    if df_raw is None or df_raw.empty:
        return None, "File kosong atau tidak memiliki baris data."

    df = df_raw.dropna(how="all").copy()
    if df.empty:
        return None, "Semua baris pada file kosong."

    col_lookup: dict[str, str] = {}
    for orig_col in df.columns:
        key = _norm_col(orig_col)
        if key not in col_lookup:
            col_lookup[key] = orig_col

    def pick_col(aliases: list[str]) -> str | None:
        for alias in aliases:
            if alias in col_lookup:
                return col_lookup[alias]
        return None

    ans_col = pick_col(
        ["jawaban", "response_text", "jawaban_siswa", "teks_jawaban", "esai", "answer", "text"]
    )
    if ans_col is None:
        return (
            None,
            "Kolom jawaban (`Jawaban` / `response_text`) tidak ditemukan pada file. "
            "Gunakan tombol **Unduh Template Excel (.xlsx)** agar format kolom sesuai.",
        )

    name_col = pick_col(["nama_siswa", "nama", "siswa", "student_name", "email_address", "email"])
    school_col = pick_col(["nama_sekolah", "sekolah", "school", "asal_sekolah"])
    class_col = pick_col(["kelas", "class", "rombel"])
    qnum_col = pick_col(["no_soal", "nomor_soal", "soal_no", "response_number", "soal_ke", "no"])
    label_col = pick_col(
        [
            "skor_guru",
            "score_label",
            "label",
            "skor_total",
            "rater",
            "skor_aktual",
            "skor_asli",
            "nilai_guru",
            "ground_truth",
            "actual_score",
            "skor",
        ]
    )

    out_rows: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        def _str_val(col: str | None, default: str) -> str:
            if col is None:
                return default
            raw = row.get(col)
            if pd.isna(raw) or str(raw).strip() == "":
                return default
            return str(raw).strip()

        raw_q = row.get(qnum_col) if qnum_col is not None else None
        q_num = idx
        if raw_q is not None and not pd.isna(raw_q):
            m = re.search(r"\d+", str(raw_q))
            if m:
                q_num = int(m.group(0))

        teacher_score: float | None = None
        if label_col is not None:
            raw_lbl = row.get(label_col)
            if raw_lbl is not None and not pd.isna(raw_lbl):
                lbl_str = str(raw_lbl).strip().replace(",", ".")
                if lbl_str != "":
                    try:
                        teacher_score = float(lbl_str)
                    except ValueError:
                        teacher_score = None

        raw_ans = row.get(ans_col)
        ans_text = "" if pd.isna(raw_ans) else str(raw_ans).strip()

        out_rows.append(
            {
                "Nama_Siswa": _str_val(name_col, "Siswa 1"),
                "Nama_Sekolah": _str_val(school_col, "-"),
                "Kelas": _str_val(class_col, "-"),
                "No_Soal": q_num,
                "Jawaban": ans_text,
                "Skor_Guru": teacher_score,
            }
        )

    return pd.DataFrame(out_rows), None


def build_batch_excel_bytes(
    df_one_by_one: pd.DataFrame,
    df_rekap_siswa: pd.DataFrame,
    metrics: dict[str, float] | None = None,
) -> bytes:
    """Mengekspor hasil penilaian batch ke Excel (.xlsx) dengan multi-sheet rapi."""
    buf = io.BytesIO()
    sheets: list[tuple[str, pd.DataFrame]] = [
        ("Perbandingan_One_by_One", df_one_by_one),
        ("Rekap_Per_Siswa", df_rekap_siswa),
    ]
    if metrics is not None:
        df_metrics = pd.DataFrame(
            [
                {"Metrik": "QWK (Quadratic Weighted Kappa)", "Nilai": round(metrics["qwk"], 4)},
                {"Metrik": "Gwet's AC2", "Nilai": round(metrics["ac2"], 4)},
                {"Metrik": "RMSE", "Nilai": round(metrics["rmse"], 4)},
                {"Metrik": "MAE", "Nilai": round(metrics["mae"], 4)},
                {"Metrik": "Exact Match (%)", "Nilai": round(metrics["exact_match"], 2)},
                {"Metrik": "Selisih <= 1 Poin (%)", "Nilai": round(metrics["within_1"], 2)},
            ]
        )
        sheets.append(("Metrik_Evaluasi", df_metrics))

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df_sheet in sheets:
            df_sheet.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            for col_idx, col_name in enumerate(df_sheet.columns, start=1):
                max_len = max(
                    len(str(col_name)),
                    *(len(str(v)) for v in df_sheet[col_name].head(100)),
                )
                ws.column_dimensions[ws.cell(1, col_idx).column_letter].width = min(
                    max(max_len + 3, 10), 48
                )

    return buf.getvalue()


def _topic_for_question(no_soal: int) -> str:
    if 1 <= no_soal <= len(ESSAY_QUESTIONS):
        return ESSAY_QUESTIONS[no_soal - 1]["topik"]
    return "-"


def _question_text_for(no_soal: int) -> str:
    if 1 <= no_soal <= len(ESSAY_QUESTIONS):
        return ESSAY_QUESTIONS[no_soal - 1]["soal"]
    return f"Soal {no_soal}"


def _format_signed_diff(diff: int) -> str:
    if diff > 0:
        return f"+{diff}"
    return str(diff)


# ---------------------------------------------------------------------------
# Deteksi Lingkungan & Cache Model (Langsung di Lokal maupun Streamlit Cloud)
# ---------------------------------------------------------------------------
IS_CLOUD = Path("/mount/src").exists()
os.environ.setdefault("AES_TORCH_THREADS", "2")


@st.cache_resource(show_spinner="Memuat model Ensemble 5-Fold BGE-M3 (pemuatan pertama ±30–60 detik)...")
def get_cached_model(ckpt_path_str: str):
    return load_bge_scorer(ckpt_path_str, model_name=MODEL_NAME)


# ---------------------------------------------------------------------------
# Inisialisasi Session State
# ---------------------------------------------------------------------------
def init_state() -> None:
    if "student_name" not in st.session_state:
        st.session_state["student_name"] = ""
    if "student_school" not in st.session_state:
        st.session_state["student_school"] = ""
    if "student_class" not in st.session_state:
        st.session_state["student_class"] = ""

    for i in range(len(ESSAY_QUESTIONS)):
        a_key = f"a_{i}"
        if a_key not in st.session_state:
            st.session_state[a_key] = ""

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "batch_result" not in st.session_state:
        st.session_state["batch_result"] = None
    if "batch_file_sig" not in st.session_state:
        st.session_state["batch_file_sig"] = None


def fill_demo_data() -> None:
    st.session_state["student_name"] = "Ahmad Pratama"
    st.session_state["student_school"] = "SMAN 1 Porong"
    st.session_state["student_class"] = "XI IPA 1"
    for i in range(len(ESSAY_QUESTIONS)):
        st.session_state[f"a_{i}"] = DEMO_ANSWERS[i]
    st.session_state["last_result"] = None


def reset_all_inputs() -> None:
    st.session_state["student_name"] = ""
    st.session_state["student_school"] = ""
    st.session_state["student_class"] = ""
    for i in range(len(ESSAY_QUESTIONS)):
        st.session_state[f"a_{i}"] = ""
    st.session_state["last_result"] = None


init_state()

# ---------------------------------------------------------------------------
# Sidebar: Informasi Model & Aksi Cepat
# ---------------------------------------------------------------------------
base_dir = Path(__file__).resolve().parent

checkpoint_error = None
checkpoint_path = None
try:
    checkpoint_path = resolve_checkpoint_path(base_dir)
except FileNotFoundError as exc:
    checkpoint_error = str(exc)

with st.sidebar:
    st.subheader("Spesifikasi Model")
    mode_label = (
        "Ensemble 5-Fold (Fold 1–5)"
        if checkpoint_path is not None and checkpoint_path.suffix in {".pt", ".pth"}
        else "Single-Fold (.bin)"
    )
    env_label = "Streamlit Cloud (Langsung)" if IS_CLOUD else "Lokal (Langsung)"
    st.markdown(
        f"""
        <div class="sidebar-spec">
            <strong>Backbone:</strong> <code>{html.escape(MODEL_NAME)}</code> (Frozen)<br>
            <strong>Head:</strong> <code>CustomBGERegressionHead</code><br>
            <strong>Mode:</strong> {html.escape(mode_label)}<br>
            <strong>Lingkungan:</strong> {html.escape(env_label)}<br>
            <strong>Paket Soal:</strong> 10 Soal Baku<br>
            <strong>Rentang Skor:</strong> {int(SCORE_MIN)}–{int(SCORE_MAX)} / soal<br>
            <strong>Max Token:</strong> {MAX_LEN}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if checkpoint_path is not None:
        size_label = format_file_size(checkpoint_path.stat().st_size)
        st.markdown(
            f"""
            <div class="sidebar-ckpt">
                <strong>Checkpoint aktif</strong><br>
                <code>{html.escape(checkpoint_path.name)}</code> ({size_label})
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.error(checkpoint_error)

    st.divider()
    st.subheader("Pengujian Cepat (Input Manual)")
    st.button(
        "Isi Contoh 10 Jawaban",
        on_click=fill_demo_data,
        width="stretch",
    )
    st.button(
        "Bersihkan Formulir",
        on_click=reset_all_inputs,
        width="stretch",
    )

    st.divider()
    st.caption(
        "Model Skenario 2 (BGE-M3) menghitung skor secara otomatis berdasarkan teks jawaban "
        "siswa, baik melalui input manual maupun unggah Excel/CSV untuk perbandingan dengan skor guru."
    )

# ---------------------------------------------------------------------------
# Header Utama (Editorial Masthead)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
        <div class="masthead-eyebrow">Sistem Evaluasi Esai • Ensemble 5-Fold BGE-M3</div>
        <h1 class="masthead-title">Penilaian Esai Otomatis Bahasa Indonesia</h1>
        <p class="masthead-desc">
            Instrumen penilaian jawaban esai siswa berbasis representasi BGE-M3 (Frozen Backbone)
            dengan Ensemble 5-Fold Custom Regression Head pada skala rubrik 2 hingga 10 per butir soal.
        </p>
        <div class="masthead-meta">
            <span><span class="meta-dot dot-poster"></span>Soal 1–5: Poster &amp; Slogan</span>
            <span><span class="meta-dot dot-berita"></span>Soal 6–10: Teks Berita</span>
            <span><span class="meta-dot dot-skala"></span>Total Skor Maksimal: 100</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if checkpoint_error is not None:
    st.error(checkpoint_error)
    st.stop()

# ---------------------------------------------------------------------------
# 2 Tab Utama: Input Manual vs Upload Excel / CSV
# ---------------------------------------------------------------------------
tab_manual, tab_batch = st.tabs(["Input Manual", "Upload Excel / CSV"])

# ===========================================================================
# TAB 1: INPUT MANUAL (1 SISWA, 10 SOAL)
# ===========================================================================
with tab_manual:
    with st.form("essay_scoring_form"):
        st.markdown(
            """
            <div class="section-heading">
                <span class="section-index">01</span>
                <span class="section-label">Identitas Siswa</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_id1, col_id2, col_id3 = st.columns([2, 2, 1])
        with col_id1:
            student_name = st.text_input(
                "Nama Siswa",
                key="student_name",
                placeholder="Contoh: Ahmad Pratama",
            )
        with col_id2:
            student_school = st.text_input(
                "Nama Sekolah",
                key="student_school",
                placeholder="Contoh: SMAN 1 Porong",
            )
        with col_id3:
            student_class = st.text_input(
                "Kelas",
                key="student_class",
                placeholder="Contoh: XI IPA 1",
            )

        st.markdown(
            """
            <div class="section-heading" style="margin-top: 1.25rem;">
                <span class="section-index">02</span>
                <span class="section-label">Lembar Jawaban Esai (10 Soal)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Bacalah setiap pertanyaan di bawah ini, lalu tuliskan jawaban siswa pada kolom yang tersedia."
        )

        answers_input: list[str] = []

        for i, item in enumerate(ESSAY_QUESTIONS):
            is_poster = item["topik"] == "Poster & Slogan"
            topic_cls = "q-topic-poster" if is_poster else "q-topic-berita"

            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="q-header">
                        <span class="q-num">Soal {i + 1:02d}</span>
                        <span class="q-topic {topic_cls}">{html.escape(item["topik"])}</span>
                    </div>
                    <div class="q-body">{html.escape(item["soal"])}</div>
                    """,
                    unsafe_allow_html=True,
                )
                a_text = st.text_area(
                    f"Jawaban Soal {i + 1}",
                    key=f"a_{i}",
                    height=110,
                    label_visibility="collapsed",
                    placeholder=f"Tuliskan jawaban siswa untuk Soal {i + 1}...",
                )
                answers_input.append(a_text)

        submitted = st.form_submit_button(
            "Hitung Skor 10 Soal Esai",
            type="primary",
            width="stretch",
        )

    if submitted:
        answered_count = sum(1 for ans in answers_input if ans.strip())
        if answered_count == 0:
            st.warning("Mohon isi minimal 1 jawaban siswa sebelum melakukan penilaian.")
        else:
            t0 = time.perf_counter()
            try:
                model, tokenizer, device, model_info = get_cached_model(str(checkpoint_path))
                with st.spinner(
                    f"Menilai {answered_count} jawaban esai menggunakan {model_info['mode']}..."
                ):
                    predictions = predict_essays(
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        answers=answers_input,
                        batch_size=4,
                        max_len=MAX_LEN,
                    )
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat penilaian: {exc}")
                predictions = None

            if predictions is not None:
                elapsed = time.perf_counter() - t0

                for idx, pred in enumerate(predictions):
                    pred["topik"] = ESSAY_QUESTIONS[idx]["topik"]
                    pred["soal"] = ESSAY_QUESTIONS[idx]["soal"]

                st.session_state["last_result"] = {
                    "student_name": student_name.strip() or "-",
                    "student_school": student_school.strip() or "-",
                    "student_class": student_class.strip() or "-",
                    "device": model_info["backbone_source"],
                    "elapsed": elapsed,
                    "predictions": predictions,
                }

    if st.session_state["last_result"] is not None:
        res = st.session_state["last_result"]
        preds = res["predictions"]

        answered_preds = [p for p in preds if not p["is_empty"]]
        n_answered = len(answered_preds)
        total_words = sum(p["jumlah_kata"] for p in preds)

        total_rounded = sum(p["skor_bulat"] for p in preds)
        total_continuous = sum(p["skor_kontinu"] for p in preds)
        avg_all_10 = total_rounded / 10.0
        avg_continuous_10 = total_continuous / 10.0
        avg_answered = (
            sum(p["skor_bulat"] for p in answered_preds) / n_answered if n_answered > 0 else 0.0
        )

        max_score = max((p["skor_bulat"] for p in answered_preds), default=0)
        min_score = min((p["skor_bulat"] for p in answered_preds), default=0)

        st.markdown(
            """
            <div class="section-heading" style="margin-top: 1.75rem;">
                <span class="section-index">03</span>
                <span class="section-label">Hasil Penilaian Otomatis</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="result-identity">
                <span><strong>Siswa:</strong> {html.escape(res["student_name"])}</span>
                <span><strong>Sekolah:</strong> {html.escape(res["student_school"])}</span>
                <span><strong>Kelas:</strong> {html.escape(res["student_class"])}</span>
                <span><strong>Terjawab:</strong> {n_answered}/10 soal</span>
                <span><strong>Waktu Proses:</strong> {res["elapsed"]:.2f} detik ({html.escape(res["device"])})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            label="Total Skor (Skala 100)",
            value=f"{total_rounded} / 100",
            delta=f"Kontinu: {total_continuous:.2f}",
            delta_color="off",
        )
        m2.metric(
            label="Rata-rata (10 Soal)",
            value=f"{avg_all_10:.2f} / 10",
            delta=(
                f"Kontinu: {avg_continuous_10:.2f}"
                if n_answered == 10
                else f"Rata-rata terjawab: {avg_answered:.2f}"
            ),
            delta_color="off",
        )
        m3.metric(
            label="Soal Terjawab",
            value=f"{n_answered} / 10",
            delta=f"Total {total_words} kata",
            delta_color="off",
        )
        m4.metric(
            label="Tertinggi / Terendah",
            value=f"{max_score} / {min_score}",
            delta="Dari soal terjawab",
            delta_color="off",
        )

        df_result = pd.DataFrame(
            [
                {
                    "No": p["no"],
                    "Topik": p["topik"],
                    "Soal": (p["soal"][:70] + "...") if len(p["soal"]) > 70 else p["soal"],
                    "Ringkasan Jawaban": (
                        "(Belum dijawab)"
                        if p["is_empty"]
                        else (
                            (p["jawaban_bersih"][:85] + "...")
                            if len(p["jawaban_bersih"]) > 85
                            else p["jawaban_bersih"]
                        )
                    ),
                    "Kata": p["jumlah_kata"],
                    "Skor Kontinu": p["skor_kontinu"],
                    "Skor Bulat": p["skor_bulat"],
                }
                for p in preds
            ]
        )

        st.dataframe(
            df_result,
            width="stretch",
            hide_index=True,
            column_config={
                "No": st.column_config.NumberColumn("No", width="small"),
                "Kata": st.column_config.NumberColumn("Kata", width="small"),
                "Skor Kontinu": st.column_config.NumberColumn(
                    "Skor Kontinu", format="%.2f", width="small"
                ),
                "Skor Bulat": st.column_config.ProgressColumn(
                    "Skor Bulat (2–10)",
                    min_value=0,
                    max_value=10,
                    format="%d / 10",
                ),
            },
        )

        with st.expander("Lihat Detail Lengkap Per Soal"):
            for p in preds:
                st.markdown(
                    f"""
                    <div style="margin-bottom:0.25rem;">
                        <strong>Soal {p['no']:02d} ({html.escape(p['topik'])})</strong> —
                        Skor Bulat: <strong><code>{p['skor_bulat']}/10</code></strong>
                        (Kontinu: <code>{p['skor_kontinu']:.2f}</code> · {p['jumlah_kata']} kata)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"Pertanyaan: {p['soal']}")
                if p["is_empty"]:
                    st.info("Belum dijawab.")
                else:
                    st.write(p["jawaban_bersih"])
                if p["no"] < 10:
                    st.divider()

# ===========================================================================
# TAB 2: UPLOAD EXCEL / CSV (FORMAT LONG — PERBANDINGAN ONE-BY-ONE SKOR GURU)
# ===========================================================================
with tab_batch:
    st.markdown(
        """
        <div class="section-heading">
            <span class="section-index">01</span>
            <span class="section-label">Unduh Template &amp; Unggah File Excel / CSV</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_tpl1, col_tpl2, col_tpl_info = st.columns([1.2, 1.1, 2.2])
    with col_tpl1:
        st.download_button(
            label="Unduh Template Excel (.xlsx)",
            data=build_long_excel_template_bytes(),
            file_name="template_penilaian_esai_skor_guru.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with col_tpl2:
        st.download_button(
            label="Unduh Template CSV (.csv)",
            data=build_long_csv_template_bytes(),
            file_name="template_penilaian_esai_skor_guru.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_tpl_info:
        st.caption(
            "Template berformat Long (1 baris = 1 soal) dilengkapi kolom opsional Skor_Guru "
            "untuk membandingkan prediksi model vs label guru secara one-by-one."
        )

    uploaded_file = st.file_uploader(
        "Unggah file Excel (.xlsx) atau CSV (.csv)",
        type=["xlsx", "xls", "csv"],
        key="batch_uploader",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_sig = (uploaded_file.name, len(file_bytes))
        if st.session_state["batch_file_sig"] != file_sig:
            st.session_state["batch_file_sig"] = file_sig
            st.session_state["batch_result"] = None

        try:
            df_raw = read_uploaded_table(uploaded_file.name, file_bytes)
            df_norm, norm_err = normalize_long_table(df_raw)
        except Exception as exc:
            df_norm, norm_err = None, str(exc)

        if norm_err is not None:
            st.error(norm_err)
        elif df_norm is not None:
            n_rows = len(df_norm)
            n_students = int(df_norm["Nama_Siswa"].nunique())
            n_filled = int((df_norm["Jawaban"].astype(str).str.strip() != "").sum())
            n_labeled = int(df_norm["Skor_Guru"].notna().sum())

            label_status = (
                f"Tersedia ({n_labeled}/{n_rows} baris berlabel)"
                if n_labeled > 0
                else "Tidak diisi (mode prediksi saja)"
            )

            st.markdown(
                f"""
                <div class="result-identity">
                    <span><strong>File:</strong> {html.escape(uploaded_file.name)}</span>
                    <span><strong>Total Baris Esai:</strong> {n_rows} esai</span>
                    <span><strong>Jumlah Siswa:</strong> {n_students} orang</span>
                    <span><strong>Jawaban Terisi:</strong> {n_filled}/{n_rows}</span>
                    <span><strong>Skor Guru:</strong> {html.escape(label_status)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"Pratinjau Data ({min(n_rows, 10)} baris pertama)", expanded=True):
                st.dataframe(df_norm.head(10), width="stretch", hide_index=True)

            run_batch = st.button(
                f"Prediksi & Bandingkan ({n_rows} Esai)",
                type="primary",
                width="stretch",
                key="run_long_batch_btn",
            )

            if run_batch:
                if n_filled == 0:
                    st.warning("Semua baris pada kolom Jawaban masih kosong.")
                else:
                    t0 = time.perf_counter()
                    try:
                        model, tokenizer, device, model_info = get_cached_model(str(checkpoint_path))

                        answers_list = df_norm["Jawaban"].astype(str).tolist()
                        progress_bar = st.progress(0, text="Memulai penilaian massal...")

                        def _on_progress(done: int, total: int) -> None:
                            pct = int(done / total * 100) if total > 0 else 100
                            progress_bar.progress(
                                pct, text=f"Menilai jawaban esai: {done} / {total} ({pct}%)"
                            )

                        preds_all = predict_essays(
                            model=model,
                            tokenizer=tokenizer,
                            device=device,
                            answers=answers_list,
                            batch_size=8,
                            max_len=MAX_LEN,
                            progress_callback=_on_progress,
                        )
                        progress_bar.empty()
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat penilaian massal: {exc}")
                        preds_all = None

                    if preds_all is not None:
                        elapsed = time.perf_counter() - t0

                        has_labels = n_labeled > 0
                        one_by_one_rows: list[dict[str, Any]] = []
                        eval_actuals: list[float] = []
                        eval_preds_cont: list[float] = []
                        detail_records: list[dict[str, Any]] = []

                        for idx, ((_, row), pred) in enumerate(
                            zip(df_norm.iterrows(), preds_all), start=1
                        ):
                            no_soal = int(row["No_Soal"])
                            topik = _topic_for_question(no_soal)
                            soal_txt = _question_text_for(no_soal)
                            teacher_raw = row["Skor_Guru"]
                            has_row_label = teacher_raw is not None and not pd.isna(teacher_raw)

                            teacher_val = float(teacher_raw) if has_row_label else np.nan
                            teacher_int = int(round(teacher_val)) if has_row_label else None
                            diff_val = (
                                int(pred["skor_bulat"] - teacher_int)
                                if (has_row_label and not pred["is_empty"] and teacher_int is not None)
                                else None
                            )

                            if has_row_label and not pred["is_empty"]:
                                eval_actuals.append(teacher_val)
                                eval_preds_cont.append(float(pred["skor_kontinu"]))

                            item: dict[str, Any] = {
                                "No": idx,
                                "Nama_Siswa": row["Nama_Siswa"],
                                "Nama_Sekolah": row["Nama_Sekolah"],
                                "Kelas": row["Kelas"],
                                "No_Soal": no_soal,
                                "Topik": topik,
                                "Jawaban": pred["jawaban_bersih"],
                                "Kata": pred["jumlah_kata"],
                            }
                            if has_labels:
                                item["Skor_Guru"] = teacher_int if teacher_int is not None else np.nan
                            item["Prediksi_Kontinu"] = pred["skor_kontinu"]
                            item["Prediksi_Bulat"] = pred["skor_bulat"]
                            if has_labels:
                                item["Selisih"] = diff_val if diff_val is not None else np.nan

                            one_by_one_rows.append(item)
                            detail_records.append(
                                {
                                    "no": idx,
                                    "nama": row["Nama_Siswa"],
                                    "sekolah": row["Nama_Sekolah"],
                                    "kelas": row["Kelas"],
                                    "no_soal": no_soal,
                                    "topik": topik,
                                    "soal": soal_txt,
                                    "jawaban": pred["jawaban_bersih"],
                                    "is_empty": pred["is_empty"],
                                    "kata": pred["jumlah_kata"],
                                    "skor_guru": teacher_int,
                                    "pred_kontinu": pred["skor_kontinu"],
                                    "pred_bulat": pred["skor_bulat"],
                                    "selisih": diff_val,
                                }
                            )

                        df_one_by_one = pd.DataFrame(one_by_one_rows)

                        # Bangun Rekap Per Siswa
                        rekap_siswa_rows: list[dict[str, Any]] = []
                        grouped = df_one_by_one.groupby(
                            ["Nama_Siswa", "Nama_Sekolah", "Kelas"], sort=False
                        )
                        for s_idx, ((s_nama, s_sek, s_kls), grp) in enumerate(grouped, start=1):
                            tot_pred_bulat = int(grp["Prediksi_Bulat"].sum())
                            tot_pred_kont = round(float(grp["Prediksi_Kontinu"].sum()), 2)
                            avg_pred = round(float(grp["Prediksi_Bulat"].mean()), 2)
                            n_esai_s = len(grp)
                            rec_s: dict[str, Any] = {
                                "No": s_idx,
                                "Nama_Siswa": s_nama,
                                "Nama_Sekolah": s_sek,
                                "Kelas": s_kls,
                                "Jumlah_Esai": n_esai_s,
                            }
                            if has_labels and grp["Skor_Guru"].notna().any():
                                tot_guru = int(grp["Skor_Guru"].dropna().sum())
                                rec_s["Total_Skor_Guru"] = tot_guru
                                rec_s["Total_Prediksi_Bulat"] = tot_pred_bulat
                                rec_s["Total_Prediksi_Kontinu"] = tot_pred_kont
                                rec_s["Selisih_Total"] = tot_pred_bulat - tot_guru
                            else:
                                rec_s["Total_Prediksi_Bulat"] = tot_pred_bulat
                                rec_s["Total_Prediksi_Kontinu"] = tot_pred_kont
                            rec_s["Rata_Rata_Model"] = avg_pred
                            rekap_siswa_rows.append(rec_s)

                        df_rekap_siswa = pd.DataFrame(rekap_siswa_rows)

                        eval_metrics = (
                            compute_evaluation_metrics(eval_actuals, eval_preds_cont)
                            if len(eval_actuals) > 0
                            else None
                        )

                        st.session_state["batch_result"] = {
                            "filename": uploaded_file.name,
                            "device": model_info["backbone_source"],
                            "elapsed": elapsed,
                            "n_rows": n_rows,
                            "n_students": n_students,
                            "n_filled": n_filled,
                            "n_evaluated": len(eval_actuals),
                            "has_labels": has_labels and len(eval_actuals) > 0,
                            "metrics": eval_metrics,
                            "df_one_by_one": df_one_by_one,
                            "df_rekap_siswa": df_rekap_siswa,
                            "detail_records": detail_records,
                        }

    if st.session_state["batch_result"] is not None:
        bres = st.session_state["batch_result"]
        df_obo: pd.DataFrame = bres["df_one_by_one"]
        df_rsiswa: pd.DataFrame = bres["df_rekap_siswa"]
        metrics: dict[str, float] | None = bres["metrics"]

        st.markdown(
            """
            <div class="section-heading" style="margin-top: 1.5rem;">
                <span class="section-index">02</span>
                <span class="section-label">Hasil Prediksi &amp; Perbandingan One-by-One</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="result-identity">
                <span><strong>Sumber File:</strong> {html.escape(bres["filename"])}</span>
                <span><strong>Esai Dinilai:</strong> {bres["n_filled"]}/{bres["n_rows"]}</span>
                <span><strong>Siswa:</strong> {bres["n_students"]} orang</span>
                <span><strong>Berlabel Guru:</strong> {bres["n_evaluated"]} esai</span>
                <span><strong>Waktu Proses:</strong> {bres["elapsed"]:.2f} detik ({html.escape(bres["device"])})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4 Kartu Metrik Utama (Ringkasan Per Siswa: Jumlah, Rata-rata Total, Tertinggi, Terendah)
        avg_total = float(df_rsiswa["Total_Prediksi_Bulat"].mean()) if len(df_rsiswa) > 0 else 0.0
        avg_total_kont = float(df_rsiswa["Total_Prediksi_Kontinu"].mean()) if len(df_rsiswa) > 0 else 0.0
        best_row = df_rsiswa.loc[int(df_rsiswa["Total_Prediksi_Bulat"].idxmax())]
        low_row = df_rsiswa.loc[int(df_rsiswa["Total_Prediksi_Bulat"].idxmin())]

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(
            label="Jumlah Siswa",
            value=f"{bres['n_students']} Siswa",
            delta=f"{bres['n_filled']} esai dinilai",
            delta_color="off",
        )
        cm2.metric(
            label="Rata-rata Total Skor",
            value=f"{avg_total:.2f} / 100",
            delta=f"Kontinu: {avg_total_kont:.2f}",
            delta_color="off",
        )
        cm3.metric(
            label="Skor Tertinggi",
            value=f"{int(best_row['Total_Prediksi_Bulat'])} / 100",
            delta=str(best_row["Nama_Siswa"])[:26],
            delta_color="off",
        )
        cm4.metric(
            label="Skor Terendah",
            value=f"{int(low_row['Total_Prediksi_Bulat'])} / 100",
            delta=str(low_row["Nama_Siswa"])[:26],
            delta_color="off",
        )

        # Strip ringkas metrik evaluasi (tampil jika kolom Skor_Guru tersedia)
        if bres["has_labels"] and metrics is not None:
            st.markdown(
                f"""
                <div class="result-identity" style="margin-top: 0.75rem; border-left-color: #3B5B7C;">
                    <span><strong>Evaluasi vs Skor Guru (N={bres["n_evaluated"]}):</strong></span>
                    <span><strong>QWK:</strong> {metrics["qwk"]:.4f}</span>
                    <span><strong>AC2:</strong> {metrics["ac2"]:.4f}</span>
                    <span><strong>RMSE:</strong> {metrics["rmse"]:.4f}</span>
                    <span><strong>MAE:</strong> {metrics["mae"]:.4f}</span>
                    <span><strong>Exact Match:</strong> {metrics["exact_match"]:.1f}%</span>
                    <span><strong>Selisih &le; 1:</strong> {metrics["within_1"]:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tabel Perbandingan One-by-One (ringkasan jawaban agar tabel enak dibaca)
        df_display = df_obo.copy()
        df_display["Jawaban"] = df_display["Jawaban"].apply(
            lambda x: "(Belum dijawab)" if not str(x).strip() else (str(x)[:75] + "..." if len(str(x)) > 75 else str(x))
        )

        col_cfg: dict[str, Any] = {
            "No": st.column_config.NumberColumn("No", width="small"),
            "Nama_Siswa": st.column_config.TextColumn("Nama Siswa"),
            "Nama_Sekolah": st.column_config.TextColumn("Sekolah"),
            "No_Soal": st.column_config.NumberColumn("Soal", width="small"),
            "Kata": st.column_config.NumberColumn("Kata", width="small"),
            "Prediksi_Kontinu": st.column_config.NumberColumn("Prediksi Kontinu", format="%.2f"),
            "Prediksi_Bulat": st.column_config.ProgressColumn(
                "Prediksi Bulat (2–10)",
                min_value=0,
                max_value=10,
                format="%d / 10",
            ),
        }
        if "Skor_Guru" in df_display.columns:
            col_cfg["Skor_Guru"] = st.column_config.NumberColumn("Skor Guru", format="%d")
        if "Selisih" in df_display.columns:
            col_cfg["Selisih"] = st.column_config.NumberColumn("Selisih (Model − Guru)", format="%+d")

        st.dataframe(
            df_display,
            width="stretch",
            hide_index=True,
            column_config=col_cfg,
        )

        # Tombol Unduh Hasil CSV & Excel
        dl_col1, dl_col2 = st.columns(2)
        csv_export_bytes = df_obo.to_csv(index=False).encode("utf-8-sig")
        xlsx_export_bytes = build_batch_excel_bytes(df_obo, df_rsiswa, metrics=metrics)

        with dl_col1:
            st.download_button(
                label="Unduh Perbandingan One-by-One (.csv)",
                data=csv_export_bytes,
                file_name="hasil_perbandingan_esai.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            st.download_button(
                label="Unduh Hasil Lengkap & Metrik (.xlsx)",
                data=xlsx_export_bytes,
                file_name="hasil_perbandingan_esai.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

        # Rekap Total Skor Per Siswa
        with st.expander("Lihat Rekap Total Skor Per Siswa"):
            st.dataframe(df_rsiswa, width="stretch", hide_index=True)

        # Inspeksi Detail One-by-One Per Siswa
        with st.expander("Lihat Detail One-by-One Per Siswa"):
            unique_students = list(dict.fromkeys(r["nama"] for r in bres["detail_records"]))
            selected_student = st.selectbox(
                "Pilih siswa:",
                options=unique_students,
                key="batch_detail_student_select",
            )
            student_items = [r for r in bres["detail_records"] if r["nama"] == selected_student]
            for idx_item, r in enumerate(student_items):
                score_line = (
                    f"Prediksi Bulat: <strong><code>{r['pred_bulat']}/10</code></strong> "
                    f"(Kontinu: <code>{r['pred_kontinu']:.2f}</code> · {r['kata']} kata)"
                )
                if r["skor_guru"] is not None:
                    diff_int = r["selisih"]
                    if diff_int == 0:
                        diff_cls = "diff-exact"
                    elif diff_int is not None and abs(diff_int) == 1:
                        diff_cls = "diff-close"
                    else:
                        diff_cls = "diff-far"
                    diff_txt = _format_signed_diff(diff_int) if diff_int is not None else "-"
                    score_line = (
                        f"Skor Guru: <strong><code>{r['skor_guru']}/10</code></strong> &nbsp;vs&nbsp; "
                        f"{score_line}"
                        f"<span class='diff-tag {diff_cls}'>Selisih: {diff_txt}</span>"
                    )

                st.markdown(
                    f"""
                    <div style="margin-bottom:0.25rem;">
                        <strong>Soal {r['no_soal']:02d} ({html.escape(r['topik'])})</strong> — {score_line}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"Pertanyaan: {r['soal']}")
                if r["is_empty"]:
                    st.info("Belum dijawab.")
                else:
                    st.write(r["jawaban"])
                if idx_item < len(student_items) - 1:
                    st.divider()
