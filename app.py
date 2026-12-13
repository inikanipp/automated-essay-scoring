"""
Aplikasi Streamlit Penilaian Esai Otomatis Bahasa Indonesia (10 Soal Statis)
Mendukung 2 Mode: Input Manual (1 Siswa) & Upload CSV (Penilaian Massal)
Model: BGE-M3 Frozen Backbone + CustomBGERegressionHead (Skenario 2)
"""

from __future__ import annotations

import html
import io
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from model_utils import (
    MAX_LEN,
    MODEL_NAME,
    SCORE_MAX,
    SCORE_MIN,
    format_file_size,
    load_bge_scorer,
    overall_grade,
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

# Contoh 10 jawaban siswa sesuai 10 soal asli (untuk tombol Demo & Template CSV)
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

        /* Badge Kategori Skor */
        .cat-tag {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.14rem 0.52rem;
            border-radius: 4px;
            margin-left: 0.4rem;
        }
        .cat-sangat-baik { color: #154C3B; background: #E6F2EE; border: 1px solid #C2DDD4; }
        .cat-baik        { color: #1E496E; background: #E8F1F8; border: 1px solid #C5DBEC; }
        .cat-cukup       { color: #9A3F10; background: #FCEEE6; border: 1px solid #F3D1BD; }
        .cat-bimbingan   { color: #9F1239; background: #FCE8EC; border: 1px solid #F5C2CE; }
        .cat-kosong      { color: #57534E; background: #F0EEEA; border: 1px solid #DDD9D0; }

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
# Fungsi Utilitas UI & CSV/Excel
# ---------------------------------------------------------------------------
def category_css_class(kategori: str) -> str:
    mapping = {
        "Sangat Baik": "cat-sangat-baik",
        "Baik": "cat-baik",
        "Cukup": "cat-cukup",
        "Perlu Bimbingan": "cat-bimbingan",
        "Belum Dijawab": "cat-kosong",
    }
    return mapping.get(kategori, "cat-kosong")


def _norm_col(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def build_csv_template_bytes() -> bytes:
    """Membuat template CSV format Wide (1 baris = 1 siswa, Jawaban_1..Jawaban_10)."""
    sample_row: dict[str, str] = {
        "Nama_Siswa": "Ahmad Pratama",
        "Nama_Sekolah": "SMAN 1 Porong",
        "Kelas": "XI IPA 1",
    }
    for i, ans in enumerate(DEMO_ANSWERS, start=1):
        sample_row[f"Jawaban_{i}"] = ans

    df_tpl = pd.DataFrame([sample_row])
    return df_tpl.to_csv(index=False).encode("utf-8-sig")


def read_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Membaca CSV dengan deteksi otomatis encoding (UTF-8/Latin-1) & pemisah (, atau ;)."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
            return df
        except Exception as exc:
            last_err = exc
    raise ValueError(f"File CSV tidak dapat dibaca: {last_err}")


def normalize_wide_csv(df_raw: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """
    Memvalidasi dan menormalisasi CSV format Wide menjadi kolom standar:
    Nama_Siswa, Nama_Sekolah, Kelas, Jawaban_1 .. Jawaban_10.
    """
    if df_raw is None or df_raw.empty:
        return None, "File CSV kosong atau tidak memiliki baris data."

    df = df_raw.dropna(how="all").copy()
    if df.empty:
        return None, "Semua baris pada file CSV kosong."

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

    name_col = pick_col(["nama_siswa", "nama", "siswa", "student_name", "email_address", "email"])
    school_col = pick_col(["nama_sekolah", "sekolah", "school", "asal_sekolah"])
    class_col = pick_col(["kelas", "class", "rombel"])

    answer_cols: list[str | None] = []
    missing_nums: list[int] = []
    for n in range(1, 11):
        matched = pick_col(
            [
                f"jawaban_{n}",
                f"jawaban{n}",
                f"soal_{n}",
                f"soal{n}",
                f"j_{n}",
                f"j{n}",
                f"q_{n}",
                f"q{n}",
                str(n),
            ]
        )
        answer_cols.append(matched)
        if matched is None:
            missing_nums.append(n)

    if missing_nums:
        missing_str = ", ".join(f"`Jawaban_{n}`" for n in missing_nums)
        return (
            None,
            f"Kolom jawaban berikut tidak ditemukan di CSV: {missing_str}. "
            "Gunakan tombol **Unduh Template CSV** agar nama kolom sesuai format.",
        )

    out_rows: list[dict[str, str]] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        def _val(col: str | None, default: str) -> str:
            if col is None:
                return default
            raw = row.get(col)
            if pd.isna(raw) or str(raw).strip() == "":
                return default
            return str(raw).strip()

        rec: dict[str, str] = {
            "Nama_Siswa": _val(name_col, f"Siswa {idx}"),
            "Nama_Sekolah": _val(school_col, "-"),
            "Kelas": _val(class_col, "-"),
        }
        for n, acol in enumerate(answer_cols, start=1):
            raw_ans = row.get(acol) if acol is not None else ""
            rec[f"Jawaban_{n}"] = "" if pd.isna(raw_ans) else str(raw_ans).strip()
        out_rows.append(rec)

    return pd.DataFrame(out_rows), None


def build_excel_bytes(df_rekap: pd.DataFrame, df_detail: pd.DataFrame) -> bytes:
    """Mengekspor hasil penilaian massal ke Excel (.xlsx) dengan 2 sheet rapi."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_rekap.to_excel(writer, sheet_name="Rekap_Per_Siswa", index=False)
        df_detail.to_excel(writer, sheet_name="Detail_Per_Soal", index=False)

        for sheet_name, df_sheet in [
            ("Rekap_Per_Siswa", df_rekap),
            ("Detail_Per_Soal", df_detail),
        ]:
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


# ---------------------------------------------------------------------------
# Deteksi Dinamis: Lokal (tanpa API) vs Streamlit Cloud (HuggingFace API)
# ---------------------------------------------------------------------------
def resolve_hf_runtime_config() -> tuple[str | None, str]:
    """
    Mendeteksi HF_TOKEN secara dinamis:
      - Di Streamlit Community Cloud: membaca st.secrets["HF_TOKEN"] -> Mode API (hemat RAM)
      - Di lokal (tanpa secrets.toml / HF_TOKEN, atau jika AES_MODE=local):
        mengembalikan None -> Mode Lokal penuh tanpa memanggil API HuggingFace.
    """
    if os.environ.get("AES_MODE", "").strip().lower() == "local":
        return None, "hf-inference"

    token: str | None = None
    provider = "hf-inference"

    try:
        if "HF_TOKEN" in st.secrets:
            token = str(st.secrets["HF_TOKEN"]).strip() or None
        if "HF_PROVIDER" in st.secrets:
            provider = str(st.secrets["HF_PROVIDER"]).strip() or provider
    except Exception:
        pass

    if not token:
        token = os.environ.get("HF_TOKEN", "").strip() or None
    if os.environ.get("HF_PROVIDER", "").strip():
        provider = os.environ["HF_PROVIDER"].strip()

    return token, provider


# ---------------------------------------------------------------------------
# Cache Model (di-load 1x saja agar cepat saat inferensi)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Ensemble 5-Fold BGE-M3...")
def get_cached_model(ckpt_path_str: str, hf_token: str | None, hf_provider: str):
    return load_bge_scorer(
        ckpt_path_str,
        model_name=MODEL_NAME,
        hf_token=hf_token,
        hf_provider=hf_provider,
    )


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
    if "csv_result" not in st.session_state:
        st.session_state["csv_result"] = None
    if "csv_file_sig" not in st.session_state:
        st.session_state["csv_file_sig"] = None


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
hf_token, hf_provider = resolve_hf_runtime_config()
is_api_mode = bool(hf_token)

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
    backend_label = (
        f"HuggingFace API ({hf_provider})" if is_api_mode else "Lokal (Tanpa API)"
    )
    st.markdown(
        f"""
        <div class="sidebar-spec">
            <strong>Backbone:</strong> <code>{html.escape(MODEL_NAME)}</code> (Frozen)<br>
            <strong>Head:</strong> <code>CustomBGERegressionHead</code><br>
            <strong>Mode:</strong> {html.escape(mode_label)}<br>
            <strong>Backend:</strong> {html.escape(backend_label)}<br>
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
        "siswa untuk 10 soal esai Bahasa Indonesia, baik satu per satu maupun massal via CSV."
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
# 2 Tab Utama: Input Manual vs Upload CSV
# ---------------------------------------------------------------------------
tab_manual, tab_csv = st.tabs(["Input Manual", "Upload CSV"])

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
                model, tokenizer, device, model_info = get_cached_model(
                    str(checkpoint_path), hf_token, hf_provider
                )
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

        total_rounded = sum(p["skor_bulat"] for p in preds)
        total_continuous = sum(p["skor_kontinu"] for p in preds)
        avg_all_10 = total_rounded / 10.0
        avg_continuous_10 = total_continuous / 10.0
        avg_answered = (
            sum(p["skor_bulat"] for p in answered_preds) / n_answered if n_answered > 0 else 0.0
        )

        max_score = max((p["skor_bulat"] for p in answered_preds), default=0)
        min_score = min((p["skor_bulat"] for p in answered_preds), default=0)
        predikat = overall_grade(total_rounded)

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
            label="Predikat",
            value=predikat,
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
                            (p["jawaban_bersih"][:80] + "...")
                            if len(p["jawaban_bersih"]) > 80
                            else p["jawaban_bersih"]
                        )
                    ),
                    "Kata": p["jumlah_kata"],
                    "Skor Kontinu": p["skor_kontinu"],
                    "Skor Bulat": p["skor_bulat"],
                    "Kategori": p["kategori"],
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
                cat_cls = category_css_class(p["kategori"])
                st.markdown(
                    f"""
                    <div style="margin-bottom:0.25rem;">
                        <strong>Soal {p['no']:02d} ({html.escape(p['topik'])})</strong> —
                        Skor Bulat: <strong><code>{p['skor_bulat']}/10</code></strong>
                        (Kontinu: <code>{p['skor_kontinu']:.2f}</code> · {p['jumlah_kata']} kata)
                        <span class="cat-tag {cat_cls}">{html.escape(p['kategori'])}</span>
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
# TAB 2: UPLOAD CSV (PENILAIAN MASSAL FORMAT WIDE)
# ===========================================================================
with tab_csv:
    st.markdown(
        """
        <div class="section-heading">
            <span class="section-index">01</span>
            <span class="section-label">Unduh Template &amp; Unggah File CSV</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_tpl, col_info = st.columns([1.2, 2.8])
    with col_tpl:
        st.download_button(
            label="Unduh Template CSV",
            data=build_csv_template_bytes(),
            file_name="template_penilaian_esai_10_soal.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_info:
        st.caption(
            "Template sudah berisi 1 baris contoh siswa lengkap (10 jawaban) yang dapat "
            "Anda edit di Excel atau langsung diunggah untuk uji coba."
        )

    uploaded_file = st.file_uploader(
        "Unggah file CSV jawaban siswa",
        type=["csv"],
        key="csv_uploader",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_sig = (uploaded_file.name, len(file_bytes))
        if st.session_state["csv_file_sig"] != file_sig:
            st.session_state["csv_file_sig"] = file_sig
            st.session_state["csv_result"] = None

        try:
            df_raw = read_uploaded_csv(file_bytes)
            df_norm, norm_err = normalize_wide_csv(df_raw)
        except Exception as exc:
            df_norm, norm_err = None, str(exc)

        if norm_err is not None:
            st.error(norm_err)
        elif df_norm is not None:
            n_students = len(df_norm)
            total_filled = sum(
                1
                for _, r in df_norm.iterrows()
                for n in range(1, 11)
                if str(r[f"Jawaban_{n}"]).strip() != ""
            )

            st.markdown(
                f"""
                <div class="result-identity">
                    <span><strong>File:</strong> {html.escape(uploaded_file.name)}</span>
                    <span><strong>Jumlah Siswa:</strong> {n_students} orang</span>
                    <span><strong>Total Jawaban Terisi:</strong> {total_filled} / {n_students * 10} esai</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"Pratinjau Data CSV ({min(n_students, 10)} baris pertama)", expanded=True):
                st.dataframe(df_norm.head(10), width="stretch", hide_index=True)

            run_batch = st.button(
                f"Hitung Skor Semua Siswa ({n_students} Siswa)",
                type="primary",
                width="stretch",
                key="run_csv_batch_btn",
            )

            if run_batch:
                if total_filled == 0:
                    st.warning("Semua kolom Jawaban_1 sampai Jawaban_10 pada CSV masih kosong.")
                else:
                    t0 = time.perf_counter()
                    try:
                        model, tokenizer, device, model_info = get_cached_model(
                            str(checkpoint_path), hf_token, hf_provider
                        )

                        flat_answers: list[str] = []
                        for _, row in df_norm.iterrows():
                            for n in range(1, 11):
                                flat_answers.append(str(row[f"Jawaban_{n}"]))

                        progress_bar = st.progress(0, text="Memulai penilaian massal...")

                        def _on_progress(done: int, total: int) -> None:
                            pct = int(done / total * 100) if total > 0 else 100
                            progress_bar.progress(
                                pct, text=f"Menilai jawaban esai: {done} / {total} ({pct}%)"
                            )

                        flat_preds = predict_essays(
                            model=model,
                            tokenizer=tokenizer,
                            device=device,
                            answers=flat_answers,
                            batch_size=8,
                            max_len=MAX_LEN,
                            progress_callback=_on_progress,
                        )
                        progress_bar.empty()
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat penilaian massal: {exc}")
                        flat_preds = None

                    if flat_preds is not None:
                        elapsed = time.perf_counter() - t0

                        rekap_rows: list[dict[str, Any]] = []
                        detail_rows: list[dict[str, Any]] = []
                        per_student_details: list[dict[str, Any]] = []

                        for s_idx, (_, row) in enumerate(df_norm.iterrows()):
                            student_preds = flat_preds[s_idx * 10 : (s_idx + 1) * 10]
                            for q_idx, p in enumerate(student_preds):
                                p["no"] = q_idx + 1
                                p["topik"] = ESSAY_QUESTIONS[q_idx]["topik"]
                                p["soal"] = ESSAY_QUESTIONS[q_idx]["soal"]

                            n_ans = sum(1 for p in student_preds if not p["is_empty"])
                            tot_bulat = sum(p["skor_bulat"] for p in student_preds)
                            tot_kontinu = round(sum(p["skor_kontinu"] for p in student_preds), 2)
                            avg_bulat = round(tot_bulat / 10.0, 2)
                            predikat_s = overall_grade(tot_bulat)

                            rekap_item: dict[str, Any] = {
                                "No": s_idx + 1,
                                "Nama_Siswa": row["Nama_Siswa"],
                                "Nama_Sekolah": row["Nama_Sekolah"],
                                "Kelas": row["Kelas"],
                                "Terjawab": f"{n_ans}/10",
                            }
                            for q_idx, p in enumerate(student_preds, start=1):
                                rekap_item[f"S{q_idx}"] = p["skor_bulat"]
                            rekap_item["Total_Skor"] = tot_bulat
                            rekap_item["Total_Kontinu"] = tot_kontinu
                            rekap_item["Rata_Rata"] = avg_bulat
                            rekap_item["Predikat"] = predikat_s
                            rekap_rows.append(rekap_item)

                            for p in student_preds:
                                detail_rows.append(
                                    {
                                        "No_Siswa": s_idx + 1,
                                        "Nama_Siswa": row["Nama_Siswa"],
                                        "Nama_Sekolah": row["Nama_Sekolah"],
                                        "Kelas": row["Kelas"],
                                        "No_Soal": p["no"],
                                        "Topik": p["topik"],
                                        "Soal": p["soal"],
                                        "Jawaban": p["jawaban_bersih"],
                                        "Jumlah_Kata": p["jumlah_kata"],
                                        "Skor_Kontinu": p["skor_kontinu"],
                                        "Skor_Bulat": p["skor_bulat"],
                                        "Kategori": p["kategori"],
                                    }
                                )

                            per_student_details.append(
                                {
                                    "no": s_idx + 1,
                                    "nama": row["Nama_Siswa"],
                                    "sekolah": row["Nama_Sekolah"],
                                    "kelas": row["Kelas"],
                                    "terjawab": n_ans,
                                    "total_bulat": tot_bulat,
                                    "total_kontinu": tot_kontinu,
                                    "predikat": predikat_s,
                                    "preds": student_preds,
                                }
                            )

                        df_rekap = pd.DataFrame(rekap_rows)
                        df_detail = pd.DataFrame(detail_rows)

                        st.session_state["csv_result"] = {
                            "filename": uploaded_file.name,
                            "device": model_info["backbone_source"],
                            "elapsed": elapsed,
                            "n_students": n_students,
                            "total_filled": total_filled,
                            "df_rekap": df_rekap,
                            "df_detail": df_detail,
                            "per_student": per_student_details,
                        }

    if st.session_state["csv_result"] is not None:
        cres = st.session_state["csv_result"]
        df_rekap: pd.DataFrame = cres["df_rekap"]
        df_detail: pd.DataFrame = cres["df_detail"]

        avg_total = float(df_rekap["Total_Skor"].mean())
        avg_total_kont = float(df_rekap["Total_Kontinu"].mean())
        idx_max = int(df_rekap["Total_Skor"].idxmax())
        idx_min = int(df_rekap["Total_Skor"].idxmin())
        best_row = df_rekap.loc[idx_max]
        low_row = df_rekap.loc[idx_min]

        st.markdown(
            """
            <div class="section-heading" style="margin-top: 1.5rem;">
                <span class="section-index">02</span>
                <span class="section-label">Rekap Hasil Penilaian Massal</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="result-identity">
                <span><strong>Sumber File:</strong> {html.escape(cres["filename"])}</span>
                <span><strong>Siswa Dinilai:</strong> {cres["n_students"]} orang</span>
                <span><strong>Esai Terjawab:</strong> {cres["total_filled"]} / {cres["n_students"] * 10}</span>
                <span><strong>Waktu Proses:</strong> {cres["elapsed"]:.2f} detik ({html.escape(cres["device"])})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(
            label="Jumlah Siswa",
            value=f"{cres['n_students']} Siswa",
            delta=f"{cres['total_filled']} esai dinilai",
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
            value=f"{int(best_row['Total_Skor'])} / 100",
            delta=str(best_row["Nama_Siswa"])[:26],
            delta_color="off",
        )
        cm4.metric(
            label="Skor Terendah",
            value=f"{int(low_row['Total_Skor'])} / 100",
            delta=str(low_row["Nama_Siswa"])[:26],
            delta_color="off",
        )

        st.dataframe(
            df_rekap,
            width="stretch",
            hide_index=True,
            column_config={
                "No": st.column_config.NumberColumn("No", width="small"),
                "Nama_Siswa": st.column_config.TextColumn("Nama Siswa"),
                "Nama_Sekolah": st.column_config.TextColumn("Sekolah"),
                "Total_Skor": st.column_config.ProgressColumn(
                    "Total Skor (0–100)",
                    min_value=0,
                    max_value=100,
                    format="%d / 100",
                ),
                "Total_Kontinu": st.column_config.NumberColumn("Kontinu", format="%.2f"),
                "Rata_Rata": st.column_config.NumberColumn("Rata-rata", format="%.2f"),
            },
        )

        # Tombol Unduh Hasil CSV & Excel
        dl_col1, dl_col2 = st.columns(2)
        csv_export_bytes = df_rekap.to_csv(index=False).encode("utf-8-sig")
        xlsx_export_bytes = build_excel_bytes(df_rekap, df_detail)

        with dl_col1:
            st.download_button(
                label="Unduh Rekap Hasil (.csv)",
                data=csv_export_bytes,
                file_name="hasil_penilaian_esai.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            st.download_button(
                label="Unduh Rekap & Detail (.xlsx)",
                data=xlsx_export_bytes,
                file_name="hasil_penilaian_esai.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

        # Rincian Per Siswa
        with st.expander("Lihat Detail Jawaban & Skor Per Siswa"):
            student_options = [
                f"{s['no']:02d}. {s['nama']} ({s['sekolah']} — Skor: {s['total_bulat']}/100)"
                for s in cres["per_student"]
            ]
            selected_label = st.selectbox(
                "Pilih siswa untuk melihat rincian 10 soal:",
                options=student_options,
                key="csv_detail_select",
            )
            sel_idx = student_options.index(selected_label)
            sel_student = cres["per_student"][sel_idx]

            st.caption(
                f"Sekolah: {sel_student['sekolah']} | Kelas: {sel_student['kelas']} | "
                f"Terjawab: {sel_student['terjawab']}/10 | Total Kontinu: {sel_student['total_kontinu']:.2f} | "
                f"Predikat: {sel_student['predikat']}"
            )
            for p in sel_student["preds"]:
                cat_cls = category_css_class(p["kategori"])
                st.markdown(
                    f"""
                    <div style="margin-bottom:0.25rem;">
                        <strong>Soal {p['no']:02d} ({html.escape(p['topik'])})</strong> —
                        Skor Bulat: <strong><code>{p['skor_bulat']}/10</code></strong>
                        (Kontinu: <code>{p['skor_kontinu']:.2f}</code> · {p['jumlah_kata']} kata)
                        <span class="cat-tag {cat_cls}">{html.escape(p['kategori'])}</span>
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
