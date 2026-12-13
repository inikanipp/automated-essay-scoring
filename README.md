# Penilaian Esai Otomatis Bahasa Indonesia (Ensemble 5-Fold BGE-M3)

Aplikasi web **Streamlit** untuk penilaian otomatis 10 soal esai Bahasa Indonesia (*Poster & Slogan* dan *Teks Berita*) menggunakan **BGE-M3** + **Ensemble 5-Fold Custom Regression Head** (Skenario 2).

## Arsitektur Dinamis (Lokal vs Streamlit Community Cloud)

| Lingkungan | Deteksi Otomatis | Cara Kerja Backbone `BAAI/bge-m3` | Head 5-Fold (`bge_m3_5fold_heads.pt`) |
|---|---|---|---|
| **Lokal (Laptop)** | Tidak ada `HF_TOKEN` | **100% Lokal** (tanpa memanggil API) | Lokal (`20.09 MB`) |
| **Streamlit Cloud** | Ada `HF_TOKEN` di *Secrets* | **HuggingFace Inference API** (hemat RAM < 300 MB, anti-OOM) | Lokal (`20.09 MB`) |

---

## 1. Menjalankan di Lokal (Tanpa API HuggingFace)

Di laptop, jangan buat `.streamlit/secrets.toml` — aplikasi otomatis berjalan **100% lokal**:

```powershell
cd "D:\semester 7\SKRIPSI\SKRIPSI\streamlit"

# (Jika setup pertama kali di mesin baru untuk mode lokal):
# .\.venv\Scripts\pip.exe install -r requirements.txt transformers sentencepiece

.\.venv\Scripts\streamlit.exe run app.py
```

---

## 2. Deploy Gratis di Streamlit Community Cloud (`*.streamlit.app`)

1. Buat repository baru di **GitHub** lalu upload **hanya 5 item ringan** berikut dari folder `streamlit/` (total ~20 MB):
   - `app.py`
   - `model_utils.py`
   - `bge_m3_5fold_heads.pt` *(~20 MB)*
   - `requirements.txt`
   - `.streamlit/config.toml`
   *(JANGAN ikut upload `.venv/`, `best_model_bge_fold5.bin`, `data_cleaned_unpivoted.xlsx`, atau `secrets.toml`.)*
2. Buka **[share.streamlit.io](https://share.streamlit.io)** → **Create app** → pilih repo GitHub kamu → **Main file path:** `app.py`.
3. Sebelum klik **Deploy** (atau di menu **Settings → Secrets**), tambahkan token HuggingFace kamu:
   ```toml
   HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   ```
4. Klik **Deploy** → di sidebar aplikasi akan otomatis muncul **`Backend: HuggingFace API (hf-inference)`** dan seluruh penilaian 10 soal + Upload CSV berjalan ringan tanpa *Out of Memory*.
