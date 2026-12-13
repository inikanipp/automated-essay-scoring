# Penilaian Esai Otomatis Bahasa Indonesia (Ensemble 5-Fold BGE-M3)

Aplikasi web **Streamlit** untuk penilaian otomatis 10 soal esai Bahasa Indonesia (*Poster & Slogan* dan *Teks Berita*) menggunakan **BGE-M3 (Frozen Backbone)** + **Ensemble 5-Fold Custom Regression Head** (Skenario 2).

## Fitur Utama
- **Input Manual (10 Soal Baku):** identitas siswa, 10 soal statis, tombol contoh jawaban, Total Skor (skala 100), Rata-rata, Soal Terjawab, Tertinggi/Terendah, tabel skor per soal, dan detail lengkap.
- **Upload Excel / CSV (Format Long + Skor Guru):** unggah `.xlsx`/`.xls`/`.csv` dengan template siap unduh, mendukung perbandingan **one-by-one** antara prediksi model dan `Skor_Guru` beserta metrik evaluasi otomatis (**QWK**, **Gwet's AC2**, **RMSE**, **MAE**, *Exact Match*, *Selisih ≤ 1*) dan ekspor ke `.csv` / `.xlsx` (multi-sheet).
- **Langsung Tanpa API / Tanpa `HF_TOKEN` (Bebas Error `402`):** memuat `BAAI/bge-m3` langsung dengan `low_cpu_mem_usage=True`, `torch.set_num_threads(2)`, `torch.inference_mode()`, dan *dynamic padding* agar hemat RAM serta berjalan stabil di lokal maupun **Streamlit Community Cloud**.

---

## 1. Menjalankan di Lokal
```powershell
cd "D:\semester 7\SKRIPSI\SKRIPSI\streamlit"
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 2. Deploy ke Streamlit Community Cloud (`*.streamlit.app`)
1. Push folder `streamlit/` ke repository GitHub kamu (`.gitignore` sudah mengecualikan `.venv/`, `*.bin`, `*.xlsx`, dan `secrets.toml`). File yang ikut ter-push hanya ~20 MB:
   - `app.py`, `model_utils.py`, `bge_m3_5fold_heads.pt`
   - `requirements.txt`, `runtime.txt`, `.python-version`
   - `.streamlit/config.toml`, `README.md`, `.gitignore`
2. Di **[share.streamlit.io](https://share.streamlit.io)**, pilih repo GitHub → **Main file path:** `app.py` → **Deploy**.
3. **Tidak perlu mengisi `HF_TOKEN` di Secrets** (kalau sebelumnya sempat diisi, boleh dihapus).
4. Saat pertama kali tombol *Hitung Skor* diklik di cloud, server otomatis mengunduh backbone `BAAI/bge-m3` dari HuggingFace Hub secara gratis (±30–60 detik) lalu menyimpannya di cache/RAM untuk penilaian berikutnya.
