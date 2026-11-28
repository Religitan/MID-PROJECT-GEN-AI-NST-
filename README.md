# Neural Style Transfer (NST) from Scratch — VGG-19 & Gram Matrix

Proyek kelompok **Vibe Coding Generative AI From Scratch** yang mengimplementasikan **Neural Style Transfer (NST)** secara modular di PyTorch tanpa melatih bobot jaringan secara konvensional — melainkan mengoptimalkan tensor piksel gambar kanvas secara langsung menggunakan *Content Loss* dan *Style Loss* berbasis ekstraksi fitur **Gram Matrix** dari lapisan tengah **VGG-19** yang dibekukan (*frozen*).

## 1. Pembagian Tugas Kelompok (Job Desk)

Mengacu pada panduan proyek kelompok (4 anggota):

| Peran | Tanggung Jawab Utama | Modul Terkait |
| :--- | :--- | :--- |
| **Anggota 1: Prompt Engineer & LLM Navigator (Ketua)** | Merancang arsitektur VGG-19 *feature extractor*, memetakan lapisan tengah (`conv1_1`–`conv5_1`, `conv4_2`), menjaga konsistensi logika modul. | `src/vgg_extractor.py`, `src/config.py` |
| **Anggota 2: Data Pipeline & Preprocessing Engineer** | Menyiapkan gambar konten & gaya, *aspect-ratio preserving resize*, normalisasi/denormalisasi standar ImageNet, inisialisasi kanvas, validasi shape `(1, 3, H, W)`. | `src/data_pipeline.py` |
| **Anggota 3: Training Loop & Hyperparameter Tuning Engineer** | Mengimplementasikan *Content Loss*, *Gram Matrix*, *Style Loss*, *Total Variation Loss*, loop optimasi (`L-BFGS` & `Adam`), serta eksperimen tuning bobot. | `src/losses.py`, `src/nst_optimizer.py`, `main.py` |
| **Anggota 4: Lead Documentarian & Error Handler** | Pengujian unit (`pytest`), visualisasi kurva metrik & progres, kompilasi `Log Interaksi LLM`, penanganan eror & dokumentasi akhir. | `tests/test_nst.py`, `src/visualization.py`, `docs/LOG_INTERAKSI_LLM.md` |

## 2. Arsitektur & Formulasi Matematis

1. **Ekstraktor Fitur VGG-19 (`src/vgg_extractor.py`)**:
   - Menggunakan VGG-19 terlatih ImageNet dengan seluruh bobot dibekukan (`requires_grad=False`, `eval()`).
   - Mengganti `MaxPool2d` dengan `AvgPool2d` (opsional, default `"avg"`) untuk aliran gradien yang lebih halus pada gambar hasil optimasi.
   - Menggunakan `ReLU(inplace=False)` agar *autograd* dapat menelusuri gradien kembali ke tensor gambar kanvas tanpa eror *in-place modification*.

2. **Content Loss (`conv4_2`)**:
   $$\mathcal{L}_{\text{content}}(P, X) = \text{MSE}\left(F^{l}(X), F^{l}(P)\right)$$
   mengukur kemiripan struktur spasial tingkat tinggi antara kanvas $X$ dan gambar konten $P$.

3. **Gram Matrix & Style Loss (`conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1`)**:
   Untuk feature map $F^l \in \mathbb{R}^{B \times C \times H \times W}$, matriks diratakan menjadi $\hat{F}^l \in \mathbb{R}^{B \times C \times (HW)}$ dan dihitung korelasi antar-filter (tanpa informasi posisi spasial):
   $$G^l = \frac{\hat{F}^l (\hat{F}^l)^\top}{C \cdot H \cdot W} \in \mathbb{R}^{B \times C \times C}$$
   Style Loss dihitung sebagai jumlah berbobot MSE antar Gram Matrix kanvas dan Gram Matrix gambar gaya $A$:
   $$\mathcal{L}_{\text{style}}(A, X) = \sum_{l \in S} \tilde{w}_l \, \text{MSE}\left(G^l(X), G^l(A)\right)$$

4. **Total Variation (TV) Loss & Total Objective**:
   $$\mathcal{L}_{\text{total}} = \alpha \mathcal{L}_{\text{content}} + \beta \mathcal{L}_{\text{style}} + \gamma \mathcal{L}_{\text{TV}}(X)$$
   Setelah setiap langkah optimasi, tensor kanvas di-*clamp* pada batas valid ruang normalisasi ImageNet per kanal agar nilai RGB tetap berada dalam rentang $[0, 1]$.

## 3. Struktur Direktori

```text
├── Gambar/
│   ├── Content.jpeg
│   └── Style.jpeg
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── vgg_extractor.py
│   ├── losses.py
│   ├── nst_optimizer.py
│   └── visualization.py
├── tests/
│   └── test_nst.py
├── docs/
│   └── LOG_INTERAKSI_LLM.md
├── main.py
├── requirements.txt
└── README.md
```

## 4. Cara Menjalankan

```powershell
# 1. Jalankan unit test verifikasi pipeline, Gram Matrix, dan aliran gradien
.\.venv\Scripts\python.exe -m pytest -v tests/test_nst.py

# 2. Jalankan NST standar (L-BFGS, 250 iterasi)
.\.venv\Scripts\python.exe main.py --steps 250 --max-size 384

# 3. Jalankan eksperimen perbandingan hyperparameter (style_weight & L-BFGS vs Adam)
.\.venv\Scripts\python.exe main.py --run-experiments --max-size 256
```

## 5. Hasil Pengujian & Eksperimen

- **Unit Test (`pytest -v tests/test_nst.py`):** **6/6 lulus** (simetri & normalisasi Gram Matrix, invarian skala spasial, bobot VGG-19 tetap beku, aliran gradien ke kanvas, TV loss konstan = 0, round-trip preprocessing).
- **Optimasi Utama (`outputs/default_run`, L-BFGS, 200 langkah, 384px, `style_weight=1e6`):**
  - Waktu eksekusi: `145.18s` (CPU)
  - `Total Loss`: `333.9012` → `2.3524` (`Content=1.3188`, `Style=0.8622`, `TV=0.1713`)
  - Artefak visual: `outputs/default_run/comparison_grid.png`, `outputs/default_run/loss_curves.png`, `outputs/default_run/progression_strip.png`, `outputs/default_run/stylized_final.png`

| Eksperimen (150 langkah, 256px) | Optimizer | `style_weight` | Waktu (s) | Final Total Loss | Final Content Loss | Final Style Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `exp1_lbfgs_style_1e5` | L-BFGS | `1e5` | 46.72 | 1.0167 | 0.3923 | 0.4766 |
| `exp2_lbfgs_style_1e6` | L-BFGS | `1e6` | 46.62 | 2.7858 | 1.5383 | 1.0753 |
| `exp3_lbfgs_style_5e6` | L-BFGS | `5e6` | 45.77 | 5.2754 | 3.1938 | 1.9050 |
| `exp4_adam_style_1e6` | Adam (`lr=0.05`) | `1e6` | 44.95 | 3.9125 | 1.9064 | 1.8156 |

Ringkasan visual perbandingan eksperimen tersimpan di `outputs/experiments/ablation_comparison.png`, dan catatan log interaksi lengkap tersedia di `docs/LOG_INTERAKSI_LLM.md`.
