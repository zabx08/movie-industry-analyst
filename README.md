# Analisis Industri Film: Apa yang Sebenarnya Mendorong Profitabilitas Film?

Analisis eksploratif dan statistik terhadap ~45.000 film (metadata TMDB + rating MovieLens), dilanjutkan dengan eksperimen klasifikasi kecil (KNN, Decision Tree). Fokusnya adalah **pertanyaan bisnis, validitas statistik, dan interpretasi yang jujur**, bukan banyaknya grafik.

## 1. Gambaran Proyek

Studio dan investor sering berasumsi bahwa film yang lebih panjang, film dengan rating lebih tinggi, atau budget lebih besar akan menghasilkan profit lebih tinggi. Proyek ini menguji asumsi tersebut dengan data:

- mengaudit dataset (sebagian besar nilai finansial ternyata hilang dan dikodekan sebagai nol),
- membangun sampel analisis yang bersih (n = 951 film),
- mengeksplorasi hubungan runtime, rating, budget, ROI, dan popularity terhadap profit,
- menguji empat hipotesis dengan statistik berbasis rank (Spearman) ditambah satu perbandingan dua kelompok (Mann-Whitney U), dengan koreksi Holm,
- menerjemahkan hasil menjadi insight dan rekomendasi bisnis,
- mendokumentasikan keterbatasan bagian machine learning pada notebook asli.

Seluruh analisis dapat direproduksi dari `Movie_analyst.ipynb`.

## 2. Pertanyaan Bisnis

1. Apakah film yang lebih panjang menghasilkan profit lebih tinggi?
2. Apakah film yang lebih panjang mendapat rating penonton lebih tinggi?
3. Apakah film dengan rating lebih baik menghasilkan profit lebih besar? Apakah film yang disukai penonton selalu sukses secara finansial?
4. Apakah budget lebih besar menghasilkan profit lebih besar? Adakah bukti diminishing returns?
5. Pola lain apa yang penting (konsentrasi profit, franchise, popularity)?

## 3. Deskripsi Dataset

| File | Baris | Isi |
|---|---|---|
| `datasets/movies_metadata.csv` | 45.463 | Metadata TMDB: budget, revenue, runtime, popularity, `vote_average`, `vote_count`, bahasa, status, collection, dll. |
| `datasets/ratings_small.csv` | 100.004 | Rating MovieLens (671 pengguna, 9.066 film, skala 0,5-5) |

**Hubungan antar-dataset:** kedua file digabung melalui TMDB `id` = MovieLens `movieId`. **Median rating MovieLens** per film (beserta jumlah rating) digunakan sebagai ukuran rating penonton.

**Definisi**
- `profit = revenue - budget` (USD nominal, sesuai notebook asli; tidak disesuaikan inflasi)
- `ROI multiple = revenue / budget` (1,0 = titik impas)
- `rating` = median rating MovieLens suatu film

## 4. Tools & Teknologi

Python, pandas, NumPy, SciPy (`spearmanr`, `mannwhitneyu`, `linregress`, `shapiro`), scikit-learn, Matplotlib, Seaborn, Jupyter.

## 5. Data Cleaning & Preparation

**Pembersihan asli (dipertahankan):** hanya film dengan `status = Released` dan `original_language = en`, menghapus baris duplikat, mengisi empat kolom teks dengan placeholder, menghapus baris tidak lengkap yang tersisa (31.813 film), lalu inner-join dengan median rating MovieLens (2.051 film).

**Temuan audit (baru):**

| Pemeriksaan | Hasil |
|---|---|
| `budget == 0` | 80,4% record |
| `revenue == 0` | 83,7% record |
| budget **dan** revenue sama-sama 0 | 76,0% record |
| budget **dan** revenue > 0 | 5.381 record (11,8%) |
| `runtime == 0` | 1.558 record |

Nilai nol pada budget dan revenue diperlakukan sebagai **data hilang, bukan nilai nol yang sebenarnya**. Histogram profit pada EDA asli didominasi lonjakan di tepat 0 yang tidak bermakna secara bisnis.

**Sampel analisis (funnel):**

| Tahap | Film |
|---|---|
| Semua record | 45.463 |
| English + Released, setelah dibersihkan | 31.813 |
| Digabung dengan rating MovieLens | 2.051 |
| Duplikat film id dihapus | 2.050 |
| budget > 0 dan revenue > 0 | 955 |
| budget, revenue >= $1.000 (4 record tidak masuk akal dihapus, mis. *East of Eden*, budget = $1) | **951** |
| >= 5 rating MovieLens (dipakai untuk semua uji berbasis rating) | **581** |

**Selection bias.** Film berating yang punya data finansial berbeda dari yang tidak punya: lebih panjang (median 112 vs 96 menit), lebih populer (popularity TMDB 10,5 vs 2,2), lebih banyak rating per film (7 vs 3), dan lebih baru (median tahun 1999 vs 1990). Jadi sampel ini mewakili **film arus utama berbahasa Inggris (1925-2014)**, bukan seluruh industri.

## 6. Exploratory Data Analysis

Semua grafik disimpan di `images/eda/` (PNG, 150 DPI). Profit digambar pada sumbu symmetric-log (linear dalam +/- $1M, logaritmik di luarnya) karena sangat miring ke kanan (skewness 3,2) dan 16% film memiliki profit negatif; tidak ada observasi yang dibuang. Garis tren adalah garis **median per bin** (bukan fit linear), yang sesuai untuk sumbu bertipe log.

### 6.1 Distribusi profit

![Distribusi profit](images/eda/profit_distribution.png)

Panel A menunjukkan lonjakan di 0 akibat record yang dikodekan nol. Pada sampel yang dapat dipakai (Panel B), median profit adalah **$40,9M** dibanding rata-rata **$97,1M**, dan **16,2%** film merugi.

### 6.2 Runtime vs profit

![Runtime vs Profit](images/eda/runtime_vs_profit.png)

Median profit naik dari $11,7M (< 90 menit) menjadi $85,1M (>= 140 menit), dan tingkat kerugian turun dari 15-20% menjadi 7%. Namun film yang lebih panjang juga berbudget jauh lebih besar (median $6,5M vs $50M), sehingga runtime sebagian besar mengikuti skala produksi.

### 6.3 Runtime vs rating penonton

![Runtime vs Rating](images/eda/runtime_vs_rating.png)

Median per bin datar: runtime hampir tidak menjelaskan median rating MovieLens (Spearman rho = -0,04).

### 6.4 Rating penonton vs profit

![Rating vs Profit](images/eda/rating_vs_profit.png)

Median profit adalah $53,4M (rating < 3), $45,2M (3,0-3,99), dan $40,2M (>= 4,0), dengan boxplot yang lebar dan saling tumpang tindih. **45 dari 260 film (17%) berating >= 4,0 merugi** (mis. *Cutthroat Island*, *K-19: The Widowmaker*), sedangkan **17 dari 48 film (35%) berating < 3,0 menghasilkan lebih dari $100M** (mis. *Transformers: Revenge of the Fallen*, *Shrek the Third*). Kelompok rating rendah berukuran kecil.

### 6.5 Budget vs profit dan ROI

![Budget vs Profit](images/eda/budget_vs_profit.png)

Budget lebih tinggi sejalan dengan median profit lebih tinggi, tetapi sebarannya sangat lebar di setiap level budget (tingkat kerugian 14% untuk budget di bawah $10M vs 17% di atasnya; kerugian terbesar semuanya berada pada rentang budget $50M+).

![Budget vs ROI](images/eda/budget_vs_roi.png)

| Kuartil budget | Film | Rentang budget | Median profit | Median multiple revenue | Tingkat kerugian |
|---|---|---|---|---|---|
| Q1 (terendah) | 241 | $0,01M-$8M | $8,7M | 5,2x | 14% |
| Q2 | 258 | $8,2M-$25M | $31,6M | 3,0x | 19% |
| Q3 | 215 | $26M-$54M | $69,2M | 2,8x | 16% |
| Q4 (tertinggi) | 237 | $55M-$380M | $130,9M | 2,5x | 15% |

**Diminishing returns:** elastisitas log-log revenue terhadap budget adalah **0,77 (CI bootstrap 95% 0,70-0,84)**, jelas di bawah 1. Profit absolut naik seiring budget, tetapi return per dolar turun (Spearman budget vs ROI multiple: rho = -0,24).

### 6.6 Gambaran korelasi

![Heatmap korelasi](images/eda/correlation_heatmap.png)

Budget, revenue, dan profit bergerak bersama. Median rating MovieLens hampir tidak berkorelasi dengan variabel finansial mana pun, sedangkan rata-rata vote TMDB berkorelasi dengan runtime (rho = 0,32) dan negatif dengan budget (rho = -0,32).

### 6.7 Popularity vs profit (eksploratif)

![Popularity vs Profit](images/eda/popularity_vs_profit.png)

Popularity TMDB berasosiasi sedang dengan profit (rho = 0,49), tetapi ia adalah **snapshot setelah rilis**, sehingga mencerminkan keberhasilan, bukan memprediksinya.

### 6.8 Pola deskriptif lain

- **Profit terkonsentrasi:** 10% film teratas (95 film) menghasilkan **47%** dari seluruh profit positif.
- **Film franchise** (yang tergabung dalam sebuah collection, 32% sampel) memiliki median profit **$112M vs $21M** untuk film mandiri dan median multiple revenue 4,7x vs 2,5x, dengan budget yang hanya sedikit lebih tinggi (median $30M vs $22M).
- Film dengan profit tertinggi: *Titanic* ($1,65B), *The Lord of the Rings: The Return of the King* ($1,02B), *Pirates of the Caribbean: Dead Man's Chest* ($866M).

## 7. Statistical Hypothesis Testing

**Metode.** Variabel sangat tidak normal (Shapiro-Wilk p < 0,001 untuk semuanya; skewness profit 3,2; median rating hanya punya 16 nilai berbeda), sehingga digunakan **korelasi rank Spearman**, ditambah uji **Mann-Whitney U** untuk pertanyaan dua kelompok. alpha = 0,05, dua sisi. Confidence interval adalah interval persentil bootstrap (5.000 resampel, seed 42). Karena lima uji dijalankan, p-value disesuaikan dengan prosedur **Holm**. Observasi diperlakukan independen, yang hanya mendekati kenyataan (sekuel, rater yang sama).

| | H0 | H1 |
|---|---|---|
| H1 | Tidak ada hubungan monotonik antara runtime dan profit | Ada hubungan monotonik |
| H2 | Tidak ada hubungan monotonik antara runtime dan rating penonton | Ada hubungan monotonik |
| H3 | Tidak ada hubungan monotonik antara rating penonton dan profit | Ada hubungan monotonik |
| H4 | Tidak ada hubungan monotonik antara budget dan profit | Ada hubungan monotonik |
| H5 | Distribusi profit film berating >= 4,0 dan < 4,0 sama | Keduanya berbeda |

| Uji | n | Statistik | 95% CI | p (mentah) | p (Holm) | Ukuran efek | Keputusan |
|---|---|---|---|---|---|---|---|
| H1 Runtime ~ Profit | 951 | rho = 0,236 | [0,172; 0,297] | 1,8e-13 | 7,3e-13 | kecil (rho^2 = 0,056) | **Reject H0** |
| H2 Runtime ~ Rating | 581 | rho = -0,044 | [-0,124; 0,036] | 0,288 | 0,616 | diabaikan | Fail to reject H0 |
| H3 Rating ~ Profit | 581 | rho = -0,045 | [-0,127; 0,034] | 0,277 | 0,616 | diabaikan | Fail to reject H0 |
| H4 Budget ~ Profit | 951 | rho = 0,410 | [0,351; 0,467] | 6,5e-40 | 3,3e-39 | sedang (rho^2 = 0,168) | **Reject H0** |
| H5 Profit: rating >= 4 vs < 4 (Mann-Whitney) | 581 | U = 39.182 | CLES [0,423; 0,516] | 0,205 | 0,616 | rank-biserial r = -0,061, CLES = 0,469 | Fail to reject H0 |

(Median grup H5: $40,2M untuk rating >= 4,0, n = 260, vs $49,2M untuk rating < 4,0, n = 321.)

**Interpretasi keputusan**
- **H1 (reject):** asosiasi positif yang jelas secara statistik tetapi *kecil*; runtime menjelaskan sekitar 6% varians rank dan sebagian besar mencerminkan budget (produksi besar cenderung lebih panjang). Pada sampel lebih luas berisi 5.302 film, korelasinya lebih lemah (rho = 0,15).
- **H4 (reject):** asosiasi positif *sedang*. Sebagian bersifat mekanis karena budget dikurangkan di dalam profit; budget vs revenue (tanpa keterkaitan mekanis) menghasilkan rho = 0,70 dan sampel yang lebih luas menghasilkan rho = 0,31.
- **H2, H3, H5 (fail to reject):** data tidak menunjukkan bukti adanya hubungan. Ini **tidak** membuktikan bahwa hubungan tersebut tidak ada. Dengan n yang tersedia, korelasi sekitar |rho| >= 0,12 (n = 581) akan terdeteksi dengan power 80%, sehingga hanya efek yang lebih kecil yang masih mungkin; confidence interval mengecualikan nilai di luar kira-kira |rho| = 0,13.
- **Signifikansi statistik vs praktis:** H1 sangat signifikan tetapi kecil; p-value saja tidak boleh menentukan keputusan. Tidak satu pun hasil ini bersifat kausal.

**Uji robustness** (Spearman rho dengan CI 95%)
- Ambang jumlah rating: H2 rho = 0,005 (semua film, n = 951), -0,044 (>= 5 rating), -0,071 (>= 10 rating, n = 422); H3 rho = -0,046, -0,045, -0,034. Semuanya mendekati nol.
- Menggunakan **rata-rata vote TMDB** (>= 100 vote, n = 851) sebagai pengganti MovieLens: rating vs profit rho = -0,001 (konsisten), tetapi **runtime vs rating rho = 0,30** (berbeda dari MovieLens). Kedua sumber rating mengukur audiens yang berbeda, sehingga pertanyaan hubungan runtime dengan kepuasan penonton tidak punya jawaban yang kokoh di sini.
- Menghapus filter kewajaran $1.000 tidak mengubah H1 (rho = 0,237).

## 8. Key Business Insights

**Didukung bukti statistik**

| # | Pertanyaan bisnis | Temuan | Bukti statistik | Interpretasi |
|---|---|---|---|---|
| 1 | Apakah film lebih panjang menghasilkan lebih banyak profit? | Hubungan positif lemah | H1 rho = 0,24 [0,17; 0,30], Holm p < 1e-12; 0,15 pada sampel luas | Film panjang umumnya produksi yang lebih besar, belum tentu investasi yang lebih baik |
| 2 | Apakah film berating tinggi menghasilkan lebih banyak profit? | Tidak ada hubungan yang terdeteksi | H3 rho = -0,05 [-0,13; 0,03]; H5 CLES = 0,47; stabil pada berbagai ambang dan rating TMDB | Rating penonton dan kesuksesan box office sebagian besar terpisah pada sampel ini |
| 3 | Apakah budget besar membuahkan hasil? | Profit absolut lebih besar, return per dolar lebih rendah | H4 rho = 0,41; elastisitas revenue 0,77 [0,70; 0,84]; median multiple revenue 5,2x -> 2,5x | Diminishing returns secara proporsional; 15% film pada kuartil budget teratas tetap merugi |

**Pola deskriptif dan eksploratif (tanpa uji inferensi)**

4. Profit sangat terkonsentrasi: 10% film teratas = 47% dari seluruh profit positif; rata-rata profit lebih dari dua kali median; 16% film merugi. Ini bisnis yang digerakkan oleh film hit dan berfluktuasi tinggi.
5. Film franchise menunjukkan median profit ($112M vs $21M) dan multiple revenue (4,7x vs 2,5x) yang jauh lebih tinggi; franchise juga merupakan film yang cukup sukses sehingga mendapat sekuel (survivorship).
6. Popularity TMDB berasosiasi kuat dengan profit (rho = 0,49) tetapi diukur setelah rilis, sehingga bukan sinyal sebelum rilis.

## 9. Business Recommendations

*Rekomendasi berikut adalah interpretasi bisnis berdasarkan asosiasi pada sampel ini; bukan klaim sebab-akibat.*

1. **Jangan menjadikan runtime sebagai tuas profit.** Perlakukan sebagai pilihan kreatif; asosiasi kecilnya dengan profit sebagian besar mencerminkan budget dan skala produksi.
2. **Evaluasi potensi komersial dan kualitas secara terpisah.** Rating tidak memprediksi profit, jadi gunakan rating sebagai indikator brand/kualitas, dan nilai pendapatan berdasarkan pasar, kekuatan franchise, dan distribusi.
3. **Bandingkan ekspektasi ROI dan risiko kerugian, bukan besar budget.** Budget lebih besar menaikkan profit absolut tetapi menurunkan return per dolar, dan film berbudget besar masih sering merugi (15% pada kuartil teratas, dengan kerugian terbesar).
4. **Berpikirlah dalam portofolio.** Dengan profit terkonsentrasi pada sedikit film, slate proyek yang terdiversifikasi (termasuk film berbudget rendah dengan median ROI 5,2x yang lebih tinggi) mengelola risiko lebih baik daripada beberapa taruhan besar.
5. **Perlakukan metrik popularity sebagai hasil, bukan prediktor**, kecuali tersedia sebelum rilis.

## 10. Machine Learning Overview

Bagian ML asli (tidak diubah) memprediksi apakah **median rating MovieLens suatu film >= 3** ("bagus" = 1) dari tiga fitur: `budget`, `popularity`, `vote_average`.

- **Model:** K-Nearest Neighbors (k = 5, MinMax-scaled; kemudian k = 7/p = 3 dan k = 3/p = 1 hasil grid search pada data tanpa scaling) dan Decision Tree default.
- **Data yang dipakai:** 125 film (87 train / 38 test, split 70/30, `random_state = 42`).
- **Evaluasi (test set, n = 38; 32 positif / 6 negatif):**

| Model | Akurasi | Kelas 0 precision / recall | Kelas 1 precision / recall |
|---|---|---|---|
| KNN (k = 5, scaled) | 0,84 | 0,50 / 0,17 | 0,86 / 0,97 |
| Decision Tree (default) | 0,76 (bervariasi 0,71-0,79 antar-run) | 0,33 / 0,50 | 0,90 / 0,81 |
| KNN (k = 7, p = 3, tanpa scaling) | 0,84 | 0,00 / 0,00 (memprediksi semua film "bagus") | 0,84 / 1,00 |
| Baseline kelas mayoritas | 0,84 | - | - |

**Keterbatasan model dan diagnostik (ditambahkan, hasil asli tidak diubah)**

- **Class imbalance:** 84% film di test set bernilai positif, sehingga baseline kelas mayoritas sudah mencapai akurasi 0,842, sama dengan KNN terbaik. Akurasi karena itu menyesatkan; balanced accuracy KNN adalah 0,57 dan `roc_auc_score`-nya (dihitung dari prediksi keras) adalah 0,57.
- **Hanya 125 dari 1.032 baris yang dipakai.** `select_columns` memanggil `dropna()` pada *semua* kolom, yang menghapus film dengan `belongs_to_collection` kosong (706 kosong), `homepage` (698), atau `tagline` (101). Film yang tersisa adalah film bertipe franchise yang punya website, bukan sampel acak.
- **Konstruksi sampel:** `new_df` mempertahankan `profit > 0` (definisi asli), yang mencakup 176 baris dengan `budget = 0` sehingga "profit" hanya sama dengan revenue.
- **Cross-validation pada seluruh 1.032 baris** (stratified 5-fold, scaling di dalam pipeline): baseline mayoritas akurasi 0,845 / balanced accuracy 0,50; KNN 0,823 / 0,497; Decision Tree 0,734 / 0,500. Tidak ada model yang mengalahkan tebakan acak pada balanced accuracy.
- **Tidak ada target leakage yang terdeteksi:** korelasi antara `vote_average` dan rating yang dipakai untuk target sekitar 0 (rho = -0,002). Fitur-fiturnya memang tidak informatif untuk target ini.
- **Inkonsistensi pada notebook asli** (didokumentasikan, tidak diperbaiki diam-diam): `GridSearchCV(scoring=f1_score)` mengoper fungsi, bukan scorer, sehingga semua skor `NaN` (eksekusi terkoreksi dengan `scoring="f1_macro"` memilih k = 3, p = 1 yang sama dengan CV macro-F1 = 0,49); kurva "ROC" memakai `fpr = 1 - recall` (itu false-negative rate); Decision Tree tanpa `random_state`; dua sel rusak (loop `for` kosong dan typo `pd.DataFrane`) dinonaktifkan dengan penanda yang terlihat.

Hasil ML sebaiknya dibaca sebagai **tidak ada kemampuan prediksi di luar menebak kelas mayoritas**.

## 11. Keterbatasan

- **Data finansial yang hilang:** hanya 11,8% record memiliki budget dan revenue sekaligus; analisis mencakup 951 film arus utama berbahasa Inggris (1925-2014) dan tidak dapat digeneralisasi ke film independen, non-Inggris, atau berbudget rendah.
- **Selection bias:** film dengan data finansial lebih panjang, lebih populer, dan lebih baru dibanding yang tidak; sampel ML dibatasi lebih jauh pada film dengan `profit > 0`.
- **USD nominal, tidak disesuaikan inflasi;** efek tahun rilis, genre, distribusi, biaya pemasaran, dan waktu rilis tidak dikendalikan.
- **Definisi profit:** `revenue - budget` mengabaikan biaya pemasaran, distribusi, dan pembagian pendapatan, dan revenue TMDB belum tentu merupakan pendapatan kotor di seluruh dunia.
- **Rating:** MovieLens `ratings_small` adalah sampel kecil (671 pengguna); median rating sebuah film bisa bertumpu pada sangat sedikit rating (median 7 per film pada sampel analisis), sehingga rating hanya dipakai untuk film dengan >= 5 rating. Rating MovieLens dan TMDB berbeda hasil untuk runtime.
- **Statistik:** korelasi bukan kausalitas; independensi hanya mendekati (sekuel, rater yang sama); uji yang tidak signifikan tidak membuktikan tidak adanya efek; budget dan profit terkait secara mekanis.
- **n yang berbeda antar-analisis** (951 vs 581) mencerminkan filter jumlah rating.

## 12. Kesimpulan

Pada sampel film arus utama ini, **budget adalah korelat profit terkuat** (rho = 0,41), tetapi disertai diminishing returns per dolar dan tidak melindungi dari kerugian. **Runtime hanya memiliki asosiasi kecil dengan profit**, dan **rating penonton tidak menunjukkan hubungan yang terdeteksi dengan profitabilitas maupun runtime**: sebuah film bisa disukai namun merugi, atau berating buruk namun menghasilkan ratusan juta dolar. Profit terkonsentrasi pada sebagian kecil film hit, sehingga pemikiran portofolio dan penilaian risiko lebih penting daripada tuas produksi tunggal mana pun. Model klasifikasi tidak melampaui baseline kelas mayoritas, terutama karena class imbalance, sampel latih yang kecil dan bias, serta fitur yang kurang informatif. Seluruh temuan adalah asosiasi deskriptif pada sampel yang selektif dan sebaiknya menjadi dasar investigasi lanjutan, bukan bukti sebab-akibat.

## 13. Cara Mereproduksi

```text
movie-industry-analysis/
├── Movie_analyst.ipynb
├── README.md
├── requirements.txt
├── datasets/
│   ├── movies_metadata.csv
│   └── ratings_small.csv
└── images/eda/   (8 grafik PNG, dihasilkan oleh notebook)
```

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Movie_analyst.ipynb
```

Notebook juga dapat dijalankan di Google Colab (jalur mount Drive yang asli dipertahankan). Perhatikan bahwa Decision Tree asli tidak memiliki `random_state`, sehingga metrik test-nya dapat sedikit berbeda antar-run.
