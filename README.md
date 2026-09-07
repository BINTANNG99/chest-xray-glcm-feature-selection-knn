# Chest X-Ray Pneumonia Classification with GLCM, KNN, and SVM

Repository ini memuat eksperimen klasifikasi citra X-ray dada ke dua label, `NORMAL` dan `PNEUMONIA`, dengan fitur tekstur Gray-Level Co-occurrence Matrix (GLCM). Notebook mengubah citra menjadi grayscale, me-resize setiap citra menjadi 300 × 300 piksel, mengekstrak 24 fitur GLCM, lalu menguji K-Nearest Neighbors (KNN) dan menyiapkan eksperimen Support Vector Machine (SVM). Klaim repository dibatasi pada apa yang dapat diverifikasi dari notebook; proyek ini tidak membuktikan kelayakan klinis dan tidak dapat diperlakukan sebagai alat diagnosis.

## Data yang benar-benar digunakan

Notebook mengunduh `paultimothymooney/chest-xray-pneumonia` melalui `kagglehub`. Sumber dataset tersebut merujuk pada citra X-ray dada pediatrik yang digunakan oleh Kermany et al. dalam penelitian di *Cell*; artikel asal tersedia melalui DOI [10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010). Halaman dataset yang dirujuk notebook adalah [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Deskripsi eksternal dataset juga mencatat dua kelas dan pemisahan train, test, serta validation, tetapi angka di bawah memakai hasil yang tercetak langsung di notebook, bukan menyalin metadata eksternal.

| Split yang dibaca notebook | NORMAL | PNEUMONIA | Total |
| --- | ---: | ---: | ---: |
| Train | 1,341 | 3,875 | 5,216 |
| Test | 234 | 390 | 624 |

Distribusi test tidak seimbang: 390 dari 624 citra, atau 62.5%, berlabel `PNEUMONIA`. Karena itu accuracy tidak cukup dibaca sendirian. Sebagai pembanding post-hoc, classifier trivial yang selalu memprediksi kelas mayoritas akan memperoleh accuracy 62.5% pada test set ini; baseline tersebut dihitung dari distribusi label dan tidak dijalankan sebagai model di notebook.

Notebook juga melaporkan ukuran rata-rata citra sebelum resize: train sekitar 1320.61 × 968.07 piksel dan test sekitar 1388.13 × 991.71 piksel. Nilai itu hanya rata-rata dimensi file yang berhasil dibaca oleh OpenCV. Notebook tidak memeriksa pixel spacing, perangkat akuisisi, kualitas radiograf, atau metadata klinis lain, sehingga ukuran piksel tidak boleh ditafsirkan sebagai ukuran anatomis.

## Representasi fitur

Setiap citra dibaca sebagai grayscale dan di-resize menjadi 300 × 300 piksel. GLCM kemudian dihitung pada jarak satu piksel untuk sudut $0^\circ$, $45^\circ$, $90^\circ$, dan $135^\circ$, dengan `levels=256`, `symmetric=True`, dan `normed=True`. Implementasi mengikuti `graycomatrix` dan `graycoprops` dari scikit-image; dokumentasi resminya mendefinisikan GLCM sebagai histogram pasangan nilai grayscale pada offset tertentu dan memberikan formulasi properti teksturnya: [scikit-image GLCM documentation](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycomatrix).

Dengan $P_{i,j}$ sebagai probabilitas pasangan gray level $i$ dan $j$ pada GLCM ternormalisasi, notebook memakai enam properti untuk tiap sudut. Contrast dihitung sebagai

```math
C = \sum_{i,j} P_{i,j}(i-j)^2
```

Dissimilarity dihitung sebagai

```math
D = \sum_{i,j} P_{i,j}|i-j|
```

Homogeneity dihitung sebagai

```math
H = \sum_{i,j} \frac{P_{i,j}}{1+(i-j)^2}
```

Angular Second Moment (ASM) dan energy adalah

```math
A = \sum_{i,j} P_{i,j}^2
```

```math
E = \sqrt{A}
```

Correlation menggunakan rata-rata dan simpangan baku marginal GLCM:

```math
R = \sum_{i,j} P_{i,j}
\frac{(i-\mu_i)(j-\mu_j)}
{\sqrt{\sigma_i^2 \sigma_j^2}}
```

Enam properti pada empat sudut menghasilkan 24 fitur per citra. Rumus di atas menjelaskan fungsi yang dipanggil notebook, bukan rumus baru yang ditambahkan setelah eksperimen. Definisi formal properti tersebut tersedia pada dokumentasi `graycoprops` scikit-image dan berakar pada literatur fitur tekstur GLCM, termasuk Haralick, Shanmugam, dan Dinstein (1973), DOI [10.1109/TSMC.1973.4309314](https://doi.org/10.1109/TSMC.1973.4309314).

Resize ke ukuran seragam membuat input dapat diproses dengan konfigurasi GLCM yang sama, tetapi juga mengubah skala spasial citra. Karena jarak GLCM ditetapkan satu piksel setelah resize, satu langkah piksel tidak lagi mempunyai hubungan langsung dengan skala piksel asli. Notebook tidak menguji apakah resize 300 × 300, jarak satu piksel, empat sudut tersebut, atau enam properti yang dipilih merupakan konfigurasi terbaik untuk task ini.

## KNN yang benar-benar dievaluasi

Notebook membuat validation split sebesar 20% dari train set dengan `random_state=42`. Pemisahan ini tidak memakai `stratify` dan tidak mengelompokkan data berdasarkan pasien. KNN pertama menguji $k \in \{3,5,7,9,11\}$ dengan parameter default lain; $k=5$ memperoleh validation accuracy 0.9080 dan kemudian test accuracy 0.6987. Classification report test mencatat recall 0.33 untuk `NORMAL` dan 0.92 untuk `PNEUMONIA`, dengan confusion matrix berikut.

| Aktual / Prediksi | NORMAL | PNEUMONIA |
| --- | ---: | ---: |
| NORMAL | 78 | 156 |
| PNEUMONIA | 32 | 358 |

Grid search berikutnya menguji 20 kombinasi `n_neighbors`, `metric`, dan `weights` memakai 5-fold cross-validation pada subset training. Mean CV accuracy tertinggi yang tercetak adalah 0.901963 untuk $k=9$, Manhattan distance, dan distance weighting. Estimator hasil grid search memperoleh validation accuracy 0.9080 dan test accuracy 0.6955; classification report test mencatat macro F1 0.62 dan weighted F1 0.67.

| Aktual / Prediksi | NORMAL | PNEUMONIA |
| --- | ---: | ---: |
| NORMAL | 81 | 153 |
| PNEUMONIA | 37 | 353 |

Hyperparameter search tidak meningkatkan test accuracy dibanding KNN sederhana: 0.6955 versus 0.6987. Validation accuracy 0.9080 juga berada sekitar 21.25 percentage points di atas test accuracy 0.6955. Selisih itu adalah observasi, bukan bukti tunggal overfitting; penyebabnya dapat mencakup perbedaan distribusi validation dan test, pemilihan model pada data training, karakteristik split, atau faktor lain yang belum diperiksa.

Ada masalah lain yang lebih mendasar. KNN dijalankan langsung pada 24 fitur GLCM tanpa feature scaling. KNN menentukan tetangga berdasarkan jarak, sehingga perbedaan skala antarf fitur dapat mengubah struktur tetangga dan model yang terbentuk; dokumentasi scikit-learn mendemonstrasikan efek ini secara langsung pada KNN: [Importance of Feature Scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html). Notebook belum menyediakan distribusi setiap fitur untuk mengukur seberapa besar dampaknya pada dataset ini, jadi konsekuensi numeriknya belum dapat ditentukan.

## Status eksperimen SVM

Bagian SVM tidak menghasilkan hasil evaluasi yang dapat diverifikasi. Pada urutan notebook saat ini, cell SVM mencoba memakai `X_train`, `X_val`, `y_train`, dan `y_val` sebelum variabel tersebut dibuat; output yang tersimpan adalah `NameError: name 'X_train' is not defined`. Cell grid search SVM memiliki output parsial `Fitting 3 folds for each of 480 candidates, totalling 1440 fits`, tetapi tidak menyimpan best parameters, validation metric, test metric, classification report, atau confusion matrix.

Karena itu repository ini tidak menyatakan SVM lebih baik, lebih buruk, atau setara dengan KNN. Kode memang mendefinisikan `SVC`, MinMax scaling, dan grid search, tetapi output yang tersedia tidak cukup untuk membandingkan model. Dokumentasi scikit-learn untuk implementasi SVC tersedia di [SVC](https://scikit-learn.org/stable/api/sklearn.svm.html), sedangkan perilaku exhaustive parameter search dijelaskan pada [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).

## Apa yang belum dapat disimpulkan

Hasil test KNN berada di atas majority-class accuracy baseline, tetapi margin accuracy hanya sekitar 7.05 percentage points untuk hasil grid-search KNN. Performa per kelas juga tidak seimbang: model jauh lebih sering mengenali `PNEUMONIA` daripada `NORMAL`. Angka ini tidak cukup untuk menyatakan model layak secara klinis, robust, atau dapat digeneralisasikan ke rumah sakit, perangkat X-ray, kelompok usia, atau populasi lain.

Validation split dibuat secara acak pada level observasi dan notebook tidak memeriksa identitas pasien. Jika training set mengandung lebih dari satu citra dari pasien yang sama, split semacam ini dapat menempatkan citra pasien yang sama pada training dan validation; dari notebook saja, keberadaan leakage tersebut tidak dapat dipastikan maupun disangkal. Evaluasi lanjutan seharusnya memeriksa identifier pasien, menjaga pemisahan pasien jika datanya memungkinkan, dan mempertahankan test set sebagai data yang tidak digunakan dalam pemilihan model.

Notebook juga belum menguji baseline model eksplisit, calibration, ROC-AUC, precision-recall curve, confidence interval, error analysis berbasis citra, subgroup performance, atau external validation. Tidak ada pemeriksaan apakah label, artefak citra, teks pada radiograf, posisi pasien, atau perbedaan proses akuisisi menjadi shortcut bagi classifier. Keterbatasan tersebut material karena task memakai data medis dan error antarkelas mempunyai konsekuensi yang berbeda.

## Reproducibility

Metadata notebook mencatat Python 3.12.4. Versi library tidak disimpan, sehingga `requirements.txt` hanya mencantumkan dependency yang dapat diidentifikasi dari notebook dan tidak mengunci versi; hasil yang identik tidak dapat dijamin pada environment baru. Dataset tidak disimpan di repository karena notebook mengunduhnya sendiri, dan file fitur CSV/XLSX juga tidak perlu di-version-control karena dapat dibuat kembali dari data sumber selama pipeline berjalan.

Notebook saat ini belum reproducible dari awal sampai akhir karena urutan cell SVM rusak. Hasil KNN yang tersimpan tetap dapat diaudit dari output notebook, tetapi sebuah clean run penuh memerlukan perbaikan urutan eksekusi dan pengujian ulang. Setelah perbaikan tersebut, seluruh metric harus dihasilkan ulang sebelum ada perbandingan SVM versus KNN.

## Struktur repository

```text
chest-xray-pneumonia-glcm-classification/
├── .gitignore
├── README.md
├── requirements.txt
└── notebooks/
    └── pneumonia_glcm_knn_svm.ipynb
```

Struktur dibuat kecil karena artefak utama proyek saat ini hanya notebook. Dataset diunduh saat runtime, feature export dapat dibuat ulang, dan tidak ada model tersimpan, source package terpisah, test suite, atau deployment artifact yang dapat dibuktikan dari file awal.

## Menjalankan notebook

Buat environment Python, pasang dependency dari `requirements.txt`, lalu buka notebook pada Jupyter-compatible environment. Akses Kaggle harus sudah dikonfigurasi jika proses download memerlukannya. Jalankan notebook dari kernel bersih untuk menguji reproducibility; pada versi saat ini, eksekusi akan berhenti di bagian SVM karena variabel split baru dibuat pada bagian KNN yang muncul sesudahnya.

Jangan menilai keberhasilan dari keberadaan output lama saja. Jupyter dapat menyimpan output dari state kernel yang tidak lagi sesuai dengan urutan cell saat ini, dan kondisi itu terlihat pada bagian SVM notebook ini.

## Referensi

- Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. Cell, 172(5), 1122–1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification*. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621. https://doi.org/10.1109/TSMC.1973.4309314
- scikit-image. `graycomatrix` and `graycoprops` documentation. https://scikit-image.org/docs/stable/api/skimage.feature.html
- scikit-learn. `KNeighborsClassifier` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
- scikit-learn. *Importance of Feature Scaling*. https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html
- scikit-learn. `GridSearchCV` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- Kaggle. *Chest X-Ray Images (Pneumonia)*. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
