# Chest X-Ray GLCM Feature Selection with KNN

Repository ini berisi eksperimen klasifikasi citra X-ray dada ke dua kelas, `NORMAL` dan `PNEUMONIA`, menggunakan fitur tekstur Gray-Level Co-occurrence Matrix (GLCM) dan K-Nearest Neighbors (KNN). Dataset yang dipakai berasal dari *Chest X-Ray Images (Pneumonia)*, yang memuat citra X-ray dada pediatrik dan merujuk pada data serta studi Kermany et al. (2018). Notebook mengunduh dataset melalui Kaggle dan tidak menyimpan salinan dataset di repository.

Eksperimen yang tersedia tidak seluruhnya menerapkan metode sesuai label awalnya. Seleksi fitur yang menggunakan `SelectKBest(score_func=f_classif)` adalah seleksi univariat berbasis ANOVA F-test, bukan Correlation-based Feature Selection (CFS). Notebook RFE menghitung ranking tiga fitur menggunakan logistic regression sebagai estimator, tetapi fitur hasil RFE tidak diterapkan pada KNN berikutnya. Karena itu, hasil kedua notebook tidak boleh dibaca sebagai perbandingan valid antara CFS dan RFE.

## Data

Dataset memiliki dua kelas pada bagian training dan testing yang benar-benar digunakan notebook. Output notebook mencatat 5.216 citra training, terdiri dari 1.341 `NORMAL` dan 3.875 `PNEUMONIA`, serta 624 citra testing, terdiri dari 234 `NORMAL` dan 390 `PNEUMONIA`. Distribusi tersebut tidak seimbang, sehingga accuracy saja tidak cukup untuk membaca perilaku model per kelas.

Sumber dataset:

- Kaggle: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Kermany, D. S., et al. (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 172(5), 1122-1131.e9. https://doi.org/10.1016/j.cell.2018.02.010

Dataset tidak disertakan di repository. Hak penggunaan dan redistribusi data harus mengikuti ketentuan sumber dataset.

## Representasi citra

Setiap citra dibaca sebagai grayscale dan diubah ukurannya menjadi $300 \times 300$ piksel sebelum ekstraksi fitur. GLCM dihitung pada jarak piksel $d=1$ dan sudut $0^\circ$, $45^\circ$, $90^\circ$, serta $135^\circ$, dengan matriks simetris dan ternormalisasi.

Jika $C(i,j)$ adalah jumlah pasangan tingkat keabuan $i$ dan $j$, bentuk ternormalisasinya dapat ditulis sebagai

```math
P(i,j) =
\frac{C(i,j)}
{\sum_a \sum_b C(a,b)}
```

dengan $P(i,j)$ menyatakan proporsi pasangan tingkat keabuan setelah normalisasi. Implementasi memakai `graycomatrix` dan `graycoprops` dari scikit-image; dokumentasi resminya menjelaskan GLCM sebagai histogram pasangan nilai grayscale pada offset tertentu: https://scikit-image.org/docs/stable/api/skimage.feature.html.

Fitur yang digunakan adalah contrast, homogeneity, energy, correlation, dissimilarity, dan angular second moment (ASM). Salah satu formulasi yang relevan adalah contrast,

```math
\mathrm{contrast} =
\sum_i \sum_j (i-j)^2 P(i,j)
```

dissimilarity,

```math
\mathrm{dissimilarity} =
\sum_i \sum_j |i-j| P(i,j)
```

dan ASM,

```math
\mathrm{ASM} =
\sum_i \sum_j P(i,j)^2
```

dengan energy dihitung sebagai akar ASM,

```math
\mathrm{energy} =
\sqrt{\mathrm{ASM}}
```

Dasar historis penggunaan fitur tekstur berbasis dependensi spasial tingkat keabuan berasal dari Haralick, Shanmugam, dan Dinstein (1973): https://doi.org/10.1109/TSMC.1973.4309314.

## Eksperimen

### GLCM angle-specific features

Notebook `glcm-angle-anova-knn.ipynb` mempertahankan enam properti GLCM secara terpisah untuk empat sudut sehingga menghasilkan 24 fitur. ANOVA F-test kemudian dihitung untuk seluruh fitur dan fitur pada persentil skor ke-70 atau lebih tinggi dipertahankan. Tujuh fitur yang tercatat adalah `dissimilarity90`, `dissimilarity135`, `dissimilarity45`, `homogeneity90`, `contrast90`, `dissimilarity0`, dan `homogeneity45`.

Notebook membandingkan beberapa nilai $k$ menggunakan test set, lalu memakai hasil terbaik tersebut untuk membatasi grid tuning berikutnya. Prosedur ini membuat test set ikut memengaruhi pemilihan model. Akibatnya, final test accuracy $0.6891$ tidak dapat diperlakukan sebagai estimasi performa pada data yang benar-benar tidak pernah dipakai untuk keputusan model. Selain itu, seleksi fitur dilakukan sebelum cross-validation sehingga informasi dari fold yang seharusnya menjadi validation fold dapat memengaruhi fitur yang dipilih.

### ANOVA-selected averaged GLCM features

Notebook `glcm-anova-knn.ipynb` merata-ratakan setiap properti GLCM pada empat sudut sehingga menghasilkan enam fitur. `SelectKBest` dengan `f_classif` memilih tiga fitur dengan skor tertinggi, yaitu dissimilarity, homogeneity, dan contrast. Dokumentasi scikit-learn menyatakan bahwa `SelectKBest` memilih fitur berdasarkan skor tertinggi dan `f_classif` menghitung ANOVA F-value antara fitur dan label: https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html.

Tuning KNN dilakukan pada bagian training setelah split 80:20 dengan 5-fold cross-validation. Grid yang diuji menggunakan $k \in \{3,5,7,9,11\}$, metric Euclidean atau Manhattan, serta weights uniform atau distance. Kombinasi terbaik yang tercatat adalah Manhattan, $k=11$, dan uniform weights dengan mean cross-validation accuracy $0.8317$. Validation accuracy yang terpisah adalah $0.8113$, sedangkan test accuracy adalah $0.7260$.

Seleksi fitur tetap memiliki leakage terhadap validation split karena selector di-fit pada seluruh training dataset sebelum split 80:20. Karena preprocessing seleksi fitur tidak ditempatkan di dalam pipeline cross-validation, skor cross-validation juga tidak sepenuhnya bebas dari informasi feature-selection step. Hasil tersebut harus dibaca sebagai hasil eksperimen yang ada, bukan sebagai estimasi performa yang sudah bebas leakage.

### RFE ranking audit

Notebook `glcm-rfe-ranking-knn.ipynb` menghitung RFE dengan logistic regression dan meminta tiga fitur. Ranking yang tercatat menempatkan homogeneity, energy, dan correlation pada rank 1. Dokumentasi scikit-learn mendefinisikan RFE sebagai prosedur recursive feature elimination untuk menghasilkan ranking fitur: https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html.

Hasil RFE tidak digunakan untuk mengubah matriks fitur yang masuk ke KNN. Split, grid search, validation, dan test tetap memakai enam fitur GLCM. Karena itu, validation accuracy $0.8247$ dan test accuracy $0.7340$ adalah hasil KNN dengan seluruh enam fitur, bukan hasil KNN setelah RFE. Menyebut angka tersebut sebagai performa "KNN + RFE" akan salah secara metodologis.

## KNN dan evaluasi

KNN mengklasifikasikan observasi dari kelas tetangga terdekat. Implementasi menggunakan `KNeighborsClassifier`; dokumentasi resminya tersedia di https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html. Pencarian hyperparameter memakai `GridSearchCV`, yaitu pencarian menyeluruh pada parameter yang diberikan dengan evaluasi cross-validation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html.

Accuracy dihitung sebagai

```math
\mathrm{Accuracy} =
\frac{TP + TN}
{TP + TN + FP + FN}
```

Precision dan recall untuk suatu kelas masing-masing adalah

```math
P =
\frac{TP}
{TP + FP}
```

```math
R =
\frac{TP}
{TP + FN}
```

dan F1-score adalah

```math
F1 =
2 \frac{PR}{P+R}
```

Pada test set notebook ANOVA enam fitur, kelas `NORMAL` memiliki recall $0.47$, sedangkan kelas `PNEUMONIA` memiliki recall $0.88$. Pada notebook RFE ranking, recall test masing-masing adalah $0.48$ dan $0.88$. Perbedaan ini penting karena aggregate accuracy sekitar $0.73$ menutupi ketimpangan error antar kelas.

## Hasil yang dapat diverifikasi

| Notebook | Representasi | Feature-selection step | CV accuracy | Validation accuracy | Test accuracy |
|---|---|---|---:|---:|---:|
| `glcm-angle-anova-knn.ipynb` | 24 fitur, properti per sudut | ANOVA F-test, threshold persentil ke-70 | 0.8901 | tidak digunakan untuk keputusan akhir | 0.6891 |
| `glcm-anova-knn.ipynb` | 6 fitur, rata-rata empat sudut | ANOVA F-test, top 3 | 0.8317 | 0.8113 | 0.7260 |
| `glcm-rfe-ranking-knn.ipynb` | 6 fitur, rata-rata empat sudut | RFE hanya menghasilkan ranking | 0.8346 | 0.8247 | 0.7340 |

Angka pada baris RFE tidak mengukur keuntungan RFE karena KNN tidak memakai subset hasil RFE. Perbedaan antara $0.7260$ dan $0.7340$ juga tidak membuktikan bahwa RFE lebih baik daripada ANOVA: kedua pipeline tidak melakukan perbandingan feature-selection yang setara.

## Masalah metodologis yang belum diselesaikan

Pertama, feature selection dilakukan sebelum validation atau cross-validation pada notebook yang menggunakannya. Transformasi yang bergantung pada label seharusnya dipelajari hanya dari bagian training pada setiap fold agar validation fold tidak ikut menentukan fitur. Pipeline scikit-learn dapat digunakan untuk mengikat feature selection dan classifier dalam proses cross-validation yang sama.

Kedua, notebook angle-specific memakai test set untuk membandingkan nilai $k$ sebelum tuning. Test set seharusnya dipertahankan untuk evaluasi akhir setelah seluruh keputusan model selesai. Karena test set sudah ikut memengaruhi pemilihan, angka akhirnya optimistis atau bias dengan arah yang tidak dapat ditentukan hanya dari notebook.

Ketiga, kelas training tidak seimbang: 3.875 citra pneumonia dan 1.341 citra normal. Accuracy dapat menutupi error yang berbeda antar kelas, dan output test memang memperlihatkan recall kelas normal jauh lebih rendah daripada recall pneumonia. Evaluasi berikutnya perlu menetapkan metric utama berdasarkan konsekuensi false positive dan false negative, bukan memilih accuracy hanya karena mudah dihitung.

Keempat, tidak ada pemeriksaan di notebook untuk kemungkinan duplikasi pasien, repeated observations, atau ketergantungan lain antar citra. Dataset berbasis citra medis dapat memiliki lebih dari satu citra yang berkaitan dengan subjek yang sama; tanpa metadata pasien yang diverifikasi, independensi observasi tidak dapat diasumsikan. Repository ini tidak membuat klaim patient-level generalization.

Kelima, resize ke $300 \times 300$ dilakukan tanpa analisis apakah perubahan aspect ratio memengaruhi tekstur. Tidak ada scaling fitur sebelum KNN, padahal KNN berbasis jarak sensitif terhadap skala numerik fitur. Karena contrast, homogeneity, energy, correlation, dissimilarity, dan ASM dapat memiliki rentang berbeda, absennya scaling adalah kelemahan yang perlu diuji secara empiris.

Keenam, repository hanya mendokumentasikan eksperimen klasifikasi pada satu dataset. Hasil ini bukan bukti kesiapan klinis, bukan validasi diagnostik, dan tidak dapat digeneralisasikan ke rumah sakit, populasi usia, perangkat X-ray, atau distribusi data lain tanpa evaluasi eksternal.

## Reproduksi

Instal dependency dari `requirements.txt`, lalu jalankan notebook dari direktori `notebooks/`. Dataset diunduh saat runtime melalui Kaggle. Notebook tidak menyimpan model akhir, sehingga repository ini mereproduksi eksperimen dan output notebook, bukan menyediakan artefak inference siap pakai.

Urutan yang paling masuk akal adalah menjalankan notebook eksplorasi 24 fitur terlebih dahulu jika ingin memeriksa perbedaan sudut GLCM, kemudian notebook ANOVA enam fitur, lalu notebook RFE ranking. Urutan tersebut bukan dependency teknis; setiap notebook mengunduh dan memproses dataset secara mandiri.

## Referensi

1. Kermany, D. S., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. Cell, 172(5), 1122-1131.e9. https://doi.org/10.1016/j.cell.2018.02.010
2. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification*. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610-621. https://doi.org/10.1109/TSMC.1973.4309314
3. scikit-image. `graycomatrix` and `graycoprops` documentation. https://scikit-image.org/docs/stable/api/skimage.feature.html
4. scikit-learn. `SelectKBest` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html
5. scikit-learn. `RFE` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html
6. scikit-learn. `KNeighborsClassifier` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
7. scikit-learn. `GridSearchCV` documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html

## Merged experiments

Related experiments from earlier repositories were consolidated here. Each is preserved with its full commit history on its own branch:

- [`merged/chest-xray-pneumonia-glcm-classification`](https://github.com/BINTANNG99/chest-xray-glcm-feature-selection-knn/tree/merged/chest-xray-pneumonia-glcm-classification), formerly `BINTANNG99/chest-xray-pneumonia-glcm-classification`
- [`merged/pneumonia-glcm-knn-classification`](https://github.com/BINTANNG99/chest-xray-glcm-feature-selection-knn/tree/merged/pneumonia-glcm-knn-classification), formerly `BINTANNG99/pneumonia-glcm-knn-classification`
- [`merged/pneumonia-glcm-svm`](https://github.com/BINTANNG99/chest-xray-glcm-feature-selection-knn/tree/merged/pneumonia-glcm-svm), formerly `BINTANNG99/pneumonia-glcm-svm`
