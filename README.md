# Pneumonia Classification from Chest X-Rays with GLCM and SVM

This repository contains a notebook experiment for binary classification of chest X-ray images as `NORMAL` or `PNEUMONIA`. I use the public Chest X-Ray Images (Pneumonia) dataset distributed through Kaggle, which is organized into `train`, `test`, and `val` directories and traces back to pediatric chest radiographs described by Kermany et al. [1], [2]. The notebook does not use all three directories: it loads only `chest_xray/train`, extracts texture features, creates a new stratified 80:20 split, standardizes those features, and fits an RBF-kernel support vector classifier. That distinction matters because the reported numbers are results from this internal hold-out split, not from the dataset's supplied `test` directory.

The dataset itself is not stored in this repository. The notebook downloads it with `kagglehub`, and the Kaggle data page states that the underlying data are available under CC BY 4.0 attribution terms [1]. During the recorded run, the notebook loaded 1,341 normal images and 3,875 pneumonia images from the training directory, for 5,216 images in total. Those counts come directly from the saved notebook output rather than from an assumption about the full Kaggle dataset.

## From radiographs to 24 texture features

Each image is read in grayscale and resized to 300 × 300 pixels before feature extraction. I compute a gray-level co-occurrence matrix (GLCM) with a one-pixel distance at four directions: 0°, 45°, 90°, and 135°. A GLCM records how often gray-level pairs occur at a specified spatial offset; this family of texture descriptors originates from the work of Haralick, Shanmugam, and Dinstein [3], and the implementation here uses `graycomatrix` and `graycoprops` from scikit-image [4].

For every direction, the notebook extracts contrast, dissimilarity, homogeneity, energy, correlation, and angular second moment (ASM). Six properties across four directions produce 24 numerical features per radiograph. The experiment does not test whether 300 × 300 resizing, a distance of one pixel, or these four angles are optimal choices. They are part of the implemented feature definition, so the reported performance is conditional on those choices.

## Scaling and classifier

The feature matrix is split before scaling. `StandardScaler` is fitted only on the training subset and then applied to the hold-out subset, which avoids using hold-out means or standard deviations during fitting. Scikit-learn defines standardization as [5]:

```math
z = \frac{x - \mu}{\sigma}
```

where $x$ is the original feature value, $\mu$ is the mean estimated from the training data, $\sigma$ is the corresponding training standard deviation, and $z$ is the standardized value. Scaling is relevant here because the classifier uses an RBF kernel, whose distances can be dominated by features with much larger numerical scales [5].

I fit `SVC` with `kernel='rbf'`, $C=1.0$, `gamma='scale'`, and `class_weight='balanced'`. Scikit-learn implements `SVC` using libsvm and documents the RBF kernel as one of its supported kernel choices [6]. A compact form of that kernel is

```math
K(x,x') = e^{-\gamma d^2}
```

with

```math
d^2 = \sum_i (x_i - x'_i)^2
```

where $x$ and $x'$ are two standardized feature vectors, $d^2$ is their squared Euclidean distance, and $\gamma$ controls how quickly similarity decreases with distance. The notebook does not perform hyperparameter search, so these settings are the tested configuration, not an empirically established optimum.

## What the recorded evaluation says

The stratified hold-out set contains 1,044 images: 268 normal and 776 pneumonia. The saved notebook output reports an accuracy of 0.9119. A majority-class classifier that predicted pneumonia for every hold-out image would achieve $776/1044 = 0.7433$, so the tested model exceeds that simple accuracy baseline on this split. This comparison gives the accuracy a reference point; it does not establish performance on new hospitals, patient populations, acquisition protocols, or the dataset's separate test directory.

| Metric | Normal | Pneumonia | Macro average | Weighted average |
|---|---:|---:|---:|---:|
| Precision | 0.77 | 0.98 | 0.87 | 0.93 |
| Recall | 0.95 | 0.90 | 0.92 | 0.91 |
| F1-score | 0.85 | 0.94 | 0.89 | 0.91 |
| Support | 268 | 776 | 1,044 | 1,044 |

Precision, recall, and F1 answer different questions, so I do not reduce the evaluation to accuracy alone. For a positive class, the standard definitions are [7]:

```math
P = \frac{TP}{TP + FP}
```

```math
R = \frac{TP}{TP + FN}
```

```math
F1 = 2\frac{PR}{P + R}
```

where $TP$, $FP$, and $FN$ denote true positives, false positives, and false negatives. In this run, pneumonia recall is 0.90, meaning the model misses some pneumonia cases in the hold-out subset even though pneumonia precision is 0.98. The normal class has lower precision at 0.77, so a substantial share of images predicted as normal are not normal relative to the other class's error pattern. These statements describe the recorded split only.

## Limits of the experiment

The largest limitation is the evaluation design. The notebook creates one random stratified split from the dataset's training directory and does not evaluate against the supplied `test` directory. It also contains no cross-validation, no hyperparameter search, no comparison against other classifiers, no confidence intervals, and no external validation. Because no patient identifier or grouping variable is retained in the feature table, patient-level separation cannot be verified from the notebook; I therefore do not assume that the hold-out observations are independent at the patient level.

The feature pipeline also commits to one image size, one GLCM distance, four directions, and six texture statistics without sensitivity analysis. A different preprocessing or texture configuration may change the feature distribution and the classifier's behavior, but that question was not tested here. The experiment saves training features to CSV and Excel during execution, yet those files are reproducible intermediate artifacts and are intentionally excluded from the repository.

This repository should be read as a machine-learning experiment, not a clinical diagnostic system. The evidence here is limited to one dataset source and one internal hold-out split; it does not support claims about clinical safety, deployment performance, or generalization across institutions.

## Running the notebook

Use Python 3 and install the packages listed in `requirements.txt`, then run `pneumonia_glcm_svm.ipynb` from top to bottom. The notebook downloads the dataset through KaggleHub, extracts GLCM features, writes the intermediate feature tables, trains the classifier, and prints the evaluation report. Exact package versions from the original run were not recorded, so the repository does not claim bit-for-bit environment reproducibility. The fixed split seed makes the data partition deterministic for the same input ordering, but library-version differences can still matter.

The repository is intentionally small:

```text
pneumonia-glcm-svm/
├── .gitignore
├── README.md
├── pneumonia_glcm_svm.ipynb
└── requirements.txt
```

## References

[1] P. Mooney, “Chest X-Ray Images (Pneumonia),” Kaggle. [Online]. Available: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

[2] D. S. Kermany et al., “Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning,” *Cell*, vol. 172, no. 5, pp. 1122–1131.e9, 2018, doi: 10.1016/j.cell.2018.02.010. [Online]. Available: https://doi.org/10.1016/j.cell.2018.02.010

[3] R. M. Haralick, K. Shanmugam, and I. Dinstein, “Textural Features for Image Classification,” *IEEE Transactions on Systems, Man, and Cybernetics*, vol. SMC-3, no. 6, pp. 610–621, Nov. 1973, doi: 10.1109/TSMC.1973.4309314. [Online]. Available: https://doi.org/10.1109/TSMC.1973.4309314

[4] scikit-image developers, “skimage.feature — graycomatrix and graycoprops,” *scikit-image documentation*. [Online]. Available: https://scikit-image.org/docs/stable/api/skimage.feature.html

[5] scikit-learn developers, “StandardScaler,” *scikit-learn documentation*. [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html

[6] scikit-learn developers, “SVC,” *scikit-learn documentation*. [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html

[7] scikit-learn developers, “classification_report,” *scikit-learn documentation*. [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
