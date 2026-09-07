# Pneumonia Chest X-Ray Classification with GLCM and KNN

This project classifies chest X-ray images into `NORMAL` and `PNEUMONIA` using handcrafted texture features from gray-level co-occurrence matrices (GLCM) and a k-nearest neighbors classifier. The notebook downloads the `paultimothymooney/chest-xray-pneumonia` dataset through KaggleHub, reads the provided training and test folders, converts images to grayscale, resizes them to 300 × 300 pixels, extracts six GLCM properties, tunes KNN on part of the training set, and evaluates the selected model on the provided test set.

The Kaggle dataset page describes the collection as pediatric anterior-posterior chest X-rays from patients aged one to five years at Guangzhou Women and Children’s Medical Center. It also states that the dataset contains Normal and Pneumonia categories and is distributed under CC BY 4.0. The source used by the notebook is documented at https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia.

## Data used by the notebook

The notebook reads only the dataset's `train` and `test` directories. It reports 5,216 training images and 624 test images after feature extraction. The class counts recorded in the notebook are:

| Split | Normal | Pneumonia | Total |
| --- | ---: | ---: | ---: |
| Training | 1,341 | 3,875 | 5,216 |
| Test | 234 | 390 | 624 |

The class distribution is imbalanced toward pneumonia, especially in the training set. Accuracy is therefore not sufficient by itself to describe model behavior because different error rates for the two classes can be hidden by the aggregate value.

The notebook then splits the 5,216 training observations into a model-training subset and a validation subset with `test_size=0.2` and `random_state=42`. The split does not specify `stratify`, so preservation of the original class proportion is left to the random split rather than enforced by the code.

## Image preprocessing and GLCM features

Each image is loaded directly as grayscale and resized to 300 × 300 pixels using OpenCV `INTER_AREA`. No lung segmentation, histogram normalization, denoising, contrast normalization, or other image transformation is recorded before GLCM extraction.

The notebook constructs a normalized symmetric GLCM at distance 1 for four directions:

```text
0°
45°
90°
135°
```

For each image, six properties are computed and then averaged across the four directions:

```text
contrast
homogeneity
energy
correlation
dissimilarity
ASM
```

A GLCM records how often gray levels $i$ and $j$ occur at a defined spatial offset. For a normalized matrix $P(i,j)$:

```math
\sum_i \sum_j P(i,j) = 1
```

One of the extracted properties, contrast, can be written as:

```math
C = \sum_i \sum_j (i-j)^2 P(i,j)
```

where $C$ increases when larger gray-level differences occur more frequently at the selected offset. The notebook uses one distance and four angles, then reduces each property to one mean value, so every image is represented by only six numerical features.

Scikit-image documents `graycomatrix` as constructing gray-level co-occurrence matrices and `graycoprops` as deriving texture properties from them: https://scikit-image.org/docs/stable/api/skimage.feature.html. Its GLCM example also cites the original Haralick texture-feature work.

The choice of 300 × 300 pixels, distance 1, four angles, 256 gray levels, and six properties is implemented directly in the notebook, but the notebook contains no experiment establishing that these settings are preferable to other resize dimensions, offsets, quantization levels, or feature combinations. Resizing may also change local texture relationships, which matters because the features are defined from neighboring gray-level pairs.

## KNN model and tuning

The classifier is `KNeighborsClassifier`. KNN predicts a sample from nearby observations in feature space, so the selected distance metric and the relative numerical scales of the features affect which observations count as neighbors. Scikit-learn documents this behavior and the roles of `n_neighbors`, `weights`, and `metric` at https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html.

The notebook searches the following grid:

| Parameter | Values |
| --- | --- |
| `n_neighbors` | 3, 5, 7, 9, 11 |
| `metric` | Euclidean, Manhattan |
| `weights` | uniform, distance |
| cross-validation | 5 folds |
| scoring | accuracy |

The recorded selected configuration is:

```text
metric: manhattan
n_neighbors: 9
weights: uniform
```

The recorded best cross-validation accuracy is **0.8396**.

There is a material omission in this workflow: the six GLCM features are not scaled before KNN. Because KNN uses distances between feature vectors, features with larger numerical ranges can contribute more to the computed distance than features with smaller ranges. The notebook does not measure the feature scales or compare scaled and unscaled KNN, so the effect on this project cannot be quantified from the saved results. Scikit-learn's nearest-neighbor classification example explicitly scales features before distance-based KNN when their scales differ: https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html.

## Validation result

The selected KNN model is evaluated on the held-out validation subset of 1,044 training observations.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.68 | 0.76 | 0.72 | 287 |
| Pneumonia | 0.90 | 0.87 | 0.88 | 757 |
| Macro average | 0.79 | 0.81 | 0.80 | 1,044 |
| Weighted average | 0.84 | 0.84 | 0.84 | 1,044 |

Recorded validation accuracy: **0.8362**.

The validation confusion matrix is:

```text
[[217,  70],
 [101, 656]]
```

For the pneumonia class, recall can be written as:

```math
R = \frac{TP}{TP + FN}
```

Using the recorded validation matrix, pneumonia recall is based on 656 correctly classified pneumonia images and 101 pneumonia images classified as normal. For the normal class, 70 normal images are classified as pneumonia.

## Test result

The notebook then evaluates the selected KNN model on the dataset's provided test set of 624 images.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.72 | 0.47 | 0.57 | 234 |
| Pneumonia | 0.74 | 0.89 | 0.81 | 390 |
| Macro average | 0.73 | 0.68 | 0.69 | 624 |
| Weighted average | 0.73 | 0.73 | 0.72 | 624 |

Recorded test accuracy: **0.73397**.

The test confusion matrix is:

```text
[[110, 124],
 [ 42, 348]]
```

The model misses 42 pneumonia images and classifies 124 normal images as pneumonia. Pneumonia recall is therefore substantially higher than normal recall in this test set. The test accuracy is also about 10 percentage points below the validation accuracy, so the validation result should not be presented as the model's test performance.

Precision for a class is:

```math
P = \frac{TP}{TP + FP}
```

F1 combines precision and recall:

```math
F1 = 2 \frac{P R}{P + R}
```

Accuracy is:

```math
A = \frac{Correct\ Predictions}{Total\ Predictions}
```

These metrics describe agreement with the dataset labels. They do not establish clinical diagnostic safety or performance in hospitals, other age groups, other imaging systems, or independently collected populations.

## What can and cannot be concluded

The saved experiment establishes the recorded performance of one GLCM representation and a tuned KNN classifier on this specific dataset split. The test result is lower than the validation result and the class-specific errors are asymmetric: pneumonia recall is 0.89 while normal recall is 0.47. Calling the model simply "73% accurate" would hide that failure pattern.

The experiment does not compare GLCM + KNN against a simple baseline such as majority-class prediction, logistic regression on the same six features, or other feature representations under the same validation procedure. It therefore does not establish that KNN is the appropriate classifier for these features or that GLCM is preferable to other representations. The hyperparameter search establishes only the selected configuration within the tested grid.

No feature scaling experiment is present. No repeated cross-validation, confidence interval, subgroup analysis, patient-level grouping check, duplicate-image analysis, or external test set is recorded. If multiple images from the same patient exist across subsets, ordinary image-level splitting could overstate generalization, but the notebook does not contain patient identifiers needed to test that possibility. This must remain an unresolved risk rather than a claim that leakage occurred.

The dataset is pediatric, while the notebook contains no analysis showing that its results transfer to adult chest X-rays. The repository should therefore be presented as an image-classification experiment, not as a clinical pneumonia diagnostic system.

## Reproducibility

The notebook downloads the dataset with KaggleHub rather than relying on a hardcoded project-specific dataset directory. This removes one common local-path dependency, although the recorded notebook output still exposes a Windows cache path from the machine on which it was executed.

The software dependencies required by the saved workflow are listed in `requirements.txt`. Exact package versions are not fully recoverable from the import cells alone, so the requirements file lists packages without claiming that the original environment has been reconstructed exactly.

The notebook should be run from top to bottom in a clean environment before claiming full reproducibility. The dataset download also depends on KaggleHub access and on the continued availability of the referenced dataset.

## References

1. Kaggle. `Chest X-Ray Images (Pneumonia)`.  
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

2. Scikit-image. GLCM texture features and `graycomatrix` / `graycoprops` documentation.  
   https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_glcm.html

3. Haralick, R. M., Shanmugam, K., & Dinstein, I. Textural Features for Image Classification. *IEEE Transactions on Systems, Man, and Cybernetics*, 1973.  
   https://doi.org/10.1109/TSMC.1973.4309314

4. Scikit-learn. `KNeighborsClassifier`.  
   https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

5. Scikit-learn. Nearest Neighbors Classification example.  
   https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html

6. Scikit-learn. Cross-validation: evaluating estimator performance.  
   https://scikit-learn.org/stable/modules/cross_validation.html
