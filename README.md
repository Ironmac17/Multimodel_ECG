Multimodal Stress and Emotion Detection
=======================================

### Weighted Fusion-Based Machine Learning Framework

Overview
--------

Stress and emotional imbalance significantly affect mental health, productivity, and overall well-being. Most existing systems rely on a single data source such as ECG or text, which limits robustness in real-world scenarios.

This project proposes a **multimodal machine learning framework** that integrates:

-   🫀 Physiological signals (ECG)

-   🙂 Facial expressions

-   🎤 Speech signals

-   📝 Textual data

A **weighted late-fusion strategy** combines predictions from all modalities to improve reliability and robustness across diverse conditions.

* * * * *

Key Highlights
--------------

-   Independent modality-specific models

-   Probability-level weighted late fusion

-   Evaluated on 4 benchmark datasets

-   Achieved **84.03% multimodal accuracy**

-   ECG unimodal accuracy: **90.33%**

* * * * *

Datasets Used
-------------

| Modality | Dataset | Purpose |
| --- | --- | --- |
| ECG | WESAD | Physiological stress detection |
| Face | FER-2013 | Facial emotion recognition |
| Voice | RAVDESS | Speech-based emotion recognition |
| Text | Dreaddit | Text-based stress detection |

Each dataset was processed independently before fusion.

* * * * *

System Architecture
-------------------

The framework follows a **modular design**:

1.  Preprocessing (modality-specific)

2.  Feature extraction

3.  Modality-specific classification

4.  Probability output

5.  Weighted late fusion

### Fusion Formula

```bash
P(fusion)=  0.40 × P(ECG) + 0.30 × P(Text) +
            0.20 × P(Face) + 0.10 × P(Voice)
```


ECG receives higher weight due to its strong physiological correlation with stress.

* * * * *

Modality-Wise Pipeline
----------------------

### 1\. ECG (WESAD)

-   Bandpass filtering (0.5--40 Hz)

-   R-peak detection

-   HRV feature extraction (HRV, RMSSD, SDNN)

-   SMOTE for imbalance handling

-   Models: Random Forest, XGBoost, MLP

-   Best Model: Random Forest

**Accuracy: 90.33%**

* * * * *

### 2\. Facial Expression (FER-2013)

-   Resize to 96×96

-   Data augmentation (flip, zoom, rotation)

-   Feature extraction via MobileNetV2

-   MLP classifier

**Accuracy: 89.39%**

* * * * *

### 3\. Speech Emotion (RAVDESS)

-   Downsample to 16 kHz

-   Silence removal

-   Feature extraction:

    -   MFCC

    -   Chroma

    -   Spectral Contrast

-   XGBoost / MLP classifier

**Accuracy: 73.61%**

* * * * *

### 4\. Text-Based Stress (Dreaddit)

-   Lowercasing

-   Stopword removal

-   TF-IDF / lexical features

-   Logistic Regression / XGBoost

**Accuracy: 75.53%**

* * * * *

Multimodal Fusion Results
-------------------------

| Model | Accuracy |
| --- | --- |
| ECG | 90.33% |
| Face | 89.39% |
| Text | 75.53% |
| Voice | 73.61% |
| **Fusion Model** | **84.03%** |

Although ECG alone achieves the highest raw accuracy, fusion improves:

-   Robustness

-   Stability

-   Noise tolerance

-   Real-world adaptability

* * * * *

Technologies Used
-----------------

-   Python

-   TensorFlow 2.20

-   Scikit-learn

-   XGBoost

-   Librosa

-   NumPy / Pandas

-   SMOTE

-   Pretrained CNN (MobileNetV2)

* * * * *

Evaluation Metrics
------------------

-   Accuracy

-   Precision

-   Recall

-   F1 Score

-   ROC-AUC

-   Confusion Matrix Analysis

-   10-fold Cross Validation