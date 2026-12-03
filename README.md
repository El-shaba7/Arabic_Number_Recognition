<div align="center">

# 🔢 Arabic-Indic Handwritten Number Recognition

### End-to-End Multi-Digit Computer Vision & Deep Learning Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Segmentation-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

<br/>

**`٠  ١  ٢  ٣  ٤  ٥  ٦  ٧  ٨  ٩`**

*A complete real-time system that segments and recognizes multi-digit handwritten Arabic-Indic numbers from images or live camera feeds, comparing a lightweight **Custom CNN** trained from scratch against a fine-tuned **ResNet18** Transfer Learning model.*

</div>

---

## 📌 Project Overview

Reading handwritten multi-digit numbers (such as phone numbers, student IDs, or handwritten forms) requires both accurate **computer vision segmentation** and robust **deep learning classification**. This project implements an end-to-end pipeline that:

1. **Preprocesses & Segments** multi-digit handwritten images using OpenCV (`GaussianBlur`, Otsu thresholding, morphological closing, and `cv2.findContours`) sorted left-to-right.
2. **Trains & Compares Two Architectures** on the exact same combined dataset (`MADBase` + custom handwritten samples):
   - **CustomArabicCNN** (designed and trained from scratch on `28×28` grayscale digits).
   - **ResNet18** (ImageNet pre-trained backbone adapted & fine-tuned on `64×64` inputs).
3. **Deploys an Interactive Streamlit Dashboard** supporting image upload, live webcam capture, side-by-side model comparison, and embedded benchmark reports.

---

## 🏆 Model Evaluation & Comparative Results

Both models were evaluated on the exact same unseen held-out test split of **10,095 images** (`10,000` MADBase + `95` custom handwritten samples):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Parameters | Model Size | CPU Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CustomArabicCNN (Scratch)** | **99.31%** | 99.31% | 99.31% | 99.31% | `437,738` | **1.69 MB** | **1.74 ms/img** |
| **ResNet18 (Transfer Learning)** | **99.41%** | 99.41% | 99.41% | 99.41% | `11,181,642` | 42.73 MB | 14.66 ms/img |

> **Key Takeaway:** **ResNet18** achieved the highest test accuracy (**99.41%**, `+0.10%` higher), while **CustomArabicCNN** reached **99.31%** using **25× less storage (1.69 MB vs. 42.73 MB)** and running **~8× faster** on CPU—making it ideal for real-time and edge deployment.

---

## 📊 Visual Analysis & Benchmarks

### 1. Confusion Matrices (Raw Counts & Normalized %)
<p align="center">
  <img src="report/confusion_matrices_comparison.png" alt="Confusion Matrices Comparison" width="95%"/>
</p>

### 2. Efficiency Trade-off & Error Analysis
<p align="center">
  <img src="report/error_analysis_and_tradeoff.png" alt="Efficiency Tradeoff and Error Analysis" width="95%"/>
</p>

### 3. Training & Validation Convergence Curves
| CustomArabicCNN (Scratch) | ResNet18 (Transfer Learning) |
| :---: | :---: |
| ![Custom CNN Curves](report/custom_cnn_training_curves.png) | ![ResNet18 Curves](report/resnet18_training_curves.png) |

---

## 🔄 Recognition Pipeline

```text
Input Image / Camera Frame
        │
        ▼
[1. OpenCV Preprocessing]  ──► Grayscale → Gaussian Blur → Otsu Inverse Threshold → Morphological Close
        │
        ▼
[2. Digit Segmentation]    ──► cv2.findContours() → Noise Filter → Left-to-Right Sort → 28×28 Square Padding
        │
        ▼
[3. PyTorch Inference]     ──► CustomArabicCNN (28×28)  OR  ResNet18 (64×64 RGB Normalized)
        │
        ▼
[4. Number Reconstruction] ──► Complete Arabic-Indic (٠–٩) & Western (0–9) Number + Confidence Scores
```

---

## 📂 Project Structure

```text
Arabic_Number_Recognition/
├── .streamlit/
│   └── config.toml                      # Dark theme configuration for Streamlit UI
├── data/
│   ├── raw_dataset/                     # Original MADBase Arabic-Indic dataset
│   ├── raw_scans/                       # Scanned sheets of custom handwritten digits
│   ├── custom_samples/                  # Cropped & labeled custom handwritten samples
│   ├── combined_dataset/                # Merged & split dataset (arabic_digits_combined.npz)
│   └── demo_images/                     # Unseen multi-digit test photos for live demo
├── models/
│   ├── custom_cnn_best.pth              # Best CustomArabicCNN weights (1.69 MB)
│   └── resnet18_best.pth                # Best fine-tuned ResNet18 weights (42.73 MB)
├── notebooks/
│   ├── 01_dataset_preparation.ipynb     # Data loading, custom sample merging & splitting
│   ├── 02_train_custom_cnn.ipynb        # CustomArabicCNN training & validation curves
│   ├── 03_train_transfer_model.ipynb    # ResNet18 transfer learning & fine-tuning
│   └── 04_evaluation_comparison.ipynb   # Test metrics, confusion matrices & error analysis
├── report/
│   ├── model_comparison_metrics.csv     # Exported benchmark metrics table
│   ├── custom_cnn_training_curves.png
│   ├── resnet18_training_curves.png
│   ├── confusion_matrices_comparison.png
│   └── error_analysis_and_tradeoff.png
├── src/
│   ├── __init__.py
│   ├── architectures.py                 # CustomArabicCNN & ResNet18 definitions
│   ├── preprocessing.py                 # Image cleaning & formatting utilities
│   └── segmentation.py                  # OpenCV multi-digit contour segmentation
├── app.py                               # Interactive Streamlit web application
├── requirements.txt                     # Python dependencies
└── README.md
```

---

## 🚀 Installation & How to Run

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Core libraries: `torch`, `torchvision`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `streamlit`)*

### 3. Launch the Interactive Web Application
```bash
streamlit run app.py
```
Then open **`http://localhost:8501`** in your browser to:
- Upload a handwritten number image or capture one live using your camera.
- Switch between **CustomArabicCNN**, **ResNet18**, or **Compare Both Models (Side-by-Side)**.
- Adjust OpenCV noise filtering & padding sliders in real time.
- Inspect the benchmark reports and training curves directly inside the app.

---

## 🧪 Reproducing the Experiments

Run the Jupyter notebooks inside `notebooks/` in sequential order:
1. `01_dataset_preparation.ipynb` — Merges MADBase with custom handwritten digits and exports train/val/test splits.
2. `02_train_custom_cnn.ipynb` — Trains `CustomArabicCNN` and saves `models/custom_cnn_best.pth`.
3. `03_train_transfer_model.ipynb` — Fine-tunes pre-trained `ResNet18` and saves `models/resnet18_best.pth`.
4. `04_evaluation_comparison.ipynb` — Evaluates both checkpoints on the unseen test set and generates all tables and figures in `report/`.

---

## 📚 Dataset & Credits

- **Base Dataset:** [MADBase (Modified Arabic Handwritten Digits Database)](https://datacenter.aucegypt.edu/shazeem/) — 60,000 training and 10,000 testing images of handwritten Arabic-Indic digits (`٠–٩`).
- **Pre-trained Backbone:** `ResNet18` (ImageNet weights) via `torchvision.models`.