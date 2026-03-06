# SleepSense-AI: Detection of Breathing Irregularities During Sleep

SleepSense-AI is a machine learning pipeline designed to detect **breathing irregularities during sleep**, such as **Apnea** and **Hypopnea**, using physiological signals collected during overnight sleep studies.

The system processes raw physiological signals, applies signal filtering, converts the signals into labeled time windows, and trains a **1D Convolutional Neural Network (CNN)** to classify breathing events.

---

# Overview

Sleep disorders like **sleep apnea** can significantly affect overall health. Detecting abnormal breathing patterns during sleep helps in early diagnosis and treatment.

This project analyzes physiological signals recorded overnight and automatically detects abnormal breathing patterns using signal processing and deep learning techniques.

The signals used in this project include:

* **Nasal Airflow**
* **Thoracic Movement**
* **SpO₂ (Oxygen Saturation)**

---

# Dataset

The raw data and processed dataset are too large to be stored directly in this GitHub repository.

They are hosted on Kaggle and can be downloaded from the following link:

**Kaggle Profile:**
https://www.kaggle.com/saumyamishra536

Download the dataset from Kaggle and extract it into the project directory so that the folder structure becomes:

```
SleepSense-AI
│
├── Data
│   ├── AP01
│   ├── AP02
│   ├── AP03
│   ├── AP04
│   └── AP05
│
├── Dataset
│   ├── breathing_dataset.csv
│   └── breathing_dataset.pkl
│
├── scripts
├── models
├── requirements.txt
└── README.md
```

After downloading and extracting the files, the scripts in this repository will run correctly.

---

# Physiological Signals

Each participant contains approximately **8 hours of overnight sleep recordings**.

### Nasal Airflow

* Sampling rate: **32 Hz**
* Measures airflow through the nasal passage.

### Thoracic Movement

* Sampling rate: **32 Hz**
* Measures chest movement during breathing.

### SpO₂ (Oxygen Saturation)

* Sampling rate: **4 Hz**
* Indicates oxygen levels in blood.

Additional files include:

* **Flow Events file** → annotated breathing irregularities
* **Sleep Profile file** → sleep stage information over time

---

# Project Pipeline

The project workflow consists of three main stages:

1. **Data Visualization**
2. **Signal Preprocessing and Dataset Creation**
3. **Model Training and Evaluation**

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Saumya-Mishra-536/SleepSense-AI.git
cd SleepSense-AI
```

Install required dependencies:

```bash
pip install -r requirements.txt
```

---

# Data Visualization

The visualization script helps explore the physiological signals and understand breathing patterns.

Run:

```bash
python scripts/vis.py -name "Data/AP01"
```

This generates a PDF file:

```
Visualizations/AP01_visualization.pdf
```

The PDF includes:

* Nasal airflow signal with breathing events highlighted
* Thoracic movement signal with event annotations
* SpO₂ signal with breathing events
* Sleep hypnogram showing sleep stages

---

# Signal Preprocessing and Dataset Creation

To prepare the signals for machine learning, the following preprocessing steps are applied.

Run:

```bash
python scripts/create_dataset.py -in_dir "Data" -out_dir "Dataset"
```

### Processing Steps

**1. Breathing Frequency Filtering**

Normal breathing occurs between:

```
10 – 24 breaths per minute
```

Which corresponds approximately to:

```
0.17 Hz – 0.4 Hz
```

A **bandpass filter** is applied to isolate these frequencies and remove noise.

---

**2. Window Segmentation**

Signals are split into time windows:

* Window length: **30 seconds**
* Overlap: **50%**

This generates multiple training samples from the continuous signal.

---

**3. Window Labeling**

Labels are assigned based on overlap with annotated breathing events.

Rules:

* If a window overlaps **more than 50%** with a breathing event → assign that event label.
* Otherwise → label the window as **Normal**.

Possible labels:

* Normal
* Hypopnea
* Obstructive Apnea

The resulting dataset is saved as:

```
Dataset/breathing_dataset.csv
Dataset/breathing_dataset.pkl
```

---

# Model Training

A **1D Convolutional Neural Network (CNN)** is trained to classify breathing patterns.

Run:

```bash
python scripts/train_model.py -dataset "Dataset/breathing_dataset.pkl" -epochs 30
```

The model learns patterns in physiological signals that correspond to abnormal breathing events.

---

# Evaluation Strategy

The model is evaluated using **Leave-One-Participant-Out Cross Validation (LOPO-CV)**.

Procedure:

1. Train on **4 participants**
2. Test on **1 participant**
3. Repeat for all participants

This ensures the model generalizes across different individuals.

---

# Evaluation Metrics

The following metrics are reported for each fold:

* **Accuracy**
* **Precision**
* **Recall**
* **Confusion Matrix**

These metrics help evaluate the model’s performance in detecting breathing irregularities.

---

# Project Structure

```
SleepSense-AI
│
├── scripts
│   ├── vis.py
│   ├── create_dataset.py
│   └── train_model.py
│
├── models
│   └── cnn_model.py
│
├── Dataset
│   └── breathing_dataset.csv
│
├── Visualizations
│
├── requirements.txt
├── README.md
```

---

# Implementation Notes

* Signal names vary across participants (for example: *Flow*, *Flow Nasal*, *Flow Signal*).
  The scripts automatically handle these variations.

* Sampling rates differ across signals:

  * Nasal Airflow → **32 Hz**
  * Thoracic Movement → **32 Hz**
  * SpO₂ → **4 Hz**

* SpO₂ signals are **upsampled to 32 Hz** so that all channels match the CNN input length.

* The dataset is **class imbalanced**, since most windows correspond to normal breathing.
  Class weights are used during training.

---

# Technologies Used

* Python
* NumPy
* Pandas
* SciPy
* Matplotlib
* Scikit-learn
* PyTorch

---

# Author

**Saumya Mishra**

GitHub:
https://github.com/Saumya-Mishra-536

Kaggle:
https://www.kaggle.com/saumyamishra536
