# SleepSense-AI: Sleep Apnea Detection using Physiological Signals

SleepSense-AI is a machine learning pipeline designed to detect **breathing irregularities during sleep**, such as **Apnea** and **Hypopnea**, using physiological signals recorded during overnight sleep studies.

The project processes raw physiological signals, performs signal filtering and window segmentation, generates a labeled dataset, and trains a **1D Convolutional Neural Network (CNN)** to classify breathing events.

---

# Overview

Sleep disorders such as **sleep apnea** can significantly impact health. Detecting abnormal breathing patterns during sleep can help in early diagnosis and treatment.

This project analyzes physiological signals recorded during sleep, including:

* **Nasal Airflow**
* **Thoracic Movement**
* **SpO₂ (Oxygen Saturation)**

Using signal processing and deep learning techniques, the system automatically detects abnormal breathing patterns.

---

# Dataset

The raw dataset is large and therefore not stored directly in this repository.

You can download it from Kaggle:

**Dataset Link:**
(Add your Kaggle dataset link here)

After downloading, extract the dataset so the project structure looks like:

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
│
├── scripts
├── models
```

---

# Physiological Signals

Each participant recording contains approximately **8 hours of sleep data**.

### Nasal Airflow

* Sampling rate: **32 Hz**
* Measures airflow through the nasal passage.

### Thoracic Movement

* Sampling rate: **32 Hz**
* Measures chest expansion during breathing.

### SpO₂ (Oxygen Saturation)

* Sampling rate: **4 Hz**
* Indicates blood oxygen levels.

Additional files include:

* **Flow Events** → annotated breathing irregularities
* **Sleep Profile** → sleep stage information

---

# Project Pipeline

The project consists of three main stages:

1. **Visualization of physiological signals**
2. **Signal preprocessing and dataset creation**
3. **Model training and evaluation**

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Saumya-Mishra-536/SleepSense-AI.git
cd SleepSense-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Visualization

Generate a PDF visualization for a participant:

```bash
python scripts/vis.py -name "Data/AP01"
```

Output:

```
Visualizations/AP01_visualization.pdf
```

The visualization includes:

* Nasal airflow signal
* Thoracic movement signal
* SpO₂ signal
* Sleep hypnogram
* Highlighted breathing events

---

# Dataset Creation

Convert the raw physiological signals into labeled windows.

```bash
python scripts/create_dataset.py -in_dir "Data" -out_dir "Dataset"
```

Processing steps:

* Apply **bandpass filtering (0.17–0.4 Hz)** to isolate breathing frequencies
* Split signals into **30-second windows**
* Use **50% overlap between windows**
* Label windows using annotated breathing events

Possible labels:

* Normal
* Hypopnea
* Obstructive Apnea

The processed dataset is saved as:

```
Dataset/breathing_dataset.csv
```

---

# Model Training

Train the CNN model using leave-one-participant-out cross validation.

```bash
python scripts/train_model.py -dataset "Dataset/breathing_dataset.pkl" -epochs 30
```

The model learns breathing patterns from physiological signals.

---

# Evaluation Strategy

The model is evaluated using **Leave-One-Participant-Out Cross Validation (LOPO-CV)**.

Procedure:

1. Train on **4 participants**
2. Test on **1 participant**
3. Repeat for all participants

This ensures the model generalizes across individuals.

---

# Evaluation Metrics

The following metrics are reported:

* **Accuracy**
* **Precision**
* **Recall**
* **Confusion Matrix**

These metrics measure the performance of the breathing event classifier.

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

* Signal names vary across participants (e.g., *Flow*, *Flow Nasal*, *Flow Signal*).
  The scripts automatically detect and handle these variations.

* Signal sampling rates:

  * Airflow → **32 Hz**
  * Thoracic movement → **32 Hz**
  * SpO₂ → **4 Hz**

* SpO₂ signals are **upsampled to 32 Hz** for CNN input.

* **Class imbalance** exists since most windows correspond to normal breathing.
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
