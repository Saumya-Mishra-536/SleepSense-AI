# Sleep Apnea Detection - SRIP 2026

This project analyzes overnight sleep data from 5 participants to detect breathing irregularities like apnea and hypopnea.

## Setup

```bash
pip install -r requirements.txt
```

## How to run

### 1. Visualization

Generate a PDF visualization for a participant:

```bash
python scripts/vis.py -name "Data/AP01"
```

This creates `Visualizations/AP01_visualization.pdf` with 4 plots:
- Nasal airflow signal with breathing events highlighted
- Thoracic movement signal with events
- SpO2 with events
- Sleep hypnogram

### 2. Dataset creation

Process all signals into labeled 30-second windows:

```bash
python scripts/create_dataset.py -in_dir "Data" -out_dir "Dataset"
```

What this does:
- Applies a bandpass filter (0.17-0.4 Hz) to isolate breathing frequencies
- Splits signals into 30s windows with 50% overlap
- Labels each window as Normal/Hypopnea/Obstructive Apnea based on event overlap

### 3. Model training

Train a 1D CNN with leave-one-participant-out cross validation:

```bash
python scripts/train_model.py -dataset "Dataset/breathing_dataset.pkl" -epochs 30
```

Reports accuracy, precision, recall and confusion matrix for each fold.

## Project structure

```
Data/           - raw participant data (AP01-AP05)
Visualizations/ - generated PDF plots
Dataset/        - processed dataset (pkl + csv)
scripts/        - vis.py, create_dataset.py, train_model.py
models/         - cnn_model.py
```

## Notes

- The data files have inconsistent naming across participants (e.g. "Flow", "Flow Nasal", "Flow Signal") - the scripts handle this automatically
- Flow and Thorac are sampled at 32Hz, SpO2 at 4Hz
- SpO2 is upsampled to 32Hz for the CNN input
- Class weights are used in training since ~80% of windows are Normal
