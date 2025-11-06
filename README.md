# Emotion Recognition from Speech

A machine learning project that classifies emotions from speech audio using MFCC features and deep learning models.

## Overview

This project processes audio files to extract MFCC (Mel-Frequency Cepstral Coefficients) features and trains machine learning models to recognize emotions in speech. It supports deep learning (CNN+LSTM) approach.

## Features

- **Audio Feature Extraction**: MFCC feature extraction with padding/truncation
- **Multiple Models**: CNN+LSTM implementations
- **Data Processing**: Automated audio file processing and feature generation
- **Performance Evaluation**: Comprehensive model evaluation with confusion matrices

## Dataset

The project uses the TESS (Toronto Emotional Speech Set) dataset:
- Download using `get_kagglehub_datasets.py`
- Contains emotional speech samples from different speakers
- Emotions: angry, disgust, fear, happy, neutral, pleasant surprise, sad

## Setup

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Set up environment variables in `.env`:
```
emotion_prediction=path/to/your/tess/dataset
```

3. Download the dataset:
```bash
python get_kagglehub_datasets.py
```

## Usage

### 1. Prepare Dataset
Create a CSV file listing your audio files:
```bash
cd preparations
python wav_dataset_creator.py
```

### 2. Extract Features
Process audio files and extract MFCC features:
```bash
python features_extractor.py
```
This creates `processed_features.csv` with extracted features.

### 3. Train Model

**CNN+LSTM Model:**
```bash
python training_cnn.py
```

## Project Structure

```
Project_Emotions/
├── preparations/
│   └── wav_dataset_creator.py    # Create dataset CSV
├── features_extractor.py                      # Feature extraction
├── training_svm.py             # SVM model training
├── training_cnn.py             # CNN+LSTM model training
├── get_kagglehub_datasets.py   # Dataset downloader
└── requirements.txt            # Dependencies
```

## Model Architecture

### CNN+LSTM Model
- 1D Convolutional layers for feature extraction
- LSTM layer for temporal modeling
- Dropout and BatchNormalization for regularization
- Softmax output for multi-class classification

## Feature Extraction

- **MFCC Features**: 40 coefficients per frame
- **Sequence Length**: Fixed at 175 time frames
- **Padding/Truncation**: Ensures consistent input size

## Performance Metrics

Both models provide:
- Accuracy scores
- Classification reports (precision, recall, F1-score)
- Confusion matrices
- Per-emotion performance analysis

## File Formats

- **Input**: WAV audio files
- **Features**: 2D arrays (40 MFCC × 175 time frames)
- **Labels**: Emotion categories extracted from filenames