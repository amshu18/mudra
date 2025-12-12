Bharatanatyam Dual-Hand Mudra Detection – README

This project implements an AI-based Bharatanatyam mudra recognition system using MediaPipe Hands, Random Forest Classification, and OpenCV.
It supports dual-hand and single-hand mudra detection using both image dataset training and real-time webcam prediction.

📁 Project Overview

The system performs the following tasks:

Extracts hand landmarks (up to 2 hands) using MediaPipe

Creates feature vectors (84 values → x,y coordinates of 21 landmarks × 2 hands)

Trains a Random Forest model on your Bharatanatyam mudra dataset

Runs live mudra prediction using your webcam

Displays detected mudra name on the video feed

The code file referenced:


main16

📦 Requirements

Install the following packages:

pip install opencv-python mediapipe scikit-learn pandas numpy joblib

📂 Dataset Structure

Your dataset must follow this format:

Dataset/
│
├── Pataka/
│     ├── img1.jpg
│     ├── img2.jpg
│     └── ...
│
├── Tripataka/
│     ├── img1.jpg
│     ├── img2.jpg
│     └── ...
│
└── Alapadma/
      ├── ...


Each folder name = mudra class label.

You can change the dataset path in:

DATASET_ROOT = r"C:\Users\asus\Desktop\Bharatanatyam-Mudra-Dataset-master\Bharatanatyam-Mudra-Dataset-master"

🧠 How the Model Works
1. Landmark Extraction

Each image is passed through MediaPipe Hands:

21 landmarks per hand

2 values per landmark → (x, y)

For 2 hands → 42 features × 2 = 84

If only one hand detected, second-hand features are filled with zeros.

2. Training the Model

The pipeline:

Label encoding of mudras

Standardization of feature vectors

Train-test split (80–20)

Random Forest Classifier (200 trees)

Outputs:

hand_model_dual.pkl

label_encoder_dual.pkl

scaler_dual.pkl

🚀 Running the Program

The script automatically:

Loads dataset

Extracts features

Trains the model

Starts webcam prediction

Run:

python main16.py


Press Q to exit webcam window.

📸 Live Prediction Mode

While running live detection:

If no hand detected → “Waiting for hands…”

If mudra recognized → “Mudra: Pataka”

The system works with:

Single hand

Dual hand

Left/right combinations

📊 Model Accuracy

After training, accuracy is printed:

Model Accuracy: 92.45%


(Accuracy varies based on dataset quality.)

🔧 File Outputs

After training, these files are saved:

File	Purpose
hand_model_dual.pkl	Trained Random Forest model
label_encoder_dual.pkl	Encodes/decodes mudra names
scaler_dual.pkl	Feature normalization
🛠 Troubleshooting
Dataset path error

If you see:

❌ DATASET PATH DOES NOT EXIST!


Fix the DATASET_ROOT variable.

No hands detected

Ensure your dataset images clearly show hands with good lighting.

📜 License

This project is for academic and research use.

👤 Author

Created for Bharatanatyam Mudra Recognition using MediaPipe & Machine Learning.
