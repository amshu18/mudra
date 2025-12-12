import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp
import traceback
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# ================== SILENCE WARNINGS ==================
os.environ['GLOG_minloglevel'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ================== CONFIG ==================
DATASET_ROOT = r"C:\Users\asus\Desktop\Bharatanatyam-Mudra-Dataset-master\Bharatanatyam-Mudra-Dataset-master"

MODEL_FILE = "hand_model_dual.pkl"
LABEL_FILE = "label_encoder_dual.pkl"
SCALER_FILE = "scaler_dual.pkl"

FEATURE_VECTOR_SIZE = 84
SINGLE_HAND_FEATURE_SIZE = 42

mp_hands = mp.solutions.hands

print(">>> Script loaded successfully")

# ================== LANDMARK EXTRACTION ==================
def image_to_landmarks(img, hands):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    feat = []

    if not res.multi_hand_landmarks:
        return [0.0] * FEATURE_VECTOR_SIZE

    for lm in res.multi_hand_landmarks:
        for p in lm.landmark:
            feat.extend([p.x, p.y])

    if len(res.multi_hand_landmarks) == 1:
        feat.extend([0.0] * SINGLE_HAND_FEATURE_SIZE)

    feat = feat[:FEATURE_VECTOR_SIZE]
    return feat

# ================== LOAD DATASET ==================
def load_dataset(folder, hands):
    data, labels = [], []

    print("📂 Loading dataset from:", folder)

    for class_name in os.listdir(folder):
        class_dir = os.path.join(folder, class_name)
        if not os.path.isdir(class_dir):
            continue

        print("➡️ Class:", class_name)

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                img = cv2.imread(os.path.join(class_dir, fname))
                if img is None:
                    continue

                feat = image_to_landmarks(img, hands)
                if len(feat) == FEATURE_VECTOR_SIZE:
                    data.append(feat)
                    labels.append(class_name)

    if not data:
        print("❌ NO HANDS DETECTED IN ANY IMAGE!")
        return pd.DataFrame()

    df = pd.DataFrame(data, columns=[f"f{i}" for i in range(FEATURE_VECTOR_SIZE)])
    df["label"] = labels

    print("✅ Dataset Loaded:", df.shape)
    return df

# ================== TRAIN MODEL ==================
def train_model(df):
    print("🎯 Training started...")

    X = df.drop("label", axis=1).values
    y = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"✅ Model Accuracy: {acc * 100:.2f}%")

    joblib.dump(model, MODEL_FILE)
    joblib.dump(le, LABEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    print("💾 Model saved successfully")

# ================== LIVE PREDICTION ==================
def live_webcam_prediction():
    print("🎥 Starting Webcam...")

    if not os.path.exists(MODEL_FILE):
        print("❌ Train the model first!")
        return

    model = joblib.load(MODEL_FILE)
    le = joblib.load(LABEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("❌ Webcam not detected!")
        return

    print("✅ Webcam running. Press Q to exit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            prediction_text = "Waiting for hands..."
            color = (0, 0, 255)

            feat = []

            if results.multi_hand_landmarks:
                for lm in results.multi_hand_landmarks:
                    for p in lm.landmark:
                        feat.extend([p.x, p.y])

                if len(results.multi_hand_landmarks) == 1:
                    feat.extend([0.0] * SINGLE_HAND_FEATURE_SIZE)

                feat = feat[:FEATURE_VECTOR_SIZE]

                try:
                    X = scaler.transform([feat])
                    pred = model.predict(X)[0]
                    label = le.inverse_transform([pred])[0]
                    prediction_text = f"Mudra: {label}"
                    color = (0, 255, 0)
                except:
                    prediction_text = "Prediction Error"

            cv2.rectangle(frame, (0, 0), (640, 50), (0, 0, 0), -1)
            cv2.putText(frame, prediction_text, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            cv2.imshow("Dual Hand Mudra Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Webcam closed")

# ================== MAIN ==================
def main():
    print("🚀 Program started")

    try:
        print("Checking Dataset Path:", DATASET_ROOT)
        if not os.path.exists(DATASET_ROOT):
            print("❌ DATASET PATH DOES NOT EXIST!")
            return

        with mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.3
        ) as hands:

            df = load_dataset(DATASET_ROOT, hands)

        if df.empty:
            print("❌ Dataset is empty. Fix images and try again.")
            return

        train_model(df)
        live_webcam_prediction()

    except Exception as e:
        print("❌ CRITICAL ERROR:", e)
        traceback.print_exc()

# ================== RUN ==================
if __name__ == "__main__":
    main()
