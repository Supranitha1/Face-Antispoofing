import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# Load model
@st.cache_resource
def load_liveness_model():
    return load_model("efficientnet_liveness_model.keras")

model = load_liveness_model()

# EAR function
def eye_aspect_ratio(landmarks, eye_indices):
    left = landmarks[eye_indices[0]]
    right = landmarks[eye_indices[3]]
    top = ((landmarks[eye_indices[1]][0] + landmarks[eye_indices[2]][0]) / 2,
           (landmarks[eye_indices[1]][1] + landmarks[eye_indices[2]][1]) / 2)
    bottom = ((landmarks[eye_indices[5]][0] + landmarks[eye_indices[4]][0]) / 2,
              (landmarks[eye_indices[5]][1] + landmarks[eye_indices[4]][1]) / 2)

    horiz_dist = np.linalg.norm(np.array(left) - np.array(right))
    vert_dist = np.linalg.norm(np.array(top) - np.array(bottom))
    return vert_dist / horiz_dist if horiz_dist != 0 else 0

# FaceMesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

st.set_page_config(page_title="Real-Time Liveness Detection", layout="wide")
st.title("🧠 Real vs Fake Face Detection")

img_file = st.camera_input("📷 Capture your face")

if img_file is not None:
    # Load image
    img = Image.open(img_file)
    img = np.array(img)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(img_rgb)
    label = "Unknown"
    ear_status = "Closed"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = img.shape
            landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks.landmark]

            # EAR
            left_ear = eye_aspect_ratio(landmarks, [362, 385, 387, 263, 373, 380])
            right_ear = eye_aspect_ratio(landmarks, [33, 160, 158, 133, 153, 144])
            avg_ear = (left_ear + right_ear) / 2
            ear_status = "Open" if avg_ear > 0.3 else "Closed"

            # CNN Prediction
            face_resized = cv2.resize(img, (224, 224))
            face_array = img_to_array(face_resized) / 255.0
            face_array = np.expand_dims(face_array, axis=0)
            prediction = model.predict(face_array)[0]
            score = prediction[1]
            label = "Real" if score > 0.5 else "Fake"

            # Final label
            final_label = f"{label} "
            st.markdown(f"### 🔍 Prediction: `{final_label}`")

            # Color feedback
            color = (0, 255, 0) if label == "Real" else (0, 0, 255)
            cv2.putText(img, final_label, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    st.image(img, caption="Liveness Detection Result", channels="BGR")