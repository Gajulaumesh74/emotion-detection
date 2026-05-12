import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

def detect_emotion():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    models_dir = os.path.join(project_root, 'models')
    model_path = os.path.join(models_dir, 'emotion_model.h5')
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}.")
        print("Please train the model first by running `python src/train.py`.")
        return

    print("Loading trained emotion detection model...")
    model = load_model(model_path)
    
    # Emotion labels sorted alphabetically to match ImageDataGenerator class_indices
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("Starting webcam feed... Press 'q' to quit.")
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image from webcam.")
            break
            
        # 1. Convert frame to grayscale for Haar Cascade and CNN Model input
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2. Face Detection - lowered scaleFactor and minNeighbors to make it MUCH more sensitive to finding faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        
        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        for (x, y, w, h) in faces:
            # 3. Draw bounding box around detected face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # 4. Extract region of interest (ROI) and equalize histogram for poor lighting!
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.equalizeHist(roi_gray)
            
            # 5. Preprocess ROI for CNN(Resize to 48x48 and Normalize)
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi_img = roi_gray.astype('float32') / 255.0  # Normalize to [0, 1]
            roi_img = np.expand_dims(roi_img, axis=0)     # Add batch dimension (1, 48, 48)
            roi_img = np.expand_dims(roi_img, axis=-1)    # Add channel dimension (1, 48, 48, 1)
            
            # 6. Prediction
            prediction = model.predict(roi_img, verbose=0)
            max_index = int(np.argmax(prediction))
            emotion = emotion_labels[max_index]
            
            # 7. Display Predicted Emotion text
            cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
        # Show real-time video frame
        cv2.imshow('Real-Time Facial Emotion Detection', frame)
        
        # Exit loop when 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_emotion()
