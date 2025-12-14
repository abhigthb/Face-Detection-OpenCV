# faces.py

import cv2
import numpy as np

# --- 1. Load the pre-trained classifier for face detection ---
# The Haar Cascade classifier is used here. 
# Make sure 'haarcascade_frontalface_default.xml' is in the same directory.
FACE_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Check if the classifier loaded successfully
if face_cascade.empty():
    print(f"Error: Could not load cascade classifier from {FACE_CASCADE_PATH}")
    exit()

# --- 2. Initialize video capture from the default webcam (index 0) ---
cap = cv2.VideoCapture(0)

# Check if the webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Face Detector Initialized. Press 'q' to exit.")

while True:
    # Read frame by frame
    ret, frame = cap.read()

    # If frame is read correctly, ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # --- 3. Pre-process the frame for detection ---
    # Convert the frame to grayscale for faster processing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Optional: You can resize the frame to speed up detection on low-power devices
    # smaller_frame = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
    
    # --- 4. Perform Face Detection ---
    # The detectMultiScale function is the core of the algorithm
    # Args: image, scaleFactor, minNeighbors
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # --- 5. Draw bounding boxes around the detected faces ---
    # (x, y) is the top-left corner, w is width, h is height
    for (x, y, w, h) in faces:
        # Draw a rectangle (BGR color: Blue, Green, Red)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Optional: Add text label
        cv2.putText(
            frame, 
            'Face Detected', 
            (x, y - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (255, 0, 0), 
            2
        )

    # --- 6. Display the resulting frame ---
    cv2.imshow('Real-Time Face Detector', frame)
    # 

    # --- 7. Exit loop when 'q' is pressed ---
    if cv2.waitKey(1) == ord('q'):
        break

# --- 8. Release the capture and destroy all windows ---
cap.release()
cv2.destroyAllWindows()