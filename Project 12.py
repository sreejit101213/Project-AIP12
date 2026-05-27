import cv2
from deepface import DeepFace

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        
        roi_color = frame[y:y + h, x:x + w]
        
        try:
        
            analysis = DeepFace.analyze(roi_color, actions=['emotion'], enforce_detection=False)
            predicted_emotion = analysis[0]['dominant_emotion'].capitalize()
        except Exception:
            predicted_emotion = "Analyzing..."

        cv2.putText(frame, predicted_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow('Face and Emotion Detection - Press "e" to exit', frame)

    if cv2.waitKey(1) & 0xFF == ord('e'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()