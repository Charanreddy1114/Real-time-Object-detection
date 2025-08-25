from ultralytics import YOLO
import cv2

# Load YOLOv8 model (pretrained)
model = YOLO("yolov8n.pt")  # n = nano version, faster but less accurate

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    # Annotate frame
    annotated_frame = results[0].plot()

    # Display
    cv2.imshow("Real-time Object Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
