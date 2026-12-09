from ultralytics import YOLO
import cv2

# Load a COCO-pretrained YOLO11n model
model = YOLO("yolo11n.pt")

# Run inference with the YOLO11n model on the 'bus.jpg' image
results = model("/Users/jakubmuller/Desktop/vychozi.jpg")
results[0].show()
