import cv2
import easyocr
from ultralytics import YOLO
import matplotlib.pyplot as plt  # For displaying images locally

# Load your model (update path if needed)
model_path = "./license-plate-finetune-v1x.pt"  # Or your exact filename
model = YOLO(model_path)

# Initialize EasyOCR on CPU (add languages if needed, e.g. ['en', 'hi'])
reader = easyocr.Reader(['en'], gpu=False)

def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image not loaded – check path!")
        return
    
    results = model(img)[0]
    annotated_img = img.copy()
    detected_texts = []
    
    if len(results.boxes) > 0:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            if conf > 0.5:  # Lower to 0.3 if missing plates
                plate_crop = img[y1:y2, x1:x2]
                
                # OCR
                ocr_result = reader.readtext(plate_crop, detail=0)
                plate_text = ''.join(ocr_result).upper().replace(' ', '').replace('-', '').replace('.', '')
                detected_texts.append(plate_text)
                
                # Draw box and text
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 4)
                cv2.putText(annotated_img, plate_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    
    # Display with Matplotlib (works perfectly on Linux desktop)
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))  # Fix colors
    plt.axis('off')
    plt.title('Detected Plates')
    plt.show()
    
    # Also save result
    cv2.imwrite('output_annotated.jpg', annotated_img)
    print("Saved annotated image as 'output_annotated.jpg'")
    
    if detected_texts:
        print("Detected Plates:", ", ".join(detected_texts))
    else:
        print("No plate detected")

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        if frame_count % 2 == 0:  # Process every 2nd frame for speed
            results = model(frame)[0]
            annotated_frame = frame.copy()
            detected_texts = []
            
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                if conf > 0.5:
                    plate_crop = frame[y1:y2, x1:x2]
                    ocr_result = reader.readtext(plate_crop, detail=0)
                    plate_text = ''.join(ocr_result).upper().replace(' ', '').replace('-', '')
                    detected_texts.append(plate_text)
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(annotated_frame, plate_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            if detected_texts:
                print(f"Frame {frame_count}: Detected Plates - {', '.join(detected_texts)}")
            
            # Display frame (press 'q' to quit)
            cv2.imshow('Video - Press q to quit', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()

# Test examples
process_image('./test1.jpg')  # Your image path
# process_video('your_video.mp4')  # Uncomment for video