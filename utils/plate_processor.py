import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
import re
from datetime import datetime
import os

class PlateProcessor:
    def __init__(self, model_path, ocr_languages=['en']):
        self.last_seen = {}

        self.model = YOLO(model_path)
        self.model.fuse()
        self.reader = easyocr.Reader(ocr_languages, gpu=False)
        
    def save_detection_results(self, image_path, detections, output_dir='saved_results'):
        import json
        from datetime import datetime
    
    # Create output directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join('static', 'uploads', output_dir, timestamp)
        os.makedirs(save_dir, exist_ok=True)
    
    # Load and annotate image
        img = cv2.imread(image_path)
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            plate_text = detection['plate']
        
        # Draw rectangle and text
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(img, plate_text, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Save annotated image
        annotated_path = os.path.join(save_dir, 'annotated_image.jpg')
        cv2.imwrite(annotated_path, img)
    
    # Save metadata as JSON
        metadata = {
        'original_image': image_path,
        'processing_time': datetime.now().isoformat(),
        'total_detections': len(detections),
        'detections': detections
    }
    
        metadata_path = os.path.join(save_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
    
    # Save individual plate crops
        plate_crops = []
        img_original = cv2.imread(image_path)
    
        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']
            plate_crop = img_original[y1:y2, x1:x2]
        
            crop_path = os.path.join(save_dir, f'plate_{i+1}_{detection["plate"]}.jpg')
            cv2.imwrite(crop_path, plate_crop)
            plate_crops.append(crop_path)
    
    # Create a summary text file
        summary_path = os.path.join(save_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"License Plate Detection Results\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Original Image: {os.path.basename(image_path)}\n")
            f.write(f"Total Detections: {len(detections)}\n\n")
        
            for i, detection in enumerate(detections, 1):
                f.write(f"Detection {i}:\n")
                f.write(f"  Plate: {detection['plate']}\n")
                f.write(f"  Confidence: {detection['confidence']:.2%}\n")
                f.write(f"  Timestamp: {detection['timestamp']}\n")
                f.write(f"  Bounding Box: {detection['bbox']}\n\n")
    
        return {
        'success': True,
        'save_directory': save_dir.replace('static/', ''),
        'annotated_image': annotated_path.replace('static/', ''),
        'metadata': metadata_path.replace('static/', ''),
        'summary': summary_path.replace('static/', ''),
        'plate_crops': [p.replace('static/', '') for p in plate_crops],
        'total_saved': len(detections)
    }
        
    def enhance_image(self, image):
        """Enhance image for better OCR results"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.medianBlur(enhanced, 3)
        
        # Sharpen
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        return sharpened
    
    def clean_plate_text(self, text):
        """Clean and format plate text"""
        # Remove unwanted characters
        text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Common plate formats (adjust based on your region)
        if len(text) >= 6:
            # Format for better readability
            if len(text) == 10:
                return f"{text[:2]}-{text[2:4]}-{text[4:]}"
            elif len(text) == 8:
                return f"{text[:2]}-{text[2:4]}-{text[4:]}"
            elif len(text) == 7:
                return f"{text[:3]}-{text[3:]}"
        
        return text
    
    def detect_plates(self, image_path, confidence_threshold=0.3):
        """Detect license plates in an image"""
        img = cv2.imread(image_path)
        if img is None:
            return None, []
        
        results = self.model(img, imgsz=320, conf=0.3, verbose=False)[0]
        detected_plates = []
        annotated_img = img.copy()
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                
                if conf > confidence_threshold:
                    plate_crop = img[y1:y2, x1:x2]
                    
                    # Enhance image for OCR
                    enhanced_crop = self.enhance_image(plate_crop)
                    
                    try:
                        # Perform OCR
                        ocr_result = self.reader.readtext(enhanced_crop, detail=0)
                        if ocr_result:
                            plate_text = ''.join(ocr_result)
                            plate_text = self.clean_plate_text(plate_text)
                            
                            if plate_text:
                                prev = self.last_seen.get(plate_text)
                                if prev:
                                    x1 = int(0.7 * prev[0] + 0.3 * x1)
                                    y1 = int(0.7 * prev[1] + 0.3 * y1)
                                    x2 = int(0.7 * prev[2] + 0.3 * x2)
                                    y2 = int(0.7 * prev[3] + 0.3 * y2)

                                self.last_seen[plate_text] = (x1, y1, x2, y2)

                                detected_plates.append({
    'plate': plate_text,
    'confidence': conf,
    'bbox': [x1, y1, x2, y2]
})

                                
                                # Draw bounding box and text
                                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                                cv2.putText(annotated_img, plate_text, (x1, y1 - 10),
                                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    except Exception as e:
                        print(f"OCR Error: {e}")
        
        # Save annotated image
        output_path = os.path.join('static', 'uploads', 'processed', 
                                  f"processed_{os.path.basename(image_path)}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, annotated_img)
        
        return output_path.replace('static/', ''), detected_plates
    
    def process_video_frame(self, frame):
        """Process a single video frame"""
        results = self.model(frame, imgsz=320, conf=0.3, verbose=False)[0]

        detected_plates = []
        annotated_frame = frame.copy()
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                
                if conf > 0.3:
                    plate_crop = frame[y1:y2, x1:x2]
                    enhanced_crop = self.enhance_image(plate_crop)
                    
                    try:
                        if conf > 0.5:  # 🔥 OCR only when confidence is high
                            ocr_result = self.reader.readtext(enhanced_crop, detail=0)
                        else:
                            continue
                        if ocr_result:
                            plate_text = ''.join(ocr_result)
                            plate_text = self.clean_plate_text(plate_text)
                            
                            if plate_text:
                                detected_plates.append({
                                    'plate': plate_text,
                                    'confidence': conf,
                                    'bbox': [x1, y1, x2, y2]
                                })
                                label = f"{plate_text} ({conf:.2f})"
                                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                # Draw on frame
                                color = (0, 255, 0) if conf > 0.7 else (0, 165, 255)
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

                                cv2.putText(
    annotated_frame,
    label,
    (x1 + 3, y1 - 5),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 0, 0),
    2
)
                    except:
                        pass
        
        return annotated_frame, detected_plates
    
    def draw_cached_boxes(self, frame, boxes):
        annotated = frame.copy()
        for plate in boxes:
            x1, y1, x2, y2 = plate['bbox']
            text = plate['plate']

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
            annotated, text, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        return annotated
    
    