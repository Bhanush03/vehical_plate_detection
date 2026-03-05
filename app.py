from flask import Flask, render_template, request, jsonify, flash, redirect, url_for 
from flask_cors import CORS
from flask import Response
import os
from datetime import datetime, timedelta ,timezone
import json
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from io import BytesIO
import csv
from io import StringIO
from flask import send_file, make_response
from config import config
from database import db, Vehicle, KnownVehicle
from utils.plate_processor import PlateProcessor
from flask import send_file
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import io


app = Flask(__name__)
app.config.from_object(config)
config.init_app(app)

# Initialize extensions
db.init_app(app)
CORS(app)

# Initialize plate processor
plate_processor = None
live_video_detections = []

@app.route('/api/live-detections')
def get_live_detections():
    return jsonify(live_video_detections)


def generate_video_stream(video_path, frame_rate=2):
    """
    Streams video frames with detected plates drawn.
    DOES NOT save detections to DB.
    Saving is handled manually from frontend.
    """
    with app.app_context():
        processor = init_plate_processor()
        cap = cv2.VideoCapture(video_path)

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        detect_every_n_frames = max(1, int(fps / frame_rate))

        frame_count = 0
        last_boxes = []  # cache last detected plates

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 🔍 Run detection only every N frames
            if frame_count % detect_every_n_frames == 0:
                annotated_frame, plates = processor.process_video_frame(frame)

                # plates = [
                #   { "plate": "KA19AB1234", "confidence": 0.92, "bbox": [x1,y1,x2,y2] }
                # ]

                last_boxes = plates  # cache detections
                live_video_detections[:] = plates
            else:
                # 🔁 Reuse last detections to reduce load
                annotated_frame = processor.draw_cached_boxes(frame, last_boxes)

            # 📡 Encode frame for streaming
            success, buffer = cv2.imencode(
                ".jpg",
                annotated_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 70]
            )

            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                buffer.tobytes() +
                b"\r\n"
            )

        cap.release()

def init_plate_processor():
    """Initialize the plate processor"""
    global plate_processor
    if plate_processor is None:
        plate_processor = PlateProcessor(
            app.config['MODEL_PATH'],
            app.config['OCR_LANGUAGES']
        )
    return plate_processor

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def save_uploaded_file(file):
    """Save uploaded file and return path"""
    if file and allowed_file(file.filename):
        filename = secure_filename(f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return filepath
    return None

# Create database tables
with app.app_context():
    db.create_all()

# Routes
@app.route('/')
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/database')
def database():
    return render_template('database.html')

@app.route('/search')
def search():
    return render_template('search.html')

@app.route('/unknown-vehicles')
def unknown_vehicles():
    return render_template('unknown_vehicles.html')


@app.route('/settings')
def settings():
    return render_template('settings.html')

# API Routes
@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    with app.app_context():
        # Total detections
        total_detections = Vehicle.query.count()
        
        # Today's detections
        today = datetime.now().date()
        today_detections = Vehicle.query.filter(
            db.func.date(Vehicle.timestamp) == today
        ).count()
        
        # Known vehicles
        known_vehicles = KnownVehicle.query.count()
        
        # Success rate (vehicles with confidence > 0.7)
        successful_detections = Vehicle.query.filter(Vehicle.confidence > 0.7).count()
        success_rate = (successful_detections / total_detections * 100) if total_detections > 0 else 0
        
        # Last detection
        last_detection = Vehicle.query.order_by(Vehicle.timestamp.desc()).first()
        
        # Weekly stats
        weekly_data = []
        for i in range(7):
            date = today - timedelta(days=i)
            count = Vehicle.query.filter(
                db.func.date(Vehicle.timestamp) == date
            ).count()
            weekly_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'count': count
            })
        
        return jsonify({
            'total_detections': total_detections,
            'today_detections': today_detections,
            'known_vehicles': known_vehicles,
            'success_rate': round(success_rate, 2),
            'last_detection': last_detection.plate_number if last_detection else None,
            'last_detection_time': last_detection.timestamp.strftime('%Y-%m-%d %H:%M') if last_detection else None,
            'weekly_data': weekly_data
        })

@app.route('/api/recent-detections', methods=['GET'])
def get_recent_detections():
    """Get recent detections"""
    limit = request.args.get('limit', 10, type=int)
    
    with app.app_context():
        recent = Vehicle.query.order_by(Vehicle.timestamp.desc()).limit(limit).all()
        
        detections = []
        for detection in recent:
            # Check if vehicle is known
            known = KnownVehicle.query.filter_by(plate_number=detection.plate_number).first()
            
            detections.append({
                'id': detection.id,
                'plate_number': detection.plate_number,
                'timestamp': detection.timestamp.isoformat() if detection.timestamp else None,
                'confidence': detection.confidence,
                'image_path': detection.image_path,
                'is_known': known is not None
            })
        
        return jsonify(detections)


@app.route('/api/search', methods=['GET'])
def search_plates():
    """Search for license plates"""
    unknown_only = request.args.get('unknown_only') == 'true'
    query = request.args.get('q', '').strip()
    date_from = request.args.get('date_from')
    date_to = request.args.get('date_to')
    min_confidence = float(request.args.get('min_confidence', 0.0))
    vehicle_type = request.args.get('vehicle_type')
    
    with app.app_context():
        # Start with base query
        base_query = Vehicle.query
        
        # Apply search filters
        if query:
            base_query = base_query.filter(Vehicle.plate_number.ilike(f'%{query}%'))
        
        if date_from:
            base_query = base_query.filter(Vehicle.timestamp >= date_from)
        
        if date_to:
            base_query = base_query.filter(Vehicle.timestamp <= date_to)
        
        if min_confidence > 0:
            base_query = base_query.filter(Vehicle.confidence >= min_confidence)
        
        if vehicle_type:
            base_query = base_query.filter(Vehicle.vehicle_type == vehicle_type)
        
        # Execute query
        if unknown_only:
            base_query = base_query.filter(
    ~Vehicle.plate_number.in_(
        db.session.query(KnownVehicle.plate_number)
    )
)

        results = base_query.order_by(Vehicle.timestamp.desc()).limit(50).all()
        
        # Format results
        formatted_results = []
        for result in results:
            # Check if known vehicle
            known = KnownVehicle.query.filter_by(plate_number=result.plate_number).first()
            
            formatted_result = {
                'id': result.id,
                'plate_number': result.plate_number,
                'timestamp': result.timestamp.isoformat() if result.timestamp else None,
                'confidence': result.confidence,
                'image_path': result.image_path,
                'vehicle_type': result.vehicle_type,
                'is_known': known is not None
            }
            
            # Add owner info if known
            if known:
                formatted_result['owner_info'] = {
                    'owner_name': known.owner_name,
                    'phone': known.phone,
                    'vehicle_make': known.vehicle_make,
                    'vehicle_model': known.vehicle_model,
                    'status': known.status
                }
            
            formatted_results.append(formatted_result)
        
        return jsonify(formatted_results)


@app.route('/api/unknown-vehicles', methods=['GET'])
def get_unknown_vehicles():
    limit = request.args.get('limit', 200, type=int)

    known_subquery = db.session.query(KnownVehicle.plate_number)

    rows = (
        db.session.query(
            Vehicle.plate_number,
            db.func.max(Vehicle.timestamp).label('last_detected'),
            db.func.max(Vehicle.confidence).label('confidence')
        )
        .filter(~Vehicle.plate_number.in_(known_subquery))
        .group_by(Vehicle.plate_number)
        .order_by(db.func.max(Vehicle.timestamp).desc())
        .limit(limit)
        .all()
    )

    return jsonify([
        {
            "plate_number": r.plate_number,
            "last_detected": r.last_detected.isoformat() if r.last_detected else None,
            "confidence": r.confidence,
            "status": "Unknown"
        }
        for r in rows
    ])


@app.route('/api/quick-search/<type>', methods=['GET'])
def quick_search(type):
    """Quick search for common scenarios"""
    with app.app_context():
        today = datetime.now().date()
        
        if type == 'today':
            results = Vehicle.query.filter(
                db.func.date(Vehicle.timestamp) == today
            ).order_by(Vehicle.timestamp.desc()).limit(20).all()
        
        elif type == 'unknown':
            # Get all vehicles, then filter out known ones
            all_vehicles = Vehicle.query.order_by(Vehicle.timestamp.desc()).limit(100).all()
            known_plates = {v.plate_number for v in KnownVehicle.query.all()}
            results = [v for v in all_vehicles if v.plate_number not in known_plates][:20]
        
        elif type == 'high_confidence':
            results = Vehicle.query.filter(Vehicle.confidence >= 0.9)\
                .order_by(Vehicle.timestamp.desc()).limit(20).all()
        
        else:
            return jsonify([])
        
        # Format results
        formatted_results = []
        for result in results:
            known = KnownVehicle.query.filter_by(plate_number=result.plate_number).first()
            formatted_results.append({
                'id': result.id,
                'plate_number': result.plate_number,
                'timestamp': result.timestamp.isoformat() if result.timestamp else None,
                'confidence': result.confidence,
                'image_path': result.image_path,
                'is_known': known is not None
            })
        
        return jsonify(formatted_results)

@app.route('/api/save-detection', methods=['POST'])
def save_detection():
    data = request.get_json()

    vehicle = Vehicle(
        plate_number=data['plate_number'],
        confidence=data['confidence'],
        timestamp=datetime.fromisoformat(data['timestamp'].replace('Z', '+00:00')),
        notes='Manually saved'
    )
    db.session.add(vehicle)
    db.session.commit()

    return jsonify({'success': True})

@app.route('/api/export/search', methods=['GET'])
def export_search_results():
    """Export search results as CSV"""
    query = request.args.get('q', '')
    date_from = request.args.get('date_from')
    date_to = request.args.get('date_to')
    
    with app.app_context():
        # Build query based on parameters
        base_query = Vehicle.query
        
        if query:
            base_query = base_query.filter(Vehicle.plate_number.ilike(f'%{query}%'))
        
        if date_from:
            date_from = datetime.fromisoformat(date_from)
            base_query = base_query.filter(Vehicle.timestamp >= date_from)
        
        if date_to:
            date_to = datetime.fromisoformat(date_to)
            base_query = base_query.filter(Vehicle.timestamp <= date_to)
        
        results = base_query.order_by(Vehicle.timestamp.desc()).all()
        
        # Create CSV in memory
        output = StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            'Plate Number', 'Detection Time', 'Confidence', 'Vehicle Type',
            'Color', 'Image Path', 'Is Known Vehicle', 'Owner Name'
        ])
        
        # Write data
        for result in results:
            known = KnownVehicle.query.filter_by(plate_number=result.plate_number).first()
            
            writer.writerow([
                result.plate_number,
                result.timestamp.strftime('%Y-%m-%d %H:%M:%S') if result.timestamp else '',
                f"{result.confidence:.2%}",
                result.vehicle_type or '',
                result.color or '',
                result.image_path or '',
                'Yes' if known else 'No',
                known.owner_name if known else ''
            ])
        
        output.seek(0)
        
        # Create response
        response = make_response(output.getvalue())
        response.headers['Content-Disposition'] = f'attachment; filename=search-results-{datetime.now().strftime("%Y%m%d")}.csv'
        response.headers['Content-type'] = 'text/csv'
        
        return response

@app.route('/api/save-processed-image', methods=['POST'])
def save_processed_image():
    """Save processed image with annotations"""
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image file'})
    
    file = request.files['image']
    data = request.form
    
    # Save the annotated image
    filename = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'saved', filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file.save(filepath)
    
    # Save detection data to database
    plate_number = data.get('plate_number', '')
    confidence = float(data.get('confidence', 0))
    
    if plate_number:
        detection = Vehicle(
            plate_number=plate_number,
            confidence=confidence,
            image_path=filepath.replace('static/', ''),
            timestamp=datetime.now(timezone.utc),
            notes=data.get('notes', 'Manually saved result')
        )
        db.session.add(detection)
        db.session.commit()
    
    return jsonify({
        'success': True,
        'message': 'Result saved successfully',
        'image_path': filepath.replace('static/', '')
    })

@app.route('/api/batch-save', methods=['POST'])
def batch_save_detections():
    """Save multiple detections at once"""
    data = request.get_json()
    detections = data.get('detections', [])
    
    with app.app_context():
        saved_count = 0
        
        for detection in detections:
            # Check if already exists
            exists = Vehicle.query.filter_by(
                plate_number=detection['plate_number'],
                timestamp=datetime.fromisoformat(detection['timestamp'].replace('Z', '+00:00'))
            ).first()
            
            if not exists:
                vehicle = Vehicle(
                    plate_number=detection['plate_number'],
                    confidence=detection['confidence'],
                    timestamp=datetime.fromisoformat(detection['timestamp'].replace('Z', '+00:00')),
                    image_path=detection.get('image_path'),
                    notes='Batch saved'
                )
                db.session.add(vehicle)
                saved_count += 1
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'{saved_count} detections saved successfully'
        })



@app.route('/api/process-image', methods=['POST'])
def process_image():
    """Process uploaded image"""
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image file'})
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'})
    
    # Save uploaded file
    filepath = save_uploaded_file(file)
    if not filepath:
        return jsonify({'success': False, 'error': 'Invalid file type'})
    
    try:
        # Initialize processor
        processor = init_plate_processor()
        
        # Get processing parameters
        confidence_threshold = float(request.form.get('confidence', 0.3))
        
        # Process image
        processed_image_path, detected_plates = processor.detect_plates(
            filepath, 
            confidence_threshold
        )
        
        # Save detections to database
        for plate in detected_plates:
            if not isinstance(plate, dict):
                continue
            plate_text = plate.get('plate')
            confidence = plate.get('confidence')
            if not plate_text or confidence is None:
                continue
            ts = plate.get('timestamp')
            if not ts:
                ts = datetime.now(timezone.utc).isoformat()
                plate['timestamp'] = ts 
            vehicle = Vehicle(
                plate_number=plate['plate'],
                confidence=plate['confidence'],
                image_path=processed_image_path,
                timestamp=datetime.fromisoformat(ts)
            )
            
            # Check if known vehicle
            known = KnownVehicle.query.filter_by(plate_number=plate['plate']).first()
            if known:
                # Update known vehicle's last detected timestamp
                known.updated_at = datetime.now(timezone.utc)
        
        
        return jsonify({
            'success': True,
            'processed_image': processed_image_path,
            'detected_plates': detected_plates,
            'count': len(detected_plates)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/unknown-vehicle/<plate_number>', methods=['DELETE'])
def delete_unknown_vehicle(plate_number):
    deleted = Vehicle.query.filter_by(plate_number=plate_number).delete()
    db.session.commit()

    if deleted == 0:
        return jsonify({'error': 'Unknown vehicle not found'}), 404

    return jsonify({'success': True})

@app.route('/api/generate-report/<plate_number>')
def generate_report(plate_number):
    # Fetch known vehicle (if exists)
    known = KnownVehicle.query.filter_by(plate_number=plate_number).first()

    # Fetch recent detections
    detections = (
        Vehicle.query
        .filter_by(plate_number=plate_number)
        .order_by(Vehicle.timestamp.desc())
        .limit(10)
        .all()
    )

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # ---- Title ----
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 50, "Vehicle Detection Report")

    pdf.setFont("Helvetica", 11)
    y = height - 100

    # ---- Vehicle Info ----
    pdf.drawString(50, y, f"Plate Number: {plate_number}")
    y -= 20

    pdf.drawString(50, y, f"Owner Name: {known.owner_name if known else 'Unknown'}")
    y -= 20

    pdf.drawString(50, y, f"Phone: {known.phone if known else 'N/A'}")
    y -= 20

    if known:
        pdf.drawString(50, y, f"Vehicle: {known.vehicle_make} {known.vehicle_model}")
        y -= 20
        pdf.drawString(50, y, f"Color: {known.color}")
        y -= 20
        pdf.drawString(50, y, f"Year: {known.year}")
        y -= 30
    else:
        y -= 10

    # ---- Detection History ----
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(50, y, "Recent Detections")
    y -= 20

    pdf.setFont("Helvetica", 10)

    if not detections:
        pdf.drawString(50, y, "No detections found.")
    else:
        for d in detections:
            ts = d.timestamp.strftime('%Y-%m-%d %H:%M:%S') if d.timestamp else 'N/A'
            conf = f"{d.confidence * 100:.1f}%"
            pdf.drawString(50, y, f"{ts}   |   Confidence: {conf}")
            y -= 15

            if y < 60:
                pdf.showPage()
                pdf.setFont("Helvetica", 10)
                y = height - 50

    pdf.showPage()
    pdf.save()

    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"vehicle-report-{plate_number}.pdf",
        mimetype="application/pdf"
    )


@app.route('/api/process-video', methods=['POST'])
def process_video():
    """Process uploaded video"""
    if 'video' not in request.files:
        return jsonify({'success': False, 'error': 'No video file'})
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'})
    
    # Save uploaded file
    filepath = save_uploaded_file(file)
    if not filepath:
        return jsonify({'success': False, 'error': 'Invalid file type'})
    
    try:
        processor = init_plate_processor()
        frame_rate = int(request.form.get('frame_rate', 2))
        
        # Open video file
        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / frame_rate)
        
        detected_plates = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % frame_interval == 0:
                # Process frame
                annotated_frame, plates = processor.process_video_frame(frame)
                
                for plate in plates:
                    # Check if this plate was recently detected (within 5 seconds)
                    recent_plate = next(
                        (p for p in detected_plates 
                         if p['plate'] == plate['plate'] and 
                         (datetime.now() - datetime.fromisoformat(p['timestamp'])).seconds < 5),
                        None
                    )
                    
                    if not recent_plate:
                        plate['timestamp'] = datetime.now().isoformat()
                        detected_plates.append(plate)
                        
                        # Save to database
                        vehicle = Vehicle(
                            plate_number=plate['plate'],
                            confidence=plate['confidence'],
                            timestamp=datetime.fromisoformat(plate['timestamp'])
                        )
                        db.session.add(vehicle)
        
        cap.release()
        db.session.commit()
        
        # Create a summary image from the last processed frame
        summary_path = os.path.join(app.config['UPLOAD_FOLDER'], 
                                   f"summary_{os.path.basename(filepath).split('.')[0]}.jpg")
        cv2.imwrite(summary_path, annotated_frame)
        
        return jsonify({
            'success': True,
            'processed_image': summary_path.replace('static/', ''),
            'detected_plates': detected_plates,
            'count': len(detected_plates)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/vehicle-info/<plate_number>', methods=['GET'])
def get_vehicle_info(plate_number):
    """Get vehicle information including owner details"""
    with app.app_context():
        # Get known vehicle info
        known_vehicle = KnownVehicle.query.filter_by(plate_number=plate_number).first()
        
        # Get detection history
        history = Vehicle.query.filter_by(plate_number=plate_number)\
            .order_by(Vehicle.timestamp.desc())\
            .limit(10)\
            .all()
        
        history_data = [{
            'timestamp': h.timestamp.isoformat() if h.timestamp else None,
            'confidence': h.confidence,
            'image_path': h.image_path
        } for h in history]
        
        return jsonify({
            'plate_number': plate_number,
            'known_vehicle': known_vehicle.to_dict() if known_vehicle else None,
            'history': history_data,
            'total_detections': len(history)
        })
        
@app.route('/api/vehicles', methods=['GET'])
def get_vehicles():
    limit = request.args.get('limit', 200, type=int)

    rows = (
        db.session.query(
            KnownVehicle.plate_number,
            db.func.max(Vehicle.timestamp).label('last_detected'),
            KnownVehicle.owner_name,
            KnownVehicle.phone,
            KnownVehicle.vehicle_make,
            KnownVehicle.vehicle_model,
            KnownVehicle.color,
            KnownVehicle.status
        )
        .outerjoin(
            Vehicle,
            Vehicle.plate_number == KnownVehicle.plate_number
        )
        .group_by(KnownVehicle.plate_number)
        .order_by(db.func.max(Vehicle.timestamp).desc().nullslast())
        .limit(limit)
        .all()
    )

    return jsonify([
        {
            "plate_number": r.plate_number,
            "last_detected": r.last_detected.isoformat() if r.last_detected else None,
            "owner_name": r.owner_name,
            "phone": r.phone,
            "vehicle_make": r.vehicle_make,
            "vehicle_model": r.vehicle_model,
            "color": r.color,
            "status": r.status or "Unknown"
        }
        for r in rows
    ])

@app.route('/api/vehicle/<plate_number>', methods=['GET', 'PUT', 'DELETE'])
def vehicle_operations(plate_number):

    vehicle = KnownVehicle.query.filter_by(plate_number=plate_number).first()

    # ✅ GET = READ ONLY
    if request.method == 'GET':
        if not vehicle:
            return jsonify({'error': 'Vehicle not found'}), 404
        return jsonify(vehicle.to_dict())

    # ❌ Do NOT allow PUT/DELETE on non-existent vehicle
    if not vehicle:
        return jsonify({'error': 'Vehicle not found'}), 404

    if request.method == 'PUT':
        data = request.get_json()

        for key, value in data.items():
            if key == 'plate_number':
                continue
            if not hasattr(vehicle, key):
                continue
            if value in (None, ''):
                continue

            if key in ('registration_date', 'insurance_expiry'):
                value = datetime.strptime(value, '%Y-%m-%d').date()
            elif key == 'year':
                value = int(value)

            setattr(vehicle, key, value)

        vehicle.updated_at = datetime.now(timezone.utc)
        db.session.commit()
        return jsonify({'success': True})

    if request.method == 'DELETE':
        db.session.delete(vehicle)
        db.session.commit()
        return jsonify({'success': True})

@app.route('/api/vehicle', methods=['POST'])
def add_vehicle():
    data = request.get_json()

    REQUIRED_FIELDS = [
        'plate_number',
        'owner_name',
        'phone',
        'vehicle_make',
        'vehicle_model'
    ]

    missing = [f for f in REQUIRED_FIELDS if not data.get(f)]

    if missing:
        return jsonify({
            'success': False,
            'error': 'Missing required fields',
            'missing_fields': missing
        }), 400

    if 'registration_date' in data and data['registration_date']:
        data['registration_date'] = datetime.strptime(
            data['registration_date'], '%Y-%m-%d'
        ).date()

    if 'insurance_expiry' in data and data['insurance_expiry']:
        data['insurance_expiry'] = datetime.strptime(
            data['insurance_expiry'], '%Y-%m-%d'
        ).date()

    if 'year' in data and data['year']:
        data['year'] = int(data['year'])

    vehicle = KnownVehicle(**data)
    db.session.add(vehicle)
    db.session.commit()

    return jsonify({'success': True, 'id': vehicle.id})


@app.route('/api/video-stream/<filename>')
def video_stream(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return Response(
        generate_video_stream(filepath),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/export/vehicles', methods=['GET'])
def export_vehicles():
    """Export vehicles data as CSV"""
    with app.app_context():
        vehicles = KnownVehicle.query.all()
        
        # Create CSV in memory
        output = BytesIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow([
            'Plate Number', 'Owner Name', 'Phone', 'Email', 'Address',
            'Vehicle Make', 'Vehicle Model', 'Year', 'Color',
            'Registration Date', 'Insurance Expiry', 'Status'
        ])
        
        # Write data
        for vehicle in vehicles:
            writer.writerow([
                vehicle.plate_number,
                vehicle.owner_name,
                vehicle.phone,
                vehicle.email,
                vehicle.address,
                vehicle.vehicle_make,
                vehicle.vehicle_model,
                vehicle.year,
                vehicle.color,
                vehicle.registration_date,
                vehicle.insurance_expiry,
                vehicle.status
            ])
        
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'vehicles-export-{datetime.now().strftime("%Y%m%d")}.csv'
        )

@app.route('/api/live-camera/start', methods=['POST'])
def start_live_camera():
    """Start live camera processing"""
    # This would integrate with OpenCV for live camera feed
    return jsonify({'success': True, 'message': 'Live camera started'})

@app.route('/api/live-camera/stop', methods=['POST'])
def stop_live_camera():
    """Stop live camera processing"""
    return jsonify({'success': True, 'message': 'Live camera stopped'})


@app.route('/api/process-video-stream', methods=['POST'])
def process_video_stream():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400

    file = request.files['video']
    filepath = save_uploaded_file(file)

    return jsonify({
    "success": True,
    "stream_url": f"/api/video-stream/{os.path.basename(filepath)}"
})



if __name__ == '__main__':
    # Initialize plate processor on startup
    
    # Run the application
    app.run(debug=True, use_reloader=False)
