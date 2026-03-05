from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Vehicle(db.Model):
    __tablename__ = 'vehicles'
    __table_args__ = (
    db.Index('idx_vehicle_plate', 'plate_number'),
    db.Index('idx_vehicle_timestamp', 'timestamp'),
)

    id = db.Column(db.Integer, primary_key=True)
    plate_number = db.Column(db.String(20), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    image_path = db.Column(db.String(255))
    confidence = db.Column(db.Float)
    vehicle_type = db.Column(db.String(50))
    color = db.Column(db.String(30))
    notes = db.Column(db.Text)
    
    def to_dict(self):
        return {
        'id': self.id,
        'plate_number': self.plate_number,
        'owner_name': self.owner_name,
        'phone': self.phone,
        'email': self.email,
        'address': self.address,
        'vehicle_make': self.vehicle_make,
        'vehicle_model': self.vehicle_model,
        'year': self.year,
        'color': self.color,
        'registration_date': self.registration_date.isoformat() if self.registration_date else None,
        'insurance_expiry': self.insurance_expiry.isoformat() if self.insurance_expiry else None,
        'status': self.status,
        'created_at': self.created_at.isoformat() if self.created_at else None,
        'updated_at': self.updated_at.isoformat() if self.updated_at else None
    }


class KnownVehicle(db.Model):
    __tablename__ = 'known_vehicles'
    __table_args__ = (
    db.Index('idx_known_plate', 'plate_number'),
)

    id = db.Column(db.Integer, primary_key=True)
    plate_number = db.Column(db.String(20), unique=True, nullable=False, index=True)
    owner_name = db.Column(db.String(100), nullable=True)
    phone = db.Column(db.String(20))
    email = db.Column(db.String(100))
    address = db.Column(db.Text)
    vehicle_make = db.Column(db.String(50))
    vehicle_model = db.Column(db.String(50))
    year = db.Column(db.Integer)
    color = db.Column(db.String(30))
    registration_date = db.Column(db.Date)
    insurance_expiry = db.Column(db.Date)
    status = db.Column(db.String(20), default='Active')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
        'id': self.id,
        'plate_number': self.plate_number,
        'owner_name': self.owner_name,
        'phone': self.phone,
        'email': self.email,
        'address': self.address,
        'vehicle_make': self.vehicle_make,
        'vehicle_model': self.vehicle_model,
        'year': self.year,
        'color': self.color,
        'registration_date': self.registration_date.isoformat() if self.registration_date else None,
        'insurance_expiry': self.insurance_expiry.isoformat() if self.insurance_expiry else None,
        'status': self.status,
        'created_at': self.created_at.isoformat() if self.created_at else None,
        'updated_at': self.updated_at.isoformat() if self.updated_at else None
    }
