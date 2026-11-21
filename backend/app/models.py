import uuid
from datetime import datetime
from sqlalchemy import String, DateTime, ForeignKey, Text, JSON, Boolean
from sqlalchemy.orm import Mapped, mapped_column
from .db import Base
def uid(): return str(uuid.uuid4())
class User(Base):
    __tablename__='users'
    id: Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    email: Mapped[str]=mapped_column(String(255),unique=True,index=True)
    password_hash: Mapped[str]=mapped_column(String(255))
    role: Mapped[str]=mapped_column(String(20),default='clinician')
    active: Mapped[bool]=mapped_column(Boolean,default=True)
    created_at: Mapped[datetime]=mapped_column(DateTime,default=datetime.utcnow)
class Patient(Base):
    __tablename__='patients'
    id: Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    reference: Mapped[str]=mapped_column(String(100),unique=True,index=True)
    display_name: Mapped[str]=mapped_column(String(255))
    date_of_birth: Mapped[str|None]=mapped_column(String(10),nullable=True)
    created_by: Mapped[str]=mapped_column(ForeignKey('users.id'))
    created_at: Mapped[datetime]=mapped_column(DateTime,default=datetime.utcnow)
class Scan(Base):
    __tablename__='scans'
    id: Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    patient_id: Mapped[str]=mapped_column(ForeignKey('patients.id'),index=True)
    filename: Mapped[str]=mapped_column(String(255))
    storage_key: Mapped[str]=mapped_column(String(255),unique=True)
    mime_type: Mapped[str]=mapped_column(String(100))
    status: Mapped[str]=mapped_column(String(30),default='uploaded')
    created_by: Mapped[str]=mapped_column(ForeignKey('users.id'))
    created_at: Mapped[datetime]=mapped_column(DateTime,default=datetime.utcnow)
class Analysis(Base):
    __tablename__='analyses'
    id: Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    scan_id: Mapped[str]=mapped_column(ForeignKey('scans.id'),index=True)
    status: Mapped[str]=mapped_column(String(30),default='queued')
    model_version: Mapped[str]=mapped_column(String(100),default='not-loaded')
    result: Mapped[dict|None]=mapped_column(JSON,nullable=True)
    heatmap_key: Mapped[str|None]=mapped_column(String(255),nullable=True)
    error: Mapped[str|None]=mapped_column(Text,nullable=True)
    created_at: Mapped[datetime]=mapped_column(DateTime,default=datetime.utcnow)
    completed_at: Mapped[datetime|None]=mapped_column(DateTime,nullable=True)
class AuditLog(Base):
    __tablename__='audit_logs'
    id: Mapped[str]=mapped_column(String(36),primary_key=True,default=uid)
    actor_id: Mapped[str|None]=mapped_column(String(36),nullable=True)
    action: Mapped[str]=mapped_column(String(100))
    entity: Mapped[str]=mapped_column(String(100))
    entity_id: Mapped[str]=mapped_column(String(36))
    detail: Mapped[dict|None]=mapped_column(JSON,nullable=True)
    created_at: Mapped[datetime]=mapped_column(DateTime,default=datetime.utcnow)
