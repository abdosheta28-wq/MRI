from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import io
import base64
import httpx
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from sqlalchemy import select
from .db import Base,engine,get_db,SessionLocal
from .models import User,Patient,Scan,Analysis,AuditLog
from .security import hash_password,verify_password,token_for,current_user,require
from .storage import storage
from .config import settings
def audit(db,actor,action,entity,entity_id,detail=None): db.add(AuditLog(actor_id=getattr(actor,'id',None),action=action,entity=entity,entity_id=entity_id,detail=detail))
@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(bind=engine)
    yield
app=FastAPI(title='NEUROSCAN AI',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=settings.cors_origins.split(','),allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
class Credentials(BaseModel): email:EmailStr; password:str=Field(min_length=12,max_length=128)
class PatientIn(BaseModel): reference:str=Field(min_length=2,max_length=100); display_name:str=Field(min_length=1,max_length=255); date_of_birth:str|None=None
@app.get('/health')
def health(): return {'status':'ok','inference_service':settings.inference_url}
@app.post('/api/auth/register')
def register(data:Credentials,db:Session=Depends(get_db)):
    if not settings.allow_bootstrap_registration: raise HTTPException(403,'Bootstrap registration disabled')
    if db.scalar(select(User).where(User.email==data.email)): raise HTTPException(409,'Email already registered')
    role='admin' if not db.scalar(select(User.id)) else 'clinician'; u=User(email=data.email,password_hash=hash_password(data.password),role=role); db.add(u);db.commit();db.refresh(u);audit(db,u,'register','user',u.id);db.commit();return {'access_token':token_for(u),'role':u.role}
@app.post('/api/auth/login')
def login(data:Credentials,db:Session=Depends(get_db)):
    u=db.scalar(select(User).where(User.email==data.email))
    if not u or not verify_password(data.password,u.password_hash): raise HTTPException(401,'Invalid email or password')
    audit(db,u,'login','user',u.id);db.commit();return {'access_token':token_for(u),'role':u.role}
@app.get('/api/me')
def me(u=Depends(current_user)): return {'id':u.id,'email':u.email,'role':u.role}
@app.get('/api/patients')
def patients(db:Session=Depends(get_db),u=Depends(current_user)): return [{'id':p.id,'reference':p.reference,'display_name':p.display_name,'date_of_birth':p.date_of_birth} for p in db.scalars(select(Patient).order_by(Patient.created_at.desc()))]
@app.post('/api/patients')
def create_patient(data:PatientIn,db:Session=Depends(get_db),u=Depends(require('admin','clinician'))):
    if db.scalar(select(Patient).where(Patient.reference==data.reference)): raise HTTPException(409,'Reference exists')
    p=Patient(**data.model_dump(),created_by=u.id);db.add(p);db.flush();audit(db,u,'create','patient',p.id);db.commit();return {'id':p.id}
@app.post('/api/patients/{patient_id}/scans')
async def upload_scan(patient_id:str,file:UploadFile=File(...),db:Session=Depends(get_db),u=Depends(require('admin','clinician'))):
    if not db.get(Patient,patient_id): raise HTTPException(404,'Patient not found')
    key=await storage.save_upload(file); scan=Scan(patient_id=patient_id,filename=file.filename or 'scan',storage_key=key,mime_type=file.content_type or '',created_by=u.id);db.add(scan);db.flush();audit(db,u,'upload','scan',scan.id);db.commit();return {'id':scan.id,'status':scan.status}
def run_analysis(analysis_id):
    db=SessionLocal(); a=db.get(Analysis,analysis_id); scan=db.get(Scan,a.scan_id)
    try:
        a.status='running';scan.status='analyzing';db.commit()
        raw=storage.path(scan.storage_key).read_bytes()
        response=httpx.post(f'{settings.inference_url.rstrip("/")}/infer',json={'image_base64':base64.b64encode(raw).decode()},timeout=120)
        response.raise_for_status(); payload=response.json();a.result=payload['result'];a.status='completed';scan.status='completed';a.model_version=payload['model_version'];a.completed_at=datetime.utcnow()
        # Persist a numeric heatmap only when model supplied; UI can retrieve it through controlled endpoint in a production object store implementation.
    except httpx.HTTPStatusError as exc:
        detail=exc.response.json().get('detail',{}) if exc.response.content else {}
        if isinstance(detail,dict) and detail.get('code')=='safety_gate_withheld':
            a.status='withheld';a.error=detail['message'];scan.status='withheld'
        else: a.status='blocked';a.error='Model service unavailable or model weights are not loaded.';scan.status='uploaded'
    except Exception as e: a.status='failed';a.error='Inference failed; review server logs.';scan.status='failed'
    db.commit();db.close()
@app.post('/api/scans/{scan_id}/analyses')
def request_analysis(scan_id:str,tasks:BackgroundTasks,db:Session=Depends(get_db),u=Depends(require('admin','clinician'))):
    scan=db.get(Scan,scan_id)
    if not scan: raise HTTPException(404,'Scan not found')
    a=Analysis(scan_id=scan.id);db.add(a);db.flush();audit(db,u,'request_analysis','analysis',a.id);db.commit();tasks.add_task(run_analysis,a.id);return {'id':a.id,'status':a.status}
@app.get('/api/analyses/{analysis_id}')
def analysis(analysis_id:str,db:Session=Depends(get_db),u=Depends(current_user)):
    a=db.get(Analysis,analysis_id)
    if not a: raise HTTPException(404,'Analysis not found')
    return {'id':a.id,'scan_id':a.scan_id,'status':a.status,'result':a.result,'error':a.error,'model_version':a.model_version,'safety_notice':'Research/decision-support output only; not a diagnosis.'}
@app.get('/api/scans/{scan_id}/analyses')
def scan_history(scan_id:str,db:Session=Depends(get_db),u=Depends(current_user)):
    if not db.get(Scan,scan_id): raise HTTPException(404,'Scan not found')
    return [{'id':a.id,'status':a.status,'result':a.result,'model_version':a.model_version,'created_at':a.created_at,'completed_at':a.completed_at} for a in db.scalars(select(Analysis).where(Analysis.scan_id==scan_id).order_by(Analysis.created_at.desc()))]
@app.get('/api/analyses/{analysis_id}/report')
def report(analysis_id:str,db:Session=Depends(get_db),u=Depends(current_user)):
    a=db.get(Analysis,analysis_id)
    if not a: raise HTTPException(404,'Analysis not found')
    scan=db.get(Scan,a.scan_id); patient=db.get(Patient,scan.patient_id)
    audit(db,u,'view_report','analysis',a.id);db.commit()
    return {'report_type':'research decision-support summary','patient_reference':patient.reference,'scan_id':scan.id,'analysis_id':a.id,'status':a.status,'model_version':a.model_version,'result':a.result,'generated_at':datetime.utcnow(),'disclaimer':'This output is for research/decision support only. It is not a diagnosis, has not been presented as clinically validated, and requires qualified clinical review.'}
@app.get('/api/scans/{scan_id}/file')
def scan_file(scan_id:str,db:Session=Depends(get_db),u=Depends(current_user)):
    s=db.get(Scan,scan_id)
    if not s: raise HTTPException(404,'Scan not found')
    audit(db,u,'view_file','scan',s.id);db.commit();return FileResponse(storage.path(s.storage_key),media_type=s.mime_type,filename=s.filename)
@app.get('/api/admin/audit')
def audit_logs(db:Session=Depends(get_db),u=Depends(require('admin'))): return [{'at':x.created_at,'action':x.action,'entity':x.entity,'entity_id':x.entity_id,'actor_id':x.actor_id} for x in db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(200))]
