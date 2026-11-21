from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = 'sqlite:///./neuroscan.db'
    jwt_secret: str = 'unsafe-development-secret-change-me'
    jwt_expire_minutes: int = 60
    allow_bootstrap_registration: bool = False
    model_path: str = 'models/model.keras'
    storage_path: str = 'private-data'
    max_upload_mb: int = 20
    cors_origins: str = 'http://localhost:5173'
    inference_url: str = 'http://localhost:8100'
    safety_profile_path: str = 'models/safety_profile.npz'
settings = Settings()
