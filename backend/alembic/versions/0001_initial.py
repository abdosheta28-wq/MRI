"""initial schema

Revision ID: 0001
"""
from alembic import op
from app.db import Base
from app import models
revision, down_revision, branch_labels, depends_on = '0001', None, None, None
def upgrade(): Base.metadata.create_all(bind=op.get_bind())
def downgrade(): Base.metadata.drop_all(bind=op.get_bind())
