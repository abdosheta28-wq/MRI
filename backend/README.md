# Backend operations

Run migrations with `alembic upgrade head` after setting `DATABASE_URL`. The current API uses FastAPI background tasks as a development-safe job adapter; for a production deployment, replace `run_analysis` dispatch with a durable broker/worker (Celery, RQ, or cloud queue) while retaining the `Analysis` status transitions.

The inference module deliberately refuses analysis when weights are missing or cannot load. It does not download ImageNet weights, train a model, or emit a synthetic result.

Roles: `admin` can view audit logs; `clinician` and `admin` can create patients, upload scans, and request analysis. Accounts are never created by a public endpoint after bootstrap registration is disabled.
