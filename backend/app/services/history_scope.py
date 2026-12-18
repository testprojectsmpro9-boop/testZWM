"""
Active-cycle scope for immutable audit history (fresh-start reset policy).

Append-only audit rows -- prediction_records (PostgreSQL trigger), training_job_events and
deployment_events (ORM append-only guards) -- are never updated or deleted. They describe a
mutable subject: an image, a training job, a deployment or a model version.

When that subject has been archived out of the live tables (for example by an approved
fresh-start reset), the audit row becomes HISTORY:
  * it stays in the database unchanged (audit triggers and guards untouched);
  * active-cycle views exclude it;
  * administrators can still read it with ``include_history=True``.

In normal operation subjects are never deleted, so these filters exclude nothing.
"""
from sqlalchemy import and_, exists, or_


def live_prediction_clause():
    """Predictions not tied to an image, or tied to an image that still exists."""
    from app.models.image import Image
    from app.models.prediction import PredictionRecord
    return or_(PredictionRecord.image_id.is_(None),
               exists().where(Image.image_id == PredictionRecord.image_id))


def live_job_event_clause():
    """Training-job events whose job still exists."""
    from app.models.training import TrainingJob, TrainingJobEvent
    return exists().where(TrainingJob.job_id == TrainingJobEvent.job_id)


def live_deployment_event_clause():
    """Deployment events whose referenced deployment and model (when set) still exist."""
    from app.models.training import DeploymentEvent, ModelDeployment, ModelVersion
    return and_(
        or_(DeploymentEvent.deployment_id.is_(None),
            exists().where(ModelDeployment.deployment_id == DeploymentEvent.deployment_id)),
        or_(DeploymentEvent.model_id.is_(None),
            exists().where(ModelVersion.model_id == DeploymentEvent.model_id)),
    )
