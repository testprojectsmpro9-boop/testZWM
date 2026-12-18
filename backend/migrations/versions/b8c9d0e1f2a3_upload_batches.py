"""v1.1.0 Block A7.1 Part 2: persistent multi-image upload batches

Additive only: upload_batches (owner, idempotency key, status, retention) and
upload_batch_items (ordered positions, SHA-256 of the selected file, per-item
upload state and retry metadata, link to the image the upload created).  No
existing table or row is modified; users and images are only referenced.
Deleting a batch cascades to its items, never to images; deleting an image
clears the item's link (ON DELETE SET NULL).

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-11-04 21:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b8c9d0e1f2a3'
down_revision = 'a7b8c9d0e1f2'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'upload_batches',
        sa.Column('batch_id', sa.String(length=36), nullable=False),
        sa.Column('user_id', sa.String(length=36), nullable=False),
        sa.Column('client_batch_key', sa.String(length=64), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('expected_count', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('closed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.user_id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('batch_id'),
        sa.UniqueConstraint('user_id', 'client_batch_key', name='uq_upload_batches_user_key'),
        sa.CheckConstraint("status IN ('open', 'completed', 'abandoned')", name='ck_upload_batches_status'),
        sa.CheckConstraint('expected_count >= 1', name='ck_upload_batches_expected_count'),
    )
    op.create_index('ix_upload_batches_user_status', 'upload_batches', ['user_id', 'status'])
    op.create_index('ix_upload_batches_expires_at', 'upload_batches', ['expires_at'])

    op.create_table(
        'upload_batch_items',
        sa.Column('item_id', sa.String(length=36), nullable=False),
        sa.Column('batch_id', sa.String(length=36), nullable=False),
        sa.Column('position', sa.Integer(), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('original_filename', sa.String(length=255), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('state', sa.String(length=20), nullable=False),
        sa.Column('image_id', sa.String(length=36), nullable=True),
        sa.Column('error_code', sa.String(length=40), nullable=True),
        sa.Column('error_message', sa.String(length=255), nullable=True),
        sa.Column('attempt_count', sa.Integer(), nullable=False),
        sa.Column('last_attempt_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(['batch_id'], ['upload_batches.batch_id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['image_id'], ['images.image_id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('item_id'),
        sa.UniqueConstraint('batch_id', 'position', name='uq_upload_batch_items_position'),
        sa.UniqueConstraint('image_id', name='uq_upload_batch_items_image'),
        sa.CheckConstraint('position >= 0', name='ck_upload_batch_items_position'),
        sa.CheckConstraint("state IN ('pending', 'uploaded', 'failed')", name='ck_upload_batch_items_state'),
        sa.CheckConstraint('attempt_count >= 0', name='ck_upload_batch_items_attempts'),
        sa.CheckConstraint('size_bytes >= 0', name='ck_upload_batch_items_size'),
        sa.CheckConstraint('length(sha256) = 64', name='ck_upload_batch_items_sha256'),
    )


def downgrade():
    op.drop_table('upload_batch_items')
    op.drop_index('ix_upload_batches_expires_at', table_name='upload_batches')
    op.drop_index('ix_upload_batches_user_status', table_name='upload_batches')
    op.drop_table('upload_batches')
