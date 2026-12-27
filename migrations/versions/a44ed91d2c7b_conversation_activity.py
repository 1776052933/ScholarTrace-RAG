"""Track question activity and pending model-generated conversation titles."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.mysql import DATETIME

revision = "a44ed91d2c7b"
down_revision = "c3291d6e8f04"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("last_question_at", sa.DateTime().with_variant(DATETIME(fsp=6), "mysql")))
    op.add_column("conversations", sa.Column("auto_title_pending", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.execute(sa.text(
        "UPDATE conversations SET last_question_at = (SELECT MAX(conversation_turns.created_at) "
        "FROM conversation_turns WHERE conversation_turns.conversation_id = conversations.conversation_id)"
    ))


def downgrade() -> None:
    op.drop_column("conversations", "auto_title_pending")
    op.drop_column("conversations", "last_question_at")
