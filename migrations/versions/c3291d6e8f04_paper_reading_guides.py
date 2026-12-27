"""Store reading guides generated from indexed papers."""
from alembic import op
import sqlalchemy as sa

revision = "c3291d6e8f04"
down_revision = "4ab6c912f30d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "paper_reading_guides",
        sa.Column("paper_id", sa.String(255), sa.ForeignKey("papers.paper_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("model", sa.String(255), nullable=False),
        sa.Column("source_digest", sa.String(64), nullable=False),
        sa.Column("knowledge", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("paper_reading_guides")
