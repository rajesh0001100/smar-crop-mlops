
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import (
    create_engine,
    String,
    Float,
    Boolean,
    DateTime,
    Text
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker
)

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./crop_feedback.db"
)

connect_args = (
    {"check_same_thread": False}
    if DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


class Base(DeclarativeBase):
    pass


class Feedback(Base):
    __tablename__ = "crop_feedback"

    id: Mapped[int] = mapped_column(
        primary_key=True,
        autoincrement=True
    )

    # Explicit lowercase PostgreSQL column names
    N: Mapped[float] = mapped_column("n", Float)
    P: Mapped[float] = mapped_column("p", Float)
    K: Mapped[float] = mapped_column("k", Float)

    temperature: Mapped[float] = mapped_column(Float)
    humidity: Mapped[float] = mapped_column(Float)
    ph: Mapped[float] = mapped_column(Float)
    rainfall: Mapped[float] = mapped_column(Float)

    predicted_crop: Mapped[str] = mapped_column(String(80))

    useful: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True
    )

    actual_crop: Mapped[str | None] = mapped_column(
        String(80),
        nullable=True
    )

    verified: Mapped[bool] = mapped_column(
        Boolean,
        default=False
    )

    comments: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(
        primary_key=True,
        autoincrement=True
    )

    N: Mapped[float] = mapped_column("n", Float)
    P: Mapped[float] = mapped_column("p", Float)
    K: Mapped[float] = mapped_column("k", Float)

    temperature: Mapped[float] = mapped_column(Float)
    humidity: Mapped[float] = mapped_column(Float)
    ph: Mapped[float] = mapped_column(Float)
    rainfall: Mapped[float] = mapped_column(Float)

    predicted_crop: Mapped[str] = mapped_column(String(80))

    model_version: Mapped[str] = mapped_column(
        String(80)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
