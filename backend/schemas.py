from typing import Optional
from pydantic import BaseModel, Field, ConfigDict

class CropFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    N: float = Field(ge=0, le=300)
    P: float = Field(ge=0, le=300)
    K: float = Field(ge=0, le=300)
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=2000)

class PredictionResponse(BaseModel):
    recommended_crop: str
    model_version: str
    disclaimer: str

class FeedbackCreate(CropFeatures):
    predicted_crop: str
    useful: Optional[bool] = None
    actual_crop: Optional[str] = None
    verified: bool = False
    comments: Optional[str] = None
