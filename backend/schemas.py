
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict


class CropFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    N: float = Field(
        ge=0,
        le=140,
        description="Nitrogen (N): minimum 0, maximum 140"
    )

    P: float = Field(
        ge=5,
        le=145,
        description="Phosphorus (P): minimum 5, maximum 145"
    )

    K: float = Field(
        ge=5,
        le=205,
        description="Potassium (K): minimum 5, maximum 205"
    )

    temperature: float = Field(
        ge=8.825675,
        le=43.675493,
        description="Temperature (°C): minimum 8.825675, maximum 43.675493"
    )

    humidity: float = Field(
        ge=14.258040,
        le=99.981876,
        description="Humidity (%): minimum 14.258040, maximum 99.981876"
    )

    ph: float = Field(
        ge=3.504752,
        le=9.935091,
        description="Soil pH: minimum 3.504752, maximum 9.935091"
    )

    rainfall: float = Field(
        ge=20.211267,
        le=298.560117,
        description="Rainfall (mm): minimum 20.211267, maximum 298.560117"
    )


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
