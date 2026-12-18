from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerFeatures(BaseModel):
    """
    Input schema containing the features required by the
    RandomForestRegressor model.
    """

    model_config = ConfigDict(extra="forbid")

    # Categorical features
    genre_bota: str | None
    espece: str | None
    stadededeveloppement: str | None
    hauteurarbre: str | None
    typenature: str | None

    # Numerical features
    latitude: float | None = Field(ge=-90, le=90)
    longitude: float | None = Field(ge=-180, le=180)

    @field_validator(
        "genre_bota",
        "espece",
        "stadededeveloppement",
        "hauteurarbre",
        "typenature",
    )
    @classmethod
    def validate_categories(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Empty strings are not allowed")
        return value


class PredictionResponse(BaseModel):
    """
    Output schema containing the predicted planting year.
    """

    prediction: float
    label: str
