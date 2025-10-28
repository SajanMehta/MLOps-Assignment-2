from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource, FeatureService
from feast.types import Int64, Float32, String
from feast.on_demand_feature_view import on_demand_feature_view
from feast.value_type import ValueType
import pandas as pd
import os

# Resolve data path relative to this file, so no hardcoding of drive letters
THIS_DIR  = os.path.dirname(__file__)
DATA_PATH = os.path.join(THIS_DIR, "data", "cleaned_data.parquet")

ENTITY_KEY = "athlete_id"
TS_COL     = "event_timestamp"

entity = Entity(
    name=ENTITY_KEY,
    join_keys=[ENTITY_KEY],
    value_type=ValueType.INT64,   # use STRING if your IDs are strings
    description="Primary entity",
)

source = FileSource(
    path=DATA_PATH,
    timestamp_field=TS_COL,
)

features_user = FeatureView(
    name="features_user",
    entities=[entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="gender",   dtype=String),
        Field(name="age",      dtype=Float32),   # use Int64 if you prefer
        Field(name="height",   dtype=Float32),
        Field(name="weight",   dtype=Float32),
        Field(name="candj",    dtype=Float32),
        Field(name="snatch",   dtype=Float32),
        Field(name="deadlift", dtype=Float32),
        Field(name="backsq",   dtype=Float32),
        Field(name="pullups",  dtype=Float32),
    ],
    source=source,
    online=True,
)

@on_demand_feature_view(
    sources=[features_user],
    schema=[
        Field(name="weight_over_height", dtype=Float32),
        Field(name="olympic_total",      dtype=Float32),
        Field(name="powerlifting_total", dtype=Float32),
        Field(name="deadlift_bw_ratio",  dtype=Float32),
        Field(name="candj_bw_ratio",     dtype=Float32),
    ],
)
def user_derived_features(inputs: pd.DataFrame) -> pd.DataFrame:
    out    = pd.DataFrame(index=inputs.index)
    height = inputs["height"].replace(0, pd.NA)
    weight = inputs["weight"].replace(0, pd.NA)

    out["weight_over_height"] = (inputs["weight"] / height).fillna(0).astype("float32")
    out["olympic_total"]      = (inputs["candj"] + inputs["snatch"]).astype("float32")
    out["powerlifting_total"] = (inputs["deadlift"] + inputs["backsq"]).astype("float32")
    out["deadlift_bw_ratio"]  = (inputs["deadlift"] / weight).fillna(0).astype("float32")
    out["candj_bw_ratio"]     = (inputs["candj"]   / weight).fillna(0).astype("float32")
    return out

model_v1 = FeatureService(
    name="model_v1",
    features=[
        features_user[["gender", "age", "height", "weight", "candj", "snatch", "deadlift", "backsq", "pullups"]],
    ],
)

model_v2 = FeatureService(
    name="model_v2",
    features=[
        features_user[["gender", "age", "height", "weight", "candj", "snatch", "deadlift", "backsq", "pullups"]],
        user_derived_features[["weight_over_height", "olympic_total", "powerlifting_total", "deadlift_bw_ratio", "candj_bw_ratio"]],
    ],
)
