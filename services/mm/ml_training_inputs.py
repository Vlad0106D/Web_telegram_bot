from services.mm.ml_data_contract import validate_feature_columns
from services.mm.ml_score_replay import load_reconstructed_scores

FEATURE_COLUMNS=("funding_rate","open_interest","oi_delta","ml_deriv_score",
                 "ml_action_long_score","ml_action_short_score")

def training_matrix(scores):
    validate_feature_columns(FEATURE_COLUMNS)
    return [[row.get(k) for k in FEATURE_COLUMNS] for row in scores]

def load_training_inputs(conn,as_of):
    scores=load_reconstructed_scores(conn,as_of)
    return {"columns":FEATURE_COLUMNS,"event_ts":[r["event_ts"] for r in scores],
            "available_ts":[r["available_ts"] for r in scores],"X":training_matrix(scores)}
