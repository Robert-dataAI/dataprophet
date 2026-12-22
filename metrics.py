from prometheus_client import Counter, Histogram

# =====================================================
# 1. Prediction counter
# =====================================================

PREDICTIONS_TOTAL = Counter(
    "dataprophet_predictions_total",
    "Total number of predictions generated",
    ["prediction_period"]
)

# =====================================================
# 2. Prediction duration
# =====================================================

PREDICTION_DURATION = Histogram(
    "dataprophet_prediction_duration_seconds",
    "Time spent generating predictions"
)

# =====================================================
# 3. Prediction errors
# =====================================================

PREDICTION_ERRORS_TOTAL = Counter(
    "dataprophet_prediction_errors_total",
    "Total number of prediction errors"
)


# =====================================================
# 4. Prediction classification
# =====================================================

def classify_prediction(prediction):

    if prediction < 2000:
        return "before_2000"

    elif prediction < 2010:
        return "2000_2010"

    elif prediction < 2020:
        return "2010_2020"

    else:
        return "after_2020"
