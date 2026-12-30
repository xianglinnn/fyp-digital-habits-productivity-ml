from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Intelligent Productivity Decision Support System",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 4rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }

        .main-title {
            font-size: 2.2rem;
            font-weight: 750;
            line-height: 1.2;
            margin-top: 0;
            margin-bottom: 0.35rem;
        }

        .subtitle {
            font-size: 1rem;
            color: #6B7280;
            margin-bottom: 1rem;
        }

        .section-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin-top: 1rem;
        }

        .small-note {
            font-size: 0.9rem;
            color: #6B7280;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Constants and artifact loading
ARTIFACT_FILES = {
    "model": "final_tuned_xgboost_model.pkl",
    "model_features": "model_features.pkl",
    "raw_defaults": "raw_default_feature_values.pkl",
    "streamlit_features": "streamlit_input_features.pkl",
    "label_encoder": "label_encoder.pkl",
    "scaler": "classification_scaler.pkl",
}

RESULT_FILES = {
    "dashboard": "digital_habits_dashboard_dataset.csv",
    "predictors": "top_15_feature_interpretations.csv",
}

FINAL_METRICS = {
    "records": 27635,
    "model": "Tuned XGBoost",
    "accuracy": 87.88,
    "f1": 87.86,
    "roc_auc": 97.01,
    "silhouette": 0.0702,
}

MODEL_COMPARISON = pd.DataFrame(
    {
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Baseline XGBoost",
            "Tuned Random Forest",
            "Tuned XGBoost",
        ],
        "Accuracy (%)": [86.03, 82.49, 87.30, 87.23, 87.57, 87.88],
        "Weighted F1-Score (%)": [86.00, 82.51, 87.27, 87.20, 87.54, 87.86],
        "ROC-AUC (%)": [95.81, 85.61, 96.26, 96.59, 96.42, 97.01],
    }
)

SPLIT_RESULTS = pd.DataFrame(
    {
        "Data Split": ["70:10:20", "70:20:10", "70:15:15"],
        "Test Accuracy (%)": [88.04, 87.70, 87.72],
        "Test F1-Score (%)": [88.01, 87.67, 87.70],
        "Test ROC-AUC (%)": [97.00, 96.81, 96.90],
    }
)

FEATURE_CATEGORY_IMPORTANCE = pd.DataFrame(
    {
        "Feature Category": [
            "Perception / Productivity",
            "Digital Behaviour",
            "Demographic / Profile",
            "Lifestyle / Wellbeing",
        ],
        "Combined Importance (%)": [73.43, 10.93, 7.83, 7.81],
    }
)

CLUSTER_PROFILE = pd.DataFrame(
    {
        "Cluster Profile": [
            "Lower Break Frequency",
            "Higher Break Frequency",
        ],
        "Individuals": [13964, 13671],
        "Average Work Breaks": [2.27, 7.76],
        "Average Daily Social Media Time": [2.98, 3.23],
        "Average Burnout Days": [16.02, 15.10],
        "Average Weekly Offline Hours": [10.18, 10.53],
        "Average Productivity Score": [4.95, 4.95],
    }
)

REDUCED_FEATURE_RESULTS = {
    "accuracy": 48.07,
    "f1": 31.56,
    "roc_auc": 50.25,
}


@st.cache_resource
def load_artifacts(base_dir: str = ".") -> dict[str, Any]:
    base_path = Path(base_dir)
    missing = [name for name in ARTIFACT_FILES.values() if not (base_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required model artefacts: " + ", ".join(missing)
        )

    return {
        key: joblib.load(base_path / filename)
        for key, filename in ARTIFACT_FILES.items()
    }


@st.cache_data
def load_optional_csv(file_name: str, base_dir: str = ".") -> pd.DataFrame | None:
    file_path = Path(base_dir) / file_name
    if not file_path.exists():
        return None
    try:
        return pd.read_csv(file_path)
    except Exception:
        return None


try:
    artifacts = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Place this Streamlit file in the same folder as the exported .pkl artefacts.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load model artefacts: {exc}")
    st.stop()

prediction_model = artifacts["model"]
model_features = list(artifacts["model_features"])
raw_default_feature_values = dict(artifacts["raw_defaults"])
streamlit_input_features = list(artifacts["streamlit_features"])
label_encoder = artifacts["label_encoder"]
classification_scaler = artifacts["scaler"]

if hasattr(classification_scaler, "feature_names_in_"):
    scaler_features = list(classification_scaler.feature_names_in_)
    if scaler_features != model_features:
        st.error(
            "The saved scaler feature order does not match the model feature order. "
            "Re-export the final artefacts from the notebook."
        )
        st.stop()

# Helper functions
def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def calculate_digital_load_index(
    daily_social_media_time: float,
    screen_time_before_sleep: float,
    number_of_notifications: float,
) -> float:
    return (
        daily_social_media_time
        + screen_time_before_sleep
        + (number_of_notifications / 100.0)
    )


def calculate_daily_balance_score(
    weekly_offline_hours: float,
    sleep_hours: float,
    work_hours_per_day: float,
) -> float:
    """Matches the finalized notebook formula."""
    return (
        (weekly_offline_hours / 7.0)
        + sleep_hours
        - work_hours_per_day
    )


def get_social_media_intensity(hours: float) -> str:
    if hours < 2:
        return "Low"
    if hours < 5:
        return "Moderate"
    return "High"


def get_sleep_category(hours: float) -> str:
    if hours < 6:
        return "Insufficient"
    if hours <= 8:
        return "Normal"
    return "Excessive"


def get_burnout_risk(days: float) -> str:
    if days < 8:
        return "Low"
    if days < 20:
        return "Moderate"
    return "High"


def get_age_group(age: float) -> str:
    if age < 30:
        return "Young Adult"
    if age < 50:
        return "Adult"
    return "Older Adult"

def reset_one_hot_group(
    user_input: dict[str, Any],
    prefix: str,
    selected_category: str,
) -> None:
    group_columns = [
        feature for feature in model_features
        if feature.startswith(prefix + "_")
    ]

    for column in group_columns:
        user_input[column] = 0

    selected_column = f"{prefix}_{selected_category}"
    if selected_column in group_columns:
        user_input[selected_column] = 1

def update_engineered_features(user_input: dict[str, Any]) -> dict[str, Any]:
    updated = user_input.copy()

    updated["digital_load_index"] = calculate_digital_load_index(
        float(updated.get("daily_social_media_time", 0)),
        float(updated.get("screen_time_before_sleep", 0)),
        float(updated.get("number_of_notifications", 0)),
    )

    updated["work_life_balance_score"] = calculate_daily_balance_score(
        float(updated.get("weekly_offline_hours", 0)),
        float(updated.get("sleep_hours", 0)),
        float(updated.get("work_hours_per_day", 0)),
    )

    updated["focus_support_score"] = (
        int(updated.get("uses_focus_apps", 0))
        + int(updated.get("has_digital_wellbeing_enabled", 0))
    )

    reset_one_hot_group(
        updated,
        "social_media_intensity",
        get_social_media_intensity(float(updated.get("daily_social_media_time", 0))),
    )
    reset_one_hot_group(
        updated,
        "sleep_category",
        get_sleep_category(float(updated.get("sleep_hours", 0))),
    )
    reset_one_hot_group(
        updated,
        "burnout_risk",
        get_burnout_risk(float(updated.get("days_feeling_burnout_per_month", 0))),
    )
    reset_one_hot_group(
        updated,
        "age_group",
        get_age_group(float(updated.get("age", 35))),
    )

    profile_mappings = {
        "gender": updated.get("_selected_gender"),
        "job_type": updated.get("_selected_job_type"),
        "social_platform_preference": updated.get("_selected_platform"),
    }
    for prefix, category in profile_mappings.items():
        if category is not None:
            reset_one_hot_group(updated, prefix, str(category))

    return updated

def build_model_input(user_input: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    updated = update_engineered_features(user_input)

    for feature in model_features:
        if feature not in updated:
            updated[feature] = raw_default_feature_values.get(feature, 0)

    model_row = {
        feature: updated.get(feature, 0)
        for feature in model_features
    }

    input_raw_df = pd.DataFrame([model_row], columns=model_features)
    input_raw_df = input_raw_df.apply(pd.to_numeric, errors="coerce")

    if input_raw_df.isnull().any().any():
        fallback_values = {
            feature: raw_default_feature_values.get(feature, 0)
            for feature in model_features
        }
        input_raw_df = input_raw_df.fillna(pd.Series(fallback_values))

    input_scaled_df = pd.DataFrame(
        classification_scaler.transform(input_raw_df),
        columns=model_features,
    )

    return input_scaled_df, updated

def predict_productivity(user_input: dict[str, Any]) -> dict[str, Any]:
    input_scaled_df, updated = build_model_input(user_input)

    prediction_encoded = prediction_model.predict(input_scaled_df)[0]
    prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]

    probabilities = prediction_model.predict_proba(input_scaled_df)[0]
    probability_df = pd.DataFrame(
        {
            "Productivity Level": label_encoder.classes_,
            "Probability (%)": probabilities * 100,
        }
    ).sort_values("Probability (%)", ascending=False, ignore_index=True)

    return {
        "prediction": prediction_label,
        "confidence": float(np.max(probabilities) * 100),
        "probability_df": probability_df,
        "updated_input": updated,
    }


def generate_patterns(user_input: dict[str, Any]) -> list[str]:
    patterns: list[str] = []

    if float(user_input.get("perceived_productivity_score", 0)) <= 3:
        patterns.append("Low self-perceived productivity")
    elif float(user_input.get("perceived_productivity_score", 0)) >= 8:
        patterns.append("Strong self-perceived productivity")

    if float(user_input.get("job_satisfaction_score", 0)) <= 4:
        patterns.append("Low work/study satisfaction")

    if (
        float(user_input.get("work_hours_per_day", 0)) >= 10
        and float(user_input.get("stress_level", 0)) >= 7
    ):
        patterns.append("High workload and stress")

    if (
        float(user_input.get("days_feeling_burnout_per_month", 0)) >= 8
        and float(user_input.get("stress_level", 0)) >= 7
    ):
        patterns.append("Burnout-related risk pattern")

    if (
        float(user_input.get("sleep_hours", 0)) < 6
        and float(user_input.get("stress_level", 0)) >= 7
    ):
        patterns.append("Sleep and stress imbalance")

    if (
        float(user_input.get("daily_social_media_time", 0)) >= 4
        or float(user_input.get("screen_time_before_sleep", 0)) >= 2
        or float(user_input.get("number_of_notifications", 0)) >= 80
        or float(user_input.get("digital_load_index", 0)) >= 6
    ):
        patterns.append("Digital-load and interruption pattern")

    if (
        float(user_input.get("weekly_offline_hours", 0)) <= 10
        and float(user_input.get("days_feeling_burnout_per_month", 0)) >= 5
    ):
        patterns.append("Limited offline recovery")

    if (
        int(user_input.get("uses_focus_apps", 0)) == 1
        and int(user_input.get("has_digital_wellbeing_enabled", 0)) == 1
    ):
        patterns.append("Active digital self-management")

    return patterns or ["No dominant risk pattern detected"]

def generate_guidance(user_input: dict[str, Any], prediction: str) -> list[str]:
    guidance: list[str] = []

    if float(user_input.get("perceived_productivity_score", 0)) <= 3:
        guidance.append(
            "Track completed tasks before rating productivity so that self-assessment is supported by observable output."
        )

    if float(user_input.get("job_satisfaction_score", 0)) <= 4:
        guidance.append(
            "Review task clarity, engagement, and feedback; break large tasks into smaller visible milestones."
        )

    if (
        float(user_input.get("work_hours_per_day", 0)) >= 10
        or float(user_input.get("stress_level", 0)) >= 7
    ):
        guidance.append(
            "Use shorter focused work blocks and planned recovery periods instead of extending continuous work time."
        )

    if float(user_input.get("days_feeling_burnout_per_month", 0)) >= 8:
        guidance.append(
            "Prioritise workload boundaries and recovery routines before increasing productivity targets."
        )

    if float(user_input.get("sleep_hours", 0)) < 6:
        guidance.append(
            "Protect sufficient sleep time to support attention and recovery."
        )

    if (
        float(user_input.get("digital_load_index", 0)) >= 6
        or float(user_input.get("number_of_notifications", 0)) >= 80
    ):
        guidance.append(
            "Reduce interruption load by muting non-essential notifications, batching message checks, and limiting pre-sleep screen exposure."
        )

    if float(user_input.get("weekly_offline_hours", 0)) <= 10:
        guidance.append(
            "Gradually increase awake non-screen recovery time through exercise, meals, hobbies, family time, or outdoor activity."
        )

    if not guidance:
        if prediction == "High":
            guidance.append(
                "Maintain the current balance of work, recovery, satisfaction, and digital self-management."
            )
        else:
            guidance.append(
                "Use the what-if simulation to identify the smallest practical change associated with a better predicted outcome."
            )

    return guidance[:5]


def run_what_if_simulation(user_input: dict[str, Any], base_result: dict[str, Any]) -> pd.DataFrame:
    base_prediction = str(base_result["prediction"])
    base_probability_df = base_result["probability_df"]
    base_probabilities = dict(
        zip(
            base_probability_df["Productivity Level"],
            base_probability_df["Probability (%)"],
        )
    )

    target_class = "Medium" if base_prediction == "Low" else "High"
    base_target_probability = float(base_probabilities.get(target_class, 0))

    scenarios: list[tuple[str, dict[str, Any]]] = []

    s1 = user_input.copy()
    s1["perceived_productivity_score"] = clamp(
        float(s1.get("perceived_productivity_score", 5)) + 2, 1, 10
    )
    scenarios.append(("Increase perceived productivity score by 2", s1))

    s2 = user_input.copy()
    s2["job_satisfaction_score"] = clamp(
        float(s2.get("job_satisfaction_score", 5)) + 2, 1, 10
    )
    scenarios.append(("Increase work/study satisfaction by 2", s2))

    s3 = user_input.copy()
    s3["stress_level"] = clamp(float(s3.get("stress_level", 5)) - 2, 1, 10)
    scenarios.append(("Reduce stress level by 2", s3))

    s4 = user_input.copy()
    s4["days_feeling_burnout_per_month"] = clamp(
        float(s4.get("days_feeling_burnout_per_month", 10)) - 5, 0, 30
    )
    scenarios.append(("Reduce burnout days by 5", s4))

    s5 = user_input.copy()
    s5["sleep_hours"] = clamp(float(s5.get("sleep_hours", 7)) + 1.5, 0, 12)
    scenarios.append(("Increase daily sleep by 1.5 hours", s5))

    s6 = user_input.copy()
    s6["weekly_offline_hours"] = clamp(
        float(s6.get("weekly_offline_hours", 10)) + 5, 0, 80
    )
    scenarios.append(("Increase weekly offline time by 5 hours", s6))

    s7 = user_input.copy()
    s7["daily_social_media_time"] = clamp(
        float(s7.get("daily_social_media_time", 3)) - 2, 0, 12
    )
    s7["screen_time_before_sleep"] = clamp(
        float(s7.get("screen_time_before_sleep", 1)) - 1, 0, 8
    )
    s7["number_of_notifications"] = clamp(
        float(s7.get("number_of_notifications", 60)) - 50, 0, 300
    )
    scenarios.append(("Reduce digital interruptions", s7))

    s8 = user_input.copy()
    s8["job_satisfaction_score"] = clamp(
        float(s8.get("job_satisfaction_score", 5)) + 2, 1, 10
    )
    s8["stress_level"] = clamp(float(s8.get("stress_level", 5)) - 2, 1, 10)
    s8["days_feeling_burnout_per_month"] = clamp(
        float(s8.get("days_feeling_burnout_per_month", 10)) - 5, 0, 30
    )
    s8["sleep_hours"] = clamp(float(s8.get("sleep_hours", 7)) + 1, 0, 12)
    s8["weekly_offline_hours"] = clamp(
        float(s8.get("weekly_offline_hours", 10)) + 5, 0, 80
    )
    scenarios.append(("Combined wellbeing improvement", s8))

    rows: list[dict[str, Any]] = []
    for scenario_name, scenario_input in scenarios:
        result = predict_productivity(scenario_input)
        scenario_probabilities = dict(
            zip(
                result["probability_df"]["Productivity Level"],
                result["probability_df"]["Probability (%)"],
            )
        )
        scenario_target_probability = float(
            scenario_probabilities.get(target_class, 0)
        )
        probability_change = scenario_target_probability - base_target_probability
        class_changed = str(result["prediction"]) != base_prediction

        rows.append(
            {
                "Scenario": scenario_name,
                "Scenario Prediction": result["prediction"],
                "Class Changed": "Yes" if class_changed else "No",
                "Target Class": target_class,
                "Target Probability Before (%)": round(base_target_probability, 2),
                "Target Probability After (%)": round(scenario_target_probability, 2),
                "Probability Change (pp)": round(probability_change, 2),
                "Constructed Daily Balance Score": round(
                    float(result["updated_input"].get("work_life_balance_score", 0)), 2
                ),
                "Priority Score": int(class_changed) * 1000 + probability_change,
            }
        )
    result_df = pd.DataFrame(rows).sort_values(
        "Priority Score", ascending=False, ignore_index=True
    )
    result_df.insert(0, "Priority Rank", range(1, len(result_df) + 1))
    return result_df.drop(columns=["Priority Score"])

def default_value(feature: str, fallback: float) -> float:
    value = raw_default_feature_values.get(feature, fallback)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)

# Header and system framing
st.markdown(
    '<div class="main-title">Intelligent Productivity Decision Support System</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Individual-level real-time prediction, probability interpretation, personalised guidance, and what-if simulation using the final tuned XGBoost model.</div>',
    unsafe_allow_html=True,
)

prediction_tab, system_tab, findings_tab = st.tabs([
    "Real-Time Decision Support",
    "System and Model Information",
    "Key Findings and Results",
])

# Main prediction tab
with prediction_tab:
    st.caption(
        "Enter representative routine values. The system automatically constructs Digital Load Index, "
        "Constructed Daily Balance Score, category indicators, and other model-required features. "
        "Outputs are analytical decision support and should not be interpreted as medical, clinical, or causal conclusions."
    )

    user_input = raw_default_feature_values.copy()

    st.markdown("### 1. Profile context - optional")

    st.info(
        "Privacy notice: User-entered values are processed only for the current "
        "decision-support result and are not stored by this academic prototype. "
        "Data are exported only when the user selects the download option."
    )

    profile_col1, profile_col2, profile_col3, profile_col4 = st.columns(4)

    with profile_col1:
        if "age" in model_features:
            user_input["age"] = st.slider(
                "Age",
                min_value=18.0,
                max_value=65.0,
                value=default_value("age", 35),
                step=1.0,
            )

    with profile_col2:
        user_input["_selected_gender"] = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"],
        )

    with profile_col3:
        user_input["_selected_job_type"] = st.selectbox(
            "Job Type",
            [
                "Education",
                "Finance",
                "Health",
                "IT",
                "Student",
                "Unemployed",
            ],
        )

    with profile_col4:
        user_input["_selected_platform"] = st.selectbox(
            "Main Social Platform",
            [
                "Facebook",
                "Instagram",
                "Telegram",
                "TikTok",
                "Twitter",
            ],
        )


    st.markdown("### 2. Productivity, behaviour, and wellbeing inputs")
    col1, col2, col3 = st.columns(3)

    with col1:
        user_input["perceived_productivity_score"] = st.slider(
            "Perceived Productivity Score",
            1.0,
            10.0,
            default_value("perceived_productivity_score", 5),
            0.1,
        )
        user_input["job_satisfaction_score"] = st.slider(
            "Work/Study Satisfaction Score",
            1.0,
            10.0,
            default_value("job_satisfaction_score", 5),
            0.1,
        )
        user_input["stress_level"] = st.slider(
            "Daily Stress Level",
            1.0,
            10.0,
            default_value("stress_level", 5),
            0.1,
        )
        user_input["work_hours_per_day"] = st.slider(
            "Daily Work/Study Hours",
            0.0,
            16.0,
            default_value("work_hours_per_day", 7),
            0.5,
        )
        if "breaks_during_work" in model_features:
            user_input["breaks_during_work"] = st.slider(
                "Work Breaks per Day",
                0.0,
                15.0,
                default_value("breaks_during_work", 5),
                1.0,
            )

    with col2:
        user_input["sleep_hours"] = st.slider(
            "Daily Sleep Duration (Hours)",
            0.0,
            12.0,
            default_value("sleep_hours", 6.5),
            0.5,
        )
        user_input["days_feeling_burnout_per_month"] = st.slider(
            "Burnout Days per Month",
            0.0,
            30.0,
            default_value("days_feeling_burnout_per_month", 15),
            1.0,
        )
        user_input["weekly_offline_hours"] = st.slider(
            "Weekly Awake Offline Hours",
            0.0,
            80.0,
            default_value("weekly_offline_hours", 10),
            1.0,
            help="Awake non-screen time; sleeping time is excluded.",
        )
        if "coffee_consumption_per_day" in model_features:
            user_input["coffee_consumption_per_day"] = st.slider(
                "Coffee Consumption per Day",
                0.0,
                10.0,
                default_value("coffee_consumption_per_day", 2),
                1.0,
            )

    with col3:
        user_input["daily_social_media_time"] = st.slider(
            "Daily Social Media Time (Hours)",
            0.0,
            12.0,
            default_value("daily_social_media_time", 3),
            0.5,
        )
        user_input["screen_time_before_sleep"] = st.slider(
            "Pre-Sleep Screen Time (Hours)",
            0.0,
            8.0,
            default_value("screen_time_before_sleep", 1),
            0.5,
        )
        user_input["number_of_notifications"] = st.slider(
            "Daily Notifications",
            0.0,
            300.0,
            default_value("number_of_notifications", 60),
            5.0,
        )
        user_input["has_digital_wellbeing_enabled"] = st.selectbox(
            "Screen-Time Tracking Enabled",
            [0, 1],
            index=int(default_value("has_digital_wellbeing_enabled", 0)),
            format_func=lambda value: "Yes" if value == 1 else "No",
        )
        user_input["uses_focus_apps"] = st.selectbox(
            "Uses Focus Mode / Focus Apps",
            [0, 1],
            index=int(default_value("uses_focus_apps", 0)),
            format_func=lambda value: "Yes" if value == 1 else "No",
        )

    calculated_input = update_engineered_features(user_input)

    st.markdown("### 3. System-calculated indicators")
    indicator_col1, indicator_col2, indicator_col3 = st.columns(3)
    indicator_col1.metric(
        "Digital Load Index",
        f"{float(calculated_input.get('digital_load_index', 0)):.2f}",
    )
    indicator_col2.metric(
        "Constructed Daily Balance Score",
        f"{float(calculated_input.get('work_life_balance_score', 0)):.2f}",
    )
    indicator_col3.metric(
        "Digital Self-Management Score",
        f"{int(calculated_input.get('focus_support_score', 0))} / 2",
    )

    st.caption(
        "Negative Constructed Daily Balance Score indicate that work/study time exceeds the combined daily sleep and estimated offline time."
    )

    if st.button("Generate Decision Support Result", type="primary", use_container_width=True):
        try:
            result = predict_productivity(user_input)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        st.markdown("---")
        st.markdown("### 4. Prediction and probability")

        prediction = str(result["prediction"])
        confidence = float(result["confidence"])
        probability_df = result["probability_df"].copy()
        updated_input = result["updated_input"]

        productivity_colors = {
            "High": "#22C55E",
            "Medium": "#3B82F6",
            "Low": "#F59E0B",
        }

        result_col1, result_col2 = st.columns([1, 2])

        with result_col1:
            if prediction == "High":
                st.success(f"Predicted Productivity Level: {prediction}")
            elif prediction == "Medium":
                st.info(f"Predicted Productivity Level: {prediction}")
            else:
                st.warning(f"Predicted Productivity Level: {prediction}")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%",
            )

        with result_col2:
            probability_chart = px.bar(
                probability_df,
                x="Probability (%)",
                y="Productivity Level",
                orientation="h",
                color="Productivity Level",
                color_discrete_map=productivity_colors,
                text="Probability (%)",
                title="Class Probability Distribution",
                category_orders={
                    "Productivity Level": [
                        "High",
                        "Medium",
                        "Low",
                    ]
                },
            )
            probability_chart.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
            )

            probability_chart.update_layout(
                xaxis=dict(
                    title="Probability (%)",
                    range=[0, 100],
                ),
                yaxis=dict(
                    title="Productivity Level",
                    autorange="reversed",
                ),
                title_x=0.02,
                showlegend=False,
                margin=dict(r=80),
            )

            st.plotly_chart(
                probability_chart,
                use_container_width=True,
            )
        st.caption(
            "The model strongly uses self-perceived productivity and work/study satisfaction alongside digital, lifestyle, wellbeing, and profile features."
        )

        st.markdown("### 5. Key patterns and guidance")
        patterns = generate_patterns(updated_input)
        guidance = generate_guidance(updated_input, prediction)

        pattern_col, guidance_col = st.columns(2)
        with pattern_col:
            st.markdown("**Detected patterns**")
            for pattern in patterns:
                st.write(f"• {pattern}")

        with guidance_col:
            st.markdown("**Priority guidance**")
            for number, item in enumerate(guidance, start=1):
                st.write(f"{number}. {item}")

        st.markdown("### 6. What-if improvement simulation")
        st.caption(
            "The simulation changes user-controllable inputs and automatically recalculates all engineered features. "
            "It shows predictive associations, not guaranteed causal outcomes."
        )

        what_if_df = run_what_if_simulation(user_input, result)
        st.dataframe(what_if_df, use_container_width=True, hide_index=True)

        st.markdown("### 7. Downloadable decision-support summary")
        report = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Predicted Productivity Level": prediction,
            "Prediction Confidence (%)": round(confidence, 2),
            "Digital Load Index": round(float(updated_input.get("digital_load_index", 0)), 2),
            "Constructed Daily Balance Score": round(float(updated_input.get("work_life_balance_score", 0)), 2),
            "Digital Self-Management Score": int(updated_input.get("focus_support_score", 0)),
            "Detected Patterns": "; ".join(patterns),
            "Priority Guidance": " | ".join(guidance),
        }
        for _, row in probability_df.iterrows():
            report[f"Probability - {row['Productivity Level']} (%)"] = round(
                float(row["Probability (%)"]), 2
            )

        report_df = pd.DataFrame([report])
        st.download_button(
            "Download Decision-Support Summary as CSV",
            data=report_df.to_csv(index=False).encode("utf-8"),
            file_name="productivity_decision_support_summary.csv",
            mime="text/csv",
        )

# System information tab
with system_tab:
    st.markdown("### System role")
    st.write(
        "This Streamlit application is the individual-level Intelligent Decision Support System. "
    )

    st.markdown("### Decision-support workflow")
    st.code(
        "Raw user inputs\n"
        "→ engineered indicators and encoded categories\n"
        "→ saved training-fitted scaler\n"
        "→ final tuned XGBoost classifier\n"
        "→ class probabilities\n"
        "→ pattern interpretation and guidance\n"
        "→ what-if simulation",
        language="text",
    )

    st.markdown("### Model information")
    info_col1, info_col2, info_col3, info_col4 = st.columns(4)
    info_col1.metric("Final Model", FINAL_METRICS["model"])
    info_col2.metric("Model Features", len(model_features))
    info_col3.metric("Output Classes", len(label_encoder.classes_))
    info_col4.metric("System Status", "Ready")

    with st.expander("Technical implementation details", expanded=False):
        st.markdown("#### Loaded model artefacts")
        artefact_table = pd.DataFrame(
            {
                "Component": [
                    "Final prediction model",
                    "Model feature schema",
                    "Raw default values",
                    "Streamlit input schema",
                    "Target label encoder",
                    "Training-fitted scaler",
                ],
                "File": list(ARTIFACT_FILES.values()),
                "Status": ["Loaded"] * len(ARTIFACT_FILES),
            }
        )
        st.dataframe(artefact_table, use_container_width=True, hide_index=True)
        st.caption(
            "These artefacts preserve the final model, feature order, default values, "
            "class mapping, and training-fitted scaling used in the completed notebook."
        )

    st.warning(
        "This is an academic decision-support prototype. Predictions and guidance are not "
        "medical, clinical, employment, or causal determinations."
    )

# Key findings and results tab
with findings_tab:
    st.markdown("### Key Findings and Research Outcomes")
    st.caption(
        "This section consolidates the principal analytical findings, behavioural segmentation "
        "results, and predictive modelling evidence produced by the study."
    )

    dashboard_df = load_optional_csv(RESULT_FILES["dashboard"])
    predictors_df = load_optional_csv(RESULT_FILES["predictors"])

    # Headline project results
    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("Analysed Records", f"{FINAL_METRICS['records']:,}")
    metric_col2.metric("Selected Model", FINAL_METRICS["model"])
    metric_col3.metric("Test Accuracy", f"{FINAL_METRICS['accuracy']:.2f}%")
    metric_col4.metric("Weighted F1-Score", f"{FINAL_METRICS['f1']:.2f}%")
    metric_col5.metric("Weighted ROC-AUC", f"{FINAL_METRICS['roc_auc']:.2f}%")

    # Digital habits, wellbeing, and productivity relationships
    st.markdown("#### Digital habits, wellbeing, and productivity relationships")
    relationship_col1, relationship_col2 = st.columns(2)

    with relationship_col1:
        if predictors_df is None:
            predictors_df = pd.DataFrame(
                {
                    "Predictor": [
                        "Perceived Productivity Score",
                        "Job Satisfaction Score",
                        "Social Media Intensity: Low",
                        "Uses Focus Apps",
                        "Age Group: Older Adult",
                    ],
                    "Importance": [0.5618, 0.1724, 0.0122, 0.0120, 0.0108],
                }
            )
        else:
            predictors_df = predictors_df.copy()
            if "Feature" in predictors_df.columns and "Predictor" not in predictors_df.columns:
                predictors_df = predictors_df.rename(columns={"Feature": "Predictor"})
            if "Importance_Percentage" in predictors_df.columns:
                predictors_df["Importance"] = predictors_df["Importance_Percentage"] / 100.0

        if {"Predictor", "Importance"}.issubset(predictors_df.columns):
            top_predictors = (
                predictors_df.nlargest(10, "Importance")
                .sort_values("Importance", ascending=True)
            )
            predictor_chart = px.bar(
                top_predictors,
                x="Importance",
                y="Predictor",
                orientation="h",
                text=top_predictors["Importance"].map(lambda value: f"{value * 100:.2f}%"),
                title="Top Predictors of Productivity Classification",
            )
            predictor_chart.update_layout(
                xaxis_title="Feature Importance",
                yaxis_title="Predictor",
                xaxis_tickformat=".0%",
                title_x=0.02,
                showlegend=False,
                margin=dict(l=20, r=70, t=60, b=40),
            )
            predictor_chart.update_traces(textposition="outside")
            st.plotly_chart(predictor_chart, use_container_width=True)
        else:
            st.info("Top-predictor information is unavailable.")

    with relationship_col2:
        category_chart = px.pie(
            FEATURE_CATEGORY_IMPORTANCE,
            names="Feature Category",
            values="Combined Importance (%)",
            hole=0.45,
            title="Predictive Importance by Feature Category",
        )
        category_chart.update_traces(
            textposition="outside",
            textinfo="percent+label",
        )
        category_chart.update_layout(
            title_x=0.02,
            legend_title="Feature Category",
        )
        st.plotly_chart(category_chart, use_container_width=True)

    st.info(
        "Productivity classification was most strongly associated with self-perceived productivity "
        "and job/study satisfaction. Digital behaviour variables contributed additional predictive "
        "information, but their individual effects were comparatively small. The reduced "
        f"perception-feature experiment achieved {REDUCED_FEATURE_RESULTS['accuracy']:.2f}% accuracy, "
        f"{REDUCED_FEATURE_RESULTS['f1']:.2f}% weighted F1-score, and "
        f"{REDUCED_FEATURE_RESULTS['roc_auc']:.2f}% ROC-AUC, showing that digital habits and the "
        "remaining lifestyle features alone provided limited class-separation ability in this dataset."
    )

    # Behavioural segmentation
    st.markdown("#### Exploratory behavioural segmentation")

    cluster_colors = {
        "Lower Break Frequency": "#14B8A6",
        "Higher Break Frequency": "#F59E0B",
    }

    cluster_col1, cluster_col2 = st.columns(2)

    with cluster_col1:
        cluster_size_chart = px.bar(
            CLUSTER_PROFILE,
            x="Individuals",
            y="Cluster Profile",
            orientation="h",
            color="Cluster Profile",
            color_discrete_map=cluster_colors,
            text="Individuals",
            title="Exploratory Cluster Distribution",
            category_orders={
                "Cluster Profile": [
                    "Lower Break Frequency",
                    "Higher Break Frequency",
                ]
            },
        )

        cluster_size_chart.update_traces(
            textposition="outside",
            cliponaxis=False,
        )

        cluster_size_chart.update_layout(
            xaxis_title="Number of Individuals",
            yaxis=dict(
                title="Cluster Profile",
                autorange="reversed",
            ),
            title_x=0.02,
            showlegend=False,
            margin=dict(r=80),
        )

        st.plotly_chart(
            cluster_size_chart,
            use_container_width=True,
        )

    with cluster_col2:
        break_chart = px.bar(
            CLUSTER_PROFILE,
            x="Average Work Breaks",
            y="Cluster Profile",
            orientation="h",
            color="Cluster Profile",
            color_discrete_map=cluster_colors,
            text="Average Work Breaks",
            title="Average Work Breaks by Cluster",
            category_orders={
                "Cluster Profile": [
                    "Lower Break Frequency",
                    "Higher Break Frequency",
                ]
            },
        )

        break_chart.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            cliponaxis=False,
        )

        break_chart.update_layout(
            xaxis_title="Average Work Breaks",
            yaxis=dict(
                title="Cluster Profile",
                autorange="reversed",
            ),
            title_x=0.02,
            showlegend=False,
            margin=dict(r=80),
        )

        st.plotly_chart(
            break_chart,
            use_container_width=True,
        )

    styled_cluster_profile = (
        CLUSTER_PROFILE.rename(
            columns={
                "Individuals": "Number of Individuals",
                "Average Daily Social Media Time": "Avg. Social Media Hours",
                "Average Burnout Days": "Avg. Burnout Days",
                "Average Weekly Offline Hours": "Avg. Offline Hours",
                "Average Productivity Score": "Avg. Productivity",
            }
        )
        .style
        .format(
            {
                "Number of Individuals": "{:,.0f}",
                "Average Work Breaks": "{:.2f}",
                "Avg. Social Media Hours": "{:.2f}",
                "Avg. Burnout Days": "{:.2f}",
                "Avg. Offline Hours": "{:.2f}",
                "Avg. Productivity": "{:.2f}",
            }
        )
    )

    st.dataframe(
        styled_cluster_profile,
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        f"K-Means identified two almost equally sized exploratory groups. The clearest distinction "
        "was work-break frequency, averaging 2.27 breaks in the lower-frequency group and 7.76 in "
        "the higher-frequency group. Social-media use, burnout, offline time, and productivity were "
        f"otherwise broadly similar. The silhouette score of {FINAL_METRICS['silhouette']:.4f} "
        "indicates substantial overlap, so the groups represent broad behavioural tendencies rather "
        "than sharply separated user types."
    )

    # Predictive modelling and reliability
    st.markdown("#### Predictive modelling performance and reliability")
    model_col1, model_col2 = st.columns(2)

    with model_col1:
        model_long = MODEL_COMPARISON.melt(
            id_vars="Model",
            value_vars=["Accuracy (%)", "Weighted F1-Score (%)", "ROC-AUC (%)"],
            var_name="Evaluation Metric",
            value_name="Score (%)",
        )
        model_chart = px.bar(
            model_long,
            x="Score (%)",
            y="Model",
            color="Evaluation Metric",
            orientation="h",
            barmode="group",
            title="Machine Learning Model Comparison",
            range_x=[75, 100],
        )
        model_chart.update_layout(
            xaxis_title="Performance (%)",
            yaxis_title="Model",
            legend_title="Evaluation Metric",
            title_x=0.02,
        )
        st.plotly_chart(model_chart, use_container_width=True)

    with model_col2:
        split_long = SPLIT_RESULTS.melt(
            id_vars="Data Split",
            value_vars=["Test Accuracy (%)", "Test F1-Score (%)", "Test ROC-AUC (%)"],
            var_name="Evaluation Metric",
            value_name="Score (%)",
        )
        split_chart = px.line(
            split_long,
            x="Data Split",
            y="Score (%)",
            color="Evaluation Metric",
            markers=True,
            title="Performance Across Alternative Data Splits",
            range_y=[85, 100],
        )
        split_chart.update_layout(
            xaxis_title="Train : Validation : Test",
            yaxis_title="Performance (%)",
            legend_title="Evaluation Metric",
            title_x=0.02,
        )
        st.plotly_chart(split_chart, use_container_width=True)

    prediction_col1, prediction_col2 = st.columns([1.35, 1])

    with prediction_col1:
        if (
            dashboard_df is not None
            and {"Actual_Productivity", "Predicted_Productivity"}.issubset(dashboard_df.columns)
        ):
            test_df = dashboard_df.copy()
            if "Dataset_Type" in test_df.columns:
                test_df = test_df[test_df["Dataset_Type"] == "Test"].copy()

            comparison = (
                test_df.groupby(["Actual_Productivity", "Predicted_Productivity"])
                .size()
                .reset_index(name="Number of Test Records")
            )
            comparison_chart = px.bar(
                comparison,
                x="Number of Test Records",
                y="Actual_Productivity",
                color="Predicted_Productivity",
                orientation="h",
                barmode="group",
                text="Number of Test Records",
                title="Actual versus Predicted Productivity Levels",
                category_orders={
                    "Actual_Productivity": ["High", "Medium", "Low"],
                    "Predicted_Productivity": ["High", "Medium", "Low"],
                },
            )
            comparison_chart.update_layout(
                xaxis_title="Number of Test Records",
                yaxis_title="Actual Productivity Level",
                legend_title="Predicted Level",
                title_x=0.02,
            )
            st.plotly_chart(comparison_chart, use_container_width=True)
        else:
            st.info(
                "The final model achieved 87.88% test accuracy, 87.86% weighted F1-score, "
                "and 97.01% weighted ROC-AUC."
            )

    with prediction_col2:
        st.markdown("##### Overall modelling conclusion")
        st.write(
            "The ensemble models produced the strongest classification results. Tuned XGBoost was "
            "selected because it achieved the best overall balance of test accuracy, weighted "
            "F1-score, and ROC-AUC."
        )
        st.write(
            "Results across the alternative train-validation-test configurations remained close, "
            "with test accuracy between 87.70% and 88.04%. This supports reasonable stability across "
            "different data partitions."
        )
        st.write(
            "The final model therefore provides reliable productivity classification for the study "
            "dataset when digital habits are considered together with lifestyle, wellbeing, "
            "satisfaction, demographic, and self-perception information."
        )

    # Integrated research outcomes
    st.markdown("#### Integrated research outcomes")
    outcome_col1, outcome_col2, outcome_col3 = st.columns(3)

    with outcome_col1:
        st.markdown("**Productivity relationships**")
        st.write(
            "The analysis identified meaningful predictive associations across digital habits, "
            "wellbeing, satisfaction, and self-perception. Perceived productivity and job/study "
            "satisfaction were the strongest indicators, while digital behaviour added smaller but "
            "relevant contributions."
        )

    with outcome_col2:
        st.markdown("**Behavioural patterns**")
        st.write(
            "Clustering separated individuals into lower and higher work-break-frequency groups. "
            "The two groups were balanced but substantially overlapped, demonstrating that the "
            "dataset contained broad behavioural tendencies rather than strongly distinct segments."
        )

    with outcome_col3:
        st.markdown("**Most reliable prediction approach**")
        st.write(
            "Among Logistic Regression, Decision Tree, Random Forest, and XGBoost, the tuned XGBoost "
            "classifier provided the most reliable overall predictive performance and was selected "
            "for deployment in the decision-support prototype."
        )

    st.caption(
        "All findings represent statistical associations and predictive evidence from the study "
        "dataset. They do not establish causal, medical, clinical, or employment conclusions."
    )


st.markdown("---")
st.caption(
    "FYP Intelligent Decision Support System for digital habits and productivity analysis."
)
st.caption(
    "Developed by Hong Xiang Lin for the Final Year Project: "
    "Investigating the Influence of Digital Habits on Individual Productivity "
    "Using Machine Learning Models."
)