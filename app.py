import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import os
import sqlite3
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Human Behaviour Prediction",
    page_icon="🧠",
    layout="wide"
)

# ===== NEW: Database + Suggestions code =====
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prediction_history.db")


# ---------- Database ----------
def init_db():
    """Creates prediction_history.db and the table if they don't exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sleep_hours REAL,
                deep_sleep_hours REAL,
                daily_steps INTEGER,
                calories_burned REAL,
                screen_time REAL,
                working_hours REAL,
                predicted_category TEXT,
                predicted_cluster INTEGER,
                created_at TEXT
            )
        """)


def save_prediction(sleep, deep_sleep, steps, calories, screen, work, category, cluster):
    """Saves one prediction. Call this right after the model predicts."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO predictions
               (sleep_hours, deep_sleep_hours, daily_steps, calories_burned,
                screen_time, working_hours, predicted_category, predicted_cluster, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sleep, deep_sleep, steps, calories, screen, work,
             category, int(cluster), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )


def get_history(limit=50):
    """Returns the latest predictions (newest first) as a list of dicts."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def clear_history():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM predictions")


# ---------- Recommendations ----------
def get_suggestions(sleep, deep_sleep, steps, calories, screen, work):
    """Rule-based general lifestyle suggestions (not medical advice)."""
    tips = []
    if sleep < 7:
        tips.append("Try maintaining a regular sleep schedule.")
    if deep_sleep < 1.5:
        tips.append("Reduce caffeine and screen use before bed to improve sleep quality.")
    if steps < 5000:
        tips.append("Gradually increase daily walking.")
    if calories < 1800:
        tips.append("Add light physical activity to raise your daily energy expenditure.")
    if screen > 6:
        tips.append("Take regular screen breaks (for example, every 30-60 minutes).")
    if work > 8:
        tips.append("Include short breaks during work.")
    if not tips:
        tips.append("Your routine looks balanced. Keep up the good habits!")
    return tips

# ===== END NEW CODE =====

# Load dataset and model
data = pd.read_csv("real_clustered_lifestyle.csv")
model = joblib.load("random_forest_model.pkl")

# Lifestyle category names
lifestyle_names = {
    0: "Low Activity & Short Sleep",
    1: "Active & Healthy Routine",
    2: "Moderate Activity & Screen-Oriented",
    3: "Active but Sleep-Deprived"
}

data["Lifestyle_Category"] = data["Lifestyle_Cluster"].map(
    lifestyle_names
)

# Title
st.title("🧠 AI-Based Human Behaviour and Lifestyle Pattern Prediction System")

st.write(
    "An intelligent system that analyses lifestyle patterns "
    "using Machine Learning algorithms."
)

st.markdown("---")

# Dataset Overview
st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(data))
col2.metric("Lifestyle Groups", 4)
col3.metric("Total Features", 6)

st.markdown("---")

# Cluster Distribution
st.header("📈 Lifestyle Cluster Distribution")

cluster_counts = data["Lifestyle_Category"].value_counts()

fig, ax = plt.subplots(figsize=(10, 5))

cluster_counts.plot(kind="bar", ax=ax)

ax.set_xlabel("Lifestyle Categories")
ax.set_ylabel("Number of Records")
ax.set_title("Distribution of Lifestyle Groups")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

st.pyplot(fig)

# Pie Chart
st.header("Lifestyle Group Percentage")

fig, ax = plt.subplots()

ax.pie(
    cluster_counts,
    labels=cluster_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

ax.set_title("Lifestyle Group Distribution")

st.pyplot(fig)

# Lifestyle Analysis
st.header("🔍 Lifestyle Group Analysis")

features = [
    "Sleep Hours",
    "Deep Sleep Hours",
    "Steps",
    "Calories Burned",
    "Screen Time",
    "Daily Working Hours"
]

analysis = data.groupby("Lifestyle_Category")[features].mean().round(2)

st.dataframe(analysis, width="stretch")

# Sleep Analysis
st.header("😴 Sleep Pattern Analysis")

st.bar_chart(
    analysis["Sleep Hours"]
)

# Physical Activity
st.header("🚶 Physical Activity Analysis")

st.bar_chart(
    analysis["Steps"]
)

# Screen Time
st.header("📱 Screen Time Analysis")

st.bar_chart(
    analysis["Screen Time"]
)

st.markdown("---")

# Prediction
st.header("🔮 Predict Lifestyle Pattern")

st.write("Enter your daily lifestyle details below.")

sleep = st.number_input(
    "Sleep Hours", 0.0, 24.0, 7.0
)

deep_sleep = st.number_input(
    "Deep Sleep Hours", 0.0, 24.0, 2.0
)

steps = st.number_input(
    "Daily Steps", 0, 50000, 5000
)

calories = st.number_input(
    "Calories Burned", 0, 10000, 2000
)

screen_time = st.number_input(
    "Screen Time", 0.0, 24.0, 5.0
)

working_hours = st.number_input(
    "Daily Working Hours", 0.0, 24.0, 8.0
)

if st.button("Predict Lifestyle"):

    input_data = pd.DataFrame([[
        sleep,
        deep_sleep,
        steps,
        calories,
        screen_time,
        working_hours
    ]], columns=features)

    prediction = model.predict(input_data)[0]

    category = lifestyle_names[prediction]

    st.success("Prediction Completed Successfully!")

    st.subheader("Your Predicted Lifestyle Category")

    st.info(category)

    st.write("Predicted Cluster:", prediction)

    # NEW: save this prediction to SQLite (prediction_history.db)
    save_prediction(
        sleep,
        deep_sleep,
        steps,
        calories,
        screen_time,
        working_hours,
        category,
        prediction
    )

    # NEW: lifestyle improvement suggestions
    st.subheader("💡 Your Lifestyle Improvement Suggestions")

    for tip in get_suggestions(
        sleep, deep_sleep, steps, calories, screen_time, working_hours
    ):
        st.write(f"- {tip}")

    st.caption("These are general lifestyle suggestions, not medical advice.")

st.markdown("---")

# NEW: Prediction History
st.header("📂 Prediction History")

history = get_history()

if history:
    history_df = pd.DataFrame(history).rename(columns={
        "sleep_hours": "Sleep Hours",
        "deep_sleep_hours": "Deep Sleep Hours",
        "daily_steps": "Daily Steps",
        "calories_burned": "Calories Burned",
        "screen_time": "Screen Time",
        "working_hours": "Working Hours",
        "predicted_category": "Predicted Category",
        "predicted_cluster": "Cluster",
        "created_at": "Date & Time"
    }).drop(columns=["id"])

    st.dataframe(history_df, width="stretch")

    if st.button("Clear History"):
        clear_history()
        st.rerun()
else:
    st.info("No predictions saved yet.")

st.markdown("---")

st.caption(
    "Developed as an MCA Machine Learning Project"
)