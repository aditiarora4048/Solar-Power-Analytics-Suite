import streamlit as st
import pandas as pd
import joblib
import json
import requests

st.set_page_config(
    page_title="Solar Power Analytics Suite",
    page_icon="☀️",
    layout="wide"
)

# =========================================================
# LOAD MODELS
# =========================================================
reg_model = joblib.load("models/regression_model.pkl")
svm_model = joblib.load("models/svm_model.pkl")
nb_model = joblib.load("models/nb_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoder = joblib.load("models/label_encoder.pkl")

# =========================================================
# THEMES
# =========================================================
THEMES = {
    "Midnight Blue": {
        "bg": "#0B1020",
        "bg_soft": "#11182D",
        "card": "rgba(255,255,255,0.06)",
        "card2": "rgba(255,255,255,0.09)",
        "text": "#F8FAFC",
        "muted": "#B6C2D9",
        "border": "rgba(255,255,255,0.12)",
        "accent": "#00C2FF",
        "accent2": "#7C3AED",
    },
    "Sunset Glow": {
        "bg": "#1A1028",
        "bg_soft": "#241339",
        "card": "rgba(255,255,255,0.07)",
        "card2": "rgba(255,255,255,0.10)",
        "text": "#FFF7ED",
        "muted": "#F4D9C6",
        "border": "rgba(255,255,255,0.13)",
        "accent": "#FF8A00",
        "accent2": "#FF3D81",
    },
    "Emerald Light": {
        "bg": "#F4FBF8",
        "bg_soft": "#EAF7F1",
        "card": "rgba(255,255,255,0.82)",
        "card2": "rgba(255,255,255,0.96)",
        "text": "#12372A",
        "muted": "#4E6E5D",
        "border": "rgba(18,55,42,0.10)",
        "accent": "#10B981",
        "accent2": "#0EA5E9",
    }
}

# =========================================================
# SESSION STATE DEFAULTS
# =========================================================
defaults = {
    "temperature": 28.0,
    "humidity": 50.0,
    "irradiance": 700.0,
    "wind_speed": 5.0,
    "panel_efficiency": 85.0,
    "prediction_mode": "Power Prediction",
    "health_model_choice": "SVM",
    "data_source": "Default Dataset",
    "theme_mode": "Midnight Blue",
    "show_projection": False,
    "forecast_days": 7,
    "use_live_weather": False,
    "city": "Delhi",
    "api_key": "",
    "weather_condition": "Not Loaded",
    "weather_error": "",
    "weather_success": "",
    "ai_explanation": "",
    "user_ai_question": "",
    "ai_answer": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =========================================================
# WEATHER FUNCTIONS
# =========================================================
def get_weather(city, api_key):
    if not api_key.strip():
        return None, "Please enter your OpenWeather API key."

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            error_msg = data.get("message", "Unable to fetch weather data.")
            return None, f"Weather API error: {error_msg}"

        weather_data = {
            "temp": float(data["main"]["temp"]),
            "humidity": float(data["main"]["humidity"]),
            "wind": float(data["wind"]["speed"]),
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"].title()
        }
        return weather_data, None

    except requests.exceptions.RequestException:
        return None, "Network error while fetching weather data."
    except Exception:
        return None, "Unexpected error while reading weather data."


def estimate_irradiance(condition):
    condition = condition.lower()

    if condition in ["clear"]:
        return 1000.0
    elif condition in ["clouds"]:
        return 500.0
    elif condition in ["rain", "drizzle", "thunderstorm"]:
        return 200.0
    elif condition in ["mist", "fog", "haze", "smoke"]:
        return 300.0
    elif condition in ["snow"]:
        return 250.0
    else:
        return 400.0


def fetch_weather_callback():
    weather_data, weather_error = get_weather(
        st.session_state["city"],
        st.session_state["api_key"]
    )

    if weather_error:
        st.session_state["weather_condition"] = "Failed to load"
        st.session_state["weather_error"] = weather_error
        st.session_state["weather_success"] = ""
    else:
        st.session_state["temperature"] = weather_data["temp"]
        st.session_state["humidity"] = weather_data["humidity"]
        st.session_state["wind_speed"] = weather_data["wind"]
        st.session_state["irradiance"] = estimate_irradiance(weather_data["condition"])
        st.session_state["weather_condition"] = weather_data["description"]
        st.session_state["weather_error"] = ""
        st.session_state["weather_success"] = f"Weather loaded for {st.session_state['city']}"

# =========================================================
# LOCAL GEN AI / PROMPT ENGINEERING FUNCTIONS
# =========================================================
def build_solar_prompt(
    temperature,
    humidity,
    irradiance,
    wind_speed,
    panel_efficiency,
    predicted_power,
    panel_health,
    weather_condition,
    projection_enabled,
    forecast_days
):
    projection_text = (
        f"Projection is enabled for {forecast_days} day(s)."
        if projection_enabled else
        "Projection is not enabled."
    )

    return f"""
You are a solar energy expert AI assistant.

Analyze the following solar system data:
- Temperature: {temperature:.1f} °C
- Humidity: {humidity:.1f} %
- Irradiance: {irradiance:.1f}
- Wind Speed: {wind_speed:.1f} m/s
- Panel Efficiency: {panel_efficiency:.1f} %
- Predicted Power Output: {predicted_power:.2f}
- Panel Health Status: {panel_health}
- Weather Condition: {weather_condition}
- {projection_text}

Tasks:
1. Explain why this power output is expected.
2. Explain how weather and environmental conditions affect performance.
3. Explain what the panel health status means.
4. Give 3 practical suggestions to improve solar performance.
5. Write a short conclusion.
""".strip()


def generate_local_ai_explanation(
    temperature,
    humidity,
    irradiance,
    wind_speed,
    panel_efficiency,
    predicted_power,
    panel_health,
    weather_condition,
    projection_enabled,
    forecast_days
):
    power_level = "low"
    if predicted_power > 500:
        power_level = "high"
    elif predicted_power > 300:
        power_level = "moderate"

    lines = []
    lines.append("### AI-Generated Solar Analysis")
    lines.append("")
    lines.append("#### 1. Power Output Explanation")

    if irradiance >= 850:
        lines.append(
            f"The predicted power output is **{predicted_power:.2f}**, which is relatively {power_level}. "
            "This is mainly because irradiance is very strong, meaning the panel is receiving high solar energy."
        )
    elif irradiance >= 500:
        lines.append(
            f"The predicted power output is **{predicted_power:.2f}**, which is {power_level}. "
            "The irradiance level is moderate, so power generation is also expected to be moderate."
        )
    else:
        lines.append(
            f"The predicted power output is **{predicted_power:.2f}**, which is {power_level}. "
            "Low irradiance is a major reason for reduced solar generation."
        )

    if temperature > 35:
        lines.append("Higher temperature may slightly reduce solar panel efficiency due to heat stress.")
    elif temperature < 10:
        lines.append("Lower temperature may help panel efficiency, but total output still depends strongly on sunlight availability.")
    else:
        lines.append("Temperature is within a workable range for panel operation.")

    if humidity > 70:
        lines.append("High humidity may negatively affect panel performance and is often associated with cloudy or rainy conditions.")
    elif humidity < 35:
        lines.append("Lower humidity supports better atmospheric clarity, which can help effective solar exposure.")
    else:
        lines.append("Humidity is at a moderate level and should have a limited negative effect.")

    if wind_speed > 8:
        lines.append("Wind speed is relatively high, which may cool the panel surface and slightly support performance.")
    else:
        lines.append("Wind speed is not high enough to create a major cooling benefit, but it remains within a normal range.")

    lines.append("")
    lines.append("#### 2. Weather Impact")
    if weather_condition not in ["Not Loaded", "Failed to load"]:
        lines.append(
            f"The current weather condition is **{weather_condition}**. "
            "This affects irradiance directly and therefore influences the final predicted power output."
        )
    else:
        lines.append(
            "Live weather was not loaded, so the explanation is based on manually entered environmental conditions."
        )

    lines.append("")
    lines.append("#### 3. Panel Health Interpretation")
    if panel_health == "Optimal":
        lines.append(
            "The panel health status is **Optimal**, which means the system appears to be operating in a healthy and efficient condition."
        )
    elif panel_health == "Maintenance Required":
        lines.append(
            "The panel health status is **Maintenance Required**, which suggests some reduction in expected performance and possible need for inspection."
        )
    else:
        lines.append(
            "The panel health status indicates a critical condition, meaning urgent inspection or repair may be necessary."
        )

    lines.append("")
    lines.append("#### 4. Improvement Suggestions")
    suggestions = []

    if irradiance < 500:
        suggestions.append("Improve panel placement or tilt angle to maximize sunlight capture.")
    if panel_efficiency < 75:
        suggestions.append("Check panel cleanliness, aging, and electrical losses because low efficiency is limiting output.")
    if humidity > 70:
        suggestions.append("Monitor moisture-related effects and inspect for dirt, cloud cover impact, or surface contamination.")
    if panel_health != "Optimal":
        suggestions.append("Schedule preventive maintenance to avoid further performance drop.")
    if wind_speed < 2:
        suggestions.append("Check whether heat build-up is affecting performance during high-temperature periods.")

    if not suggestions:
        suggestions = [
            "Continue regular panel cleaning and maintenance.",
            "Track daily weather changes to understand performance variation.",
            "Use historical trends to optimize energy planning and battery usage."
        ]

    for idx, item in enumerate(suggestions[:3], start=1):
        lines.append(f"{idx}. {item}")

    if projection_enabled:
        projected_total = predicted_power * forecast_days
        lines.append("")
        lines.append("#### 5. Projection Insight")
        lines.append(
            f"With projection enabled for **{forecast_days} day(s)**, the estimated total energy indicator becomes "
            f"**{projected_total:.2f}** based on current conditions. This is a projection, not a true weather forecast."
        )

    lines.append("")
    lines.append("#### 6. Final Conclusion")
    lines.append(
        "This hybrid system combines machine learning prediction with AI-style explanation generation to make the solar analytics output easier to understand, interpret, and act upon."
    )

    return "\n".join(lines)


def answer_solar_question(question, temperature, humidity, irradiance, wind_speed, panel_efficiency,
                          predicted_power, panel_health, weather_condition):
    q = question.lower().strip()

    if not q:
        return "Please enter a question."

    if "power" in q or "output" in q:
        return (
            f"The predicted power output is {predicted_power:.2f}. "
            f"This is mainly influenced by irradiance ({irradiance:.1f}), panel efficiency ({panel_efficiency:.1f}%), "
            f"and environmental factors like temperature and humidity."
        )

    if "weather" in q or "rain" in q or "sunny" in q or "cloud" in q:
        return (
            f"The current weather condition is {weather_condition}. "
            "Weather affects irradiance directly. Lower sunlight usually reduces solar generation, while clearer weather increases it."
        )

    if "health" in q or "panel" in q:
        return (
            f"The current panel health prediction is {panel_health}. "
            "This helps identify whether the system is operating normally or may require maintenance."
        )

    if "improve" in q or "increase" in q or "better" in q:
        return (
            "You can improve performance by increasing sunlight exposure, cleaning panels regularly, "
            "checking efficiency losses, and maintaining good panel health."
        )

    if "humidity" in q:
        return (
            f"Humidity is currently {humidity:.1f}%. "
            "Very high humidity can reduce effective solar performance and is often linked with cloudy or rainy conditions."
        )

    if "temperature" in q:
        return (
            f"Temperature is currently {temperature:.1f}°C. "
            "Extreme heat can reduce panel efficiency, while moderate temperatures are usually better for stable performance."
        )

    return (
        "This solar AI helper can explain power output, weather impact, panel health, and improvement suggestions "
        "using the current ML prediction results."
    )

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Control Center")

theme_mode = st.sidebar.selectbox(
    "Choose Theme",
    list(THEMES.keys()),
    key="theme_mode"
)

colors = THEMES[theme_mode]

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            radial-gradient(circle at top left, {colors["accent"]}22, transparent 22%),
            radial-gradient(circle at top right, {colors["accent2"]}1f, transparent 24%),
            linear-gradient(135deg, {colors["bg"]}, {colors["bg_soft"]});
        color: {colors["text"]};
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {colors["bg_soft"]}, {colors["bg"]}) !important;
        border-right: 1px solid {colors["border"]};
    }}

    section[data-testid="stSidebar"] * {{
        color: {colors["text"]} !important;
    }}

    h1, h2, h3, h4, h5, h6, p, span, label, div {{
        color: {colors["text"]};
    }}

    .hero {{
        background: linear-gradient(135deg, {colors["accent"]}25, {colors["accent2"]}20);
        border: 1px solid {colors["border"]};
        border-radius: 24px;
        padding: 28px;
        margin-bottom: 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 35px rgba(0,0,0,0.18);
    }}

    .hero-title {{
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 6px;
        letter-spacing: 0.2px;
    }}

    .hero-subtitle {{
        color: {colors["muted"]};
        font-size: 1rem;
        line-height: 1.6;
    }}

    .glass-card {{
        background: {colors["card"]};
        border: 1px solid {colors["border"]};
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(14px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    }}

    .soft-card {{
        background: {colors["card2"]};
        border: 1px solid {colors["border"]};
        border-radius: 18px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    }}

    .small-badge {{
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: linear-gradient(90deg, {colors["accent"]}, {colors["accent2"]});
        color: white !important;
        margin-bottom: 10px;
    }}

    div[data-testid="stMetric"] {{
        background: {colors["card"]};
        border: 1px solid {colors["border"]};
        border-radius: 18px;
        padding: 14px;
        backdrop-filter: blur(8px);
        box-shadow: 0 6px 18px rgba(0,0,0,0.10);
    }}

    div[data-testid="stMetricLabel"] {{
        color: {colors["muted"]} !important;
        font-weight: 600;
    }}

    div[data-baseweb="select"] > div,
    .stTextInput > div > div,
    .stNumberInput > div > div,
    textarea {{
        background: {colors["card2"]} !important;
        color: {colors["text"]} !important;
        border-radius: 12px !important;
        border: 1px solid {colors["border"]} !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 10px;
        margin-bottom: 10px;
    }}

    .stTabs [data-baseweb="tab"] {{
        background: {colors["card"]};
        border: 1px solid {colors["border"]};
        border-radius: 12px;
        padding: 10px 18px;
    }}

    .stTabs [aria-selected="true"] {{
        background: linear-gradient(90deg, {colors["accent"]}, {colors["accent2"]}) !important;
        color: white !important;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        background: linear-gradient(90deg, {colors["accent"]}, {colors["accent2"]});
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.65rem 1.2rem !important;
        font-weight: 700 !important;
        box-shadow: 0 8px 20px rgba(0,0,0,0.16);
    }}

    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        transform: translateY(-1px);
        filter: brightness(1.05);
    }}

    div[data-testid="stDataFrame"] {{
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid {colors["border"]};
    }}

    .streamlit-expanderHeader {{
        background: {colors["card"]};
        border-radius: 12px;
        border: 1px solid {colors["border"]};
    }}

    .stAlert {{
        border-radius: 14px;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# PROJECT SAVE / LOAD
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("📁 Project Management")

project_file = st.sidebar.file_uploader(
    "Load Saved Project",
    type=["json"],
    help="Upload a saved project file to restore all settings."
)

if project_file is not None:
    try:
        proj = json.load(project_file)

        st.session_state["temperature"] = float(proj.get("temperature", st.session_state["temperature"]))
        st.session_state["humidity"] = float(proj.get("humidity", st.session_state["humidity"]))
        st.session_state["irradiance"] = float(proj.get("irradiance", st.session_state["irradiance"]))
        st.session_state["wind_speed"] = float(proj.get("wind_speed", st.session_state["wind_speed"]))
        st.session_state["panel_efficiency"] = float(proj.get("panel_efficiency", st.session_state["panel_efficiency"]))
        st.session_state["prediction_mode"] = proj.get("prediction_mode", st.session_state["prediction_mode"])
        st.session_state["health_model_choice"] = proj.get("health_model_choice", st.session_state["health_model_choice"])
        st.session_state["data_source"] = proj.get("data_source", st.session_state["data_source"])
        st.session_state["theme_mode"] = proj.get("theme_mode", st.session_state["theme_mode"])
        st.session_state["show_projection"] = bool(proj.get("show_projection", st.session_state["show_projection"]))
        st.session_state["forecast_days"] = int(proj.get("forecast_days", st.session_state["forecast_days"]))
        st.session_state["use_live_weather"] = bool(proj.get("use_live_weather", st.session_state["use_live_weather"]))
        st.session_state["city"] = proj.get("city", st.session_state["city"])
        st.session_state["api_key"] = proj.get("api_key", st.session_state["api_key"])
        st.session_state["weather_condition"] = proj.get("weather_condition", st.session_state["weather_condition"])

        st.sidebar.success("Project loaded successfully.")
    except Exception as e:
        st.sidebar.error(f"Failed to load project JSON: {e}")

project_state = {
    "temperature": st.session_state["temperature"],
    "humidity": st.session_state["humidity"],
    "irradiance": st.session_state["irradiance"],
    "wind_speed": st.session_state["wind_speed"],
    "panel_efficiency": st.session_state["panel_efficiency"],
    "prediction_mode": st.session_state["prediction_mode"],
    "health_model_choice": st.session_state["health_model_choice"],
    "data_source": st.session_state["data_source"],
    "theme_mode": st.session_state["theme_mode"],
    "show_projection": st.session_state["show_projection"],
    "forecast_days": st.session_state["forecast_days"],
    "use_live_weather": st.session_state["use_live_weather"],
    "city": st.session_state["city"],
    "api_key": st.session_state["api_key"],
    "weather_condition": st.session_state["weather_condition"]
}

project_bytes = json.dumps(project_state, indent=2).encode("utf-8")

st.sidebar.download_button(
    "Save Project",
    data=project_bytes,
    file_name="solar_project.json",
    mime="application/json"
)

# =========================================================
# DATA SOURCE
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("🗂 Dataset Settings")

data_source = st.sidebar.radio(
    "Choose Dataset Source",
    ["Default Dataset", "Upload CSV"],
    key="data_source"
)

if data_source == "Default Dataset":
    df = pd.read_csv("data/solar_data.csv")
else:
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.sidebar.warning("No file uploaded. Using default dataset.")
        df = pd.read_csv("data/solar_data.csv")

# =========================================================
# LIVE WEATHER
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("🌤 Live Weather")

use_live_weather = st.sidebar.checkbox(
    "Use Live Weather",
    key="use_live_weather",
    help="Fetch current weather data and auto-fill key prediction inputs."
)

city = st.sidebar.text_input("Enter City", key="city")
api_key = st.sidebar.text_input("OpenWeather API Key", type="password", key="api_key")

if use_live_weather:
    st.sidebar.button(
        "Fetch Weather",
        on_click=fetch_weather_callback
    )

    if st.session_state["weather_error"]:
        st.sidebar.error(st.session_state["weather_error"])

    if st.session_state["weather_success"]:
        st.sidebar.success(st.session_state["weather_success"])
        # =========================================================
# NLP WEATHER INPUT (Gen AI Concept)
# =========================================================

# =========================================================
# NLP WEATHER INPUT (FINAL CLEAN VERSION)
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Weather Input")

nlp_text = st.sidebar.text_input(
    "Describe weather in words",
    placeholder="Example: hot and sunny"
)

if st.sidebar.button("Convert Text → Inputs"):
    text = nlp_text.lower()

    # =========================
    # TEMPERATURE
    # =========================
    if any(word in text for word in ["hot", "very hot", "heat"]):
        st.session_state["temperature"] = 38.0
    elif any(word in text for word in ["warm"]):
        st.session_state["temperature"] = 28.0
    elif any(word in text for word in ["cool"]):
        st.session_state["temperature"] = 20.0
    elif any(word in text for word in ["cold", "chilly"]):
        st.session_state["temperature"] = 12.0

    # =========================
    # IRRADIANCE (SUNLIGHT)
    # =========================
    if any(word in text for word in ["sunny", "clear", "bright"]):
        st.session_state["irradiance"] = 900.0
    elif any(word in text for word in ["partly cloudy"]):
        st.session_state["irradiance"] = 600.0
    elif any(word in text for word in ["cloudy", "overcast"]):
        st.session_state["irradiance"] = 400.0
    elif any(word in text for word in ["rain", "rainy", "storm", "thunder"]):
        st.session_state["irradiance"] = 200.0
    elif any(word in text for word in ["fog", "mist", "haze"]):
        st.session_state["irradiance"] = 300.0

    # =========================
    # HUMIDITY
    # =========================
    if any(word in text for word in ["humid", "moist"]):
        st.session_state["humidity"] = 80.0
    elif any(word in text for word in ["dry"]):
        st.session_state["humidity"] = 30.0
    else:
        st.session_state["humidity"] = 50.0

    # =========================
    # WIND SPEED
    # =========================
    if any(word in text for word in ["windy", "strong wind"]):
        st.session_state["wind_speed"] = 10.0
    elif any(word in text for word in ["breezy"]):
        st.session_state["wind_speed"] = 6.0
    else:
        st.session_state["wind_speed"] = 3.0

    st.sidebar.success("✅ Converted successfully!")
# =========================================================
# INPUTS
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("🔮 Prediction Inputs")

temperature = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, st.session_state["temperature"], key="temperature")
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, st.session_state["humidity"], key="humidity")
irradiance = st.sidebar.slider("Irradiance", 0.0, 1200.0, st.session_state["irradiance"], key="irradiance")
wind_speed = st.sidebar.slider("Wind Speed", 0.0, 20.0, st.session_state["wind_speed"], key="wind_speed")
panel_efficiency = st.sidebar.slider("Panel Efficiency (%)", 0.0, 100.0, st.session_state["panel_efficiency"], key="panel_efficiency")

st.sidebar.subheader("🧠 Model Selection")

prediction_mode = st.sidebar.selectbox(
    "Choose Prediction Mode",
    ["Power Prediction", "Panel Health Prediction"],
    key="prediction_mode"
)

health_model_choice = st.sidebar.selectbox(
    "Choose Classification Model",
    ["SVM", "Naive Bayes"],
    key="health_model_choice"
)

# =========================================================
# OPTIONAL PROJECTION
# =========================================================
st.sidebar.markdown("---")
st.sidebar.subheader("📈 Projection Settings")

show_projection = st.sidebar.checkbox(
    "Enable Power Projection",
    key="show_projection",
    help="Estimate total power for upcoming days using the same current input conditions."
)

if show_projection:
    forecast_days = st.sidebar.number_input(
        "Projection Days",
        min_value=1,
        max_value=30,
        value=st.session_state["forecast_days"],
        step=1,
        key="forecast_days"
    )
else:
    forecast_days = 1

input_df = pd.DataFrame([{
    "temperature": st.session_state["temperature"],
    "humidity": st.session_state["humidity"],
    "irradiance": st.session_state["irradiance"],
    "wind_speed": st.session_state["wind_speed"],
    "panel_efficiency": st.session_state["panel_efficiency"]
}])

# =========================================================
# PREDICT
# =========================================================
predict_clicked = st.sidebar.button("Run Prediction")

predicted_power = reg_model.predict(input_df)[0]
scaled_input = scaler.transform(input_df)
svm_status = encoder.inverse_transform(svm_model.predict(scaled_input))[0]
nb_status = encoder.inverse_transform(nb_model.predict(scaled_input))[0]

selected_status = svm_status if health_model_choice == "SVM" else nb_status
projected_total_power = predicted_power * forecast_days

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def get_power_message(power):
    if power > 500:
        return "High expected solar output under current conditions.", "success"
    elif power > 300:
        return "Moderate solar output predicted.", "info"
    return "Low output predicted. Conditions may be suboptimal.", "warning"


def get_health_message(status):
    if status == "Optimal":
        return "Panel health looks strong.", "success"
    elif status == "Maintenance Required":
        return "Panel health suggests maintenance may be needed.", "warning"
    return "Panel health suggests critical attention is needed.", "error"


def get_status_score(status):
    if status == "Optimal":
        return 0.90
    elif status == "Maintenance Required":
        return 0.55
    return 0.20

# =========================================================
# HEADER
# =========================================================
st.markdown(
    f"""
    <div class="hero">
        <div class="small-badge">SMART SOLAR DASHBOARD</div>
        <div class="hero-title">☀️ Solar Power Analytics Suite</div>
        <div class="hero-subtitle">
            Hybrid ML + AI explanation dashboard for solar power prediction, panel health analysis,
            dataset exploration, live weather-assisted inputs, projection, and generated insights.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================================================
# LIVE WEATHER INFO
# =========================================================
if use_live_weather:
    if st.session_state["weather_condition"] == "Not Loaded":
        st.warning("Live weather has not been fetched yet.")
    elif st.session_state["weather_condition"] == "Failed to load":
        st.error("Weather data could not be loaded. Please check your API key or city name.")
    else:
        st.info(
            f"🌍 City: {city} | Weather: {st.session_state['weather_condition']} | "
            f"Temperature: {st.session_state['temperature']:.1f}°C | "
            f"Humidity: {st.session_state['humidity']:.1f}% | "
            f"Wind Speed: {st.session_state['wind_speed']:.1f} m/s | "
            f"Estimated Irradiance: {st.session_state['irradiance']:.1f}"
        )

# =========================================================
# TOP METRICS
# =========================================================
m1, m2, m3, m4 = st.columns(4)
m1.metric("Temperature", f"{st.session_state['temperature']:.1f} °C")
m2.metric("Humidity", f"{st.session_state['humidity']:.1f} %")
m3.metric("Irradiance", f"{st.session_state['irradiance']:.1f}")
m4.metric("Efficiency", f"{st.session_state['panel_efficiency']:.1f} %")

if predict_clicked:
    st.success("Prediction updated successfully.")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Prediction Lab",
    "Dataset Explorer",
    "Model Comparison",
    "AI Insights"
])

# =========================================================
# TAB 1: OVERVIEW
# =========================================================
with tab1:
    st.subheader("Overview Dashboard")

    if show_projection:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Predicted Daily Power", f"{predicted_power:.2f}")
        col2.metric("Projection Days", f"{forecast_days}")
        col3.metric("Projected Total Power", f"{projected_total_power:.2f}")
        col4.metric("Panel Health", selected_status)
        st.caption("Projection is based on the current input conditions and is not a real weather forecast.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Power Output", f"{predicted_power:.2f}")
        col2.metric("SVM Status", svm_status)
        col3.metric("Naive Bayes Status", nb_status)

    left, right = st.columns(2)

    with left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Live Input Summary")
        st.write(f"**Temperature:** {st.session_state['temperature']:.1f} °C")
        st.write(f"**Humidity:** {st.session_state['humidity']:.1f} %")
        st.write(f"**Irradiance:** {st.session_state['irradiance']:.1f}")
        st.write(f"**Wind Speed:** {st.session_state['wind_speed']:.1f}")
        st.write(f"**Panel Efficiency:** {st.session_state['panel_efficiency']:.1f} %")
        if use_live_weather:
            st.write("**Weather Mode:** Enabled")
            st.write(f"**Weather Condition:** {st.session_state['weather_condition']}")
            st.write(f"**City:** {city}")
        if show_projection:
            st.write(f"**Projection Days:** {forecast_days}")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Smart Insight")

        power_msg, power_type = get_power_message(predicted_power)
        health_msg, health_type = get_health_message(selected_status)

        if power_type == "success":
            st.success(power_msg)
        elif power_type == "info":
            st.info(power_msg)
        else:
            st.warning(power_msg)

        if health_type == "success":
            st.success(health_msg)
        elif health_type == "warning":
            st.warning(health_msg)
        else:
            st.error(health_msg)

        if show_projection:
            st.info(f"Estimated total power for {forecast_days} day(s): {projected_total_power:.2f}")

        if use_live_weather:
            st.caption("Weather-based inputs are auto-filled from live data. Irradiance is estimated from current weather condition.")

        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TAB 2: PREDICTION LAB
# =========================================================
with tab2:
    st.subheader("Prediction Lab")

    left, right = st.columns([1.25, 1])

    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("### Selected Prediction Mode")

        if prediction_mode == "Power Prediction":
            st.metric("Power Output", f"{predicted_power:.2f}")
            st.progress(min(max(predicted_power / 700, 0.0), 1.0))
        else:
            st.metric("Predicted Panel Health", selected_status)
            st.progress(get_status_score(selected_status))

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("### All Model Outputs")
        a, b, c = st.columns(3)
        a.metric("Linear Regression", f"{predicted_power:.2f}")
        b.metric("SVM", svm_status)
        c.metric("Naive Bayes", nb_status)
        st.markdown("</div>", unsafe_allow_html=True)

        if show_projection:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.markdown("### Projection Summary")
            p1, p2 = st.columns(2)
            p1.metric("Daily Estimated Power", f"{predicted_power:.2f}")
            p2.metric("Projected Total", f"{projected_total_power:.2f}")
            st.caption("This projection multiplies the current predicted daily power by the selected number of days.")
            st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("### Export Current Prediction")

        download_df = input_df.copy()
        download_df["predicted_power_output"] = predicted_power
        download_df["svm_status"] = svm_status
        download_df["naive_bayes_status"] = nb_status
        download_df["projection_enabled"] = show_projection
        download_df["projection_days"] = forecast_days
        download_df["projected_total_power"] = projected_total_power if show_projection else None
        download_df["live_weather_enabled"] = use_live_weather
        download_df["city"] = city
        download_df["weather_condition"] = st.session_state["weather_condition"]

        csv_data = download_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction CSV",
            data=csv_data,
            file_name="solar_prediction_output.csv",
            mime="text/csv"
        )
        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TAB 3: DATASET EXPLORER
# =========================================================
with tab3:
    st.subheader("Dataset Explorer")

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    required_columns = ["temperature", "humidity", "irradiance", "power_output", "status"]

    if all(col in df.columns for col in required_columns):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("### Irradiance vs Power Output")
            st.scatter_chart(df, x="irradiance", y="power_output", use_container_width=True)

            st.markdown("### Humidity vs Power Output")
            st.scatter_chart(df, x="humidity", y="power_output", use_container_width=True)

        with c2:
            st.markdown("### Temperature vs Power Output")
            st.scatter_chart(df, x="temperature", y="power_output", use_container_width=True)

            st.markdown("### Panel Status Distribution")
            status_counts = df["status"].value_counts()
            st.bar_chart(status_counts, use_container_width=True)
    else:
        st.error("Uploaded dataset does not contain the required columns.")
        st.code("temperature, humidity, irradiance, power_output, status")

# =========================================================
# TAB 4: MODEL COMPARISON
# =========================================================
with tab4:
    st.subheader("Model Comparison")

    comparison_df = pd.DataFrame({
        "Model": ["Linear Regression", "SVM", "Naive Bayes"],
        "Task": ["Regression", "Classification", "Classification"],
        "Output": ["Power Output", "Panel Health", "Panel Health"],
        "Used In App": ["Yes", "Yes", "Yes"]
    })

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.table(comparison_df)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Why use multiple models?"):
        st.write("• Linear Regression is used for continuous power prediction.")
        st.write("• SVM is used for panel health classification.")
        st.write("• Naive Bayes gives a second classification view for comparison.")

    with st.expander("Project Insights"):
        st.write("• Higher irradiance usually improves solar output.")
        st.write("• Higher humidity can reduce performance.")
        st.write("• Lower panel efficiency increases maintenance risk.")
        st.write("• Multiple model outputs improve interpretability.")
        if show_projection:
            st.write("• Multi-day projection is an estimate based on current conditions, not future weather data.")
        if use_live_weather:
            st.write("• Live weather mode fills temperature, humidity, wind speed, and estimated irradiance automatically.")
        st.write("• AI explanation layer converts ML outputs into human-readable insights.")
        st.write("• Prompt engineering is used to structure the generated report content dynamically.")

# =========================================================
# TAB 5: AI INSIGHTS
# =========================================================
with tab5:
    st.subheader("🤖 AI Insights")

    prompt = build_solar_prompt(
        st.session_state["temperature"],
        st.session_state["humidity"],
        st.session_state["irradiance"],
        st.session_state["wind_speed"],
        st.session_state["panel_efficiency"],
        predicted_power,
        selected_status,
        st.session_state.get("weather_condition", "Not Loaded"),
        show_projection,
        forecast_days
    )

    with st.expander("View Generated Prompt"):
        st.text_area("Prompt", prompt, height=220)

    b1, b2 = st.columns(2)

    with b1:
        if st.button("Generate AI Insight"):
            st.session_state["ai_explanation"] = generate_local_ai_explanation(
                st.session_state["temperature"],
                st.session_state["humidity"],
                st.session_state["irradiance"],
                st.session_state["wind_speed"],
                st.session_state["panel_efficiency"],
                predicted_power,
                selected_status,
                st.session_state.get("weather_condition", "Not Loaded"),
                show_projection,
                forecast_days
            )

    with b2:
        if st.button("Clear AI Output"):
            st.session_state["ai_explanation"] = ""
            st.session_state["ai_answer"] = ""
            st.session_state["user_ai_question"] = ""

    if st.session_state["ai_explanation"]:
        st.markdown("### AI-Generated Explanation")
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown(st.session_state["ai_explanation"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            "Download AI Report",
            data=st.session_state["ai_explanation"],
            file_name="solar_ai_report.txt",
            mime="text/plain"
        )

    st.markdown("### Ask the Solar AI Helper")
    user_question = st.text_input(
        "Ask a question about your solar result",
        key="user_ai_question",
        placeholder="Example: Why is my power output low?"
    )

    if st.button("Ask AI Helper"):
        st.session_state["ai_answer"] = answer_solar_question(
            user_question,
            st.session_state["temperature"],
            st.session_state["humidity"],
            st.session_state["irradiance"],
            st.session_state["wind_speed"],
            st.session_state["panel_efficiency"],
            predicted_power,
            selected_status,
            st.session_state.get("weather_condition", "Not Loaded")
        )

    if st.session_state["ai_answer"]:
        st.markdown("### AI Helper Answer")
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.write(st.session_state["ai_answer"])
        st.markdown("</div>", unsafe_allow_html=True)

    st.caption("This module combines ML prediction with AI-generated explanation.")