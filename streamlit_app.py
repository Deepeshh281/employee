import streamlit as st
import plotly.graph_objects as go
from backend.predictor import predict_employee

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Employee Attrition AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CSS
# ==========================================

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.image(
        "https://img.icons8.com/fluency/240/artificial-intelligence.png",
        width=110
    )

    st.title("Employee Attrition AI")

    st.caption("AI Powered HR Analytics")

    st.divider()

    st.success("✅ Model Loaded")

    st.metric(
        "Algorithm",
        "XGBoost"
    )

    st.metric(
        "Input Features",
        "10"
    )

    st.metric(
        "Prediction",
        "Stay / Leave"
    )

    st.divider()

    st.markdown("### 🚀 Tech Stack")

    st.write("""
- Python
- XGBoost
- Scikit-Learn
- Streamlit
- Pandas
- Plotly
""")

    st.divider()

    st.info("Made by Deepesh Kumar Pal")

# ==========================================
# HEADER
# ==========================================

st.markdown("""
# 🤖 Employee Attrition Prediction

### AI Powered Employee Attrition Prediction using Machine Learning
""")

st.divider()

# ==========================================
# TOP CARDS
# ==========================================

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "🤖 Model",
        "XGBoost"
    )

with c2:
    st.metric(
        "⚡ Prediction",
        "Real Time"
    )

with c3:
    st.metric(
        "☁️ Deployment",
        "Streamlit"
    )

st.divider()

# ==========================================
# EMPLOYEE DETAILS
# ==========================================

st.subheader("📝 Employee Details")

left, right = st.columns(2)

# ==========================
# LEFT
# ==========================

with left:

    Age = st.slider(
        "Age",
        18,
        60,
        30
    )

    Department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

    JobRole = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources"
        ]
    )

    MonthlyIncome = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=500000,
        value=5000,
        step=500
    )

    OverTime = st.toggle(
        "OverTime"
    )

# ==========================
# RIGHT
# ==========================

with right:

    JobSatisfaction = st.slider(
        "Job Satisfaction",
        1,
        4,
        3
    )

    EnvironmentSatisfaction = st.slider(
        "Environment Satisfaction",
        1,
        4,
        3
    )

    WorkLifeBalance = st.slider(
        "Work Life Balance",
        1,
        4,
        3
    )

    TotalWorkingYears = st.slider(
        "Total Working Years",
        0,
        40,
        8
    )

    YearsAtCompany = st.slider(
        "Years At Company",
        0,
        40,
        5
    )

st.divider()

# ==========================================
# Predict Button
# ==========================================

predict = st.button(
    "🚀 Predict Employee Attrition",
    width="stretch"
)

if predict:

    employee = {

        "Age": Age,

        "Department": Department,

        "JobRole": JobRole,

        "MonthlyIncome": MonthlyIncome,

        "OverTime": "Yes" if OverTime else "No",

        "JobSatisfaction": JobSatisfaction,

        "EnvironmentSatisfaction": EnvironmentSatisfaction,

        "WorkLifeBalance": WorkLifeBalance,

        "TotalWorkingYears": TotalWorkingYears,

        "YearsAtCompany": YearsAtCompany

    }

    with st.spinner("Predicting Employee Attrition..."):

        result = predict_employee(employee)
    
    

    # ==========================================
    # Prediction Result
    # ==========================================

    st.divider()

    if result["prediction"] == "Employee Will Stay":
        st.success("✅ Employee Will Stay")
    else:
        st.error("⚠️ Employee Will Leave")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Stay Probability",
            f"{result['stay_probability']}%"
        )
        st.progress(result["stay_probability"] / 100)

    with c2:
        st.metric(
            "Leave Probability",
            f"{result['leave_probability']}%"
        )
        st.progress(result["leave_probability"] / 100)

    # ==========================================
    # Donut Chart
    # ==========================================

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Stay", "Leave"],
                values=[
                    result["stay_probability"],
                    result["leave_probability"]
                ],
                hole=0.70
            )
        ]
    )

    fig.update_layout(
        title="Attrition Probability",
        height=450,
        showlegend=True
    )

    st.plotly_chart(fig, width="stretch")

    # ==========================================
    # Dashboard
    # ==========================================

    st.divider()

    st.subheader("📊 AI Dashboard")

    d1, d2, d3 = st.columns(3)

    with d1:
        st.metric(
            "Attrition Risk",
            f"{result['leave_probability']}%"
        )

    with d2:
        st.metric(
            "Retention Score",
            f"{result['stay_probability']}%"
        )

    with d3:
        confidence = max(
            result["stay_probability"],
            result["leave_probability"]
        )

        st.metric(
            "Model Confidence",
            f"{confidence}%"
        )

    # ==========================================
    # Risk Meter
    # ==========================================

    st.subheader("🚦 Risk Level")

    risk = result["leave_probability"]

    if risk < 30:

        st.success("🟢 LOW RISK")

    elif risk < 60:

        st.warning("🟡 MEDIUM RISK")

    else:

        st.error("🔴 HIGH RISK")

    # ==========================================
    # AI Recommendation
    # ==========================================

    st.subheader("💡 AI Recommendation")

    if risk >= 70:

        st.error("""
### Recommended Actions

• Increase Employee Engagement

• Review Salary Structure

• Career Growth Discussion

• Reduce Overtime

• Improve Work-Life Balance
""")

    elif risk >= 40:

        st.warning("""
### Recommended Actions

• Monthly HR Feedback

• Recognition Program

• Upskilling

• Team Engagement
""")

    else:

        st.success("""
### Recommended Actions

• Continue Recognition

• Maintain Work-Life Balance

• Offer Career Development

• Monitor Performance
"""
)    
  






