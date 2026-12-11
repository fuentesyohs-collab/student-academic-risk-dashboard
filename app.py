
import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Student Academic Risk Dashboard",
    page_icon="🎓",
    layout="wide"
)

# Load project files
@st.cache_data
def load_data():
    data = pd.read_csv("student_analysis.csv")
    comparison = pd.read_csv("model_comparison.csv")
    profiles = pd.read_csv("cluster_profiles.csv")

    with open("project_info.json", "r") as f:
        info = json.load(f)

    return data, comparison, profiles, info

df, comparison, profiles, info = load_data()

# Sidebar navigation
st.sidebar.title("🎓 Academic Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Academic Risk Analysis",
        "Student Clustering",
        "Model Evaluation",
        "Decision Support"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Student Performance Dataset")
st.sidebar.caption("Educational Decision Support Prototype")

# Overview
if page == "Overview":
    st.title("Student Academic Risk Profiling")
    st.subheader(
        "Interactive Educational Decision Support Dashboard"
    )

    st.info(
        "This prototype analyzes an external student performance "
        "dataset. It does not represent actual ADSSU student records."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Student Records", info["dataset_records"])
    c2.metric("Attributes", info["dataset_attributes"])
    c3.metric("At Risk Students",
              int((df["Academic_Status"] == "At Risk").sum()))
    c4.metric("Best Model Accuracy",
              f'{info["best_model_accuracy"] * 100:.2f}%')

    st.markdown("### Academic Performance Distribution")

    status_counts = df["Academic_Status"].value_counts().reset_index()
    status_counts.columns = ["Academic Status", "Students"]

    fig = px.pie(
        status_counts,
        names="Academic Status",
        values="Students",
        hole=0.45,
        title="Student Academic Status"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# Academic Risk Analysis
elif page == "Academic Risk Analysis":
    st.title("Academic Risk Analysis")

    status_counts = df["Academic_Status"].value_counts().reset_index()
    status_counts.columns = ["Academic Status", "Students"]

    fig = px.bar(
        status_counts,
        x="Academic Status",
        y="Students",
        color="Academic Status",
        title="At Risk vs Satisfactory Students",
        text="Students"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Academic Factors")

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.box(
            df,
            x="Academic_Status",
            y="studytime",
            title="Study Time by Academic Status"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.box(
            df,
            x="Academic_Status",
            y="absences",
            title="Absences by Academic Status"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Student Records")
    selected_status = st.selectbox(
        "Filter Academic Status",
        ["All", "At Risk", "Satisfactory"]
    )

    filtered = df if selected_status == "All" else df[
        df["Academic_Status"] == selected_status
    ]

    st.dataframe(filtered, use_container_width=True)

# Student Clustering
elif page == "Student Clustering":
    st.title("Student Segmentation Analysis")

    cluster_counts = (
        df["Student_Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    cluster_counts.columns = ["Cluster", "Students"]

    fig = px.bar(
        cluster_counts,
        x="Cluster",
        y="Students",
        color="Cluster",
        title="Student Distribution by Cluster",
        text="Students"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Cluster Academic Status")

    cluster_status = pd.crosstab(
        df["Student_Cluster"],
        df["Academic_Status"]
    )

    st.dataframe(cluster_status, use_container_width=True)

    st.markdown("### Cluster Profiles")
    st.dataframe(profiles, use_container_width=True)

    fig2 = px.scatter(
        df,
        x="studytime",
        y="absences",
        color="Student_Cluster",
        hover_data=["Academic_Status"],
        title="Study Time and Absences by Cluster"
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.caption(
        "Clustering is exploratory. The silhouette score indicates "
        "weak separation between the identified groups."
    )

# Model Evaluation
elif page == "Model Evaluation":
    st.title("Machine Learning Model Evaluation")

    st.markdown("### Model Performance Comparison")
    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}"
        }),
        use_container_width=True
    )

    fig = go.Figure()

    for metric in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        fig.add_trace(go.Bar(
            name=metric,
            x=comparison["Model"],
            y=comparison[metric]
        ))

    fig.update_layout(
        title="Classification Model Comparison",
        barmode="group",
        yaxis_title="Performance Score",
        yaxis_range=[0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "The Decision Tree achieved the highest test accuracy "
        "and At Risk recall among the evaluated models."
    )

    st.markdown("### Evaluation Notes")
    st.write(
        "Decision Tree Accuracy: 92.31%"
    )
    st.write(
        "Decision Tree At Risk Recall: 75%"
    )
    st.write(
        "Random Forest Accuracy: 87.69%"
    )
    st.write(
        "Random Forest At Risk Recall: 55%"
    )

# Decision Support
elif page == "Decision Support":
    st.title("Evidence-Based Decision Support")

    st.markdown("### Findings")

    st.write(
        "1. The dataset contains 100 students classified as At Risk "
        "using the G3 below 10 analytical threshold."
    )

    st.write(
        "2. Cluster 0 contains 95 At Risk students out of 262."
    )

    st.write(
        "3. Cluster 0 has lower average study time and higher "
        "average absences and previous failures than Cluster 1."
    )

    st.write(
        "4. Decision Tree achieved 92.31% accuracy and 75% "
        "recall for the At Risk class on the test set."
    )

    st.markdown("### Recommended Actions")

    st.info(
        "**Academic Support:** Consider targeted tutoring and "
        "learning assistance for profiles showing academic risk."
    )

    st.info(
        "**Attendance Monitoring:** Review attendance patterns "
        "and investigate possible barriers to regular attendance."
    )

    st.info(
        "**Study Habit Programs:** Consider study skills workshops "
        "and structured learning support."
    )

    st.info(
        "**Continuous Evaluation:** Validate the model using "
        "local institutional data before any real-world adoption."
    )

    st.warning(
        "These recommendations are analytical suggestions, not "
        "automatic decisions about individual students."
    )

st.sidebar.markdown("---")
st.sidebar.caption("Capstone Project 1 | BS Information Systems")
