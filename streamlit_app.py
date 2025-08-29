#######################
# Import libraries
import streamlit as st
import pandas as pd
import altair as alt
import plotly.express as px

#######################
# Page configuration
st.set_page_config(
    page_title="Titanic Survival Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded")

alt.themes.enable("default")

#######################
# CSS styling
st.markdown("""
<style>

[data-testid="block-container"] {
    padding-left: 2rem;
    padding-right: 2rem;
    padding-top: 1rem;
    padding-bottom: 0rem;
    margin-bottom: -7rem;
}

[data-testid="stVerticalBlock"] {
    padding-left: 0rem;
    padding-right: 0rem;
}

[data-testid="stMetric"] {
    background-color: white;   /* ✅ 흰색으로 수정 */
    text-align: center;
    padding: 15px 0;
    border-radius: 10px;
    border: 1px solid #ddd;
}

[data-testid="stMetricLabel"] {
  display: flex;
  justify-content: center;
  align-items: center;
}

[data-testid="stMetricDeltaIcon-Up"] {
    position: relative;
    left: 38%;
    transform: translateX(-50%);
}

[data-testid="stMetricDeltaIcon-Down"] {
    position: relative;
    left: 38%;
    transform: translateX(-50%);
}

</style>
""", unsafe_allow_html=True)

#######################
# Load data
df_reshaped = pd.read_csv("titanic.csv")

#######################
# Sidebar
with st.sidebar:
    st.title("🚢 Titanic Survival Dashboard")

    # 연령대 선택
    min_age = int(df_reshaped["Age"].min(skipna=True))
    max_age = int(df_reshaped["Age"].max(skipna=True))
    age_range = st.slider("Select Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age))

    # 성별 선택
    sex_filter = st.radio("Select Gender", options=["All", "male", "female"], index=0)

    # 승선 항구 선택
    embark_options = df_reshaped["Embarked"].dropna().unique().tolist()
    embarked_filter = st.multiselect("Select Embarkation Port", options=embark_options, default=embark_options)

    # 선실 등급 선택
    pclass_options = sorted(df_reshaped["Pclass"].unique())
    selected_pclass = st.multiselect("Select Passenger Class", options=pclass_options, default=pclass_options)

    # 색상 테마 선택
    theme = st.selectbox("Select Color Theme", options=["light", "dark", "seaborn", "ggplot2"])

    # 필터링 적용
    filtered_df = df_reshaped[
        (df_reshaped["Age"].between(age_range[0], age_range[1])) &
        (df_reshaped["Embarked"].isin(embarked_filter)) &
        (df_reshaped["Pclass"].isin(selected_pclass))
    ]
    if sex_filter != "All":
        filtered_df = filtered_df[filtered_df["Sex"] == sex_filter]

    st.markdown(f"### 🎯 현재 선택된 데이터 수: {len(filtered_df)} 명")

    st.session_state["filtered_df"] = filtered_df


#######################
# Dashboard Main Panel
col = st.columns((1.5, 4.5, 2), gap="medium")

# Column 1 - Summary
with col[0]:
    st.subheader("📊 Survival Summary")

    df = st.session_state["filtered_df"]

    survived_count = df["Survived"].sum()
    not_survived_count = len(df) - survived_count
    survival_rate = round(survived_count / len(df) * 100, 1) if len(df) > 0 else 0

    st.metric(label="✅ Survived", value=f"{survived_count:,}", delta=f"{survival_rate}% survival")
    st.metric(label="❌ Not Survived", value=f"{not_survived_count:,}")

    st.markdown("---")
    st.markdown("**👩 vs 👨 Survival Rate**")
    sex_survival = df.groupby("Sex")["Survived"].mean().mul(100).round(1)
    if not sex_survival.empty:
        for sex, rate in sex_survival.items():
            st.metric(label=sex.capitalize(), value=f"{rate} %")

    st.markdown("---")
    st.markdown("**🎟 Class-wise Survival Rate**")
    pclass_survival = df.groupby("Pclass")["Survived"].mean().mul(100).round(1)
    if not pclass_survival.empty:
        for pclass, rate in pclass_survival.items():
            st.metric(label=f"Class {pclass}", value=f"{rate} %")

# Column 2 - Visualizations
with col[1]:
    st.subheader("📈 Survival Analysis Visualizations")

    if not df.empty:
        st.markdown("**Age Distribution by Survival**")
        fig_age = px.histogram(
            df, x="Age", color="Survived", nbins=30,
            barmode="overlay", color_discrete_map={0: "red", 1: "green"}
        )
        st.plotly_chart(fig_age, use_container_width=True)

        st.markdown("---")
        st.markdown("**Survival Rate by Passenger Class**")
        pclass_survival = df.groupby("Pclass")["Survived"].mean().reset_index()
        pclass_survival["Survived"] = pclass_survival["Survived"] * 100
        fig_class = px.bar(pclass_survival, x="Pclass", y="Survived", text="Survived", color="Pclass")
        fig_class.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_class, use_container_width=True)

        st.markdown("---")
        st.markdown("**Fare vs Survival**")
        fig_fare = px.box(df, x="Survived", y="Fare", color="Survived", color_discrete_map={0: "red", 1: "green"})
        st.plotly_chart(fig_fare, use_container_width=True)

        st.markdown("---")
        st.markdown("**Survival Rate by Gender & Class**")
        heatmap_data = df.groupby(["Sex", "Pclass"])["Survived"].mean().reset_index()
        heatmap_data["Survived"] = (heatmap_data["Survived"] * 100).round(1)
        fig_heatmap = px.density_heatmap(
            heatmap_data, x="Pclass", y="Sex", z="Survived",
            text_auto=True, color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

# Column 3 - Detailed Insights
with col[2]:
    st.subheader("🔎 Detailed Insights")

    if not df.empty:
        st.markdown("**💰 Top 10 Fare Paying Passengers**")
        top_fare = df.sort_values("Fare", ascending=False).head(10)
        st.dataframe(top_fare[["Name", "Fare", "Survived", "Pclass", "Sex"]], use_container_width=True)

        st.markdown("---")
        st.markdown("**👨‍👩‍👧 Family Size & Survival**")
        df["FamilySize"] = df["SibSp"] + df["Parch"]
        fam_survival = df.groupby("FamilySize")["Survived"].mean().reset_index()
        fam_survival["Survived"] = fam_survival["Survived"] * 100
        fig_family = px.bar(fam_survival, x="FamilySize", y="Survived", text="Survived", color="FamilySize")
        fig_family.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_family, use_container_width=True)

        st.markdown("---")
        st.markdown("**⚓ Survival Rate by Embarkation Port**")
        embark_survival = df.groupby("Embarked")["Survived"].mean().reset_index()
        embark_survival["Survived"] = embark_survival["Survived"] * 100
        fig_embark = px.bar(embark_survival, x="Embarked", y="Survived", text="Survived", color="Embarked")
        fig_embark.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_embark, use_container_width=True)

    st.markdown("---")
    st.subheader("ℹ️ About")
    st.markdown("""
    - **Dataset**: Titanic dataset (Kaggle)  
    - **Target**: `Survived` (0 = Died, 1 = Survived)  
    - **Features**:  
        - `Pclass`: Passenger Class (1, 2, 3)  
        - `Sex`: Gender  
        - `Age`: Age of passenger  
        - `SibSp`: # of siblings/spouses aboard  
        - `Parch`: # of parents/children aboard  
        - `Fare`: Ticket fare  
        - `Embarked`: Port of Embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)  
    """)
