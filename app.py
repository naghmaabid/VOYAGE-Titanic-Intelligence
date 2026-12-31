
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VOYAGE | Titanic Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --bg: #071522;
    --panel: #102638;
    --panel2: #132f43;
    --teal: #39d6c5;
    --blue: #61b8e8;
    --text: #edf5fa;
    --muted: #9bb0bf;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #091b2a;
    border-right: 1px solid #1c3a4e;
}

[data-testid="stSidebar"] * {
    font-family: 'DM Sans', sans-serif;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #42d8c8;
    padding-top: 10px;
}

.brand-sub {
    color: #9bb0bf;
    font-size: 10px;
    letter-spacing: 3px;
    margin-top: -5px;
    margin-bottom: 30px;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--text) !important;
}

p, label, span {
    color: inherit;
}

.hero {
    background: linear-gradient(120deg, #102d43 0%, #0b2133 55%, #123d4b 100%);
    border: 1px solid #245064;
    border-radius: 24px;
    padding: 58px 48px;
    margin: 12px 0 30px 0;
}

.hero-tag {
    color: #45d8c7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(38px, 5vw, 62px);
    line-height: 1.12;
    color: #f2f8fb;
    max-width: 780px;
    margin: 20px 0;
}

.hero-text {
    color: #b7cbd7;
    font-size: 16px;
    line-height: 1.8;
    max-width: 650px;
}

.section-label {
    color: #43d6c5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: #f0f7fb;
    margin: 8px 0 20px 0;
}

.info-card {
    background: linear-gradient(145deg, #102b40, #0c2132);
    border: 1px solid #244458;
    border-radius: 18px;
    padding: 23px;
    min-height: 150px;
}

.info-card h3 {
    font-size: 17px;
    margin-bottom: 10px;
}

.info-card p {
    color: #a9bfcc;
    font-size: 13px;
    line-height: 1.7;
}

.metric-card {
    background: #10283a;
    border: 1px solid #244458;
    border-radius: 15px;
    padding: 17px;
}

.quote-panel {
    background: linear-gradient(120deg, #12364a, #10283a);
    border-left: 4px solid #39d6c5;
    border-radius: 12px;
    padding: 25px;
    margin: 25px 0;
}

.quote-panel p {
    font-family: 'Playfair Display', serif;
    font-size: 23px;
    color: #eaf5f8;
}

.footer {
    border-top: 1px solid #244458;
    margin-top: 55px;
    padding: 25px 5px 15px 5px;
    color: #8fa8b7;
    font-size: 12px;
    text-align: center;
}

.footer strong {
    color: #42d8c8;
    letter-spacing: 2px;
}

div[data-testid="stMetric"] {
    background: #10283a;
    border: 1px solid #244458;
    padding: 16px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #9bb0bf;
}

div[data-testid="stMetricValue"] {
    color: #42d8c8;
}

.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #1e9e9b, #37cbb9);
    color: #061b27;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 20px;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #66e6d5;
    color: #061b27;
    border: none;
}

div[data-baseweb="select"] > div {
    background: #10283a;
    border-color: #315267;
}

input, textarea {
    background: #10283a !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #244458;
    border-radius: 12px;
}

hr {
    border-color: #244458;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "train.csv")


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "titanic_model.pkl")


def chart_layout(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#dceaf1"
        ),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c7d9e2")
        )
    )
    fig.update_xaxes(
        gridcolor="#244052",
        linecolor="#244052"
    )
    fig.update_yaxes(
        gridcolor="#244052",
        linecolor="#244052"
    )
    return fig


def footer():
    st.markdown("""
    <div class="footer">
        <strong>VOYAGE</strong>
        <p>Titanic Intelligence &nbsp;·&nbsp; Data, Discovery & Insights</p>
        <p>Exploring the stories behind the data.</p>
    </div>
    """, unsafe_allow_html=True)


def section_heading(label, title):
    st.markdown(f"""
    <div class="section-label">{label}</div>
    <div class="section-title">{title}</div>
    """, unsafe_allow_html=True)


try:
    df = load_data()
    model = load_model()
except FileNotFoundError as error:
    st.error(f"Required project file is missing: {error.filename}")
    st.info("Please make sure train.csv and titanic_model.pkl are present in the project folder.")
    st.stop()


features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

X = df[features]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

with st.sidebar:
    st.markdown("""
    <div class="brand">VOYAGE</div>
    <div class="brand-sub">TITANIC INTELLIGENCE</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Passenger Explorer",
            "Data Insights",
            "Model Intelligence",
            "Prediction Studio",
            "About VOYAGE"
        ]
    )

    st.markdown("---")
    st.caption("ANALYTICS PLATFORM")
    st.caption("Titanic Dataset · Random Forest")


if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">VOYAGE · TITANIC INTELLIGENCE</div>
        <div class="hero-title">
            Every passenger had a story. Explore what the data reveals.
        </div>
        <div class="hero-text">
            Discover the patterns behind the Titanic journey through
            interactive analytics, passenger insights and predictive intelligence.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading("THE DATA AT A GLANCE", "A snapshot of the voyage")

    total = len(df)
    survived = int(df["Survived"].sum())
    not_survived = total - survived
    survival_rate = survived / total * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Passengers", f"{total:,}")
    c2.metric("Survived", f"{survived:,}")
    c3.metric("Did Not Survive", f"{not_survived:,}")
    c4.metric("Survival Rate", f"{survival_rate:.1f}%")

    st.markdown("")
    section_heading("EXPLORE VOYAGE", "Discover the platform")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>01 · Passenger Explorer</h3>
            <p>Explore passenger records, search names and discover patterns through interactive filters.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>02 · Data Insights</h3>
            <p>Understand survival trends through visual analytics and meaningful comparisons.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>03 · Predictive Intelligence</h3>
            <p>Explore the Random Forest model and test passenger profiles through predictions.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    section_heading("SURVIVAL OVERVIEW", "The numbers behind the story")

    col1, col2 = st.columns(2)

    with col1:
        pie = px.pie(
            names=["Survived", "Did Not Survive"],
            values=[survived, not_survived],
            hole=0.62,
            color_discrete_sequence=["#39d6c5", "#e07878"],
            title="Passenger Survival Distribution"
        )
        pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(chart_layout(pie), use_container_width=True)

    with col2:
        class_data = df["Pclass"].value_counts().sort_index().reset_index()
        class_data.columns = ["Passenger Class", "Passengers"]

        bar = px.bar(
            class_data,
            x="Passenger Class",
            y="Passengers",
            color="Passenger Class",
            title="Passengers by Ticket Class",
            color_discrete_sequence=["#39d6c5", "#61b8e8", "#8d83d6"]
        )
        st.plotly_chart(chart_layout(bar), use_container_width=True)

    st.markdown("""
    <div class="quote-panel">
        <p>“Behind every number is a passenger, and behind every pattern is a story waiting to be discovered.”</p>
    </div>
    """, unsafe_allow_html=True)

    footer()


elif page == "Passenger Explorer":

    section_heading("PASSENGER DATABASE", "Explore the passengers")
    st.write("Search, filter and investigate passenger records from the Titanic dataset.")

    search = st.text_input("Search passenger by name")

    c1, c2, c3 = st.columns(3)

    with c1:
        selected_class = st.multiselect(
            "Passenger Class",
            sorted(df["Pclass"].dropna().unique()),
            default=sorted(df["Pclass"].dropna().unique())
        )

    with c2:
        selected_gender = st.multiselect(
            "Gender",
            sorted(df["Sex"].dropna().unique()),
            default=sorted(df["Sex"].dropna().unique())
        )

    with c3:
        selected_survival = st.selectbox(
            "Survival Status",
            ["All", "Survived", "Did Not Survive"]
        )

    age_min = int(df["Age"].min())
    age_max = int(df["Age"].max())

    age_range = st.slider(
        "Age Range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max)
    )

    filtered = df[
        df["Pclass"].isin(selected_class)
        & df["Sex"].isin(selected_gender)
        & df["Age"].fillna(0).between(age_range[0], age_range[1])
    ]

    if selected_survival == "Survived":
        filtered = filtered[filtered["Survived"] == 1]
    elif selected_survival == "Did Not Survive":
        filtered = filtered[filtered["Survived"] == 0]

    if search:
        filtered = filtered[
            filtered["Name"].str.contains(search, case=False, na=False)
        ]

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching Passengers", len(filtered))
    c2.metric("Average Age", f"{filtered['Age'].mean():.1f}" if not filtered.empty else "N/A")
    c3.metric("Average Fare", f"{filtered['Fare'].mean():.2f}" if not filtered.empty else "N/A")

    st.markdown("### Passenger Records")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Records",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="voyage_passenger_records.csv",
        mime="text/csv",
        disabled=filtered.empty
    )

    if not filtered.empty:
        age_chart = px.histogram(
            filtered,
            x="Age",
            color="Sex",
            nbins=25,
            title="Age Distribution of Selected Passengers",
            color_discrete_sequence=["#39d6c5", "#61b8e8"]
        )
        st.plotly_chart(chart_layout(age_chart), use_container_width=True)

    footer()


elif page == "Data Insights":

    section_heading("ANALYTICAL DISCOVERY", "Data insights")
    st.write("Explore different dimensions of the Titanic passenger dataset.")

    insight = st.selectbox(
        "Select an analytical view",
        [
            "Age Distribution",
            "Survival by Gender",
            "Survival by Passenger Class",
            "Fare Distribution",
            "Survival by Embarkation",
            "Family Size Analysis"
        ]
    )

    if insight == "Age Distribution":
        fig = px.histogram(
            df,
            x="Age",
            nbins=30,
            color="Survived",
            barmode="overlay",
            opacity=0.8,
            title="Passenger Age Distribution",
            color_discrete_sequence=["#e07878", "#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("This chart shows how passenger ages were distributed and compares the age patterns of passengers who survived and those who did not.")

    elif insight == "Survival by Gender":
        gender_data = df.groupby(["Sex", "Survived"]).size().reset_index(name="Passengers")
        gender_data["Status"] = gender_data["Survived"].map({0: "Did Not Survive", 1: "Survived"})

        fig = px.bar(
            gender_data,
            x="Sex",
            y="Passengers",
            color="Status",
            barmode="group",
            title="Survival Comparison by Gender",
            color_discrete_sequence=["#e07878", "#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("This comparison highlights the difference in survival outcomes between male and female passengers.")

    elif insight == "Survival by Passenger Class":
        class_data = df.groupby(["Pclass", "Survived"]).size().reset_index(name="Passengers")
        class_data["Status"] = class_data["Survived"].map({0: "Did Not Survive", 1: "Survived"})

        fig = px.bar(
            class_data,
            x="Pclass",
            y="Passengers",
            color="Status",
            barmode="group",
            title="Survival Comparison by Passenger Class",
            color_discrete_sequence=["#e07878", "#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("This chart compares survival outcomes across first, second and third class passengers.")

    elif insight == "Fare Distribution":
        fig = px.histogram(
            df,
            x="Fare",
            nbins=35,
            title="Ticket Fare Distribution",
            color_discrete_sequence=["#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("The fare distribution helps explore differences in ticket prices among passengers.")

    elif insight == "Survival by Embarkation":
        embarked_data = df.groupby(["Embarked", "Survived"]).size().reset_index(name="Passengers")
        embarked_data["Status"] = embarked_data["Survived"].map({0: "Did Not Survive", 1: "Survived"})

        fig = px.bar(
            embarked_data,
            x="Embarked",
            y="Passengers",
            color="Status",
            barmode="group",
            title="Survival by Embarkation Port",
            color_discrete_sequence=["#e07878", "#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("This view compares survival outcomes based on the port where passengers boarded.")

    elif insight == "Family Size Analysis":
        family_data = df.copy()
        family_data["FamilySize"] = family_data["SibSp"] + family_data["Parch"] + 1
        family_data["Status"] = family_data["Survived"].map({0: "Did Not Survive", 1: "Survived"})

        fig = px.histogram(
            family_data,
            x="FamilySize",
            color="Status",
            barmode="group",
            title="Survival Patterns by Family Size",
            color_discrete_sequence=["#e07878", "#39d6c5"]
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        st.write("Family size is calculated using siblings, spouses, parents and children recorded for each passenger.")

    footer()


elif page == "Model Intelligence":

    section_heading("MACHINE LEARNING", "Model intelligence")
    st.write("Performance overview of the Random Forest classification model.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.markdown("### Confusion Matrix")

    matrix = confusion_matrix(y_test, y_pred)

    cm_fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Did Not Survive", "Survived"],
        y=["Did Not Survive", "Survived"],
        color_continuous_scale="Teal",
        labels=dict(x="Predicted", y="Actual", color="Passengers"),
        title="Model Prediction Results"
    )
    st.plotly_chart(chart_layout(cm_fig), use_container_width=True)

    st.markdown("### Feature Importance")

    try:
        preprocessing = model.named_steps["preprocessing"]
        classifier = model.named_steps["classifier"]

        feature_names = preprocessing.get_feature_names_out()
        importances = classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=True)

        importance_fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Features Influencing Model Predictions",
            color="Importance",
            color_continuous_scale="Teal"
        )
        st.plotly_chart(chart_layout(importance_fig, 450), use_container_width=True)

    except (AttributeError, KeyError, ValueError):
        st.info("Feature importance is not available for this model configuration.")

    st.markdown("### Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Did Not Survive", "Survived"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

    st.markdown("### Model Configuration")

    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Training split:** 80%")
    st.write("**Testing split:** 20%")
    st.write("**Random state:** 42")
    st.write("**Selected features:** Pclass, Sex, Age, SibSp, Parch, Fare, Embarked")

    footer()


elif page == "Prediction Studio":

    section_heading("PREDICTIVE ANALYTICS", "Prediction studio")
    st.write("Enter a passenger profile to explore the model's predicted survival outcome.")

    with st.form("prediction_form"):

        c1, c2 = st.columns(2)

        with c1:
            passenger_class = st.selectbox("Passenger Class", [1, 2, 3])
            sex = st.selectbox("Gender", ["female", "male"])
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
            siblings = st.number_input("Siblings / Spouses Aboard", min_value=0, max_value=10, value=0)

        with c2:
            parents = st.number_input("Parents / Children Aboard", min_value=0, max_value=10, value=0)
            fare = st.number_input("Ticket Fare", min_value=0.0, max_value=600.0, value=32.0)
            embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

        submitted = st.form_submit_button("Generate Prediction", use_container_width=True)

    if submitted:

        passenger = pd.DataFrame([{
            "Pclass": passenger_class,
            "Sex": sex,
            "Age": age,
            "SibSp": siblings,
            "Parch": parents,
            "Fare": fare,
            "Embarked": embarked
        }])

        prediction = model.predict(passenger)[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(passenger)[0]
            survival_probability = float(probabilities[1])
            non_survival_probability = float(probabilities[0])
        else:
            survival_probability = float(prediction)
            non_survival_probability = 1 - survival_probability

        st.markdown("---")
        st.markdown("### Prediction Result")

        if prediction == 1:
            st.success("The model predicts that this passenger would have survived.")
        else:
            st.error("The model predicts that this passenger would not have survived.")

        c1, c2 = st.columns(2)

        c1.metric("Survival Probability", f"{survival_probability * 100:.1f}%")
        c2.metric("Non-Survival Probability", f"{non_survival_probability * 100:.1f}%")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=survival_probability * 100,
            number={"suffix": "%"},
            title={"text": "Predicted Survival Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#39d6c5"},
                "bgcolor": "#10283a",
                "bordercolor": "#244458",
                "steps": [
                    {"range": [0, 50], "color": "#183448"},
                    {"range": [50, 100], "color": "#1b4b52"}
                ]
            }
        ))

        st.plotly_chart(chart_layout(gauge, 300), use_container_width=True)

        st.markdown("### Passenger Profile")

        profile = pd.DataFrame({
            "Attribute": [
                "Passenger Class",
                "Gender",
                "Age",
                "Siblings / Spouses",
                "Parents / Children",
                "Fare",
                "Embarkation"
            ],
            "Entered Value": [
                passenger_class,
                sex.title(),
                age,
                siblings,
                parents,
                fare,
                embarked
            ]
        })

        st.dataframe(profile, use_container_width=True, hide_index=True)

        st.caption("This is a machine learning prediction based on historical dataset patterns, not a certainty about an individual.")

    footer()


elif page == "About VOYAGE":

    section_heading("ABOUT THE PLATFORM", "Understanding VOYAGE")

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT VOYAGE</div>
        <div class="hero-title">Turning historical data into meaningful insights.</div>
        <div class="hero-text">
            VOYAGE is an interactive Titanic analytics platform that combines
            exploratory data analysis, machine learning and passenger-level
            prediction in one experience.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section_heading("OUR APPROACH", "From raw data to predictive insights")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>Data Exploration</h3>
            <p>Passenger records are explored to understand distributions, missing values, relationships and survival patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>Data Preparation</h3>
            <p>Missing values are handled and categorical information is transformed for machine learning.</p>
        </div>
        """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>Predictive Modeling</h3>
            <p>A Random Forest classifier learns patterns from selected passenger features.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>Model Evaluation</h3>
            <p>Model performance is examined using accuracy, precision, recall, F1-score and a confusion matrix.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    section_heading("TECHNOLOGY", "Built with")

    tech = st.columns(5)

    technologies = ["Python", "Pandas", "NumPy", "Scikit-learn", "Streamlit"]

    for column, technology in zip(tech, technologies):
        with column:
            st.markdown(f"""
            <div class="info-card" style="text-align:center; min-height:85px;">
                <h3>{technology}</h3>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")
    section_heading("DATASET OVERVIEW", "The Titanic passenger records")

    c1, c2, c3 = st.columns(3)

    c1.metric("Records", f"{len(df):,}")
    c2.metric("Features", len(df.columns))
    c3.metric("Target", "Survived")

    st.markdown("""
    <div class="quote-panel">
        <p>VOYAGE brings data exploration and predictive intelligence together to make historical patterns easier to understand.</p>
    </div>
    """, unsafe_allow_html=True)

    footer()
