import pandas as pd
import streamlit as st
import plotly.express as px


BP_COLORS = { "Normal": "#2E9E6B","Elevated": "#F2C14E","Stage 1 Hypertension": "#F28C38","Stage 2 Hypertension": "#D64545",}
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]
HTN_COLORS = {"Yes": "#E45756", "No": "#2E86AB"}
FEATURE_CATEGORY_ORDER = {"Age_Group": AGE_LABELS,  "BMI_Class": BMI_LABELS,"Gender": ["Female", "Male"],"Salt_Intake": ["Low", "Normal", "High", "Very High", "Unknown"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],"Alcohol_Consumption": ["Unknown", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],"Stress_Level": ["Low", "Moderate", "High", "Very High", "Unknown"],
    "Family_History_HTN": ["No", "Yes"], "BP_Category": list(BP_COLORS),}
LABELS = {
    "Waist_Circumference_cm": "Waist circumference (cm)", "Sleep_Hours": "Sleep (hours)", "Creatinine_mg_dL": "Creatinine (mg/dL)","Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Cholesterol (mg/dL)", "Systolic_BP_mmHg": "Systolic BP (mmHg)", "Diastolic_BP_mmHg": "Diastolic BP (mmHg)", "Family_History_HTN": "Family history of hypertension",
}
DATA_NOTE = "*This is an observation from this dataset only, not an established medical fact.*"
MEASUREMENTS = ["BMI", "Waist_Circumference_cm", "Sleep_Hours", "Creatinine_mg_dL",
                "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Systolic_BP_mmHg", "Diastolic_BP_mmHg"]


def export_hypertension_dataset_from_csv(data_set_file_path):
    try:
        dataset = pd.read_csv(data_set_file_path)
    except FileNotFoundError:
        print('File not found')
    else:
        return dataset



def preprocess_missing_data(hypertension_data):
    if 'Creatinine_mg_dL' in hypertension_data.columns:
        creatinine_values = hypertension_data['Creatinine_mg_dL']
        creatinine_median = creatinine_values.median()
        hypertension_data['Creatinine_mg_dL'] = creatinine_values.fillna(creatinine_median)

    if 'Fasting_Glucose_mg_dL' in hypertension_data.columns:
        glucose_values = hypertension_data['Fasting_Glucose_mg_dL']
        glucose_median = glucose_values.median()
        hypertension_data['Fasting_Glucose_mg_dL'] = glucose_values.fillna(glucose_median)

    if 'Alcohol_Consumption' in hypertension_data.columns:
        alcohol_values = hypertension_data['Alcohol_Consumption']
        hypertension_data['Alcohol_Consumption'] = alcohol_values.fillna("Unknown")

    if 'Salt_Intake' in hypertension_data.columns:
        alcohol_values = hypertension_data['Salt_Intake']
        hypertension_data['Salt_Intake'] = alcohol_values.fillna("Unknown")

    if 'Stress_Level' in hypertension_data.columns:
        alcohol_values = hypertension_data['Stress_Level']
        hypertension_data['Stress_Level'] = alcohol_values.fillna("Unknown")

    if 'waist_circumference_cm' in hypertension_data.columns:
        waist_values = hypertension_data['waist_circumference_cm']
        waist_median = waist_values.median()
        hypertension_data['waist_circumference_cm'] = waist_values.fillna(waist_median)

    if 'sleep_hours' in hypertension_data.columns:
        sleep_values = hypertension_data['sleep_hours']
        sleep_median = sleep_values.median()
        hypertension_data['sleep_hours'] = sleep_values.fillna(sleep_median)

    if 'creatinine_mg_dl' in hypertension_data.columns:
        creatinine_values = hypertension_data['creatinine_mg_dl']
        creatinine_median = creatinine_values.median()
        hypertension_data['creatinine_mg_dl'] = creatinine_values.fillna(creatinine_median)

    if 'fasting_glucose_mg_dl' in hypertension_data.columns:
        glucose_values = hypertension_data['fasting_glucose_mg_dl']
        glucose_median = glucose_values.median()
        hypertension_data['fasting_glucose_mg_dl'] = glucose_values.fillna(glucose_median)

    if 'cholesterol_mg_dl' in hypertension_data.columns:
        cholesterol_values = hypertension_data['cholesterol_mg_dl']
        cholesterol_median = cholesterol_values.median()
        hypertension_data['cholesterol_mg_dl'] = cholesterol_values.fillna(cholesterol_median)

    return hypertension_data

def drop_exact_duplicates_from_hypertension_data(hypertension_data):
    hypertension_data = hypertension_data.drop_duplicates()
    return hypertension_data


def engineer_new_feature_from_existing_data(hypertension_data):
    if 'Systolic_BP_mmHg' in hypertension_data.columns and 'Diastolic_BP_mmHg' in hypertension_data.columns:

        systolic_bp = hypertension_data['Systolic_BP_mmHg']
        diastolic_bp = hypertension_data['Diastolic_BP_mmHg']
        pulse_pressure = systolic_bp - diastolic_bp
        hypertension_data['Pulse_Pressure'] = pulse_pressure

        mean_arterial_pressure = diastolic_bp + (1 / 3) * pulse_pressure
        hypertension_data['Mean_Arterial_Pressure'] = mean_arterial_pressure

    hypertension_data["Age_Group"] = pd.cut(hypertension_data["Age"], bins=[0, 30, 40, 50, 60, 70, 80, 200],
                                                right=False, labels=AGE_LABELS).astype(str)
    hypertension_data["BMI_Class"] = pd.cut(hypertension_data["BMI"], bins=[0, 18.5, 25, 30, 200], right=False,
                                                labels=BMI_LABELS).astype(str)
    hypertension_data["Has_Hypertension"] = (hypertension_data["Hypertension"] == "Yes").astype(int)

    return hypertension_data


def preprocess_hypertension_data(hypertension_data):
    hypertension_data = preprocess_missing_data(hypertension_data)
    hypertension_data = drop_exact_duplicates_from_hypertension_data(hypertension_data)
    hypertension_data = engineer_new_feature_from_existing_data(hypertension_data)

    return hypertension_data

@st.cache_data
def load_and_preprocess_hypertension_data():
    file_path = "hypertension_dataset_5000.csv"
    raw_hypertension_data = export_hypertension_dataset_from_csv(file_path)
    preprocessed_hypertension_data = preprocess_hypertension_data(raw_hypertension_data.copy())

    return raw_hypertension_data, preprocessed_hypertension_data


def show_chart_row(chart1, chart2):
    col1, col2 = st.columns(2)
    with col1:
        chart1()
    with col2:
        chart2()

def resolve_column_name(name):
    return LABELS.get(name, name.replace("_", " "))


def show_hypertension_data_overview_page():
    st.subheader("Data Overview")
    raw_hypertension_data, preprocessed_hypertension_data = load_and_preprocess_hypertension_data()

    st.write(
        "Hypertension, or high blood pressure, is often called the \"silent killer\" because it usually causes no symptoms, "
        "so many people live with it unknowingly. It occurs when the force of blood against the artery walls stays "
        "consistently too high, straining the heart and blood vessels. Over time, this raises the risk of stroke, "
        "heart attack, heart failure and kidney disease.\n\n"
        "Blood Pressure (BP) = **Systolic Pressure / Diastolic Pressure**")
    st.caption("")

    st.dataframe(pd.DataFrame({
        "Category": ["Normal", "Elevated", "Stage 1 hypertension", "Stage 2 hypertension"],
        "Systolic (mmHg)": ["below 120", "120 - 129", "130 - 139", "140 or higher"],
        "Diastolic (mmHg)": ["and below 80", "and below 80", "or 80 - 89", "or 90 or higher"],
    }), hide_index=True)
    st.caption("")

    show_summary_metrics(preprocessed_hypertension_data)

    with st.expander("Patients Profile", expanded=True):
        show_chart_row(
            lambda: show_bar_chart(preprocessed_hypertension_data, "Age_Group"),
            lambda: show_pie_chart(preprocessed_hypertension_data, "Gender"),
        )
        describe_distribution(preprocessed_hypertension_data, "Age_Group")
        describe_distribution(preprocessed_hypertension_data, "Gender")

        show_chart_row(
            lambda: chart_share_with_hypertension(preprocessed_hypertension_data),
            lambda: chart_patients_by_bp_category(preprocessed_hypertension_data),
        )
        st.caption(f"Number of patients in each blood pressure category, from normal to stage 2 hypertension. {DATA_NOTE}")

        show_pie_chart(preprocessed_hypertension_data, "Family_History_HTN")

        st.caption(
            "Together these charts describe who is in the cohort, a balanced mix of women and men aged 18 to 89, "
            "with 35.0% having hypertension and just over half in the Normal blood pressure category."
            f" Many patients are overweight, so results may not apply to the general population. {DATA_NOTE}"
        )

    with st.expander("Distribution Of Body And Blood Measurements"):
        show_chart_row(
            lambda: histogram_chart(preprocessed_hypertension_data, "BMI"),
            lambda: histogram_chart(preprocessed_hypertension_data, "Waist_Circumference_cm"),
        )
        show_chart_row(
            lambda: histogram_chart(preprocessed_hypertension_data, "Sleep_Hours"),
            lambda: histogram_chart(preprocessed_hypertension_data, "Fasting_Glucose_mg_dL"),
        )
        show_chart_row(
            lambda: histogram_chart(preprocessed_hypertension_data, "Cholesterol_mg_dL"),
            lambda: histogram_chart(preprocessed_hypertension_data, "Creatinine_mg_dL"),
        )
        st.caption(
            "These histograms show how each body and blood measurement is spread across patients. "
            f"They help us spot unusual readings before we compare patients with and without high blood pressure. {DATA_NOTE}"
        )

    with st.expander("Lifestyle Factors"):
        show_factor_section(preprocessed_hypertension_data, "Salt_Intake",  horizontal=True)
        show_factor_section(preprocessed_hypertension_data, "Physical_Activity")
        show_factor_section(preprocessed_hypertension_data, "Alcohol_Consumption", horizontal=True)
        show_factor_section(preprocessed_hypertension_data, "Stress_Level")
        st.caption(
            "For each lifestyle factor, the left chart counts patients at each level and the right chart shows the "
            "share with hypertension. High blood pressure is more common among people who eat more salt, move less "
            "or drink more. Stress seems to matter mainly at the highest levels.  "
            f"{DATA_NOTE}"
        )


    with st.expander("Data Correlation Heatmap"):
        show_correlation_heatmap(preprocessed_hypertension_data)
        st.caption(
            "This grid shows how closely two things move together, the darker the colour, the stronger the link. "
            "Age and waist size are the most closely linked to high blood pressure, but none of them explains it "
            "alone. The blood pressure readings themselves show strong links because they are what we use to "
            "decide who has high blood pressure."
            f" {DATA_NOTE}"
        )

    with st.expander("Relationship Between Pulse Pressure and Mean Arterial Pressure"):
        plot_pulse_pressure_against_mean_arterial_pressure(preprocessed_hypertension_data)
        st.caption(
            "Each dot is a patient. Patients with high blood pressure sit higher up, meaning their overall blood "
            "pressure is higher, and some also have a bigger gap between the top and bottom blood pressure "
            "numbers. Both measures come from the same two readings, so they naturally move together."
            f" {DATA_NOTE}"
        )

    with st.expander("Data Quality And Preprocessing"):
        show_data_quality_section(raw_hypertension_data, preprocessed_hypertension_data)


def histogram_chart(preprocessed_hypertension_data, column):
    chart =  px.histogram(preprocessed_hypertension_data, x=column, nbins=30, title=f"Distribution of {resolve_column_name(column)}",
                        labels={column: resolve_column_name(column), "count": "Patients"})
    st.plotly_chart(chart, use_container_width=True)


def show_summary_metrics(preprocessed_hypertension_data):
    total = len(preprocessed_hypertension_data)
    with_htn = int(preprocessed_hypertension_data["Has_Hypertension"].sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total patients", f"{total:,}")
    col2.metric("Average age", f"{preprocessed_hypertension_data['Age'].mean():.1f}")
    col3.metric("Average BMI", f"{preprocessed_hypertension_data['BMI'].mean():.1f}")
    col4.metric("Patients with hypertension", f"{with_htn / total:.1%}")


def describe_hypertension_split(preprocessed_hypertension_data, column):
    rates = preprocessed_hypertension_data.groupby(column)["Has_Hypertension"].mean() * 100
    rates = rates.drop("Unknown", errors="ignore").dropna()
    highest, lowest = rates.idxmax(), rates.idxmin()
    st.caption(
        f"Hypertension is most common in the **{highest}** group ({rates[highest]:.1f}%) "
        f"and least common in the **{lowest}** group ({rates[lowest]:.1f}%) "
        f"for {resolve_column_name(column).lower()}. {DATA_NOTE}"
    )
    

def describe_distribution(preprocessed_hypertension_data, column):
    shares = preprocessed_hypertension_data[column].value_counts(normalize=True) * 100
    top = shares.idxmax()
    st.caption(
        f"For {resolve_column_name(column).lower()}, the largest group is **{top}** ({shares[top]:.1f}% of patients). "
        f" {DATA_NOTE}"
    )


def show_data_quality_section(raw_hypertension_data, preprocessed_hypertension_data):
    st.subheader("Data quality and preprocessing")

    duplicates = int(raw_hypertension_data.duplicated().sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows in raw data", f"{len(raw_hypertension_data):,}")
    col2.metric("Exact duplicate rows", f"{duplicates:,}")
    col3.metric("Rows after cleaning", f"{len(preprocessed_hypertension_data):,}")

    missing = raw_hypertension_data.isna().sum().reset_index()
    missing.columns = ["Column", "Missing values"]
    missing["% Missing"] = (missing["Missing values"] / len(raw_hypertension_data) * 100).round(2)
    st.dataframe(missing, hide_index=True, use_container_width=True)

    st.write(
        "**What was done during preprocessing**\n\n"
        "- Missing numeric values (e.g. creatinine, fasting glucose) were filled with the column median, "
        "which is not affected by extreme values.\n"
        "- Missing categorical values (alcohol consumption, salt intake, stress level) were labelled "
        "\"Unknown\" so these patients stay in the analysis.\n"
        "- Exact duplicate rows were removed.\n"
        "- New features were created: pulse pressure, mean arterial pressure, age group, BMI class and a "
        "0/1 hypertension flag."
    )

def show_factor_section(preprocessed_hypertension_data, column, horizontal=False):
    show_chart_row(
        lambda: show_bar_chart(preprocessed_hypertension_data, column, horizontal),
        lambda: show_hypertension_split(preprocessed_hypertension_data, column),
    )
    describe_hypertension_split(preprocessed_hypertension_data, column)

def chart_share_with_hypertension(df):
    share = df["Hypertension"].map({"No": "No hypertension", "Yes": "Hypertension"})
    share = share.value_counts().reset_index()
    share.columns = ["Status", "Patients"]
    fig = px.pie(share, names="Status", values="Patients", hole=0.5, color="Status",
                 color_discrete_map={"Hypertension": HTN_COLORS["Yes"],
                                     "No hypertension": HTN_COLORS["No"]},
                 title="Patients with hypertension")
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

def show_hypertension_split(preprocessed_hypertension_data, column):
    table = pd.crosstab(preprocessed_hypertension_data[column], preprocessed_hypertension_data["Hypertension"], normalize="index") * 100
    table = table.reindex(FEATURE_CATEGORY_ORDER[column])

    fig = px.bar(table, x=table.index, y=["Yes", "No"], text_auto=".1f",
                 color_discrete_map=HTN_COLORS,
                 title=f"Hypertension by {resolve_column_name(column)}",
                 labels={"x": resolve_column_name(column), "value": "Percentage of patients",
                         "variable": "Hypertension"})
    fig.update_layout(height=400, yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

def show_bar_chart(hypertension_data, column, horizontal=False):
    counts = hypertension_data[column].value_counts().reindex(
        FEATURE_CATEGORY_ORDER[column], fill_value=0
    )

    chart = px.bar(
        x=counts.values if horizontal else counts.index,
        y=counts.index if horizontal else counts.values,
        orientation="h" if horizontal else "v",
        text_auto=True,
        title=f"Patients by {resolve_column_name(column)}",
        labels={
            "x": "Patients" if horizontal else resolve_column_name(column),
            "y": resolve_column_name(column) if horizontal else "Patients"
        }
    )

    chart.update_layout(height=400)
    st.plotly_chart(chart, use_container_width=True)


def show_pie_chart(hypertension_data, column):
    counts = hypertension_data[column].value_counts().reindex(
        FEATURE_CATEGORY_ORDER[column], fill_value=0
    )
    chart = px.pie(
        values=counts.values,
        names=counts.index,
        title=f"Patients by {resolve_column_name(column)}",
        hole=0.4
    )
    chart.update_layout(height=380)
    st.plotly_chart(chart, use_container_width=True)


def chart_patients_by_bp_category(preprocessed_hypertension_data):
    counts = preprocessed_hypertension_data["BP_Category"].value_counts().reindex(FEATURE_CATEGORY_ORDER["BP_Category"], fill_value=0)
    counts = counts.reset_index()
    counts.columns = ["BP_Category", "Patients"]
    fig = px.bar(counts, x="BP_Category", y="Patients", color="BP_Category", text_auto=True,
                 color_discrete_map=BP_COLORS, title="Patients by blood pressure category",
                 labels={"BP_Category": ""})
    fig.update_layout(showlegend=False)
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def chart_hypertension_rises_with_age(df):
    table = df.groupby("Age_Group")["Has_Hypertension"].agg(["mean", "count"])
    table["mean"] = (table["mean"] * 100).round(1)
    table = table.reindex(AGE_LABELS).reset_index()
    table.columns = ["Age_Group", "Hypertension_Rate", "Patients"]

    fig = px.line(table, x="Age_Group", y="Hypertension_Rate", markers=True,
                  text="Hypertension_Rate", hover_data=["Patients"],
                  labels={"Age_Group": "Age group (years)",
                          "Hypertension_Rate": "Patients with hypertension (%)"})
    fig.update_traces(line_color="#E45756", textposition="top center", texttemplate="%{text}%")
    fig.update_yaxes(range=[0, 100])
    return fig

def show_bp_category_and_age_visualization(preprocessed_hypertension_data):
    st.subheader("RQ1: How do hypertension rates and severity change with age")
    choice = st.selectbox("Age group (years)", ["All ages"] + AGE_LABELS, index=4)

    if choice == "All ages":
        group = preprocessed_hypertension_data
    else:
        group = preprocessed_hypertension_data[preprocessed_hypertension_data["Age_Group"] == choice]

    a, b, c = st.columns(3)
    a.metric("Patients in this group", f"{len(group):,}")
    b.metric("With hypertension", f"{group['Has_Hypertension'].mean() * 100:.1f}%")
    c.metric("All patients", f"{preprocessed_hypertension_data['Has_Hypertension'].mean() * 100:.1f}%")
    chart_patients_by_bp_category(group)

    st.caption(
        "How serious blood pressure is in the chosen age group. Younger patients mostly have normal readings, "
        "while older patients are much more likely to have the most serious level (Stage 2). "
        f" {DATA_NOTE}"
    )
    st.write("")


def show_age_blood_and_body_measurement_visualization(preprocessed_hypertension_data):
    st.subheader("RQ2: Do body and blood measurements differ between patients with and without hypertension, even at the same age")
    measure = st.selectbox("Measurement", MEASUREMENTS, index=6, format_func=resolve_column_name)
    left, right = st.columns([3, 1])
    left.plotly_chart(chart_age_and_measurement(preprocessed_hypertension_data, measure))
    right.metric("Correlation with age", f"{preprocessed_hypertension_data['Age'].corr(preprocessed_hypertension_data[measure]):.2f}")
    right.caption("+1 means it rises steadily with age, -1 means it falls, 0 means no straight-line link.")
    st.caption(
        "Each line shows the average of the chosen measurement as patients get older, with and without high "
        "blood pressure. Patients with high blood pressure tend to have higher blood sugar and body weight "
        "(BMI) at every age, while creatinine (a kidney marker) mainly rises with age. Blood pressure numbers "
        "always differ between the two groups because they decide who is in each group."
        f" {DATA_NOTE}"
    )
    st.write("")


def chart_age_and_measurement(preprocessed_hypertension_data, measure):
    table = preprocessed_hypertension_data.groupby(["Age_Group", "Hypertension"])[measure].mean().round(1).reset_index()

    return px.line(table, x="Age_Group", y=measure, color="Hypertension", markers=True,
                   category_orders={"Age_Group": AGE_LABELS, "Hypertension": ["No", "Yes"]},
                   color_discrete_map=HTN_COLORS,
                   title=f"Average {resolve_column_name(measure)} by age group",
                   labels={"Age_Group": "Age group (years)", measure: "Average " + resolve_column_name(measure)})


def show_hypertension_data_visualization_page():
    st.subheader("Data Visualization")
    raw_hypertension_data, preprocessed_hypertension_data = load_and_preprocess_hypertension_data()
    st.plotly_chart(chart_hypertension_rises_with_age(preprocessed_hypertension_data))
    show_bp_category_and_age_visualization(preprocessed_hypertension_data)
    show_age_blood_and_body_measurement_visualization(preprocessed_hypertension_data)
    show_lifestyle_chart(preprocessed_hypertension_data)


def show_lifestyle_chart(preprocessed_hypertension_data):
    st.subheader("RQ3: Is hypertension more common among people with less healthy lifestyle habits")
    factor = st.selectbox("Lifestyle factor",
                          ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
                           "Smoking_Status", "Stress_Level"],
                          format_func=resolve_column_name)

    order = [x for x in FEATURE_CATEGORY_ORDER[factor] if x != "Unknown"]
    rates = (preprocessed_hypertension_data.groupby(factor)["Has_Hypertension"].mean() * 100).reindex(order).round(1)

    chart = px.bar(x=rates.index, y=rates.values, text=rates.values,
                   color_discrete_sequence=[HTN_COLORS["Yes"]],
                   title=f"Hypertension rate by {resolve_column_name(factor).lower()}",
                   labels={"x": resolve_column_name(factor), "y": "Patients with hypertension (%)"})
    chart.update_layout(height=400, yaxis_range=[0, 100])
    st.plotly_chart(chart, use_container_width=True)
    st.caption(
        "The percentage of patients with high blood pressure at each level of the lifestyle habit you choose. "
        " This chart does not account for age, so part of the pattern may simply be older patients."
        f" {DATA_NOTE}"
    )
    st.write("")


def show_correlation_heatmap(preprocessed_hypertension_data):
    columns = ["Age",  "Has_Hypertension"] + MEASUREMENTS
    chart = px.imshow(preprocessed_hypertension_data[columns].corr().round(2), text_auto=True, aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Correlation between numeric columns")
    chart.update_layout(height=600)
    st.plotly_chart(chart, use_container_width=True)


def plot_pulse_pressure_against_mean_arterial_pressure(preprocessed_hypertension_data):

    chart = px.scatter(
        preprocessed_hypertension_data, x="Pulse_Pressure",y="Mean_Arterial_Pressure",
        color="Hypertension", hover_data=[ "Age","Systolic_BP_mmHg","Diastolic_BP_mmHg"],
        title="Pulse Pressure vs Mean Arterial Pressure",
        color_discrete_map={"Yes": "#E45756", "No": "#2E86AB"}
    )
    chart.update_layout(height=600)
    st.plotly_chart(chart, use_container_width=True)

def build_and_display_hypertension_data_page():
    sections = st.navigation([
        st.Page(show_hypertension_data_overview_page, title="Data overview"),
        st.Page(show_hypertension_data_visualization_page, title="Data Visualization"),
    ])
    sections.run()


if __name__ == '__main__':
    build_and_display_hypertension_data_page()

