
import streamlit as st
import pandas as pd
import joblib

# Load saved model
data = joblib.load("quality_prediction_model.pkl")

model = data["model"]

# Page configuration
st.set_page_config(
    page_title="3D Printing Quality Predictor",
    page_icon="🏭",
    layout="wide"
)

# Custom heading
st.title("🏭 Additive Manufacturing Quality Prediction")
st.subheader("Machine Learning Based Quality Prediction System")

st.write(
    "Predict the mechanical performance of 3D printed "
    "components using manufacturing process parameters."
)

st.divider()

# Sidebar
st.sidebar.title("Project Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Home Dashboard",
        "Quality Prediction",
        "Model Performance",
        "Parameter Analysis"
    ]
)

# HOME DASHBOARD
if page == "Home Dashboard":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Samples", "500")
    col2.metric("Input Parameters", "6")
    col3.metric("ML Algorithm", "Random Forest")

    st.divider()

    st.subheader("About Our Project")

    st.write("""
    This project uses Machine Learning to predict the
    peak stress of additively manufactured components.

    The model learns from experimental 3D printing data
    and predicts mechanical performance based on
    manufacturing process parameters.
    """)

    st.info(
        "Our main objective is to support better "
        "manufacturing decisions through data-based prediction."
    )

# QUALITY PREDICTION
elif page == "Quality Prediction":

    st.header("3D Printing Prediction Simulator")

    st.write("Enter the manufacturing parameters below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            printer = st.selectbox(
                "Printer Type",
                data["printer_options"]
            )

            material = st.selectbox(
                "Material",
                data["material_options"]
            )

            layer = st.selectbox(
                "Layer Thickness (mm)",
                data["layer_options"]
            )

        with col2:

            density = st.selectbox(
                "Infill Density (%)",
                data["density_options"]
            )

            pattern = st.selectbox(
                "Infill Pattern",
                data["pattern_options"]
            )

            speed = st.selectbox(
                "Printing Speed (mm/s)",
                data["speed_options"]
            )

        submit = st.form_submit_button(
            "Predict Peak Stress",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame([{
            "Printer Type": printer,
            "Material": material,
            "Layer Thickness (mm)": layer,
            "Infill Density (%)": density,
            "Infill Pattern": pattern,
            data["speed_col"]: speed
        }])

        prediction = model.predict(input_data)[0]

        st.success("Prediction generated successfully!")

        st.metric(
            "Predicted Peak Stress",
            f"{prediction:,.2f} kPa"
        )

        st.write("### Selected Manufacturing Parameters")

        st.dataframe(input_data, use_container_width=True)

        if "history" not in st.session_state:
            st.session_state.history = []

        result = input_data.copy()
        result["Predicted Peak Stress (kPa)"] = prediction

        st.session_state.history.append(result)

    if "history" in st.session_state:
        st.divider()
        st.subheader("Prediction History")

        history_df = pd.concat(
            st.session_state.history,
            ignore_index=True
        )

        st.dataframe(history_df, use_container_width=True)

        st.download_button(
            "Download Prediction History",
            history_df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

# MODEL PERFORMANCE
elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{data['mae']:.2f} kPa")
    col2.metric("RMSE", f"{data['rmse']:.2f} kPa")
    col3.metric("R² Score", f"{data['r2']:.4f}")

    st.write("""
    MAE measures the average absolute prediction error.
    RMSE gives more weight to larger errors.
    R² measures how well the model explains variation
    in the actual peak stress values.
    """)

# PARAMETER ANALYSIS
elif page == "Parameter Analysis":

    st.header("Manufacturing Parameter Analysis")

    importance_df = pd.DataFrame({
        "Parameter": data["feature_names"],
        "Importance": data["feature_importance"]
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=True
    )

    st.write("### Feature Importance")

    st.bar_chart(
        importance_df.set_index("Parameter")
    )

    st.write("""
    This graph displays how much the trained Random
    Forest model relies on each input feature when
    making its predictions.
    """)

st.divider()

st.caption(
    "Final Year / Group Project | Machine Learning "
    "Based Additive Manufacturing Quality Prediction"
)
