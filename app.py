import streamlit as st
import pandas as pd
import joblib
import os

# Page Config
st.set_page_config(
    page_title="Insurance Claim Prediction",
    layout="wide"
)

# Title and Description
st.title("🛡️ Insurance Claim Fraud Detection App")
st.markdown("""
This application predicts the likelihood of a claim being fraudulent using a **Tuned XGBoost Model**. 
Please enter the claim details below.
""")

# --- 1. LOAD MODEL ---
@st.cache_resource
def load_model():
    model_path = 'threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_52.pkl'
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}. Please ensure the .pkl file is in the same directory.")
        return None
    return joblib.load(model_path)

model = load_model()

# --- 2. DEFINE OPTIONS (Based on Source 2, 3, 4) ---
# Hardcoded to ensure strict adherence to the training data format
#

cat_values = {
    'Month': ['Dec', 'Jan', 'Oct', 'Jun', 'Feb', 'Nov', 'Apr', 'Mar', 'Aug', 'Jul', 'May', 'Sep'],
    'DayOfWeek': ['Wednesday', 'Friday', 'Saturday', 'Monday', 'Tuesday', 'Sunday', 'Thursday'],
    'Make': ['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 'Pontiac', 'Accura', 'Dodge', 'Mercury', 'Jaguar', 'Nisson', 'VW', 'Saab', 'Saturn', 'Porche', 'BMW', 'Mecedes', 'Ferrari', 'Lexus'],
    'AccidentArea': ['Urban', 'Rural'],
    'DayOfWeekClaimed': ['Tuesday', 'Monday', 'Thursday', 'Friday', 'Wednesday', 'Saturday', 'Sunday', '0'],
    'MonthClaimed': ['Jan', 'Nov', 'Jul', 'Feb', 'Mar', 'Dec', 'Apr', 'Aug', 'May', 'Jun', 'Sep', 'Oct', '0'],
    'Sex': ['Female', 'Male'],
    'MaritalStatus': ['Single', 'Married', 'Widow', 'Divorced'],
    'Fault': ['Policy Holder', 'Third Party'],
    'PolicyType': ['Sport - Liability', 'Sport - Collision', 'Sedan - Liability', 'Utility - All Perils', 'Sedan - All Perils', 'Sedan - Collision', 'Utility - Collision', 'Utility - Liability', 'Sport - All Perils'],
    'VehicleCategory': ['Sport', 'Utility', 'Sedan'],
    'VehiclePrice': ['more than 69000', '20000 to 29000', '30000 to 39000', 'less than 20000', '40000 to 59000', '60000 to 69000'],
    'Days_Policy_Accident': ['more than 30', '15 to 30', 'none', '1 to 7', '8 to 15'],
    'Days_Policy_Claim': ['more than 30', '15 to 30', '8 to 15', 'none'],
    'PastNumberOfClaims': ['none', '1', '2 to 4', 'more than 4'],
    'AgeOfVehicle': ['3 years', '6 years', '7 years', 'more than 7', '5 years', 'new', '4 years', '2 years'],
    'AgeOfPolicyHolder': ['26 to 30', '31 to 35', '41 to 50', '51 to 65', '21 to 25', '36 to 40', '16 to 17', 'over 65', '18 to 20'],
    'PoliceReportFiled': ['No', 'Yes'],
    'WitnessPresent': ['No', 'Yes'],
    'AgentType': ['External', 'Internal'],
    'NumberOfSuppliments': ['none', 'more than 5', '3 to 5', '1 to 2'],
    'AddressChange_Claim': ['1 year', 'no change', '4 to 8 years', '2 to 3 years', 'under 6 months'],
    'NumberOfCars': ['3 to 4', '1 vehicle', '2 vehicles', '5 to 8', 'more than 8'],
    'BasePolicy': ['Liability', 'Collision', 'All Perils']
}

# --- 3. INPUT FORM ---

# We group the features logically using st.form and st.expander
with st.form("prediction_form"):
    
    # GROUP A: ACCIDENT & TIME DETAILS
    with st.expander("📅 Accident & Time Details", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            Month = st.selectbox("Month of Accident", options=cat_values['Month'])
            WeekOfMonth = st.slider("Week of Month (Accident)", 1, 5, 3) #
            DayOfWeek = st.selectbox("Day of Accident", options=cat_values['DayOfWeek'])
            Year = st.slider("Year", 1994, 1996, 1994) #
        with c2:
            AccidentArea = st.selectbox("Accident Area", options=cat_values['AccidentArea'])
            MonthClaimed = st.selectbox("Month Claimed", options=cat_values['MonthClaimed'])
            WeekOfMonthClaimed = st.slider("Week of Month (Claimed)", 1, 5, 3) #
        with c3:
            DayOfWeekClaimed = st.selectbox("Day Claimed", options=cat_values['DayOfWeekClaimed'])
            Fault = st.selectbox("Fault", options=cat_values['Fault'])
            PoliceReportFiled = st.selectbox("Police Report Filed?", options=cat_values['PoliceReportFiled'])
            WitnessPresent = st.selectbox("Witness Present?", options=cat_values['WitnessPresent'])

    # GROUP B: POLICY DETAILS
    with st.expander("📄 Policy Information"):
        c1, c2, c3 = st.columns(3)
        with c1:
            PolicyType = st.selectbox("Policy Type", options=cat_values['PolicyType'])
            BasePolicy = st.selectbox("Base Policy", options=cat_values['BasePolicy'])
            PolicyNumber = st.number_input("Policy Number", min_value=1, step=1, value=1000) #
            RepNumber = st.slider("Rep Number", 1, 16, 8) #
        with c2:
            Deductible = st.select_slider("Deductible", options=[300, 400, 500, 700], value=400) #
            AgentType = st.selectbox("Agent Type", options=cat_values['AgentType'])
            NumberOfSuppliments = st.selectbox("Number of Supplements", options=cat_values['NumberOfSuppliments'])
        with c3:
            Days_Policy_Accident = st.selectbox("Days: Policy to Accident", options=cat_values['Days_Policy_Accident'])
            Days_Policy_Claim = st.selectbox("Days: Policy to Claim", options=cat_values['Days_Policy_Claim'])
            PastNumberOfClaims = st.selectbox("Past Number of Claims", options=cat_values['PastNumberOfClaims'])

    # GROUP C: DRIVER & DEMOGRAPHICS
    with st.expander("👤 Driver & Demographics"):
        c1, c2, c3 = st.columns(3)
        with c1:
            Sex = st.selectbox("Sex", options=cat_values['Sex'])
            MaritalStatus = st.selectbox("Marital Status", options=cat_values['MaritalStatus'])
        with c2:
            Age = st.number_input("Age", min_value=0, max_value=80, value=30) #
            AgeOfPolicyHolder = st.selectbox("Age Group of Policy Holder", options=cat_values['AgeOfPolicyHolder'])
        with c3:
            DriverRating = st.slider("Driver Rating", 1, 4, 2) #
            AddressChange_Claim = st.selectbox("Address Change History", options=cat_values['AddressChange_Claim'])

    # GROUP D: VEHICLE DETAILS
    with st.expander("🚗 Vehicle Details"):
        c1, c2, c3 = st.columns(3)
        with c1:
            Make = st.selectbox("Vehicle Make", options=cat_values['Make'])
            VehicleCategory = st.selectbox("Vehicle Category", options=cat_values['VehicleCategory'])
        with c2:
            VehiclePrice = st.selectbox("Vehicle Price", options=cat_values['VehiclePrice'])
            AgeOfVehicle = st.selectbox("Age of Vehicle", options=cat_values['AgeOfVehicle'])
        with c3:
            NumberOfCars = st.selectbox("Number of Cars", options=cat_values['NumberOfCars'])

    # SUBMIT BUTTON
    submit_btn = st.form_submit_button("🔍 Predict Fraud Probability")

# --- 4. PREDICTION LOGIC ---

if submit_btn and model:
    # Construct DataFrame based on ALL columns in source 1
    input_data = pd.DataFrame({
        'Month': [Month],
        'WeekOfMonth': [WeekOfMonth],
        'DayOfWeek': [DayOfWeek],
        'Make': [Make],
        'AccidentArea': [AccidentArea],
        'DayOfWeekClaimed': [DayOfWeekClaimed],
        'MonthClaimed': [MonthClaimed],
        'WeekOfMonthClaimed': [WeekOfMonthClaimed],
        'Sex': [Sex],
        'MaritalStatus': [MaritalStatus],
        'Age': [Age],
        'Fault': [Fault],
        'PolicyType': [PolicyType],
        'VehicleCategory': [VehicleCategory],
        'VehiclePrice': [VehiclePrice],
        'PolicyNumber': [PolicyNumber],
        'RepNumber': [RepNumber],
        'Deductible': [Deductible],
        'DriverRating': [DriverRating],
        'Days_Policy_Accident': [Days_Policy_Accident],
        'Days_Policy_Claim': [Days_Policy_Claim],
        'PastNumberOfClaims': [PastNumberOfClaims],
        'AgeOfVehicle': [AgeOfVehicle],
        'AgeOfPolicyHolder': [AgeOfPolicyHolder],
        'PoliceReportFiled': [PoliceReportFiled],
        'WitnessPresent': [WitnessPresent],
        'AgentType': [AgentType],
        'NumberOfSuppliments': [NumberOfSuppliments],
        'AddressChange_Claim': [AddressChange_Claim],
        'NumberOfCars': [NumberOfCars],
        'Year': [Year],
        'BasePolicy': [BasePolicy]
    })
    
    # Display Input Data Summary
    st.subheader("📝 Input Summary")
    st.dataframe(input_data)

    try:
        # Prediction
        prediction = model.predict(input_data)[0]
        
        # Determine Probability (if supported by the wrapper)
        # Note: TunedThresholdClassifierCV usually wraps an estimator. 
        # We try to access predict_proba if available.
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_data)[0][1] # Probability of Class 1 (Fraud)
            confidence = f"{proba:.2%}"
        else:
            confidence = "N/A"

        st.markdown("---")
        st.subheader("📢 Prediction Result")

        if prediction == 1:
            st.error(f"⚠️ FRAUD DETECTED (Model Confidence: {confidence})")
            st.write("The model has flagged this claim as potentially fraudulent.")
        else:
            st.success(f"✅ LEGITIMATE CLAIM (Model Confidence: {confidence})")
            st.write("The model indicates this claim appears normal.")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.write("Please check that the inputs match the model's training data structure.")