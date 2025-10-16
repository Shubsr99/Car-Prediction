import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- 1. Load the Trained Model and Preprocessing Info ---
# NOTE: Ensure 'car_price.pkl' is in the same directory as this app.py file
try:
    with open('car_price.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("Error: The model file 'car_price.pkl' was not found.")
    st.stop() # Stop the app if the model isn't found

# --- 2. Define Expected Columns in CORRECT ORDER (CRUCIAL for model prediction) ---
# This list must match the exact feature columns and their order from your x_train DataFrame.
EXPECTED_COLUMNS = [
    # 1. Base Numerical / Ordinal Features (as they appeared after initial cleaning)
    'km_driven', 
    'owner', 
    'mileage', 
    'engine', 
    'max_power', 
    'seats',

    # 2. First Batch of One-Hot Encoded Features (fuel, seller_type, transmission)
    'fuel_CNG', 
    'fuel_Diesel', 
    'fuel_LPG', 
    'fuel_Petrol',
    'seller_type_Dealer', 
    'seller_type_Individual', 
    'seller_type_Trustmark Dealer',
    'transmission_Automatic', 
    'transmission_Manual',

    # 3. Derived Feature (car_age was created AFTER the first OHE batch in notebook)
    'car_age', 
    
    # 4. Final Batch of One-Hot Encoded Features (name_ columns - sorted alphabetically by Pandas)
    'name_Ashok', 'name_Audi', 'name_BMW', 'name_Chevrolet', 'name_Daewoo',
    'name_Datsun', 'name_Fiat', 'name_Force', 'name_Ford', 'name_Honda',
    'name_Hyundai', 'name_Isuzu', 'name_Jaguar', 'name_Jeep', 'name_Kia',
    'name_Land', 'name_Lexus', 'name_Mahindra', 'name_Maruti', 'name_Mercedes-Benz',
    'name_MG', 'name_Mitsubishi', 'name_Nissan', 'name_Opel', 'name_Renault',
    'name_Skoda', 'name_Tata', 'name_Toyota', 'name_Volkswagen', 'name_Volvo'
]

# Mapping for LabelEncoder applied to 'owner' column:
OWNER_MAPPING = {'First Owner': 0, 'Second Owner': 2, 'Third Owner': 4, 'Fourth & Above Owner': 1, 'Test Drive Car': 3}


# --- 3. Prediction Function (Mimics Notebook Preprocessing) ---
def predict_car_price(input_data):
    """
    Takes user input and transforms it to match the model's training data structure.
    """
    # Create a DataFrame from the input data
    df = pd.DataFrame([input_data])
    
    # 1. Calculate 'car_age'
    # The current year is 2025 based on the original notebook: 2025 - car_detail['year']
    df['car_age'] = 2025 - df['year']
    df.drop(columns=['year'], inplace=True)

    # 2. Apply Label Encoding for 'owner'
    df['owner'] = df['owner'].map(OWNER_MAPPING)

    # 3. Apply One-Hot Encoding for all categorical features at once (mimics notebook steps in effect)
    df = pd.get_dummies(df, columns=['fuel', 'seller_type', 'transmission', 'name'], drop_first=True)

    # 4. Convert boolean dtypes created by get_dummies to int 
    bool_cols = [col for col in df.columns if df[col].dtype == 'bool']
    df[bool_cols] = df[bool_cols].astype(int)

    # 5. Create the final feature DataFrame with the correct column order and fill missing OHE columns with 0
    final_df = pd.DataFrame(0, index=[0], columns=EXPECTED_COLUMNS)
    
    # Populate the final DataFrame with user input values
    for col in final_df.columns:
        if col in df.columns:
            final_df[col] = df[col].values[0] # Assign value from the single row DataFrame
            
    # Make prediction
    prediction = model.predict(final_df)
    return prediction[0]


# --- 4. Streamlit App Interface ---
st.set_page_config(
    page_title="Used Car Price Predictor 🚗",
    layout="centered"
)

st.title("🚗 Used Car Price Predictor")
st.markdown("---")

# Full list of car names used in training (including MG)
car_names = ['Maruti', 'Skoda', 'Honda', 'Hyundai', 'Tata', 'Chevrolet', 'Fiat', 'Ford', 
             'Datsun', 'Mitsubishi', 'Nissan', 'Renault', 'Toyota', 'Volkswagen', 'BMW', 
             'Audi', 'Mercedes-Benz', 'Jaguar', 'Lexus', 'Volvo', 'Jeep', 'Land', 
             'Isuzu', 'Kia', 'Force', 'Daewoo', 'Opel', 'Ashok', 'MG']
fuel_types = ['Diesel', 'Petrol', 'CNG', 'LPG']
seller_types = ['Individual', 'Dealer', 'Trustmark Dealer']
transmission_types = ['Manual', 'Automatic']
owner_types = list(OWNER_MAPPING.keys())

# --- User Input Widgets ---
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Car Specifications")
        
        car_name = st.selectbox("Car Manufacturer", sorted(car_names))
        
        max_year = 2025
        min_year = 1990
        year = st.slider("Year of Purchase", min_value=min_year, max_value=max_year, value=2015)
        
        km_driven = st.number_input("Kilometers Driven (km)", min_value=100, value=50000, step=1000)
        
        mileage = st.number_input("Mileage (kmpl)", min_value=5.0, max_value=40.0, value=18.0, step=0.1, format="%.1f")
        
    with col2:
        st.subheader("Car Details")
        
        engine = st.number_input("Engine (CC)", min_value=500.0, max_value=5000.0, value=1200.0, step=10.0)
        
        max_power = st.number_input("Max Power (bhp)", min_value=30.0, max_value=600.0, value=85.0, step=0.1, format="%.1f")
        
        seats = st.number_input("Seats", min_value=2.0, max_value=10.0, value=5.0, step=1.0)
        
        fuel = st.selectbox("Fuel Type", fuel_types)
        
        seller_type = st.selectbox("Seller Type", seller_types)
        
        transmission = st.selectbox("Transmission", transmission_types)
        
        owner = st.selectbox("Owner Type", owner_types)
        

st.markdown("---")

# --- Prediction Button ---
if st.button("Estimate Selling Price", use_container_width=True):
    # Prepare input dictionary for the prediction function
    input_data = {
        'name': car_name,
        'year': year, 
        'km_driven': km_driven,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats
    }

    # Perform Prediction
    try:
        predicted_price = predict_car_price(input_data)
        
        # Format output
        formatted_price = f"₹ {predicted_price:,.2f}" 
        
        st.success("✅ **Predicted Price Range**")
        st.metric(label="Estimated Selling Price", value=formatted_price)
        st.markdown(f"*(Prediction generated using your trained Random Forest Model.)*")

    except Exception as e:
        st.error(f"An unexpected error occurred during prediction: {e}")
        st.warning("Please double-check that your 'car_price.pkl' file was trained on data with the exact column structure defined in the code.")