import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration for a premium look
st.set_page_config(
    page_title="King County House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS Styling (Glassmorphism & Sleek Colors)
st.markdown("""
    <style>
        /* Import Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        * {
            font-family: 'Outfit', sans-serif;
        }
        
        /* Main Container Styling */
        .reportview-container {
            background: linear-gradient(135deg, #0e1117 0%, #161b22 100%);
        }
        
        /* Premium Card Styling */
        .premium-card {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            margin-bottom: 20px;
            transition: all 0.3s ease-in-out;
        }
        .premium-card:hover {
            border: 1px solid rgba(0, 150, 255, 0.3);
            box-shadow: 0 8px 32px 0 rgba(0, 150, 255, 0.1);
        }
        
        /* Value highlights */
        .price-text {
            font-size: 3rem;
            font-weight: 800;
            color: #00d4ff;
            text-shadow: 0 0 10px rgba(0, 212, 255, 0.4);
            margin-bottom: 10px;
        }
        
        .section-header {
            font-size: 1.8rem;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 15px;
            border-left: 4px solid #0096ff;
            padding-left: 12px;
        }
        
        /* Sidebar layout styling */
        .sidebar-header {
            font-size: 1.5rem;
            font-weight: 600;
            color: #00d4ff;
            margin-bottom: 20px;
        }
        
        /* Clean Table Styling inside Premium Cards */
        .premium-card table {
            width: 100% !important;
            border-collapse: collapse !important;
            border: none !important;
            margin: 0 !important;
        }
        .premium-card tr {
            border: none !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
            background-color: transparent !important;
        }
        .premium-card tr:last-child {
            border-bottom: none !important;
        }
        .premium-card td {
            border: none !important;
            padding: 10px 0 !important;
            background-color: transparent !important;
        }
    </style>
""", unsafe_allow_html=True)

# Cache resource for loading the trained model
@st.cache_resource
def load_model():
    # Load the dynamically saved polynomial regression pipeline
    return joblib.load('best_model_polynomial_regression_degree2.joblib')

# Cache data for loading the housing dataset (used for dropdowns & visualization)
@st.cache_data
def load_data():
    df_raw = pd.read_csv('kc_house_data.csv')
    df = pd.DataFrame()
    df['Area'] = df_raw['sqft_living']
    df['Bedrooms'] = df_raw['bedrooms']
    df['Bathrooms'] = df_raw['bathrooms']
    df['Floors'] = df_raw['floors']
    df['YearBuilt'] = df_raw['yr_built']
    df['Location'] = df_raw['zipcode'].astype(str)
    
    condition_map = {1: 'Poor', 2: 'Poor', 3: 'Fair', 4: 'Good', 5: 'Excellent'}
    df['Condition'] = df_raw['condition'].map(condition_map)
    df['Garage'] = df_raw['waterfront'].map({0: 'No', 1: 'Yes'})
    df['Price'] = df_raw['price']
    return df

# Load assets
try:
    model = load_model()
    df = load_data()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error loading model or dataset: {e}")

# App Title & Subtitle
st.markdown("<h1 style='text-align: center; color: #ffffff; font-weight: 800; margin-bottom: 5px;'>🏠 King County House Valuation</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #8b949e; font-size: 1.2rem; margin-bottom: 40px;'>Predicting market values in the Seattle region using an optimized machine learning pipeline.</p>", unsafe_allow_html=True)

if model_loaded:
    # Sidebar - House Features Inputs
    st.sidebar.markdown("<div class='sidebar-header'>Property Parameters</div>", unsafe_allow_html=True)
    st.sidebar.image("https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExMGp2bndlc3Z4NGE3bHRqc2J5b2ZxNGh2bTF5ZW9uaTRwNnB5dTV1MiZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/sdT5XG0EAqUuGi0UJZ/giphy.gif")
    
    # Numerical features
    st.sidebar.subheader("📐 Size & Layout")
    area = st.sidebar.slider(
        "Living Area (sqft)", 
        min_value=int(df['Area'].min()), 
        max_value=int(df['Area'].max()), 
        value=2000, 
        step=50
    )
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        bedrooms = st.sidebar.number_input(
            "Bedrooms", 
            min_value=0, 
            max_value=15, 
            value=3, 
            step=1
        )
        floors = st.sidebar.number_input(
            "Floors", 
            min_value=1.0, 
            max_value=4.0, 
            value=1.5, 
            step=0.5
        )
    with col2:
        bathrooms = st.sidebar.number_input(
            "Bathrooms", 
            min_value=0.0, 
            max_value=10.0, 
            value=2.0, 
            step=0.25
        )
        year_built = st.sidebar.slider(
            "Year Built", 
            min_value=int(df['YearBuilt'].min()), 
            max_value=int(df['YearBuilt'].max()), 
            value=1975, 
            step=1
        )
        
    st.sidebar.markdown("---")
    
    # Categorical features
    st.sidebar.subheader("📍 Location & Specifications")
    unique_zipcodes = sorted(df['Location'].unique())
    location = st.sidebar.selectbox("Location (Zip Code)", unique_zipcodes, index=unique_zipcodes.index("98052") if "98052" in unique_zipcodes else 0)
    
    col3, col4 = st.sidebar.columns(2)
    with col3:
        condition = st.sidebar.selectbox("Condition", ["Poor", "Fair", "Good", "Excellent"], index=2)
    with col4:
        garage = st.sidebar.selectbox("Waterfront View (Garage)", ["No", "Yes"], index=0)

    # Prepare input dataframe matching training columns exactly
    input_data = pd.DataFrame([{
        'Area': area,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Floors': floors,
        'YearBuilt': year_built,
        'Location': location,
        'Condition': condition,
        'Garage': garage
    }])

    # Run Prediction
    try:
        predicted_val = model.predict(input_data)[0]
        # Restrict negative price predictions logically
        predicted_val = max(predicted_val, 15000.0)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        predicted_val = 0.0

    # Layout: Two columns for Result Card & Visualization
    main_col1, main_col2 = st.columns([1, 1.2])

    with main_col1:
        st.markdown("<div class='section-header'>Valuation Output</div>", unsafe_allow_html=True)
        
        # Result Card
        st.markdown(f"""
            <div class='premium-card'>
                <h3 style='margin-top: 0; color: #8b949e; font-size: 1.1rem; text-transform: uppercase; letter-spacing: 1px;'>Estimated House Value</h3>
                <div class='price-text'>${predicted_val:,.2f}</div>
                <p style='color: #8b949e; font-size: 0.95rem; margin-bottom: 20px;'>Based on property variables using our optimized Polynomial Regression pipeline.</p>
                <div style='display: flex; justify-content: space-between; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 15px;'>
                    <div>
                        <span style='color: #8b949e; display: block; font-size: 0.85rem;'>Price per Sq Ft</span>
                        <strong style='color: #ffffff; font-size: 1.1rem;'>${predicted_val / area:,.2f}/sqft</strong>
                    </div>
                    <div>
                        <span style='color: #8b949e; display: block; font-size: 0.85rem;'>Zipcode Average</span>
                        <strong style='color: #ffffff; font-size: 1.1rem;'>${df[df['Location'] == location]['Price'].mean():,.0f}</strong>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Property details card
        st.markdown(f"""
            <div class='premium-card'>
                <h4 style='margin-top: 0; color: #ffffff;'>Property Specification Summary</h4>
                <table style='width: 100%; border-collapse: collapse;'>
                    <tr style='border-bottom: 1px solid rgba(255,255,255,0.05);'>
                        <td style='padding: 8px 0; color: #8b949e;'>Living Space</td>
                        <td style='padding: 8px 0; text-align: right; color: #ffffff;'><strong>{area:,} sqft</strong></td>
                    </tr>
                    <tr style='border-bottom: 1px solid rgba(255,255,255,0.05);'>
                        <td style='padding: 8px 0; color: #8b949e;'>Rooms</td>
                        <td style='padding: 8px 0; text-align: right; color: #ffffff;'><strong>{bedrooms} Bed / {bathrooms} Bath</strong></td>
                    </tr>
                    <tr style='border-bottom: 1px solid rgba(255,255,255,0.05);'>
                        <td style='padding: 8px 0; color: #8b949e;'>Year Built</td>
                        <td style='padding: 8px 0; text-align: right; color: #ffffff;'><strong>{year_built} ({2026 - year_built} years old)</strong></td>
                    </tr>
                    <tr style='border-bottom: 1px solid rgba(255,255,255,0.05);'>
                        <td style='padding: 8px 0; color: #8b949e;'>Condition / View</td>
                        <td style='padding: 8px 0; text-align: right; color: #ffffff;'><strong>{condition} / Waterfront: {garage}</strong></td>
                    </tr>
                </table>
            </div>
        """, unsafe_allow_html=True)

    with main_col2:
        st.markdown("<div class='section-header'>Market Context & Distribution</div>", unsafe_allow_html=True)
        
        # Distribution plot showing where the prediction sits
        # Filter the dataset around the selected zipcode to make the plot representative
        zipcode_df = df[df['Location'] == location]
        if len(zipcode_df) < 20: # If too few values in zipcode, use the whole dataset
            zipcode_df = df
            plot_title = f"Price Distribution across all of King County"
        else:
            plot_title = f"Price Distribution in Zip Code {location} (N = {len(zipcode_df)})"
            
        fig = px.histogram(
            zipcode_df, 
            x="Price", 
            nbins=40,
            title=plot_title,
            color_discrete_sequence=['rgba(0, 150, 255, 0.4)'],
            labels={"Price": "Price ($)"}
        )
        
        # Add a line representing the user's prediction
        fig.add_vline(
            x=predicted_val, 
            line_width=3, 
            line_dash="dash", 
            line_color="#00d4ff",
            annotation_text=f"Your Estimate: ${predicted_val:,.0f}",
            annotation_position="top right"
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color="#8b949e",
            title_font_color="#ffffff",
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', tickformat="$s"),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            margin=dict(l=20, r=20, t=50, b=20),
            height=380
        )
        
        st.plotly_chart(fig, width="stretch")

else:
    st.warning("Please make sure that 'best_model_polynomial_regression_degree2.joblib' and 'kc_house_data.csv' are in the project folder.")
