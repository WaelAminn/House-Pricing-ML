# 🏠 King County House Price Predictor

A premium interactive machine learning web application built with **Streamlit**, **Scikit-Learn**, and **Plotly** to predict house prices in King County, Washington (including Seattle). The application uses a trained **Polynomial Regression model (Degree 2)** to provide real-time price valuations based on property characteristics and displays rich interactive visualizations of the underlying dataset.

---

## ✨ Features

- **Real-Time Valuations**: Instantly estimate house prices based on key property details:
  - Living Area (sqft)
  - Number of Bedrooms & Bathrooms
  - Floors
  - Construction/Renovation Year
  - Zip Code Location
  - Property Condition (Poor to Excellent)
  - Waterfront View (Yes/No)
- **Interactive Visualizations**: Explores housing data trends with dynamically rendered Plotly charts, including price-to-area distributions.
- **Modern Dashboard UI**: Styled with sleek custom CSS, Outfit typography, glassmorphism card panels, and responsive widgets for a premium, unified user experience.
- **Robust ML Pipeline**: Implements polynomial feature mapping combined with linear regression for high-accuracy predictions, bundled as a serialized scikit-learn pipeline.

---

## 🛠️ Tech Stack

* **Frontend Framework**: [Streamlit](https://streamlit.io/) (Interactive web dashboard)
* **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/) (Pipeline, Polynomial Features, Linear Regression)
* **Data Visualization**: [Plotly Express & Graph Objects](https://plotly.com/) (Interactive plots)
* **Data Processing**: [Pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)
* **Model Serialization**: [Joblib](https://joblib.readthedocs.io/)

---

## 📂 Project Structure

```bash
├── House Pricing ML/
│   ├── .gitignore                                 # Excludes venv, cache files, and IDE settings
│   ├── app.py                                     # Core Streamlit web application & styling
│   ├── House_Price_Prediction.ipynb              # Jupyter notebook for EDA & model training
│   ├── best_model_polynomial_regression_degree2.joblib # Serialized degree-2 polynomial model
│   ├── kc_house_data.csv                          # King County Housing Dataset (21,613 records)
│   ├── requirements.txt                           # Python dependencies list
│   └── README.md                                  # Project documentation
```

---

## 🚀 Getting Started

Follow these steps to run the application locally on your computer:

### 1. Prerequisites
Make sure you have **Python 3.8+** installed. You can check your version with:
```bash
python --version
```

### 2. Set Up a Virtual Environment (Recommended)
Set up a clean environment to isolate dependencies:
```bash
# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows (Command Prompt/PowerShell):
.venv\Scripts\activate

# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
Install all the required python packages using pip:
```bash
pip install -r requirements.txt
```

### 4. Run the Application
Start the Streamlit development server:
```bash
streamlit run app.py
```
This will start the local server and automatically open a new tab in your web browser, typically at `http://localhost:8501`.

---

## 📊 Model Information

The model is trained on the popular **King County Housing dataset**, which contains sales records from King County, Washington.
- **Features Used**: Living space square footage, number of bedrooms/bathrooms, number of floors, year built, zipcode, overall condition grade, and waterfront status.
- **Algorithm**: A degree-2 **Polynomial Features** transform followed by **Linear Regression** was selected as the best performing model. The non-linear interactions between variables (such as location and square footage) allow the model to make highly localized and accurate predictions.

---

## 👥 Contributing

Feel free to open issues or pull requests to improve the model's accuracy, add new visualizations, or optimize the app performance!
