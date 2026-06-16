import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import io

def load_data(file_path_or_buffer):
    """
    Loads dataset from a file path or file-like buffer (for Streamlit file uploader).
    """
    try:
        if isinstance(file_path_or_buffer, bytes):
            df = pd.read_csv(io.BytesIO(file_path_or_buffer))
        elif isinstance(file_path_or_buffer, str):
            df = pd.read_csv(file_path_or_buffer)
        else:
            df = pd.read_csv(file_path_or_buffer)
        return df
    except Exception as e:
        raise ValueError(f"Error loading CSV file: {str(e)}")

def get_data_info(df):
    """
    Returns basic information about the dataset.
    - shape: tuple
    - columns: list
    - missing_values: pd.Series
    - dtypes: pd.Series
    - summary_stats: pd.DataFrame
    """
    info = {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": df.isnull().sum(),
        "dtypes": df.dtypes,
        "summary_stats": df.describe(include='all')
    }
    return info

def preprocess_and_scale_data(df, selected_features):
    """
    Preprocesses the selected features:
    - Fills or drops missing values in selected_features.
    - Encodes categorical features (like Gender) using Label Encoding.
    - Scales numeric and encoded features using StandardScaler.
    Returns:
        scaled_features_df: pd.DataFrame (scaled features with original index)
        scaler: StandardScaler instance
        preprocessed_df: pd.DataFrame (the subset of df with encoded features, not scaled)
    """
    if not selected_features:
        raise ValueError("No features selected for scaling.")
        
    df_copy = df.copy()
    
    # 1. Fill missing values (for numeric, use median; for categorical, use mode)
    for col in selected_features:
        if df_copy[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df_copy[col]):
                df_copy[col] = df_copy[col].fillna(df_copy[col].median())
            else:
                df_copy[col] = df_copy[col].fillna(df_copy[col].mode()[0])
                
    # 2. Encode categorical features in selected_features
    # We will map simple Binary columns or use LabelEncoder/mapping.
    encoded_features_df = pd.DataFrame(index=df_copy.index)
    
    for col in selected_features:
        if pd.api.types.is_numeric_dtype(df_copy[col]):
            encoded_features_df[col] = df_copy[col]
        else:
            # Let's map categorical to integers.
            # Handle special case of Gender: Female -> 1, Male -> 0 for Mall_Customers compatibility, 
            # otherwise sort alphabetically and map to integers.
            unique_vals = sorted(df_copy[col].dropna().unique())
            if set(unique_vals) == {'Female', 'Male'}:
                mapping = {'Male': 0, 'Female': 1}
            else:
                mapping = {val: idx for idx, val in enumerate(unique_vals)}
            
            encoded_features_df[col] = df_copy[col].map(mapping)
            
    # 3. Standardize selected features
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(encoded_features_df)
    scaled_features_df = pd.DataFrame(scaled_values, columns=selected_features, index=df_copy.index)
    
    return scaled_features_df, scaler, encoded_features_df

def filter_data(df, gender_col=None, gender_val=None, 
                age_col=None, age_range=None, 
                income_col=None, income_range=None, 
                spending_col=None, spending_range=None):
    """
    Filters the dataset based on sidebar filter criteria.
    """
    filtered_df = df.copy()
    
    # Filter by gender
    if gender_col and gender_val and gender_val != "All":
        filtered_df = filtered_df[filtered_df[gender_col] == gender_val]
        
    # Filter by age range
    if age_col and age_range:
        filtered_df = filtered_df[(filtered_df[age_col] >= age_range[0]) & (filtered_df[age_col] <= age_range[1])]
        
    # Filter by income range
    if income_col and income_range:
        filtered_df = filtered_df[(filtered_df[income_col] >= income_range[0]) & (filtered_df[income_col] <= income_range[1])]
        
    # Filter by spending score range
    if spending_col and spending_range:
        filtered_df = filtered_df[(filtered_df[spending_col] >= spending_range[0]) & (filtered_df[spending_col] <= spending_range[1])]
        
    return filtered_df

def auto_detect_columns(df):
    """
    Attempts to auto-detect important columns like Gender, Age, Income, and Spending Score.
    """
    cols = list(df.columns)
    detected = {
        "gender": None,
        "age": None,
        "income": None,
        "spending": None,
        "id": None
    }
    
    for c in cols:
        c_lower = c.lower()
        if "id" in c_lower:
            detected["id"] = c
        elif "gender" in c_lower or "sex" in c_lower:
            detected["gender"] = c
        elif "age" in c_lower:
            detected["age"] = c
        elif "income" in c_lower or "salary" in c_lower or "revenue" in c_lower:
            detected["income"] = c
        elif "spending" in c_lower or "score" in c_lower:
            detected["spending"] = c
            
    # Fill defaults if not found
    if not detected["id"] and len(cols) > 0:
        detected["id"] = cols[0]
    if not detected["gender"] and any(df[c].astype(str).str.lower().isin(['male', 'female', 'm', 'f']).any() for c in cols):
        for c in cols:
            if df[c].astype(str).str.lower().isin(['male', 'female', 'm', 'f']).any():
                detected["gender"] = c
                break
    
    # Guess based on type & column name if still missing
    for c in cols:
        if c in detected.values():
            continue
        c_lower = c.lower()
        if pd.api.types.is_numeric_dtype(df[c]):
            if not detected["age"] and ("age" in c_lower or (df[c].max() <= 100 and df[c].min() >= 5)):
                detected["age"] = c
            elif not detected["spending"] and ("spending" in c_lower or "score" in c_lower or df[c].max() <= 100):
                detected["spending"] = c
            elif not detected["income"] and ("income" in c_lower or "salary" in c_lower or df[c].max() > 100):
                detected["income"] = c
                
    return detected
