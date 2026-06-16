import streamlit as st
import pandas as pd
import numpy as np
import os
import io

# Import custom modules
from src.data_handler import (
    load_data, get_data_info, preprocess_and_scale_data, filter_data, auto_detect_columns
)
from src.models import (
    compute_kmeans_tuning_metrics, suggest_optimal_k, train_kmeans, generate_segment_profiles
)
from src.visualizations import (
    plot_histogram, plot_boxplot, plot_correlation_heatmap, plot_pairplot,
    plot_gender_distribution, plot_age_groups, plot_income_groups,
    plot_elbow_curve, plot_silhouette_scores, plot_2d_clusters, plot_3d_clusters
)

# Page configuration
st.set_page_col_width = "wide"  # deprecated in new streamlit, we use layout='wide'
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom styling for glassmorphic cards and fonts
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet">

<style>
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        color: #1E1E24;
    }
    
    /* Premium Styling for Metric Cards */
    .kpi-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.4);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.05);
        transition: all 0.3s ease;
        margin-bottom: 20px;
    }
    
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.1);
        border: 1px solid rgba(67, 97, 238, 0.3);
    }
    
    .kpi-title {
        font-size: 14px;
        font-weight: 600;
        color: #6C757D;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    
    .kpi-value {
        font-size: 32px;
        font-weight: 800;
        color: #4361EE;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Recommendations Box styling */
    .rec-box {
        background: #F8F9FA;
        border-left: 5px solid #4361EE;
        padding: 16px;
        border-radius: 4px 12px 12px 4px;
        margin-bottom: 15px;
    }
    
    /* Accent text styling */
    .highlight-text {
        color: #F72585;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE SETUP -----------------
if 'raw_data' not in st.session_state:
    st.session_state.raw_data = None
if 'features' not in st.session_state:
    st.session_state.features = []
if 'k_tuning_calculated' not in st.session_state:
    st.session_state.k_tuning_calculated = False
if 'k_values' not in st.session_state:
    st.session_state.k_values = []
if 'wcss_list' not in st.session_state:
    st.session_state.wcss_list = []
if 'silhouette_list' not in st.session_state:
    st.session_state.silhouette_list = []
if 'db_list' not in st.session_state:
    st.session_state.db_list = []
if 'clustered_data' not in st.session_state:
    st.session_state.clustered_data = None
if 'centroids' not in st.session_state:
    st.session_state.centroids = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'optimal_k' not in st.session_state:
    st.session_state.optimal_k = 5
if 'chosen_k' not in st.session_state:
    st.session_state.chosen_k = 5
if 'segment_profiles' not in st.session_state:
    st.session_state.segment_profiles = None

# Default Local File Path
DEFAULT_CSV = "/Users/akhilrajput/Desktop/project 1/Mall_Customers.csv"

# ----------------- SIDEBAR -----------------
st.sidebar.markdown("<h2 style='text-align: center;'>🎯 Navigation & Config</h2>", unsafe_allow_html=True)

# Data Upload section
st.sidebar.markdown("### 📂 1. Data Source")
data_source = st.sidebar.radio(
    "Choose Dataset Source:",
    ("Use Sample Mall Customers Data", "Upload Custom CSV File")
)

# Load the data
df = None
if data_source == "Use Sample Mall Customers Data":
    if os.path.exists(DEFAULT_CSV):
        try:
            df = load_data(DEFAULT_CSV)
        except Exception as e:
            st.sidebar.error(f"Failed to load sample data: {e}")
    else:
        st.sidebar.error(f"Sample file not found at {DEFAULT_CSV}. Please upload a custom CSV.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            # Read bytes to keep in session state
            file_bytes = uploaded_file.read()
            df = load_data(file_bytes)
        except Exception as e:
            st.sidebar.error(f"Error loading custom file: {e}")

if df is not None:
    st.session_state.raw_data = df
else:
    st.sidebar.warning("Waiting for dataset to load...")

# Columns detection
detected_cols = {}
if st.session_state.raw_data is not None:
    df = st.session_state.raw_data
    detected_cols = auto_detect_columns(df)
    
    # Sidebar Filters Section
    st.sidebar.markdown("### 🔍 2. Dataset Filters")
    
    # Gender filter
    gender_col = detected_cols.get("gender")
    gender_filter_val = "All"
    if gender_col:
        gender_options = ["All"] + list(df[gender_col].dropna().unique())
        gender_filter_val = st.sidebar.selectbox("Filter by Gender:", gender_options)
        
    # Age filter
    age_col = detected_cols.get("age")
    age_range_val = None
    if age_col:
        min_age, max_age = int(df[age_col].min()), int(df[age_col].max())
        age_range_val = st.sidebar.slider("Filter by Age Range:", min_age, max_age, (min_age, max_age))
        
    # Income filter
    income_col = detected_cols.get("income")
    income_range_val = None
    if income_col:
        min_income, max_income = int(df[income_col].min()), int(df[income_col].max())
        income_range_val = st.sidebar.slider("Filter by Income Range:", min_income, max_income, (min_income, max_income))
        
    # Spending filter
    spending_col = detected_cols.get("spending")
    spending_range_val = None
    if spending_col:
        min_spending, max_spending = int(df[spending_col].min()), int(df[spending_col].max())
        spending_range_val = st.sidebar.slider("Filter by Spending Score Range:", min_spending, max_spending, (min_spending, max_spending))

    # Apply filters
    filtered_df = filter_data(
        df,
        gender_col=gender_col, gender_val=gender_filter_val,
        age_col=age_col, age_range=age_range_val,
        income_col=income_col, income_range=income_range_val,
        spending_col=spending_col, spending_range=spending_range_val
    )
    
    st.sidebar.markdown("### 🧭 3. Go to Page")
    page = st.sidebar.radio(
        "Select Page View:",
        (
            "📊 Overview & Quick Stats",
            "📈 Exploratory Data Analysis",
            "🧠 K-Means Tuning",
            "🎯 Customer Clusters",
            "💼 Business Insights",
            "📥 Export & Insights Report"
        )
    )

# ----------------- MAIN PANEL -----------------
st.title("🎯 Customer Segmentation Analysis")
st.markdown("##### Leveraging unsupervised Machine Learning (K-Means Clustering) to segment customers and unlock business value.")

if st.session_state.raw_data is None:
    st.info("👋 Welcome! Please upload a dataset or use the sample Mall Customers dataset to get started.")
    st.stop()

# Short Info banner on currently filtered rows
if len(filtered_df) == 0:
    st.error("⚠️ The selected filters returned 0 customers! Please adjust filters in the sidebar.")
    st.stop()

# Helper to render metric cards in modern style
def render_kpis(data, clustering_run=False):
    col1, col2, col3, col4 = st.columns(4)
    
    # 1. Total Customers
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Customers</div>
            <div class="kpi-value">{len(data)}</div>
        </div>
        """, unsafe_allow_html=True)
        
    # 2. Average Age
    with col2:
        age_c = detected_cols.get("age")
        avg_age = data[age_c].mean() if age_c else 0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Average Age</div>
            <div class="kpi-value">{avg_age:.1f} yrs</div>
        </div>
        """, unsafe_allow_html=True)
        
    # 3. Average Income
    with col3:
        inc_c = detected_cols.get("income")
        avg_inc = data[inc_c].mean() if inc_c else 0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Average Income</div>
            <div class="kpi-value">${avg_inc:.1f}k</div>
        </div>
        """, unsafe_allow_html=True)
        
    # 4. Average Spending Score
    with col4:
        spd_c = detected_cols.get("spending")
        avg_spd = data[spd_c].mean() if spd_c else 0
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Avg Spending Score</div>
            <div class="kpi-value">{avg_spd:.1f} / 100</div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- PAGE 1: OVERVIEW -----------------
if page == "📊 Overview & Quick Stats":
    st.subheader("Overview & Quick Statistics")
    
    # Render KPI Cards
    render_kpis(filtered_df)
    
    st.markdown("### 📋 Dataset Sneak Peek")
    st.markdown("Showing the first and last 5 rows of the filtered dataset.")
    
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**First 5 Records:**")
        st.dataframe(filtered_df.head(5), use_container_width=True)
    with col_r:
        st.markdown("**Last 5 Records:**")
        st.dataframe(filtered_df.tail(5), use_container_width=True)
        
    st.markdown("---")
    
    st.markdown("### 🔍 Metadata & Descriptive Summary")
    
    # Retrieve dataset diagnostics
    info = get_data_info(filtered_df)
    
    col_stat1, col_stat2 = st.columns([1, 2])
    with col_stat1:
        st.markdown("**Dataset Shape:**")
        st.code(f"Rows: {info['shape'][0]}\nColumns: {info['shape'][1]}", language="markdown")
        
        st.markdown("**Data Types & Missing Values:**")
        dtypes_df = pd.DataFrame({
            'Data Type': info['dtypes'].astype(str),
            'Missing Values': info['missing_values']
        })
        st.table(dtypes_df)
        
    with col_stat2:
        st.markdown("**Descriptive Statistical Summary:**")
        st.dataframe(info['summary_stats'].fillna("-"), use_container_width=True)

# ----------------- PAGE 2: EDA -----------------
elif page == "📈 Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis (EDA)")
    st.markdown("Explore distribution curves, outliers, correlations, and demographics of the target audience.")
    
    numeric_cols = [c for c in filtered_df.columns if pd.api.types.is_numeric_dtype(filtered_df[c]) and "id" not in c.lower()]
    
    # Tab layout for visual cleanliness
    tab_dist, tab_outliers, tab_corr, tab_gender, tab_groups = st.tabs([
        "📊 Histograms & Distributions",
        "📦 Outlier Boxplots",
        "🔥 Correlations & Pairwise",
        "🚻 Gender Breakdown",
        "🏷️ Demographics Groups"
    ])
    
    with tab_dist:
        st.markdown("### Feature Distributions")
        selected_dist_col = st.selectbox("Select Feature to view Distribution:", numeric_cols)
        fig_hist = plot_histogram(filtered_df, selected_dist_col, f"Distribution of {selected_dist_col}")
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with tab_outliers:
        st.markdown("### Outlier Detection")
        st.markdown("Identify presence of extreme values in numerical columns. Box plots highlight the quartiles and outliers.")
        fig_box = plot_boxplot(filtered_df, numeric_cols)
        st.plotly_chart(fig_box, use_container_width=True)
        
    with tab_corr:
        st.markdown("### Correlation Heatmap & Pairplots")
        col_heat, col_pair_desc = st.columns([1.2, 1])
        
        with col_heat:
            st.markdown("**Correlation Matrix (Seaborn):**")
            fig_heat = plot_correlation_heatmap(filtered_df, numeric_cols)
            st.pyplot(fig_heat)
            plt.close(fig_heat)
            
        with col_pair_desc:
            st.markdown("**Correlation Insights:**")
            st.info("""
            - **Age vs. Spending Score:** Strongest negative correlation. Older customers tend to spend less at the mall.
            - **Annual Income vs. Spending Score:** Very weak correlation overall, indicating that income alone does not drive spending behavior. This is exactly why clustering is useful—we find subgroups with High-Income/High-Spending and High-Income/Low-Spending that are averaged out in overall correlation!
            - **Age vs. Annual Income:** Weak positive correlation, indicating income increases slightly with age but levels off.
            """)
            
        st.markdown("---")
        st.markdown("**Seaborn Pair Plot:**")
        gender_c = detected_cols.get("gender")
        fig_pair = plot_pairplot(filtered_df, numeric_cols, hue_column=gender_c)
        st.pyplot(fig_pair)
        plt.close(fig_pair)
        
    with tab_gender:
        st.markdown("### Gender Distribution")
        gender_c = detected_cols.get("gender")
        if gender_c:
            fig_gender = plot_gender_distribution(filtered_df, gender_c)
            st.plotly_chart(fig_gender, use_container_width=True)
        else:
            st.warning("No categorical gender column detected in this dataset.")
            
    with tab_groups:
        st.markdown("### Customer Demographic Groupings")
        col_g1, col_g2 = st.columns(2)
        
        age_c = detected_cols.get("age")
        inc_c = detected_cols.get("income")
        
        with col_g1:
            if age_c:
                fig_age_g = plot_age_groups(filtered_df, age_c)
                st.plotly_chart(fig_age_g, use_container_width=True)
            else:
                st.warning("No Age column found.")
                
        with col_g2:
            if inc_c:
                fig_inc_g = plot_income_groups(filtered_df, inc_c)
                st.plotly_chart(fig_inc_g, use_container_width=True)
            else:
                st.warning("No Income column found.")

# ----------------- PAGE 3: K-MEANS TUNING -----------------
elif page == "🧠 K-Means Tuning":
    st.subheader("K-Means Model Tuning")
    st.markdown("Determine the optimal number of clusters using mathematical criteria: Elbow Curve (WCSS) and Silhouette Score.")
    
    # Let users dynamically select features for clustering
    all_features = [c for c in df.columns if "id" not in c.lower()]
    default_feats = [c for c in [detected_cols.get("income"), detected_cols.get("spending")] if c is not None]
    if not default_feats:
        default_feats = [all_features[0], all_features[1]] if len(all_features) >= 2 else all_features
        
    st.markdown("### 🧬 1. Select Clustering Features")
    st.session_state.features = st.multiselect(
        "Choose columns to use for clustering (Categorical fields like Gender will be label-encoded):",
        all_features,
        default=default_feats
    )
    
    if len(st.session_state.features) < 1:
        st.error("Please select at least 1 feature for clustering.")
        st.stop()
        
    # Scale selected features
    scaled_feats_df, scaler, preprocessed_feats_df = preprocess_and_scale_data(filtered_df, st.session_state.features)
    
    # Calculate WCSS & Silhouette curves
    with st.spinner("Calculating optimal cluster metrics for K = 1 to 10..."):
        k_vals, wcss, sils, dbs = compute_kmeans_tuning_metrics(scaled_feats_df, max_k=10)
        st.session_state.k_values = k_vals
        st.session_state.wcss_list = wcss
        st.session_state.silhouette_list = sils
        st.session_state.db_list = dbs
        st.session_state.optimal_k = suggest_optimal_k(k_vals, sils)
        st.session_state.k_tuning_calculated = True
        
    st.success("Tuning metrics computed successfully!")
    
    # Plots columns
    col_elbow, col_sil = st.columns(2)
    
    with col_elbow:
        fig_elbow = plot_elbow_curve(st.session_state.k_values, st.session_state.wcss_list, selected_k=st.session_state.chosen_k)
        st.plotly_chart(fig_elbow, use_container_width=True)
        st.markdown("""
        **Elbow Curve Interpretation:**
        Look for the 'elbow' point where the curve starts to bend and level off. The rate of WCSS reduction decreases sharply after this point.
        """)
        
    with col_sil:
        fig_sil = plot_silhouette_scores(st.session_state.k_values, st.session_state.silhouette_list, selected_k=st.session_state.chosen_k)
        st.plotly_chart(fig_sil, use_container_width=True)
        st.markdown("""
        **Silhouette Score Interpretation:**
        Measures how similar an object is to its own cluster compared to other clusters. Values range from -1 to +1. High values indicate well-separated clusters. The peak represents the mathematically optimal K.
        """)
        
    st.markdown("---")
    
    # Choosing K section
    st.markdown("### 🎯 2. Select Number of Clusters (K)")
    
    k_selection_method = st.radio(
        "Cluster Selection Mode:",
        ("Automatically select mathematically optimal K (based on Silhouette Score)", "Manually choose K")
    )
    
    if k_selection_method == "Automatically select mathematically optimal K (based on Silhouette Score)":
        st.session_state.chosen_k = int(st.session_state.optimal_k)
        st.info(f"Recommended **K = {st.session_state.chosen_k}** (Highest Silhouette Score: **{st.session_state.silhouette_list[st.session_state.chosen_k - 1]:.3f}**)")
    else:
        st.session_state.chosen_k = st.slider("Select K manually:", 2, 10, int(st.session_state.chosen_k))
        
    # Button to execute Clustering
    if st.button("🚀 Run K-Means Clustering Model", type="primary"):
        # Run K-Means
        clustered_data, centroids, metrics, labels = train_kmeans(
            scaled_feats_df, filtered_df, st.session_state.features, scaler, st.session_state.chosen_k
        )
        
        # Save in session state
        st.session_state.clustered_data = clustered_data
        st.session_state.centroids = centroids
        st.session_state.metrics = metrics
        st.session_state.segment_profiles = generate_segment_profiles(
            clustered_data, centroids, st.session_state.features, filtered_df, detected_cols
        )
        
        st.balloons()
        st.success(f"Successfully clustered customers into {st.session_state.chosen_k} groups! Go to the 'Customer Clusters' and 'Business Insights' pages to see the results.")

# ----------------- PAGE 4: CLUSTERS VISUALIZATION -----------------
elif page == "🎯 Customer Clusters":
    st.subheader("Customer Clusters Visualizations")
    
    if st.session_state.clustered_data is None:
        st.warning("⚠️ Please run the K-Means Clustering Model on the **🧠 K-Means Tuning** page first.")
        st.stop()
        
    clustered_df = st.session_state.clustered_data
    centroids_df = st.session_state.centroids
    metrics = st.session_state.metrics
    profiles = st.session_state.segment_profiles
    
    # Display Metrics KPIs
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric(label="Selected Clusters (K)", value=st.session_state.chosen_k)
    with m_col2:
        st.metric(label="WCSS (Inertia)", value=f"{metrics['wcss']:.1f}")
    with m_col3:
        st.metric(label="Silhouette Score", value=f"{metrics['silhouette']:.3f}")
    with m_col4:
        st.metric(label="Davies-Bouldin Index", value=f"{metrics['davies_bouldin']:.3f}")
        
    st.markdown("---")
    
    # Select axes for 2D Scatter plot
    st.markdown("### 📊 Interactive 2D Scatter Plot")
    col_x, col_y = st.columns(2)
    with col_x:
        x_axis_col = st.selectbox("Select X Axis Feature:", st.session_state.features, 
                                  index=st.session_state.features.index(detected_cols.get("income")) if detected_cols.get("income") in st.session_state.features else 0)
    with col_y:
        y_axis_col = st.selectbox("Select Y Axis Feature:", st.session_state.features, 
                                  index=st.session_state.features.index(detected_cols.get("spending")) if detected_cols.get("spending") in st.session_state.features else min(1, len(st.session_state.features)-1))
                                  
    fig_2d = plot_2d_clusters(clustered_df, centroids_df, x_axis_col, y_axis_col, profiles, detected_cols)
    st.plotly_chart(fig_2d, use_container_width=True)
    st.markdown("*Note: Large black star-diamonds represent the calculated cluster centroids. Hover over any point to view customer ID, age, gender, income, and spending score.*")
    
    st.markdown("---")
    
    # 3D scatter plot
    st.markdown("### 🪐 Interactive 3D Scatter Plot")
    st.markdown("If you have Age, Income, and Spending score clustered, this plot visualizes all three dimensions simultaneously.")
    
    col_3dx, col_3dy, col_3dz = st.columns(3)
    with col_3dx:
        d3_x = st.selectbox("3D X Axis:", st.session_state.features, key="3dx",
                            index=st.session_state.features.index(detected_cols.get("age")) if detected_cols.get("age") in st.session_state.features else 0)
    with col_3dy:
        d3_y = st.selectbox("3D Y Axis:", st.session_state.features, key="3dy",
                            index=st.session_state.features.index(detected_cols.get("income")) if detected_cols.get("income") in st.session_state.features else 0)
    with col_3dz:
        d3_z = st.selectbox("3D Z Axis:", st.session_state.features, key="3dz",
                            index=st.session_state.features.index(detected_cols.get("spending")) if detected_cols.get("spending") in st.session_state.features else 0)
                            
    fig_3d = plot_3d_clusters(clustered_df, centroids_df, d3_x, d3_y, d3_z, profiles, detected_cols)
    st.plotly_chart(fig_3d, use_container_width=True)

# ----------------- PAGE 5: BUSINESS INSIGHTS -----------------
elif page == "💼 Business Insights":
    st.subheader("Business Insights & Marketing Recommendations")
    
    if st.session_state.clustered_data is None:
        st.warning("⚠️ Please run the K-Means Clustering Model on the **🧠 K-Means Tuning** page first.")
        st.stop()
        
    profiles = st.session_state.segment_profiles
    centroids_df = st.session_state.centroids
    
    st.markdown("### 👥 Segment Profiles Summary")
    
    # Build summary dataframe of centroids and sizes
    summary_data = []
    for c_id, profile in profiles.items():
        row_dict = {
            'Cluster': c_id,
            'Segment Name': profile['name'],
            'Count': profile['count'],
            'Percentage (%)': f"{profile['percentage']:.1f}%"
        }
        # Add centroids values
        for feat, val in profile['centroid'].items():
            if feat != 'Cluster':
                row_dict[f"Avg {feat}"] = f"{val:.1f}"
        summary_data.append(row_dict)
        
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 💡 Deep-Dive Segment Analysis & Strategies")
    
    # Detailed card/box for each segment
    for c_id, profile in profiles.items():
        c_name = profile['name']
        c_count = profile['count']
        c_pct = profile['percentage']
        c_desc = profile['description']
        c_recs = profile['recommendations']
        
        # Create an expander card for clean styling
        with st.expander(f"📌 {c_name} (Size: {c_count} customers — {c_pct:.1f}%)", expanded=True):
            col_info, col_strategy = st.columns([1.2, 1.5])
            
            with col_info:
                st.markdown(f"**Segment Description:**")
                st.write(c_desc)
                
                # Show centroid metrics
                st.markdown("**Segment Centroid averages:**")
                centroid_text = ""
                for k, v in profile['centroid'].items():
                    if k != 'Cluster':
                        centroid_text += f"- **{k}**: {v:.1f}\n"
                st.markdown(centroid_text)
                
            with col_strategy:
                st.markdown("<div class='rec-box'><strong>🎯 Actionable Marketing Recommendations:</strong>", unsafe_allow_html=True)
                for rec in c_recs:
                    st.markdown(f"- {rec}")
                st.markdown("</div>", unsafe_allow_html=True)

# ----------------- PAGE 6: EXPORT & REPORT -----------------
elif page == "📥 Export & Insights Report":
    st.subheader("Export Dataset & Generate Marketing Report")
    
    if st.session_state.clustered_data is None:
        st.warning("⚠️ Please run the K-Means Clustering Model on the **🧠 K-Means Tuning** page first.")
        st.stop()
        
    clustered_df = st.session_state.clustered_data
    profiles = st.session_state.segment_profiles
    metrics = st.session_state.metrics
    
    st.markdown("### 💾 1. Download Clustered Dataset")
    st.markdown("The exported dataset includes all original columns plus a new `Cluster` label indicating the assigned segment.")
    
    # Show preview
    st.dataframe(clustered_df.head(10), use_container_width=True)
    
    # Download as CSV button
    csv_buffer = io.StringIO()
    clustered_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode('utf-8')
    
    # Download as Excel button
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        clustered_df.to_excel(writer, index=False, sheet_name='Clustered Customers')
    excel_bytes = excel_buffer.getvalue()
    
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        st.download_button(
            label="📥 Download Clustered Data as CSV",
            data=csv_bytes,
            file_name="clustered_mall_customers.csv",
            mime="text/csv",
            use_container_width=True
        )
    with btn_col2:
        st.download_button(
            label="📥 Download Clustered Data as Excel",
            data=excel_bytes,
            file_name="clustered_mall_customers.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
        
    st.markdown("---")
    
    st.markdown("### 📄 2. Executive Insights & Marketing Report")
    
    # Build report text
    report_text = f"""# EXECUTIVE REPORT: CUSTOMER SEGMENTATION ANALYSIS
**Methodology**: K-Means Clustering on customer demographics
**Dataset Size**: {len(clustered_df)} customers
**Number of Segments (K)**: {st.session_state.chosen_k}

## 📊 Machine Learning Model Quality Metrics
- **WCSS (Within-Cluster Sum of Squares)**: {metrics['wcss']:.2f}
- **Silhouette Score**: {metrics['silhouette']:.4f} (Indicates the cohesion and separation of segments)
- **Davies-Bouldin Index**: {metrics['davies_bouldin']:.4f} (Lower values indicate better separation)

## 👥 Customer Profiles & Strategic Recommendations
"""
    for c_id, profile in profiles.items():
        report_text += f"""
### Segment {c_id}: {profile['name']}
- **Volume**: {profile['count']} customers ({profile['percentage']:.1f}%)
- **Averages (Centroid)**:
"""
        for k, v in profile['centroid'].items():
            if k != 'Cluster':
                report_text += f"  - {k}: {v:.2f}\n"
        report_text += f"\n- **Description**: {profile['description']}\n"
        report_text += "- **Target Marketing Strategies**:\n"
        for rec in profile['recommendations']:
            report_text += f"  - {rec}\n"
            
    report_text += """
## 💡 General Conclusions & Insights
1. **Targeting VIPs**: VIP customers represent the highest profit potential. Focus on relationship-building, loyalty benefits, and exclusive offers rather than deep price discounts.
2. **Engaging the Cautious**: The high-income/low-spending segment represents an untapped market. Focus marketing on utility, prestige, and quality testimonials to convert their savings into purchases.
3. **Optimizing Impulse Buyers**: Low-income/high-spending shoppers respond well to visual campaigns, flash sales, trends, and payment flexibility (e.g. installment plans).
4. **Acquisition vs. Retention**: Leverage the frugal and average customer segments with budget-conscious promotions and standard campaigns to maintain consistent volume.
"""

    # Show report in container
    st.markdown("You can copy the generated report below, or click the download button to export the report as a Markdown file.")
    st.text_area("Final Insights Report Preview:", value=report_text, height=400)
    
    st.download_button(
        label="📥 Download Marketing Report (Markdown)",
        data=report_text.encode('utf-8'),
        file_name="customer_segmentation_executive_report.md",
        mime="text/markdown",
        use_container_width=True
    )
