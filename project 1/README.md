# Customer Segmentation Analysis Dashboard 🎯

A professional and interactive Python dashboard that performs Customer Segmentation on mall retail data using **K-Means Clustering**. 

Built with **Streamlit**, **Scikit-Learn**, **Plotly**, **Seaborn**, and **Pandas**, this application provides a complete pipeline from Exploratory Data Analysis (EDA) and model tuning to segment visualization and targeted business recommendations.

---

## 🚀 Key Features

* **Interactive EDA Tab**: Explore histograms, density estimations, box plots for outlier detection, Seaborn correlation heatmaps, pairwise relation plots, gender proportions, and customer count breakdowns by age and income categories.
* **K-Means Model Tuning**: Run elbow curve analysis (WCSS) and average silhouette score profiling for values of $K$ from 1 to 10. Choose clusters either automatically (optimum Silhouette score) or manually.
* **Dynamic Clustering & Feature Selection**: Select any combination of variables (including categorical Gender) for custom clustering with Standard Scaler preprocessing.
* **Rich 2D & 3D Interactive Scatter Plots**: Color-coded clusters with dynamic hover tooltips showing customer details and marked cluster centroids.
* **Business Intelligence & Recommendations**: Segment naming (VIPs, Careful, Impulsive, Frugal, Average) with detailed behavioral profiles and actionable marketing campaigns.
* **Robust Exports**: Export clustered datasets to `.csv` and `.xlsx` sheets, and download the executive report in Markdown format.

---

## 📁 Project Directory Structure

```
├── README.md               # Setup and project information
├── Mall_Customers.csv      # Standard Customer dataset
├── requirements.txt        # Package requirements
├── app.py                  # Main Streamlit application
└── src/                    # Custom modules
    ├── __init__.py
    ├── data_handler.py     # Preprocessing, standardizing, filtering, column detection
    ├── models.py           # K-Means logic, evaluation metrics, dynamic naming
    └── visualizations.py   # Plotly, Seaborn, Matplotlib plotting code
```

---

## 🛠️ Setup and Installation

### 1. Prerequisites
Ensure you have **Python 3.8+** installed. You can check your version using:
```bash
python3 --version
```

### 2. Create a Virtual Environment (Recommended)
Navigate to the project directory and create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
Launch the web interface locally:
```bash
streamlit run app.py
```

The web application should automatically open in your default browser at `http://localhost:8501`.

---

## 🧪 Clustering Methodology & KPI Descriptions

### Evaluation Metrics
* **Inertia (WCSS)**: Measures how internally cohesive clusters are. Lower values indicate tighter clusters.
* **Silhouette Score**: Assesses the separation distance between clusters (ranges from -1 to 1). Values close to 1 indicate high clustering quality.
* **Davies-Bouldin Index**: Ratio of within-cluster distances to between-cluster distances. Lower values indicate better clustering structures.

### Segment Mapping Profiles
For default parameters of **Annual Income** & **Spending Score**, customers are grouped into:
1. **High Income – High Spending (VIPs)**: High spending score and high income. *Target: Premium rewards, luxury offerings, direct VIP support.*
2. **High Income – Low Spending (Careful)**: High income but cautious spending. *Target: Value proposition, reliable utility, long-term memberships.*
3. **Low Income – High Spending (Impulsive)**: Low income but high spending. *Target: Fast-fashion, flash sales, installment schemes, social media influencers.*
4. **Low Income – Low Spending (Frugal)**: Low income and low spending. *Target: Bargain bins, bulk discounts, referral credits.*
5. **Average Customers (Moderate)**: Average income and spending. *Target: General newsletters, standard buy-one-get-one deals.*
