# Customer Segmentation Using K-Means Clustering

An end-to-end machine learning project that segments customers into meaningful groups using K-Means clustering. The project includes Exploratory Data Analysis (EDA), Elbow Method, Silhouette Analysis, interactive visualizations, and business insights through a Streamlit dashboard.

---

## Overview

Businesses often have customers with different purchasing behaviors. Identifying these customer groups helps organizations design targeted marketing strategies, improve customer retention, and optimize product offerings.

This project analyzes customer data and groups customers based on characteristics such as Annual Income and Spending Score using K-Means clustering.

---

## Features

* Upload and analyze customer datasets
* Perform Exploratory Data Analysis (EDA)
* Handle missing values and data preprocessing
* Apply feature scaling using StandardScaler
* Determine the optimal number of clusters using:

  * Elbow Method
  * Silhouette Score
* Perform customer segmentation using K-Means clustering
* Generate interactive 2D and 3D cluster visualizations
* Display cluster centroids and customer profiles
* Automatically generate business insights and recommendations
* Export clustered data and reports in CSV and Excel formats
* Interactive Streamlit dashboard

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Plotly
* Streamlit
* OpenPyXL

---

## Project Workflow

Customer Dataset
↓
Data Cleaning and Preprocessing
↓
Feature Selection and Scaling
↓
Elbow Method and Silhouette Analysis
↓
K-Means Clustering
↓
Cluster Visualization
↓
Customer Profiling
↓
Business Recommendations
↓
Export Reports

---

## Dataset

The project uses the Mall Customers Dataset.

Example columns:

* CustomerID
* Gender
* Age
* Annual Income (k$)
* Spending Score (1-100)

---

## Customer Segments

The model generally identifies segments such as:

* High Income – High Spending (VIP Customers)
* High Income – Low Spending (Careful Customers)
* Low Income – High Spending (Potential Customers)
* Low Income – Low Spending (Budget Customers)
* Average Customers

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Project Structure

```text
customer-segmentation-kmeans/
│
├── app.py
├── requirements.txt
├── README.md
├── data/
├── reports/
├── assets/
├── screenshots/
├── src/
│   ├── data_handler.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── visualization.py
│   ├── insights.py
│   └── utils.py
├── saved_models/
└── notebooks/
```

---

## Results

* Successfully segmented customers into meaningful groups using K-Means clustering.
* Generated interactive visualizations for cluster exploration.
* Produced business recommendations based on customer behavior.
* Built a responsive dashboard for data analysis and decision-making.

---

## Future Improvements

* Support real-time customer data integration
* Add DBSCAN and Hierarchical Clustering algorithms
* Integrate customer lifetime value prediction
* Deploy the application on Streamlit Cloud or Docker
* Add recommendation systems based on customer segments

---

## Screenshots

Add screenshots of:

* Dashboard Home Page
* Elbow Method Graph
* Cluster Visualization
* Customer Segment Analysis
* Business Insights Dashboard

---

## License

This project is licensed under the MIT License.

---

## Author

**Akhil Parmar**
Computer Engineering Student | Data Science and Machine Learning Enthusiast

Feel free to connect, contribute, and provide feedback on the project.
