import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

def compute_kmeans_tuning_metrics(scaled_df, max_k=10):
    """
    Computes WCSS, Silhouette scores, and Davies-Bouldin Index for K from 1 to max_k.
    Returns:
        k_values: list of int
        wcss_list: list of float
        silhouette_list: list of float (NaN for K=1)
        db_list: list of float (NaN for K=1)
    """
    k_values = list(range(1, max_k + 1))
    wcss_list = []
    silhouette_list = [np.nan] # No silhouette score for K=1
    db_list = [np.nan] # No DB index for K=1
    
    # K-means clustering is stable with seed
    random_state = 42
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(scaled_df)
        wcss_list.append(kmeans.inertia_)
        
        if k > 1:
            labels = kmeans.labels_
            # If all samples belong to one cluster or they are singletons, silhouette score might fail
            if len(set(labels)) > 1:
                sil = silhouette_score(scaled_df, labels)
                db = davies_bouldin_score(scaled_df, labels)
                silhouette_list.append(sil)
                db_list.append(db)
            else:
                silhouette_list.append(np.nan)
                db_list.append(np.nan)
                
    return k_values, wcss_list, silhouette_list, db_list

def suggest_optimal_k(k_values, silhouette_list):
    """
    Suggests the optimal K based on the maximum Silhouette score.
    """
    # Exclude K=1 which has NaN
    valid_k = []
    valid_sil = []
    for k, sil in zip(k_values, silhouette_list):
        if not np.isnan(sil):
            valid_k.append(k)
            valid_sil.append(sil)
            
    if not valid_sil:
        return 3 # Default fallback
        
    optimal_idx = np.argmax(valid_sil)
    return valid_k[optimal_idx]

def train_kmeans(scaled_df, raw_df, selected_features, scaler, n_clusters):
    """
    Trains K-Means model, assigns cluster labels to raw dataframe, 
    calculates centroids, and computes metrics.
    Returns:
        clustered_raw_df: pd.DataFrame (raw df with a 'Cluster' column)
        centroids_raw: pd.DataFrame (centroids in original unscaled space)
        metrics: dict
        labels: np.ndarray
    """
    random_state = 42
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(scaled_df)
    
    # Add cluster label to copy of raw df
    clustered_raw_df = raw_df.copy()
    clustered_raw_df['Cluster'] = labels
    
    # Get centroids in scaled space
    centroids_scaled = kmeans.cluster_centers_
    
    # Invert centroids to original feature space
    centroids_original_array = scaler.inverse_transform(centroids_scaled)
    centroids_raw = pd.DataFrame(centroids_original_array, columns=selected_features)
    centroids_raw.index.name = 'Cluster'
    centroids_raw = centroids_raw.reset_index()
    
    # Calculate metrics
    wcss = kmeans.inertia_
    sil = silhouette_score(scaled_df, labels) if n_clusters > 1 else np.nan
    db = davies_bouldin_score(scaled_df, labels) if n_clusters > 1 else np.nan
    
    metrics = {
        "wcss": wcss,
        "silhouette": sil,
        "davies_bouldin": db,
        "inertia": wcss
    }
    
    return clustered_raw_df, centroids_raw, metrics, labels

def generate_segment_profiles(clustered_df, centroids_df, selected_features, raw_df, detected_cols):
    """
    Generates names, descriptions, and business recommendations for each cluster.
    """
    profiles = {}
    
    # Find dataset-wide statistics as reference benchmarks
    overall_means = {col: raw_df[col].mean() for col in selected_features if pd.api.types.is_numeric_dtype(raw_df[col])}
    
    # Determine the column names for Age, Income, Spending in the dataset
    age_col = detected_cols.get("age")
    income_col = detected_cols.get("income")
    spending_col = detected_cols.get("spending")
    
    # Let's verify if these detected columns are in selected_features or at least in raw_df
    # In K-Means, we might only be clustering a subset. We will base profiles on the centroids' values.
    for idx, row in centroids_df.iterrows():
        cluster_id = int(row['Cluster'])
        
        # Analyze centroids to classify the segment
        desc_parts = []
        name = f"Cluster {cluster_id}"
        
        # Check standard features if they exist in the centroids
        has_income = income_col in centroids_df.columns
        has_spending = spending_col in centroids_df.columns
        has_age = age_col in centroids_df.columns
        
        # Segment Classification Logic (for name generation)
        if has_income and has_spending:
            inc_val = row[income_col]
            spd_val = row[spending_col]
            inc_mean = overall_means[income_col]
            spd_mean = overall_means[spending_col]
            
            # Simple thresholding: 10% tolerance for "Average"
            is_inc_high = inc_val > inc_mean * 1.05
            is_inc_low = inc_val < inc_mean * 0.95
            is_spd_high = spd_val > spd_mean * 1.05
            is_spd_low = spd_val < spd_mean * 0.95
            
            if is_inc_high and is_spd_high:
                name = "High Income – High Spending (VIP)"
                desc = "Customers with substantial income who shop frequently and spend heavily. They are highly valuable and unresponsive to minor discounts but love exclusivity."
                recs = [
                    "Introduce premium loyalty programs, early access to new collections, and VIP perks.",
                    "Offer personalized high-end services or personal shoppers.",
                    "Focus on quality, brand reputation, and luxury appeal rather than discount promotions."
                ]
            elif is_inc_high and is_spd_low:
                name = "High Income – Low Spending (Careful)"
                desc = "Affluent customers who are conservative in their spending habits at the mall. They look for value, utility, and reliable products."
                recs = [
                    "Target with value-driven marketing campaigns showing the long-term utility of products.",
                    "Send personalized emails featuring high-quality items with reviews and testimonials.",
                    "Provide loyalty rewards that accumulate value over time to encourage repeat purchases."
                ]
            elif is_inc_low and is_spd_high:
                name = "Low Income – High Spending (Impulsive)"
                desc = "Customers with lower income levels who show high spending behavior. They are highly active, responsive to trends, and likely younger shoppers."
                recs = [
                    "Promote trendy, fast-fashion, and impulse-buy products via social media campaigns.",
                    "Leverage limited-time flash sales, buy-now-pay-later (BNPL) schemes, and bundle deals.",
                    "Utilize influencer marketing and capitalize on pop culture/seasonal trends."
                ]
            elif is_inc_low and is_spd_low:
                name = "Low Income – Low Spending (Frugal)"
                desc = "Price-sensitive customers with limited budgets who spend sparingly. They make highly calculated purchases and prioritize budget constraints."
                recs = [
                    "Offer deep discounts, clearance sales, and basic/essential utility products.",
                    "Focus marketing on cost savings, price-matching guarantees, and budget-friendly choices.",
                    "Use referral codes and free shipping incentives to increase cart size."
                ]
            else:
                # Moderate/Average on both
                # Let's refine based on age if age is available
                if has_age:
                    age_val = row[age_col]
                    age_mean = overall_means[age_col]
                    if age_val < age_mean * 0.9:
                        name = "Younger – Average Spending"
                        desc = "Younger generation customers with moderate income and average spending. They value modern style and digital convenience."
                    else:
                        name = "Older – Average Spending"
                        desc = "Older demographic with moderate income and spending. They value customer service, comfort, and traditional reliability."
                else:
                    name = "Average Customers (Moderate)"
                desc = "Standard customers with mid-range incomes and average spending patterns. They form the stable core customer base."
                recs = [
                    "Engage with standard newsletters, seasonal sales, and general loyalty rewards.",
                    "Offer multi-buy discounts (e.g., 'Buy 2 Get 1 Free') to stimulate higher spending.",
                    "Ensure excellent customer support to keep them loyal and prevent churn."
                ]
        else:
            # Fallback when standard columns are not present in clustering
            # We look at whatever features are clustered and compare to mean
            high_features = []
            low_features = []
            for col in selected_features:
                if col in overall_means:
                    if row[col] > overall_means[col]:
                        high_features.append(col)
                    else:
                        low_features.append(col)
            
            name = f"Segment {cluster_id}: "
            if high_features:
                name += f"High {', '.join(high_features)}"
            if low_features:
                if high_features:
                    name += " & "
                name += f"Low {', '.join(low_features)}"
                
            desc = f"Customers characterized by higher than average {', '.join(high_features) if high_features else 'none'} and lower than average {', '.join(low_features) if low_features else 'none'}."
            recs = [
                f"Design marketing strategies that highlight benefits related to {', '.join(high_features) if high_features else 'their specific profile'}.",
                "Monitor feedback and purchase patterns of this segment to refine recommendations.",
                "Create customized newsletters addressing this segment's specific characteristics."
            ]
            
        # Add basic count and percentage in cluster
        cnt = int((clustered_df['Cluster'] == cluster_id).sum())
        pct = (cnt / len(clustered_df)) * 100
        
        profiles[cluster_id] = {
            "name": name,
            "count": cnt,
            "percentage": pct,
            "description": desc,
            "recommendations": recs,
            "centroid": row.to_dict()
        }
        
    return profiles
