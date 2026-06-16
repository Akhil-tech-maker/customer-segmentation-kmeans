import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Premium Color Palette for Plotly Charts
COLOR_PALETTE = ['#4361EE', '#3F37C9', '#F72585', '#4CC9F0', '#7209B7', '#B5179E', '#06D6A0', '#FFD166']
PLOTLY_TEMPLATE = 'plotly_white'

# Setup styling for matplotlib
plt.rcParams['figure.facecolor'] = 'none'
plt.rcParams['axes.facecolor'] = 'none'
plt.rcParams['text.color'] = '#1E1E24'
plt.rcParams['axes.labelcolor'] = '#1E1E24'
plt.rcParams['xtick.color'] = '#1E1E24'
plt.rcParams['ytick.color'] = '#1E1E24'

def plot_histogram(df, column, title):
    """
    Generates an interactive Plotly histogram with density curve.
    """
    fig = px.histogram(
        df, x=column, marginal="box", 
        title=f"Distribution of {column}",
        color_discrete_sequence=[COLOR_PALETTE[0]],
        template=PLOTLY_TEMPLATE,
        labels={column: column}
    )
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter"),
        bargap=0.05
    )
    return fig

def plot_boxplot(df, columns, title="Box Plots for Outlier Detection"):
    """
    Generates a box plot using Plotly for numeric columns to detect outliers.
    """
    # Melt dataframe to long-form for plotting multiple boxes
    melted_df = df[columns].melt(var_name="Feature", value_name="Value")
    fig = px.box(
        melted_df, x="Feature", y="Value", color="Feature",
        title=title,
        color_discrete_sequence=COLOR_PALETTE,
        template=PLOTLY_TEMPLATE
    )
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter"),
        showlegend=False
    )
    return fig

def plot_correlation_heatmap(df, numeric_columns):
    """
    Generates a static Seaborn correlation heatmap.
    """
    corr_matrix = df[numeric_columns].corr()
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax,
        annot_kws={"size": 10, "weight": "bold"}
    )
    ax.set_title("Correlation Heatmap", fontsize=14, pad=12, weight="bold")
    plt.tight_layout()
    return fig

def plot_pairplot(df, numeric_columns, hue_column=None):
    """
    Generates a Seaborn pairplot.
    """
    sns.set_theme(style="whitegrid")
    if hue_column and hue_column in df.columns:
        fig = sns.pairplot(
            df[numeric_columns + [hue_column]], 
            hue=hue_column, 
            palette="husl",
            diag_kind="kde",
            plot_kws={'alpha': 0.7, 's': 40}
        )
    else:
        fig = sns.pairplot(
            df[numeric_columns], 
            diag_kind="kde",
            plot_kws={'alpha': 0.7, 's': 40, 'color': COLOR_PALETTE[0]}
        )
    fig.fig.suptitle("Pairwise Relationships", y=1.02, fontsize=16, weight="bold")
    return fig.fig

def plot_gender_distribution(df, gender_column):
    """
    Generates a pie chart of Gender distribution.
    """
    gender_counts = df[gender_column].value_counts().reset_index()
    gender_counts.columns = [gender_column, 'Count']
    
    fig = px.pie(
        gender_counts, names=gender_column, values='Count',
        title="Gender Distribution",
        color_discrete_sequence=['#F72585', '#4361EE'], # pink and blue
        template=PLOTLY_TEMPLATE,
        hole=0.4
    )
    fig.update_traces(textinfo='percent+label', pull=[0.05, 0])
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
    )
    return fig

def plot_age_groups(df, age_column):
    """
    Categorizes ages into groups and plots their distribution.
    """
    # Create bins for age
    bins = [0, 19, 29, 39, 49, 59, 100]
    labels = ['<20', '20-29', '30-39', '40-49', '50-59', '60+']
    df_temp = df.copy()
    df_temp['Age Group'] = pd.cut(df_temp[age_column], bins=bins, labels=labels)
    
    age_group_counts = df_temp['Age Group'].value_counts().reindex(labels).reset_index()
    age_group_counts.columns = ['Age Group', 'Customer Count']
    
    fig = px.bar(
        age_group_counts, x='Age Group', y='Customer Count',
        title="Customers by Age Group",
        color='Age Group',
        color_discrete_sequence=COLOR_PALETTE,
        template=PLOTLY_TEMPLATE,
        text_auto=True
    )
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        xaxis_title="Age Group",
        yaxis_title="Number of Customers",
        showlegend=False
    )
    return fig

def plot_income_groups(df, income_column):
    """
    Categorizes income into groups and plots their distribution.
    """
    # Create bins for annual income (k$)
    # Min is around 15, max is around 137 in standard Mall Customers
    bins = [0, 30, 60, 90, 120, 200]
    labels = ['Low (<$30k)', 'Lower-Middle ($30k-$60k)', 'Middle ($60k-$90k)', 'Upper-Middle ($90k-$120k)', 'High (>$120k)']
    df_temp = df.copy()
    df_temp['Income Group'] = pd.cut(df_temp[income_column], bins=bins, labels=labels)
    
    income_group_counts = df_temp['Income Group'].value_counts().reindex(labels).reset_index()
    income_group_counts.columns = ['Income Group', 'Customer Count']
    
    fig = px.bar(
        income_group_counts, x='Income Group', y='Customer Count',
        title="Customers by Income Group",
        color='Income Group',
        color_discrete_sequence=COLOR_PALETTE[::-1],
        template=PLOTLY_TEMPLATE,
        text_auto=True
    )
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        xaxis_title="Income Group",
        yaxis_title="Number of Customers",
        showlegend=False
    )
    return fig

def plot_elbow_curve(k_values, wcss_list, selected_k=None):
    """
    Plots the Elbow Curve.
    """
    fig = go.Figure()
    
    # Line for WCSS
    fig.add_trace(go.Scatter(
        x=k_values, y=wcss_list,
        mode='lines+markers',
        marker=dict(size=8, color=COLOR_PALETTE[0], line=dict(width=1, color='white')),
        line=dict(width=3, color=COLOR_PALETTE[0]),
        name='WCSS'
    ))
    
    # Highlight selected K if provided
    if selected_k:
        fig.add_trace(go.Scatter(
            x=[selected_k], y=[wcss_list[selected_k - 1]],
            mode='markers',
            marker=dict(size=14, color='#F72585', symbol='star', line=dict(width=1, color='white')),
            name=f'Selected K ({selected_k})'
        ))
        
    fig.update_layout(
        title="Elbow Curve (WCSS vs. Number of Clusters)",
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        xaxis=dict(title="Number of Clusters (K)", tickmode='linear', tick0=1, dtick=1),
        yaxis=dict(title="Within-Cluster Sum of Squares (WCSS)"),
        template=PLOTLY_TEMPLATE,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_silhouette_scores(k_values, silhouette_list, selected_k=None):
    """
    Plots Silhouette Scores.
    """
    # Exclude K=1 from plotting as it has NaN
    plot_k = k_values[1:]
    plot_sil = silhouette_list[1:]
    
    fig = go.Figure()
    
    # Line for Silhouette Score
    fig.add_trace(go.Scatter(
        x=plot_k, y=plot_sil,
        mode='lines+markers',
        marker=dict(size=8, color=COLOR_PALETTE[2], line=dict(width=1, color='white')),
        line=dict(width=3, color=COLOR_PALETTE[2]),
        name='Silhouette Score'
    ))
    
    # Highlight selected K if provided and K > 1
    if selected_k and selected_k > 1:
        fig.add_trace(go.Scatter(
            x=[selected_k], y=[silhouette_list[selected_k - 1]],
            mode='markers',
            marker=dict(size=14, color=COLOR_PALETTE[0], symbol='star', line=dict(width=1, color='white')),
            name=f'Selected K ({selected_k})'
        ))
        
    fig.update_layout(
        title="Silhouette Score vs. Number of Clusters",
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        xaxis=dict(title="Number of Clusters (K)", tickmode='linear', tick0=2, dtick=1),
        yaxis=dict(title="Average Silhouette Score (Higher is Better)"),
        template=PLOTLY_TEMPLATE,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_2d_clusters(clustered_df, centroids_df, x_col, y_col, segment_profiles, detected_cols):
    """
    Generates a 2D interactive scatter plot of clusters with centroids and tooltips.
    """
    df_plot = clustered_df.copy()
    
    # Add Segment Name mapping
    df_plot['Segment Name'] = df_plot['Cluster'].map(lambda x: segment_profiles[x]['name'] if x in segment_profiles else f"Cluster {x}")
    df_plot['Cluster Label'] = df_plot['Cluster'].map(str)
    
    # Plotly Scatter Plot
    fig = px.scatter(
        df_plot, x=x_col, y=y_col, color='Segment Name',
        hover_data={
            detected_cols.get("id", "CustomerID"): True,
            detected_cols.get("gender", "Gender"): True,
            detected_cols.get("age", "Age"): True,
            detected_cols.get("income", "Annual Income (k$)"): True,
            detected_cols.get("spending", "Spending Score (1-100)"): True,
            'Segment Name': True,
            'Cluster Label': False
        },
        title=f"Customer Segments: {x_col} vs. {y_col}",
        color_discrete_sequence=COLOR_PALETTE,
        template=PLOTLY_TEMPLATE
    )
    
    # Add Centroids as larger stars
    # Filter centroids to only contain x_col and y_col
    for idx, row in centroids_df.iterrows():
        cluster_id = int(row['Cluster'])
        seg_name = segment_profiles[cluster_id]['name'] if cluster_id in segment_profiles else f"Cluster {cluster_id}"
        
        fig.add_trace(go.Scatter(
            x=[row[x_col]], y=[row[y_col]],
            mode='markers',
            marker=dict(
                size=18, color='black', symbol='star-diamond',
                line=dict(width=2, color='white')
            ),
            hoverinfo='text',
            hovertext=f"<b>Centroid: {seg_name}</b><br>{x_col}: {row[x_col]:.2f}<br>{y_col}: {row[y_col]:.2f}",
            name=f"Centroid: {seg_name[:20]}...",
            showlegend=False
        ))
        
    fig.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.5, color='white')))
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter"),
        legend=dict(title="Segment Profiles", orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5)
    )
    return fig

def plot_3d_clusters(clustered_df, centroids_df, x_col, y_col, z_col, segment_profiles, detected_cols):
    """
    Generates an interactive 3D scatter plot of clusters with centroids.
    """
    df_plot = clustered_df.copy()
    df_plot['Segment Name'] = df_plot['Cluster'].map(lambda x: segment_profiles[x]['name'] if x in segment_profiles else f"Cluster {x}")
    
    # 3D Scatter
    fig = px.scatter_3d(
        df_plot, x=x_col, y=y_col, z=z_col, color='Segment Name',
        hover_data={
            detected_cols.get("id", "CustomerID"): True,
            detected_cols.get("gender", "Gender"): True,
            detected_cols.get("age", "Age"): True,
            detected_cols.get("income", "Annual Income (k$)"): True,
            detected_cols.get("spending", "Spending Score (1-100)"): True,
            'Segment Name': True
        },
        title="3D Customer Clusters (Age vs. Income vs. Spending Score)",
        color_discrete_sequence=COLOR_PALETTE,
        template=PLOTLY_TEMPLATE
    )
    
    # Add centroids to 3D plot
    for idx, row in centroids_df.iterrows():
        cluster_id = int(row['Cluster'])
        seg_name = segment_profiles[cluster_id]['name'] if cluster_id in segment_profiles else f"Cluster {cluster_id}"
        
        fig.add_trace(go.Scatter3d(
            x=[row[x_col]], y=[row[y_col]], z=[row[z_col]],
            mode='markers',
            marker=dict(
                size=12, color='black', symbol='diamond',
                line=dict(width=2, color='white')
            ),
            hoverinfo='text',
            hovertext=f"<b>Centroid: {seg_name}</b><br>{x_col}: {row[x_col]:.2f}<br>{y_col}: {row[y_col]:.2f}<br>{z_col}: {row[z_col]:.2f}",
            name=f"Centroid: {seg_name[:20]}...",
            showlegend=False
        ))
        
    fig.update_traces(marker=dict(size=5, opacity=0.8, line=dict(width=0.5, color='white')))
    fig.update_layout(
        title_font=dict(size=18, family="Outfit, Inter, sans-serif"),
        scene=dict(
            xaxis_title=x_col,
            yaxis_title=y_col,
            zaxis_title=z_col,
            xaxis=dict(backgroundcolor="rgb(240, 240, 240)", gridcolor="white", showbackground=True, zerolinecolor="white"),
            yaxis=dict(backgroundcolor="rgb(240, 240, 240)", gridcolor="white", showbackground=True, zerolinecolor="white"),
            zaxis=dict(backgroundcolor="rgb(240, 240, 240)", gridcolor="white", showbackground=True, zerolinecolor="white"),
        ),
        hoverlabel=dict(bgcolor="white", font_size=11, font_family="Inter"),
        legend=dict(title="Segments", orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
    )
    return fig
