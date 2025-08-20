import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

def create_feature_importance_chart(feature_importance: dict):
    """Create a feature importance chart."""
    
    # Map feature names to readable labels
    feature_labels = {
        'year': 'Vehicle Year',
        'mileage': 'Mileage',
        'engine_size': 'Engine Size',
        'age': 'Vehicle Age',
        'mileage_per_year': 'Mileage/Year',
        'brand_encoded': 'Brand',
        'fuel_type_encoded': 'Fuel Type',
        'transmission_encoded': 'Transmission',
        'body_type_encoded': 'Body Type'
    }
    
    # Prepare data
    features = []
    importances = []
    
    for feature, importance in feature_importance.items():
        label = feature_labels.get(feature, feature)
        features.append(label)
        importances.append(importance * 100)  # Convert to percentage
    
    # Sort by importance
    sorted_data = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
    features, importances = zip(*sorted_data)
    
    # Create horizontal bar chart
    fig = go.Figure(data=[
        go.Bar(
            y=features,
            x=importances,
            orientation='h',
            marker=dict(
                color=importances,
                colorscale='viridis',
                showscale=True,
                colorbar=dict(title="Importance %")
            ),
            text=[f'{imp:.1f}%' for imp in importances],
            textposition='inside'
        )
    ])
    
    fig.update_layout(
        title='Feature Importance Analysis',
        xaxis_title='Importance (%)',
        yaxis_title='Features',
        height=400,
        margin=dict(l=150, r=50, t=50, b=50)
    )
    
    return fig

def create_price_distribution_chart(predictions_history: list):
    """Create price distribution chart from prediction history."""
    
    if not predictions_history:
        return go.Figure()
    
    prices = [pred['prediction'] for pred in predictions_history]
    brands = [pred['brand'] for pred in predictions_history]
    
    fig = go.Figure(data=[
        go.Histogram(
            x=prices,
            nbinsx=20,
            marker=dict(color='rgba(70, 130, 180, 0.7)'),
            name='Price Distribution'
        )
    ])
    
    fig.update_layout(
        title='Predicted Price Distribution',
        xaxis_title='Price ($)',
        yaxis_title='Frequency',
        height=400
    )
    
    return fig

def create_brand_comparison_chart(sample_data: pd.DataFrame):
    """Create brand price comparison chart."""
    
    brand_avg = sample_data.groupby('brand')['price'].agg(['mean', 'std']).reset_index()
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=brand_avg['brand'],
        y=brand_avg['mean'],
        error_y=dict(
            type='data',
            array=brand_avg['std']
        ),
        marker=dict(color='rgba(70, 130, 180, 0.8)'),
        name='Average Price'
    ))
    
    fig.update_layout(
        title='Average Price by Brand',
        xaxis_title='Brand',
        yaxis_title='Average Price ($)',
        height=400,
        xaxis={'categoryorder': 'total descending'}
    )
    
    return fig