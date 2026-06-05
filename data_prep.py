import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_and_prep_data(csv_path):
    """
    Loads and prepares the raw Steam dataset for the model.
    
    Steps:
    1. Calculates the target variable (is_hit) based on the positive review ratio (>80%).
    2. Applies One-Hot Encoding for genres and supported languages (Top 10).
    3. Normalizes numerical features (MinMaxScaler).
    
    param csv_path: Path to the source CSV file.
    return: A tuple (X, y), where X is the feature matrix (DataFrame) and y is the target variable.
    """
    
    df = pd.read_csv(csv_path)

    # Target variable formulation
    total_reviews = df['positive_ratings'] + df['negative_ratings']
    df['rating_ratio'] = df['positive_ratings'] / total_reviews
    df['is_hit'] = ((df['rating_ratio'] > 0.8) & (total_reviews > 50)).astype(int)

    # Genres processing
    genres_df = df['genres'].str.get_dummies(sep=';')
    
    # Supported languages processing
    if 'supported_languages' in df.columns:
        # Clean the string from brackets and quotes, then split by comma
        lang_clean = df['supported_languages'].str.replace(r"[\[\]\']", "", regex=True)
        languages_df = lang_clean.str.get_dummies(sep=', ')
        
        # Select only the top 10 most frequent languages to avoid the curse of dimensionality
        top_languages = languages_df.sum().sort_values(ascending=False).head(10).index
        languages_df = languages_df[top_languages]
    else:
        # Fallback empty DataFrame if the column is missing
        languages_df = pd.DataFrame() 

    # Concatenate all processed features
    df = pd.concat([df, genres_df, languages_df], axis=1)

    # Compile the final list of required columns
    features_to_keep = ['price'] + list(genres_df.columns) + list(languages_df.columns)
    X = df[features_to_keep].copy()
    y = df['is_hit'].copy()

    # Price normalization
    scaler = MinMaxScaler()
    X['price'] = scaler.fit_transform(X[['price']])
    X = X.fillna(0)

    return X, y