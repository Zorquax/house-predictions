import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

chunk_size = 5000
csv_path = '../data/house_classification_dataset.csv'

# Initialize accumulators for metrics
total_mse = 0
total_mae = 0
total_r2 = 0
n_chunks = 0

chunks = pd.read_csv(csv_path, chunksize=chunk_size)

# Before loop, determine all possible columns
full_df = pd.read_csv(csv_path, nrows=10000)  # or full dataset if memory allows
base_columns = pd.get_dummies(full_df.drop('House_Price', axis=1)).columns



for df in chunks:
    X = df.drop('House_Price', axis=1)
    y = df['House_Price']

    # Encode categorical features
    X = pd.get_dummies(X)
    X = X.reindex(columns=base_columns, fill_value=0)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train the Gradient Boosting regression model
    reg = GradientBoostingRegressor(random_state=42)
    reg.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = reg.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Accumulate metrics
    total_mse += mse
    total_mae += mae
    total_r2 += r2
    n_chunks += 1

    print(f"Chunk {n_chunks}: MSE={mse:.2f}, MAE={mae:.2f}, R2={r2:.2f}")

# Print average metrics across all chunks
if n_chunks > 0:
    print("\nAverage metrics across all chunks:")
    print(f"Average MSE: {total_mse / n_chunks:.2f}")
    print(f"Average MAE: {total_mae / n_chunks:.2f}")
    print(f"Average R2 Score: {total_r2 / n_chunks:.2f}")
else:
    print("No data chunks processed.")
