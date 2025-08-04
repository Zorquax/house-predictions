# hist_test.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load your dataset
data = pd.read_csv('/Users/zorquax/Documents/Projects/Machine-Learning/House-Classification/data/house_classification_dataset.csv')

# Features and label
X = data.drop('House_Price', axis=1)
y = data['House_Price']

X = pd.get_dummies(X)

# Chunk settings (if using chunking, adjust here)
chunk_size = 500
num_chunks = int(np.ceil(len(data) / chunk_size))

# Store metrics
mse_list = []
mae_list = []
r2_list = []

# Evaluate in chunks
for i in range(num_chunks):
    start = i * chunk_size
    end = min((i + 1) * chunk_size, len(data))
    
    X_chunk = X.iloc[start:end]
    y_chunk = y.iloc[start:end]
    
    if len(X_chunk) < 10:
        continue  # skip too-small chunks
    
    X_train, X_test, y_train, y_test = train_test_split(X_chunk, y_chunk, test_size=0.2, random_state=42)
    
    reg = HistGradientBoostingRegressor(random_state=42)
    reg.fit(X_train, y_train)
    
    y_pred = reg.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    mse_list.append(mse)
    mae_list.append(mae)
    r2_list.append(r2)

# Final average metrics
print(f"Average metrics across all chunks:")
print(f"Average MSE: {np.mean(mse_list):,.2f}")
print(f"Average MAE: {np.mean(mae_list):,.2f}")
print(f"Average R2 Score: {np.mean(r2_list):.2f}")
