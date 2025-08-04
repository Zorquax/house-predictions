import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import plot_partial_dependence

# Constants
chunk_size = 5000
csv_path = '/Users/zorquax/Documents/Projects/Machine-Learning/House-Classification/data/house_classification_dataset.csv'

# avg school rating feature
# walking score feature

# try neural network via copilot for house price prediction 

# resume updates -> send 
# bachelor of art -> bacehlors
# internet technology (HTML / CSS)
# upwork -> Freelancer
# Move technical skills to the top below relevant coursework
# Delete technical skills to not seem like a "jack of all trades" - they may ask specific questions

# Accumulators
total_mse = 0
total_mae = 0
total_r2 = 0
n_chunks = 0

# Best parameters found earlier
best_params = {
    'n_estimators': 200,
    'max_depth': 30,
    'min_samples_split': 2,
    'random_state': 42,
    'n_jobs': -1
}

# Load data in chunks
chunks = pd.read_csv(csv_path, chunksize=chunk_size)

for df in chunks:
    # Separate features and target
    X = df.drop('House_Price', axis=1)
    y = df['House_Price']

    # Encode categorical variables
    X = pd.get_dummies(X)

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model with best parameters
    model = ExtraTreesRegressor(**best_params)
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)

    #diagonists

        # 1. Residual distribution
    # residuals = y_test - y_pred
    # sns.histplot(residuals, kde=True)
    # plt.title("Residuals Distribution")
    # plt.show()

    # # 2. Actual vs Predicted
    # plt.scatter(y_test, y_pred, alpha=0.5)
    # plt.xlabel("Actual Price")
    # plt.ylabel("Predicted Price")
    # plt.title("Actual vs Predicted Prices")
    # plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')  # line y = x
    # plt.show()

    # 3. Feature importance
    importances = model.feature_importances_
    feature_names = X.columns
    sorted_idx = importances.argsort()[::-1]

    print("\nTop 10 Feature Importances:")
    for i in sorted_idx[:10]:
        print(f"{feature_names[i]}: {importances[i]:.4f}")

    # 4. Error by actual price range
    df_test = X_test.copy()
    df_test['actual'] = y_test
    df_test['predicted'] = y_pred
    df_test['error'] = abs(df_test['actual'] - df_test['predicted'])

    print("\nMean error by price range:")
    print(df_test.groupby(pd.cut(df_test["actual"], bins=5))["error"].mean())

    #end diagonists

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Accumulate metrics
    total_mse += mse
    total_mae += mae
    total_r2 += r2
    n_chunks += 1

    print(f"Chunk {n_chunks}: MSE={mse:.2f}, MAE={mae:.2f}, R2={r2:.2f}")

    plot_partial_dependence(model, X_train, ['Walking_Score', 'School_Rating'])
    plt.show()

# Report average metrics
if n_chunks > 0:
    print("\nAverage metrics across all chunks:")
    print(f"Average MSE: {total_mse / n_chunks:.2f}")
    print(f"Average MAE: {total_mae / n_chunks:.2f}")
    print(f"Average R2 Score: {total_r2 / n_chunks:.2f}")
else:
    print("No data chunks processed.")

#print(f"Best parameters: {search.best_params_}")
residuals = y_test - y_pred
sns.histplot(residuals, kde=True)
plt.title("Distribution of Residuals")