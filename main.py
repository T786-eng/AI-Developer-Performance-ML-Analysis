import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the dataset
df = pd.read_csv('AI_Developer_Performance_Extended_1000.csv')

# --- DATA ANALYSIS & VISUALIZATION ---

# Graph 1: Correlation Heatmap (Saves automatically)
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap of Developer Performance Metrics')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
print("[Saved: correlation_heatmap.png]")

# Graph 2: AI Usage vs Task Success Rate
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='AI_Usage_Hours', y='Task_Success_Rate', hue='Stress_Level', palette='viridis')
plt.title('AI Usage Hours vs Task Success Rate')
plt.savefig('ai_usage_vs_success.png')
print("[Saved: ai_usage_vs_success.png]")

# Graph 3: Sleep Hours vs Stress Level
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='Sleep_Hours', y='Stress_Level', scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Impact of Sleep on Stress Level')
plt.savefig('sleep_vs_stress.png')
print("[Saved: sleep_vs_stress.png]")

# --- MACHINE LEARNING MODEL ---

# Define features (X) and target (y)
# We are predicting Stress_Level
X = df.drop(columns=['Stress_Level'])
y = df['Stress_Level']

# Split the data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score (Accuracy): {r2:.2%}")

# Graph 4: Actual vs Predicted Stress Level
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='teal')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Stress Level')
plt.ylabel('Predicted Stress Level')
plt.title('Model Accuracy: Actual vs Predicted Stress Level')
plt.savefig('actual_vs_predicted_stress.png')
print("[Saved: actual_vs_predicted_stress.png]")