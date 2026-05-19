import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('output', exist_ok=True)

df = pd.read_csv('dataset/sales_data.csv')

print("Original Dataset")
print(df)

print("Checking missing values...")
print(df.isnull().sum())

mean_sales = df['Sales'].mean()
df['Sales'] = df['Sales'].fillna(mean_sales)

print("Removing duplicate records...")
df = df.drop_duplicates()

df['Date'] = pd.to_datetime(df['Date'])

print("Removing outliers from dataset...")

Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

clean_df = df[(df['Sales'] >= lower_limit) & (df['Sales'] <= upper_limit)]

sns.set(style="whitegrid")

print("Creating sales distribution graph...")

plt.figure(figsize=(8,5))
sns.histplot(clean_df['Sales'], bins=10, kde=True)
plt.title('Sales Distribution')
plt.savefig('output/sales_distribution.png')
plt.close()

print("Creating region-wise sales graph...")

plt.figure(figsize=(8,5))
sns.barplot(x='Region', y='Sales', data=clean_df)
plt.title('Region-wise Sales')
plt.savefig('output/region_sales.png')
plt.close()

print("Creating monthly sales trend graph...")

monthly_sales = clean_df.groupby(clean_df['Date'].dt.month)['Sales'].sum()

plt.figure(figsize=(8,5))
monthly_sales.plot(marker='o')
plt.title('Monthly Sales Trend')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.savefig('output/monthly_trend.png')
plt.close()

print("Creating correlation heatmap...")

plt.figure(figsize=(6,4))
sns.heatmap(clean_df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('output/heatmap.png')
plt.close()

print("Project completed successfully!")