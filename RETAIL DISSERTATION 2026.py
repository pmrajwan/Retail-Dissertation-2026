#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans


# In[2]:


# Load the retail dataset
df = pd.read_csv("Retail Dataset.csv")

# Preview the first few rows
df.head()

# Dataset dimensions
df.shape

# Column names and data types
df.info()

# Summary statistics
df.describe()


# In[3]:


# Check data types and non-null counts
df.info()

# Count missing values in each column
df.isna().sum()


# In[4]:


# Standardise column names
df.columns = (
    df.columns
      .str.strip()
      .str.replace(" ", "_")
      .str.replace("-", "_")
)


# In[5]:


df.isna().sum()


# In[6]:


# Check for duplicate rows
df.duplicated().sum()

# Remove duplicate rows
df = df.drop_duplicates()


# In[7]:


# Convert selected columns to categorical data type
categorical_cols = ["Gender", "ProductCategory", "StoreLocation", "PaymentMethod"]

for col in categorical_cols:
    df[col] = df[col].astype("category")


# In[8]:


# Convert purchase date to datetime
df["PurchaseDate"] = pd.to_datetime(df["PurchaseDate"])


# In[9]:


df.to_csv("Retail_Dataset_Cleaned.csv", index=False)


# In[10]:


## Exploratory Data Analysis (EDA)
# Summary statistics
df.describe()


# In[11]:


import matplotlib.pyplot as plt
import os

# Create a folder to store all Chapter 4 figures
os.makedirs("figures_chapter4", exist_ok=True)

def save_and_show(fig_number, title_suffix):
    """
    Save the current figure with a consistent name and display it.
    """
    plt.title(f"Figure {fig_number}: {title_suffix}")
    plt.tight_layout()
    file_path = f"figures_chapter4/figure_{fig_number.replace('.', '_')}.png"
    plt.savefig(file_path, dpi=300)
    print(f"Figure saved to {file_path}")
    plt.show()

def plot_hist(column, fig_number, title_suffix, bins=20, xlabel=None):
    """
    Plot and save a histogram for a numerical variable.
    """
    plt.figure(figsize=(8, 5))
    plt.hist(df[column].dropna(), bins=bins)
    plt.xlabel(xlabel if xlabel else column)
    plt.ylabel("Frequency")
    save_and_show(fig_number, title_suffix)

def plot_bar_categorical(column, fig_number, title_suffix, rotation=45):
    """
    Plot and save a bar chart for a categorical variable.
    """
    plt.figure(figsize=(8, 5))
    df[column].value_counts().plot(kind="bar")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=rotation)
    save_and_show(fig_number, title_suffix)

def plot_scatter(x, y, fig_number, title_suffix, xlabel=None, ylabel=None):
    """
    Plot and save a scatter plot between two numerical variables.
    """
    plt.figure(figsize=(8, 5))
    plt.scatter(df[x], df[y], alpha=0.6)
    plt.xlabel(xlabel if xlabel else x)
    plt.ylabel(ylabel if ylabel else y)
    save_and_show(fig_number, title_suffix)


# In[12]:


# Distributions of key numerical customer and performance variables

plot_hist(
    column="Age",
    fig_number="4.1",
    title_suffix="Distribution of Customer Age",
    xlabel="Age"
)

plot_hist(
    column="AnnualIncome",
    fig_number="4.2",
    title_suffix="Distribution of Annual Income",
    xlabel="Annual Income"
)

plot_hist(
    column="SpendingScore",
    fig_number="4.3",
    title_suffix="Distribution of Customer Spending Score",
    xlabel="Spending Score"
)

plot_hist(
    column="ProductPrice",
    fig_number="4.4",
    title_suffix="Distribution of Product Prices",
    xlabel="Product Price"
)

plot_hist(
    column="Profit",
    fig_number="4.5",
    title_suffix="Distribution of Profit per Transaction",
    xlabel="Profit"
)


# In[13]:


# Distribution of operational and market-related variables

plot_hist(
    column="FootTraffic",
    fig_number="4.6",
    title_suffix="Distribution of Store Foot Traffic",
    xlabel="Foot Traffic"
)

plot_hist(
    column="InventoryLevel",
    fig_number="4.7",
    title_suffix="Distribution of Inventory Levels",
    xlabel="Inventory Level"
)

plot_hist(
    column="MarketingExpenditure",
    fig_number="4.8",
    title_suffix="Distribution of Marketing Expenditure",
    xlabel="Marketing Expenditure"
)

plot_hist(
    column="CompetitorPrice",
    fig_number="4.9",
    title_suffix="Distribution of Competitor Prices",
    xlabel="Competitor Price"
)


# In[14]:


# Categorical distributions related to customer and transaction characteristics

plot_bar_categorical(
    column="Gender",
    fig_number="4.10",
    title_suffix="Customer Distribution by Gender"
)

plot_bar_categorical(
    column="ProductCategory",
    fig_number="4.11",
    title_suffix="Transaction Distribution across Product Categories",
    rotation=30
)

plot_bar_categorical(
    column="StoreLocation",
    fig_number="4.12",
    title_suffix="Transaction Distribution by Store Location",
    rotation=45
)

plot_bar_categorical(
    column="PaymentMethod",
    fig_number="4.13",
    title_suffix="Transaction Distribution by Payment Method",
    rotation=30
)

plot_bar_categorical(
    column="DiscountApplied",
    fig_number="4.14",
    title_suffix="Distribution of Discount Application"
)


# In[15]:


import numpy as np
import matplotlib.pyplot as plt

# Behavioural and profitability relationships
# Figure 4.15: Age vs Spending Score with linear trend
plt.figure(figsize=(8, 5))
plt.scatter(df["Age"], df["SpendingScore"], alpha=0.4)

# Add simple linear trend line
slope, intercept = np.polyfit(df["Age"], df["SpendingScore"], 1)
x_range = np.linspace(df["Age"].min(), df["Age"].max(), 100)
plt.plot(x_range, slope * x_range + intercept)

plt.xlabel("Age")
plt.ylabel("Spending Score")
save_and_show(
    "4.15",
    "Relationship Between Age and Spending Score with Linear Trend"
)

# Figure 4.16: Annual Income vs Spending Score (density plot)
plt.figure(figsize=(8, 5))
hex_plot = plt.hexbin(
    df["AnnualIncome"],
    df["SpendingScore"],
    gridsize=30,
    mincnt=1
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
colorbar = plt.colorbar(hex_plot)
colorbar.set_label("Number of Customers")

save_and_show(
    "4.16",
    "Density Relationship Between Annual Income and Spending Score"
)


# Figure 4.17: Product Price vs Profit, coloured by discount application
plt.figure(figsize=(8, 5))
price_profit = plt.scatter(
    df["ProductPrice"],
    df["Profit"],
    c=df["DiscountApplied"],
    alpha=0.6
)

plt.xlabel("Product Price")
plt.ylabel("Profit")
colorbar = plt.colorbar(price_profit)
colorbar.set_label("Discount Applied (0 = No, 1 = Yes)")

save_and_show(
    "4.17",
    "Product Price and Profit by Discount Application"
)


# Figure 4.18: Product Cost vs Profit
plt.figure(figsize=(8, 5))
plt.scatter(df["ProductCost"], df["Profit"], alpha=0.6)

plt.xlabel("Product Cost")
plt.ylabel("Profit")

save_and_show(
    "4.18",
    "Relationship Between Product Cost and Profit"
)

# Figure 4.19: Product Price distribution across discount percent bands

# Create quantile-based discount bands
df["DiscountBand"] = pd.qcut(
    df["DiscountPercent"],
    q=5,
    duplicates="drop"
)

# Create the boxplot
plt.figure(figsize=(8, 5))
df.boxplot(column="ProductPrice", by="DiscountBand")

plt.xlabel("Discount Percent Bands (Quantiles)")
plt.ylabel("Product Price")
plt.suptitle("")  # Remove automatic pandas title

# Save and display as a single figure
save_and_show(
    "4.19",
    "Product Price Distribution Across Discount Percent Bands"
)


# In[16]:


# Average foot traffic across store locations

plt.figure(figsize=(9, 6))
(
    df.groupby("StoreLocation")["FootTraffic"]
      .mean()
      .sort_values()
      .plot(kind="barh")
)

plt.xlabel("Average Foot Traffic")
plt.ylabel("Store Location")

save_and_show(
    "4.20",
    "Average Foot Traffic by Store Location"
)


# In[17]:


# Average inventory levels across product categories

plt.figure(figsize=(9, 6))
(
    df.groupby("ProductCategory")["InventoryLevel"]
      .mean()
      .sort_values()
      .plot(kind="bar", color="skyblue")
)

plt.xlabel("Product Category")
plt.ylabel("Average Inventory Level")

save_and_show(
    "4.21",
    "Average Inventory Level by Product Category"
)


# In[18]:


plt.figure(figsize=(9,6))
store_profit = df.groupby("StoreLocation")["Profit"].mean().sort_values()
plt.plot(store_profit.index, store_profit.values, marker="o")
plt.xlabel("Store Location")
plt.ylabel("Average Profit")
plt.xticks(rotation=45)
save_and_show("4.22", "Average Profit by Store Location")


# In[19]:


# Extract month from purchase date
df["PurchaseMonth"] = df["PurchaseDate"].dt.month
plt.figure(figsize=(9, 6))
(
    df["PurchaseMonth"]
      .value_counts()
      .sort_index()
      .plot(kind="bar")
)

plt.xlabel("Purchase Month")
plt.ylabel("Number of Transactions")

save_and_show(
    "4.23",
    "Monthly Transaction Volume"
)


# In[20]:


# Extract year from purchase date
df["PurchaseYear"] = df["PurchaseDate"].dt.year
# Transaction volume by year

plt.figure(figsize=(9, 6))
year_counts = (
    df["PurchaseYear"]
      .value_counts()
      .sort_index()
)

plt.plot(year_counts.index, year_counts.values, marker="o")

plt.xlabel("Purchase Year")
plt.ylabel("Number of Transactions")

save_and_show(
    "4.24",
    "Transaction Volume by Year"
)


# In[21]:


import numpy as np

# Correlation analysis of numerical variables

numeric_columns = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_columns].corr()

plt.figure(figsize=(11, 9))
plt.imshow(correlation_matrix, cmap="coolwarm", interpolation="nearest")
plt.colorbar(fraction=0.046, pad=0.04)

plt.xticks(range(len(numeric_columns)), numeric_columns, rotation=90)
plt.yticks(range(len(numeric_columns)), numeric_columns)

save_and_show(
    "4.25",
    "Correlation Heatmap of Numerical Variables"
)


# In[22]:


# Scatter matrix of key numerical variables

key_variables = ["AnnualIncome", "SpendingScore", "ProductPrice", "Profit"]

pd.plotting.scatter_matrix(
    df[key_variables],
    figsize=(10, 10),
    diagonal="hist"
)

plt.suptitle(
    "Figure 4.26: Scatter Matrix of Key Numerical Variables",
    y=1.02
)

plt.tight_layout()
plt.savefig(
    "figures_chapter4/figure_4_26.png",
    dpi=300
)

print("Saved: figures_chapter4/figure_4_26.png")
plt.show()


# In[23]:


# Relationship between marketing expenditure and profit

plt.figure(figsize=(9, 6))
plt.scatter(
    df["MarketingExpenditure"],
    df["Profit"],
    alpha=0.4
)

# Add linear trend line
slope, intercept = np.polyfit(
    df["MarketingExpenditure"],
    df["Profit"],
    1
)
x_range = np.linspace(
    df["MarketingExpenditure"].min(),
    df["MarketingExpenditure"].max(),
    100
)
plt.plot(x_range, slope * x_range + intercept)

plt.xlabel("Marketing Expenditure")
plt.ylabel("Profit")

save_and_show(
    "4.27",
    "Relationship Between Marketing Expenditure and Profit with Trend Line"
)


# In[24]:


# Relationship between competitor pricing and product pricing

plt.figure(figsize=(9, 6))
price_comparison = plt.scatter(
    df["CompetitorPrice"],
    df["ProductPrice"],
    c=df["DiscountPercent"],
    alpha=0.6
)

plt.xlabel("Competitor Price")
plt.ylabel("Product Price")

colorbar = plt.colorbar(price_comparison)
colorbar.set_label("Discount Percent")

save_and_show(
    "4.28",
    "Competitor Price vs Product Price by Discount Level"
)


# In[25]:


# Comparative distribution of key financial variables

plt.figure(figsize=(10, 6))
df[["AnnualIncome", "ProductPrice", "Profit"]].boxplot()

plt.ylabel("Value")

save_and_show(
    "4.29",
    "Boxplots of Annual Income, Product Price, and Profit"
)


# In[ ]:




