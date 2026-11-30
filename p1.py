#import libraries
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

#check versions
print("TensorFlow Version:", tf.__version__)
print("Keras Version:", keras.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

#load dataset
from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df['target'] = iris.target

print(df.head())
print(df.shape)
print(df.info())

#data preprocessing 
# Check missing values
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Separate features and target
X = df.drop('target', axis=1)
y = df['target']

print("Features:", X.shape)
print("Target:", y.shape)

#data normalisation
scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

print("Normalized Data:")
print(X_scaled[:5])

#train-test split 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

#fig 1 scatterplot 
plt.figure(figsize=(8,5))

plt.scatter(
    df['sepal length (cm)'],
    df['sepal width (cm)'],
    c=df['target'],
    cmap='viridis'
)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Iris Dataset Scatter Plot")
plt.colorbar(label="Flower Class")

plt.show()

#fig 2 histogram 
df.hist(figsize=(10,8), bins=15)

plt.suptitle("Feature Distribution")
plt.show()

#fig 3 correlation heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()

print("Minimum Values:", X_scaled.min(axis=0))
print("Maximum Values:", X_scaled.max(axis=0))