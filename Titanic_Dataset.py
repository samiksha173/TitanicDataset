import pandas as pd
import numpy as np

# Load Titanic dataset (if using a local file)
df = pd.read_csv("titanic.csv")

# Using seaborn’s built-in Titanic dataset
import seaborn as sns
df = sns.load_dataset("titanic")

df.head()
df.info()
df.describe(include='all')
df.isnull().sum()
# Age → fill with median
df['age'] = df['age'].fillna(df['age'].median())

# Embarked → fill with most frequent value
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Deck → fill missing as "Unknown"
df['deck'] = df['deck'].fillna("Unknown")

# Embark town → mode
df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])

# Drop rows where 'survived' is missing (if any)
df.dropna(subset=['survived'], inplace=True)

df.drop_duplicates(inplace=True)

categorical_cols = ['sex', 'embarked', 'class', 'who', 'adult_male',
                    'deck', 'embark_town', 'alone']

for col in categorical_cols:
    df[col] = df[col].astype('category')

def extract_title(name):
    if pd.isnull(name):
        return "Unknown"
    return name.split(',')[1].split('.')[0].strip()

df['title'] = df['name'].apply(extract_title) if 'name' in df.columns else None

