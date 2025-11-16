# ==============================================================================
# FILE 1: train_model.ipynb (Run this in Google Colab)
#
# Objective: Train a final model on the full dataset and save it as a .pkl file
# ==============================================================================

# --- 1. Import Libraries ---
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
import pickle  # To save the model
from google.colab import files # To download the file

print("Libraries imported.")

# --- 2. Load and Prepare Data ---
print("Loading Titanic dataset...")
df = sns.load_dataset('titanic')

# Basic data cleaning
df = df.drop(columns=['deck', 'embark_town', 'alive'])
df = df.dropna(subset=['embarked'])

print("Data loaded and cleaned.")

# --- 3. Define Features (X) and Target (y) ---
# We will train the final model on ALL available data
X = df.drop('survived', axis=1)
y = df['survived']

# Define which columns are which
numeric_features = ['age', 'fare', 'sibsp', 'parch']
categorical_features = ['pclass', 'sex', 'embarked']

print(f"Features: {numeric_features + categorical_features}")

# --- 4. Create the Full Preprocessing & Model Pipeline ---

# Numeric Pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')), # Fill missing 'age'
    ('scaler', StandardScaler())
])

# Categorical Pipeline
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')), # Fill missing 'embarked'
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='drop' # Drop any columns we didn't specify
)

# Create the final model pipeline
# This bundles preprocessing and the classifier together
final_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    ))
])

print("Model pipeline created.")

# --- 5. Train the Final Model ---
print("Training the final model on all data...")
final_model.fit(X, y)
print("Model training complete!")

# --- 6. Save the Model as a .pkl file ---
model_filename = 'model.pkl'
print(f"Saving model to {model_filename}...")

# Use pickle to 'dump' the model to a file
with open(model_filename, 'wb') as file:
    pickle.dump(final_model, file)

print("Model saved successfully.")

# --- 7. Download the File ---
print(f"Downloading {model_filename} to your computer...")
files.download(model_filename)
print("✅ Done!")