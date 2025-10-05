# ==========================
# Spam Classifier Tool (Beginner-Friendly)
# ==========================

# 0️⃣ Import libraries
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1️⃣ Load dataset
# Dataset contains SMS messages labeled as 'ham' (not spam) or 'spam'
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
data = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

# Convert labels to numeric values: 0 = ham, 1 = spam
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Check how many spam and ham messages we have
print("Class distribution:")
print(data['label'].value_counts())

# 2️⃣ Split data into training and testing sets
# 80% for training, 20% for testing
# stratify ensures the class distribution remains the same in train/test
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42, stratify=data['label']
)

# 3️⃣ TF-IDF Vectorization
# Converts text messages into numeric vectors that the model can understand
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)  # Learn vocabulary + transform training data
X_test_vec = vectorizer.transform(X_test)        # Transform test data using same vocabulary

# 4️⃣ Hyperparameter tuning using GridSearchCV
# MultinomialNB has a parameter 'alpha' which controls smoothing
param_grid = {'alpha': [0.1, 0.5, 1.0, 2.0]}

# GridSearchCV will try all values of alpha and pick the best one using 5-fold CV
grid_search = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_vec, y_train)

# Show the best alpha found
print(f"✅ Best alpha found: {grid_search.best_params_['alpha']}")

# Use the best model found
model = grid_search.best_estimator_

# 5️⃣ Cross-validation score on training data
cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Average CV score: {cv_scores.mean():.4f}")

# 6️⃣ Evaluate the model on test data
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"Final Test Accuracy: {acc:.4f}")

# 7️⃣ Save trained model and vectorizer for future use
pickle.dump(model, open("spam_model.pkl", "wb"))       # Save the model
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))  # Save the TF-IDF vectorizer

print("✅ Model and vectorizer saved successfully!")
