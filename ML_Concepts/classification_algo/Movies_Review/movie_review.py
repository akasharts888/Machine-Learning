import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
# import os
# import sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ML_Concepts.classification_algo.gausian_naive_bayes import GausianNaiveBayes, CategoricalNaiveBayes

df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/Movies_Review/IMDB Dataset.csv')
df = df.sample(5000, random_state=42)

df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
# Data Preprocessing

# Data Cleaning

## Remove all HTML tags from the review column
df['review'] = df['review'].str.replace('<.*?>', '', regex=True)

## Remove all special characters from the review column
df['review'] = df['review'].str.replace(r'[^a-zA-Z0-9\s]', '', regex=True)

## Converting all the text to lowercase
df['review'] = df['review'].str.lower()

## Remove all the stop words from the review column
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
df['review'] = df['review'].apply(lambda x: ' '.join([word for word in x.split() if word not in ENGLISH_STOP_WORDS]))

print("Shape before vectorization:", df.shape)



## Stemming the words in the review column
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()
df['review'] = df['review'].apply(lambda x: ' '.join([stemmer.stem(word) for word in x.split()]))

# Applying CountVectorizer to convert the text data into numerical data
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['review']).toarray()

print("Shape after vectorization:", X.shape)


y = df['sentiment']

# Splitting the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    random_state=42,
                                                    test_size=0.25,
                                                    shuffle=True)


cnb = CategoricalNaiveBayes(alpha=1.0)
gvb = GausianNaiveBayes()

cnb.fit(X_train, y_train)
gvb.fit(X_train, y_train)

y_predict = cnb.predict(X_test)
print(confusion_matrix(y_test,y_predict))
print(accuracy_score(y_test,y_predict))


y_predict_gvb = gvb.predict(X_test)
print(confusion_matrix(y_test,y_predict_gvb))
print(accuracy_score(y_test,y_predict_gvb))