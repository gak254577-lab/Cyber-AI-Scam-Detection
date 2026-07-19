import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv('spam.tsv', sep="\t")

hamDf = df[df['label']== "ham"]
spamDf = df[df['label']== "spam"]
hamDf = hamDf.sample(spamDf.shape[0])

finalDF = pd.concat([hamDf,spamDf], ignore_index= True)

x_train, x_test, y_train, y_test = train_test_split(finalDF['message'], finalDF['label'], test_size=0.2, random_state=0, shuffle=True, stratify=finalDF['label'])
#model = Pipeline([('tfidf', TfidfVectorizer()), ('model', RandomForestClassifier(n_estimators=100,n_jobs=-1))])
model = Pipeline([('tfiddf', TfidfVectorizer()), ('model',SVC( C =1000, gamma= 'auto'))])
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("accuracy:", accuracy_score(y_test, y_pred))

joblib.dump(model, "myModel5.pkl")