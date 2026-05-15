import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Sample dataset
data = {
    'fever': [1,1,0,1,0,0],
    'cough': [1,0,1,1,0,0],
    'headache': [1,1,0,1,0,1],
    'fatigue': [1,1,1,0,0,0],
    'disease': [
        'Flu',
        'Flu',
        'Cold',
        'Flu',
        'Healthy',
        'Healthy'
    ]
}

df = pd.DataFrame(data)

X = df[['fever', 'cough', 'headache', 'fatigue']]
y = df['disease']

model = DecisionTreeClassifier()

model.fit(X, y)

pickle.dump(model, open('health_model.pkl', 'wb'))

print("Model trained successfully")