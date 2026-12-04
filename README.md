<H3>JANAGIRAMAN M</H3>
<H3>212224230101</H3>
<H3>EX. NO.6</H3>
<H3>03-12-2026</H3>
<H1 ALIGN =CENTER>Heart attack prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>
```python
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

```
```python
df=pd.read_csv('/content/kidney_disease.csv')
df
```
```python
df.info()

df.head()
```
```python
df= df.drop(columns=['id'])
```
```python
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace(['?', 'nan', ''], np.nan)
```
```python
numeric_columns = [
    'age', 'bp', 'sg', 'al', 'su', 'bgr',
    'bu', 'sc', 'sod', 'pot', 'hemo',
    'pcv', 'wc', 'rc'
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print(df.info())
```
```python
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

for col in df.columns:
    if col not in numeric_columns and col != 'classification':
        df[col] = df[col].fillna(df[col].mode()[0])
```
```python
le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])
```
```python
x = df.drop('classification', axis=1)
y = df['classification']

scaler = StandardScaler()
x = scaler.fit_transform(x)
```
```python
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

x_train = scaler.fit_transform(x_train)
x_test= scaler.transform(x_test)

```
```python
mlp = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=1000, random_state=42)
mlp.fit(x_train, y_train)
```
```python
training_loss = mlp.fit(x_train, y_train).loss_curve_
plt.plot(training_loss)
plt.title("Training Loss vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")
```
```python
y_pred = mlp.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)
print("Accuracy:", accuracy*100)
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", classification_rep)
```

<H3>Output:</H3>

<img width="697" height="87" alt="image" src="https://github.com/user-attachments/assets/fadf03e3-f784-40cb-b396-97a579e24fd9" />

<img width="676" height="561" alt="image" src="https://github.com/user-attachments/assets/7e6c1232-4673-4275-a9f1-c8962b791d4c" />

<img width="561" height="275" alt="image" src="https://github.com/user-attachments/assets/bbc3d58f-55d8-425f-8226-67e54fcc03e3" />

<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
