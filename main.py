# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Create dataset
hours = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
marks = np.array([35, 50, 55, 65, 70, 85])

# Create model
model = LinearRegression()

# Train model
model.fit(hours, marks)

# Predict
predicted = model.predict(hours)

# Print prediction for 7 hours
print("Predicted marks for 7 hours study:", model.predict([[7]]))

# Plot graph
plt.scatter(hours, marks, color='blue')
plt.plot(hours, predicted, color='red')
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.show()