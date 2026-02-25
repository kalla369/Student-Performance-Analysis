# =========================
# Student Performance Analysis
# Data Analyst Version
# =========================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================
# Load Dataset
# =========================
data = pd.read_csv("../data/StudentsPerformance.csv")

# =========================
# Data Preparation
# =========================
# Create Pass / Fail column (supporting analysis)
data["result"] = data["math score"].apply(lambda x: 1 if x >= 40 else 0)

# =========================
# Basic Model (Supportive, not main focus)
# =========================
X = data[["math score", "reading score", "writing score"]]
y = data["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# =========================
# EDA 1: Scatter Plot
# Math Score vs Writing Score
# =========================
plt.figure()
plt.scatter(data["math score"], data["writing score"])
plt.xlabel("Math Score")
plt.ylabel("Writing Score")
plt.title("Math Score vs Writing Score")
plt.savefig("../outputs/math_vs_writing.png")
plt.show()

# =========================
# EDA 2: Histogram
# Distribution of Math Scores
# =========================
plt.figure()
plt.hist(data["math score"], bins=10)
plt.xlabel("Math Score")
plt.ylabel("Number of Students")
plt.title("Distribution of Math Scores")
plt.savefig("../outputs/math_score_distribution.png")
plt.show()

# =========================
# EDA 3: Average Math Score by Gender
# =========================
avg_scores = data.groupby("gender")["math score"].mean()

plt.figure()
avg_scores.plot(kind="bar")
plt.xlabel("Gender")
plt.ylabel("Average Math Score")
plt.title("Average Math Score by Gender")
plt.savefig("../outputs/avg_math_score_by_gender.png")
plt.show()