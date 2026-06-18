import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# =====================================
# LOAD DATA
# =====================================

print("Loading datasets...")

train = pd.read_csv(
    "data/mitbih_train.csv",
    header=None
)

test = pd.read_csv(
    "data/mitbih_test.csv",
    header=None
)

print("Train Shape:", train.shape)
print("Test Shape:", test.shape)

# =====================================
# FEATURES AND LABELS
# =====================================

X_train = train.iloc[:, :-1]
y_train = train.iloc[:, -1]

X_test = test.iloc[:, :-1]
y_test = test.iloc[:, -1]

# =====================================
# VISUALIZE ECG SIGNAL
# =====================================

sample_signal = X_train.iloc[0]

plt.figure(figsize=(10, 4))
plt.plot(sample_signal)
plt.title("Sample ECG Signal")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

# =====================================
# PREDICTION
# =====================================

print("\nMaking predictions...")

predictions = model.predict(
    X_test
)

# =====================================
# EVALUATION
# =====================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(f"{accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    predictions
)

print("\nConfusion Matrix:")
print(cm)

# =====================================
# SAMPLE PREDICTIONS
# =====================================

print("\nSample Predictions:")

for i in range(5):

    print(
        f"Actual: {y_test.iloc[i]} | "
        f"Predicted: {predictions[i]}"
    )

print("\nProject Completed Successfully!")