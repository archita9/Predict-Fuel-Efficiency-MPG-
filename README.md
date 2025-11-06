# Predict-Fuel-Efficiency-MPG-
Deep Learning model to predict car fuel efficiency (MPG) using the Auto MPG dataset.  Includes data cleaning, preprocessing, normalization, neural network training,  and True vs Predicted MPG visualization using TensorFlow and Keras.


#  Fuel Efficiency Prediction Using Deep Learning

This project predicts a car’s **fuel efficiency** (measured as MPG — Miles Per Gallon) using a **Deep Learning Regression Model** built with **TensorFlow & Keras**.
The model learns patterns from car features like horsepower, weight, cylinders, acceleration, and more, using the popular **Auto MPG Dataset**.

This is **my first deep learning project**, and I built it from scratch — including data cleaning, preprocessing, model building, training, and evaluation.


## Project Overview

* 📂 **Dataset:** Auto MPG dataset
* 🔧 **Tech Stack:** Python, Pandas, NumPy, TensorFlow, Keras, Matplotlib
* 🤖 **Model Type:** Neural Network Regression
* 🎯 **Goal:** Predict the MPG of a car based on its engine & body specifications
* 📊 **Output:** Scatter plot comparing True MPG vs Predicted MPG



##  Problem Statement

Car fuel efficiency varies based on engine and physical characteristics.
The goal of this project is to train a model that can **accurately predict the MPG** (Miles Per Gallon) of a car by learning from historical data.

This is a **supervised regression problem**.


##  Dataset Details

The dataset includes the following features:

| Feature        | Description                             |
| -------------- | --------------------------------------- |
| `cylinders`    | Number of cylinders in the engine       |
| `displacement` | Engine size                             |
| `horsepower`   | Engine power                            |
| `weight`       | Weight of the car                       |
| `acceleration` | Acceleration (0–60 mph)                 |
| `model_year`   | Year the model was manufactured         |
| `origin`       | Region (USA, Europe, Japan) *(if used)* |
| `mpg`          | **Target variable** — fuel efficiency   |

---

## 🔧 Preprocessing Steps

* Removed missing values
* Dropped non-numeric or unhelpful columns (e.g., `car_name`)
<img width="1014" height="344" alt="image" src="https://github.com/user-attachments/assets/dce765db-a270-46af-8e83-525737ff7792" />

* Converted categorical features (origin) to numerical (if applicable)
* Normalized all input features
* Split dataset:

  * **80% Training**
  * **20% Testing**

---

##  Model Architecture

A **Sequential Neural Network** with:

* Input normalization layer
* Dense Layer (64 neurons, ReLU)
* Dense Layer (64 neurons, ReLU)
* Output Layer (1 neuron)

```python
model = keras.Sequential([
    normalizer,
    layers.Dense(64, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])
```

---

## ⚙️ Model Training

* Optimizer: **Adam**
* Loss Function: **Mean Absolute Error (MAE)**
* Epochs: **100**
* Validation Split: **20%**

---

## 📈 Results

The model performed well — the predictions closely follow the actual MPG values.
<img width="943" height="372" alt="image" src="https://github.com/user-attachments/assets/27ee0bd3-1acd-411b-aff8-e243bb98528e" />

Here is the final output plot:

### ✅ True vs Predicted Fuel Efficiency
<img width="1062" height="636" alt="image" src="https://github.com/user-attachments/assets/ec15b560-d949-4001-9871-4750e7153f3b" />




```
plt.scatter(test_labels, predictions)
plt.xlabel('True MPG')
plt.ylabel('Predicted MPG')
plt.title('Fuel Efficiency Prediction')
plt.show()
```

✅ Most points lie close to the diagonal → meaning the model predicts MPG accurately.

---

## 📚 What I Learned

* How to clean and preprocess real-world datasets
* Why normalization is important
* How neural networks learn numerical patterns
* How to evaluate regression models
* Plotting predictions vs true outputs
* How to build & train deep learning models in TensorFlow


## 🚀 How to Run This Project

1. Install dependencies:

```
pip install tensorflow pandas numpy matplotlib
```

2. Download the **auto-mpg dataset** (or use the Kaggle version).

3. Run the notebook cell-by-cell:

```
Fuel_Efficiency_Prediction.ipynb
```


## ⭐ Future Improvements

* Try Advanced Neural Networks (Dropout, BatchNorm)
* Add car-name-based embeddings (NLP ideas)
* Try Random Forest or XGBoost for comparison
* Deploy the model as a web API


## 📬 Contact

**Archita Goyal**
If you liked this project or have suggestions, feel free to connect with me!



Just tell me!

