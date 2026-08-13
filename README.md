# Iris Flower Classification Using Python

## Project Overview

This project uses machine learning to classify Iris flowers into three different species: Setosa, Versicolor, and Virginica.

The project uses the Iris flower dataset and a Logistic Regression classification algorithm.

## Dataset

The dataset contains four features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

The target variable is the flower species.

The three possible classes are:

* Setosa
* Versicolor
* Virginica

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Logistic Regression

## Steps

1. Load the dataset using Pandas.
2. Separate the input features and target variable.
3. Split the dataset into training and testing data.
4. Train a Logistic Regression classifier.
5. Make predictions on the test data.
6. Calculate the model accuracy.
7. Test the model using a new flower sample.

## Model

The classification algorithm used in this project is Logistic Regression.

The dataset is divided into:

* 80% training data
* 20% testing data

## Accuracy

The model accuracy is displayed when `iris_classifier.py` is executed.

Run the following command:

```bash
python iris_classifier.py
```

## Example Prediction

For the flower measurements:

* Sepal Length: 5.1
* Sepal Width: 3.5
* Petal Length: 1.4
* Petal Width: 0.2

The model predicts:

**Setosa**

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Open the project folder

```bash
cd Iris-Flower-Classification
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the classifier

```bash
python iris_classifier.py
```

## Conclusion

This project demonstrates how a small dataset can be used to build a machine learning classifier using Python. The Logistic Regression model is trained on Iris flower measurements and tested on unseen data to measure its classification accuracy.
