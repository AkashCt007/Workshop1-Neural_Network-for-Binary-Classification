# Workshop1-Neural_Network-for-Binary-Classification

## Binary Classification with a Neural Network on the Census Income Dataset
This project demonstrates how to build and train a neural network using PyTorch for a binary classification task. The model predicts whether an individual's income is greater than $50K or less than or equal to $50K based on census data.

A key feature of this model is its ability to handle a mix of categorical and continuous data types by using entity embeddings for the categorical features.


## 💾 Dataset
This project uses the Census Income Dataset. The data should be in a CSV file named income.csv in the same directory as the notebook.

The model uses the following features:

### Categorical Features:

**▸ sex**

**▸ education**

**▸ marital-status**

**▸ workclass**

**▸ occupation**

### Continuous Features:

**▸ age**

**▸ hours-per-week**

### Target Label:

**label (0 for <=50K, 1 for >50K)**

## 🧠 Model Architecture
The neural network is a custom PyTorch nn.Module designed to process tabular data with mixed feature types.

### Embedding Layers:
Each categorical feature is passed through its own embedding layer. This converts the integer-coded categories into dense vector representations, allowing the model to learn the relationships between them.

### Dropout:
Dropout is applied to the concatenated embeddings to prevent overfitting.

### Batch Normalization:
The continuous features are normalized using BatchNorm1d to stabilize training.

### Concatenation:
The output from the embedding layers and the normalized continuous features are combined into a single tensor.

### Fully Connected Layers:
The combined tensor is fed through a sequence of linear layers with ReLU activation, batch normalization, and dropout to perform the final classification.

## ⚙️ Requirements
The project requires the following Python libraries. You can install them using pip:

**▪  torch:** This is the main library you used for building and training your neural network.

**▪  pandas:** You used this for loading and managing your data in a DataFrame.

**▪  scikit-learn:** You used this specifically for splitting your data into training and testing sets.

**▪  numpy:** This was used for numerical operations, especially for stacking your data arrays before converting them to tensors.

**▪  matplotlib:** You used this for plotting the graph of your training loss.

**▪  time:** This is a standard Python library you used to measure how long the training process took.
## 🚀 How to Run
Ensure you have Python and the required libraries installed.

Place your dataset file named income.csv in the same directory as the notebook.

Open and run the workshop1.ipynb Jupyter Notebook. The cells are ordered to perform data preprocessing, model training, and evaluation sequentially.

## 📊 Results
After training for 300 epochs, the model achieves the following performance on the test set:

**◦ Cross-Entropy Loss: ~0.278**

**◦ Accuracy: ~88.08%**

## ✨ Predicting New Data
The notebook includes a predict_new() function to make predictions on a single, new data point. You can provide an individual's information, and the function will return the predicted income label (0 or 1).
