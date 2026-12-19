import streamlit as st 
import pandas as pd
import string
import nltk
import pickle
from nltk.stem import PorterStemmer
porter = PorterStemmer()


st.set_page_config(page_icon = '🐔', page_title = "Twitter Sentiment Analysis", layout = "wide")
c1, c2 = st.columns([0.7, 2])
c2.subheader("Twitter Sentiment Analysis")
st.sidebar.title(" ")
st.sidebar.title(" ")
st.sidebar.image("icons/twitter.png", width = 250)

with open("Log_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("TF_IDF_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

def clean_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    text = "".join([char for char in text if not char.isdigit()])
    words = nltk.word_tokenize(text)
    text = " ".join([porter.stem(word) for word in words])
    return text

col1, col2 = st.columns([2,1], border = True)
text = col1.text_area("Text: ", placeholder = "type something....")

if col1.button("Predict"):
    if text:
        text = clean_text(text)
        trans_text = vectorizer.transform([text])
        pred = model.predict(trans_text)[0]
        pred_prob = model.predict_proba(trans_text)[0]
        if pred == 0:
            col2.subheader(f"Negative Sentiment: {pred_prob[0]*100:.2f}%")
            col2.image("icons/sad-face.png", width = 150)
        elif pred == 1:
            col2.subheader(f"Positive Sentiment: {pred_prob[1]*100:.2f}%")
            col2.image("icons/happy-face.png", width = 150)


# There is Drawback in this TF-IDF that is when we write word like Not good & Not Bad it take that words as 
# Not Good --> Good only    and   Not Bad --> Bad only it cant understand there is difference between their meaning
# So, this TF-IDF cant understand context between 






# ============================================================
#              TWITTER SENTIMENT ANALYSIS
#                  MODEL TRAINING EXPLANATION
# ============================================================


# 1. IMPORTING REQUIRED LIBRARIES

# import pandas as pd
# Pandas is used to read, load, manipulate, and analyze datasets.
# It provides DataFrame structures to work with tabular data.

# from sklearn.model_selection import train_test_split
# Used to divide the dataset into training and testing portions.
# Training data is used to teach the model.
# Testing data is used to evaluate the model on unseen examples.

# from sklearn.linear_model import LogisticRegression
# Imports the Logistic Regression algorithm.
# It is a supervised Machine Learning classification algorithm.
# In this project, it predicts whether a tweet has positive or negative sentiment.
# Since there are two sentiment classes, this is a binary classification problem.

# from sklearn.metrics import classification_report, confusion_matrix
# Used to evaluate the performance of our trained classification model.
# Confusion Matrix shows correct and incorrect predictions.
# Classification Report provides precision, recall, F1-score, and support.

# from sklearn.feature_extraction.text import TfidfVectorizer
# Used to convert text tweets into numerical features.
# TF-IDF calculates the importance of words based on their frequency
# in a document and across the collection of documents.


# ============================================================
# 2. LOADING THE TWITTER DATASET
# ============================================================

# df = pd.read_csv("twitter_sentiment_data.csv", encoding="ISO-8859-1")
#
# pd.read_csv() reads a CSV file and loads its data into a DataFrame.
# "twitter_sentiment_data.csv" is the name of our dataset.
# encoding="ISO-8859-1" specifies the character encoding used to read the file.
# It helps correctly decode characters that may not be supported by UTF-8.
# df stores the complete dataset in DataFrame format.
#
# Example:
# CSV file -> Pandas DataFrame -> df
#
# We use this dataset to train our Twitter Sentiment Analysis model.


# ============================================================
# 3. UNDERSTANDING THE DATASET
# ============================================================

# df.head()
#
# Displays the first five rows of the dataset by default.
# It helps us understand the structure and content of the dataset.
# We can check the column names and observe sample records.
#
# Example:
# We can inspect the tweet text and its corresponding sentiment label.
# This helps us understand what information is available for model training.


# ============================================================
# 4. REMOVING UNNECESSARY COLUMNS AND DUPLICATES
# ============================================================

# df.drop('Unnamed: 0', axis=1, inplace=True)
#
# Used to remove the "Unnamed: 0" column if it exists.
# This column may represent an unnecessary index saved from a CSV file.
#
# axis=1 means we are removing a column.
# axis=0 means we are removing a row.
# inplace=True modifies the original DataFrame directly.
#
# df.drop_duplicates()
#
# Used to identify and remove duplicate records from the dataset.
# Duplicate records can cause repeated examples to influence model training.
#
# IMPORTANT:
# In our notebook, both statements are commented out.
# Therefore, neither column removal nor duplicate removal is currently executed.
# Also, df.drop_duplicates() without assignment or inplace=True
# would not modify the original DataFrame.


# ============================================================
# 5. CHECKING DATASET INFORMATION
# ============================================================

# df.info()
#
# Displays information about the dataset.
#
# It provides:
# 1. Total number of rows.
# 2. Column names.
# 3. Number of non-null values.
# 4. Data types of each column.
# 5. Memory usage.
#
# We use this function to understand the dataset structure
# and identify missing values or unexpected data types.
#
# It helps us decide whether additional data cleaning is required.


# ============================================================
# 6. TEXT PREPROCESSING
# ============================================================

# Text preprocessing is an important step in Natural Language Processing.
# Raw tweets may contain uppercase letters, punctuation, numbers,
# and different forms of the same word.
#
# We preprocess the tweets to make the text more consistent
# before converting it into numerical features.
#
# In this project, we perform:
#
# 1. Lowercasing
# 2. Removing punctuation
# 3. Removing numbers
# 4. Tokenization
# 5. Stemming


# ============================================================
# 7. IMPORTING NLP LIBRARIES
# ============================================================

# import string
# Provides predefined collections of punctuation characters.
# We use string.punctuation to identify punctuation that needs removal.

# import nltk
# NLTK stands for Natural Language Toolkit.
# It provides tools for Natural Language Processing.
# In this project, we use it for word tokenization.

# from nltk.stem import PorterStemmer
# Imports PorterStemmer, which reduces words to their stem forms.
# Example: playing, played, plays may be reduced to play.


# ============================================================
# 8. CREATING THE PORTER STEMMER OBJECT
# ============================================================

# porter = PorterStemmer()
#
# Creates an object of the PorterStemmer class.
# We use this object to apply stemming to individual words.
#
# Example:
# Playing -> Play
# Played  -> Play
# Plays   -> Play
#
# Stemming helps reduce different forms of a word
# into a common stem representation.


# ============================================================
# 9. CREATING THE TEXT CLEANING FUNCTION
# ============================================================

# def clean_text(text):
#
# Defines a user-defined function named clean_text().
# It accepts a tweet as input and performs text preprocessing.
#
# Step 1: Lowercasing
#
# text = text.lower()
#
# Converts all characters into lowercase.
# Example:
# "I LOVE PYTHON" -> "i love python"
#
# This avoids treating uppercase and lowercase versions
# of the same word as separate text features.
#
#
# Step 2: Removing punctuation
#
# text = "".join([char for char in text if char not in string.punctuation])
#
# Removes punctuation characters from the tweet.
# Examples include:
# ! @ # $ % & * ?
#
# Example:
# "Hello!!! How are you?" -> "Hello How are you"
#
# "".join() joins the remaining characters into a string.
#
#
# Step 3: Removing numbers
#
# text = "".join([char for char in text if not char.isdigit()])
#
# Removes numeric characters from the tweet.
# Example:
# "Python123 is amazing" -> "Python is amazing"
#
# isdigit() checks whether a character is a digit.
#
#
# Step 4: Tokenization
#
# words = nltk.word_tokenize(text)
#
# Tokenization means splitting a sentence into individual words or tokens.
#
# Example:
# "i love machine learning"
# Output:
# ['i', 'love', 'machine', 'learning']
#
# Tokenization helps us process each word individually.
#
#
# Step 5: Stemming
#
# text = " ".join([porter.stem(word) for word in words])
#
# Applies PorterStemmer to every word in the token list.
# It reduces different word forms to their stem.
#
# Example:
# ['playing', 'played', 'plays']
# Output:
# "play play play"
#
# The list comprehension processes each word.
# " ".join() combines the processed words into one string.
#
#
# Step 6: Returning cleaned text
#
# return text
#
# Returns the final preprocessed tweet.
# This cleaned text will be used for further model training.
#
# NOTE:
# nltk.word_tokenize() requires the appropriate NLTK tokenizer
# data resources to be installed.


# ============================================================
# 10. APPLYING TEXT PREPROCESSING TO THE DATASET
# ============================================================

# df["cleaned_text"] = df["text"].apply(clean_text)
#
# Applies the clean_text() function to every record in the "text" column.
#
# apply() executes the function on each tweet.
#
# The processed output is stored in a new column called "cleaned_text".
#
# Example:
# Original text:
# "I LOVE Playing Cricket!!! 123"
#
# Cleaned text:
# "i love play cricket"
#
# We create a separate column instead of overwriting the original text.
# This allows us to retain the original tweets for reference.
#
# df.head()
#
# Displays the first five rows to verify the cleaned text.


# ============================================================
# 11. DEFINING INPUT FEATURES AND TARGET VARIABLE
# ============================================================

# x = df["cleaned_text"]
#
# Stores the preprocessed tweets in the variable x.
# These tweets are the input features (independent variable).
# The model learns patterns from these text inputs.
#
#
# y = df['target']
#
# Stores the sentiment labels in the variable y.
# This is the target (dependent variable).
# The model learns to predict these labels from the tweet text.
#
# In this project:
# 0 = Negative Sentiment
# 1 = Positive Sentiment
#
# The actual meaning of the target labels should be verified
# against the dataset's label definitions.


# ============================================================
# 12. SPLITTING DATA INTO TRAINING AND TESTING DATA
# ============================================================

# x_train, x_test, y_train, y_test = train_test_split(
#     x, y, test_size=0.3, random_state=42
# )
#
# train_test_split() divides the dataset into two portions.
#
# x_train:
# Contains the tweets used for training the model.
#
# x_test:
# Contains the tweets used for testing the trained model.
#
# y_train:
# Contains the actual sentiment labels for training tweets.
#
# y_test:
# Contains the actual sentiment labels for testing tweets.
#
# test_size=0.3 means:
# 70% of the data is used for training.
# 30% of the data is used for testing.
#
# random_state=42 ensures that the same random split
# is generated every time we execute the code.
#
# WHY DO WE SPLIT THE DATASET?
#
# We train the model using training data and evaluate it
# using separate testing data.
# This helps us understand how well the model performs
# on tweets it has not seen during training.


# ============================================================
# 13. CREATING THE TF-IDF VECTORIZER
# ============================================================

# vectorizer = TfidfVectorizer()
#
# Creates an object of the TfidfVectorizer class.
#
# TF-IDF stands for Term Frequency-Inverse Document Frequency.
#
# It converts text into numerical features based on word importance.
#
# Term Frequency (TF):
# Measures how frequently a word appears in a particular document.
#
# Inverse Document Frequency (IDF):
# Measures how informative a word is across the collection of documents.
# Words appearing in many documents generally receive lower IDF values.
#
# TF-IDF combines these values to represent the importance
# of words in individual documents.
#
# Example:
# A word frequently appearing in one tweet but rarely across
# the complete collection may receive a higher TF-IDF weight.
#
# These numerical features can be used by Machine Learning algorithms.


# ============================================================
# 14. FITTING AND TRANSFORMING TRAINING DATA
# ============================================================

# x_train = vectorizer.fit_transform(x_train)
#
# fit_transform() performs two operations:
#
# 1. FIT:
# Learns the vocabulary from the training tweets
# and calculates the required IDF values.
#
# 2. TRANSFORM:
# Converts the training tweets into numerical TF-IDF features.
#
# The output is generally stored as a sparse matrix.
# Sparse matrices efficiently store numerical data
# when most feature values are zero.
#
# WHY DO WE USE FIT_TRANSFORM() ONLY ON TRAINING DATA?
#
# The vectorizer must learn its vocabulary and IDF values
# only from the training dataset.
# This prevents information from the test dataset
# from influencing the training process.


# ============================================================
# 15. TRANSFORMING TESTING DATA
# ============================================================

# x_test = vectorizer.transform(x_test)
#
# Converts testing tweets into numerical TF-IDF features.
#
# We use transform() instead of fit_transform().
#
# The testing data must use the vocabulary and IDF values
# learned from the training data.
#
# This ensures that training and testing features
# have the same vocabulary and feature positions.
#
# IMPORTANT:
# Never fit the vectorizer separately on testing data.
# Doing so can create inconsistent features and data leakage.


# ============================================================
# 16. CREATING THE LOGISTIC REGRESSION MODEL
# ============================================================

# model = LogisticRegression()
#
# Creates an instance of the Logistic Regression algorithm.
#
# Logistic Regression is a supervised Machine Learning algorithm
# commonly used for classification problems.
#
# It learns the relationship between input features
# and their corresponding target labels.
#
# In our project:
# Input  = TF-IDF numerical features of tweets.
# Output = Positive or Negative sentiment.
#
# Logistic Regression calculates class probabilities
# and uses a decision rule to predict the final class.
#
# The default classification threshold for binary classification
# is generally 0.5.


# ============================================================
# 17. TRAINING THE LOGISTIC REGRESSION MODEL
# ============================================================

# model.fit(x_train, y_train)
#
# fit() trains the Logistic Regression model.
#
# x_train contains numerical TF-IDF features.
# y_train contains the actual sentiment labels.
#
# During training, the model learns the relationship
# between words and sentiment labels.
#
# After training, the model can predict sentiment
# for new tweets that it has not seen before.


# ============================================================
# 18. MAKING PREDICTIONS ON TESTING DATA
# ============================================================

# ypred = model.predict(x_test)
#
# predict() uses the trained model to predict sentiment labels
# for the testing tweets.
#
# x_test contains the numerical features of unseen tweets.
# ypred stores the predicted sentiment classes.
#
# Example:
# Actual labels:    [0, 1, 1, 0]
# Predicted labels: [0, 1, 0, 0]
#
# The model predicts:
# 0 = Negative Sentiment
# 1 = Positive Sentiment
#
#
# ypred
#
# Displays the predicted sentiment values.


# ============================================================
# 19. CHECKING TRAINING AND TESTING ACCURACY
# ============================================================

# print("Training Efficiency: ", model.score(x_train, y_train))
#
# model.score() calculates the accuracy of the model
# on the training dataset for this classification task.
#
# It compares predicted training labels with actual training labels.
#
# Training accuracy helps us understand how well the model
# learned patterns from the training data.
#
#
# print("Testing Efficiency: ", model.score(x_test, y_test))
#
# Calculates the accuracy of the trained model on testing data.
#
# It compares predicted testing labels with actual testing labels.
#
# Testing accuracy helps us understand how well the model
# performs on unseen data.
#
# INTERPRETATION:
#
# High training accuracy and high testing accuracy:
# The model performs well on both datasets.
#
# High training accuracy but much lower testing accuracy:
# The model may be overfitting.
#
# Low training accuracy and low testing accuracy:
# The model may be underfitting or the features may be insufficient.
#
# NOTE:
# model.score() reports accuracy here.
# Accuracy alone is not enough to evaluate every classification problem.


# ============================================================
# 20. PREDICTING CLASS PROBABILITIES
# ============================================================

# model.predict_proba(x_test)
#
# Returns the estimated probability of each class
# for every testing tweet.
#
# For binary classification, the output contains
# two probability values for each tweet.
#
# Example:
# [0.15, 0.85]
#
# 0.15 = Estimated probability of class 0 (Negative).
# 0.85 = Estimated probability of class 1 (Positive).
#
# The class order follows model.classes_.
#
# These probabilities indicate the model's estimated confidence.
# They do not guarantee that the prediction is correct.


# ============================================================
# 21. CREATING THE CONFUSION MATRIX
# ============================================================

# confusion_matrix(y_test, ypred)
#
# Creates a confusion matrix by comparing actual labels
# with predicted labels.
#
# It helps us understand how many predictions are correct
# and how many predictions are incorrect.
#
# For binary classification, the matrix is generally:
#
#                  Predicted
#                 0       1
# Actual  0      TN      FP
#         1      FN      TP
#
# TN = True Negative:
# Actual negative and predicted negative.
#
# FP = False Positive:
# Actual negative but predicted positive.
#
# FN = False Negative:
# Actual positive but predicted negative.
#
# TP = True Positive:
# Actual positive and predicted positive.
#
# A confusion matrix helps us identify
# the types of mistakes made by our model.
#
# By default, scikit-learn orders the class labels
# in ascending order unless labels are specified.


# ============================================================
# 22. CLASSIFICATION REPORT
# ============================================================

# print(classification_report(y_test, ypred))
#
# Generates a detailed classification performance report.
#
# It provides the following evaluation metrics:
#
#
# 1. PRECISION
#
# Precision measures how many of the positive predictions
# made by the model were actually correct.
#
# Formula:
# Precision = TP / (TP + FP)
#
# Higher precision means fewer false positive predictions.
#
#
# 2. RECALL
#
# Recall measures how many actual positive examples
# were correctly identified by the model.
#
# Formula:
# Recall = TP / (TP + FN)
#
# Higher recall means fewer false negative predictions.
#
#
# 3. F1-SCORE
#
# F1-score is the harmonic mean of precision and recall.
#
# Formula:
# F1-score = 2 * (Precision * Recall) / (Precision + Recall)
#
# It provides a balance between precision and recall.
#
#
# 4. SUPPORT
#
# Support represents the actual number of samples
# belonging to each class in the testing dataset.
#
#
# 5. ACCURACY
#
# Accuracy represents the proportion of correctly predicted
# samples out of all testing samples.
#
# Formula:
# Accuracy = Correct Predictions / Total Predictions
#
#
# 6. MACRO AVERAGE
#
# Calculates the metric independently for each class
# and then takes the unweighted average.
#
#
# 7. WEIGHTED AVERAGE
#
# Calculates the average metric for each class
# while considering the number of actual samples in each class.
#
# We use the classification report to get a more complete
# understanding of model performance than accuracy alone.


# ============================================================
# 23. IMPORTING THE PICKLE LIBRARY
# ============================================================

# import pickle
#
# Pickle is a Python library used to serialize and deserialize objects.
#
# Serialization means converting a Python object into a format
# that can be saved to a file.
#
# Deserialization means loading that saved object back into Python.
#
# In this project, we use Pickle to save:
# 1. The trained Logistic Regression model.
# 2. The fitted TF-IDF vectorizer.


# ============================================================
# 24. SAVING THE TRAINED LOGISTIC REGRESSION MODEL
# ============================================================

# with open("Log_model.pkl", 'wb') as file:
#     pickle.dump(model, file)
#
# open() creates or opens the model file.
#
# "Log_model.pkl" is the filename used to save our trained model.
#
# 'wb' means write binary mode.
# It allows us to write serialized Python objects into the file.
#
# pickle.dump() serializes and saves the trained model.
#
# The saved model can be loaded later without training it again.
#
# We use this file in our Streamlit application
# to predict the sentiment of new tweets.


# ============================================================
# 25. SAVING THE TRAINED TF-IDF VECTORIZER
# ============================================================

# with open("TF_IDF_vectorizer.pkl", 'wb') as file:
#     pickle.dump(vectorizer, file)
#
# Saves the fitted TF-IDF vectorizer into a pickle file.
#
# The vectorizer contains the vocabulary and IDF information
# learned during the training process.
#
# We must save it because new tweets need to be converted
# using the same vocabulary and IDF values.
#
# In our Streamlit application:
# 1. Load the saved vectorizer.
# 2. Clean the user's input text.
# 3. Convert the cleaned text into TF-IDF features.
# 4. Pass those features to the saved Logistic Regression model.
#
# This ensures that new input data follows the same feature
# representation used during model training.


# ============================================================
# 26. UNDERSTANDING THE LIMITATIONS OF TF-IDF
# ============================================================

# TF-IDF converts text into numerical features based on word importance.
#
# However, basic TF-IDF does not understand the actual meaning
# or contextual relationships between words.
#
# Example:
# "Not Good"
# "Not Bad"
#
# In the default TfidfVectorizer(), ngram_range=(1, 1).
# This means it considers individual words (unigrams).
#
# It does not directly create separate features
# for phrases such as "not good" and "not bad".
#
# IMPORTANT:
# TF-IDF does not automatically remove the word "not".
# The limitation is that individual word features
# may not capture the full effect of negation.
#
#
# IMPROVEMENT: USING UNIGRAMS AND BIGRAMS
#
# TfidfVectorizer(ngram_range=(1, 2))
#
# Unigrams:
# Individual words such as "not", "good", and "bad".
#
# Bigrams:
# Two consecutive words such as "not good" and "not bad".
#
# This helps the model learn phrase-level patterns.
#
#
# OTHER ADVANCED APPROACHES:
#
# 1. Word2Vec:
# Learns numerical representations of words based on their usage.
#
# 2. GloVe:
# Learns word representations using global word co-occurrence statistics.
#
# 3. BERT:
# Uses contextual representations to understand words
# based on their surrounding text.
#
# 4. Transformer Models:
# Use attention mechanisms to capture contextual relationships
# between words and tokens.


# ============================================================
# 27. COMPLETE MODEL TRAINING WORKFLOW
# ============================================================

# STEP 1: Load the Twitter sentiment dataset.
#
# STEP 2: Explore the dataset using head() and info().
#
# STEP 3: Identify unnecessary columns and duplicate records.
#
# STEP 4: Perform text preprocessing.
#
# STEP 5: Convert tweets into lowercase.
#
# STEP 6: Remove punctuation and numbers.
#
# STEP 7: Perform tokenization and stemming.
#
# STEP 8: Store cleaned tweets in a new column.
#
# STEP 9: Separate input features (X) and target labels (Y).
#
# STEP 10: Split the dataset into training and testing data.
#
# STEP 11: Create the TF-IDF vectorizer.
#
# STEP 12: Fit and transform the training tweets.
#
# STEP 13: Transform the testing tweets.
#
# STEP 14: Create the Logistic Regression model.
#
# STEP 15: Train the model using model.fit().
#
# STEP 16: Predict sentiment using model.predict().
#
# STEP 17: Evaluate training and testing accuracy.
#
# STEP 18: Calculate class probabilities.
#
# STEP 19: Evaluate performance using the confusion matrix.
#
# STEP 20: Generate the classification report.
#
# STEP 21: Save the trained model using Pickle.
#
# STEP 22: Save the fitted TF-IDF vectorizer using Pickle.
#
#
# FINAL OUTPUT:
#
# Log_model.pkl
# Contains the trained Logistic Regression model.
#
# TF_IDF_vectorizer.pkl
# Contains the fitted TF-IDF vectorizer.
#
# Both files are used by our Streamlit application
# to predict positive or negative sentiment for new tweets.
#
# ============================================================
#                  END OF MODEL TRAINING
# ============================================================
