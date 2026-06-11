
# Installing & Loading Libraries.
import sys, os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
import re, string

import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.stem.porter import PorterStemmer

from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix, accuracy_score, classification_report

import gdown

from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM, SpatialDropout1D, Dropout
from keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Constants
PUNCTUATION = '!#$%&()*,-./:;<=>?@^_`{|}~'
STOPWORDS = set(stopwords.words('english'))
REPLACE_BY_SPACE_RE = re.compile('[/(){}\[\]\|@,;]')
BAD_SYMBOLS_RE = re.compile('[^0-9a-z #+_]')
MAX_SEQUENCE_LENGTH = 256
MAX_NB_WORDS = 1000
EMBEDDING_DIM = 300

# Data Download from inspirit.ai
# wget -q --show-progress 'https://storage.googleapis.com/inspirit-ai-data-bucket-1/Data/AI%20Scholars/Sessions%206%20-%2010%20(Projects)/Project%20-%20NLP%2BFinance/finance_train.csv'
# wget -q --show-progress 'https://storage.googleapis.com/inspirit-ai-data-bucket-1/Data/AI%20Scholars/Sessions%206%20-%2010%20(Projects)/Project%20-%20NLP%2BFinance/finance_test.csv'

# Data Loading functions
def get_finance_train(): return pd.read_csv("finance_train.csv")
def get_finance_test(): return pd.read_csv("finance_test.csv")

df_train2 = get_finance_train()
df_test2 = get_finance_test()

# Function that cleans inputted text
def clean_text(text):
    text = text.lower()
    text = REPLACE_BY_SPACE_RE.sub(' ', text)
    text = BAD_SYMBOLS_RE.sub('', text)
    text = ' '.join(word for word in text.split() if word not in STOPWORDS)
    return text

# Cleaning the text and putting it into a data frame
df_train2['Sentence'] = df_train2['Sentence'].apply(clean_text)
df_test2['Sentence'] = df_test2['Sentence'].apply(clean_text)

# Pads the training and testing sets
def pad_sequences_train(df_train, maxlen=MAX_SEQUENCE_LENGTH):
    tokenizer = Tokenizer(num_words=MAX_NB_WORDS+1, filters=PUNCTUATION, lower=True)
    tokenizer.fit_on_texts(df_train['Sentence'].values)
    X = tokenizer.texts_to_sequences(df_train['Sentence'].values)
    return pad_sequences(X, maxlen=maxlen)

def pad_sequences_test(df_train, df_test, maxlen=MAX_SEQUENCE_LENGTH):
    tokenizer = Tokenizer(num_words=MAX_NB_WORDS+1, filters=PUNCTUATION, lower=True)
    tokenizer.fit_on_texts(df_train['Sentence'].values)
    X = tokenizer.texts_to_sequences(df_test['Sentence'].values)
    return pad_sequences(X, maxlen=maxlen)

# Model Execution
def run_model(X_train, y_train, X_test, y_test, epochs=5, batch_size=64,
              max_sequence_length=MAX_SEQUENCE_LENGTH, max_nb_words=MAX_NB_WORDS, embedding_dim=EMBEDDING_DIM):

    if any(x is None for x in [X_train, y_train, X_test, y_test]):
        print("Ensure all inputs are provided.")
        return None, None, None, None, None

    X_train2 = pad_sequences_train(df_train2, max_sequence_length)
    X_test2 = pad_sequences_test(df_train2, df_test2, max_sequence_length)

    model = Sequential()
    model.add(Embedding(max_nb_words+1, embedding_dim))
    model.add(SpatialDropout1D(0.2))
    model.add(LSTM(100, dropout=0.2))
    model.add(Dense(n_labels, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()

    history = model.fit(
        X_train2, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)]
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    return model, history, test_accuracy, X_train2, X_test2

# Matrix Plotting
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Negative", "Neutral", "Positive"]
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(df_cm, annot=True, cmap='Blues', fmt='g')
    plt.title('Confusion Matrix - Test Data')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.yticks([0.5, 1.5, 2.5], labels, va='center')
    plt.show()

# Final check
plt.rcParams.update({'font.size': 22})
print("Train & test files are loaded.")

# Getting training and testing sets into a variable
df_train = get_finance_train()
df_test = get_finance_test()

# Display previous line both datasets and their lengt
print(len(df_train))
df_train.head()

# Finding the index of the longest sentence using np.argmax and len
longest_sentence_index = np.argmax([len(x) for x in df_train['Sentence'].str.split(' ')])

# Getting the longest sentence and its length using the index we found
longest_sentence = df_train.iloc[longest_sentence_index]['Sentence']
longest_sentence_length = len(longest_sentence.split(' '))

print(f'The longest sentence has length {longest_sentence_length} and is: \n\n{longest_sentence}')

# Cleaning all sentences
df_train['Sentence'] = df_train['Sentence'].apply(clean_text)
df_test['Sentence'] = df_test['Sentence'].apply(clean_text)

# New Constants
MAX_SEQUENCE_LENGTH = 256
MAX_NB_WORDS = 1000

# Pads the training and testing sets
X_train = pad_sequences_train(df_train)
print(f'The shape of the dataframe is {X_train.shape}')
print(X_train[0])

X_test = pad_sequences_test(df_train, df_test)
print(f'The shape of the dataframe is {X_test.shape}')

# Getting training dummies
y_train = pd.get_dummies(df_train['Label']).values
print(y_train.shape)

y_test = pd.get_dummies(df_test['Label']).values
print(y_test.shape)

# Instantiating variables.
n_labels = 3
label_map = {0 : "negative",
             1 : "neutral",
             2 : "positive"}

# Instantiating NLP model
model = Sequential()
model.add(Embedding(MAX_NB_WORDS+1, EMBEDDING_DIM, mask_zero=True))
model.add(SpatialDropout1D(0.2))
model.add(LSTM(100, use_cudnn=False, dropout=0.2))
model.add(Dense(n_labels, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# Training model
epochs = 5
batch_size = 64

history = model.fit(X_train,
                    y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.1,
                    callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])

# Model Evaluation, loss factor
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test set loss is {test_loss} and accuracy is {test_accuracy:.2%}')

training_loss = history.history['loss']
validation_loss = history.history['val_loss']

# Notes:    The loss plot shows a significant decrease in both training and validation loss initially, 
#           indicating effective learning. However, around the third epoch, the validation loss starts to increase 
#           while the training loss continues to decrease. This divergence suggests overfitting, where the model 
#           performs well on training data but poorly on unseen validation data. The validation loss increasing 
#           while training loss decreases is a common sign of overfitting. To address this, techniques like early 
#           stopping, regularization, or data augmentation can be applied to improve the model's generalization 
#           performance and prevent overfitting.

# Plotting Epochs vs Loss Overtime
fig = plt.figure(figsize=(12,6))
plt.title('Loss over Time')
plt.xlabel('Epochs')
plt.ylabel('Loss')

plt.plot(training_loss, label='train')
plt.plot(validation_loss, label='validation')

plt.legend()
plt.show()

# Training model accuracy evluation
training_accuracy = history.history['accuracy']
validation_accuracy = history.history['val_accuracy']

# Plotting Epochs vs Accuracy Overtime
fig = plt.figure(figsize=(12,6))
plt.title('Accuracy over Time')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.plot(training_accuracy, label='train')
plt.plot(validation_accuracy, label='validation')

plt.legend()
plt.show()

# Notes:    The accuracy plots show an increase in both training and validation accuracy initially. However, 
#           after around the second epoch, the validation accuracy starts to decline while the training accuracy 
#           continues to rise. This indicates overfitting, where the model performs well on training data but fails 
#           to generalize to unseen validation data. The divergence between training and validation accuracy is 
#           consistent with the loss plots, confirming the model is overfitting. These results suggest the need for 
#           regularization techniques, early stopping, or increasing the amount of training data to improve the 
#           model's generalization ability.

# Final model version. Highest accuracy as possible.
model, history, test_acc, X_train_repadded, X_test_repadded = run_model(
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    epochs=6,
    batch_size=64,
    max_sequence_length=256,
    max_nb_words=1500,
    embedding_dim=280
)
print('New test accuracy is {}'.format(test_acc))

training_accuracy = history.history['accuracy']
validation_accuracy = history.history['val_accuracy']

fig = plt.figure(figsize=(12,6))
plt.title('Accuracy over Time')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.plot(training_accuracy, label='train')
plt.plot(validation_accuracy, label='validation')

plt.legend()
plt.show()

# Notes:    The accuracy of the final model indicates an accuracy of about 69.7% at the time of execution. 
#           Final plot of validation of Epochs vs Accuracy indicates shows accuracy decreasing as epochs increases. 
#           However at a lesser degree to the first attempt. This is a sign of a possible overfitting which is why 
#           the accuracy is decently high.

# Predict on our test set
y_prob = model.predict(X_test_repadded)
y_pred = y_prob.argmax(axis = -1)
y_true = y_test.argmax(axis = -1)

# Ploting the confusion matrix
plot_confusion_matrix(y_true, y_pred)