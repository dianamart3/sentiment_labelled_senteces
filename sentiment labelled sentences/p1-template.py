# Sentiment Analysis using PyTorch LSTM
# ------------------------------------------------------

# Import necessary libraries
import pandas as pd
import numpy as np
import re, random, math
import nltk
import torch
import torch.nn as nn
import torch.optim as optim
from nltk.corpus import stopwords
from collections import Counter

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Download NLTK data (if not already downloaded)
nltk.download('stopwords')

# ------------------------------------------------------
# Part 1: Data Loading and Preprocessing
# ------------------------------------------------------

# Step 1: Load the Dataset
# Instructions:
# - Use `pandas.read_csv` to load the three text files: 'amazon_cells_labelled.txt', 'imdb_labelled.txt', 'yelp_labelled.txt'.
# - Each file contains sentences and labels separated by a tab.
# - Assign column names 'sentence' and 'label' using the `names` parameter.

try:
    amazon_df = pd.read_csv('amazon_cells_labelled.txt',
                            delimiter='\t', header=None,
                            names=['sentence', 'label'])
    imdb_df = pd.read_csv('imdb_labelled.txt',
                          delimiter='\t', header=None,
                          names=['sentence', 'label'])
    yelp_df = pd.read_csv('yelp_labelled.txt',
                          delimiter='\t', header=None,
                          names=['sentence', 'label'])
except FileNotFoundError:
    print("Dataset files not found. Please ensure the dataset files are in the current directory.")
    exit()

# Step 2: Data Analysis
# Instructions:
# - Use `pandas.concat` to combine the three dataframes into one.
# - Display the first 5 rows using `DataFrame.head()`.
# - Check for missing values using `DataFrame.isnull().sum()`.
# - Check for duplicates using `DataFrame.duplicated().sum()`.
# - Print the distribution of the labels using `DataFrame['label'].value_counts()`.

# Combine the datasets using pd.concat and assign it to variable df
df = pd.concat([amazon_df, imdb_df, yelp_df], ignore_index=True)

# Display the first few rows using df.head()
print("First 5 rows of the dataset:")
print(df.head())

# Check for missing values using df.isnull().sum()
print("\nMissing values in each column:")
print(df.isnull().sum())

# Check for duplicates using df.duplicated().sum()
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())

# Visualize label distribution using df['label'].value_counts()
print("\nLabel distribution:")
print(df['label'].value_counts())

# Step 3: Data Cleaning and Preprocessing
# Instructions:
# - Use `nltk.corpus.stopwords.words('english')` to initialize stop words.
# - Define a function `preprocess_text` that:
#   - Converts text to lowercase using `str.lower()`.
#   - Removes punctuation and digits using `re.sub()`.
#   - Splits text into words (tokens) using `str.split()`.
#   - Removes stop words by checking if each word is not in the stop words set.
# - Apply the preprocessing function to the 'sentence' column using `DataFrame.apply()` and store the tokens in a new column 'tokens'.

# Initialize stop words
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    words = text.split()
    # Remove stop words
    words = [word for word in words if word not in stop_words]
    return words

# Apply preprocessing to the 'sentence' column using df['sentence'].apply()
df['tokens'] = df['sentence'].apply(preprocess_text)

# ------------------------------------------------------
# Step 4: Build Vocabulary and Create Sequence Inputs
# (Changed from bag-of-words vector → sequences for LSTM)
# ------------------------------------------------------
# - Use Counter to build a vocabulary of the most common 1000 words.
# - Create word_to_idx mapping; reserve index 0 for padding/UNK.
# - Convert each sentence into a sequence of word indices.
# - Pad/truncate all sequences to the same length.

all_tokens = [token for tokens in df['tokens'] for token in tokens]
vocab_size = 1000
most_common_tokens = Counter(all_tokens).most_common(vocab_size)

word_to_idx = {word: idx + 1 for idx, (word, _) in enumerate(most_common_tokens)}
pad_idx = 0
vocab_size = len(word_to_idx) + 1  # +1 for PAD/UNK at 0

def tokens_to_ids(tokens, word_to_idx, pad_idx=0):
    return [word_to_idx.get(tok, pad_idx) for tok in tokens]

df['seq'] = df['tokens'].apply(lambda toks: tokens_to_ids(toks, word_to_idx, pad_idx))

# Pad / truncate sequences to the same length
max_len = max(len(s) for s in df['seq'])  # dataset is small, full max is fine

def pad_sequence(seq, max_len, pad_idx=0):
    if len(seq) < max_len:
        return seq + [pad_idx] * (max_len - len(seq))
    else:
        return seq[:max_len]

df['padded'] = df['seq'].apply(lambda s: pad_sequence(s, max_len, pad_idx))

X = np.stack(df['padded'].values)   
y = df['label'].values              

# ------------------------------------------------------
# Step 5: Split the Dataset Manually (same as before)
# ------------------------------------------------------

# Shuffle indices
indices = np.arange(len(df))
np.random.shuffle(indices)

# Calculate split index
split_ratio = 0.8
split_index = int(len(df) * split_ratio)

# Split data
train_indices = indices[:split_index]
test_indices = indices[split_index:]

X_train = X[train_indices]
X_test = X[test_indices]
y_train = y[train_indices]
y_test = y[test_indices]

# ------------------------------------------------------
# Part 2: Model Definition (LSTM instead of MLP)
# ------------------------------------------------------

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128, dropout=0.5, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        x: [batch_size, seq_len] (LongTensor)
        """
        embedded = self.embedding(x)                  
        output, (h_n, c_n) = self.lstm(embedded)      
        last_hidden = h_n[-1]                        
        last_hidden = self.dropout(last_hidden)
        out = self.fc(last_hidden)                   
        out = self.sigmoid(out)                       
        return out

# Instantiate the model
input_size = X_train.shape[1]    
model = SentimentLSTM(vocab_size=vocab_size, embedding_dim=100,
                      hidden_dim=128, dropout=0.5, pad_idx=pad_idx)

# ------------------------------------------------------
# Part 3: Training Loop
# ------------------------------------------------------

# Convert data to PyTorch tensors
X_train_tensor = torch.from_numpy(X_train).long()
y_train_tensor = torch.from_numpy(y_train).float().view(-1, 1)
X_test_tensor = torch.from_numpy(X_test).long()
y_test_tensor = torch.from_numpy(y_test).float().view(-1, 1)

# Define loss function and optimizer
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # smaller LR for LSTM

# Training loop
epochs = 20
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    # Forward pass
    outputs = model(X_train_tensor)
    # Compute loss
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# ------------------------------------------------------
# Part 4: Evaluation
# ------------------------------------------------------

# Evaluate the model on the test set
model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor)
    predicted = (outputs > 0.5).float()

# Convert tensors to numpy arrays for metric calculations
y_test_np = y_test_tensor.numpy()
predicted_np = predicted.numpy()

def calculate_metrics(y_true, y_pred):
    y_true_f = y_true.reshape(-1)
    y_pred_f = y_pred.reshape(-1)
    accuracy = (y_true_f == y_pred_f).mean()
    return accuracy

accuracy = calculate_metrics(y_test_np, predicted_np)

print(f'\nEvaluation Metrics:')
print(f'Accuracy  : {accuracy * 100:.2f}%')
