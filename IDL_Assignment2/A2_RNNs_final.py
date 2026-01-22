# %% [markdown]
# # Introduction to Deep Learning, Assignment 2, Task 2
# 
# # Introduction
# 
# 
# The goal of this assignment is to learn how to use encoder-decoder recurrent neural networks (RNNs). Specifically we will be dealing with a sequence to sequence problem and try to build recurrent models that can learn the principles behind simple arithmetic operations (**integer addition, subtraction and multiplication.**).
# 
# <img src="https://i.ibb.co/5Ky5pbk/Screenshot-2023-11-10-at-07-51-21.png" alt="Screenshot-2023-11-10-at-07-51-21" border="0" width="500"></a>
# 
# In this assignment you will be working with three different kinds of models, based on input/output data modalities:
# 1. **Text-to-text**: given a text query containing two integers and an operand between them (+ or -) the model's output should be a sequence of integers that match the actual arithmetic result of this operation
# 2. **Image-to-text**: same as above, except the query is specified as a sequence of images containing individual digits and an operand.
# 3. **Text-to-image**: the query is specified in text format as in the text-to-text model, however the model's output should be a sequence of images corresponding to the correct result.
# 
# 
# ### Description
# Let us suppose that we want to develop a neural network that learns how to add or subtract
# two integers that are at most two digits long. For example, given input strings of 5 characters: ‘81+24’ or
# ’41-89’ that consist of 2 two-digit long integers and an operand between them, the network should return a
# sequence of 3 characters: ‘105 ’ or ’-48 ’ that represent the result of their respective queries. Additionally,
# we want to build a model that generalizes well - if the network can extract the underlying principles behind
# the ’+’ and ’-’ operands and associated operations, it should not need too many training examples to generate
# valid answers to unseen queries. To represent such queries we need 13 unique characters: 10 for digits (0-9),
# 2 for the ’+’ and ’-’ operands and one for whitespaces ’ ’ used as padding.
# The example above describes a text-to-text sequence mapping scenario. However, we can also use different
# modalities of data to represent our queries or answers. For that purpose, the MNIST handwritten digit
# dataset is going to be used again, however in a slightly different format. The functions below will be used to create our datasets.
# 
# ---
# 
# *To work on this notebook you should create a copy of it.*
# 
# When using the Lab Computers, download the Jupyter Notebook to one of the machines first.
# 
# If you want to use Google Colab, you should first copy this notebook and enable GPU runtime in 'Runtime -> Change runtime type -> Hardware acceleration -> GPU **OR** TPU'.
# 

# %% [markdown]
# # Function definitions for creating the datasets
# 
# First we need to create our datasets that are going to be used for training our models.
# 
# In order to create image queries of simple arithmetic operations such as '15+13' or '42-10' we need to create images of '+' and '-' signs using ***open-cv*** library. We will use these operand signs together with the MNIST dataset to represent the digits.
# 

# %%
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
import numpy as np
import random
from sklearn.model_selection import train_test_split

from tensorflow.keras.layers import Dense, RNN, LSTM, Flatten, TimeDistributed, LSTMCell
from tensorflow.keras.layers import RepeatVector, Conv2D, SimpleRNN, GRU, Reshape, ConvLSTM2D, Conv2DTranspose, MaxPooling2D, Dropout, Activation, BatchNormalization

# %%
from scipy.ndimage import rotate


# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)     # -||-

    for i in range(number_of_images): # Generate n different images
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)     # Draw lines with randomized coordinates
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA) # Draw lines with randomized coordinates

    return blank_images

def show_generated(images, n=5):
    plt.figure(figsize=(2, 2))
    for i in range(n**2):
        plt.subplot(n, n, i+1)
        plt.axis('off')
        plt.imshow(images[i])
    plt.show()

show_generated(generate_images())
show_generated(generate_images(sign='+'))

# %%
def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72' -> answer of the arithmetic text query
    y_img :  Stack of MNIST images corresponding to the answer (3 x 28 x 28)

    Images for digits are picked randomly from the whole MNIST dataset.
    """

    num_indices = [np.where(MNIST_labels==x) for x in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text, X_img, y_text, y_img = [], [], [], []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.

def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)


# %% [markdown]
# # Creating our data
# 
# The dataset consists of 20000 samples that (additions and subtractions between all 2-digit integers) and they have two kinds of inputs and label modalities:
# 
#   **X_text**: strings containing queries of length 5: ['  1+1  ', '11-18', ...]
# 
#   **X_image**: a stack of images representing a single query, dimensions: [5, 28, 28]
# 
#   **y_text**: strings containing answers of length 3: ['  2', '156']
# 
#   **y_image**: a stack of images that represents the answer to a query, dimensions: [3, 28, 28]

# %%
# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters that are used in the queries (13 in total: digits 0-9, 2 operands [+, -], and a space character ' '.)
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (consists of two integers and an operand [e.g. '22+10'])
max_answer_length = 3    # Maximum length of the answer string (the longest resulting query string is ' 1-99'='-98')

# Create the data (might take around a minute)
(MNIST_data, MNIST_labels), _ = tf.keras.datasets.mnist.load_data()
X_text, X_img, y_text, y_img = create_data(highest_integer)
print(X_text.shape, X_img.shape, y_text.shape, y_img.shape)


## Display the samples that were created
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1,2,i+1)
        # plt.set_figheight(15)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(10):
    display_sample(np.random.randint(0, 10000, 1)[0])

# %% [markdown]
# # Helper functions
# 
# The functions below will help with input/output of the data.

# %%
# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs
# You should use these functions to convert your strings and read out the output of your networks

def encode_labels(labels, max_len=3):
  n = len(labels)
  length = len(labels[0])
  char_map = dict(zip(unique_characters, range(len(unique_characters))))
  one_hot = np.zeros([n, length, len(unique_characters)])
  for i, label in enumerate(labels):
      m = np.zeros([length, len(unique_characters)])
      for j, char in enumerate(label):
          m[j, char_map[char]] = 1
      one_hot[i] = m

  return one_hot


def decode_labels(labels):
    pred = np.argmax(labels, axis=2)
    predicted = [''.join([unique_characters[i] for i in j]) for j in pred]

    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(X_text_onehot.shape, y_text_onehot.shape)

# %% [markdown]
# ---
# ---
# 
# # I. Text-to-text RNN model
# 
# The following code showcases how Recurrent Neural Networks (RNNs) are built using Keras. Several new layers are going to be used:
# 
# 1. LSTM
# 2. TimeDistributed
# 3. RepeatVector
# 
# The code cell below explains each of these new components.
# 
# <img src="https://i.ibb.co/NY7FFTc/Screenshot-2023-11-10-at-09-27-25.png" alt="Screenshot-2023-11-10-at-09-27-25" border="0" width="500"></a>
# 

# %%
def build_text2text_model():

    # We start by initializing a sequential model
    text2text = tf.keras.Sequential()

    # "Encode" the input sequence using an RNN, producing an output of size 256.
    # In this case the size of our input vectors is [5, 13] as we have queries of length 5 and 13 unique characters. Each of these 5 elements in the query will be fed to the network one by one,
    # as shown in the image above (except with 5 elements).
    # Hint: In other applications, where your input sequences have a variable length (e.g. sentences), you would use input_shape=(None, unique_characters).
    text2text.add(LSTM(256, input_shape=(None, len(unique_characters))))

    # As the decoder RNN's input, repeatedly provide with the last output of RNN for each time step. Repeat 3 times as that's the maximum length of the output (e.g. '  1-99' = '-98')
    # when using 2-digit integers in queries. In other words, the RNN will always produce 3 characters as its output.
    text2text.add(RepeatVector(max_answer_length))

    # By setting return_sequences to True, return not only the last output but all the outputs so far in the form of (num_samples, timesteps, output_dim). This is necessary as TimeDistributed in the below expects
    # the first dimension to be the timesteps.
    text2text.add(LSTM(256, return_sequences=True))

    # Apply a dense layer to the every temporal slice of an input. For each of step of the output sequence, decide which character should be chosen.
    text2text.add(TimeDistributed(Dense(len(unique_characters), activation='softmax')))

    # Next we compile the model using categorical crossentropy as our loss function.
    text2text.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    text2text.summary()

    return text2text

# %%
## Your code (look at the assignment description for your tasks for text-to-text model):
## Your first task is to fit the text2text model using X_text and y_text
text2text = build_text2text_model()

X_train_tt, X_test_tt, Y_train_tt, Y_test_tt = train_test_split(X_text_onehot, y_text_onehot, test_size=0.5, random_state=42)


history_tt = text2text.fit(
    X_train_tt, Y_train_tt,
    batch_size=32,
    epochs=20,
    validation_split=0.2
)

accuracy_tt = text2text.evaluate(X_test_tt, Y_test_tt)


print("test loss, test acc:", accuracy_tt)

# %%
def plot_history(history, title1, title2): 
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(title1)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(title2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()

# %%
plot_history(history_tt, 'Accuracy for 50% train 50% test split', 'Loss for 50% train 50% test split')

# %%
text2text = build_text2text_model()

X_train_tt, X_test_tt, Y_train_tt, Y_test_tt = train_test_split(X_text_onehot, y_text_onehot, test_size=0.75, random_state=42)


history_tt = text2text.fit(
    X_train_tt, Y_train_tt,
    batch_size=32,
    epochs=20,
    validation_split=0.2
)


accuracy_tt = text2text.evaluate(X_test_tt, Y_test_tt)

print("test loss, test acc:", accuracy_tt)

# %%
plot_history(history_tt, 'Accuracy for 25% train 75% test split', 'Loss for 25% train 75% test split')

# %%
text2text = build_text2text_model()


X_train_tt, X_test_tt, Y_train_tt, Y_test_tt = train_test_split(X_text_onehot, y_text_onehot, test_size=0.9, random_state=42)


history_tt = text2text.fit(
    X_train_tt, Y_train_tt,
    batch_size=32,
    epochs=20,
    validation_split=0.2
)


accuracy_tt = text2text.evaluate(X_test_tt, Y_test_tt)

print("test loss, test acc:", accuracy_tt)

# %%
plot_history(history_tt, 'Accuracy for 10% train 90% test split', 'Loss for 10% train 90% test split')

# %% [markdown]
# 
# ---
# ---
# 
# # I. Image to text RNN Model
# 
# Hint: There are two ways of building the encoder for such a model - again by using the regular LSTM cells (with flattened images as input vectors) or recurrect convolutional layers [ConvLSTM2D](https://keras.io/api/layers/recurrent_layers/conv_lstm2d/).
# 
# The goal here is to use **X_img** as inputs and **y_text** as outputs.

# %%
def build_img2text_model_1():
    cnn = tf.keras.Sequential()

    cnn.add(Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)))
    cnn.add(MaxPooling2D((2,2)))
    cnn.add(Flatten())

    model = tf.keras.Sequential()
    model.add(TimeDistributed(cnn, input_shape=(5, 28, 28, 1)))
    model.add(LSTM(256))
    model.add(RepeatVector(max_answer_length))
    model.add(LSTM(256, return_sequences=True))
    model.add(TimeDistributed(Dense(len(unique_characters), activation='softmax')))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    return model

# %%
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

# %%
X_train_it, X_test_it, Y_train_it, Y_test_it = train_test_split(X_img, y_text_onehot, test_size=0.2, random_state=42)

# %%
img2text = build_img2text_model_1()
img2text.summary()

history_it = img2text.fit(
    X_train_it, Y_train_it,
    batch_size=32,
    epochs=40,
    validation_split=0.2,
    callbacks=[early_stop]
)
y_pred_it = img2text.evaluate(X_test_it, Y_test_it)

print("test loss, test acc:", y_pred_it)

# %%
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history_it.history['accuracy'], label='Train Accuracy')
plt.plot(history_it.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_it.history['loss'], label='Train Loss')
plt.plot(history_it.history['val_loss'], label='Validation Loss')
plt.title('Model Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

# %% [markdown]
# ---
# ---
# 
# # III. Text to image RNN Model
# 
# Hint: to make this model work really well you could use deconvolutional layers in your decoder (you might need to look up ***Conv2DTranspose*** layer). However, regular vector-based decoder will work as well.
# 
# The goal here is to use **X_text** as inputs and **y_img** as outputs.

# %%
# separating the text digits --> label of cnn
label_map = {str(d): d for d in range(10)}
label_map['-'] = 10
label_map[' '] = 11

def separate_labels(labels_set, label_map = label_map):
    separated_labels = []
    for s in labels_set:
        for char in s:
            separated_labels.append(label_map[char])
    separated_labels = np.array(separated_labels)

    return separated_labels

# %%
# helper funtion for plotting
def display_digits(y_pred, y_true, query_set):
    for i in range(len(y_pred)):
        plt.figure(figsize=(8,4))
        
        for t in range(3):
            # predicted
            plt.subplot(2, 3, t+1)
            plt.imshow(y_pred[i, t], cmap='gray')
            plt.title(f"Pred {t}")
            plt.axis('off')

            # true label
            plt.subplot(2, 3, t+1 + 3)
            plt.imshow(y_true[i, t], cmap='gray')
            plt.title(f"True {t}")
            plt.axis('off')

        plt.suptitle(f"Query: '{query_set[i]}'")
        plt.tight_layout()
        plt.show()

# %%
# train and test split
indices = np.arange(len(X_text_onehot))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

X_train_ti = X_text_onehot[train_idx]
X_test_ti  = X_text_onehot[test_idx]
y_train_ti = y_img[train_idx]
y_test_ti  = y_img[test_idx]
y_test_labels_ti = y_text[test_idx]
y_train_labels_ti = y_text[train_idx]

# %%
# Model with regular vector-based decoder
def build_text2img_model():
    text2img = tf.keras.Sequential([
        tf.keras.Input(shape=(None, len(unique_characters))),
        LSTM(256),
        RepeatVector(max_answer_length),
        LSTM(256, return_sequences=True),
        TimeDistributed(Dense(28*28, activation='sigmoid')),
        TimeDistributed(Reshape((28, 28)))
    ])

    text2img.compile(loss='binary_crossentropy', optimizer='adam')
    text2img.summary()

    return text2img

# %%
text2img = build_text2img_model()
history_t2i = text2img.fit(X_train_ti, 
                           y_train_ti,
                           validation_split=0.2,
                           epochs=40)

# %%
# Predict first 5 test images
y_pred_img_reg = text2img.predict(X_test_ti[:5])
y_true_reg = y_test_ti[:5]
query_set_reg = X_text[test_idx[:5]]

display_digits(y_pred_img_reg, y_true_reg, query_set_reg)

# %%
def build_text2img_model_conv(): 
    text2img_conv = tf.keras.Sequential([
        # encoder
        LSTM(512,input_shape=(None, len(unique_characters))),
        # encoded vector 
        RepeatVector(max_answer_length),
                     
        # decoder 
        LSTM(512, return_sequences=True),
        
        BatchNormalization(), 
                                    
        # transposed convolutions
        # feature expansion 
        TimeDistributed(Dense(7*7*128, use_bias=True)), 
        TimeDistributed(BatchNormalization()),
        Activation(tf.keras.activations.leaky_relu),

        TimeDistributed(Reshape((7, 7, 128))),  
        
        # upsampling 1 -> 7x7 to 14x14
        TimeDistributed(Conv2DTranspose(128, (3,3), strides=2, padding='same', use_bias=True)), 
        TimeDistributed(BatchNormalization()), 
        Activation(tf.keras.activations.leaky_relu),
                                
        # convolution layer   
        TimeDistributed(Conv2D(64, (3,3), strides=1, padding='same')), 
        Activation(tf.keras.activations.leaky_relu),
        
        
        # upsampling 2 -> 14x14 to 28x28
        TimeDistributed(Conv2DTranspose(32, (3,3), strides=2, padding='same')), 
        TimeDistributed(BatchNormalization()), 
        Activation(tf.keras.activations.leaky_relu),
         
        # convolution layer -- output layer
        TimeDistributed(Conv2D(1, (3,3), strides=1, padding='same', activation='sigmoid'))]) 

    text2img_conv.compile(loss='binary_crossentropy', optimizer='adam') 
    text2img_conv.summary() 
    return text2img_conv 

# %%
text2img_conv = build_text2img_model_conv() 
history_t2i_conv = text2img_conv.fit(X_train_ti, 
                                y_train_ti, 
                                validation_split = 0.2, 
                                epochs = 40)

# %%
y_pred_img_conv = text2img_conv.predict(X_test_ti[:5])
y_true_conv = y_test_ti[:5]
query_set_conv = X_text[test_idx[:5]]

display_digits(y_pred_img_conv, y_true_conv, query_set_conv)

# %%
# cnn classifier for evaluating generated digits
def build_digit_cnn_classifier():
    cnn = tf.keras.Sequential([
        tf.keras.layers.Input(shape=[28, 28, 1]),
        tf.keras.layers.Conv2D(64, 7, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        
        tf.keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        # "0123456789- "
        tf.keras.layers.Dense(12, activation="softmax")
    ])
    cnn.compile(loss="sparse_categorical_crossentropy",
                      optimizer="adam",
                      metrics=["accuracy"])
    
    return cnn

# %%
separated_y_train_t2i = separate_labels(y_text)

# separating the image digits --> features of cnn
y_img_separated = y_img.reshape(-1,28,28,1)

# separating the image digits --> to be used with prediction
separated_y_test_t2i = separate_labels(y_test_labels_ti)

X_train_CNN, X_test_CNN, y_train_CNN, y_test_CNN, = train_test_split(y_img_separated, separated_y_train_t2i, test_size=0.2)

# %%
# build and train cnn
cnn_model = build_digit_cnn_classifier()

history = cnn_model.fit(X_train_CNN, 
                        y_train_CNN, 
                        epochs=20,
                        validation_split=0.2)

# %%
# prediction == generation
y_pred_img_reg = text2img.predict(X_test_ti)

# separating predicted digits
generated_images_reg = y_pred_img_reg.reshape(-1, 28, 28, 1)

# cnn prediction
digit_preds_reg = cnn_model.predict(generated_images_reg)
digit_preds_reg = np.argmax(digit_preds_reg, axis=1)

# %%
# prediction == generation
y_pred_img_conv = text2img_conv.predict(X_test_ti)

# separating predicted digits
generated_images_conv = y_pred_img_conv.reshape(-1, 28, 28, 1)
# cnn prediction
digit_preds_conv = cnn_model.predict(generated_images_conv)
digit_preds_conv = np.argmax(digit_preds_conv, axis=1)

# %%
from sklearn.metrics import confusion_matrix, classification_report

# %%
report_reg = classification_report(separated_y_test_t2i, digit_preds_reg)
report_conv = classification_report(separated_y_test_t2i, digit_preds_conv)
print("Classification Report for Dense Decoder:")
print(report_reg)
print("Classification Report for ConvTranspose Decoder:")
print(report_conv)

# %%
import seaborn as sns
# helper function - display confusion matrix heatmap
def display_comparison_heapmaps(cm1, cm2, cm1_title, cm2_title):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    labels = [str(i) for i in range(10)] + ['-', ' ']

    # --- Model 1: Dense decoder ---
    sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title(cm1_title)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # --- Model 2: ConvTranspose decoder ---
    sns.heatmap(cm2, annot=True, fmt='d', cmap='Purples',
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title(cm2_title)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.show()

# %%
# Compute confusion matrices
cm_reg  = confusion_matrix(separated_y_test_t2i, digit_preds_reg)
cm_conv = confusion_matrix(separated_y_test_t2i, digit_preds_conv)

display_comparison_heapmaps(cm_reg,cm_conv,'Confusion Matrix — Dense Decoder (Vector-based)', 'Confusion Matrix — ConvTranspose Decoder')

# %% [markdown]
# ---
# ---
# 
# # IV. Additional LSTM layers
# 
# Try adding additional LSTM layers to your encoder networks and see how the performance of your
#  models changes. Try to explain these performance differences in the context of the mistakes that
#  your network was making before. Tip: you should add a flag ”return sequences=True” to the first
#  recurrent layer of your network.

# %% [markdown]
# ## I. Text to Text Model Extended

# %%
def build_text2text_model_extended():
    text2text = tf.keras.Sequential()

    text2text.add(LSTM(256, input_shape=(None, len(unique_characters)), return_sequences=True))
    text2text.add(LSTM(256, return_sequences=True))
    text2text.add(LSTM(256, return_sequences=True))
    text2text.add(LSTM(256))

    text2text.add(RepeatVector(max_answer_length))

    text2text.add(LSTM(256, return_sequences=True))
    text2text.add(LSTM(256, return_sequences=True))
    text2text.add(LSTM(256, return_sequences=True))
    text2text.add(LSTM(256, return_sequences=True))

    text2text.add(TimeDistributed(Dense(len(unique_characters), activation='softmax')))

    text2text.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    text2text.summary()

    return text2text

# %%
text2text_extended = build_text2text_model_extended()

# %%
X_train_tt, X_test_tt, Y_train_tt, Y_test_tt = train_test_split(X_text_onehot, y_text_onehot, test_size=0.5, random_state=42)

# %%
history_t2t_extended = text2text_extended.fit(X_train_tt, 
                                Y_train_tt, 
                                validation_split = 0.2, 
                                epochs = 20)

# %%
y_pred_tt_extended = decode_labels(text2text_extended.predict(X_test_tt))
separated_pred_tt_extended = separate_labels(y_pred_tt_extended)

y_pred_tt = decode_labels(text2text.predict(X_test_tt))
separated_pred_tt = separate_labels(y_pred_tt)

Y_test_tt = decode_labels(Y_test_tt)
separated_test_tt = separate_labels(Y_test_tt)


title_t2t = "Baseline Text to Text Model"
title_t2t_extended =  "Extended Text to Text Model"

report_t2t = classification_report(separated_test_tt, separated_pred_tt)
print("Classification Report for",title_t2t)
print(report_t2t)
report_t2t_extended = classification_report(separated_test_tt, separated_pred_tt_extended)
print("Classification Report for",title_t2t_extended)
print(report_t2t_extended)

# %%
cm_t2t = confusion_matrix(separated_test_tt, separated_pred_tt)
cm_t2t_extended = confusion_matrix(separated_test_tt, separated_pred_tt_extended)
display_comparison_heapmaps(cm_t2t, cm_t2t_extended, title_t2t, title_t2t_extended)

# %% [markdown]
# ## II. Image to Text Model Extended

# %%
def build_img2text_model_1_extended():
    cnn = tf.keras.Sequential()

    cnn.add(Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)))
    cnn.add(MaxPooling2D((2,2)))
    cnn.add(Flatten())

    model = tf.keras.Sequential()
    model.add(TimeDistributed(cnn, input_shape=(5, 28, 28, 1)))

    model.add(LSTM(256, return_sequences=True))
    model.add(LSTM(256, return_sequences=True))
    model.add(LSTM(256))
    model.add(RepeatVector(max_answer_length))
    model.add(LSTM(256, return_sequences=True))
    model.add(LSTM(256, return_sequences=True))
    model.add(LSTM(256, return_sequences=True))

    model.add(TimeDistributed(Dense(len(unique_characters), activation='softmax')))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    
    return model

# %%
img2text_extended = build_img2text_model_1_extended()

# %%
X_train_it, X_test_it, Y_train_it, Y_test_it = train_test_split(X_img, y_text_onehot, test_size=0.2, random_state=42)

# %%
history_i2t_extended = img2text_extended.fit(
    X_train_it, Y_train_it,
    batch_size=32,
    epochs=40,
    validation_split=0.2,
    callbacks=[early_stop]
)

# %%
y_pred_it_extended = decode_labels(img2text_extended.predict(X_test_it))
separated_pred_it_extended = separate_labels(y_pred_it_extended)

y_pred_it = decode_labels(img2text.predict(X_test_it))
separated_pred_it = separate_labels(y_pred_it)

Y_test_it = decode_labels(Y_test_it)
separated_test_it = separate_labels(Y_test_it)


title_i2t = "Baseline Image to Text Model"
title_i2t_extended =  "Extended Image to Text Model"

report_i2t = classification_report(separated_test_it, separated_pred_it)
print("Classification Report for",title_i2t)
print(report_i2t)
report_i2t_extended = classification_report(separated_test_it, separated_pred_it_extended)
print("Classification Report for",title_i2t_extended)
print(report_i2t_extended)

# %%
cm_i2t = confusion_matrix(separated_test_it, separated_pred_it)
cm_i2t_extended = confusion_matrix(separated_test_it, separated_pred_it_extended)
display_comparison_heapmaps(cm_i2t, cm_i2t_extended, title_i2t, title_i2t_extended)

# %% [markdown]
# ## III.Text to Image Model Extended

# %%
def build_text2img_model_conv_extended(): 
    text2img_conv = tf.keras.Sequential([
        tf.keras.Input(shape=(5, len(unique_characters))),
        # encoder
        # in - (batch, 5, 13)
        # out - (batch, 5, 512)
        LSTM(512, return_sequences=True),
        # in - (batch, 5, 512)
        # out - (batch, 512)
        LSTM(512, return_sequences=True),
        # LSTM(512, return_sequences=True),
        LSTM(512),
        
        # encoded vector 
        RepeatVector(max_answer_length),
                     
        # decoder 
        # LSTM(512, return_sequences=True),
        LSTM(512, return_sequences=True),
        LSTM(512, return_sequences=True),
        LSTM(512, return_sequences=True),
        
        BatchNormalization(), 
                                        
        # transposed convolutions
        # feature expansion 
        TimeDistributed(Dense(7*7*128, use_bias=True)), 
        TimeDistributed(BatchNormalization()),
        Activation(tf.keras.activations.leaky_relu),

        TimeDistributed(Reshape((7, 7, 128))),  
        
        # upsampling 1 -> 7x7 to 14x14
        TimeDistributed(Conv2DTranspose(128, (3,3), strides=2, padding='same', use_bias=True)), 
        TimeDistributed(BatchNormalization()), 
        Activation(tf.keras.activations.leaky_relu),
                                
        
        # convolution layer   
        TimeDistributed(Conv2D(64, (3,3), strides=1, padding='same')), 
        Activation(tf.keras.activations.leaky_relu),
        
        
        # upsampling 2 -> 14x14 to 28x28
        TimeDistributed(Conv2DTranspose(32, (3,3), strides=2, padding='same')), 
        TimeDistributed(BatchNormalization()), 
        Activation(tf.keras.activations.leaky_relu),
        
        
        # convolution layer -- output layer
        TimeDistributed(Conv2D(1, (3,3), strides=1, padding='same', activation='sigmoid'))]) 

    text2img_conv.compile(loss='binary_crossentropy', optimizer='adam') 
    text2img_conv.summary() 
    return text2img_conv 

# %%
text2img_conv_extended = build_text2img_model_conv_extended()

# %%
history_t2i_conv_extended = text2img_conv_extended.fit(X_train_ti, 
                                y_train_ti, 
                                validation_split = 0.2, 
                                epochs = 40)

# %%
y_pred_img_conv_extended = text2img_conv_extended.predict(X_test_ti[:5])
y_true_conv_extended = y_test_ti[:5]
query_set_conv_extended = X_text[test_idx[:5]]

display_digits(y_pred_img_conv_extended, y_true_conv_extended, query_set_conv_extended)

# %%
# prediction == generation
y_pred_img_conv_extended = text2img_conv_extended.predict(X_test_ti)

# separating predicted digits
generated_images_conv_extended = y_pred_img_conv_extended.reshape(-1, 28, 28, 1)

# cnn prediction
digit_preds_conv_extended = cnn_model.predict(generated_images_conv_extended)
digit_preds_conv_extended = np.argmax(digit_preds_conv_extended, axis=1)

# %%
report_conv_extended = classification_report(separated_y_test_t2i, digit_preds_conv_extended)
print("Classification Report for Extended ConvTranspose Decoder:")
print(report_conv_extended)

# %%
cm_conv_extended = confusion_matrix(separated_y_test_t2i, digit_preds_conv_extended)
cm_conv = confusion_matrix(separated_y_test_t2i, digit_preds_conv)

display_comparison_heapmaps(cm_conv, cm_conv_extended, "Confusion Matrix ConvTranspose Decoder", "Confusion Matrix Extended ConvTranspose Decoder")


