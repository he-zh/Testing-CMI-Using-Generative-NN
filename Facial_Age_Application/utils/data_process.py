import torch
import numpy as np
import random
import os
import cv2
from PIL import Image
import matplotlib.pyplot as plt

def get_train_test_df_3_channel(df):
    train_df = df.loc[df['Type'] == 'Train']
    # images_path = '/root/.cache/kagglehub/datasets/abhikjha/utk-face-cropped/versions/1/utkcropped'
    images_path = '/home/zhhe/.cache/kagglehub/datasets/abhikjha/utk-face-cropped/versions/1/utkcropped'

    # Initialize lists to store images and ages
    images_train = []
    ages_train = []

    for i in range(len(train_df)):
        file_name = train_df.iloc[i]['File']
        age = train_df.iloc[i]['Age']
        # Construct the image path
        image_path = os.path.join(images_path, file_name)

        # Load the image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)  # Convert PIL Image to NumPy array
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = np.stack((image,)*3, axis=-1)
        images_train.append(image)
        ages_train.append(age)

    # Resize all images to a common size (e.g., 224x224 pixels)
    common_size = (224, 224)
    resized_images_train = [cv2.resize(image, common_size) for image in images_train]

    # Convert the resized images list into a numpy array
    images_train_array = np.array(resized_images_train)
    ages_train_array = np.array(ages_train)

    # Print the shape of the resulting numpy array
    print(f"Shape of the images train array: {images_train_array.shape}")
    print(f"Shape of the ages train array: {ages_train_array.shape}")

    test_df = df.loc[df['Type'] == 'Test']
    # Initialize lists to store images and ages
    images_test = []
    ages_test = []

    for i in range(len(test_df)):
        file_name = test_df.iloc[i]['File']
        age = test_df.iloc[i]['Age']
        # Construct the image path
        image_path = os.path.join(images_path, file_name)

        # Load the image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)  # Convert PIL Image to NumPy array
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = np.stack((image,)*3, axis=-1)
        images_test.append(image)
        ages_test.append(age)

    # Resize all images to a common size (e.g., 224x224 pixels)
    resized_images_test = [cv2.resize(image, common_size) for image in images_test]

    # Convert the resized images list into a numpy array
    images_test_array = np.array(resized_images_test)
    ages_test_array = np.array(ages_test)

    # Print the shape of the resulting numpy array
    print(f"Shape of the images test array: {images_test_array.shape}")
    print(f"Shape of the ages test array: {ages_test_array.shape}")

    return images_train_array, ages_train_array, images_test_array, ages_test_array


def get_train_test_df_1_channel(df):
    train_df = df.loc[df['Type'] == 'Train']
    images_path = '/home/zhhe/.cache/kagglehub/datasets/abhikjha/utk-face-cropped/versions/1/utkcropped'

    # Initialize lists to store images and ages
    images_train = []
    ages_train = []

    for i in range(len(train_df)):
        file_name = train_df.iloc[i]['File']
        age = train_df.iloc[i]['Age']
        # Construct the image path
        image_path = os.path.join(images_path, file_name)

        # Load the image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)  # Convert PIL Image to NumPy array
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # image = np.stack((image,)*3, axis=-1)
        images_train.append(image)
        ages_train.append(age)

    # Resize all images to a common size (e.g., 224x224 pixels)
    common_size = (224, 224)
    resized_images_train = [cv2.resize(image, common_size) for image in images_train]

    # Convert the resized images list into a numpy array
    images_train_array = np.array(resized_images_train)
    ages_train_array = np.array(ages_train)
    images_train_array = images_train_array.reshape(1000, 224, 224, 1)

    # Print the shape of the resulting numpy array
    print(f"Shape of the images train array: {images_train_array.shape}")
    print(f"Shape of the ages train array: {ages_train_array.shape}")

    test_df = df.loc[df['Type'] == 'Test']
    # Initialize lists to store images and ages
    images_test = []
    ages_test = []

    for i in range(len(test_df)):
        file_name = test_df.iloc[i]['File']
        age = test_df.iloc[i]['Age']
        # Construct the image path
        image_path = os.path.join(images_path, file_name)

        # Load the image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)  # Convert PIL Image to NumPy array
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # image = np.stack((image,)*3, axis=-1)
        images_test.append(image)
        ages_test.append(age)

    # Resize all images to a common size (e.g., 224x224 pixels)
    resized_images_test = [cv2.resize(image, common_size) for image in images_test]

    # Convert the resized images list into a numpy array
    images_test_array = np.array(resized_images_test)
    ages_test_array = np.array(ages_test)
    images_test_array = images_test_array.reshape(1000, 224, 224, 1)

    # Print the shape of the resulting numpy array
    print(f"Shape of the images test array: {images_test_array.shape}")
    print(f"Shape of the ages test array: {ages_test_array.shape}")

    return images_train_array, ages_train_array, images_test_array, ages_test_array



# Function to save images from tensor
def save_images_from_tensor(tensor, file_path):
    # Convert tensor to numpy array
    np_images = tensor.numpy()

    # Create a figure with a larger size
    plt.figure(figsize=(20, 10))  # Adjust the size as needed

    # Plot each image
    for i in range(np_images.shape[0]):
        image = np_images[i]
        image = image.transpose(1, 2, 0)  # Change shape from (1, 48, 48) to (48, 48, 1)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Uncomment if needed

        plt.subplot(4, 8, i + 1)
        plt.imshow(image, cmap='gray')  # Use 'gray' if the images are grayscale
        plt.axis('off')

    # Save the figure to a file
    plt.savefig(file_path)
    plt.close()



# Function to plot images from tensor
def plot_images_from_tensor(tensor):
    # Convert tensor to numpy array
    np_images = tensor.numpy()

    # Create a figure with a larger size
    plt.figure(figsize=(20, 10))  # Adjust the size as needed

    # Plot each image
    for i in range(np_images.shape[0]):
        image = np_images[i]
        image = image.transpose(1, 2, 0)  # Change shape from (1, 48, 48) to (48, 48, 1)
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Uncomment if needed

        plt.subplot(4, 8, i + 1)
        plt.imshow(image, cmap='gray')  # Use 'gray' if the images are grayscale
        plt.axis('off')

    plt.show()