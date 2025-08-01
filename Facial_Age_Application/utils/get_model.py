import torch
from torch import nn, optim
from torch.utils import data as Data
from torchvision import models
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch.distributions as TD
import numpy as np
import random
import os

from utils.get_stat import get_distance_matrix, find_loss_l
from utils.data_process import save_images_from_tensor

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_y_model(image_train_tensor, image_test_tensor, age_train_tensor, age_test_tensor, device='cuda', prefix=None, partition='mouth'):

    batch_size = 128

    train_data = Data.TensorDataset(image_train_tensor.to(device), age_train_tensor.to(device))
    train_loader = Data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True)

    test_data = Data.TensorDataset(image_test_tensor.to(device), age_test_tensor.to(device))
    test_loader = Data.DataLoader(dataset=test_data, batch_size=batch_size, shuffle=True)

    setup_seed(42)

    # Load pre-trained EfficientNet B0 model using the 'weights' parameter
    if 'RI' in prefix:
        model = models.efficientnet_b0(weights=None)
        # Use the pre-trained weights for ImageNet
        # model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    elif 'default' in prefix:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    else:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 1)
    # Move the model to the device after modifying the final layer
    model.to(device)

    import os
    if os.path.exists(f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth'):
        model.load_state_dict(torch.load(f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth'))
        print("Model loaded from existing file.{}".format(f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth'))
        return model
    else:
        # Modify the final layer to output a single value

        # criterion = nn.MSELoss()
        # Use nn.L1Loss for MAE
        criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

        # Define the learning rate scheduler
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=10, min_lr=1e-6)

        # Early stopping parameters
        early_stopping_patience = 25
        best_val_loss = float('inf')
        patience_counter = 0

        # Lists to store loss values for plotting
        train_losses = []
        val_losses = []

        # Training loop
        num_epochs = 300

        model.eval()  # Set the model back to training mode
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels.unsqueeze(1))
                running_loss += loss.item()

        # Calculate average training loss
        avg_train_loss = running_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels.unsqueeze(1))
                val_loss += loss.item()
        avg_val_loss = val_loss / len(test_loader)

        current_lr = scheduler.optimizer.param_groups[0]['lr']
        print(f'Epoch [{0}/{num_epochs}], Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}, Learning Rate: {current_lr:.6f}')

        # Save the best model initially
        torch.save(model.state_dict(), f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth')

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        model.train()
        setup_seed(42)
        for epoch in tqdm(range(num_epochs)):
            model.train()  # Set the model back to training mode
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels.unsqueeze(1))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            # Calculate average training loss
            avg_train_loss = running_loss / len(train_loader)

            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels.unsqueeze(1))
                    val_loss += loss.item()
            avg_val_loss = val_loss / len(test_loader)

            # Step the scheduler based on the Validation loss
            scheduler.step(avg_val_loss)

            # Check for early stopping and save the best model based on validation loss
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth')
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

            # Append losses for plotting
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            # Plotting the training and validation losses without showing the plot
            plt.figure(figsize=(10, 5))
            plt.plot(train_losses, label='Training Loss')
            plt.plot(val_losses, label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss vs Epochs')
            plt.legend()
            plt.savefig(f'Facial_Age_Application/{partition}/loss_vs_epoch.png')
            plt.close()  # Close the figure

            # Print the loss and learning rate every 5 epochs
            if (epoch + 1) % 5 == 0:
                current_lr = scheduler.optimizer.param_groups[0]['lr']
                print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}, Learning Rate: {current_lr:.6f}')

        # Load the best model after training is complete
        model.load_state_dict(torch.load(f'Facial_Age_Application/{partition}/best_y_model_{prefix}.pth'))
        print("Best model loaded with validation loss:", best_val_loss)



        # file_path = f'./best_model{prefix}.pth'

        # # Check if the file exists before deleting
        # if os.path.exists(file_path):
        #     os.remove(file_path)
        #     print(f"{file_path} has been deleted.")
        # else:
        #     print(f"{file_path} does not exist.")

        return model


def sample_noise(sample_size, noise_dimension, noise_type, input_var, device='cuda'):

    if (noise_type == "normal"):
      noise_generator = TD.MultivariateNormal(
        torch.zeros(noise_dimension).to(device), input_var * torch.eye(noise_dimension).to(device))

      Z = noise_generator.sample((sample_size,))
    if (noise_type == "unif"):
      Z = torch.rand(sample_size, noise_dimension)
    if (noise_type == "Cauchy"):
      Z = TD.Cauchy(torch.tensor([0.0]), torch.tensor([1.0])).sample((sample_size, noise_dimension)).squeeze(2)

    return Z



class Reshape(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.shape = args

    def forward(self, x):
        return x.view(self.shape)



# Define the Trim class
class Trim(nn.Module):
    def __init__(self, width, height):
        super().__init__()
        self.width = width
        self.height = height

    def forward(self, x):
        return x[:, :, :self.height, :self.width]

class Conv2dResize(nn.Module):
    def __init__(self, region_height, region_width):
        super(Conv2dResize, self).__init__()
        self.region_height = region_height
        self.region_width = region_width
        self.conv = nn.Conv2d(1, 1, kernel_size=3, stride=2, padding=1)  # Example parameters

    def forward(self, x):
        x = self.conv(x)
        x = nn.functional.interpolate(x, size=(self.region_height, self.region_width), mode='bilinear', align_corners=False)
        return x

class Model(nn.Module):
    def __init__(self, noise_dim=50, regions=None):
        super(Model, self).__init__()
        self.noise_dim = noise_dim

        self.region1 = regions[0]
        self.region1_height = self.region1[1] - self.region1[0]
        self.region1_width = self.region1[3] - self.region1[2]


        self.fc_noise = nn.Sequential(
            nn.Linear(self.noise_dim, 224*224),
            nn.ReLU(inplace=True)
        )

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(2, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),  # (4 * 224 * 224) to (128 * 224 * 224)
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            # nn.AvgPool2d(4),  # Downsample to (128 * 12 * 12)
            # nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),  # Upsample back to (128 * 224 * 224)
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True)
        )
        # self.enc2 = nn.Sequential(
        #     nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),# (128 * 224 * 224) to (256 * 224 * 224)
        #     nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        #     # nn.AvgPool2d(4),  # Downsample to (256 * 112 * 112)
        #     # nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),  # Upsample back to (256 * 224 * 224)
        #     nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True)
        # )

        self.final_conv2 = nn.Sequential(nn.Conv2d(128, 1, kernel_size=3, padding=1), nn.Sigmoid()) # (128 * 224 * 224) to (3 * 224 * 224)


    def forward(self, x, noise):
        noise = self.fc_noise(noise)
        noise = noise.view(-1, 1, 224, 224)
        x = torch.cat((x, noise), dim=1) # it should be (4 * 224 * 224)
        # Encoder
        enc1 = self.enc1(x)
        # enc2 = self.enc2(enc1)

        final_output2 = self.final_conv2(enc1)
        return final_output2

    def get_full_image_old(self, x, noise):
        x_temp = x.clone()
        output = self.forward(x_temp, noise)
        return output

    def get_full_image(self, x, noise):
        x_temp = x.clone()
        output = self.forward(x_temp, noise)
        x_temp[:,:,self.region1[0]:self.region1[1],self.region1[2]:self.region1[3]] = output[:,:,self.region1[0]:self.region1[1],self.region1[2]:self.region1[3]]
        return x_temp



def get_test_loss_train_x(z_train, z_test, x_train, x_test, param, regions=None, prefix=None, partition='mouth'):


    set_seed = param['set_seed']
    noise_dimension = param['noise_dimension']
    noise_type = param['noise_type']
    input_var = param['input_var']
    lambda_3 = param['lambda_3']
    wgt_decay = param['wgt_decay']
    G_lr = param['G_lr']

    setup_seed(set_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Loading a Pretrained ResNet-18 Model:
    model = Model(noise_dim=noise_dimension, regions=regions).to(device)

    if os.path.exists(f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth'):
        model.load_state_dict(torch.load(f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth', weights_only=False))
        print("Model loaded from existing file.{}".format(f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth'))
        return model
    else:
        optimizer = optim.Adam(model.parameters(), lr=G_lr, weight_decay=wgt_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=10, min_lr=1e-6)

        N = z_train.shape[0]

        z_temp = z_train.clone().reshape(N, -1).to(device)
        z_temp = z_temp.detach()
        w_mx = get_distance_matrix(z_temp, z_temp)
        sigma_z_l = torch.median(w_mx).item()


        x_sub_all_temp = x_train.clone().reshape(N, -1).to(device)

        x_sub_all_temp = x_sub_all_temp.detach()
        u_mx = get_distance_matrix(x_sub_all_temp, x_sub_all_temp)
        sigma_x_l = torch.median(u_mx).item()

        print("sigma_z_l: ", sigma_z_l, "sigma_x_l: ", sigma_x_l)

        M_train = 10
        batch_size = 16
        epochs_num = 300 # 300

        train_data = Data.TensorDataset(z_train.to(device), x_train.to(device))
        train_loader = Data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True)

        test_data = Data.TensorDataset(z_test.to(device), x_test.to(device))
        test_loader = Data.DataLoader(dataset=test_data, batch_size=batch_size, shuffle=True)

        # Early stopping parameters
        early_stopping_patience = 25
        best_val_loss = float('inf')
        patience_counter = 0

        # Lists to store loss values for plotting
        train_losses = []
        val_losses = []

        # eval
        total_test_loss = 0.0
        batch_count = 0

        model.eval()
        with torch.no_grad():
            for batch_z, batch_x in test_loader:
                batch_size = batch_z.shape[0]

                batch_x_sub = batch_x.clone()

                X_real = batch_x_sub

                repeat_dims = (M_train, 1, 1, 1)
                Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

                Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

                output1= model(Z_real_repeat.to(device), Noise_fake.to(device))
                output1 = output1.reshape(M_train, batch_size, output1.shape[1], output1.shape[2], output1.shape[3]).swapaxes(0, 1)

                X_fake = output1.reshape(batch_size, M_train, -1).to(device)
                X_real = X_real.reshape(batch_size, -1).to(device)
                Z_real = batch_z.reshape(batch_size, -1).to(device)

                mmd_l_test_loss = find_loss_l(X_real, X_fake, Z_real, sigma_z_l, sigma_x_l, M_train, device=device)
                total_test_loss = total_test_loss +  mmd_l_test_loss.item()

        avg_val_loss = total_test_loss / len(test_loader)

        total_train_loss = 0.0
        batch_count = 0

        model.eval()
        with torch.no_grad():
            for batch_z, batch_x in train_loader:
                batch_size = batch_z.shape[0]

                batch_x_sub = batch_x.clone()

                X_real = batch_x_sub

                repeat_dims = (M_train, 1, 1, 1)
                Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

                Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

                output1= model(Z_real_repeat.to(device), Noise_fake.to(device))
                output1 = output1.reshape(M_train, batch_size, output1.shape[1], output1.shape[2], output1.shape[3]).swapaxes(0, 1)

                X_fake = output1.reshape(batch_size, M_train, -1).to(device)
                X_real = X_real.reshape(batch_size, -1).to(device)
                Z_real = batch_z.reshape(batch_size, -1).to(device)

                mmd_l_train_loss = find_loss_l(X_real, X_fake, Z_real, sigma_z_l, sigma_x_l, M_train, device=device)
                total_train_loss = total_train_loss +  mmd_l_train_loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        current_lr = scheduler.optimizer.param_groups[0]['lr']
        print(f'Epoch [{0}/{epochs_num}], Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}, Learning Rate: {current_lr:.6f}')

        # Save the best model initially
        torch.save(model.state_dict(), f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth')

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)


        for epoch in tqdm(range(epochs_num)):
            model.train()
            total_train_loss = 0.0
            batch_count = 0
            for batch_z, batch_x in train_loader:
                batch_size = batch_z.shape[0]

                batch_x_sub = batch_x.clone()

                X_real = batch_x_sub

                repeat_dims = (M_train, 1, 1, 1)
                Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

                Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var , device=device).to(device)

                output1= model(Z_real_repeat.to(device), Noise_fake.to(device))
                output1 = output1.reshape(M_train, batch_size, output1.shape[1], output1.shape[2], output1.shape[3]).swapaxes(0, 1)

                X_fake = output1.reshape(batch_size, M_train, -1).to(device)
                X_real = X_real.reshape(batch_size, -1).to(device)
                Z_real = batch_z.reshape(batch_size, -1).to(device)

                # Generator step
                g_zx_error = None
                optimizer.zero_grad()

                # l1_regularization = 0

                # for param in model.parameters():
                #     l1_regularization += torch.linalg.vector_norm(param, ord = 1)

                g_zx_error = find_loss_l(X_real, X_fake, Z_real, sigma_z_l, sigma_x_l, M_train, device=device) # +  lambda_3 * l1_regularization

                g_zx_error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                total_train_loss = total_train_loss +   g_zx_error.item()

            avg_train_loss = total_train_loss / len(train_loader)


            total_loss = 0.0
            model.eval()
            with torch.no_grad():
                for batch_z, batch_x in test_loader:
                    batch_size = batch_z.shape[0]

                    batch_x_sub = batch_x.clone()

                    X_real = batch_x_sub

                    repeat_dims = (M_train, 1, 1, 1)
                    Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

                    Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

                    output1= model(Z_real_repeat.to(device), Noise_fake.to(device))
                    output1 = output1.reshape(M_train, batch_size, output1.shape[1], output1.shape[2], output1.shape[3]).swapaxes(0, 1)

                    X_fake = output1.reshape(batch_size, M_train, -1).to(device)
                    X_real = X_real.reshape(batch_size, -1).to(device)
                    Z_real = batch_z.reshape(batch_size, -1).to(device)

                    mmd_l_test_loss = find_loss_l(X_real, X_fake, Z_real, sigma_z_l, sigma_x_l, M_train, device=device)
                    total_loss = total_loss +  mmd_l_test_loss.item()

            avg_val_loss = total_loss / len(test_loader)


            # Step the scheduler based on the Validation loss
            scheduler.step(avg_val_loss)

            # Check for early stopping and save the best model based on validation loss
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth')
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

            # Append losses for plotting
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            # Plotting the training and validation losses without showing the plot
            plt.figure(figsize=(10, 5))
            plt.plot(train_losses, label='Training Loss')
            plt.plot(val_losses, label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss vs Epochs')
            plt.legend()
            plt.savefig(f'Facial_Age_Application/{partition}/loss_vs_epoch.png')
            plt.close()  # Close the figure

            if (epoch + 1) % 5 == 0:

                # eval
                total_loss = 0.0
                model.eval()
                with torch.no_grad():
                    for batch_z, batch_x in test_loader:
                        batch_size = batch_z.shape[0]

                        batch_x_sub = batch_x.clone()

                        X_real = batch_x_sub

                        repeat_dims = (M_train, 1, 1, 1)
                        Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

                        Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

                        output1= model(Z_real_repeat.to(device), Noise_fake.to(device))
                        output1 = output1.reshape(M_train, batch_size, output1.shape[1], output1.shape[2], output1.shape[3]).swapaxes(0, 1)

                        X_fake = output1.reshape(batch_size, M_train, -1).to(device)
                        X_real = X_real.reshape(batch_size, -1).to(device)
                        Z_real = batch_z.reshape(batch_size, -1).to(device)

                        mmd_l_test_loss = find_loss_l(X_real, X_fake, Z_real, sigma_z_l, sigma_x_l, M_train, device=device)
                        total_loss = total_loss +  mmd_l_test_loss.item()

                avg_val_loss = total_loss / len(test_loader)

                current_lr = scheduler.optimizer.param_groups[0]['lr']
                print(f'Epoch [{epoch + 1}/{epochs_num}], Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}, Learning Rate: {current_lr:.6f}')
                # To see the image during the training process

                z_demo = z_test[:32,:,:,:].clone()
                x_demo = x_test[:32,:,:,:].clone()


                Noise_fake = sample_noise(z_demo.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

                model.eval()
                with torch.no_grad():
                    z_demo_temp = model.get_full_image(z_demo.to(device), Noise_fake.to(device))


                save_images_from_tensor(z_demo_temp.cpu().detach(), f'./Facial_Age_Application/{partition}/generated_image.jpg')
                save_images_from_tensor(x_demo.cpu().detach(), f'./Facial_Age_Application/{partition}/original_image.jpg')
                save_images_from_tensor(z_demo.cpu().detach(), f'./Facial_Age_Application/{partition}/covered_image.jpg')

        # Load the best model after training is complete
        model.load_state_dict(torch.load(f'Facial_Age_Application/{partition}/best_x_model_{prefix}.pth', weights_only=False))
        print("Best model loaded with validation loss:", best_val_loss)

        # import os

        # file_path = f'./best_x_model_{prefix}.pth'

        # # Check if the file exists before deleting
        # if os.path.exists(file_path):
        #     os.remove(file_path)
        #     print(f"{file_path} has been deleted.")
        # else:
        #     print(f"{file_path} does not exist.")

        return model
