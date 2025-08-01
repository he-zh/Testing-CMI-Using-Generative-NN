
# %%
import torch
import numpy as np
import random
import argparse
import pandas as pd
from tqdm import tqdm
import torch.utils.data as Data
import os

from utils.data_process import get_train_test_df_1_channel, get_train_test_df_3_channel
from utils.get_model import get_y_model
from utils.get_stat import get_p_value_stat_g, get_distance_matrix
from utils.get_model import get_test_loss_train_x, sample_noise

# %%

# Top Left: images_sub_reshape[:,:,0:20,0:20] = 0
# Eyes: images_sub_reshape[:,:,30:100,20:200] = 0
# Mouth: images_sub_reshape[:,:,130:210,20:200] = 0
# Nose: images_sub_reshape[:,:,100:140,85:140] = 0
# Face: images_sub_reshape[:,:,:200,:] = 0

regions_dict = {
    'top_left': (0, 20, 0, 20), # Top Left
    'eyes': (30, 100, 20, 200), # Eyes
    'mouth': (130, 210, 20, 200), # Mouth
    'nose': (100, 140, 85, 140), # Nose
    'face': (0, 200, 0, 224) # Face
}

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--partition',
        type=str,
        choices=regions_dict.keys(),
        default='top_left',
        help="Which region to crop: " + ", ".join(regions_dict.keys()),
    )
    parser.add_argument(
        '--file_path',
        type=str,
        default  = 'Facial_Age_Application/DATA_CSV/utk_face_cropped_Sample_01.csv', # ..._Sample_01.csv to ..._Sample_10.csv
        help= "Path to the CSV file containing the dataset information"
    )

    args = parser.parse_args()
    partition = args.partition
    file_path = args.file_path

    height_1, height_2, width_1, width_2 = regions_dict[partition]
    print(f"Cropping region `{partition}`: "
          f"h=[{height_1},{height_2}], w=[{width_1},{width_2}]")

    # %%
    # From https://www.kaggle.com/datasets/abhikjha/utk-face-cropped/data

    # Replace 'your_file.csv' with the path to your CSV file
    df = pd.read_csv(file_path)

    # Display the first few rows of the DataFrame
    print(df.head())


    # Download latest version
    if os.path.exists(file_path):
        print(f"File {file_path} already exists.")
    else:
        import kagglehub
        print(f"Downloading file {file_path}...")
        # Uncomment the next line to download the dataset from Kaggle
        kagglehub.dataset_download("abhikjha/utk-face-cropped", file_name=file_path)
        print(f"File {file_path} downloaded successfully.")





    # %%
    images_train_array, ages_train_array, images_test_array, ages_test_array = get_train_test_df_3_channel(df)

    # ages_sub = np.concatenate((ages_train_array, ages_test_array), axis=0)
    # images_sub = np.concatenate((images_train_array, images_test_array), axis=0)/ 255

    # Print the shape of the resulting numpy array
    # print(f"Shape of the images array: {images_sub.shape}")
    # print(f"Shape of the ages array: {ages_sub.shape}")

    images_train_array, images_test_array = images_train_array / 255, images_test_array / 255

    c_images_train_array = np.transpose(np.transpose(images_train_array, (0, 3, 2, 1)), (0, 1, 3, 2))
    c_images_test_array = np.transpose(np.transpose(images_test_array, (0, 3, 2, 1)), (0, 1, 3, 2))
    print(f"Shape of the images_sub_reshape array: {c_images_train_array.shape}")
    print(f"Shape of the images_test_array array: {c_images_test_array.shape}")

    c_images_train_array[:,:,height_1:height_2,width_1:width_2] = 0
    c_images_test_array[:,:,height_1:height_2,width_1:width_2] = 0


    # %%

    c_image_train_tensor = torch.tensor(c_images_train_array, dtype=torch.float32)
    c_image_test_tensor = torch.tensor(c_images_test_array, dtype=torch.float32)
    age_train_tensor = torch.tensor(ages_train_array, dtype=torch.float32)
    age_test_tensor = torch.tensor(ages_test_array, dtype=torch.float32)

    print(c_image_train_tensor.shape)  # Should print torch.Size([8212, 3, 224, 224])
    print(c_image_test_tensor.shape)   # Should print torch.Size([8213, 3, 224, 224])
    print(age_train_tensor.shape)    # Should print torch.Size([8212])
    print(age_test_tensor.shape)     # Should print torch.Size([8213])

    # %%
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # %%
    model_y_k1 = get_y_model(image_train_tensor=c_image_train_tensor, image_test_tensor=c_image_test_tensor, age_train_tensor=age_train_tensor, age_test_tensor=age_test_tensor,
                            device=device, prefix='k1-random', partition=partition)

    # %%
    model_y_k2 = get_y_model(image_train_tensor=c_image_test_tensor, image_test_tensor=c_image_train_tensor, age_train_tensor=age_test_tensor, age_test_tensor=age_train_tensor,
                            device=device, prefix='k2-random', partition=partition)

    # %%
    images_train_array, ages_train_array, images_test_array, ages_test_array = get_train_test_df_1_channel(df)

    images_train_array, images_test_array = (images_train_array/255), (images_test_array/255)

    images_train_array = np.transpose(np.transpose(images_train_array, (0, 3, 2, 1)), (0, 1, 3, 2))
    images_test_array = np.transpose(np.transpose(images_test_array, (0, 3, 2, 1)), (0, 1, 3, 2))

    print(f"Shape of the images_train_array array: {images_train_array.shape}")
    print(f"Shape of the images_test_array array: {images_test_array.shape}")

    images_train_array_covered = images_train_array.copy()
    images_test_array_covered = images_test_array.copy()

    images_train_array_covered[:,:,height_1:height_2,width_1:width_2] = 0
    images_test_array_covered[:,:,height_1:height_2,width_1:width_2] = 0
    regions = [(height_1, height_2, width_1, width_2)]


    # %%

    # Convert the splits back to tensors
    image_train_tensor = torch.tensor(images_train_array, dtype=torch.float32)
    image_test_tensor = torch.tensor(images_test_array, dtype=torch.float32)
    image_train_covered_tensor = torch.tensor(images_train_array_covered, dtype=torch.float32)
    image_test_covered_tensor = torch.tensor(images_test_array_covered, dtype=torch.float32)

    print(image_train_tensor.shape)  # Should print torch.Size([8212, 3, 224, 224])
    print(image_test_tensor.shape)   # Should print torch.Size([8213, 3, 224, 224])
    print(image_train_covered_tensor.shape)    # Should print torch.Size([8212])
    print(image_test_covered_tensor.shape)     # Should print torch.Size([8213])



    # %%
    param = {
    "set_seed": 42,
    "noise_dimension": 50,
    "noise_type": "normal",
    "input_var": 1.0/10.0,
    "lambda_3": 0,
    "wgt_decay": 1e-05,
    "G_lr": 1e-3
    }

    model_x_k1 = get_test_loss_train_x(z_train=image_train_covered_tensor, z_test=image_test_covered_tensor, x_train=image_train_tensor, x_test=image_test_tensor, param=param, regions=regions,
                                    prefix='k1', partition=partition)

    # %%
    model_x_k2 = get_test_loss_train_x(z_train=image_test_covered_tensor, z_test=image_train_covered_tensor, x_train=image_test_tensor, x_test=image_train_tensor, param=param, regions=regions,
                                    prefix='k2', partition=partition)



    # %%
    setup_seed(42)

    noise_dimension = param['noise_dimension']
    noise_type = param['noise_type']
    input_var = param['input_var']

    # %%
    x_train, x_test, z_train, z_test = image_train_tensor, image_test_tensor, image_train_covered_tensor, image_test_covered_tensor

    # %%
    y_train, y_test = torch.tensor(ages_train_array, dtype=torch.float32), torch.tensor(ages_test_array, dtype=torch.float32)

    # %%
    boot_num = 1000
    M = 100

    stat_list = np.zeros(2)
    boot_stat_list = np.zeros((2, boot_num))

    # x_temp = torch.cat((x_train.clone(), x_test.clone()), dim=1).reshape(2000, -1).to(device)
    # x_temp = torch.cat((x_train.clone(), x_test.clone()), dim=1)
    # x_temp = x_temp[:,:,height_1:height_2, width_1:width_2]
    # x_temp = x_temp.reshape(2000, -1).to(device)
    # z_temp = torch.cat((z_train.clone(), z_test.clone()), dim=1).reshape(2000, -1).to(device)

    # w_mx = get_distance_matrix(z_temp, z_temp, 2) ** 2
    # sigma_w = torch.median(w_mx).item() * 2

    # u_mx = get_distance_matrix(x_temp, x_temp, 2) ** 2
    # sigma_u = torch.median(u_mx).item() * 2

    # print(sigma_w)
    # print(sigma_u)

    x_dims = 1*224*224
    y_dims = 1
    z_dim = 1*224*224
    test_size = 200
    set_seed = param['set_seed']

    gen_x_all = torch.zeros(test_size, M, x_dims)
    gen_y_all = torch.zeros(test_size, y_dims)
    z_all = torch.zeros(test_size, z_dim)
    x_all = torch.zeros(test_size, x_dims)
    y_all = torch.zeros(test_size, y_dims)

    # gen_y_all = y_pred_test
    # y_all= y_true_test

    # 随机抽取200个索引
    test_data_zxy = Data.TensorDataset(z_test, x_test, y_test)
    setup_seed(set_seed)

    all_indices = list(range(len(test_data_zxy)))
    subset_indices = random.sample(all_indices, test_size)

    # 构建子集
    test_subset = Data.Subset(test_data_zxy, subset_indices)

    # 重新创建 DataLoader
    test_loader_zxy = Data.DataLoader(dataset=test_subset, batch_size=1, shuffle=False)

    setup_seed(set_seed)

    model_x_k1.eval()
    model_y_k1.eval()
    y_pred = torch.mean(y_test).to(device)  # Use mean of y_test as a placeholder
    with torch.no_grad():
        for i, (batch_z, batch_x, batch_y) in tqdm(enumerate(test_loader_zxy)):
            # batch_x = batch_x[:,:,height_1:height_2, width_1:width_2]
            batch_z = batch_z.to(device)
            z_all[i, :] = batch_z.reshape(1, -1)
            y_all[i, :] = batch_y.reshape(1, -1)

            # y_pred = model_y_k1(batch_z.repeat(1, 3, 1, 1).to(device))
            gen_y_all[i, :] = y_pred.reshape(1, -1)

            repeat_dims = (M, 1, 1, 1)
            Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

            Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

            output = model_x_k2.get_full_image(Z_real_repeat.to(device), Noise_fake.to(device))
            # output = output[:, :, height_1:height_2, width_1:width_2]
            output = output.reshape(M, 1, output.shape[1], output.shape[2], output.shape[3]).swapaxes(0, 1)

            X_fake = output.reshape(M, -1).to(device)


            gen_x_all[i, :, :] = X_fake
            x_all[i, :] = batch_x.reshape(1, -1)

    print(gen_x_all.shape)
    print(gen_y_all.shape)
    print(z_all.shape)
    print(x_all.shape)
    print(y_all.shape)


    w_mx = get_distance_matrix(z_all, z_all, 2) ** 2
    sigma_w = torch.median(w_mx).item() * 2

    u_mx = get_distance_matrix(x_all, x_all, 2) ** 2
    sigma_u = torch.median(u_mx).item() * 2

    print(sigma_w)
    print(sigma_u)

    cur_stat, cur_boot_temp = get_p_value_stat_g(boot_num, M, test_size, gen_x_all.to(device), gen_y_all.to(device),
                        x_all.to(device), y_all.to(device), z_all.to(device), 'rademacher', sigma_w, sigma_u,
                        device=device)

    stat_list[0] = cur_stat
    boot_stat_list[0, :] = cur_boot_temp

    x_dims = 1*224*224
    y_dims = 1
    z_dim = 1*224*224
    test_size = 200

    gen_x_all = torch.zeros(test_size, M, x_dims)
    gen_y_all = torch.zeros(test_size, y_dims)
    z_all = torch.zeros(test_size, z_dim)
    x_all = torch.zeros(test_size, x_dims)
    y_all = torch.zeros(test_size, y_dims)

    # gen_y_all = y_pred_train
    # y_all= y_true_train

    # train_data_zxy = Data.TensorDataset(z_train, x_train, y_train)
    # train_loader_zxy = Data.DataLoader(dataset=train_data_zxy, batch_size=1, shuffle=False)

    # 随机抽取200个索引
    train_data_zxy = Data.TensorDataset(z_train, x_train, y_train)
    setup_seed(set_seed)

    all_indices = list(range(len(train_data_zxy)))
    subset_indices = random.sample(all_indices, test_size)

    # 构建子集
    train_subset = Data.Subset(train_data_zxy, subset_indices)

    # 重新创建 DataLoader
    train_loader_zxy = Data.DataLoader(dataset=train_subset, batch_size=1, shuffle=False)

    setup_seed(set_seed)

    model_x_k2.eval()
    model_y_k2.eval()
    y_pred = torch.mean(y_train).to(device)  # Use mean of y_train as a placeholder
    with torch.no_grad():
        for i, (batch_z, batch_x, batch_y) in tqdm(enumerate(train_loader_zxy)):
            # batch_x = batch_x[:,:,height_1:height_2, width_1:width_2]
            batch_z = batch_z.to(device)
            z_all[i, :] = batch_z.reshape(1, -1)
            y_all[i, :] = batch_y.reshape(1, -1)

            # y_pred = model_y_k2(batch_z.repeat(1, 3, 1, 1).to(device))
            gen_y_all[i, :] = y_pred.reshape(1, -1)

            repeat_dims = (M, 1, 1, 1)
            Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

            Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

            output = model_x_k2.get_full_image(Z_real_repeat.to(device), Noise_fake.to(device))
            # output = output[:, :, height_1:height_2, width_1:width_2]
            output = output.reshape(M, 1, output.shape[1], output.shape[2], output.shape[3]).swapaxes(0, 1)

            X_fake = output.reshape(M, -1).to(device)


            gen_x_all[i, :, :] = X_fake
            x_all[i, :] = batch_x.reshape(1, -1)

    print(gen_x_all.shape)
    print(gen_y_all.shape)
    print(z_all.shape)
    print(x_all.shape)
    print(y_all.shape)


    w_mx = get_distance_matrix(z_all, z_all, 2) ** 2
    sigma_w = torch.median(w_mx).item() * 2

    u_mx = get_distance_matrix(x_all, x_all, 2) ** 2
    sigma_u = torch.median(u_mx).item() * 2

    print(sigma_w)
    print(sigma_u)

    cur_stat, cur_boot_temp = get_p_value_stat_g(boot_num, M, test_size, gen_x_all.to(device), gen_y_all.to(device),
                        x_all.to(device), y_all.to(device), z_all.to(device), 'rademacher', sigma_w, sigma_u,
                        device=device)

    stat_list[1] = cur_stat
    boot_stat_list[1, :] = cur_boot_temp

    p_val = np.mean( np.mean(stat_list) < np.mean(boot_stat_list, axis=0) )
    print(p_val)

    p_val_1, p_val_2 = np.mean( stat_list[1] < boot_stat_list[1, :] ), np.mean( stat_list[0] < boot_stat_list[0, :] )
    print(p_val_1)
    print(p_val_2)

    # %%


    boot_num = 1000
    M = 100

    stat_list = np.zeros(2)
    boot_stat_list = np.zeros((2, boot_num))

    # x_temp = torch.cat((x_train.clone(), x_test.clone()), dim=1).reshape(2000, -1).to(device)
    # x_temp = torch.cat((x_train.clone(), x_test.clone()), dim=1)
    # x_temp = x_temp[:,:,height_1:height_2, width_1:width_2]
    # x_temp = x_temp.reshape(2000, -1).to(device)
    # z_temp = torch.cat((z_train.clone(), z_test.clone()), dim=1).reshape(2000, -1).to(device)

    # w_mx = get_distance_matrix(z_temp, z_temp, 2) ** 2
    # sigma_w = torch.median(w_mx).item() * 2

    # u_mx = get_distance_matrix(x_temp, x_temp, 2) ** 2
    # sigma_u = torch.median(u_mx).item() * 2

    # print(sigma_w)
    # print(sigma_u)

    x_dims = 1*(height_2-height_1)*(width_2-width_1)
    y_dims = 1
    z_dim = 1*224*224
    test_size = 200
    set_seed = param['set_seed']

    gen_x_all = torch.zeros(test_size, M, x_dims)
    gen_y_all = torch.zeros(test_size, y_dims)
    z_all = torch.zeros(test_size, z_dim)
    x_all = torch.zeros(test_size, x_dims)
    y_all = torch.zeros(test_size, y_dims)

    # gen_y_all = y_pred_test
    # y_all= y_true_test

    # test_data_zxy = Data.TensorDataset(z_test, x_test, y_test)
    # test_loader_zxy = Data.DataLoader(dataset=test_data_zxy, batch_size=1, shuffle=False)

    # 随机抽取200个索引
    test_data_zxy = Data.TensorDataset(z_test, x_test, y_test)
    setup_seed(set_seed)

    all_indices = list(range(len(test_data_zxy)))
    subset_indices = random.sample(all_indices, test_size)

    # 构建子集
    test_subset = Data.Subset(test_data_zxy, subset_indices)

    # 重新创建 DataLoader
    test_loader_zxy = Data.DataLoader(dataset=test_subset, batch_size=1, shuffle=False)

    setup_seed(set_seed)

    model_x_k1.eval()
    model_y_k1.eval()
    y_pred = torch.mean(y_test).to(device)  # Use mean of y_test as a placeholder
    with torch.no_grad():
        for i, (batch_z, batch_x, batch_y) in tqdm(enumerate(test_loader_zxy)):
            batch_x = batch_x[:,:,height_1:height_2, width_1:width_2]
            batch_z = batch_z.to(device)
            z_all[i, :] = batch_z.reshape(1, -1)
            y_all[i, :] = batch_y.reshape(1, -1)

            # y_pred = model_y_k1(batch_z.repeat(1, 3, 1, 1).to(device))
            gen_y_all[i, :] = y_pred.reshape(1, -1)

            repeat_dims = (M, 1, 1, 1)
            Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

            Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

            output = model_x_k2.get_full_image(Z_real_repeat.to(device), Noise_fake.to(device))
            output = output[:, :, height_1:height_2, width_1:width_2]
            output = output.reshape(M, 1, output.shape[1], output.shape[2], output.shape[3]).swapaxes(0, 1)

            X_fake = output.reshape(M, -1).to(device)


            gen_x_all[i, :, :] = X_fake
            x_all[i, :] = batch_x.reshape(1, -1)

    print(gen_x_all.shape)
    print(gen_y_all.shape)
    print(z_all.shape)
    print(x_all.shape)
    print(y_all.shape)

    standardise = False

    if standardise:
        # gen_x_all = (gen_x_all - torch.mean(gen_x_all, dim=0, keepdim=True)) / torch.std(gen_x_all, dim=0, keepdim=True)
        gen_y_all = (gen_y_all - 20) / (59-20)
        # x_all = (x_all - torch.mean(x_all, dim=0, keepdim=True)) / torch.std(x_all, dim=0, keepdim=True)
        y_all = (y_all - 20) / (59-20)
        # z_all = (z_all - torch.mean(z_all, dim=0, keepdim=True)) / torch.std(z_all, dim=0, keepdim=True)

    w_mx = get_distance_matrix(z_all, z_all, 2) ** 2
    sigma_w = torch.median(w_mx).item() * 2

    u_mx = get_distance_matrix(x_all, x_all, 2) ** 2
    sigma_u = torch.median(u_mx).item() * 2

    print(sigma_w)
    print(sigma_u)

    cur_stat, cur_boot_temp = get_p_value_stat_g(boot_num, M, test_size, gen_x_all.to(device), gen_y_all.to(device),
                        x_all.to(device), y_all.to(device), z_all.to(device), 'rademacher', sigma_w, sigma_u,
                        device=device)

    stat_list[0] = cur_stat
    boot_stat_list[0, :] = cur_boot_temp

    x_dims = 1*(height_2-height_1)*(width_2-width_1)
    y_dims = 1
    z_dim = 1*224*224
    test_size = 200

    gen_x_all = torch.zeros(test_size, M, x_dims)
    gen_y_all = torch.zeros(test_size, y_dims)
    z_all = torch.zeros(test_size, z_dim)
    x_all = torch.zeros(test_size, x_dims)
    y_all = torch.zeros(test_size, y_dims)

    # gen_y_all = y_pred_train
    # y_all= y_true_train

    # train_data_zxy = Data.TensorDataset(z_train, x_train, y_train)
    # train_loader_zxy = Data.DataLoader(dataset=train_data_zxy, batch_size=1, shuffle=False)
    # 随机抽取200个索引
    train_data_zxy = Data.TensorDataset(z_train, x_train, y_train)
    setup_seed(set_seed)

    all_indices = list(range(len(train_data_zxy)))
    subset_indices = random.sample(all_indices, test_size)

    # 构建子集
    train_subset = Data.Subset(train_data_zxy, subset_indices)

    # 重新创建 DataLoader
    train_loader_zxy = Data.DataLoader(dataset=train_subset, batch_size=1, shuffle=False)

    setup_seed(set_seed)

    model_x_k2.eval()
    model_y_k2.eval()
    y_pred = torch.mean(y_train).to(device)  # Use mean of y_train as a placeholder
    with torch.no_grad():
        for i, (batch_z, batch_x, batch_y) in tqdm(enumerate(train_loader_zxy)):
            batch_x = batch_x[:,:,height_1:height_2, width_1:width_2]
            batch_z = batch_z.to(device)
            z_all[i, :] = batch_z.reshape(1, -1)
            y_all[i, :] = batch_y.reshape(1, -1)

            # y_pred = model_y_k2(batch_z.repeat(1, 3, 1, 1).to(device))
            gen_y_all[i, :] = y_pred.reshape(1, -1)

            repeat_dims = (M, 1, 1, 1)
            Z_real_repeat = batch_z.repeat(*repeat_dims).to(device)

            Noise_fake = sample_noise(Z_real_repeat.shape[0], noise_dimension, noise_type, input_var = input_var, device=device).to(device)

            output = model_x_k2.get_full_image(Z_real_repeat.to(device), Noise_fake.to(device))
            output = output[:, :, height_1:height_2, width_1:width_2]
            output = output.reshape(M, 1, output.shape[1], output.shape[2], output.shape[3]).swapaxes(0, 1)

            X_fake = output.reshape(M, -1).to(device)


            gen_x_all[i, :, :] = X_fake
            x_all[i, :] = batch_x.reshape(1, -1)

    print(gen_x_all.shape)
    print(gen_y_all.shape)
    print(z_all.shape)
    print(x_all.shape)
    print(y_all.shape)

    standardise = False

    if standardise:
        # gen_x_all = (gen_x_all - torch.mean(gen_x_all, dim=0, keepdim=True)) / torch.std(gen_x_all, dim=0, keepdim=True)
        gen_y_all = (gen_y_all - 20) / (59-20)
        # x_all = (x_all - torch.mean(x_all, dim=0, keepdim=True)) / torch.std(x_all, dim=0, keepdim=True)
        y_all = (y_all - 20) / (59-20)
        # z_all = (z_all - torch.mean(z_all, dim=0, keepdim=True)) / torch.std(z_all, dim=0, keepdim=True)

    w_mx = get_distance_matrix(z_all, z_all, 2) ** 2
    sigma_w = torch.median(w_mx).item() * 2

    u_mx = get_distance_matrix(x_all, x_all, 2) ** 2
    sigma_u = torch.median(u_mx).item() * 2

    print(sigma_w)
    print(sigma_u)

    cur_stat, cur_boot_temp = get_p_value_stat_g(boot_num, M, test_size, gen_x_all.to(device), gen_y_all.to(device),
                        x_all.to(device), y_all.to(device), z_all.to(device), 'rademacher', sigma_w, sigma_u,
                        device=device)

    stat_list[1] = cur_stat
    boot_stat_list[1, :] = cur_boot_temp

    p_val = np.mean( np.mean(stat_list) < np.mean(boot_stat_list, axis=0) )
    print(p_val)

    p_val_1, p_val_2 = np.mean( stat_list[1] < boot_stat_list[1, :] ), np.mean( stat_list[0] < boot_stat_list[0, :] )
    print(p_val_1)
    print(p_val_2)


if __name__ == "__main__":
    main()