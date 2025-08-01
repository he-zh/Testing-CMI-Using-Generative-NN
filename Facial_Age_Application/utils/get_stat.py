import torch
import numpy as np


def get_distance_matrix(X, Y, p_in = 1):
    return torch.cdist(X, Y, p=p_in)

def generate_array(k, n1, n):
    if k == 0:
        return np.arange(n1)
    elif k == 1:
        return np.arange(n1, n)
    else:
        raise ValueError("Invalid input: k must be 0 or 1")



def get_p_value_stat(boot_num, M, n, gen_x_all_torch, gen_y_all_torch, x_torch, y_torch, z_torch, boor_rv_type="gaussian", sigma_w=1.0, sigma_u=1.0,
                     device='cuda'):

    d_y = y_torch.shape[1]
    d_x = x_torch.shape[1]

    w_mx = torch.exp(-get_distance_matrix(z_torch, z_torch) / sigma_w)
    u_mx_1 = torch.exp(-get_distance_matrix(x_torch, x_torch) / sigma_u)
    u_mx_2 = torch.exp(-get_distance_matrix(gen_x_all_torch[:,0,:], x_torch) / sigma_u)
    for i in range(1, M):
        u_mx_2 = u_mx_2 + torch.exp(-get_distance_matrix(gen_x_all_torch[:,i,:], x_torch) / sigma_u)
    u_mx_2 = u_mx_2 / M

    u_mx_3 = u_mx_2.T
    u_mx_4 = torch.exp(-get_distance_matrix(gen_x_all_torch[:,0,:], gen_x_all_torch[:,0,:]) / sigma_u)
    for i in range(1, M):
        u_mx_4 = u_mx_4 + torch.exp(-get_distance_matrix(gen_x_all_torch[:,i,:], gen_x_all_torch[:,i,:]) / sigma_u)
    u_mx_4 = u_mx_4 / M

    u_mx = u_mx_1 - u_mx_2 - u_mx_3 + u_mx_4
    v_mx_temp = (gen_y_all_torch - y_torch)
    v_mx = torch.matmul(v_mx_temp, v_mx_temp.T)
    FF_mx = u_mx * v_mx * w_mx * (1 - torch.eye(n).to(device))

    stat = 1 / (n - 1) * torch.sum(FF_mx).item()

    boottemp = np.array([])
    if boor_rv_type == "rademacher":
        eboot = torch.sign(torch.randn(n, boot_num)).to(device)
    elif boor_rv_type == "gaussian":
        eboot = torch.randn(n, boot_num).to(device)
    for bb in range(boot_num):
        random_mx = torch.matmul(eboot[:, bb].reshape(-1, 1), eboot[:, bb].reshape(-1, 1).T)
        bootmatrix = FF_mx * random_mx
        stat_boot = 1 / (n - 1) * torch.sum(bootmatrix).item()
        boottemp = np.append(boottemp, stat_boot)
    return stat, boottemp


def get_p_value_stat_g(boot_num, M, n, gen_x_all_torch, gen_y_all_torch, x_torch, y_torch, z_torch, boor_rv_type="gaussian", sigma_w=1.0, sigma_u=1.0,
                       device='cuda'):

    d_y = y_torch.shape[1]
    d_x = x_torch.shape[1]

    w_mx = torch.exp(-get_distance_matrix(z_torch, z_torch, 2) ** 2 / sigma_w)
    u_mx_1 = torch.exp(-get_distance_matrix(x_torch, x_torch, 2) ** 2 / sigma_u)
    u_mx_2 = torch.exp(-get_distance_matrix(gen_x_all_torch[:,0,:], x_torch, 2) ** 2 / sigma_u)
    for i in range(1, M):
        u_mx_2 = u_mx_2 + torch.exp(-get_distance_matrix(gen_x_all_torch[:,i,:], x_torch, 2) ** 2 / sigma_u)
    u_mx_2 = u_mx_2 / M

    u_mx_3 = u_mx_2.T
    u_mx_4 = torch.exp(-get_distance_matrix(gen_x_all_torch[:,0,:], gen_x_all_torch[:,0,:], 2) ** 2 / sigma_u)
    for i in range(1, M):
        u_mx_4 = u_mx_4 + torch.exp(-get_distance_matrix(gen_x_all_torch[:,i,:], gen_x_all_torch[:,i,:], 2) ** 2 / sigma_u)
    u_mx_4 = u_mx_4 / M

    u_mx = u_mx_1 - u_mx_2 - u_mx_3 + u_mx_4
    v_mx_temp = (gen_y_all_torch - y_torch)
    v_mx = torch.matmul(v_mx_temp, v_mx_temp.T)
    FF_mx = u_mx * v_mx * w_mx * (1 - torch.eye(n).to(device))

    stat = 1 / (n - 1) * torch.sum(FF_mx).item()

    boottemp = np.array([])
    if boor_rv_type == "rademacher":
        eboot = torch.sign(torch.randn(n, boot_num)).to(device)
    elif boor_rv_type == "gaussian":
        eboot = torch.randn(n, boot_num).to(device)
    for bb in range(boot_num):
        random_mx = torch.matmul(eboot[:, bb].reshape(-1, 1), eboot[:, bb].reshape(-1, 1).T)
        bootmatrix = FF_mx * random_mx
        stat_boot = 1 / (n - 1) * torch.sum(bootmatrix).item()
        boottemp = np.append(boottemp, stat_boot)
    return stat, boottemp


def find_loss_l(y_torch, gen_y_all_torch, z_torch, sigma_w, sigma_u, M, device='cuda'):
    n = z_torch.shape[0]
    d_y = y_torch.shape[1]

    w_mx = get_distance_matrix(z_torch, z_torch)
    w_mx = torch.exp(-w_mx / sigma_w)

    u_mx_1 = torch.exp(-get_distance_matrix(y_torch, y_torch) / sigma_u)
    u_mx_2 = torch.exp(-get_distance_matrix(gen_y_all_torch[:,0,:], y_torch) / sigma_u)
    for i in range(1, M):
        u_mx_2 = u_mx_2 + torch.exp(-get_distance_matrix(gen_y_all_torch[:,i,:], y_torch) / sigma_u)
    u_mx_2 = u_mx_2 / M
    u_mx_3 = u_mx_2.T
    u_mx_4 = torch.exp(-get_distance_matrix(gen_y_all_torch[:,0,:], gen_y_all_torch[:,0,:]) / sigma_u)
    for i in range(1, M):
        u_mx_4 = u_mx_4 + torch.exp(-get_distance_matrix(gen_y_all_torch[:,i,:], gen_y_all_torch[:,i,:]) / sigma_u)
    u_mx_4 = u_mx_4 / M

    u_mx = u_mx_1 - u_mx_2 - u_mx_3 + u_mx_4


    FF_mx = u_mx * w_mx * (1 - torch.eye(n).to(device))

    loss = 1 / (n) * torch.sum(FF_mx)
    return loss