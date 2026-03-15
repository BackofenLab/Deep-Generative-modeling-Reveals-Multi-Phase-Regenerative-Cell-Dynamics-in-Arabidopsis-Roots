import numpy as np
from lib.vae import VAE
import matplotlib.pyplot as plt

def train_step_elbo(model: VAE, optimizer, i, x_batch, cycle_length, max_beta=1.0):
    optimizer.zero_grad()

    # Cyclical annealing
    annealing_beta = ((i % cycle_length) / cycle_length) * max_beta
    
    loss, recons, kl_loss = model.loss(x_batch, annealing_beta=annealing_beta, give_components=True)
    
    loss.backward()
    optimizer.step()
    
    return loss, recons, kl_loss


def train_step_hc(model: VAE, optimizer, x_batch):
    optimizer.zero_grad()

    # Cyclical KL annealing
    loss, recons, kl_loss = model.hc_loss(x_batch)
    loss.backward()
    optimizer.step()
    
    return loss, recons, kl_loss

def train_step_imix(model: VAE, optimizer, x_batch):
    optimizer.zero_grad()

    # Cyclical KL annealing
    loss = model.imix_loss(x_batch)
    loss.backward()
    optimizer.step()
    
    return loss

def moving_average(data, window_size):
    return np.convolve(data, np.ones(window_size), 'valid') / window_size

def plot_loss(status, title, window_size=50):
    iterations = range(len(status))
    smoothed_loss = moving_average(status, window_size)
    smoothed_iterations = range(window_size - 1, len(status))
    
    plt.figure(figsize=(10, 5))
    plt.plot(smoothed_iterations, smoothed_loss, label=f'{title} Loss (smoothed, window_size={window_size})')
    plt.xlabel('Iterations')
    plt.ylabel(f'{title} Loss')
    plt.title(f'{title} Loss over Iterations')
    plt.legend()
    plt.grid(True)
    plt.show()
