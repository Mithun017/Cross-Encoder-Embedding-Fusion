import torch

def gaussian_time_bias(frame_times, hint_times, sigma=0.6):
    """
    B_{t,i} = - (τ_t - μ_i)^2 / (2σ^2)
    """
    # Vectorized calculation
    # frame_times: [T] -> [T, 1]
    # hint_times: [K] -> [1, K]
    diff = frame_times.unsqueeze(1) - hint_times.unsqueeze(0)
    bias = -(diff ** 2) / (2 * sigma ** 2)

    return bias
