import torch

def gaussian_time_bias(frame_times, hint_times, sigma=0.6):
    """
    B_{t,i} = - (τ_t - μ_i)^2 / (2σ^2)
    """
    bias = torch.zeros(len(frame_times), len(hint_times))

    for t, tau in enumerate(frame_times):
        for i, mu in enumerate(hint_times):
            bias[t, i] = -((tau - mu) ** 2) / (2 * sigma ** 2)

    return bias
