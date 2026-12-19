import numpy as np


def MaxPool2D_(x : np.ndarray, size = 2, stride = 2):
    """Pool each channel separately. Input shape (N, C, H, W)."""
    N, C, H, W = x.shape
    H_out = (H - size) // stride + 1
    W_out = (W - size) // stride + 1
    out = np.zeros((N, C, H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            top, left = i * stride, j * stride
            window = x[:, :, top : top + size, left : left + size]
            out[:, :, i, j] = window.max(axis = (2, 3))

    return out


def MaxPool2D_backward(dout : np.ndarray, x : np.ndarray, size = 2, stride = 2):
    N, C, H, W = x.shape
    H_out, W_out = dout.shape[2], dout.shape[3]
    dx = np.zeros(x.shape)

    for i in range(H_out):
        for j in range(W_out):
            top, left = i * stride, j * stride
            window = x[:, :, top : top + size, left : left + size].reshape(N, C, size * size)
            max_index = window.argmax(axis = 2)  # argmax picks the first max in a tie

            mask = np.zeros(window.shape)
            np.put_along_axis(mask, max_index[:, :, None], 1, axis = 2)

            # Overlapping windows can send gradients to the same pixel.
            dx[:, :, top : top + size, left : left + size] += (mask * dout[:, :, i, j][:, :, None]).reshape(N, C, size, size)

    return dx


def Conv_forward(x : np.ndarray, w : np.ndarray, b : np.ndarray, stride : int, pad : int):
    """x (N, C_in, H, W), w (C_in, C_out, K, K), b (C_out,)."""
    N, C_in, H, W = x.shape
    K = w.shape[2]
    C_out = w.shape[1]

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode = "constant")

    H_out = (H + 2 * pad - K) // stride + 1
    W_out = (W + 2 * pad - K) // stride + 1
    out = np.zeros((N, C_out, H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            top, left = i * stride, j * stride
            patch = x_pad[:, :, top : top + K, left : left + K]  # (N, C_in, K, K)
            # Contract C_in and both kernel axes, leaving (N, C_out).
            out[:, :, i, j] = np.tensordot(patch, w, axes = ([1, 2, 3], [0, 2, 3]))

    out += b.reshape(1, C_out, 1, 1)
    return out


def Conv_backward(dout : np.ndarray, x : np.ndarray, w : np.ndarray, stride : int, pad : int):
    """Return dx, dw, db in the same order as the forward inputs."""
    N, C_in, H, W = x.shape
    K = w.shape[2]
    C_out = w.shape[1]
    H_out, W_out = dout.shape[2], dout.shape[3]

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode = "constant")
    dx_pad = np.zeros(x_pad.shape)
    dw = np.zeros(w.shape)

    db = dout.sum(axis = (0, 2, 3))

    for i in range(H_out):
        for j in range(W_out):
            top, left = i * stride, j * stride
            patch = x_pad[:, :, top : top + K, left : left + K]  # (N, C_in, K, K)
            d = dout[:, :, i, j]

            # Summing over N leaves C_out last. Move it back to axis 1.
            dw += np.tensordot(patch, d, axes = ([0], [0])).transpose(0, 3, 1, 2)
            # Sum over C_out and accumulate overlapping patches.
            dx_pad[:, :, top : top + K, left : left + K] += np.tensordot(d, w, axes = ([1], [1]))

    dx = dx_pad[:, :, pad : pad + H, pad : pad + W]
    return dx, dw, db
