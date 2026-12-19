import numpy as np

from CNN_learning import Conv_forward, Conv_backward, MaxPool2D_, MaxPool2D_backward


def check(name, values, gradient, forward, step=1e-5):
    numerical = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + step
        high = forward()
        values[index] = original - step
        low = forward()
        values[index] = original
        numerical[index] = (high - low) / (2 * step)

    error = np.linalg.norm(gradient - numerical)
    relative = error / (np.linalg.norm(gradient) + np.linalg.norm(numerical))
    print(f"{name} relative error {relative:.3e}")
    if not relative < 1e-9:
        raise AssertionError(name)


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 2, 4, 4))
    w = rng.normal(size=(2, 3, 3, 3))
    b = rng.normal(size=3)
    dout = rng.normal(size=(2, 3, 4, 4))

    def conv_score():
        return (Conv_forward(x, w, b, stride=1, pad=1) * dout).sum()

    dx, dw, db = Conv_backward(dout, x, w, stride=1, pad=1)
    check("conv input", x, dx, conv_score)
    check("conv weights", w, dw, conv_score)
    check("conv bias", b, db, conv_score)

    pool_grad = rng.normal(size=(2, 2, 2, 2))
    check("max pool", x, MaxPool2D_backward(pool_grad, x),
          lambda: (MaxPool2D_(x) * pool_grad).sum())
