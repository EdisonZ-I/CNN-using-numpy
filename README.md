# CNN from scratch with NumPy

I started with an MLP for handwritten digits and added convolution and max pooling. The forward and backward passes are in [CNN_learning.py](CNN_learning.py).

| Dataset | Epochs | Test accuracy |
| --- | ---: | ---: |
| [MNIST](demo%20parameter/mnist/confusion_matrix.png) | 6 | 98.75% |
| [CIFAR-10](demo%20parameter/cifar/confusion_matrix.png) | 15 | 72.55% |

## Demos

I tested these with Python 3.12.10, NumPy 2.5.1 and Pillow 13.0.0. I included the trained models so you can run both demos without downloading the datasets.

Run `python pad_demo.py` to draw a digit. Click **evaluate** to see what the CNN and the MLP each guessed. The pad uses Tkinter.

Run `python cifar_png_demo.py` to try the 40 images in `cifar_png/`. The CNN got 28 right. Open `cifar_png_result.png` to see which ones it missed.

![CIFAR-10 guesses, green for correct and red for incorrect](examples/cifar_png_result.png)

## Training

For MNIST, put the four original `.gz` files in `assets/` and run `python train_mnist.py`.

For [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), extract the Python version into `assets/cifar-10-batches-py/` and run `python train_cifar.py`.

For a quick test, run `python train_demo_not_full_size.py` on just 3,000 CIFAR-10 images.
