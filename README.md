# CNN from scratch with NumPy

I started with a fully connected network for handwritten digits and added convolution and max pooling. [CNN_learning.py](CNN_learning.py) contains the forward and backward passes. [CNN_class.py](CNN_class.py) connects them to the original [MLP](mlp.py).

| Dataset | Conv channels | Epochs | Test accuracy |
| --- | --- | ---: | ---: |
| [MNIST](demo%20parameter/mnist/confusion_matrix.png) | 16, 32 | 6 | 98.75% |
| [CIFAR-10](demo%20parameter/cifar/confusion_matrix.png) | 32, 64, 128 | 15 | 72.55% |

Each test set has 10,000 images. Of the 1,000 cats in CIFAR-10, the model recognized 530 and called 197 dogs. The [confusion matrix](demo%20parameter/cifar/confusion_matrix.json) also shows 167 mistakes in the opposite direction.

## Try the trained models

The checkpoints and 40 CIFAR-10 examples are included. Both demos work without downloading the full datasets. Tested with Python 3.12.

```sh
git clone https://github.com/EdisonZ-I/CNN-using-numpy.git
cd CNN-using-numpy
python -m pip install -r requirements.txt
python cifar_png_demo.py
```

Open `cifar_png_result.png` to see the predictions. Green frames mark correct guesses and red frames mark mistakes. The model gets 28 of these 40 examples right. To try another image, put a PNG or JPEG in `cifar_png/`. A filename like `my_cat.png` supplies a label for scoring.

![Predictions for 40 CIFAR-10 images](examples/cifar_png_result.png)

Run `python pad_demo.py` on a desktop with Tkinter. Draw a digit with the left mouse button, erase with the right, then press **evaluate** to compare the CNN and MLP predictions.

## Check the backward pass

Run `python check_gradients.py` to compare the gradients for convolution and max pooling with finite differences on small arrays. This catches mistakes that a shape check misses, such as overwriting a gradient where two windows overlap.

## Train from scratch

For MNIST, place the four compressed IDX files under `assets/`. For [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), extract the Python version there. Only load pickle batches from a trusted source.

```text
assets/
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz
    cifar-10-batches-py/
        batches.meta
        data_batch_1 ... data_batch_5
        test_batch
```

- `python train_demo_not_full_size.py` trains a small network on 3,000 images. Set `DATASET` in the script to `"cifar"` or `"mnist"`.
- `python train_mnist.py` and `python train_cifar.py` save a checkpoint after each epoch under `runs/`. Rerunning the script resumes that run. The included models in `demo parameter/` stay unchanged.
- `python confusion_matrix.py` evaluates the included CIFAR-10 model. Change `DATASET` for MNIST. To evaluate your own checkpoint, change `net_folder` to `here / "runs" / DATASET`.

The [CIFAR-10 training log](examples/cifar_training.log) records the training metrics on 5,000 examples and validation metrics on the full 5,000-image validation split.
