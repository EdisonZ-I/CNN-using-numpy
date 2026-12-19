import numpy as np
from PIL import Image, ImageDraw, ImageTk
import tkinter as tk
from pathlib import Path

import mlp

here = Path(__file__).parent / "demo parameter" / "mlp"


def to_mnist_array(drawing):
    """
    280x280 pillow image (white on black) -> (28, 28) uint8 array, same format as the dataset.
    does what MNIST did to its digits: crop to the stroke -> scale longest side to 20 (keep ratio)
    -> put in a 28x28 box -> shift so the "center of weight" sits in the middle.
    returns None if the pad is empty.
    """
    # (left, top, right, bottom) around the stroke, None if all black. ignore very faint pixels (< 30) so smudges don't stretch the box
    box = drawing.point(lambda v: 255 if v >= 30 else 0).getbbox()
    if box is None: return None

    digit = drawing.crop(box)
    w, h = digit.size
    scale = 20 / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = digit.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)   # LANCZOS -> soft gray edges like MNIST

    small = Image.new("L", (28, 28), color=0)
    small.paste(digit, ((28 - new_w) // 2, (28 - new_h) // 2))
    pixels = np.array(small)

    # center of mass -> pixel (14, 14), that's where MNIST puts it (checked: train set average is 14.0, 14.0). pixels[y, x], so rows = y
    ys, xs = np.indices(pixels.shape)
    total = pixels.sum()
    shift_y = round(14 - (ys * pixels).sum() / total)
    shift_x = round(14 - (xs * pixels).sum() / total)
    pixels = np.roll(pixels, (shift_y, shift_x), axis=(0, 1))   # shift is small (digit is only 20 wide), nothing wraps around
    return pixels


def top3_text(softmax):
    # softmax of one image (10, ) -> "guess: 3 (97%)   next: 5 (2%), 8 (1%)"
    top3 = softmax.argsort()[::-1][:3]
    return "guess: %d (%.0f%%)   next: %d (%.0f%%), %d (%.0f%%)" % (
        top3[0], softmax[top3[0]] * 100, top3[1], softmax[top3[1]] * 100, top3[2], softmax[top3[2]] * 100)


class draw_pad():

    def __init__(self):
        self.root = tk.Tk()
        self.radius = 12      # pen size. 8 was thin: after scaling down MNIST strokes are ~2-3 px wide
        self.press_count = 0
        self.mode = "write"
        self.last_x = None
        self.last_y = None
        self.root.title("MNIST writing pad")
        self.canvas = tk.Canvas(
                self.root,
                width=280,
                height=280,
                bg="black",
                borderwidth=0,
                highlightthickness=0,
            )
        self.canvas.pack()

        # pillow copy of the pad. canvas is only for showing, this is what the net actually gets
        self.drawing = Image.new("L", (280, 280), color=0)
        self.pen = ImageDraw.Draw(self.drawing)

        # buttons in one row
        button_row = tk.Frame(self.root)
        button_row.pack()
        tk.Button(button_row, text = "clear", command= self.clear_pad).pack(side="left")
        tk.Button(button_row, text = "evaluate", command= self.evaluate).pack(side="left")

        self.result_label = tk.Label(self.root, text = "draw a digit, then press evaluate", font = ("Arial", 14))
        self.result_label.pack()
        self.preview_label = tk.Label(self.root)   # shows the 28x28 the net sees, blown up
        self.preview_label.pack()

        self.load_model()

        self.canvas.bind("<ButtonPress-1>", self.in_press)
        self.canvas.bind("<B1-Motion>", self.keep_press)
        self.canvas.bind("<ButtonPress-3>", self.in_press_erase)
        self.canvas.bind("<B3-Motion>", self.keep_press)
        self.canvas.mainloop()

    def load_model(self):
        # load the trained net + the mean/std it was trained with. a subclass can load a different net here
        self.net = mlp.NetWork()
        self.net.parameter_load(here / "weights_1.npz", here / "bias_1.npz", here / "config.json")
        norm_path = here / "normalization.npz"
        if not norm_path.exists():
            raise FileNotFoundError("Missing normalization.npz in demo parameter/mlp")
        self.mean, self.std = mlp.normalization_load(norm_path)

    def guess_text(self, pixels):
        # (28, 28) uint8 -> the text shown under the pad. a subclass can use a different net here
        features = mlp.normalize_images(pixels[None], self.mean, self.std)   # [None] -> (1, 28, 28), a batch of one
        return top3_text(self.net.predict_softmax(features)[0])

    def clear_pad(self):
        # clear both: the canvas and the pillow copy
        self.canvas.delete("all")
        self.pen.rectangle((0, 0, 280, 280), fill = 0)
        self.result_label.configure(text = "draw a digit, then press evaluate")
        self.preview_label.configure(image = "")

    def in_press(self, event:tk.Event):
        r = self.radius
        self.pen_color = "white"
        self.pen_value = 255     # same color for the pillow copy
        self.press_count += 1
        self.last_x = event.x
        self.last_y = event.y

    def in_press_erase(self, event:tk.Event):
        r = self.radius
        self.pen_color = "black"
        self.pen_value = 0
        self.press_count += 1
        self.last_x = event.x
        self.last_y = event.y

    def keep_press(self, event:tk.Event):
        r = self.radius
        self.canvas.create_line(
            self.last_x, self.last_y,
            event.x, event.y,
            fill = self.pen_color, width=r*2
        )
        self.canvas.create_oval(
            event.x-r, event.y-r,
            event.x+r, event.y+r,
            fill = self.pen_color, outline = self.pen_color

        )
        # same line + circle on the pillow copy
        self.pen.line([(self.last_x, self.last_y), (event.x, event.y)], fill = self.pen_value, width = r*2)
        self.pen.ellipse((event.x-r, event.y-r, event.x+r, event.y+r), fill = self.pen_value)
        self.last_x = event.x
        self.last_y = event.y

    def evaluate(self):
        pixels = to_mnist_array(self.drawing)   # (28, 28) uint8, like one dataset image
        if pixels is None:
            self.result_label.configure(text = "pad is empty")
            return

        self.result_label.configure(text = self.guess_text(pixels))

        # preview: NEAREST keeps the pixel blocks visible. keep a reference or tkinter drops the image
        preview = Image.fromarray(pixels).resize((112, 112), resample=Image.Resampling.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(image = preview, master = self.root)
        self.preview_label.configure(image = self.preview_photo)

if __name__ == "__main__":
    pad = draw_pad()
