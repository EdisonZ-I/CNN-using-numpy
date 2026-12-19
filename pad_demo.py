from pathlib import Path

here = Path(__file__).parent
import picturization

import mlp
import data_pipeline
from CNN_class import CNN
from standard_train import demo_save_paths


class cnn_draw_pad(picturization.draw_pad):
    def load_model(self):
        super().load_model()

        folder = here / "demo parameter" / "mnist"
        if not (folder / "config.json").exists():
            raise FileNotFoundError("Missing CNN checkpoint in demo parameter/mnist")
        self.cnn = CNN()
        self.cnn.parameter_load(*demo_save_paths(folder))
        self.cnn_mean, self.cnn_std = mlp.normalization_load(folder / "normalization.npz")  # The MLP used a different training split.

    def guess_text(self, pixels):
        features = data_pipeline.mnist_to_cnn_shape(mlp.normalize_images(pixels[None], self.cnn_mean, self.cnn_std))
        cnn_text = picturization.top3_text(self.cnn.predict_softmax(features)[0])
        return "CNN  " + cnn_text + "\nMLP  " + super().guess_text(pixels)


if __name__ == "__main__":
    pad = cnn_draw_pad()
