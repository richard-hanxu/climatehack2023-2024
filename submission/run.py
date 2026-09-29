import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))


import h5py
import torch
from competition import BaseEvaluator
from model import Model, BaseLSTM, ViTModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Evaluator(BaseEvaluator):
    def setup(self) -> None:
        """Sets up anything required for evaluation, e.g. loading a model."""

        # self.model = BaseLSTM().to(device)
        self.model = ViTModel(encoder_hidden = 300, hidden_dim = 6000, mlp_hidden = 2000, n_heads=12, n_layers=5).to(device)
        self.model.load_state_dict(torch.load("model_2.pt", map_location=device))
        self.model.eval()

    def predict(self, features: h5py.File):
        """Makes solar PV predictions for a test set.

        You will have to modify this method in order to use additional test set data variables
        with your model.

        Args:
            features (h5py.File): Solar PV, satellite imagery, weather forecast and air quality forecast features.

        Yields:
            Generator[np.ndarray, Any, None]: A batch of predictions.
        """

        with torch.inference_mode():
            # Select the variables you wish to use here!
            for pv, hrv in self.batch(features, variables=["pv", "hrv"], batch_size=32):
                # Produce solar PV predictions for this batch
                # yield self.model.predict(
                #     (torch.from_numpy(pv).to(device),
                #     torch.from_numpy(hrv).to(device),)
                # )
                yield self.model(
                    (torch.from_numpy(pv).to(device),
                    torch.from_numpy(hrv).to(device),)
                )


if __name__ == "__main__":
    Evaluator().evaluate()
