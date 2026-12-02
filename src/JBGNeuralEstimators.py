"""Neural-network classifiers (PyTorch through skorch, Keras through scikeras).

302v: moved from JBGTransformers. Only the algorithms that use them import
this module, so ordinary estimators, the server and spawned workers do not
load torch or TensorFlow. JBGTransformers still resolves the old names for
models saved before 302v.
"""
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict

import numpy as np
import torch
from scikeras.wrappers import KerasClassifier
from skorch import NeuralNetClassifier
from skorch.callbacks import Checkpoint
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from tensorflow import keras
from torch import nn, optim

from JBGNeuralNetworks import _NeuralNetwork3PL
from JBGTransformers import LongLabelEncoder


""" ESTIMATOR """
class BaseNeuralNetClassifier(ClassifierMixin, BaseEstimator):
    """ The base neural network classifier """

    OUTPUT_DIR = "output"
    CHECKPOINT_DIR = "nn_checkpoints"

    def __init__(self):

        super().__init__()

        # Check for GPU availability
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Placeholders for the input and output layers
        self.num_features = None
        self.num_classes = None

        # For handling string classes
        self.label_encoder = LongLabelEncoder()

        # The net, this is defined by inheriting classes
        self.net = None

    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get("net") is not None:
            # Skorch supports standard pickle. Encode only that component so
            # outer model artifacts do not traverse Torch optimizer internals.
            state["_jbg_skorch_pickle"] = pickle.dumps(state.pop("net"))
        return state

    def __setstate__(self, state):
        state = state.copy()
        encoded_net = state.pop("_jbg_skorch_pickle", None)
        if encoded_net is not None:
            state["net"] = pickle.loads(encoded_net)
        # Historical artifacts store net directly and require no conversion.
        self.__dict__.update(state)

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float32)
        # Each fit (including clones/folds/retries) owns its checkpoint files.
        # Load the chosen checkpoint inside fit before deleting temporary files.
        self.net = None
        self.__dict__.pop("classes_", None)
        self.__dict__.pop("n_features_in_", None)
        self.classes_ = unique_labels(y)
        self.label_encoder = self.label_encoder.fit(y)
        checkpoint_root = self.history_file_dir
        try:
            checkpoint_root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="fit-", dir=checkpoint_root) as dirname:
                self._checkpoint_fit_dir = Path(dirname)
                self.checkpoint_fit_dir_ = dirname  # diagnostic only; not a reload dependency
                self._setup_net(X, y)
                self.net.fit(X, self.label_encoder.transform(y))
            self.n_features_in_ = X.shape[1]
        except BaseException:
            self.net = None
            self.__dict__.pop("classes_", None)
            raise
        finally:
            self.__dict__.pop("_checkpoint_fit_dir", None)
        return self

    def _prediction_input(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=np.float32)
        # num_features is retained for artifacts saved before revision 116.
        expected = getattr(self, "n_features_in_", self.num_features)
        if X.shape[1] != expected:
            raise ValueError(f"Expected {expected} input features, got {X.shape[1]}.")
        return X

    def predict(self, X):
        X = self._prediction_input(X)
        return self.label_encoder.inverse_transform(self.net.predict(X))

    def predict_proba(self, X):
        X = self._prediction_input(X)
        return self.net.predict_proba(X)


class NNClassifier3PL(BaseNeuralNetClassifier):
    """Skorch classifier; num_hidden_layers counts stages after the first hidden layer."""
    def __init__(self, num_hidden_layers=2, hidden_layer_size=48, activation='tanh', learning_rate=0.001, max_epochs=50, \
        optimizer='adam', dropout_prob=0.1, verbose=True, train_split=True):

        super().__init__()

        # Set internal information variables
        self.num_hidden_layers = num_hidden_layers
        self.hidden_layer_size = hidden_layer_size
        self.activation = activation
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.optimizer = optimizer
        self.dropout_prob = dropout_prob

        self.verbose = verbose
        self.train_split = train_split  # Whether to split the data into training and test sets internally

    def _setup_net(self, X, y):
        self.num_features = X.shape[1]
        self.num_classes = len(unique_labels(y))
        the_net = _NeuralNetwork3PL(
            self.num_features,
            self.num_classes,
            self.num_hidden_layers,
            self.hidden_layer_size,
            self._get_activation_function(self.activation),
            self._get_optimizer(self.optimizer),
            self.dropout_prob
        )

        nn_classifier_kwargs = {
            "max_epochs": self.max_epochs,
            "lr": self.learning_rate,
            "optimizer": self._get_optimizer(self.optimizer),
            "criterion": nn.NLLLoss,
            "batch_size": 128,
            "device": self.device,
            "verbose": self.verbose,
            "callbacks": [self._get_early_stopping_callback()]
        }

        if not self.train_split:
            nn_classifier_kwargs["train_split"] = None

        self.net = NeuralNetClassifier(the_net, **nn_classifier_kwargs)


    def _get_activation_function(self, activation: str):
        mapped = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid
        }

        func = mapped.get(activation)

        if func is not None:
            return func

        raise ValueError(f"Activation function {activation} not recognized!")


    def _get_optimizer(self, optimizer: str):
        mapped = {
            "adam": optim.Adam,
            "sgd": optim.SGD
        }

        func = mapped.get(optimizer)

        if func is not None:
            return func

        raise ValueError(f"Optimizer {optimizer} not recognized!")


    def _get_early_stopping_callback(self):
        """Historical name: restore the best checkpoint, without stopping early."""
        monitor = 'valid_loss_best' if self.train_split else 'train_loss_best'
        dirname = self.history_file_dir

        return Checkpoint(monitor=monitor, dirname=dirname, load_best=True)


    @property
    def history_file_dir(self) -> Path:
        """Active fit's private directory, or the historical checkpoint root."""
        if getattr(self, "_checkpoint_fit_dir", None) is not None:
            return self._checkpoint_fit_dir
        pwd = Path(os.path.dirname(os.path.realpath(__file__)))
        dir = pwd / self.OUTPUT_DIR / self.CHECKPOINT_DIR

        return dir

class MLPKerasClassifier(KerasClassifier):

    def __init__(
        self,
        model=None,
        hidden_layer_sizes=(100, ),
        optimizer="adam",
        optimizer__learning_rate=0.001,
        epochs=50,
        batch_size=32,
        verbose=0,
        **kwargs,
    ):
        self.model = model
        super().__init__(self.model, **kwargs)

        self.hidden_layer_sizes = hidden_layer_sizes
        self.optimizer = optimizer
        self.optimizer__learning_rate = optimizer__learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose

    def _keras_build_fn(self, compile_kwargs: Dict[str, Any]):
        model = keras.Sequential()
        inp = keras.layers.Input(shape=(self.n_features_in_,))
        model.add(inp)
        for hidden_layer_size in self.hidden_layer_sizes:
            layer = keras.layers.Dense(hidden_layer_size, activation="relu")
            model.add(layer)
        if self.target_type_ == "binary":
            n_output_units = 1
            output_activation = "sigmoid"
            loss = "binary_crossentropy"
        elif self.target_type_ == "multiclass":
            n_output_units = self.n_classes_
            output_activation = "softmax"
            loss = "sparse_categorical_crossentropy"
        else:
            raise NotImplementedError(f"Unsupported task type: {self.target_type_}")
        out = keras.layers.Dense(n_output_units, activation=output_activation)
        model.add(out)
        model.compile(loss=loss, optimizer=compile_kwargs["optimizer"])
        return model


def main():
    print("Testing NNClassifier3PL!")

    import numpy as np
    from sklearn.datasets import make_classification
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)

    # This is a toy dataset for binary classification, 1000 data points with 5 features each
    X, y = make_classification(1000, 5, n_classes=2, random_state=0)
    X = X.astype(np.float64)
    y = ["class " + str(elem) for elem in y]

    # Create the net in question
    net = NNClassifier3PL(train_split=True)

    # Fit the net to the data
    net.fit(X, y)

    # Making prediction for first 5 data points of X
    y_pred = net.predict(X[:5])
    print(y_pred)

    # Checking probarbility of each class for first 5 data points of X
    y_proba = net.predict_proba(X[:5])
    print(y_proba)



# Start main
if __name__ == "__main__":
    main()
