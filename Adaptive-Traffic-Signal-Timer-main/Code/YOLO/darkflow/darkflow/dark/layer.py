import numpy as np
from ..utils import loader


class Layer(object):
    """
    The base class for all neural network layers in the model.
    """

    def __init__(self, *args):
        # Unpack the layer type and number from the arguments.
        self._signature = list(args)
        self.type = self._signature[0]
        self.number = self._signature[1]

        # Initialize dictionaries for weights, placeholders, etc.
        self.w = {}  # weights
        self.h = {}  # placeholders

        # 'wshape' and 'wsize' are intentional abbreviations, not typos.
        self.wshape = {}  # weight shape
        self.wsize = {}  # weight size

        # Best practice: Initialize all instance attributes in the constructor.
        self.presenter = None

        # Call helper methods to set up the layer.
        self.setup(*args[2:])
        self.present()  # This will now overwrite self.presenter from None

        # Calculate the size of each weight variable.
        for var in self.wshape:
            shp = self.wshape[var]
            size = np.prod(shp)
            self.wsize[var] = size

    def load(self, src_loader):
        """Loads weights from a given source loader (either .weights or .ckpt)."""
        var_lay = src_loader.VAR_LAYER
        if self.type not in var_lay:
            return

        src_type = type(src_loader)
        if src_type is loader.weights_loader:
            wdict = self.load_weights(src_loader)
        else:
            wdict = self.load_ckpt(src_loader)

        if wdict is not None:
            self.recollect(wdict)

    def load_weights(self, src_loader):
        """Loads weights from a darknet .weights file."""
        val = src_loader([self.presenter])
        return val.w if val is not None else None

    def load_ckpt(self, src_loader):
        """Loads weights from a TensorFlow checkpoint."""
        result = {}
        presenter = self.presenter
        for var in presenter.wshape:
            name = presenter.varsig(var)
            shape = presenter.wshape[var]
            key = [name, shape]
            val = src_loader(key)
            result[var] = val
        return result

    @property
    def signature(self):
        """Returns the full signature of the layer."""
        return self._signature

    # For comparing two layers
    def __eq__(self, other):
        return self.signature == other.signature

    def __ne__(self, other):
        return not self.__eq__(other)

    def varsig(self, var):
        """Generates a variable signature string (e.g., '1-convolutional/weights')."""
        if var not in self.wshape:
            return None
        # 'varsig' is an intentional abbreviation for "variable signature".
        sig = f'{self.number}-{self.type}/{var}'
        return sig

    # --- Methods to be overridden by subclasses ---

    def recollect(self, w):
        """Assigns the loaded weights to the layer."""
        self.w = w

    def present(self):
        """Sets the presenter for the layer (defaults to itself)."""
        self.presenter = self

    def setup(self, *args):
        """Sets up layer-specific attributes."""
        pass

    def finalize(self, *args, **kwargs):
        """Performs final modifications to the weights."""
        pass
