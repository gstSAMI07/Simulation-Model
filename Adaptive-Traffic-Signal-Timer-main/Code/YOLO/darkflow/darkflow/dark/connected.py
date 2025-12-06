import numpy as np
from .layer import Layer


# PEP 8: Class names should use CapWords convention.
class ExtractLayer(Layer):
    """
    A layer that extracts a subset of weights and biases from a previous layer.
    """

    # It is best practice to initialize all instance attributes in the __init__ method.
    def __init__(self, old_inp, old_out, activation, inp=None, out=None):
        super().__init__()  # Call the parent class's constructor
        if inp is None:
            inp = range(old_inp)

        self.activation = activation
        self.old_inp = old_inp
        self.old_out = old_out
        self.inp = inp
        self.out = out
        # 'wshape' is a deliberate name, not a typo.
        self.wshape = {
            'biases': [len(self.out)],
            'weights': [len(self.inp), len(self.out)]
        }
        self.presenter = None  # Initialize presenter attribute

    @property
    def signature(self):
        sig = ['connected']
        sig += self._signature[1:-2]
        return sig

    def present(self):
        args = self.signature
        # The presenter is now an instance of the corrected ConnectedLayer class.
        self.presenter = ConnectedLayer(*args)

    def recollect(self, val):
        w = val['weights']
        b = val['biases']
        if w is None:
            self.w = val
            return

        w = np.take(w, self.inp, 0)
        w = np.take(w, self.out, 1)
        b = np.take(b, self.out)

        assert w.shape == tuple(self.wshape['weights']), \
            f"Weight dimension mismatch in {self._signature} recollect"
        assert b.shape == tuple(self.wshape['biases']), \
            f"Biases dimension mismatch in {self._signature} recollect"

        self.w['weights'] = w
        self.w['biases'] = b


# PEP 8: Class names should use CapWords convention.
class SelectLayer(Layer):
    """
    A layer that selects and combines specific weights and biases.
    """

    def __init__(self, inp, old, activation, inp_idx, out, keep, train):
        super().__init__()
        self.old = old
        self.keep = keep
        self.train = train
        self.inp_idx = inp_idx
        self.activation = activation

        inp_dim = inp
        if inp_idx is not None:
            inp_dim = len(inp_idx)

        self.inp = inp_dim
        self.out = out
        self.wshape = {
            'biases': [out],
            'weights': [inp_dim, out]
        }
        self.presenter = None

    @property
    def signature(self):
        sig = ['connected']
        sig += self._signature[1:-4]
        return sig

    def present(self):
        args = self.signature
        self.presenter = ConnectedLayer(*args)

    def recollect(self, val):
        w = val['weights']
        b = val['biases']
        if w is None:
            self.w = val
            return

        if self.inp_idx is not None:
            w = np.take(w, self.inp_idx, 0)

        keep_b = np.take(b, self.keep)
        keep_w = np.take(w, self.keep, 1)
        train_b = b[self.train:]
        train_w = w[:, self.train:]

        self.w['biases'] = np.concatenate((keep_b, train_b), axis=0)
        self.w['weights'] = np.concatenate((keep_w, train_w), axis=1)


# PEP 8: Class names should use CapWords convention.
class ConnectedLayer(Layer):
    """
    A standard fully connected layer.
    """

    def __init__(self, input_size, output_size, activation):
        super().__init__()
        self.activation = activation
        self.inp = input_size
        self.out = output_size
        self.wshape = {
            'biases': [self.out],
            'weights': [self.inp, self.out]
        }

    # The signature should match the base 'Layer' class.
    # Assuming the base method is finalize(self, **kwargs) or similar.
    # Here, we add a 'transpose' parameter with a default value.
    def finalize(self, transpose=False, **kwargs):
        weights = self.w.get('weights')
        if weights is None:
            return

        shp = self.wshape['weights']
        if not transpose:
            weights = weights.reshape(shp[::-1])
            weights = weights.transpose([1, 0])
        else:
            weights = weights.reshape(shp)

        self.w['weights'] = weights
