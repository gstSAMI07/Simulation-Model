import numpy as np
from .layer import Layer


# PEP 8: Class names should use CapWords convention.
class LocalLayer(Layer):
    """
    A locally connected layer.
    """

    # Best practice: Initialize all instance attributes in the __init__ method.
    def __init__(self, ksize, c, n, stride, pad, w_, h_, activation):
        super().__init__()
        self.pad = pad * int(ksize / 2)
        self.activation = activation
        self.stride = stride
        self.ksize = ksize
        self.h_out = h_
        self.w_out = w_

        # 'dnshape' and 'wshape' are deliberate names, not typos.
        self.dnshape = [h_ * w_, n, c, ksize, ksize]
        self.wshape = {
            'biases': [h_ * w_ * n],
            'kernels': [h_ * w_, ksize, ksize, c, n]
        }

    # The signature should match the base 'Layer' class.
    def finalize(self, **kwargs):
        weights = self.w.get('kernels')
        if weights is None:
            return
        weights = weights.reshape(self.dnshape)
        weights = weights.transpose([0, 3, 4, 2, 1])
        self.w['kernels'] = weights


# PEP 8: Class names should use CapWords convention.
class ConvExtractLayer(Layer):
    """
    A convolutional layer that extracts a subset of kernels and biases.
    """

    def __init__(self, ksize, c, n, stride, pad, batch_norm, activation, inp=None, out=None):
        super().__init__()
        if inp is None:
            inp = range(c)
        if out is None:
            out = range(n)

        self.activation = activation
        self.batch_norm = batch_norm
        self.stride = stride
        self.ksize = ksize
        self.pad = pad
        self.inp = inp
        self.out = out
        self.wshape = {
            'biases': [len(out)],
            'kernel': [ksize, ksize, len(inp), len(out)]
        }
        self.presenter = None

    @property
    def signature(self):
        sig = ['convolutional']
        sig += self._signature[1:-2]
        return sig

    def present(self):
        args = self.signature
        self.presenter = ConvolutionalLayer(*args)

    def recollect(self, w):
        if w is None:
            self.w = w
            return

        k = w['kernel']
        b = w['biases']
        k = np.take(k, self.inp, 2)
        k = np.take(k, self.out, 3)
        b = np.take(b, self.out)

        assert k.shape == tuple(self.wshape['kernel']), \
            f"Kernel dimension mismatch in {self._signature} recollect"
        assert b.shape == tuple(self.wshape['biases']), \
            f"Biases dimension mismatch in {self._signature} recollect"

        self.w['kernel'] = k
        self.w['biases'] = b


# PEP 8: Class names should use CapWords convention.
class ConvSelectLayer(Layer):
    """
    A convolutional layer that selects specific kernels and biases.
    """

    def __init__(self, ksize, c, n, stride, pad, batch_norm, activation, keep_idx, real_n):
        super().__init__()
        self.batch_norm = bool(batch_norm)
        self.activation = activation
        self.keep_idx = keep_idx
        self.stride = stride
        self.ksize = ksize
        self.pad = pad
        self.wshape = {
            'biases': [real_n],
            'kernel': [ksize, ksize, c, real_n]
        }
        if self.batch_norm:
            self.wshape.update({
                'moving_variance': [real_n],
                'moving_mean': [real_n],
                'gamma': [real_n]
            })
        self.presenter = None

    @property
    def signature(self):
        sig = ['convolutional']
        sig += self._signature[1:-2]
        return sig

    def present(self):
        args = self.signature
        self.presenter = ConvolutionalLayer(*args)

    def recollect(self, w):
        if w is None:
            self.w = w
            return

        idx = self.keep_idx
        self.w['kernel'] = np.take(w['kernel'], idx, 3)
        self.w['biases'] = np.take(w['biases'], idx)

        if self.batch_norm:
            self.w['moving_mean'] = np.take(w['moving_mean'], idx)
            self.w['moving_variance'] = np.take(w['moving_variance'], idx)
            self.w['gamma'] = np.take(w['gamma'], idx)


# PEP 8: Class names should use CapWords convention.
class ConvolutionalLayer(Layer):
    """
    A standard convolutional layer.
    """

    def __init__(self, ksize, c, n, stride, pad, batch_norm, activation):
        super().__init__()
        self.batch_norm = bool(batch_norm)
        self.activation = activation
        self.stride = stride
        self.ksize = ksize
        self.pad = pad
        self.dnshape = [n, c, ksize, ksize]  # darknet shape
        self.wshape = {
            'biases': [n],
            'kernel': [ksize, ksize, c, n]
        }
        if self.batch_norm:
            self.wshape.update({
                'moving_variance': [n],
                'moving_mean': [n],
                'gamma': [n]
            })

    # The signature should match the base 'Layer' class.
    def finalize(self, **kwargs):
        """Handle darknet weight format."""
        kernel = self.w.get('kernel')
        if kernel is None:
            return
        kernel = kernel.reshape(self.dnshape)
        kernel = kernel.transpose([2, 3, 1, 0])
        self.w['kernel'] = kernel
