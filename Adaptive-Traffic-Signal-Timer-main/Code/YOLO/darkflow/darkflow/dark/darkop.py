from .layer import Layer
# Import the corrected CapWords class names from the other modules
from .convolution import (
    ConvolutionalLayer, LocalLayer, ConvSelectLayer, ConvExtractLayer
)
from .connected import (
    ConnectedLayer, SelectLayer, ExtractLayer
)


# PEP 8: Class names should use CapWords convention.
class AvgpoolLayer(Layer):
    """An average pooling layer."""
    pass


# PEP 8: Class names should use CapWords convention.
class CropLayer(Layer):
    """A crop layer."""
    pass


# PEP 8: Class names should use CapWords convention.
class MaxpoolLayer(Layer):
    """A max pooling layer."""

    # Best practice: Initialize all instance attributes in the __init__ method.
    def __init__(self, ksize, stride, pad, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stride = stride
        self.ksize = ksize
        self.pad = pad


# PEP 8: Class names should use CapWords convention.
class SoftmaxLayer(Layer):
    """A softmax layer."""

    def __init__(self, groups, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.groups = groups


# PEP 8: Class names should use CapWords convention.
class DropoutLayer(Layer):
    """A dropout layer."""

    def __init__(self, p, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 'pdrop' is a specific key for this application, not a typo.
        self.h['pdrop'] = {
            'feed': p,  # for training
            'dfault': 1.0,  # for testing
            'shape': ()
        }


# PEP 8: Class names should use CapWords convention.
class RouteLayer(Layer):
    """A route layer for feature concatenation."""

    def __init__(self, routes, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.routes = routes


# PEP 8: Class names should use CapWords convention.
class ReorgLayer(Layer):
    """A reorg layer (used in YOLOv2)."""

    def __init__(self, stride, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stride = stride


"""
Darkop Factory
A dictionary that maps layer type strings to their corresponding classes.
"""
# 'darkops' is a project-specific name.
# The dictionary now maps to the corrected CapWords class names.
darkops = {
    'dropout': DropoutLayer,
    'connected': ConnectedLayer,
    'maxpool': MaxpoolLayer,
    'convolutional': ConvolutionalLayer,
    'avgpool': AvgpoolLayer,
    'softmax': SoftmaxLayer,
    'crop': CropLayer,
    'local': LocalLayer,
    'select': SelectLayer,
    'route': RouteLayer,
    'reorg': ReorgLayer,
    'conv-select': ConvSelectLayer,
    'conv-extract': ConvExtractLayer,
    'extract': ExtractLayer
}


def create_darkop(ltype, num, *args):
    """
    Factory function to create a layer instance based on its type string.

    Args:
        ltype (str): The type of the layer (e.g., 'convolutional').
        num (int): The layer number in the network.
        *args: Additional arguments for the layer's constructor.

    Returns:
        An instance of a Layer subclass.
    """
    # 'darkop' and 'ltype' are project-specific names.
    op_class = darkops.get(ltype, Layer)
    # Pass all relevant arguments to the constructor.
    return op_class(ltype=ltype, num=num, *args)
