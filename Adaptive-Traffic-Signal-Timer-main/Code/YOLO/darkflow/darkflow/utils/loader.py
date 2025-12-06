import os
from os.path import basename
import numpy as np
import tensorflow as tf
from .. import dark


# PEP 8: Class names should use CapWords convention.
class BaseLoader(object):
    """
    An interface to work with both .weights and .ckpt files
    for loading, recollecting, and resolving model weights.
    """
    VAR_LAYER = [
        'convolutional', 'connected', 'local',
        'select', 'conv-select',
        'extract', 'conv-extract'
    ]

    def __init__(self, *args):
        self.src_key = []
        self.vals = []
        # The 'load' method is defined in subclasses but called here.
        # This is a valid design pattern, though it can confuse linters.
        self.load(*args)

    def __call__(self, key):
        """Finds and returns a value for a given key."""
        for idx in range(len(key)):
            val = self.find(key, idx)
            if val is not None:
                return val
        return None

    def find(self, key, idx):
        """Helper method to find a matching key."""
        up_to = min(len(self.src_key), 4)
        for i in range(up_to):
            key_b = self.src_key[i]
            if key_b[idx:] == key[idx:]:
                return self.yields(i)
        return None

    def yields(self, idx):
        """Retrieves a value and removes it from the list to prevent reuse."""
        del self.src_key[idx]
        temp = self.vals[idx]
        del self.vals[idx]
        return temp

    def load(self, *args, **kwargs):
        """Placeholder load method to be implemented by subclasses."""
        raise NotImplementedError


class WeightsLoader(BaseLoader):
    """A loader that understands Darknet's .weights files."""

    _W_ORDER = {
        'convolutional': ['biases', 'gamma', 'moving_mean', 'moving_variance', 'kernel'],
        'connected': ['biases', 'weights'],
        'local': ['biases', 'kernels']
    }

    def __init__(self, *args):
        # Initialize instance attributes before calling the parent constructor.
        self.src_layers = None
        super().__init__(*args)

    def load(self, path, src_layers):
        """Loads weights from the specified .weights file."""
        self.src_layers = src_layers
        walker = WeightsWalker(path)

        for i, layer in enumerate(src_layers):
            if layer.type not in self.VAR_LAYER:
                continue

            self.src_key.append([layer])
            # The reference to dark.darknet is correct based on the import structure.
            new_layer = None if walker.eof else dark.darknet.create_darkop(*layer.signature)
            self.vals.append(new_layer)

            if new_layer is None:
                continue

            order = self._W_ORDER[new_layer.type]
            for par in order:
                if par in new_layer.wshape:
                    val = walker.walk(new_layer.wsize[par])
                    new_layer.w[par] = val
            new_layer.finalize(transpose=walker.transpose)

        if walker.path is not None:
            assert walker.offset == walker.size, \
                f'Expected {walker.offset} bytes, but found {walker.size}'
            print(f'Successfully identified {walker.offset} bytes')


class CheckpointLoader(BaseLoader):
    """A loader that understands TensorFlow's .ckpt files."""

    def load(self, ckpt, ignore=None):
        """Loads variables from the specified checkpoint."""
        meta_path = ckpt + '.meta'
        # Using tf.compat.v1 for older TensorFlow 1.x functions.
        with tf.Graph().as_default(), tf.compat.v1.Session().as_default() as sess:
            saver = tf.compat.v1.train.import_meta_graph(meta_path)
            saver.restore(sess, ckpt)
            for var in tf.compat.v1.global_variables():
                name = var.name.split(':')[0]
                packet = [name, var.get_shape().as_list()]
                self.src_key.append(packet)
                self.vals.append(var.eval(session=sess))


def create_loader(path, cfg=None):
    """Factory function to create the appropriate loader based on file type."""
    if path is None or '.weights' in path:
        load_type = WeightsLoader
    else:
        load_type = CheckpointLoader

    return load_type(path, cfg)


class WeightsWalker(object):
    """An incremental reader for float32 binary files like .weights."""

    def __init__(self, path):
        self.eof = False
        self.path = path
        self.offset = 0
        self.size = 0
        self.transpose = False

        if path is None:
            self.eof = True
            return

        self.size = os.path.getsize(path)
        major, minor, _, _ = np.memmap(
            path, shape=(), mode='r', offset=0, dtype='(4)i4,'
        )
        self.transpose = major > 1000 or minor > 1000
        self.offset = 16

    def walk(self, size):
        """Reads a specified number of float32 values from the file."""
        if self.eof:
            return None

        end_point = self.offset + 4 * size
        assert end_point <= self.size, f'Over-read error in {self.path}'

        float32_array = np.memmap(
            self.path, shape=(), mode='r',
            offset=self.offset, dtype=f'({size})float32,'
        )

        self.offset = end_point
        if self.offset == self.size:
            self.eof = True

        return float32_array


def model_name(file_path):
    """Extracts the base model name from a file path."""
    file_name = basename(file_path)
    name_parts = file_name.split('.')

    if len(name_parts) > 1:
        ext = name_parts[-1]
        base_name = '.'.join(name_parts[:-1])

        if ext in ('', 'meta'):  # Checkpoint file
            return '-'.join(base_name.split('-')[:-1])
        if ext == 'weights':
            return base_name

    return file_name
