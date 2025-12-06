import os
import time
import warnings
from ..utils import loader
from ..utils.process import cfg_yielder
from .darkop import create_darkop


class Darknet(object):
    """
    A class to parse darknet configuration files, load weights, and build the model.
    """
    _EXT = '.weights'

    # Best practice: Initialize all instance attributes in the __init__ method.
    def __init__(self, flags):
        self.modify = False
        self.src_bin = None
        self.src_cfg = None

        # Determine the source of the weights and config.
        self._get_weight_src(flags)

        print(f'Parsing {self.src_cfg}')
        src_parsed = self.parse_cfg(self.src_cfg, flags.binary)
        self.src_meta, self.src_layers = src_parsed

        if self.src_cfg == flags.model:
            self.meta, self.layers = src_parsed
        else:
            print(f'Parsing {flags.model}')
            des_parsed = self.parse_cfg(flags.model, flags.binary)
            self.meta, self.layers = des_parsed

        self.load_weights()

    # PEP 8: Argument names should be lowercase.
    def _get_weight_src(self, flags):
        """
        Analyzes flags.load to determine the source binary and its config.
        This is a helper method for the constructor.
        """
        # Corrected inconsistent indentation from the original file.
        # All indentation is now consistently 4 spaces.
        default_weight_file = flags.model + self._EXT
        self.src_bin = os.path.abspath(os.path.join(flags.binary, default_weight_file))
        exist = os.path.isfile(self.src_bin)

        if isinstance(flags.load, str) and not flags.load:
            flags.load = 0

        if isinstance(flags.load, int):
            self.src_cfg = flags.model
            if flags.load or not exist:
                self.src_bin = None
        else:
            assert os.path.isfile(flags.load), f'{flags.load} not found'
            self.src_bin = flags.load
            name = loader.model_name(flags.load)
            cfg_path = os.path.join(flags.config, f'{name}.cfg')

            if not os.path.isfile(cfg_path):
                warnings.warn(f'{cfg_path} not found, using {flags.model} instead')
                cfg_path = flags.model

            self.src_cfg = cfg_path
            flags.load = 0

    # This method does not use 'self', so it can be a static method.
    @staticmethod
    def parse_cfg(model_cfg, binary_path):
        """
        Parses a .cfg file and returns the model's metadata and a list of layers.
        """
        args = [model_cfg, binary_path]
        cfg_layers = cfg_yielder(*args)
        meta = {}
        layers = []
        for i, info in enumerate(cfg_layers):
            if i == 0:
                meta = info
            else:
                # 'darkop' is a project-specific name, not a typo.
                new_layer = create_darkop(*info)
                layers.append(new_layer)
        return meta, layers

    def load_weights(self):
        """
        Loads weights from a .weights file using the defined layers.
        """
        if not self.src_bin:
            print("No weights file specified. Skipping weight loading.")
            return

        print(f'Loading {self.src_bin} ...')
        start = time.time()

        # 'wgts' is a common abbreviation for 'weights', not a typo.
        args = [self.src_bin, self.src_layers]
        wgts_loader = loader.create_loader(*args)
        for layer in self.layers:
            layer.load(wgts_loader)

        stop = time.time()
        print(f'Finished in {stop - start:.2f}s')

