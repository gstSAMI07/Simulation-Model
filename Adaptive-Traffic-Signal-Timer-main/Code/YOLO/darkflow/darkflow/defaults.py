import sys


# PEP 8: Class names should use the CapWords convention.
class ArgHandler(dict):
    """
    A custom command-line argument handler.
    This class inherits from dict to store arguments and their values.
    """
    # Special methods to allow accessing dict keys as attributes.
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    _descriptions = {'help, --h, -h': 'show this helpful message and exit'}

    # PEP 8: Function names should be lowercase with underscores.
    def set_defaults(self):
        """Sets the default values for all command-line arguments."""
        self.define('imgdir', './sample_img/', 'path to testing directory with images')
        self.define('binary', './bin/', 'path to .weights directory')
        self.define('config', './cfg/', 'path to .cfg directory')
        # The linter flags 'Cdevkit' as a typo, but it is a specific dataset name.
        self.define('dataset', '../pascal/VOCdevkit/IMG/', 'path to dataset directory')
        self.define('labels', 'labels.txt', 'path to labels file')
        self.define('backup', './ckpt/', 'path to backup folder')
        self.define('summary', '', 'path to TensorBoard summaries directory')
        self.define('annotation', '../pascal/VOCdevkit/ANN/', 'path to annotation directory')
        self.define('threshold', -0.1, 'detection threshold')
        self.define('model', '', 'configuration of choice')
        # 'rmsprop' is a valid optimizer name.
        self.define('trainer', 'rmsprop', 'training algorithm')
        self.define('momentum', 0.0, 'applicable for rmsprop and momentum optimizers')
        self.define('verbalise', True, 'say out loud while building graph')
        self.define('train', False, 'train the whole net')
        self.define('load', '', 'how to initialize the net? From .weights, a checkpoint, or scratch')
        # 'savepb' is a specific term for this application.
        self.define('savepb', False, 'save net and weight to a .pb file')
        self.define('gpu', 0.0, 'how much gpu (from 0.0 to 1.0)')
        self.define('gpuName', '/gpu:0', 'GPU device name')
        self.define('lr', 1e-5, 'learning rate')
        self.define('keep', 20, 'Number of most recent training results to save')
        self.define('batch', 16, 'batch size')
        self.define('epoch', 1000, 'number of epoch')
        self.define('save', 2000, 'save checkpoint every ? training examples')
        self.define('demo', '', 'demo on webcam')
        self.define('queue', 1, 'process demo in batch')
        self.define('json', False, 'Outputs bounding box information in json format.')
        self.define('saveVideo', False, 'Records video from input video or camera')
        self.define('pbLoad', '', 'path to .pb protobuf file (metaLoad must also be specified)')
        self.define('metaLoad', '', 'path to .meta file generated during --savepb that corresponds to .pb file')

    # PEP 8: Argument names should be lowercase.
    def define(self, arg_name, default, description):
        """Defines a single argument with its default value and description."""
        self[arg_name] = default
        self._descriptions[arg_name] = description

    def help(self):
        """Prints the help message and exits."""
        print('Example usage: flow --imgdir sample_img/ --model cfg/yolo.cfg --load bin/yolo.weights')
        print('')
        print('Arguments:')
        # Calculate spacing for aligned descriptions.
        spacing = max([len(i) for i in self._descriptions.keys()]) + 2
        for item, desc in self._descriptions.items():
            current_spacing = spacing - len(item)
            print(f'  --{item}{" " * current_spacing}{desc}')
        print('')
        sys.exit()

    # PEP 8: Function names should be lowercase.
    def parse_args(self, args):
        """Parses the command-line arguments from a list."""
        print('')
        i = 1
        while i < len(args):
            arg = args[i]
            if arg in ('-h', '--h', '--help'):
                self.help()

            if not arg.startswith('--') or len(arg) < 3:
                print(f'ERROR - Invalid argument: {arg}')
                print('Try running flow --help')
                sys.exit()

            # PEP 8: Variable names should be lowercase.
            argument_name = arg[2:]

            if argument_name not in self:
                print(f'ERROR - Unknown argument: {arg}')
                print('Try running flow --help')
                sys.exit()

            # Handle boolean arguments
            if isinstance(self.get(argument_name), bool):
                if (i + 1) < len(args) and args[i + 1].lower() in ('true', 'false'):
                    self[argument_name] = (args[i + 1].lower() == 'true')
                    i += 1
                else:
                    self[argument_name] = True
            # Handle other argument types
            elif (i + 1) < len(args) and not args[i + 1].startswith('--'):
                value_str = args[i + 1]
                try:
                    # Attempt to cast the value to the correct type
                    target_type = type(self[argument_name])
                    if target_type is float:
                        self[argument_name] = float(value_str)
                    elif target_type is int:
                        self[argument_name] = int(value_str)
                    else:
                        self[argument_name] = value_str
                # Use specific exceptions instead of a broad 'except'.
                except ValueError:
                    print(f'ERROR - Expected {target_type.__name__} for argument: {arg}')
                    print('Try running flow --help')
                    sys.exit()
                i += 1
            else:
                print(f'ERROR - Argument {arg} requires a value.')
                print('Try running flow --help')
                sys.exit()

            i += 1
