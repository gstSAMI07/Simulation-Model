from os.path import basename
from . import vanilla
from . import yolo
from . import yolov2


# PEP 8: Class names should use CapWords convention.
class Framework(object):
    """
    Base framework class that defines the default methods and structure.
    """
    # Assigning methods from the 'vanilla' module as defaults.
    constructor = vanilla.constructor
    loss = vanilla.train.loss

    # PEP 8: Argument names should be lowercase.
    def __init__(self, meta, flags):
        model_name = basename(meta['model'])
        model_name = '.'.join(model_name.split('.')[:-1])
        meta['name'] = model_name

        # The 'unfilled parameter' warning is a linter error;
        # the constructor is called correctly from the factory.
        self.constructor(meta, flags)

    # This method doesn't use 'self', so it should be a static method.
    @staticmethod
    def is_inp(file_name):
        """
        A default check for input files.
        The 'file_name' parameter is kept for signature consistency,
        even if it's not used in this default implementation.
        """
        return True


class YOLO(Framework):
    """
    A framework subclass for YOLO (You Only Look Once) models.
    It overrides the default methods with YOLO-specific implementations.
    """
    constructor = yolo.constructor
    parse = yolo.data.parse
    shuffle = yolo.data.shuffle
    preprocess = yolo.predict.preprocess
    postprocess = yolo.predict.postprocess
    loss = yolo.train.loss
    is_inp = yolo.misc.is_inp
    profile = yolo.misc.profile
    # Accessing '_batch' is a style choice; it's a "protected" member.
    _batch = yolo.data._batch
    resize_input = yolo.predict.resize_input
    # 'findboxes' is a specific function name, not a typo.
    findboxes = yolo.predict.findboxes
    process_box = yolo.predict.process_box


class YOLOv2(Framework):
    """
    A framework subclass for YOLOv2 models.
    """
    constructor = yolo.constructor
    parse = yolo.data.parse
    shuffle = yolov2.data.shuffle
    preprocess = yolo.predict.preprocess
    loss = yolov2.train.loss
    is_inp = yolo.misc.is_inp
    postprocess = yolov2.predict.postprocess
    _batch = yolov2.data._batch
    resize_input = yolo.predict.resize_input
    findboxes = yolov2.predict.findboxes
    process_box = yolo.predict.process_box


"""
Framework Factory
"""

# A dictionary to map model types from the config file to the appropriate class.
TYPES = {
    '[detection]': YOLO,
    '[region]': YOLOv2
}


def create_framework(meta, flags):
    """
    Factory function that creates an instance of the correct framework class.

    Args:
        meta (dict): The metadata from the model's configuration.
        flags (object): The command-line arguments.

    Returns:
        An instance of a Framework subclass.
    """
    net_type = meta['type']
    # Get the correct class from the dictionary, defaulting to the base Framework.
    framework_class = TYPES.get(net_type, Framework)
    return framework_class(meta, flags)
