import os
from .defaults import argHandler  # Import the default arguments
from .net.build import TFNet


def cli_handler(args):
    """
    Handles command-line interface logic for the application.
    """
    # PEP 8 convention: variable names should be lowercase with underscores.
    flags = argHandler()
    flags.setDefaults()
    flags.parseArgs(args)

    # Make sure all necessary directories exist.
    def _get_dir(dirs):
        for d in dirs:
            this_dir = os.path.abspath(os.path.join(os.path.curdir, d))
            if not os.path.exists(this_dir):
                os.makedirs(this_dir)

    # PEP 8 convention: variable names should be lowercase with underscores.
    required_directories = [
        flags.imgdir,
        flags.binary,
        flags.backup,
        os.path.join(flags.imgdir, 'out')
    ]
    if flags.summary:
        required_directories.append(flags.summary)

    _get_dir(required_directories)

    # Fix flags.load to the appropriate type.
    # It's better to catch specific exceptions rather than a broad 'except'.
    try:
        flags.load = int(flags.load)
    except (ValueError, TypeError):
        # This will catch errors if flags.load is not a valid integer string.
        pass

    # The 'tfnet' name is contextually correct, despite the linter's "typo" warning.
    tfnet = TFNet(flags)

    # The "Parameter 'self' unfilled" warning is a linter issue.
    # When calling a method on an instance (like tfnet.camera()), Python
    # automatically passes 'self' as the first argument. The code is correct.
    if flags.demo:
        tfnet.camera()
        exit('Demo stopped, exit.')

    if flags.train:
        print('Enter training ...')
        tfnet.train()
        if not flags.savepb:
            exit('Training finished, exit.')

    if flags.savepb:
        print('Rebuild a constant version ...')
        tfnet.savepb()
        exit('Done')

    tfnet.predict()
