from setuptools import setup, find_packages
from setuptools.extension import Extension
from Cython.Build import cythonize
import numpy
import os
import importlib.util

# --- Correctly load the version using importlib ---
# The 'imp' module is deprecated and has been replaced with 'importlib'.
spec = importlib.util.spec_from_file_location(
    'version', os.path.join('darkflow', 'version.py')
)
version_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_module)
VERSION = version_module.__version__

# --- Define the common extension modules ---
# This avoids repeating the same code for different operating systems.
ext_modules = [
    Extension(
        "darkflow.cython_utils.nms",
        sources=["darkflow/cython_utils/nms.pyx"],
        include_dirs=[numpy.get_include()]
    ),
    Extension(
        "darkflow.cython_utils.cy_yolo2_findboxes",
        sources=["darkflow/cython_utils/cy_yolo2_findboxes.pyx"],
        include_dirs=[numpy.get_include()]
    ),
    Extension(
        "darkflow.cython_utils.cy_yolo_findboxes",
        sources=["darkflow/cython_utils/cy_yolo_findboxes.pyx"],
        include_dirs=[numpy.get_include()]
    )
]

# --- Add OS-specific libraries ---
# For Unix-like systems (e.g., Linux, macOS), the math library 'm' is needed.
# For Windows ('nt'), this is not required.
if os.name != 'nt':
    for ext in ext_modules:
        ext.libraries.append("m")

# --- Main setup configuration ---
setup(
    version=VERSION,
    name='darkflow',
    description='Darkflow',
    license='GPLv3',
    url='https://github.com/thtrieu/darkflow',
    packages=find_packages(),
    scripts=['flow'],
    # The 'cythonize' function compiles the .pyx files into C extensions.
    # The "Unresolved reference" errors for Cython usually indicate that
    # it's not installed in your environment (`pip install cython`).
    ext_modules=cythonize(ext_modules)
)
