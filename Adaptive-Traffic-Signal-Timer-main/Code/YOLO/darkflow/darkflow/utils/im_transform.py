import cv2
import numpy as np


def recolor_image(im, alpha=0.1):
    """
    Applies random color augmentation to an image.

    Args:
        im (np.ndarray): The input image.
        alpha (float): The strength of the color amplification.

    Returns:
        np.ndarray: The augmented image as a uint8 array.
    """
    # Generate random transformation values for each color channel.
    t = np.random.uniform(size=3) * 2. - 1.

    # Randomly amplify each channel.
    im = im * (1 + t * alpha)

    # Apply a random power-law transformation.
    max_val = 255. * (1 + alpha)
    power = 1. + (np.random.uniform() * 2 - 1) * 0.5
    im = cv2.pow(im / max_val, power)

    # Scale back to 0-255 and convert to uint8.
    return np.array(im * 255., np.uint8)


def affine_transform_image(im):
    """
    Applies random scaling, translation, and flipping to an image.

    Args:
        im (np.ndarray): The input image.

    Returns:
        tuple: A tuple containing:
            - The transformed image (np.ndarray).
            - The original image shape ([w, h, c]).
            - The transformation parameters ([scale, [offset_x, offset_y], flip]).
    """
    h, w, c = im.shape

    # --- Random Scaling and Translation ---
    scale = np.random.uniform() / 10. + 1.
    max_offset_x = (scale - 1.) * w
    max_offset_y = (scale - 1.) * h
    offset_x = int(np.random.uniform() * max_offset_x)
    offset_y = int(np.random.uniform() * max_offset_y)

    # Apply scaling.
    im = cv2.resize(im, (0, 0), fx=scale, fy=scale)

    # Apply translation by cropping.
    im = im[offset_y: (offset_y + h), offset_x: (offset_x + w)]

    # --- Random Flipping ---
    flip = np.random.binomial(1, 0.5)
    if flip:
        im = cv2.flip(im, 1)  # Horizontal flip

    transform_params = [scale, [offset_x, offset_y], flip]
    original_shape = [w, h, c]

    return im, original_shape, transform_params
