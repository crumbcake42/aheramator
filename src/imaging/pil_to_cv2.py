from PIL import Image
import cv2
from cv2.typing import MatLike
import numpy as np


def pil_to_cv2(page: Image.Image) -> MatLike:
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
