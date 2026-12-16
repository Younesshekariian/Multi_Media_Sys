import math
import numpy as np 
from PIL import Image
from pathlib import Path
from collections import Counter
from skimage.metrics import peak_signal_noise_ratio

def calculate_entropy(data):

    data = np.array(data).ravel()

    if data.size == 0 :
        return 0.0 

    _ , counts = np.unique(data , return_counts=True)

    probabilites = counts /data.size
    entropy = -np.sum(
        probabilites * np.log2(probabilites)
    )

    return float(entropy)


import numpy as np
from PIL import Image
from pathlib import Path

def image_load(data):

    # If input is a file path
    if isinstance(data, (str, Path)):
        data = Path(data)

        if not data.is_file():
            raise FileNotFoundError(data)

        img = np.array(Image.open(data))

    # If input is already an array
    else:
        img = np.asarray(data)

    return img

def image_entropy(image_path):
        
        img = image_load(image_path)

        if img.ndim ==2:
              entropy = calculate_entropy(img)

              return {
                    'type':"Grayscale" , 
                    'entropy': f"{entropy:.4f}"  , 
                    'width':img.shape[1],
                    'height':img.shape[0],
                    'pixels':img.size

              }
        elif img.ndim ==3 and img.shape[2]>=3:
              rgb  =img[: :,:3 ]

              red_entropy  =calculate_entropy(rgb[:,:,0])
              blue_entropy  =calculate_entropy(rgb[:,:,1])
              blue_entropy  =calculate_entropy(rgb[:,:,2])

              joint_entropy  =calculate_entropy(rgb.reshape(-1,3))

              return {
                     'type':"RGB" , 
                    'red_entropy': red_entropy , 
                    'green_entropy': blue_entropy , 
                    'blue_entropy': blue_entropy , 
                    'joint_entropy': f"{joint_entropy:.4f}" , 
                    'width':img.shape[1],
                    'height':img.shape[0],
                    'pixels':img.shape[0] * img.shape[1]

              }
        else:
              raise ValueError("Unsupported image format or dimensions.")
              
def text_entropy(file_path):

      file_path = Path(file_path)
      if not file_path.is_file():
            raise FileNotFoundError(file_path)
      with open(file_path , 'rb')as file :
            data = file.read()

      if len(data) == 0:
            return {
            "entropy": 0.0,
            "total_bytes": 0,
            "unique_symbols": 0
            }

      entropy  = calculate_entropy(
            np.frombuffer(data , dtype=np.uint8)
      )

      return {
        "entropy": entropy,
        "total_bytes": len(data),
        "unique_symbols": len(set(data))
      }


import numpy as np
from PIL import Image

def MSE(Original_path, reconstructed_path, data_type='image'):

    if data_type == 'image':

        def loader_img(data):

            if isinstance(data, str):
                data = np.array(Image.open(data))

            data = np.asarray(data)

            # Handle RGBA images
            if data.ndim == 3 and data.shape[-1] == 4:
                data = data[..., :3]

            # Convert Boolean images to 0 and 255
            if data.dtype == bool:
                data = data.astype(np.uint8) * 255

            # Convert binary 0/1 images to 0/255
            elif data.size > 0 and data.min() >= 0 and data.max() <= 1:
                data = data.astype(np.float64) * 255

            return data.astype(np.float64)

        def to_gray(img):

            if img.ndim == 2:
                return img

            if img.ndim == 3 and img.shape[-1] == 3:
                return (
                    0.299 * img[..., 0] +
                    0.587 * img[..., 1] +
                    0.114 * img[..., 2]
                )

            raise ValueError("Unsupported image format")

        original = loader_img(Original_path)
        reconstructed = loader_img(reconstructed_path)

        if original.shape[:2] != reconstructed.shape[:2]:
            raise ValueError("Image dimensions must be equal")

        # Convert both images to grayscale if necessary
        if original.ndim != reconstructed.ndim:
            original = to_gray(original)
            reconstructed = to_gray(reconstructed)

        if original.shape != reconstructed.shape:
            raise ValueError("Image shapes are incompatible")

    elif data_type == 'text':

        if isinstance(Original_path, str):
            with open(Original_path, "rb") as f:
                Original_path = f.read()

        if isinstance(reconstructed_path, str):
            with open(reconstructed_path, "rb") as f:
                reconstructed_path = f.read()

        original = np.frombuffer(Original_path, dtype=np.uint8)
        reconstructed = np.frombuffer(reconstructed_path, dtype=np.uint8)

        if original.shape != reconstructed.shape:
            raise ValueError("Text files must have equal byte lengths")

    else:
        raise ValueError("Invalid data_type")

    # Calculate MSE
    mse = np.mean((original - reconstructed) ** 2)

    return mse


def prepare_images(original_path, reconstructed_path):

    def loader(data):

        if isinstance(data, str):
            data = np.array(Image.open(data))

        data = np.asarray(data)

        # Remove Alpha channel
        if data.ndim == 3 and data.shape[-1] == 4:
            data = data[..., :3]

        # Boolean to 0 and 255
        if data.dtype == bool:
            data = data.astype(np.uint8) * 255

        # Binary 0/1 to 0/255
        elif data.size > 0 and data.min() >= 0 and data.max() <= 1:
            data = data.astype(np.float64) * 255

        return data.astype(np.float64)

    original = loader(original_path)
    reconstructed = loader(reconstructed_path)

    # Check spatial dimensions
    if original.shape[:2] != reconstructed.shape[:2]:
        raise ValueError("Image dimensions must be equal")

    def to_gray(img):

        if img.ndim == 2:
            return img

        if img.ndim == 3 and img.shape[-1] == 3:
            return (
                0.299 * img[..., 0] +
                0.587 * img[..., 1] +
                0.114 * img[..., 2]
            )

        raise ValueError("Unsupported image format")

    # Convert both images to grayscale if needed
    if original.ndim != reconstructed.ndim:
        original = to_gray(original)
        reconstructed = to_gray(reconstructed)

    if original.shape != reconstructed.shape:
        raise ValueError("Image shapes are incompatible")

    return original, reconstructed


def PSNR(original_path, reconstructed_path, MAX=255):

    # Prepare images
    original, reconstructed = prepare_images(
        original_path,
        reconstructed_path
    )
    mse = MSE(original_path,reconstructed_path )
    if mse == 0.0:
        return 'inf'
    # Calculate PSNR using library
    psnr = peak_signal_noise_ratio(
        original,
        reconstructed,
        data_range=MAX
    )

    return psnr

# نوشتن PSNR , MSE