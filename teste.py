import cv2 as cv
import numpy as np

image_path = "C:\\Users\\User\\Pictures\\Screenshots\\Bicudo2.png"

# Load the image
image = cv.imread(image_path)
if image is None:
    print("Error: Could not load image.")
    exit()

# Display the image in a window
cv.imshow('Image', image)
cv.waitKey(0)  # Wait for a key press to close the window
cv.destroyAllWindows()