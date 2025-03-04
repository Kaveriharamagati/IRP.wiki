
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Improved SIFT Keypoint Matching with RANSAC
def sift_keypoint_matching_with_ransac(img1, img2):
    sift = cv2.SIFT_create()
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]

    points1 = np.array([keypoints1[m.queryIdx].pt for m in good_matches], dtype=np.float32)
    points2 = np.array([keypoints2[m.trainIdx].pt for m in good_matches], dtype=np.float32)

    # Compute Homography using RANSAC
    H, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 5.0)
    return H, good_matches, keypoints1, keypoints2

# Image Stitching with Blending and Normalization
def stitch_images_with_blending_and_normalization(img1, img2, H):
    # Warp the first image onto the second
    height1, width1, _ = img1.shape
    height2, width2, _ = img2.shape

    # Calculate the size of the stitched canvas
    panorama_width = width1 + width2
    panorama_height = max(height1, height2)

    # Warp the first image
    stitched_image = cv2.warpPerspective(img1, H, (panorama_width, panorama_height))

    # Blend the images
    stitched_image[0:height2, 0:width2] = cv2.addWeighted(
        stitched_image[0:height2, 0:width2], 0.5, img2, 0.5, 0
    )

    # Normalize the stitched image for even brightness
    stitched_image = cv2.normalize(
        stitched_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3
    )

    return stitched_image

# Main Code
img1_path = "/content/drive/MyDrive/PANO/5.png"
img2_path = "/content/drive/MyDrive/PANO/6.png"

# Load the images in color
img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
img2 = cv2.imread(img2_path, cv2.IMREAD_COLOR)

if img1 is None or img2 is None:
    print("Error: Could not load one or both images. Please check the file paths.")
else:
    # Compute Homography
    print("Processing images...")
    H, matches, keypoints1, keypoints2 = sift_keypoint_matching_with_ransac(img1, img2)
    print("Computed Homography Matrix:\n", H)

    # Stitch Images
    print("Stitching images...")
    stitched_image = stitch_images_with_blending_and_normalization(img1, img2, H)

    # Display the Stitched Image
    plt.figure(figsize=(12, 8))
    plt.title("Stitched Image")
    stitched_image_rgb = cv2.cvtColor(stitched_image, cv2.COLOR_BGR2RGB)
    plt.imshow(stitched_image_rgb)
    plt.axis("off")
    plt.show()

    # Save the Stitched Image
    output_path = "/content/drive/MyDrive/PANO/stitched_image_color_normalized.png"
    cv2.imwrite(output_path, stitched_image)
    print(f"Stitched image saved at: {output_path}")
