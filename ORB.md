#SIFT
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# SIFT Keypoint Matching with RANSAC
def sift_keypoint_matching_with_ransac(img1, img2):
    start_time = time.time()

    sift = cv2.SIFT_create()
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)

    # Brute-Force Matcher with KNN
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)

    # Apply Lowe's Ratio Test
    good_matches = [m for m, n in matches if m.distance < 0.6 * n.distance]

    # Extract matched keypoints
    points1 = np.array([keypoints1[m.queryIdx].pt for m in good_matches], dtype=np.float32)
    points2 = np.array([keypoints2[m.trainIdx].pt for m in good_matches], dtype=np.float32)

    # Compute Homography using RANSAC
    H, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 10.0)

    end_time = time.time()
    print(f"SIFT Keypoint Matching and RANSAC Time: {end_time - start_time:.2f} seconds")
    return H, good_matches, keypoints1, keypoints2

# Image Stitching with Blending and Normalization
def stitch_images_with_blending_and_normalization(img1, img2, H):
    start_time = time.time()

    height1, width1, _ = img1.shape
    height2, width2, _ = img2.shape

    # Warp the first image using the homography matrix
    corners_img1 = np.array([[0, 0], [width1, 0], [width1, height1], [0, height1]], dtype=np.float32)
    corners_img1_warped = cv2.perspectiveTransform(corners_img1[None, :, :], H)
    corners_img2 = np.array([[0, 0], [width2, 0], [width2, height2], [0, height2]], dtype=np.float32)

    all_corners = np.vstack((corners_img1_warped[0], corners_img2))
    min_x, min_y = np.int32(all_corners.min(axis=0))
    max_x, max_y = np.int32(all_corners.max(axis=0))

    panorama_width, panorama_height = max_x - min_x, max_y - min_y

    # Offset translation to shift the images into view
    translation_matrix = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]])

    # Warp the first image
    stitched_image = cv2.warpPerspective(img1, translation_matrix @ H, (panorama_width, panorama_height))

    # Overlay the second image
    stitched_image[-min_y:height2 - min_y, -min_x:width2 - min_x] = img2

    # Normalize the stitched image for even brightness
    stitched_image = cv2.normalize(
        stitched_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3
    )

    end_time = time.time()
    print(f"Image Stitching Time: {end_time - start_time:.2f} seconds")
    return stitched_image

# Visualize Matches
def visualize_matches(img1, img2, keypoints1, keypoints2, matches, mask=None):
    matched_img = cv2.drawMatches(
        img1, keypoints1, img2, keypoints2, matches, None,
        matchColor=(0, 255, 0), singlePointColor=None, matchesMask=mask.ravel().tolist() if mask is not None else None
    )
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB))
    plt.title("Matched Keypoints")
    plt.axis("off")
    plt.show()

# Main Code
img1_path = "/content/drive/MyDrive/1_P.jpeg"
img2_path = "/content/drive/MyDrive/2_P.jpeg"

# Load the images in color
img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
img2 = cv2.imread(img2_path, cv2.IMREAD_COLOR)

if img1 is None or img2 is None:
    print("Error: Could not load one or both images. Please check the file paths.")
else:
    # Preprocess Images (optional: resize to same scale)
    img1 = cv2.resize(img1, (800, 600))
    img2 = cv2.resize(img2, (800, 600))

    # Compute Homography
    print("Processing images...")
    total_start_time = time.time()
    H, matches, keypoints1, keypoints2 = sift_keypoint_matching_with_ransac(img1, img2)
    print("Computed Homography Matrix:\n", H)

    # Visualize Matches
    visualize_matches(img1, img2, keypoints1, keypoints2, matches)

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

    total_end_time = time.time()
    print(f"Total Processing Time: {total_end_time - total_start_time:.2f} seconds")
