#AKAZE
import time
import numpy as np
import cv2
import imutils
import os
from google.colab.patches import cv2_imshow

class Panorama:
    def __init__(self):
        # Initialize the feature detector and matcher
        self.descriptor = cv2.AKAZE_create()
        self.matcher = cv2.DescriptorMatcher_create("BruteForce-Hamming")

    def stitch_images(self, images, lowe_ratio=0.75, max_threshold=4.0, match_status=False):
        """Stitch two images together and return the panorama."""
        (imageB, imageA) = images
        keypoints_A, features_A = self.detect_keypoints_and_features(imageA)
        keypoints_B, features_B = self.detect_keypoints_and_features(imageB)

        # Match the keypoints between the images
        matches_data = self.match_keypoints(keypoints_A, keypoints_B, features_A, features_B, lowe_ratio, max_threshold)
        if matches_data is None:
            return None

        matches, homography, status = matches_data

        # Get the result image after applying warp perspective
        result_image = self.apply_perspective_warp(imageA, imageB, homography)

        # Ensure result image is large enough to hold both images
        result_image[0:imageB.shape[0], 0:imageB.shape[1]] = imageB

        # Feather blend to reduce seams
        result_image = self.feather_blend(result_image, imageA, imageB)

        # Visualize the matches if requested
        if match_status:
            match_image = self.draw_matches(imageA, imageB, keypoints_A, keypoints_B, matches, status)
            return result_image, match_image

        return result_image

    def detect_keypoints_and_features(self, image):
        """Detect keypoints and compute features using AKAZE."""
        keypoints, features = self.descriptor.detectAndCompute(image, None)
        keypoints = np.float32([kp.pt for kp in keypoints])  # Extract keypoints as coordinates
        return keypoints, features

    def match_keypoints(self, keypoints_A, keypoints_B, features_A, features_B, lowe_ratio, max_threshold):
        """Match keypoints using Lowe's ratio test and compute homography."""
        all_matches = self.find_all_matches(features_A, features_B)
        valid_matches = self.filter_valid_matches(all_matches, lowe_ratio)

        if len(valid_matches) <= 4:  # Minimum 4 matches are needed for homography computation
            return None

        points_A = np.float32([keypoints_A[i] for (_, i) in valid_matches])
        points_B = np.float32([keypoints_B[i] for (i, _) in valid_matches])

        homography, status = self.compute_homography(points_A, points_B, max_threshold)
        return valid_matches, homography, status

    def find_all_matches(self, features_A, features_B):
        """Find all possible matches using knn with brute force matcher."""
        return self.matcher.knnMatch(features_A, features_B, 2)

    def filter_valid_matches(self, all_matches, lowe_ratio):
        """Apply Lowe's ratio test to filter out poor matches."""
        valid_matches = []
        for match in all_matches:
            if len(match) == 2 and match[0].distance < match[1].distance * lowe_ratio:
                valid_matches.append((match[0].trainIdx, match[0].queryIdx))
        return valid_matches

    def compute_homography(self, points_A, points_B, max_threshold):
        """Compute homography using RANSAC (or MSAC)."""
        return cv2.findHomography(points_A, points_B, method=cv2.USAC_MAGSAC, ransacReprojThreshold=max_threshold)

    def apply_perspective_warp(self, imageA, imageB, homography):
        """Apply warp perspective to the image using the homography matrix."""
        # Compute the total width of the panorama
        total_width = imageA.shape[1] + imageB.shape[1]
        total_height = max(imageA.shape[0], imageB.shape[0])  # Choose the maximum height
        return cv2.warpPerspective(imageA, homography, (total_width, total_height))

    def feather_blend(self, stitched_image, imageA, imageB):
        """Feather blend overlapping regions to reduce visible seams."""
        maskA = np.zeros(stitched_image.shape[:2], dtype=np.float32)
        maskB = np.zeros(stitched_image.shape[:2], dtype=np.float32)

        maskA[:imageA.shape[0], :imageA.shape[1]] = 1
        maskB[:imageB.shape[0], :imageB.shape[1]] = 1

        # Create a blending mask for overlapping regions
        blend_mask = cv2.addWeighted(maskA, 0.5, maskB, 0.5, 0)

        # Expand dimensions to match the color channels of the stitched image
        blend_mask = np.dstack([blend_mask] * 3)

        # Blend the images using the mask
        stitched_image = stitched_image.astype(np.float32) * blend_mask
        stitched_image = cv2.normalize(stitched_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        return stitched_image

    def draw_matches(self, imageA, imageB, keypoints_A, keypoints_B, matches, status):
        """Draw lines between matched keypoints on the images."""
        (hA, wA) = imageA.shape[:2]
        (hB, wB) = imageB.shape[:2]
        vis = np.zeros((max(hA, hB), wA + wB, 3), dtype="uint8")
        vis[0:hA, 0:wA] = imageA
        vis[0:hB, wA:] = imageB

        for ((trainIdx, queryIdx), s) in zip(matches, status):
            if s == 1:
                ptA = (int(keypoints_A[queryIdx][0]), int(keypoints_A[queryIdx][1]))
                ptB = (int(keypoints_B[trainIdx][0]) + wA, int(keypoints_B[trainIdx][1]))
                cv2.line(vis, ptA, ptB, (0, 255, 0), 1)
        return vis

# Main function to read images and stitch them into a panorama
def main():
    # Ensure the output directory exists
    if not os.path.exists("output"):
        os.makedirs("output")

    # Directly add image paths
    filenames = [
        "/content/drive/MyDrive/PANO/1.png",  # Path to the first image
        "/content/drive/MyDrive/PANO/2.png",  # Path to the second image
    ]

    images = [cv2.imread(filename) for filename in filenames]

    # Resize the images to have a consistent width and height
    for i in range(len(images)):
        images[i] = imutils.resize(images[i], width=400)  # Resize to a consistent width of 400px

    # Measure execution time
    start_time = time.time()

    panorama = Panorama()

    if len(images) == 2:
        result, matched_points = panorama.stitch_images([images[0], images[1]], match_status=True)
    else:
        result, matched_points = panorama.stitch_images([images[-2], images[-1]], match_status=True)
        for i in range(len(images) - 2):
            result, matched_points = panorama.stitch_images([images[len(images) - i - 3], result], match_status=True)

    end_time = time.time()

    # Display and save the results
    cv2_imshow(matched_points)
    cv2_imshow(result)

    cv2.imwrite("output/matched_points.jpg", matched_points)
    cv2.imwrite("output/panorama_image.jpg", result)

    print(f"Execution time: {end_time - start_time:.2f} seconds")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
