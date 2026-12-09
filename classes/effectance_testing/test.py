import cv2

def detect_contours(image_path):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load the image at path: {image_path}")
        return
    
    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to create a binary image
    ret, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    # visualize the binary image
    cv2.imshow('Binary image', thresh)
    cv2.waitKey(0)
    cv2.imwrite('image_thres1.jpg', thresh)
    cv2.destroyAllWindows()

    # detect the contours on the binary image using cv2.CHAIN_APPROX_NONE
    contours, hierarchy = cv2.findContours(image=thresh, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_NONE)
                                      
    # draw contours on the original image   
    image_copy = image.copy()
    cv2.drawContours(image=image_copy, contours=contours, contourIdx=-1, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
                
    # see the results
    cv2.imshow('None approximation', image_copy)
    cv2.waitKey(0)
    cv2.imwrite('contours_none_image1.jpg', image_copy)
    cv2.destroyAllWindows()

    return contours

# Example usage with two images
image1_path = "/Users/jakubmuller/Desktop/vychozi.jpg"  # Replace with your image path
image2_path = "/Users/jakubmuller/Desktop/dosazen.jpg"  # Replace with your image path

contours_image1 = detect_contours(image1_path)
contours_image2 = detect_contours(image2_path)
