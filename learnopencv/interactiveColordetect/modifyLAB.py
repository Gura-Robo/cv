import cv2
import argparse
import numpy as np

# Global variables
img = None
original_img = None
combinedResult = None
placeholder = None
cap = None

# LAB threshold values - [min, max] for each channel
lab_thresholds = {
    'L': [0, 255],      # Lightness: 0-255
    'A': [0, 255],      # Green-Red: 0-255
    'B': [0, 255]       # Blue-Yellow: 0-255
}

def showPixelValue(event, x, y, flags, param):
    global img, combinedResult, placeholder, original_img
    
    if event == cv2.EVENT_MOUSEMOVE and original_img is not None:
        # Make sure coordinates are within image bounds
        if x < original_img.shape[1] and y < original_img.shape[0]:
            # Get the value of pixel from the location of mouse in (x,y)
            bgr = original_img[y, x]

            # Convert the BGR pixel into other color formats
            ycb = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2YCrCb)[0][0]
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2Lab)[0][0]
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            
            # Create an empty placeholder for displaying the values
            placeholder = np.zeros((img.shape[0], 450, 3), dtype=np.uint8)

            # Fill the placeholder with the values of color spaces
            cv2.putText(placeholder, "BGR {}".format(bgr), (20, 50), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "HSV {}".format(hsv), (20, 90), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "YCrCb {}".format(ycb), (20, 130), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "LAB {}".format(lab), (20, 170), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            
            # LAB binary mode information
            cv2.putText(placeholder, "LAB Binary Mode", (20, 210), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "LAB Thresholds:", (20, 240), cv2.FONT_HERSHEY_COMPLEX, .6, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"L: {lab_thresholds['L'][0]}-{lab_thresholds['L'][1]}", (20, 270), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"A: {lab_thresholds['A'][0]}-{lab_thresholds['A'][1]}", (20, 290), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"B: {lab_thresholds['B'][0]}-{lab_thresholds['B'][1]}", (20, 310), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            
            cv2.putText(placeholder, "Controls:", (20, 350), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "Use trackbars to adjust LAB", (20, 370), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "R: Reset thresholds", (20, 390), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "S: Save Image", (20, 410), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "ESC: Exit", (20, 430), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Add labels for each image section
            original_labeled = original_img.copy()
            binary_labeled = img.copy()
            
            # Add labels to images
            cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(binary_labeled, "LAB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Combine: Original | LAB Binary | Info Panel
            combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
            
            cv2.imshow('LAB Binary Threshold Adjuster', combinedResult)

def update_lab_binary_image():
    global img, original_img, lab_thresholds
    
    if original_img is not None:
        # Convert to LAB
        lab = cv2.cvtColor(original_img, cv2.COLOR_BGR2Lab)
        
        # Create mask based on LAB thresholds
        lower_lab = np.array([lab_thresholds['L'][0], lab_thresholds['A'][0], lab_thresholds['B'][0]])
        upper_lab = np.array([lab_thresholds['L'][1], lab_thresholds['A'][1], lab_thresholds['B'][1]])
        
        mask = cv2.inRange(lab, lower_lab, upper_lab)
        
        # Convert mask to BGR for display
        img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

# Trackbar callback functions
def on_l_min_change(val):
    global lab_thresholds
    lab_thresholds['L'][0] = val
    # Ensure min <= max
    if lab_thresholds['L'][0] > lab_thresholds['L'][1]:
        lab_thresholds['L'][1] = lab_thresholds['L'][0]
        cv2.setTrackbarPos('L Max', 'LAB Controls', lab_thresholds['L'][1])
    update_lab_binary_image()

def on_l_max_change(val):
    global lab_thresholds
    lab_thresholds['L'][1] = val
    # Ensure min <= max
    if lab_thresholds['L'][0] > lab_thresholds['L'][1]:
        lab_thresholds['L'][0] = lab_thresholds['L'][1]
        cv2.setTrackbarPos('L Min', 'LAB Controls', lab_thresholds['L'][0])
    update_lab_binary_image()

def on_a_min_change(val):
    global lab_thresholds
    lab_thresholds['A'][0] = val
    # Ensure min <= max
    if lab_thresholds['A'][0] > lab_thresholds['A'][1]:
        lab_thresholds['A'][1] = lab_thresholds['A'][0]
        cv2.setTrackbarPos('A Max', 'LAB Controls', lab_thresholds['A'][1])
    update_lab_binary_image()

def on_a_max_change(val):
    global lab_thresholds
    lab_thresholds['A'][1] = val
    # Ensure min <= max
    if lab_thresholds['A'][0] > lab_thresholds['A'][1]:
        lab_thresholds['A'][0] = lab_thresholds['A'][1]
        cv2.setTrackbarPos('A Min', 'LAB Controls', lab_thresholds['A'][0])
    update_lab_binary_image()

def on_b_min_change(val):
    global lab_thresholds
    lab_thresholds['B'][0] = val
    # Ensure min <= max
    if lab_thresholds['B'][0] > lab_thresholds['B'][1]:
        lab_thresholds['B'][1] = lab_thresholds['B'][0]
        cv2.setTrackbarPos('B Max', 'LAB Controls', lab_thresholds['B'][1])
    update_lab_binary_image()

def on_b_max_change(val):
    global lab_thresholds
    lab_thresholds['B'][1] = val
    # Ensure min <= max
    if lab_thresholds['B'][0] > lab_thresholds['B'][1]:
        lab_thresholds['B'][0] = lab_thresholds['B'][1]
        cv2.setTrackbarPos('B Min', 'LAB Controls', lab_thresholds['B'][0])
    update_lab_binary_image()

def create_trackbars():
    """Create trackbars for LAB threshold adjustment"""
    # Create a separate window for trackbars
    cv2.namedWindow('LAB Controls', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('LAB Controls', 400, 300)
    
    # Create trackbars for each LAB parameter
    cv2.createTrackbar('L Min', 'LAB Controls', lab_thresholds['L'][0], 255, on_l_min_change)
    cv2.createTrackbar('L Max', 'LAB Controls', lab_thresholds['L'][1], 255, on_l_max_change)
    cv2.createTrackbar('A Min', 'LAB Controls', lab_thresholds['A'][0], 255, on_a_min_change)
    cv2.createTrackbar('A Max', 'LAB Controls', lab_thresholds['A'][1], 255, on_a_max_change)
    cv2.createTrackbar('B Min', 'LAB Controls', lab_thresholds['B'][0], 255, on_b_min_change)
    cv2.createTrackbar('B Max', 'LAB Controls', lab_thresholds['B'][1], 255, on_b_max_change)

def init_camera(camera_index=0):
    global cap
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return False
    
    # Set camera properties (optional)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    return True

def capture_frame():
    global original_img, cap
    
    if cap is None or not cap.isOpened():
        return False
    
    ret, frame = cap.read()
    if ret:
        # Resize frame to consistent size
        original_img = cv2.resize(frame, (400, 400))
        
        # Update LAB binary image
        update_lab_binary_image()
        
        return True
    return False

def save_current_image():
    global img, original_img, lab_thresholds
    
    if img is not None and original_img is not None:
        # Convert binary image to grayscale for saving
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Generate filename with timestamp
        import time
        timestamp = int(time.time())
        
        l_range = f"{lab_thresholds['L'][0]}-{lab_thresholds['L'][1]}"
        a_range = f"{lab_thresholds['A'][0]}-{lab_thresholds['A'][1]}"
        b_range = f"{lab_thresholds['B'][0]}-{lab_thresholds['B'][1]}"
        
        # Save both original and binary images
        original_filename = f"original_{timestamp}.jpg"
        binary_filename = f"lab_binary_L{l_range}_A{a_range}_B{b_range}_{timestamp}.jpg"
        combined_filename = f"combined_{timestamp}.jpg"
        
        cv2.imwrite(original_filename, original_img)
        cv2.imwrite(binary_filename, gray_img)
        
        # Save combined image if available
        if combinedResult is not None:
            cv2.imwrite(combined_filename, combinedResult)
        
        print(f"Images saved:")
        print(f"  Original: {original_filename}")
        print(f"  LAB Binary: {binary_filename}")
        print(f"  Combined: {combined_filename}")

def reset_lab_thresholds():
    global lab_thresholds
    lab_thresholds = {
        'L': [0, 255],
        'A': [0, 255],
        'B': [0, 255]
    }
    
    # Update trackbar positions
    cv2.setTrackbarPos('L Min', 'LAB Controls', lab_thresholds['L'][0])
    cv2.setTrackbarPos('L Max', 'LAB Controls', lab_thresholds['L'][1])
    cv2.setTrackbarPos('A Min', 'LAB Controls', lab_thresholds['A'][0])
    cv2.setTrackbarPos('A Max', 'LAB Controls', lab_thresholds['A'][1])
    cv2.setTrackbarPos('B Min', 'LAB Controls', lab_thresholds['B'][0])
    cv2.setTrackbarPos('B Max', 'LAB Controls', lab_thresholds['B'][1])
    
    update_lab_binary_image()
    print("LAB thresholds reset to default values")

def print_current_values():
    """Print current LAB threshold values"""
    print(f"Current LAB Thresholds:")
    print(f"  L: {lab_thresholds['L'][0]} - {lab_thresholds['L'][1]}")
    print(f"  A: {lab_thresholds['A'][0]} - {lab_thresholds['A'][1]}")
    print(f"  B: {lab_thresholds['B'][0]} - {lab_thresholds['B'][1]}")

if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Camera LAB Binary Threshold Adjuster')
    parser.add_argument('--camera', type=int, default=1, help='Camera index (default: 1)')
    args = parser.parse_args()
    
    # Initialize camera
    if not init_camera(args.camera):
        exit(1)
    
    # Create main window
    cv2.namedWindow('LAB Binary Threshold Adjuster', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('LAB Binary Threshold Adjuster', 1250, 400)
    cv2.setMouseCallback('LAB Binary Threshold Adjuster', showPixelValue)
    
    # Create trackbars
    create_trackbars()
    
    print("LAB Binary Threshold Adjuster Controls:")
    print("  Use trackbars in 'LAB Controls' window to adjust thresholds")
    print("  R: Reset all thresholds to default")
    print("  S: Save current images (original + binary + combined)")
    print("  P: Print current LAB values")
    print("  ESC: Exit")
    print("\nDisplay Layout: Original | LAB Binary | Info Panel")
    print("LAB Controls: Use trackbars to adjust L/A/B min/max values")
    print("\nLAB Color Space Information:")
    print("  L: Lightness (0-255)")
    print("  A: Green-Red axis (0-255)")
    print("  B: Blue-Yellow axis (0-255)")
    
    try:
        while True:
            # Capture frame from camera
            if not capture_frame():
                print("Error: Failed to capture frame")
                break
            
            # Display the image
            if img is not None and original_img is not None:
                if placeholder is not None:
                    # Add labels to images
                    original_labeled = original_img.copy()
                    binary_labeled = img.copy()
                    
                    cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(binary_labeled, "LAB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
                    cv2.imshow('LAB Binary Threshold Adjuster', combinedResult)
                else:
                    # Fallback display without info panel
                    original_labeled = original_img.copy()
                    binary_labeled = img.copy()
                    
                    cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(binary_labeled, "LAB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled])
                    cv2.imshow('LAB Binary Threshold Adjuster', combinedResult)
            
            # Handle key presses
            k = cv2.waitKey(1) & 0xFF
            
            # Reset thresholds
            if k == ord('r'):
                reset_lab_thresholds()
            
            # Save image
            elif k == ord('s'):
                save_current_image()
            
            # Print current values
            elif k == ord('p'):
                print_current_values()
            
            # Exit
            elif k == 27:  # ESC key
                print("Exiting...")
                break
    
    except KeyboardInterrupt:
        print("\nCtrl+C pressed. Exiting...")
    
    finally:
        # Clean up
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
