import cv2
import argparse
import numpy as np

# Global variables
img = None
original_img = None
combinedResult = None
placeholder = None
cap = None

# YCrCb threshold values - [min, max] for each channel
ycrcb_thresholds = {
    'Y': [0, 255],      # Luminance: 0-255
    'Cr': [0, 255],     # Red Chroma: 0-255
    'Cb': [0, 255]      # Blue Chroma: 0-255
}

def showPixelValue(event, x, y, flags, param):
    global img, combinedResult, placeholder, original_img
    
    if event == cv2.EVENT_MOUSEMOVE and original_img is not None:
        # Make sure coordinates are within image bounds
        if x < original_img.shape[1] and y < original_img.shape[0]:
            # Get the value of pixel from the location of mouse in (x,y)
            bgr = original_img[y, x]

            # Convert the BGR pixel into other color formats
            ycrcb = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2YCrCb)[0][0]
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2Lab)[0][0]
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            
            # Create an empty placeholder for displaying the values
            placeholder = np.zeros((img.shape[0], 450, 3), dtype=np.uint8)

            # Fill the placeholder with the values of color spaces
            cv2.putText(placeholder, "BGR {}".format(bgr), (20, 50), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "HSV {}".format(hsv), (20, 90), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "YCrCb {}".format(ycrcb), (20, 130), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "LAB {}".format(lab), (20, 170), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            
            # YCrCb binary mode information
            cv2.putText(placeholder, "YCrCb Binary Mode", (20, 210), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "YCrCb Thresholds:", (20, 240), cv2.FONT_HERSHEY_COMPLEX, .6, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"Y: {ycrcb_thresholds['Y'][0]}-{ycrcb_thresholds['Y'][1]}", (20, 270), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"Cr: {ycrcb_thresholds['Cr'][0]}-{ycrcb_thresholds['Cr'][1]}", (20, 290), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"Cb: {ycrcb_thresholds['Cb'][0]}-{ycrcb_thresholds['Cb'][1]}", (20, 310), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            
            cv2.putText(placeholder, "Controls:", (20, 350), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "Use trackbars to adjust YCrCb", (20, 370), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "R: Reset thresholds", (20, 390), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "S: Save Image", (20, 410), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "ESC: Exit", (20, 430), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Add labels for each image section
            original_labeled = original_img.copy()
            binary_labeled = img.copy()
            
            # Add labels to images
            cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(binary_labeled, "YCrCb Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Combine: Original | YCrCb Binary | Info Panel
            combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
            
            cv2.imshow('YCrCb Binary Threshold Adjuster', combinedResult)

def update_ycrcb_binary_image():
    global img, original_img, ycrcb_thresholds
    
    if original_img is not None:
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(original_img, cv2.COLOR_BGR2YCrCb)
        
        # Create mask based on YCrCb thresholds
        lower_ycrcb = np.array([ycrcb_thresholds['Y'][0], ycrcb_thresholds['Cr'][0], ycrcb_thresholds['Cb'][0]])
        upper_ycrcb = np.array([ycrcb_thresholds['Y'][1], ycrcb_thresholds['Cr'][1], ycrcb_thresholds['Cb'][1]])
        
        mask = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
        
        # Convert mask to BGR for display
        img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

# Trackbar callback functions
def on_y_min_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Y'][0] = val
    # Ensure min <= max
    if ycrcb_thresholds['Y'][0] > ycrcb_thresholds['Y'][1]:
        ycrcb_thresholds['Y'][1] = ycrcb_thresholds['Y'][0]
        cv2.setTrackbarPos('Y Max', 'YCrCb Controls', ycrcb_thresholds['Y'][1])
    update_ycrcb_binary_image()

def on_y_max_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Y'][1] = val
    # Ensure min <= max
    if ycrcb_thresholds['Y'][0] > ycrcb_thresholds['Y'][1]:
        ycrcb_thresholds['Y'][0] = ycrcb_thresholds['Y'][1]
        cv2.setTrackbarPos('Y Min', 'YCrCb Controls', ycrcb_thresholds['Y'][0])
    update_ycrcb_binary_image()

def on_cr_min_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Cr'][0] = val
    # Ensure min <= max
    if ycrcb_thresholds['Cr'][0] > ycrcb_thresholds['Cr'][1]:
        ycrcb_thresholds['Cr'][1] = ycrcb_thresholds['Cr'][0]
        cv2.setTrackbarPos('Cr Max', 'YCrCb Controls', ycrcb_thresholds['Cr'][1])
    update_ycrcb_binary_image()

def on_cr_max_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Cr'][1] = val
    # Ensure min <= max
    if ycrcb_thresholds['Cr'][0] > ycrcb_thresholds['Cr'][1]:
        ycrcb_thresholds['Cr'][0] = ycrcb_thresholds['Cr'][1]
        cv2.setTrackbarPos('Cr Min', 'YCrCb Controls', ycrcb_thresholds['Cr'][0])
    update_ycrcb_binary_image()

def on_cb_min_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Cb'][0] = val
    # Ensure min <= max
    if ycrcb_thresholds['Cb'][0] > ycrcb_thresholds['Cb'][1]:
        ycrcb_thresholds['Cb'][1] = ycrcb_thresholds['Cb'][0]
        cv2.setTrackbarPos('Cb Max', 'YCrCb Controls', ycrcb_thresholds['Cb'][1])
    update_ycrcb_binary_image()

def on_cb_max_change(val):
    global ycrcb_thresholds
    ycrcb_thresholds['Cb'][1] = val
    # Ensure min <= max
    if ycrcb_thresholds['Cb'][0] > ycrcb_thresholds['Cb'][1]:
        ycrcb_thresholds['Cb'][0] = ycrcb_thresholds['Cb'][1]
        cv2.setTrackbarPos('Cb Min', 'YCrCb Controls', ycrcb_thresholds['Cb'][0])
    update_ycrcb_binary_image()

def create_trackbars():
    """Create trackbars for YCrCb threshold adjustment"""
    # Create a separate window for trackbars
    cv2.namedWindow('YCrCb Controls', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('YCrCb Controls', 400, 300)
    
    # Create trackbars for each YCrCb parameter
    cv2.createTrackbar('Y Min', 'YCrCb Controls', ycrcb_thresholds['Y'][0], 255, on_y_min_change)
    cv2.createTrackbar('Y Max', 'YCrCb Controls', ycrcb_thresholds['Y'][1], 255, on_y_max_change)
    cv2.createTrackbar('Cr Min', 'YCrCb Controls', ycrcb_thresholds['Cr'][0], 255, on_cr_min_change)
    cv2.createTrackbar('Cr Max', 'YCrCb Controls', ycrcb_thresholds['Cr'][1], 255, on_cr_max_change)
    cv2.createTrackbar('Cb Min', 'YCrCb Controls', ycrcb_thresholds['Cb'][0], 255, on_cb_min_change)
    cv2.createTrackbar('Cb Max', 'YCrCb Controls', ycrcb_thresholds['Cb'][1], 255, on_cb_max_change)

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
        
        # Update YCrCb binary image
        update_ycrcb_binary_image()
        
        return True
    return False

def save_current_image():
    global img, original_img, ycrcb_thresholds
    
    if img is not None and original_img is not None:
        # Convert binary image to grayscale for saving
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Generate filename with timestamp
        import time
        timestamp = int(time.time())
        
        y_range = f"{ycrcb_thresholds['Y'][0]}-{ycrcb_thresholds['Y'][1]}"
        cr_range = f"{ycrcb_thresholds['Cr'][0]}-{ycrcb_thresholds['Cr'][1]}"
        cb_range = f"{ycrcb_thresholds['Cb'][0]}-{ycrcb_thresholds['Cb'][1]}"
        
        # Save both original and binary images
        original_filename = f"original_{timestamp}.jpg"
        binary_filename = f"ycrcb_binary_Y{y_range}_Cr{cr_range}_Cb{cb_range}_{timestamp}.jpg"
        combined_filename = f"combined_{timestamp}.jpg"
        
        cv2.imwrite(original_filename, original_img)
        cv2.imwrite(binary_filename, gray_img)
        
        # Save combined image if available
        if combinedResult is not None:
            cv2.imwrite(combined_filename, combinedResult)
        
        print(f"Images saved:")
        print(f"  Original: {original_filename}")
        print(f"  YCrCb Binary: {binary_filename}")
        print(f"  Combined: {combined_filename}")

def reset_ycrcb_thresholds():
    global ycrcb_thresholds
    ycrcb_thresholds = {
        'Y': [0, 255],
        'Cr': [0, 255],
        'Cb': [0, 255]
    }
    
    # Update trackbar positions
    cv2.setTrackbarPos('Y Min', 'YCrCb Controls', ycrcb_thresholds['Y'][0])
    cv2.setTrackbarPos('Y Max', 'YCrCb Controls', ycrcb_thresholds['Y'][1])
    cv2.setTrackbarPos('Cr Min', 'YCrCb Controls', ycrcb_thresholds['Cr'][0])
    cv2.setTrackbarPos('Cr Max', 'YCrCb Controls', ycrcb_thresholds['Cr'][1])
    cv2.setTrackbarPos('Cb Min', 'YCrCb Controls', ycrcb_thresholds['Cb'][0])
    cv2.setTrackbarPos('Cb Max', 'YCrCb Controls', ycrcb_thresholds['Cb'][1])
    
    update_ycrcb_binary_image()
    print("YCrCb thresholds reset to default values")

def print_current_values():
    """Print current YCrCb threshold values"""
    print(f"Current YCrCb Thresholds:")
    print(f"  Y: {ycrcb_thresholds['Y'][0]} - {ycrcb_thresholds['Y'][1]}")
    print(f"  Cr: {ycrcb_thresholds['Cr'][0]} - {ycrcb_thresholds['Cr'][1]}")
    print(f"  Cb: {ycrcb_thresholds['Cb'][0]} - {ycrcb_thresholds['Cb'][1]}")

def set_skin_detection_preset():
    """Set skin detection preset values"""
    global ycrcb_thresholds
    
    # Typical skin color ranges in YCrCb
    ycrcb_thresholds = {
        'Y': [0, 255],      # Full luminance range
        'Cr': [133, 173],   # Red chroma range for skin
        'Cb': [77, 127]     # Blue chroma range for skin
    }
    
    # Update trackbar positions
    cv2.setTrackbarPos('Y Min', 'YCrCb Controls', ycrcb_thresholds['Y'][0])
    cv2.setTrackbarPos('Y Max', 'YCrCb Controls', ycrcb_thresholds['Y'][1])
    cv2.setTrackbarPos('Cr Min', 'YCrCb Controls', ycrcb_thresholds['Cr'][0])
    cv2.setTrackbarPos('Cr Max', 'YCrCb Controls', ycrcb_thresholds['Cr'][1])
    cv2.setTrackbarPos('Cb Min', 'YCrCb Controls', ycrcb_thresholds['Cb'][0])
    cv2.setTrackbarPos('Cb Max', 'YCrCb Controls', ycrcb_thresholds['Cb'][1])
    
    update_ycrcb_binary_image()
    print("Applied skin detection preset")

if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Camera YCrCb Binary Threshold Adjuster')
    parser.add_argument('--camera', type=int, default=1, help='Camera index (default: 1)')
    args = parser.parse_args()
    
    # Initialize camera
    if not init_camera(args.camera):
        exit(1)
    
    # Create main window
    cv2.namedWindow('YCrCb Binary Threshold Adjuster', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('YCrCb Binary Threshold Adjuster', 1250, 400)
    cv2.setMouseCallback('YCrCb Binary Threshold Adjuster', showPixelValue)
    
    # Create trackbars
    create_trackbars()
    
    print("YCrCb Binary Threshold Adjuster Controls:")
    print("  Use trackbars in 'YCrCb Controls' window to adjust thresholds")
    print("  R: Reset all thresholds to default")
    print("  S: Save current images (original + binary + combined)")
    print("  P: Print current YCrCb values")
    print("  T: Apply skin detection preset")
    print("  ESC: Exit")
    print("\nDisplay Layout: Original | YCrCb Binary | Info Panel")
    print("YCrCb Controls: Use trackbars to adjust Y/Cr/Cb min/max values")
    print("\nYCrCb Color Space Information:")
    print("  Y: Luminance/Brightness (0-255)")
    print("  Cr: Red Chroma (0-255, 128=neutral)")
    print("  Cb: Blue Chroma (0-255, 128=neutral)")
    print("\nSkin Detection Tip: Press 'T' to apply skin detection preset")
    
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
                    cv2.putText(binary_labeled, "YCrCb Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
                    cv2.imshow('YCrCb Binary Threshold Adjuster', combinedResult)
                else:
                    # Fallback display without info panel
                    original_labeled = original_img.copy()
                    binary_labeled = img.copy()
                    
                    cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(binary_labeled, "YCrCb Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled])
                    cv2.imshow('YCrCb Binary Threshold Adjuster', combinedResult)
            
            # Handle key presses
            k = cv2.waitKey(1) & 0xFF
            
            # Reset thresholds
            if k == ord('r'):
                reset_ycrcb_thresholds()
            
            # Save image
            elif k == ord('s'):
                save_current_image()
            
            # Print current values
            elif k == ord('p'):
                print_current_values()
            
            # Apply skin detection preset
            elif k == ord('t'):
                set_skin_detection_preset()
            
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
