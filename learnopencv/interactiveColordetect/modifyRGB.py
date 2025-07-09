import cv2
import argparse
import numpy as np

# Global variables
img = None
original_img = None
combinedResult = None
placeholder = None
cap = None

# RGB threshold values - [min, max] for each channel
rgb_thresholds = {
    'R': [0, 255],      # Red: 0-255
    'G': [0, 255],      # Green: 0-255
    'B': [0, 255]       # Blue: 0-255
}

def showPixelValue(event, x, y, flags, param):
    global img, combinedResult, placeholder, original_img
    
    if event == cv2.EVENT_MOUSEMOVE and original_img is not None:
        # Make sure coordinates are within image bounds
        if x < original_img.shape[1] and y < original_img.shape[0]:
            # Get the value of pixel from the location of mouse in (x,y)
            bgr = original_img[y, x]
            # Convert BGR to RGB for display
            rgb = [bgr[2], bgr[1], bgr[0]]  # BGR to RGB

            # Convert the BGR pixel into other color formats
            ycb = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2YCrCb)[0][0]
            lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2Lab)[0][0]
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            
            # Create an empty placeholder for displaying the values
            placeholder = np.zeros((img.shape[0], 450, 3), dtype=np.uint8)

            # Fill the placeholder with the values of color spaces
            cv2.putText(placeholder, "BGR {}".format(bgr), (20, 50), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "RGB {}".format(rgb), (20, 80), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "HSV {}".format(hsv), (20, 110), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "YCrCb {}".format(ycb), (20, 140), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "LAB {}".format(lab), (20, 170), cv2.FONT_HERSHEY_COMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
            
            # RGB binary mode information
            cv2.putText(placeholder, "RGB Binary Mode", (20, 210), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "RGB Thresholds:", (20, 240), cv2.FONT_HERSHEY_COMPLEX, .6, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"R: {rgb_thresholds['R'][0]}-{rgb_thresholds['R'][1]}", (20, 270), cv2.FONT_HERSHEY_COMPLEX, .6, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"G: {rgb_thresholds['G'][0]}-{rgb_thresholds['G'][1]}", (20, 290), cv2.FONT_HERSHEY_COMPLEX, .6, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, f"B: {rgb_thresholds['B'][0]}-{rgb_thresholds['B'][1]}", (20, 310), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 0, 0), 1, cv2.LINE_AA)
            
            cv2.putText(placeholder, "Controls:", (20, 350), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "Use trackbars to adjust RGB", (20, 370), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "R: Reset, S: Save, P: Print", (20, 390), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "1-6: Color presets", (20, 410), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(placeholder, "ESC: Exit", (20, 430), cv2.FONT_HERSHEY_COMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Add labels for each image section
            original_labeled = original_img.copy()
            binary_labeled = img.copy()
            
            # Add labels to images
            cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(binary_labeled, "RGB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Combine: Original | RGB Binary | Info Panel
            combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
            
            cv2.imshow('RGB Binary Threshold Adjuster', combinedResult)

def update_rgb_binary_image():
    global img, original_img, rgb_thresholds
    
    if original_img is not None:
        # Convert BGR to RGB
        rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Create mask based on RGB thresholds
        lower_rgb = np.array([rgb_thresholds['R'][0], rgb_thresholds['G'][0], rgb_thresholds['B'][0]])
        upper_rgb = np.array([rgb_thresholds['R'][1], rgb_thresholds['G'][1], rgb_thresholds['B'][1]])
        
        mask = cv2.inRange(rgb, lower_rgb, upper_rgb)
        
        # Convert mask to BGR for display
        img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

# Trackbar callback functions
def on_r_min_change(val):
    global rgb_thresholds
    rgb_thresholds['R'][0] = val
    # Ensure min <= max
    if rgb_thresholds['R'][0] > rgb_thresholds['R'][1]:
        rgb_thresholds['R'][1] = rgb_thresholds['R'][0]
        cv2.setTrackbarPos('R Max', 'RGB Controls', rgb_thresholds['R'][1])
    update_rgb_binary_image()

def on_r_max_change(val):
    global rgb_thresholds
    rgb_thresholds['R'][1] = val
    # Ensure min <= max
    if rgb_thresholds['R'][0] > rgb_thresholds['R'][1]:
        rgb_thresholds['R'][0] = rgb_thresholds['R'][1]
        cv2.setTrackbarPos('R Min', 'RGB Controls', rgb_thresholds['R'][0])
    update_rgb_binary_image()

def on_g_min_change(val):
    global rgb_thresholds
    rgb_thresholds['G'][0] = val
    # Ensure min <= max
    if rgb_thresholds['G'][0] > rgb_thresholds['G'][1]:
        rgb_thresholds['G'][1] = rgb_thresholds['G'][0]
        cv2.setTrackbarPos('G Max', 'RGB Controls', rgb_thresholds['G'][1])
    update_rgb_binary_image()

def on_g_max_change(val):
    global rgb_thresholds
    rgb_thresholds['G'][1] = val
    # Ensure min <= max
    if rgb_thresholds['G'][0] > rgb_thresholds['G'][1]:
        rgb_thresholds['G'][0] = rgb_thresholds['G'][1]
        cv2.setTrackbarPos('G Min', 'RGB Controls', rgb_thresholds['G'][0])
    update_rgb_binary_image()

def on_b_min_change(val):
    global rgb_thresholds
    rgb_thresholds['B'][0] = val
    # Ensure min <= max
    if rgb_thresholds['B'][0] > rgb_thresholds['B'][1]:
        rgb_thresholds['B'][1] = rgb_thresholds['B'][0]
        cv2.setTrackbarPos('B Max', 'RGB Controls', rgb_thresholds['B'][1])
    update_rgb_binary_image()

def on_b_max_change(val):
    global rgb_thresholds
    rgb_thresholds['B'][1] = val
    # Ensure min <= max
    if rgb_thresholds['B'][0] > rgb_thresholds['B'][1]:
        rgb_thresholds['B'][0] = rgb_thresholds['B'][1]
        cv2.setTrackbarPos('B Min', 'RGB Controls', rgb_thresholds['B'][0])
    update_rgb_binary_image()

def create_trackbars():
    """Create trackbars for RGB threshold adjustment"""
    # Create a separate window for trackbars
    cv2.namedWindow('RGB Controls', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RGB Controls', 500, 400)
    
    # Create a background image for the trackbar window
    trackbar_bg = np.zeros((400, 500, 3), dtype=np.uint8)
    
    # Add title and instructions
    cv2.putText(trackbar_bg, "RGB Threshold Controls", (150, 30), cv2.FONT_HERSHEY_COMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(trackbar_bg, "Drag sliders to adjust RGB ranges", (100, 60), cv2.FONT_HERSHEY_COMPLEX, .5, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Add color indicators
    cv2.rectangle(trackbar_bg, (50, 80), (80, 110), (0, 0, 255), -1)  # Red
    cv2.putText(trackbar_bg, "Red Channel", (100, 100), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.rectangle(trackbar_bg, (50, 180), (80, 210), (0, 255, 0), -1)  # Green
    cv2.putText(trackbar_bg, "Green Channel", (100, 200), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.rectangle(trackbar_bg, (50, 280), (80, 310), (255, 0, 0), -1)  # Blue
    cv2.putText(trackbar_bg, "Blue Channel", (100, 300), cv2.FONT_HERSHEY_COMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.imshow('RGB Controls', trackbar_bg)
    
    # Create trackbars for each RGB parameter with better spacing
    cv2.createTrackbar('R Min', 'RGB Controls', rgb_thresholds['R'][0], 255, on_r_min_change)
    cv2.createTrackbar('R Max', 'RGB Controls', rgb_thresholds['R'][1], 255, on_r_max_change)
    cv2.createTrackbar('G Min', 'RGB Controls', rgb_thresholds['G'][0], 255, on_g_min_change)
    cv2.createTrackbar('G Max', 'RGB Controls', rgb_thresholds['G'][1], 255, on_g_max_change)
    cv2.createTrackbar('B Min', 'RGB Controls', rgb_thresholds['B'][0], 255, on_b_min_change)
    cv2.createTrackbar('B Max', 'RGB Controls', rgb_thresholds['B'][1], 255, on_b_max_change)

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
        
        # Update RGB binary image
        update_rgb_binary_image()
        
        return True
    return False

def save_current_image():
    global img, original_img, rgb_thresholds
    
    if img is not None and original_img is not None:
        # Convert binary image to grayscale for saving
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Generate filename with timestamp
        import time
        timestamp = int(time.time())
        
        r_range = f"{rgb_thresholds['R'][0]}-{rgb_thresholds['R'][1]}"
        g_range = f"{rgb_thresholds['G'][0]}-{rgb_thresholds['G'][1]}"
        b_range = f"{rgb_thresholds['B'][0]}-{rgb_thresholds['B'][1]}"
        
        # Save both original and binary images
        original_filename = f"original_{timestamp}.jpg"
        binary_filename = f"rgb_binary_R{r_range}_G{g_range}_B{b_range}_{timestamp}.jpg"
        combined_filename = f"combined_{timestamp}.jpg"
        
        cv2.imwrite(original_filename, original_img)
        cv2.imwrite(binary_filename, gray_img)
        
        # Save combined image if available
        if combinedResult is not None:
            cv2.imwrite(combined_filename, combinedResult)
        
        print(f"Images saved:")
        print(f"  Original: {original_filename}")
        print(f"  RGB Binary: {binary_filename}")
        print(f"  Combined: {combined_filename}")

def reset_rgb_thresholds():
    global rgb_thresholds
    rgb_thresholds = {
        'R': [0, 255],
        'G': [0, 255],
        'B': [0, 255]
    }
    
    # Update trackbar positions
    cv2.setTrackbarPos('R Min', 'RGB Controls', rgb_thresholds['R'][0])
    cv2.setTrackbarPos('R Max', 'RGB Controls', rgb_thresholds['R'][1])
    cv2.setTrackbarPos('G Min', 'RGB Controls', rgb_thresholds['G'][0])
    cv2.setTrackbarPos('G Max', 'RGB Controls', rgb_thresholds['G'][1])
    cv2.setTrackbarPos('B Min', 'RGB Controls', rgb_thresholds['B'][0])
    cv2.setTrackbarPos('B Max', 'RGB Controls', rgb_thresholds['B'][1])
    
    update_rgb_binary_image()
    print("RGB thresholds reset to default values")

def print_current_values():
    """Print current RGB threshold values"""
    print(f"\nCurrent RGB Thresholds:")
    print(f"  R: {rgb_thresholds['R'][0]} - {rgb_thresholds['R'][1]}")
    print(f"  G: {rgb_thresholds['G'][0]} - {rgb_thresholds['G'][1]}")
    print(f"  B: {rgb_thresholds['B'][0]} - {rgb_thresholds['B'][1]}")

def set_preset_colors():
    """Set some common color presets for easy testing"""
    presets = {
        'red': {'R': [100, 255], 'G': [0, 100], 'B': [0, 100]},
        'green': {'R': [0, 100], 'G': [100, 255], 'B': [0, 100]},
        'blue': {'R': [0, 100], 'G': [0, 100], 'B': [100, 255]},
        'yellow': {'R': [200, 255], 'G': [200, 255], 'B': [0, 100]},
        'white': {'R': [200, 255], 'G': [200, 255], 'B': [200, 255]},
        'black': {'R': [0, 50], 'G': [0, 50], 'B': [0, 50]}
    }
    
    print("\nColor Presets Available:")
    for i, (color, values) in enumerate(presets.items(), 1):
        print(f"  {i}: {color.title()} - R:{values['R']}, G:{values['G']}, B:{values['B']}")
    
    return presets

def apply_preset(preset_name, presets):
    """Apply a color preset"""
    global rgb_thresholds
    
    if preset_name in presets:
        rgb_thresholds = presets[preset_name].copy()
        
        # Update trackbar positions
        cv2.setTrackbarPos('R Min', 'RGB Controls', rgb_thresholds['R'][0])
        cv2.setTrackbarPos('R Max', 'RGB Controls', rgb_thresholds['R'][1])
        cv2.setTrackbarPos('G Min', 'RGB Controls', rgb_thresholds['G'][0])
        cv2.setTrackbarPos('G Max', 'RGB Controls', rgb_thresholds['G'][1])
        cv2.setTrackbarPos('B Min', 'RGB Controls', rgb_thresholds['B'][0])
        cv2.setTrackbarPos('B Max', 'RGB Controls', rgb_thresholds['B'][1])
        
        update_rgb_binary_image()
        print(f"Applied {preset_name} preset")

if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Camera RGB Binary Threshold Adjuster')
    parser.add_argument('--camera', type=int, default=1, help='Camera index (default: 1)')
    args = parser.parse_args()
    
    # Initialize camera
    if not init_camera(args.camera):
        exit(1)
    
    # Create main window
    cv2.namedWindow('RGB Binary Threshold Adjuster', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RGB Binary Threshold Adjuster', 1250, 400)
    cv2.setMouseCallback('RGB Binary Threshold Adjuster', showPixelValue)
    
    # Create trackbars
    create_trackbars()
    
    # Set up color presets
    presets = set_preset_colors()
    
    print("=" * 60)
    print("RGB Binary Threshold Adjuster")
    print("=" * 60)
    print("\n🎛️  TRACKBAR CONTROLS:")
    print("  📊 Use sliders in 'RGB Controls' window to adjust thresholds")
    print("     - R Min/Max: Red channel range")
    print("     - G Min/Max: Green channel range")
    print("     - B Min/Max: Blue channel range")
    print("\n⌨️  KEYBOARD SHORTCUTS:")
    print("  R: Reset all thresholds to default [0-255]")
    print("  S: Save current images (original + binary + combined)")
    print("  P: Print current RGB threshold values")
    print("  1-6: Apply color presets:")
    print("       1=Red, 2=Green, 3=Blue, 4=Yellow, 5=White, 6=Black")
    print("  ESC: Exit program")
    print("\n🖼️  DISPLAY LAYOUT:")
    print("  Original | RGB Binary | Info Panel")
    print("  Move mouse over image to see pixel values")
    print("\n📖 RGB COLOR SPACE:")
    print("  R: Red channel (0-255)")
    print("  G: Green channel (0-255)")
    print("  B: Blue channel (0-255)")
    print("=" * 60)
    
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
                    cv2.putText(binary_labeled, "RGB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled, placeholder])
                    cv2.imshow('RGB Binary Threshold Adjuster', combinedResult)
                else:
                    # Fallback display without info panel
                    original_labeled = original_img.copy()
                    binary_labeled = img.copy()
                    
                    cv2.putText(original_labeled, "Original", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(binary_labeled, "RGB Binary", (10, 25), cv2.FONT_HERSHEY_COMPLEX, .7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    combinedResult = np.hstack([original_labeled, binary_labeled])
                    cv2.imshow('RGB Binary Threshold Adjuster', combinedResult)
            
            # Handle key presses
            k = cv2.waitKey(1) & 0xFF
            
            # Reset thresholds
            if k == ord('r'):
                reset_rgb_thresholds()
            
            # Save image
            elif k == ord('s'):
                save_current_image()
            
            # Print current values
            elif k == ord('p'):
                print_current_values()
            
            # Apply color presets
            elif k == ord('1'):
                apply_preset('red', presets)
            elif k == ord('2'):
                apply_preset('green', presets)
            elif k == ord('3'):
                apply_preset('blue', presets)
            elif k == ord('4'):
                apply_preset('yellow', presets)
            elif k == ord('5'):
                apply_preset('white', presets)
            elif k == ord('6'):
                apply_preset('black', presets)
            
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
