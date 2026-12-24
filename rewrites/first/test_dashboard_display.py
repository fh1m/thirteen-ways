#!/usr/bin/env python3
"""
Diagnostic test - Check if dashboard is being rendered
"""
import sys
import os

# Test 1: Check imports
print("=" * 60)
print("[TEST 1] Checking imports...")
print("=" * 60)

try:
    import cv2
    print(f"✓ OpenCV imported: {cv2.__version__}")
except Exception as e:
    print(f"✗ Failed to import cv2: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"✓ NumPy imported: {np.__version__}")
except Exception as e:
    print(f"✗ Failed to import numpy: {e}")
    sys.exit(1)

# Test 2: Create a test image and display it
print("\n" + "=" * 60)
print("[TEST 2] Creating test dashboard image...")
print("=" * 60)

try:
    # Create a simple test image (resembling dashboard)
    test_img = np.ones((800, 1920, 3), dtype=np.uint8) * 30  # Dark background
    
    # Add text to show it's working
    cv2.putText(test_img, "DASHBOARD TEST - If you see this, rendering works!", 
                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
    
    print(f"✓ Test image created: shape={test_img.shape}, dtype={test_img.dtype}")
    
    # Test 3: Try to display it
    print("\n" + "=" * 60)
    print("[TEST 3] Attempting to display image with cv2.imshow()...")
    print("=" * 60)
    
    cv2.imshow("Dashboard Test", test_img)
    print("✓ cv2.imshow() call successful (window should appear)")
    print("  Waiting for keypress (press any key to continue)...")
    
    # Wait for a key (with 5 second timeout)
    key = cv2.waitKey(5000)
    print(f"✓ Key pressed: {key}")
    
    cv2.destroyAllWindows()
    print("✓ Window closed")
    
except Exception as e:
    print(f"✗ Error during display test: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("ALL TESTS PASSED - Dashboard rendering should work!")
print("=" * 60)
