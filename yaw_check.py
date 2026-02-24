"""
FANUC Box Orientation Detection & PR Update - AUTO MODE
No user interaction required - runs fully automatically
"""

import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO
from underautomation.fanuc.fanuc_robot import FanucRobot
from underautomation.fanuc.connection_parameters import ConnectionParameters
import sys
import time
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════
MODEL_PATH = r"C:\Users\sree karpaga\Downloads\best.pt"
ROBOT_IP   = "192.168.1.2"
TELNET_PASSWORD = "TELNET1234567"
PR_NUMBER  = 9
CONF_THRESHOLD = 0.70
CAMERA_WARMUP_FRAMES = 10

# Display settings
SHOW_IMAGE = True           # Set to False to skip display entirely
IMAGE_DISPLAY_TIME = 2000   # Milliseconds (2 seconds)
SAVE_IMAGE = True           # Save detection image to file

# ═══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_yaw_from_mask(mask_xy):
    """Extract yaw angle from segmentation mask"""
    if mask_xy is None or len(mask_xy) < 5:
        return 0.0

    contour = mask_xy.astype(np.float32)
    rect = cv2.minAreaRect(contour)
    angle = rect[2]
    
    box_width, box_height = rect[1]
    
    if box_height > box_width:
        angle += 90
    
    return round(float(angle), 2)


def draw_detection(image, mask, yaw, box_id=1):
    """Draw detection visualization on image"""
    contour = mask.astype(np.int32)
    cv2.drawContours(image, [contour], -1, (0, 255, 0), 2)
    
    rect = cv2.minAreaRect(mask.astype(np.float32))
    box_pts = cv2.boxPoints(rect).astype(np.int32)
    cv2.drawContours(image, [box_pts], -1, (0, 0, 255), 2)
    
    cx = int(mask[:, 0].mean())
    cy = int(mask[:, 1].mean())
    
    cv2.circle(image, (cx, cy), 5, (255, 0, 255), -1)
    
    cv2.putText(image, f"Box {box_id}", 
                (cx - 40, cy - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(image, f"Yaw: {yaw:.1f} deg", 
                (cx - 50, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return cx, cy


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PROGRAM
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("="*80)
    print("FANUC BOX ORIENTATION DETECTION - AUTOMATIC MODE")
    print("="*80)
    print(f"Robot IP: {ROBOT_IP}")
    print(f"Target PR: PR[{PR_NUMBER}]")
    print(f"Auto-continue: ENABLED (no user input required)")
    print("="*80)
    
    # ───────────────────────────────────────────────────────────────────────
    # STEP 1: CONNECT TO ROBOT
    # ───────────────────────────────────────────────────────────────────────
    print(f"\n[1/5] Connecting to robot...")
    
    try:
        robot = FanucRobot()
        params = ConnectionParameters(ROBOT_IP)
        params.snpx.enable = True
        params.telnet.enable = True
        params.telnet.telnet_kcl_password = TELNET_PASSWORD
        
        robot.connect(params)
        
        if not robot.snpx.connected:
            raise Exception("SNPX connection failed")
        
        print("  ✓ Connected")
        
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        sys.exit(1)
    
    # ───────────────────────────────────────────────────────────────────────
    # STEP 2: READ CURRENT PR
    # ───────────────────────────────────────────────────────────────────────
    print(f"\n[2/5] Reading PR[{PR_NUMBER}]...")
    
    try:
        pr_original = robot.snpx.position_registers.read(PR_NUMBER)
        cart = pr_original.cartesian_position
        
        pr_x = float(cart.x)
        pr_y = float(cart.y)
        pr_z = float(cart.z)
        pr_w = float(cart.w)
        pr_p = float(cart.p)
        pr_r_original = float(cart.r)
        
        print(f"  ✓ PR[{PR_NUMBER}] current values:")
        print(f"     Position: X={pr_x:.2f}, Y={pr_y:.2f}, Z={pr_z:.2f}")
        print(f"     Orientation: W={pr_w:.2f}, P={pr_p:.2f}, R={pr_r_original:.2f}")
        
    except Exception as e:
        print(f"  ✗ Read failed: {e}")
        robot.disconnect()
        sys.exit(1)
    
    # ───────────────────────────────────────────────────────────────────────
    # STEP 3: CAPTURE CAMERA FRAME
    # ───────────────────────────────────────────────────────────────────────
    print(f"\n[3/5] Capturing camera frame...")
    
    try:
        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        
        pipeline.start(cfg)
        
        # Warmup
        for _ in range(CAMERA_WARMUP_FRAMES):
            pipeline.wait_for_frames()
        
        # Capture
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        
        if not color_frame:
            raise Exception("No color frame")
        
        color_img = np.asanyarray(color_frame.get_data())
        pipeline.stop()
        
        print(f"  ✓ Captured: {color_img.shape[1]}x{color_img.shape[0]}")
        
    except Exception as e:
        print(f"  ✗ Camera error: {e}")
        robot.disconnect()
        sys.exit(1)
    
    # ───────────────────────────────────────────────────────────────────────
    # STEP 4: DETECT BOX AND CALCULATE YAW
    # ───────────────────────────────────────────────────────────────────────
    print(f"\n[4/5] Running YOLO detection...")
    
    try:
        model = YOLO(MODEL_PATH)
        results = model(color_img, conf=CONF_THRESHOLD, verbose=False)
        
        detected_yaw = None
        detection_image = color_img.copy()
        
        for r in results:
            if r.masks is None:
                print("  ⚠ No masks found")
                break
            
            print(f"  ✓ Found {len(r.masks)} box(es)")
            
            for i, mask in enumerate(r.masks.xy):
                if len(mask) < 5:
                    continue
                
                yaw = get_yaw_from_mask(mask)
                cx, cy = draw_detection(detection_image, mask, yaw, i+1)
                
                print(f"     Box {i+1}: Center=({cx},{cy}), Yaw={yaw:.2f}°")
                
                if detected_yaw is None:
                    detected_yaw = yaw
                    break
            
            break
        
        # Save image to file
        if SAVE_IMAGE:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detection_{timestamp}.png"
            cv2.imwrite(filename, detection_image)
            print(f"  ✓ Saved: {filename}")
        
        # Display image briefly (auto-close)
        if SHOW_IMAGE:
            cv2.imshow("Detection Result (auto-closing)", detection_image)
            print(f"  → Displaying for {IMAGE_DISPLAY_TIME/1000:.1f} seconds...")
            cv2.waitKey(IMAGE_DISPLAY_TIME)  # Auto-close after timeout
            cv2.destroyAllWindows()
        
        if detected_yaw is None:
            print("\n  ✗ No box detected!")
            robot.disconnect()
            sys.exit(1)
        
        print(f"\n  ✅ Detected yaw: {detected_yaw:.2f}°")
        
    except Exception as e:
        print(f"  ✗ Detection error: {e}")
        robot.disconnect()
        sys.exit(1)
    
    # ───────────────────────────────────────────────────────────────────────
    # STEP 5: UPDATE PR WITH DETECTED YAW
    # ───────────────────────────────────────────────────────────────────────
    print(f"\n[5/5] Updating PR[{PR_NUMBER}]...")
    
    try:
        pr_new = robot.snpx.position_registers.read(PR_NUMBER)
        
        pr_new.cartesian_position.x = float(pr_x)
        pr_new.cartesian_position.y = float(pr_y)
        pr_new.cartesian_position.z = float(pr_z)
        pr_new.cartesian_position.w = float(pr_w)
        pr_new.cartesian_position.p = float(pr_p)
        pr_new.cartesian_position.r = float(detected_yaw)
        
        print(f"     R: {pr_r_original:.2f}° → {detected_yaw:.2f}°")
        
        robot.snpx.position_registers.write(PR_NUMBER, pr_new)
        print(f"  ✓ Write sent")
        
        time.sleep(0.1)
        
        # Verify
        pr_verify = robot.snpx.position_registers.read(PR_NUMBER)
        r_verify = float(pr_verify.cartesian_position.r)
        
        print(f"  ✓ Verified: R = {r_verify:.2f}°")
        
        if abs(r_verify - detected_yaw) < 0.1:
            print(f"  ✅ SUCCESS")
        else:
            print(f"  ⚠ Mismatch: {abs(r_verify - detected_yaw):.2f}° difference")
        
    except Exception as e:
        print(f"  ✗ Write failed: {e}")
        robot.disconnect()
        sys.exit(1)
    
    # ───────────────────────────────────────────────────────────────────────
    # CLEANUP & SUMMARY
    # ───────────────────────────────────────────────────────────────────────
    robot.disconnect()
    
    print(f"\n{'='*80}")
    print("COMPLETE")
    print(f"{'='*80}")
    print(f"  Original R: {pr_r_original:.2f}°")
    print(f"  Detected:   {detected_yaw:.2f}°")
    print(f"  Updated:    {r_verify:.2f}°")
    print(f"  Status:     {'✅ SUCCESS' if abs(r_verify - detected_yaw) < 0.1 else '⚠ CHECK'}")
    print(f"{'='*80}")
    print("\n✅ Done!")


# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted (Ctrl+C)")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
