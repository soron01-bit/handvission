import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
import math
import random
import threading
import time
import winsound
import os
import urllib.request

# --- App State Variables ---
active_mode = "telemetry"  # telemetry | paint | bubble
draw_trigger = "pointing"  # pointing | pinch
tracking_smoothness = 0.70  # Range 0.0 to 0.95
paint_color = (255, 240, 0)  # Cyan BGR (0, 240, 255) in BGR is (255, 240, 0)
brush_size = 8
is_blackboard = False
last_pinch_point = None

# Game state
game_active = False
game_score = 0
bubbles = []
particles = []

# Hand Landmark smoothing history
prev_smoothed_hands = []

# Initialize paint canvas
paint_canvas = np.zeros((600, 800, 3), dtype=np.uint8)

# Joint indices for fingers mapping
finger_mappings = {
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20]
}

# --- Classes for Game Objects ---
class Bubble:
    def __init__(self):
        self.x = random.randint(50, 750)
        self.y = 650
        self.radius = random.randint(25, 45)
        self.speed = random.uniform(2.0, 5.0)
        # Swatch choices (BGR format)
        colors = [
            (255, 240, 0),    # Cyan
            (127, 0, 255),    # Magenta
            (20, 255, 57),    # Green
            (0, 255, 255),    # Yellow
            (255, 0, 189)     # Purple
        ]
        self.color = random.choice(colors)
        
    def update(self):
        self.y -= self.speed

class Particle:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y
        self.color = color
        self.vx = random.uniform(-5, 5)
        self.vy = random.uniform(-5, 5)
        self.radius = random.randint(2, 5)
        self.alpha = 1.0
        
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.alpha -= 0.05

class SimpleLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

# --- Audio Synthesizer Pop ---
def play_pop_sound():
    def beep():
        try:
            winsound.Beep(800, 70)
        except Exception:
            pass
    threading.Thread(target=beep, daemon=True).start()

# --- Canvas operations ---
def clear_canvas():
    global paint_canvas
    paint_canvas = np.zeros((600, 800, 3), dtype=np.uint8)

def save_canvas():
    global paint_canvas, is_blackboard
    try:
        if is_blackboard:
            # Create dark green chalkboard background
            bg = np.zeros((600, 800, 3), dtype=np.uint8)
            bg[:] = (21, 38, 12)  # Dark chalkboard green BGR
            # Draw grids
            for y in range(0, 600, 24):
                cv2.line(bg, (0, y), (800, y), (32, 52, 20), 1)
            for x in range(0, 800, 24):
                cv2.line(bg, (x, 0), (x, 600), (32, 52, 20), 1)
            
            gray = cv2.cvtColor(paint_canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
            mask_inv = cv2.bitwise_not(mask)
            bg_masked = cv2.bitwise_and(bg, bg, mask=mask_inv)
            fg_masked = cv2.bitwise_and(paint_canvas, paint_canvas, mask=mask)
            combined = cv2.add(bg_masked, fg_masked)
            cv2.imwrite("handvision-drawing.png", combined)
        else:
            cv2.imwrite("handvision-drawing.png", paint_canvas)
        print("Drawing saved successfully as handvision-drawing.png")
    except Exception as e:
        print("Error saving canvas:", e)

# --- Math Helpers ---
def math_dist(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def calculate_finger_extensions(landmarks):
    extensions = {}
    
    # 4 Main fingers
    for finger_name, indices in finger_mappings.items():
        p0 = landmarks[indices[0]]  # MCP
        p1 = landmarks[indices[1]]  # PIP
        p2 = landmarks[indices[2]]  # DIP
        p3 = landmarks[indices[3]]  # TIP
        
        straight_dist = math_dist(p3, p0)
        skeleton_length = math_dist(p1, p0) + math_dist(p2, p1) + math_dist(p3, p2)
        ratio = straight_dist / (skeleton_length + 1e-6)
        
        min_ratio, max_ratio = 0.38, 0.95
        pct = (ratio - min_ratio) / (max_ratio - min_ratio)
        extensions[finger_name] = int(max(0, min(100, pct * 100)))
        
    # Thumb
    p2 = landmarks[2]
    p3 = landmarks[3]
    p4 = landmarks[4]
    thumb_dist = math_dist(p4, p2)
    thumb_length = math_dist(p3, p2) + math_dist(p4, p3)
    thumb_ratio = thumb_dist / (thumb_length + 1e-6)
    min_thumb, max_thumb = 0.58, 0.98
    thumb_pct = (thumb_ratio - min_thumb) / (max_thumb - min_thumb)
    extensions["thumb"] = int(max(0, min(100, thumb_pct * 100)))
    
    return extensions

def classify_gesture(ext, lm):
    is_thumb = ext.get("thumb", 0) > 55
    is_index = ext.get("index", 0) > 60
    is_middle = ext.get("middle", 0) > 60
    is_ring = ext.get("ring", 0) > 60
    is_pinky = ext.get("pinky", 0) > 60
    
    if not is_thumb and not is_index and not is_middle and not is_ring and not is_pinky:
        return "Fist"
    if is_thumb and is_index and is_middle and is_ring and is_pinky:
        return "Open Hand"
    if not is_thumb and is_index and is_middle and not is_ring and not is_pinky:
        return "Peace Sign"
    # Pointing ignores the thumb state to match intuitive user habits
    if is_index and not is_middle and not is_ring and not is_pinky:
        return "Pointing"
        
    p4 = lm[4]
    p8 = lm[8]
    pinch_dist = math.sqrt((p4.x - p8.x)**2 + (p4.y - p8.y)**2 + (p4.z - p8.z)**2)
    if pinch_dist < 0.045 and is_middle and is_ring and is_pinky:
        return "OK Sign"
        
    if is_thumb and not is_index and not is_middle and not is_ring and not is_pinky:
        if lm[4].y < lm[2].y:
            return "Thumbs Up"
        else:
            return "Thumbs Down"
            
    if is_thumb and is_index and not is_middle and not is_ring and is_pinky:
        return "Spider-Man"
        
    return "Tracking..."

# --- Landmark Smoothing Filter (EMA) ---
def smooth_hand_landmarks(detected_landmarks, smoothness):
    global prev_smoothed_hands
    alpha = 1.0 - smoothness
    smoothed_hands = []
    
    for hand_idx, hand in enumerate(detected_landmarks):
        if hand_idx >= len(prev_smoothed_hands) or len(prev_smoothed_hands[hand_idx]) != len(hand):
            smoothed_hand = [SimpleLandmark(pt.x, pt.y, pt.z) for pt in hand]
        else:
            prev_hand = prev_smoothed_hands[hand_idx]
            smoothed_hand = []
            for i, pt in enumerate(hand):
                smoothed_hand.append(SimpleLandmark(
                    x = alpha * pt.x + (1 - alpha) * prev_hand[i].x,
                    y = alpha * pt.y + (1 - alpha) * prev_hand[i].y,
                    z = alpha * pt.z + (1 - alpha) * prev_hand[i].z
                ))
        smoothed_hands.append(smoothed_hand)
        
    prev_smoothed_hands = smoothed_hands
    return smoothed_hands

# --- Active Mode Hand Logic ---
def execute_mode_logic(landmarks, extensions, gesture, viewport):
    global last_pinch_point
    
    # 1. Air Paint Mode
    if active_mode == "paint":
        index_tip = landmarks[8]
        index_x = int(index_tip.x * 800)
        index_y = int(index_tip.y * 600)
        
        is_drawing = False
        if draw_trigger == "pointing":
            is_drawing = extensions["index"] > 60 and extensions["middle"] < 45 and extensions["ring"] < 45 and extensions["pinky"] < 45
        elif draw_trigger == "pinch":
            thumb_tip = landmarks[4]
            dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
            is_drawing = dist < 0.055
            
        if is_drawing:
            # Draw cursor highlight
            cv2.circle(viewport, (index_x, index_y), int(brush_size / 2 + 4), paint_color, -1, lineType=cv2.LINE_AA)
            # Write line to paint canvas
            if last_pinch_point is not None:
                cv2.line(paint_canvas, last_pinch_point, (index_x, index_y), paint_color, brush_size, lineType=cv2.LINE_AA)
            last_pinch_point = (index_x, index_y)
        else:
            # Hover cursor outline
            cv2.circle(viewport, (index_x, index_y), int(brush_size / 2 + 2), (255, 255, 255), 2, lineType=cv2.LINE_AA)
            last_pinch_point = None
            
    # 2. Bubble Pop Mode
    elif active_mode == "bubble" and game_active:
        tips = [4, 8, 12, 16, 20]
        for tip_idx in tips:
            tip = landmarks[tip_idx]
            fx = int(tip.x * 800)
            fy = int(tip.y * 600)
            
            # draw active fingertips overlay indicators
            overlay = viewport.copy()
            cv2.circle(overlay, (fx, fy), 12, (20, 255, 57), -1)
            cv2.addWeighted(overlay, 0.4, viewport, 0.6, 0, viewport)
            
            # bubble collision check
            global game_score
            for i in range(len(bubbles) - 1, -1, -1):
                b = bubbles[i]
                d = math.hypot(fx - b.x, fy - b.y)
                if d < b.radius + 12:
                    play_pop_sound()
                    for _ in range(8):
                        particles.append(Particle(b.x, b.y, b.color))
                    bubbles.pop(i)
                    game_score += 10
                    bubbles.append(Bubble())

# --- Game loops ---
def update_and_draw_bubbles(img):
    global bubbles, game_active
    if not game_active:
        return
        
    for b in bubbles:
        b.update()
        
        # Transparent inner bubble fill
        overlay = img.copy()
        cv2.circle(overlay, (b.x, int(b.y)), b.radius - 2, b.color, -1)
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
        
        # Outer boundary ring
        cv2.circle(img, (b.x, int(b.y)), b.radius, b.color, 2, lineType=cv2.LINE_AA)
        # Specular glint
        glint_r = max(2, b.radius // 5)
        cv2.circle(img, (b.x - b.radius // 3, int(b.y) - b.radius // 3), glint_r, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        
    # Filter offscreen
    for i in range(len(bubbles) - 1, -1, -1):
        if bubbles[i].y < -50:
            bubbles.pop(i)
            bubbles.append(Bubble())

def update_and_draw_particles(img):
    global particles
    for i in range(len(particles) - 1, -1, -1):
        p = particles[i]
        p.update()
        if p.alpha <= 0:
            particles.pop(i)
            continue
            
        overlay = img.copy()
        cv2.circle(overlay, (int(p.x), int(p.y)), p.radius, p.color, -1)
        cv2.addWeighted(overlay, p.alpha * 0.7, img, 1.0 - p.alpha * 0.7, 0, img)

def start_game():
    global game_active, game_score, bubbles, particles
    if not game_active:
        game_active = True
        game_score = 0
        bubbles = [Bubble() for _ in range(5)]
        particles = []

def reset_game():
    global game_active, game_score, bubbles, particles
    game_active = False
    game_score = 0
    bubbles = []
    particles = []

# --- Custom Dashboard Draw Functions ---
def draw_hand_skeleton(img, landmarks):
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    ]
    
    if active_mode == "paint":
        line_color = (127, 0, 255)    # Magenta BGR
        joint_color = (255, 255, 255)
    elif active_mode == "bubble":
        line_color = (20, 255, 57)    # Green BGR
        joint_color = (255, 255, 255)
    else:
        line_color = (255, 240, 0)    # Cyan BGR
        joint_color = (255, 255, 255)
        
    h, w, _ = img.shape
    for start, end in connections:
        p_start, p_end = landmarks[start], landmarks[end]
        x_start, y_start = int(p_start.x * w), int(p_start.y * h)
        x_end, y_end = int(p_end.x * w), int(p_end.y * h)
        
        cv2.line(img, (x_start, y_start), (x_end, y_end), line_color, 4, lineType=cv2.LINE_AA)
        cv2.line(img, (x_start, y_start), (x_end, y_end), (255, 255, 255), 1, lineType=cv2.LINE_AA)
        
    for pt in landmarks:
        x, y = int(pt.x * w), int(pt.y * h)
        cv2.circle(img, (x, y), 5, joint_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (x, y), 7, line_color, 1, lineType=cv2.LINE_AA)

def draw_dashboard(viewport, fps, active_gesture, hand_side, num_hands, extensions, landmarks_list):
    # 1280 wide, 720 high dashboard
    dashboard = np.zeros((720, 1280, 3), dtype=np.uint8)
    dashboard[:] = (28, 21, 18)  # BGR slate
    
    # Left Sidebar Panel (0 to 340px)
    cv2.rectangle(dashboard, (0, 0), (340, 720), (22, 16, 14), -1)
    cv2.line(dashboard, (340, 0), (340, 720), (45, 35, 30), 1)
    
    # Title
    cv2.putText(dashboard, "HandVision", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 240, 0), 2, cv2.LINE_AA)
    cv2.putText(dashboard, "AI Tracker", (195, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (127, 0, 255), 1, cv2.LINE_AA)
    
    # Tracking status dot
    led_color = (20, 255, 57) if num_hands > 0 else (100, 100, 100)
    cv2.circle(dashboard, (30, 85), 6, led_color, -1)
    led_text = "Tracking Active" if num_hands > 0 else "System Idle"
    cv2.putText(dashboard, led_text, (45, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    
    # Metrics
    cv2.putText(dashboard, f"FPS: {fps}", (25, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(dashboard, f"Hands: {num_hands}", (130, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(dashboard, f"Side: {hand_side}", (220, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    
    cv2.putText(dashboard, "Active Gesture:", (25, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(dashboard, active_gesture, (165, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (127, 0, 255), 2, cv2.LINE_AA)
    
    # Divider
    cv2.line(dashboard, (20, 195), (320, 195), (45, 35, 30), 1)
    
    # Finger progress meters
    cv2.putText(dashboard, "FINGER EXTENSION METERS", (25, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    
    fingers = [
        ("Thumb", "thumb", (0, 168, 255)),
        ("Index", "index", (255, 240, 0)),
        ("Middle", "middle", (144, 0, 255)),
        ("Ring", "ring", (255, 0, 127)),
        ("Pinky", "pinky", (0, 200, 83))
    ]
    
    w_bar, h_bar = 16, 100
    for idx, (lbl, key, col) in enumerate(fingers):
        val = extensions.get(key, 0)
        xb = 40 + idx * 60
        yb = 250
        
        cv2.rectangle(dashboard, (xb, yb), (xb + w_bar, yb + h_bar), (35, 30, 25), -1)
        cv2.rectangle(dashboard, (xb, yb), (xb + w_bar, yb + h_bar), (45, 35, 30), 1)
        
        fill_h = int(val / 100.0 * h_bar)
        if fill_h > 0:
            cv2.rectangle(dashboard, (xb, yb + h_bar - fill_h), (xb + w_bar, yb + h_bar), col, -1)
            
        cv2.putText(dashboard, f"{val}%", (xb - 5, yb + h_bar + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(dashboard, lbl[:3].upper(), (xb - 5, yb + h_bar + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1, cv2.LINE_AA)
        
    cv2.line(dashboard, (20, 415), (320, 415), (45, 35, 30), 1)
    
    # Fingertip coordinates
    cv2.putText(dashboard, "FINGERTIP COORDINATES", (25, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    
    tips = [("Thumb", 4), ("Index", 8), ("Middle", 12), ("Ring", 16), ("Pinky", 20)]
    for idx, (lbl, t_idx) in enumerate(tips):
        y_pos = 475 + idx * 30
        x, y, z = 0.0, 0.0, 0.0
        if len(landmarks_list) > 0:
            lm = landmarks_list[0]
            x, y, z = lm[t_idx].x, lm[t_idx].y, lm[t_idx].z
            
        cv2.rectangle(dashboard, (20, y_pos - 15), (320, y_pos + 10), (30, 24, 21), -1)
        cv2.rectangle(dashboard, (20, y_pos - 15), (320, y_pos + 10), (45, 35, 30), 1)
        
        cv2.putText(dashboard, lbl, (30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
        coord_str = f"X:{x:.2f} Y:{y:.2f} Z:{z:.2f}"
        cv2.putText(dashboard, coord_str, (110, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 240, 0), 1, cv2.LINE_AA)
        
    cv2.line(dashboard, (20, 625), (320, 625), (45, 35, 30), 1)
    
    # Smoothness Slider
    cv2.putText(dashboard, "TRACKING SMOOTHNESS", (25, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(dashboard, (30, 665), (310, 665), (45, 35, 30), 2)
    s_x = int(30 + tracking_smoothness * 280)
    cv2.circle(dashboard, (s_x, 665), 7, (255, 240, 0), -1)
    cv2.putText(dashboard, f"{tracking_smoothness:.2f}", (280, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 240, 0), 1, cv2.LINE_AA)
    
    # Trigger Mode button
    cv2.rectangle(dashboard, (30, 680), (310, 710), (35, 30, 25), -1)
    cv2.rectangle(dashboard, (30, 680), (310, 710), (45, 35, 30), 1)
    t_text = f"TRIGGER: {draw_trigger.upper()}"
    cv2.putText(dashboard, t_text, (75, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 255, 57), 1, cv2.LINE_AA)
    
    # Tabs Area (340 to 1280)
    cv2.rectangle(dashboard, (340, 0), (1280, 60), (22, 16, 14), -1)
    cv2.line(dashboard, (340, 60), (1280, 60), (45, 35, 30), 1)
    
    # Tab 1: Telemetry
    t_active = active_mode == "telemetry"
    t_bg = (30, 24, 21) if t_active else (22, 16, 14)
    t_bd = (255, 240, 0) if t_active else (45, 35, 30)
    cv2.rectangle(dashboard, (410, 15), (650, 50), t_bg, -1)
    cv2.rectangle(dashboard, (410, 15), (650, 50), t_bd, 1)
    cv2.putText(dashboard, "Telemetry Grid", (470, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 0) if t_active else (180, 180, 180), 1, cv2.LINE_AA)
    
    # Tab 2: Air Paint
    p_active = active_mode == "paint"
    p_bg = (30, 24, 21) if p_active else (22, 16, 14)
    p_bd = (255, 240, 0) if p_active else (45, 35, 30)
    cv2.rectangle(dashboard, (670, 15), (910, 50), p_bg, -1)
    cv2.rectangle(dashboard, (670, 15), (910, 50), p_bd, 1)
    cv2.text_x = 745
    cv2.putText(dashboard, "Air Paint", (745, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 0) if p_active else (180, 180, 180), 1, cv2.LINE_AA)
    
    # Tab 3: Bubble Pop
    b_active = active_mode == "bubble"
    b_bg = (30, 24, 21) if b_active else (22, 16, 14)
    b_bd = (255, 240, 0) if b_active else (45, 35, 30)
    cv2.rectangle(dashboard, (930, 15), (1170, 50), b_bg, -1)
    cv2.rectangle(dashboard, (930, 15), (1170, 50), b_bd, 1)
    cv2.putText(dashboard, "Bubble Pop", (1005, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 0) if b_active else (180, 180, 180), 1, cv2.LINE_AA)
    
    # Video Frame insertion
    dashboard[70:670, 410:1210] = viewport
    
    # Toolbar for active modes
    if active_mode == "paint":
        cv2.putText(dashboard, "Color:", (350, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        colors = [
            ((440, 695), (255, 240, 0)),
            ((480, 695), (127, 0, 255)),
            ((520, 695), (20, 255, 57)),
            ((560, 695), (0, 255, 255)),
            ((600, 695), (255, 255, 255))
        ]
        for cnt, col in colors:
            cv2.circle(dashboard, cnt, 12, col, -1)
            if paint_color == col:
                cv2.circle(dashboard, cnt, 14, (255, 255, 255), 1)
                
        cv2.putText(dashboard, "Size:", (635, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.line(dashboard, (680, 695), (800, 695), (45, 35, 30), 2)
        h_x = int(680 + (brush_size - 2) / 28.0 * 120.0)
        cv2.circle(dashboard, (h_x, 695), 6, (255, 240, 0), -1)
        cv2.putText(dashboard, f"{brush_size}px", (805, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 240, 0), 1, cv2.LINE_AA)
        
        cv2.rectangle(dashboard, (830, 680), (900, 710), (35, 30, 25), -1)
        cv2.rectangle(dashboard, (830, 680), (900, 710), (45, 35, 30), 1)
        cv2.putText(dashboard, "Clear", (845, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        
        cv2.rectangle(dashboard, (920, 680), (1010, 710), (35, 30, 25), -1)
        cv2.rectangle(dashboard, (920, 680), (1010, 710), (45, 35, 30), 1)
        cv2.putText(dashboard, "Save", (945, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        
        bb_bg = (21, 38, 12) if is_blackboard else (35, 30, 25)
        bb_bd = (20, 255, 57) if is_blackboard else (45, 35, 30)
        cv2.rectangle(dashboard, (1030, 680), (1190, 710), bb_bg, -1)
        cv2.rectangle(dashboard, (1030, 680), (1190, 710), bb_bd, 1)
        bb_txt = "Blackboard: ON" if is_blackboard else "Blackboard: OFF"
        cv2.putText(dashboard, bb_txt, (1040, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 255, 57) if is_blackboard else (220, 220, 220), 1, cv2.LINE_AA)
        
    elif active_mode == "bubble":
        sg_bg = (21, 38, 12) if game_active else (35, 30, 25)
        sg_bd = (20, 255, 57) if game_active else (45, 35, 30)
        cv2.rectangle(dashboard, (410, 680), (530, 710), sg_bg, -1)
        cv2.rectangle(dashboard, (410, 680), (530, 710), sg_bd, 1)
        sg_txt = "Game Active" if game_active else "Start Game"
        cv2.putText(dashboard, sg_txt, (425, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 255, 57) if game_active else (220, 220, 220), 1, cv2.LINE_AA)
        
        cv2.rectangle(dashboard, (550, 680), (640, 710), (35, 30, 25), -1)
        cv2.rectangle(dashboard, (550, 680), (640, 710), (45, 35, 30), 1)
        cv2.putText(dashboard, "Reset", (570, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        
        cv2.putText(dashboard, f"Score: {game_score}", (670, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        
    return dashboard

# --- Mouse Interactive Callbacks ---
is_dragging_smoothness = False
is_dragging_brush = False

def mouse_callback(event, x, y, flags, param):
    global active_mode, paint_color, brush_size, is_blackboard, game_active, game_score, draw_trigger, tracking_smoothness
    global is_dragging_smoothness, is_dragging_brush
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check tabs
        if 15 <= y <= 50:
            if 410 <= x <= 650:
                active_mode = "telemetry"
            elif 670 <= x <= 910:
                active_mode = "paint"
            elif 930 <= x <= 1170:
                active_mode = "bubble"
                
        # Check settings
        if 30 <= x <= 310:
            if 650 <= y <= 680:
                is_dragging_smoothness = True
                ratio = (x - 30) / 280.0
                tracking_smoothness = max(0.0, min(0.95, ratio))
            elif 680 <= y <= 710:
                draw_trigger = "pinch" if draw_trigger == "pointing" else "pointing"
                
        # Check tools
        if active_mode == "paint":
            # Color Swatches
            if 680 <= y <= 710:
                if 425 <= x <= 455: paint_color = (255, 240, 0)
                elif 465 <= x <= 495: paint_color = (127, 0, 255)
                elif 505 <= x <= 535: paint_color = (20, 255, 57)
                elif 545 <= x <= 575: paint_color = (0, 255, 255)
                elif 585 <= x <= 615: paint_color = (255, 255, 255)
            # Brush size slider
            if 680 <= y <= 710 and 680 <= x <= 800:
                is_dragging_brush = True
                ratio = (x - 680) / 120.0
                brush_size = int(2 + ratio * 28)
            # Clear canvas
            if 680 <= y <= 710 and 830 <= x <= 900:
                clear_canvas()
            # Save drawing
            if 680 <= y <= 710 and 920 <= x <= 1010:
                save_canvas()
            # Blackboard toggle
            if 680 <= y <= 710 and 1030 <= x <= 1190:
                is_blackboard = not is_blackboard
                
        elif active_mode == "bubble":
            if 680 <= y <= 710 and 410 <= x <= 530:
                start_game()
            if 680 <= y <= 710 and 550 <= x <= 640:
                reset_game()
                
    elif event == cv2.EVENT_MOUSEMOVE:
        if flags & cv2.EVENT_FLAG_LBUTTON:
            if is_dragging_smoothness:
                ratio = (x - 30) / 280.0
                tracking_smoothness = max(0.0, min(0.95, ratio))
            elif is_dragging_brush and active_mode == "paint":
                ratio = (x - 680) / 120.0
                brush_size = int(2 + ratio * 28)
                
    elif event == cv2.EVENT_LBUTTONUP:
        is_dragging_smoothness = False
        is_dragging_brush = False

# --- Main Application Execution Loop ---
def main():
    global prev_smoothed_hands, last_pinch_point
    
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading hand_landmarker.task model...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        try:
            urllib.request.urlretrieve(url, model_path)
            print("Model downloaded successfully.")
        except Exception as e:
            print("Error downloading model:", e)
            return
            
    print("Initializing MediaPipe Hands Task Landmarker...")
    try:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
    except Exception as e:
        print("Error creating HandLandmarker:", e)
        return
    
    print("Accessing camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    cv2.namedWindow("HandVision")
    cv2.setMouseCallback("HandVision", mouse_callback)
    
    print("HandVision is running natively. Press ESC to exit.")
    
    last_time = time.time()
    fps_counter = 0
    fps = 30
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
            
        # Mirror frame horizontally
        frame = cv2.flip(frame, 1)
        
        # Color conversion and MediaPipe processing using tasks API
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)
        
        # FPS calc
        fps_counter += 1
        now = time.time()
        if now - last_time >= 1.0:
            fps = fps_counter
            fps_counter = 0
            last_time = now
            
        # Resize camera feed to fit 800x600 viewport
        viewport = cv2.resize(frame, (800, 600))
        
        # Handle Blackboard Mode in Paint Tab
        if active_mode == "paint" and is_blackboard:
            viewport = np.zeros((600, 800, 3), dtype=np.uint8)
            viewport[:] = (21, 38, 12)  # Dark green chalkboard BGR
            # Draw chalk grids
            for y in range(0, 600, 24):
                cv2.line(viewport, (0, y), (800, y), (32, 52, 20), 1)
            for x in range(0, 800, 24):
                cv2.line(viewport, (x, 0), (x, 600), (32, 52, 20), 1)
                
        # Draw persistent paints if in paint mode
        if active_mode == "paint":
            gray = cv2.cvtColor(paint_canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
            mask_inv = cv2.bitwise_not(mask)
            bg = cv2.bitwise_and(viewport, viewport, mask=mask_inv)
            fg = cv2.bitwise_and(paint_canvas, paint_canvas, mask=mask)
            viewport = cv2.add(bg, fg)
            
        # Draw active game objects in bubble mode
        if active_mode == "bubble":
            update_and_draw_particles(viewport)
            update_and_draw_bubbles(viewport)
            
        # Duplicate viewport for skeleton & cursors
        viewport_overlay = viewport.copy()
        
        # Process detections
        num_hands = 0
        hand_side = "None"
        active_gesture = "None"
        extensions = {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0}
        landmarks_list = []
        
        if results.hand_landmarks:
            num_hands = len(results.hand_landmarks)
            detected_hands = results.hand_landmarks
            
            # Apply EMA smoothing to landmarks
            smoothed_hands = smooth_hand_landmarks(detected_hands, tracking_smoothness)
            landmarks_list = smoothed_hands
            
            # Analyze primary tracked hand
            first_hand = smoothed_hands[0]
            extensions = calculate_finger_extensions(first_hand)
            active_gesture = classify_gesture(extensions, first_hand)
            
            # Read handedness label
            if results.handedness and len(results.handedness) > 0:
                hand_info = results.handedness[0][0]
                hand_side = hand_info.category_name
            
            # Draw skeletons for all hands
            for hand in smoothed_hands:
                draw_hand_skeleton(viewport_overlay, hand)
                
            # Run modes processing
            execute_mode_logic(first_hand, extensions, active_gesture, viewport_overlay)
        else:
            prev_smoothed_hands = []
            last_pinch_point = None
            
        # Draw full dashboard
        dashboard = draw_dashboard(viewport_overlay, fps, active_gesture, hand_side, num_hands, extensions, landmarks_list)
        
        # Render window
        cv2.imshow("HandVision", dashboard)
        
        # Break key check
        if cv2.waitKey(1) & 0xFF == 27:
            break
            
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__ == "__main__":
    main()
