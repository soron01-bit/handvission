import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/vision_bundle.mjs";

// --- App State Variables ---
let handLandmarker = null;
let webcamStream = null;
let isTracking = false;
let activeMode = "telemetry"; // telemetry | paint | bubble
let lastVideoTime = -1;
let trackingTimestamp = 0; // Monotonically increasing time for MediaPipe
let fps = 0;
let lastFpsUpdate = 0;
let framesCount = 0;

// UI Elements
const loadingOverlay = document.getElementById("loadingOverlay");
const loadingProgress = document.getElementById("loadingProgress");
const errorModal = document.getElementById("errorModal");
const errorMessage = document.getElementById("errorMessage");
const retryCameraBtn = document.getElementById("retryCameraBtn");
const trackingStatus = document.getElementById("trackingStatus");
const statusText = trackingStatus.querySelector(".status-text");
const cameraSelect = document.getElementById("cameraSelect");
const toggleCameraBtn = document.getElementById("toggleCameraBtn");
const drawTriggerSelect = document.getElementById("drawTrigger");
const smoothingFactorSlider = document.getElementById("smoothingFactor");
const smoothingValEl = document.getElementById("smoothingVal");
const minDetectionConfidence = document.getElementById("minDetectionConfidence");
const minTrackingConfidence = document.getElementById("minTrackingConfidence");
const maxNumHands = document.getElementById("maxNumHands");
const detConfVal = document.getElementById("detConfVal");
const trackConfVal = document.getElementById("trackConfVal");
const maxHandsVal = document.getElementById("maxHandsVal");
const handsCountEl = document.getElementById("handsCount");
const activeGestureEl = document.getElementById("activeGesture");
const fpsCounterEl = document.getElementById("fpsCounter");
const handSideEl = document.getElementById("handSide");
const webcam = document.getElementById("webcam");
const canvasOverlay = document.getElementById("canvasOverlay");
const ctx = canvasOverlay.getContext("2d");

// Mode Panels
const paintControls = document.getElementById("paintControls");
const paintTipEl = document.getElementById("paintTip");
const bubbleControls = document.getElementById("bubbleControls");
const modeTitle = document.getElementById("modeTitle");
const modeDescription = document.getElementById("modeDescription");

// System Smoothness State
let prevSmoothedHands = [];

// Air Paint State
let paintColor = "#00f0ff";
let brushSize = 8;
let offscreenCanvas = null;
let offscreenCtx = null;
let lastPinchPoint = null; // Track previous pinch point for drawing continuous lines
const blackboardBtn = document.getElementById("blackboardBtn");
const viewportBox = document.querySelector(".viewport-box");
let isBlackboardActive = false;

// Bubble Pop State
let gameActive = false;
let gameScore = 0;
let bubbles = [];
let particles = [];
let audioCtx = null;

// Finger Meters Map
const meters = {
  thumb: { fill: document.getElementById("meter-thumb"), text: document.getElementById("val-thumb") },
  index: { fill: document.getElementById("meter-index"), text: document.getElementById("val-index") },
  middle: { fill: document.getElementById("meter-middle"), text: document.getElementById("val-middle") },
  ring: { fill: document.getElementById("meter-ring"), text: document.getElementById("val-ring") },
  pinky: { fill: document.getElementById("meter-pinky"), text: document.getElementById("val-pinky") }
};

// Coordinate Elements Map
const coordinates = {
  thumb: document.getElementById("coord-thumb"),
  index: document.getElementById("coord-index"),
  middle: document.getElementById("coord-middle"),
  ring: document.getElementById("coord-ring"),
  pinky: document.getElementById("coord-pinky")
};

// Finger Landmark Indices Mapping: [MCP, PIP, DIP, TIP]
const fingerMappings = {
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20]
};

// --- Initializing MediaPipe ---
async function initMediaPipe() {
  try {
    updateLoading(15, "Loading Fileset Resolver...");
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
    );
    
    updateLoading(50, "Downloading HandLandmarker Model (~6MB)...");
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 2
    });

    updateLoading(100, "Ready!");
    setTimeout(() => {
      loadingOverlay.classList.add("hidden");
    }, 500);

    // Initial setup
    setupCameraList();
  } catch (err) {
    console.error("Initialization error:", err);
    showError("Could not download required ML models. Check internet connection.");
  }
}

function updateLoading(progress, message) {
  loadingProgress.style.width = `${progress}%`;
  const textEl = loadingOverlay.querySelector("p");
  if (textEl) textEl.textContent = message;
}

function showError(msg) {
  errorMessage.textContent = msg;
  errorModal.classList.remove("hidden");
  loadingOverlay.classList.add("hidden");
}

// --- Webcam Pipeline ---
async function setupCameraList() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter(device => device.kind === "videoinput");
    
    cameraSelect.innerHTML = "";
    if (videoDevices.length === 0) {
      cameraSelect.innerHTML = `<option value="">No cameras found</option>`;
      return;
    }

    videoDevices.forEach((device, index) => {
      const option = document.createElement("option");
      option.value = device.deviceId;
      option.text = device.label || `Camera ${index + 1}`;
      cameraSelect.appendChild(option);
    });
  } catch (err) {
    console.warn("Could not list cameras:", err);
    cameraSelect.innerHTML = `<option value="default">Default Camera</option>`;
  }
}

async function startCamera() {
  if (webcamStream) {
    stopCamera();
  }

  const deviceId = cameraSelect.value;
  const constraints = {
    video: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      width: { ideal: 640 },
      height: { ideal: 480 }
    }
  };

  try {
    webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
    webcam.srcObject = webcamStream;
    
    webcam.onloadedmetadata = () => {
      webcam.play();
      isTracking = true;
      toggleCameraBtn.textContent = "Stop Tracking";
      toggleCameraBtn.classList.remove("primary");
      toggleCameraBtn.classList.add("secondary");
      
      trackingStatus.classList.add("active");
      statusText.textContent = "Tracking Active";
      
      // Sync canvases
      resizeCanvas();
      
      // Start processing loop
      requestAnimationFrame(renderLoop);
    };
  } catch (err) {
    console.error("Camera access error:", err);
    showError("Camera access denied or device in use. Please check permission settings.");
  }
}

function stopCamera() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(track => track.stop());
    webcamStream = null;
  }
  webcam.srcObject = null;
  isTracking = false;
  toggleCameraBtn.textContent = "Start Tracking";
  toggleCameraBtn.classList.remove("secondary");
  toggleCameraBtn.classList.add("primary");
  
  trackingStatus.classList.remove("active");
  statusText.textContent = "System Idle";
  
  ctx.clearRect(0, 0, canvasOverlay.width, canvasOverlay.height);
  clearAnalyticsUI();
}

function resizeCanvas() {
  const width = webcam.videoWidth || 640;
  const height = webcam.videoHeight || 480;
  
  canvasOverlay.width = width;
  canvasOverlay.height = height;

  if (offscreenCanvas) {
    // Preserve offscreen contents
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = offscreenCanvas.width;
    tempCanvas.height = offscreenCanvas.height;
    tempCanvas.getContext("2d").drawImage(offscreenCanvas, 0, 0);
    
    offscreenCanvas.width = width;
    offscreenCanvas.height = height;
    offscreenCtx = offscreenCanvas.getContext("2d");
    offscreenCtx.drawImage(tempCanvas, 0, 0, width, height);
  } else {
    offscreenCanvas = document.createElement("canvas");
    offscreenCanvas.width = width;
    offscreenCanvas.height = height;
    offscreenCtx = offscreenCanvas.getContext("2d");
  }
}

// --- Tracking & Render Loop ---
function renderLoop() {
  if (!isTracking) return;

  if (webcam.currentTime !== lastVideoTime) {
    lastVideoTime = webcam.currentTime;
    trackingTimestamp += 33; // Add monotonically increasing ms
    
    // Update FPS
    const now = performance.now();
    framesCount++;
    if (now - lastFpsUpdate >= 1000) {
      fps = Math.round((framesCount * 1000) / (now - lastFpsUpdate));
      fpsCounterEl.textContent = fps;
      framesCount = 0;
      lastFpsUpdate = now;
    }

    if (handLandmarker) {
      const results = handLandmarker.detectForVideo(webcam, trackingTimestamp);
      
      // Clear Overlay
      ctx.clearRect(0, 0, canvasOverlay.width, canvasOverlay.height);
      
      // 1. Draw persistent paints if in paint mode
      if (activeMode === "paint") {
        ctx.drawImage(offscreenCanvas, 0, 0);
      }
      
      // 2. Draw Bubbles & Game Mechanics
      if (activeMode === "bubble") {
        updateAndDrawBubbles();
        updateAndDrawParticles();
      }

      // 3. Process Detections
      if (results && results.landmarks && results.landmarks.length > 0) {
        handsCountEl.textContent = results.landmarks.length;
        
        // Calculate smoothed hand landmarks using EMA
        const currentHands = results.landmarks;
        const smoothedHands = [];
        const smoothingVal = parseFloat(smoothingFactorSlider.value);
        const alpha = 1 - smoothingVal; // Interpolation factor (0.05 to 1.0)
        
        currentHands.forEach((hand, handIdx) => {
          let prevHand = prevSmoothedHands[handIdx];
          let smoothedHand = [];
          
          if (!prevHand || prevHand.length !== hand.length) {
            smoothedHand = hand.map(pt => ({ ...pt }));
          } else {
            for (let i = 0; i < hand.length; i++) {
              smoothedHand.push({
                x: alpha * hand[i].x + (1 - alpha) * prevHand[i].x,
                y: alpha * hand[i].y + (1 - alpha) * prevHand[i].y,
                z: alpha * hand[i].z + (1 - alpha) * prevHand[i].z
              });
            }
          }
          smoothedHands.push(smoothedHand);
        });
        
        prevSmoothedHands = smoothedHands;
        
        // Loop through smoothed hands
        smoothedHands.forEach((landmarks, index) => {
          const classification = results.handedness[index];
          const handSide = classification ? classification[0].displayName : "Unknown";
          const handScore = classification ? Math.round(classification[0].score * 100) : 100;
          
          handSideEl.textContent = `${handSide} Hand (${handScore}%)`;

          // Draw skeleton & joints
          drawHandSkeleton(landmarks);
          
          // Calculate finger extensions
          const extensions = calculateFingerExtensions(landmarks);
          updateFingerMeters(extensions);
          
          // Classify gestures
          const gesture = classifyGesture(extensions, landmarks);
          activeGestureEl.textContent = gesture;
          
          // Update Coordinate Telemetry UI
          updateCoordinateUI(landmarks, handSide);
          
          // Execute Mode Logic
          executeModeLogic(landmarks, extensions, gesture);
        });
      } else {
        handsCountEl.textContent = "0";
        activeGestureEl.textContent = "None";
        clearMeters();
        lastPinchPoint = null;
        prevSmoothedHands = [];
      }
    }
  }

  requestAnimationFrame(renderLoop);
}

// --- Hand Skeleton Drawing ---
// MediaPipe Hands Connections
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8], // Index
  [5, 9], [9, 10], [10, 11], [11, 12], // Middle
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring
  [13, 17], [17, 18], [18, 19], [19, 20], // Pinky
  [0, 17] // Palm Base
];

function drawHandSkeleton(landmarks) {
  const w = canvasOverlay.width;
  const h = canvasOverlay.height;
  
  // Set skeleton style based on active mode
  let jointColor = "rgba(0, 240, 255, 0.9)";
  let lineColor = "rgba(0, 240, 255, 0.4)";
  let shadowColor = "rgba(0, 240, 255, 0.6)";

  if (activeMode === "paint") {
    jointColor = "rgba(255, 0, 127, 0.9)";
    lineColor = "rgba(255, 0, 127, 0.4)";
    shadowColor = "rgba(255, 0, 127, 0.6)";
  } else if (activeMode === "bubble") {
    jointColor = "rgba(57, 255, 20, 0.9)";
    lineColor = "rgba(57, 255, 20, 0.4)";
    shadowColor = "rgba(57, 255, 20, 0.6)";
  }

  ctx.save();
  // Draw Connection Lines
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.shadowColor = shadowColor;
  ctx.shadowBlur = 8;
  
  HAND_CONNECTIONS.forEach(([start, end]) => {
    const pt1 = landmarks[start];
    const pt2 = landmarks[end];
    
    // Mirror coordinates horizontally for intuitive feel
    const x1 = (1 - pt1.x) * w;
    const y1 = pt1.y * h;
    const x2 = (1 - pt2.x) * w;
    const y2 = pt2.y * h;

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  });

  // Draw joints
  landmarks.forEach((lm) => {
    const x = (1 - lm.x) * w;
    const y = lm.y * h;

    ctx.beginPath();
    ctx.arc(x, y, 5, 0, 2 * Math.PI);
    ctx.fillStyle = jointColor;
    ctx.fill();
    
    // Joint outline
    ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
  ctx.restore();
}

// --- Computer Vision Mathematics ---
function calculateFingerExtensions(landmarks) {
  const result = {
    thumb: 0,
    index: 0,
    middle: 0,
    ring: 0,
    pinky: 0
  };

  // 1. Index, Middle, Ring, Pinky Calculation
  Object.keys(fingerMappings).forEach(fingerName => {
    const indices = fingerMappings[fingerName];
    const p0 = landmarks[indices[0]]; // MCP
    const p1 = landmarks[indices[1]]; // PIP
    const p2 = landmarks[indices[2]]; // DIP
    const p3 = landmarks[indices[3]]; // TIP

    const straightDist = Math.hypot(p3.x - p0.x, p3.y - p0.y, p3.z - p0.z);
    const skeletonLength = 
      Math.hypot(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z) +
      Math.hypot(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z) +
      Math.hypot(p3.x - p2.x, p3.y - p2.y, p3.z - p2.z);

    const ratio = straightDist / skeletonLength;
    // Map ratio to 0-100%
    const minRatio = 0.38;
    const maxRatio = 0.95;
    let pct = (ratio - minRatio) / (maxRatio - minRatio);
    result[fingerName] = Math.max(0, Math.min(100, Math.round(pct * 100)));
  });

  // 2. Thumb Calculation
  // We compute Thumb straight distance MCP(2) to TIP(4) relative to bone lengths 2->3 + 3->4
  const p2 = landmarks[2];
  const p3 = landmarks[3];
  const p4 = landmarks[4];
  const thumbDist = Math.hypot(p4.x - p2.x, p4.y - p2.y, p4.z - p2.z);
  const thumbLength = 
    Math.hypot(p3.x - p2.x, p3.y - p2.y, p3.z - p2.z) +
    Math.hypot(p4.x - p3.x, p4.y - p3.y, p4.z - p3.z);
  const thumbRatio = thumbDist / thumbLength;
  const minThumb = 0.58;
  const maxThumb = 0.98;
  let thumbPct = (thumbRatio - minThumb) / (maxThumb - minThumb);
  result.thumb = Math.max(0, Math.min(100, Math.round(thumbPct * 100)));

  return result;
}

// --- Gesture Classification ---
function classifyGesture(ext, lm) {
  // ext holds percentages (0-100) for each finger
  const isThumb = ext.thumb > 55;
  const isIndex = ext.index > 60;
  const isMiddle = ext.middle > 60;
  const isRing = ext.ring > 60;
  const isPinky = ext.pinky > 60;

  // Fist: All closed
  if (!isThumb && !isIndex && !isMiddle && !isRing && !isPinky) {
    return "Fist";
  }

  // Open Hand: All extended
  if (isThumb && isIndex && isMiddle && isRing && isPinky) {
    return "Open Hand";
  }

  // Peace: Index and Middle extended, others closed
  if (!isThumb && isIndex && isMiddle && !isRing && !isPinky) {
    return "Peace Sign";
  }

  // Pointing: Index only (ignore thumb state)
  if (isIndex && !isMiddle && !isRing && !isPinky) {
    return "Pointing";
  }

  // OK Sign: Thumb and Index tips touching (pinch distance small) and others open
  const thumbTip = lm[4];
  const indexTip = lm[8];
  const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y, thumbTip.z - indexTip.z);
  if (pinchDist < 0.045 && isMiddle && isRing && isPinky) {
    return "OK Sign";
  }

  // Thumbs Up / Down
  if (isThumb && !isIndex && !isMiddle && !isRing && !isPinky) {
    const thumbTipY = lm[4].y;
    const thumbMcpY = lm[2].y;
    if (thumbTipY < thumbMcpY) {
      return "Thumbs Up";
    } else {
      return "Thumbs Down";
    }
  }

  // Rock On / Spider-Man: Thumb, Index, Pinky extended, middle/ring closed
  if (isThumb && isIndex && !isMiddle && !isRing && isPinky) {
    return "Spider-Man";
  }
  
  if (!isThumb && isIndex && !isMiddle && !isRing && isPinky) {
    return "Rock Sign";
  }

  return "Tracking...";
}

// --- UI Updates ---
function updateFingerMeters(extensions) {
  Object.keys(meters).forEach(finger => {
    const val = extensions[finger];
    meters[finger].fill.style.height = `${val}%`;
    meters[finger].text.textContent = `${val}%`;
  });
}

function updateCoordinateUI(landmarks, handSide) {
  const tips = {
    thumb: 4,
    index: 8,
    middle: 12,
    ring: 16,
    pinky: 20
  };

  Object.keys(tips).forEach(finger => {
    const pt = landmarks[tips[finger]];
    // Round to 3 decimal places
    const x = pt.x.toFixed(2);
    const y = pt.y.toFixed(2);
    const z = pt.z.toFixed(2);
    coordinates[finger].textContent = `X: ${x} | Y: ${y} | Z: ${z}`;
  });
}

function clearMeters() {
  Object.keys(meters).forEach(finger => {
    meters[finger].fill.style.height = "0%";
    meters[finger].text.textContent = "0%";
  });
}

function clearAnalyticsUI() {
  handsCountEl.textContent = "0";
  activeGestureEl.textContent = "None";
  fpsCounterEl.textContent = "0";
  handSideEl.textContent = "No Hand Detected";
  clearMeters();
  Object.keys(coordinates).forEach(finger => {
    coordinates[finger].textContent = "X: 0.00 | Y: 0.00 | Z: 0.00";
  });
}

// --- Interactive Modes Implementation ---
function executeModeLogic(landmarks, extensions, gesture) {
  const w = canvasOverlay.width;
  const h = canvasOverlay.height;

  // 1. Air Paint Mode
  if (activeMode === "paint") {
    // We track Index Fingertip
    const indexTip = landmarks[8];
    const indexX = (1 - indexTip.x) * w;
    const indexY = indexTip.y * h;

    // Check drawing trigger mode from settings dropdown
    const drawTriggerMode = drawTriggerSelect.value;
    let isDrawing = false;

    if (drawTriggerMode === "pointing") {
      // Draw when pointing: Index extended, other fingers folded (relaxed thresholds)
      isDrawing = extensions.index > 60 && extensions.middle < 45 && extensions.ring < 45 && extensions.pinky < 45;
    } else if (drawTriggerMode === "pinch") {
      // Draw when pinching: 2D distance between Index Tip and Thumb Tip (relaxed 2D threshold)
      const thumbTip = landmarks[4];
      const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);
      isDrawing = pinchDist < 0.055;
    }

    ctx.save();
    if (isDrawing) {
      // Draw indicator circle on active screen
      ctx.beginPath();
      ctx.arc(indexX, indexY, brushSize / 2 + 4, 0, 2 * Math.PI);
      ctx.fillStyle = paintColor;
      ctx.fill();

      // Write to offscreen canvas
      offscreenCtx.strokeStyle = paintColor;
      offscreenCtx.lineWidth = brushSize;
      offscreenCtx.lineCap = "round";
      offscreenCtx.lineJoin = "round";

      if (lastPinchPoint) {
        offscreenCtx.beginPath();
        offscreenCtx.moveTo(lastPinchPoint.x, lastPinchPoint.y);
        offscreenCtx.lineTo(indexX, indexY);
        offscreenCtx.stroke();
      }
      lastPinchPoint = { x: indexX, y: indexY };
    } else {
      // Just hover mode - draw cursor circle
      ctx.beginPath();
      ctx.arc(indexX, indexY, brushSize / 2 + 2, 0, 2 * Math.PI);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      
      lastPinchPoint = null;
    }
    ctx.restore();
  }

  // 2. Bubble Pop Mode
  if (activeMode === "bubble" && gameActive) {
    // Fingertips to track for pops
    const tips = [4, 8, 12, 16, 20];
    
    tips.forEach(tipIndex => {
      const tip = landmarks[tipIndex];
      const fingerX = (1 - tip.x) * w;
      const fingerY = tip.y * h;

      // Draw active cursor glow circles around fingertips
      ctx.save();
      ctx.beginPath();
      ctx.arc(fingerX, fingerY, 8, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(57, 255, 20, 0.4)";
      ctx.fill();
      ctx.restore();

      // Collision checks with active bubbles
      for (let i = bubbles.length - 1; i >= 0; i--) {
        const bubble = bubbles[i];
        const dist = Math.hypot(fingerX - bubble.x, fingerY - bubble.y);
        
        if (dist < bubble.radius + 8) {
          // Bubble Pops!
          playPopSound();
          createExplosion(bubble.x, bubble.y, bubble.color);
          bubbles.splice(i, 1);
          gameScore += 10;
          bubbleScore.textContent = gameScore;
          
          // Spawn replenishment bubble
          setTimeout(spawnBubble, Math.random() * 500 + 200);
        }
      }
    });
  }
}

// --- Bubble Pop Game Utilities ---
function startBubbleGame() {
  gameActive = true;
  gameScore = 0;
  bubbleScore.textContent = "0";
  bubbles = [];
  particles = [];
  
  // Spawn initial bubbles
  for (let i = 0; i < 5; i++) {
    spawnBubble();
  }
}

function spawnBubble() {
  if (!gameActive) return;
  const w = canvasOverlay.width || 640;
  const h = canvasOverlay.height || 480;
  
  const colors = [
    "rgba(0, 240, 255, 0.7)",  // Cyan
    "rgba(255, 0, 127, 0.7)",  // Magenta
    "rgba(57, 255, 20, 0.7)",  // Green
    "rgba(255, 255, 0, 0.7)",  // Yellow
    "rgba(189, 0, 255, 0.7)"   // Purple
  ];

  const bubble = {
    x: Math.random() * (w - 80) + 40,
    y: h + Math.random() * 60 + 20,
    radius: Math.random() * 15 + 20, // 20px to 35px radius
    color: colors[Math.floor(Math.random() * colors.length)],
    speed: Math.random() * 1.5 + 1.2
  };
  
  bubbles.push(bubble);
}

function updateAndDrawBubbles() {
  const h = canvasOverlay.height || 480;
  ctx.save();
  
  bubbles.forEach((bubble) => {
    if (gameActive) {
      bubble.y -= bubble.speed;
      // If floats off top, reset to bottom
      if (bubble.y < -bubble.radius) {
        bubble.y = h + bubble.radius + 10;
        bubble.x = Math.random() * (canvasOverlay.width - 80) + 40;
      }
    }

    // Draw Bubble glass look
    ctx.beginPath();
    ctx.arc(bubble.x, bubble.y, bubble.radius, 0, 2 * Math.PI);
    
    // Bubble gradient fill
    const grad = ctx.createRadialGradient(
      bubble.x - bubble.radius / 3, bubble.y - bubble.radius / 3, bubble.radius / 8,
      bubble.x, bubble.y, bubble.radius
    );
    grad.addColorStop(0, "rgba(255, 255, 255, 0.5)");
    grad.addColorStop(0.3, "rgba(255, 255, 255, 0.15)");
    grad.addColorStop(0.9, bubble.color);
    grad.addColorStop(1, "rgba(255,255,255,0.0)");
    
    ctx.fillStyle = grad;
    ctx.fill();

    // Shine Highlights
    ctx.beginPath();
    ctx.arc(bubble.x - bubble.radius / 3, bubble.y - bubble.radius / 3, bubble.radius / 4, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(255, 255, 255, 0.6)";
    ctx.fill();
    
    ctx.strokeStyle = bubble.color.replace("0.7", "0.9");
    ctx.lineWidth = 2;
    ctx.stroke();
  });
  
  ctx.restore();
}

function createExplosion(x, y, color) {
  const particleCount = 15;
  for (let i = 0; i < particleCount; i++) {
    const angle = Math.random() * Math.PI * 2;
    const speed = Math.random() * 4 + 2;
    particles.push({
      x: x,
      y: y,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed,
      radius: Math.random() * 3 + 2,
      color: color,
      alpha: 1,
      decay: Math.random() * 0.03 + 0.02
    });
  }
}

function updateAndDrawParticles() {
  ctx.save();
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.x += p.vx;
    p.y += p.vy;
    p.alpha -= p.decay;
    
    if (p.alpha <= 0) {
      particles.splice(i, 1);
      continue;
    }

    ctx.beginPath();
    ctx.arc(p.x, p.y, p.radius, 0, 2 * Math.PI);
    ctx.fillStyle = p.color.replace("0.7", `${p.alpha}`);
    ctx.fill();
  }
  ctx.restore();
}

function playPopSound() {
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }

    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    
    osc.type = "sine";
    osc.frequency.setValueAtTime(350, audioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(1000, audioCtx.currentTime + 0.08);
    
    gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.08);
    
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    
    osc.start();
    osc.stop(audioCtx.currentTime + 0.08);
  } catch (e) {
    console.warn("Web Audio Context not permitted yet:", e);
  }
}

// --- DOM Event Bindings ---
document.addEventListener("DOMContentLoaded", () => {
  // Load Models
  initMediaPipe();

  // Camera start/stop
  toggleCameraBtn.addEventListener("click", () => {
    if (isTracking) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  retryCameraBtn.addEventListener("click", () => {
    errorModal.classList.add("hidden");
    startCamera();
  });

  // Dynamic input label values updates
  minDetectionConfidence.addEventListener("input", (e) => {
    detConfVal.textContent = e.target.value;
  });
  minDetectionConfidence.addEventListener("change", (e) => {
    if (handLandmarker) {
      handLandmarker.setOptions({ minDetectionConfidence: parseFloat(e.target.value) });
    }
  });

  minTrackingConfidence.addEventListener("input", (e) => {
    trackConfVal.textContent = e.target.value;
  });
  minTrackingConfidence.addEventListener("change", (e) => {
    if (handLandmarker) {
      handLandmarker.setOptions({ minTrackingConfidence: parseFloat(e.target.value) });
    }
  });

  maxNumHands.addEventListener("input", (e) => {
    maxHandsVal.textContent = e.target.value;
  });
  maxNumHands.addEventListener("change", (e) => {
    if (handLandmarker) {
      handLandmarker.setOptions({ maxNumHands: parseInt(e.target.value) });
    }
  });

  // Tracking smoothness slider input
  smoothingFactorSlider.addEventListener("input", (e) => {
    smoothingValEl.textContent = parseFloat(e.target.value).toFixed(2);
  });

  // Draw Trigger selector change
  drawTriggerSelect.addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "pointing") {
      paintTipEl.textContent = "💡 Extend Index Finger to Draw!";
    } else {
      paintTipEl.textContent = "💡 Pinch Thumb & Index to Draw!";
    }
    // Update description text dynamically if in Paint Mode
    if (activeMode === "paint") {
      const triggerDesc = val === "pointing" ? "extend your Index finger" : "pinch your Thumb and Index finger together";
      modeDescription.textContent = `Write and draw in the air! Lift your hand, ${triggerDesc} to start drawing on the canvas, and release to move the pointer. Customize the color and size using the toolbar.`;
    }
  });

  // Accordion Expand/Collapse
  const accordion = document.querySelector(".accordion");
  const accordionHeader = document.querySelector(".accordion-header");
  accordionHeader.addEventListener("click", () => {
    accordion.classList.toggle("expanded");
  });

  // Tab Menu switching
  const tabs = document.querySelectorAll(".tab-btn");
  tabs.forEach(tab => {
    tab.addEventListener("click", (e) => {
      // Remove active classes
      tabs.forEach(t => t.classList.remove("active"));
      paintControls.classList.add("hidden");
      bubbleControls.classList.add("hidden");
      
      // Reset Blackboard mode when switching tabs
      isBlackboardActive = false;
      viewportBox.classList.remove("blackboard-active");
      webcam.style.opacity = "1";
      blackboardBtn.textContent = "📝 Blackboard: OFF";
      blackboardBtn.classList.remove("active-blackboard");
      
      // Set active
      tab.classList.add("active");
      activeMode = tab.dataset.tab;

      if (activeMode === "telemetry") {
        modeTitle.textContent = "Telemetry Grid Mode";
        modeDescription.textContent = "In this mode, MediaPipe detects the detailed hand structure, mapping 21 coordinates (landmarks) on each hand and drawing the active neon skeleton tracking over the mirrored camera feed.";
      } else if (activeMode === "paint") {
        modeTitle.textContent = "Air Paint Mode";
        const trigger = drawTriggerSelect.value;
        const triggerDesc = trigger === "pointing" ? "extend your Index finger" : "pinch your Thumb and Index finger together";
        modeDescription.textContent = `Write and draw in the air! Lift your hand, ${triggerDesc} to start drawing on the canvas, and release to move the pointer. Customize the color and size using the toolbar.`;
        paintControls.classList.remove("hidden");
      } else if (activeMode === "bubble") {
        modeTitle.textContent = "Bubble Pop Game Mode";
        modeDescription.textContent = "A physical browser game! Press 'Start Game' to float bubbles up. Trace your hands over the camera feed and pop bubbles using your fingertips. Each pop triggers synthesizer notes and scoring multipliers!";
        bubbleControls.classList.remove("hidden");
        startBubbleGame();
      }
    });
  });

  // Air Paint Tool events
  const colors = document.querySelectorAll(".paint-color");
  colors.forEach(col => {
    col.addEventListener("click", () => {
      colors.forEach(c => c.classList.remove("active"));
      col.classList.add("active");
      paintColor = col.dataset.color;
    });
  });

  const sizeSlider = document.getElementById("brushSize");
  const sizeVal = document.getElementById("brushSizeVal");
  sizeSlider.addEventListener("input", (e) => {
    brushSize = parseInt(e.target.value);
    sizeVal.textContent = `${brushSize}px`;
  });

  blackboardBtn.addEventListener("click", () => {
    isBlackboardActive = !isBlackboardActive;
    if (isBlackboardActive) {
      viewportBox.classList.add("blackboard-active");
      webcam.style.opacity = "0";
      blackboardBtn.textContent = "📝 Blackboard: ON";
      blackboardBtn.classList.add("active-blackboard");
    } else {
      viewportBox.classList.remove("blackboard-active");
      webcam.style.opacity = "1";
      blackboardBtn.textContent = "📝 Blackboard: OFF";
      blackboardBtn.classList.remove("active-blackboard");
    }
  });

  document.getElementById("clearPaintBtn").addEventListener("click", () => {
    if (offscreenCtx) {
      offscreenCtx.clearRect(0, 0, offscreenCanvas.width, offscreenCanvas.height);
    }
  });

  document.getElementById("savePaintBtn").addEventListener("click", () => {
    if (offscreenCanvas) {
      const link = document.createElement("a");
      link.download = "handvision-airpaint.png";
      link.href = offscreenCanvas.toDataURL("image/png");
      link.click();
    }
  });

  // Bubble game events
  document.getElementById("startGameBtn").addEventListener("click", () => {
    startBubbleGame();
  });

  document.getElementById("resetGameBtn").addEventListener("click", () => {
    gameScore = 0;
    bubbleScore.textContent = "0";
    bubbles = [];
    particles = [];
    if (gameActive) {
      for (let i = 0; i < 5; i++) {
        spawnBubble();
      }
    }
  });
});
