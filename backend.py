#!/usr/bin/env python3
"""Prana Rover dashboard backend with ROS 2 telemetry and multi-camera streaming.

Run in a ROS 2 Humble-sourced terminal:
    source /opt/ros/humble/setup.bash
    python3 backend_updated.py

Dependencies (ROS packages should be installed through apt):
    sudo apt install ros-humble-cv-bridge
    python3 -m pip install fastapi uvicorn opencv-python pydantic

Optional environment variables:
    CAMERA_TOPICS='{"realsense":"/camera/camera/color/image_raw","zed":"/zed/zed_node/rgb/image_rect_color","webcam1":"/webcam1/image_raw","ipcam1":"/webcam2/image_raw"}'
    REALSENSE_TOPIC=/camera/camera/color/image_raw
    ZED_TOPIC=/zed/zed_node/rgb/image_rect_color
    WEBCAM1_TOPIC=/webcam1/image_raw
    IPCAM1_TOPIC=/webcam2/image_raw
    CAMERA_FPS=15
    JPEG_QUALITY=80
    BACKEND_PORT=8000
"""

import asyncio
import json
import logging
import os
import threading
import time
from typing import Dict, Optional

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse
from nav_msgs.msg import Odometry
from pydantic import BaseModel
from sensor_msgs.msg import BatteryState, Image, NavSatFix
from std_msgs.msg import Bool, Float32MultiArray, String
import uvicorn

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("rover-backend")

CAMERA_FPS = max(1, int(os.getenv("CAMERA_FPS", "15")))
JPEG_QUALITY = max(30, min(95, int(os.getenv("JPEG_QUALITY", "80"))))


def load_camera_topics() -> Dict[str, str]:
    """Build camera_name -> ROS 2 sensor_msgs/Image topic mapping."""
    default_topics = {
        "realsense": os.getenv("REALSENSE_TOPIC", "/camera/camera/color/image_raw"),
        "zed": os.getenv("ZED_TOPIC", "/zed/zed_node/rgb/image_rect_color"),
        "webcam1": os.getenv("WEBCAM1_TOPIC", "/logi/image_raw"),
        "ipcam1": os.getenv("IPCAM1_TOPIC", "/lapcare/image_raw"),
    }

    raw_json = os.getenv("CAMERA_TOPICS", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for key, topic in parsed.items():
                    if isinstance(key, str) and isinstance(topic, str) and topic.strip():
                        default_topics[key.strip()] = topic.strip()
            else:
                log.warning("CAMERA_TOPICS must be a JSON object mapping camera names to topics")
        except json.JSONDecodeError as exc:
            log.warning("Failed to parse CAMERA_TOPICS JSON: %s", exc)

    return default_topics


CAMERA_TOPICS = load_camera_topics()

state_lock = threading.Lock()
image_lock = threading.Lock()

latest_frames: Dict[str, Optional[object]] = {name: None for name in CAMERA_TOPICS}
last_frame_time: Dict[str, Optional[float]] = {name: None for name in CAMERA_TOPICS}
camera_enabled: Dict[str, bool] = {name: True for name in CAMERA_TOPICS}
camera_errors: Dict[str, str] = {
    name: f"Waiting for ROS 2 topic {topic}" for name, topic in CAMERA_TOPICS.items()
}


class CameraToggleRequest(BaseModel):
    enabled: bool


class RoverNode(Node):
    def __init__(self, camera_topics: Dict[str, str]):
        super().__init__("rover_backend")
        self.bridge = CvBridge()
        self.camera_topics = camera_topics
        self.state = {
            "battery": {"voltage": None, "percent": None, "current": None},
            "speed": None,
            "power": None,
            "autonomy": None,
            "gps": {"lat": None, "lon": None, "alt": None},
            "wheels": {"fl": None, "fr": None, "rl": None, "rr": None},
            "abex": {
                "soil_temp": None, "atm_temp": None, "soil_hum": None,
                "atm_hum": None, "soil_ph": None, "atm_ph": None,
                "soil_pres": None, "atm_pres": None,
            },
            "object": None,
            "panorama": None,
        }

        # Publishers used by the dashboard command buttons.
        self.kill_pub = self.create_publisher(Bool, "/rover/kill_switch", 10)
        self.reloc_pub = self.create_publisher(Bool, "/autonomy/relocalize", 10)
        self.clear_pub = self.create_publisher(Bool, "/autonomy/clear_costmap", 10)

        # Telemetry subscriptions.
        self.create_subscription(BatteryState, "/battery/state", self.battery_cb, 10)
        self.create_subscription(NavSatFix, "/gps/fix", self.gps_cb, 10)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(Float32MultiArray, "/wheel_states", self.wheel_cb, 10)
        self.create_subscription(Float32MultiArray, "/abex/data", self.abex_cb, 10)
        self.create_subscription(String, "/rover/autonomy_status", self.autonomy_cb, 10)

        # Subscribe to every configured ROS 2 camera Image topic.
        self._cam_subs = []
        for cam_name, topic in self.camera_topics.items():
            sub = self.create_subscription(
                Image,
                topic,
                lambda msg, name=cam_name: self.camera_image_cb(msg, name),
                qos_profile_sensor_data,
            )
            self._cam_subs.append(sub)
            self.get_logger().info(f"Subscribed camera '{cam_name}' to ROS 2 topic: {topic}")

    def battery_cb(self, msg):
        percent = None
        try:
            if msg.percentage >= 0:
                percent = round(float(msg.percentage) * 100, 1)
        except (TypeError, ValueError):
            pass
        with state_lock:
            voltage = float(msg.voltage)
            current = float(msg.current)
            if not (voltage == voltage and abs(voltage) != float("inf")):
                voltage = None
            if not (current == current and abs(current) != float("inf")):
                current = None
            self.state["battery"] = {
                "voltage": round(voltage, 2) if voltage is not None else None,
                "percent": percent,
                "current": round(current, 2) if current is not None else None,
            }
            self.state["power"] = (
                round(abs(voltage * current), 1)
                if voltage is not None and current is not None else None
            )

    def gps_cb(self, msg):
        with state_lock:
            self.state["gps"] = {
                "lat": float(msg.latitude),
                "lon": float(msg.longitude),
                "alt": float(msg.altitude),
            }

    def odom_cb(self, msg):
        v = msg.twist.twist.linear
        speed = (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5
        with state_lock:
            self.state["speed"] = round(speed, 3)

    def wheel_cb(self, msg):
        if len(msg.data) < 4:
            self.get_logger().warning("/wheel_states needs at least 4 values")
            return
        names = ("fl", "fr", "rl", "rr")
        with state_lock:
            for i, name in enumerate(names):
                self.state["wheels"][name] = float(msg.data[i])

    def abex_cb(self, msg):
        if len(msg.data) < 3:
            self.get_logger().warning("/abex/data needs at least 3 values")
            return
        with state_lock:
            self.state["abex"].update({
                "soil_temp": float(msg.data[0]),
                "atm_temp": float(msg.data[1]),
                "soil_ph": float(msg.data[2]),
            })

    def autonomy_cb(self, msg):
        value = msg.data.strip().upper()
        if value:
            with state_lock:
                self.state["autonomy"] = value

    def camera_image_cb(self, msg: Image, cam_name: str):
        with image_lock:
            if not camera_enabled.get(cam_name, True):
                return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with image_lock:
                latest_frames[cam_name] = frame.copy()
                last_frame_time[cam_name] = time.monotonic()
                camera_errors[cam_name] = ""
        except Exception as exc:
            with image_lock:
                camera_errors[cam_name] = f"Image conversion failed: {exc}"
            self.get_logger().error(f"Camera '{cam_name}' conversion failed: {exc}")


# Initialize ROS 2 and start spinning in the background.
if not rclpy.ok():
    rclpy.init(args=None)
node = RoverNode(CAMERA_TOPICS)
ros_thread = threading.Thread(target=lambda: rclpy.spin(node), daemon=True, name="ros-spin")
ros_thread.start()

app = FastAPI(title="Prana Rover Dashboard Backend", version="1.3.0")


def mjpeg_response(frame_generator):
    return StreamingResponse(
        frame_generator,
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


def ros_camera_generator(cam_name: str):
    """Stream latest frames received from ROS 2 for a specific camera."""
    interval = 1.0 / CAMERA_FPS
    while True:
        with image_lock:
            is_enabled = camera_enabled.get(cam_name, True)
            frame = latest_frames.get(cam_name) if is_enabled else None
            frame_copy = None if frame is None else frame.copy()

        if not is_enabled:
            time.sleep(interval)
            continue

        if frame_copy is not None:
            ok, encoded = cv2.imencode(
                ".jpg", frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            if ok:
                jpeg = encoded.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
        time.sleep(interval)


@app.get("/")
def root():
    camera_routes = [f"/camera/{name}" for name in CAMERA_TOPICS]
    return {
        "name": "Prana Rover Dashboard Backend",
        "status": "ok",
        "endpoints": [
            "/health",
            "/ws",
            *camera_routes,
            "/kill",
            "/relocalize",
            "/clear_costmap",
        ],
    }


@app.get("/health")
def health():
    now = time.monotonic()
    cameras_status = {}
    with image_lock:
        for name, topic in CAMERA_TOPICS.items():
            last_t = last_frame_time.get(name)
            age_sec = round(now - last_t, 2) if last_t is not None else None
            cameras_status[name] = {
                "topic": topic,
                "enabled": camera_enabled.get(name, True),
                "has_frame": latest_frames.get(name) is not None,
                "frame_age_sec": age_sec,
                "error": camera_errors.get(name) or None,
            }

    return {
        "ok": True,
        "ros2_ok": rclpy.ok(),
        "cameras": cameras_status,
    }


@app.post("/kill")
def kill():
    if not rclpy.ok():
        raise HTTPException(status_code=503, detail="ROS 2 is not available")
    node.kill_pub.publish(Bool(data=True))
    return {"status": "KILL SENT"}


@app.post("/relocalize")
def relocalize():
    if not rclpy.ok():
        raise HTTPException(status_code=503, detail="ROS 2 is not available")
    node.reloc_pub.publish(Bool(data=True))
    return {"status": "RELOCALIZE SENT"}


@app.post("/clear_costmap")
def clear_costmap():
    if not rclpy.ok():
        raise HTTPException(status_code=503, detail="ROS 2 is not available")
    node.clear_pub.publish(Bool(data=True))
    return {"status": "COSTMAP CLEARED"}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            with state_lock:
                packet = json.loads(json.dumps(node.state))
            await ws.send_text(json.dumps(packet))
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.debug("WebSocket connection ended: %s", exc)


@app.post("/camera/{cam_name}/enabled")
def set_camera_enabled(cam_name: str, body: CameraToggleRequest):
    if cam_name not in CAMERA_TOPICS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown camera '{cam_name}'. Available: {list(CAMERA_TOPICS.keys())}",
        )
    with image_lock:
        camera_enabled[cam_name] = body.enabled
        if not body.enabled:
            latest_frames[cam_name] = None
            last_frame_time[cam_name] = None
            camera_errors[cam_name] = "Disabled by dashboard"
        else:
            camera_errors[cam_name] = f"Waiting for ROS 2 topic {CAMERA_TOPICS[cam_name]}"
    return {"camera": cam_name, "enabled": body.enabled}


@app.get("/camera/{cam_name}")
def camera_stream(cam_name: str):
    if cam_name not in CAMERA_TOPICS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown camera '{cam_name}'. Available: {list(CAMERA_TOPICS.keys())}",
        )
    return mjpeg_response(ros_camera_generator(cam_name))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("BACKEND_PORT", "8000")))

