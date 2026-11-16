#!/usr/bin/env python3
"""ROS 视觉前端：相机 RGB -> YOLO 检测 + SAM2 分割 -> object_id_mask。

发布：
  /{cam_ns}/object_id_mask   sensor_msgs/Image (mono16)
      0=背景，1..N=物体 id
  /{cam_ns}/object_labels    std_msgs/String
      JSON: {"1":"cup","2":"box"}
服务：
  /{cam_ns}/trigger_vision   std_srvs/Trigger

启动（需要 ultralytics + SAM/SAM2 权重）：
  rosrun piper vision_frontend_node.py _cam_ns:=arm1_cam \
      _classes:="[cup,bottle,bowl,box]" \
      _yolo:=yolov8s-world.pt _sam:=sam2.1_b.pt
"""

import json
import os
import threading
import time

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse

from vision_frontend import detect_and_segment, draw_objects


def _show_annotated(vis, mode="pil"):
    """在独立线程里弹窗，避免阻塞 trigger_vision 服务。"""
    try:
        if mode == "pil":
            from PIL import Image as PILImage
            PILImage.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)).show()
        elif mode == "matplotlib":
            import matplotlib.pyplot as plt
            plt.figure("vision_frontend")
            plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.title("vision_frontend: id:class score")
            plt.show(block=False)
            plt.pause(0.1)
    except Exception as exc:
        print("[vision_frontend_node] show failed: %s" % exc)


class VisionNode:
    def __init__(self):
        self.cam_ns = rospy.get_param("~cam_ns", "arm1_cam")
        self.classes = rospy.get_param("~classes", ["cup", "bottle", "bowl", "box"])
        if isinstance(self.classes, str):
            self.classes = [s.strip() for s in self.classes.strip("[]").split(",") if s.strip()]
        self.yolo_path = rospy.get_param("~yolo", "yolov8s-world.pt")
        self.sam_path = rospy.get_param("~sam", "sam2.1_b.pt")
        self.conf = float(rospy.get_param("~conf", 0.25))
        self.device = rospy.get_param("~device", "cuda")
        self.vis_enable = bool(rospy.get_param("~vis", True))
        self.vis_dir = rospy.get_param("~vis_dir", "/tmp/vision_frontend")
        self.show_vis = bool(rospy.get_param("~show_vis", True))
        self.show_mode = str(rospy.get_param("~show_mode", "pil")).lower()
        self.bridge = CvBridge()
        self.rgb = None

        self.mask_pub = rospy.Publisher("/%s/object_id_mask" % self.cam_ns,
                                        Image, queue_size=1)
        self.label_pub = rospy.Publisher("/%s/object_labels" % self.cam_ns,
                                         String, queue_size=1)
        self.vis_pub = rospy.Publisher("/%s/vision_frontend/annotated" % self.cam_ns,
                                       Image, queue_size=1)
        rospy.Subscriber("/%s/color/image_raw" % self.cam_ns, Image,
                         self.rgb_cb, queue_size=1, buff_size=2**24)
        rospy.Service("/%s/trigger_vision" % self.cam_ns, Trigger, self.handle)

    def rgb_cb(self, msg):
        self.rgb = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def handle(self, req):
        if self.rgb is None:
            return TriggerResponse(False, "no rgb")
        try:
            objects = detect_and_segment(
                self.rgb, self.classes, self.yolo_path, self.sam_path,
                conf=self.conf, device=self.device)
            H, W = self.rgb.shape[:2]
            id_mask = np.zeros((H, W), dtype=np.uint16)
            labels = {}
            for o in objects:
                # 直接使用 detect_and_segment 的 1-based id；
                # 这样 annotated 图上的 id = object_id_mask 的值 = 服务参数 id。
                oid = int(o["id"])
                m = o["mask"].astype(bool)
                id_mask[m] = oid
                labels[str(oid)] = o["class"]
            msg = self.bridge.cv2_to_imgmsg(id_mask, encoding="mono16")
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "%s_color_optical_frame" % self.cam_ns
            self.mask_pub.publish(msg)
            self.label_pub.publish(String(data=json.dumps(labels, ensure_ascii=False)))

            if self.vis_enable:
                vis = draw_objects(self.rgb, objects)
                vis_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
                vis_msg.header = msg.header
                self.vis_pub.publish(vis_msg)
                if self.vis_dir:
                    try:
                        os.makedirs(self.vis_dir, exist_ok=True)
                        fn = os.path.join(self.vis_dir,
                                          "vision_%d.jpg" % int(time.time() * 1000))
                        cv2.imwrite(fn, vis)
                        rospy.loginfo("vis saved: %s", fn)
                    except Exception as exc:
                        rospy.logwarn("vis save failed: %s", exc)

                # 图像窗口放到线程里，不阻塞服务返回。
                if self.show_vis:
                    threading.Thread(target=_show_annotated,
                                     args=(vis.copy(), self.show_mode),
                                     daemon=True).start()

            return TriggerResponse(True, "objects=%d" % len(objects))
        except Exception as exc:
            rospy.logerr("vision frontend failed: %s", exc)
            return TriggerResponse(False, str(exc))


def main():
    rospy.init_node("hggd_vision_frontend")
    VisionNode()
    rospy.loginfo("ready: call /%s/trigger_vision" % rospy.get_param("~cam_ns", "arm1_cam"))
    rospy.spin()


if __name__ == "__main__":
    main()
