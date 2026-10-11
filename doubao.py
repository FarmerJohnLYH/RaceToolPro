import cv2
import numpy as np
from paddleocr import PaddleOCR
import os

# 初始化OCR工具
ocr = PaddleOCR(use_angle_cls=True, lang='en')  # 初始化英文OCR模型

def extract_frame_data(frame):
    """从单帧图像中提取仪表盘数据"""
    h, w = frame.shape[:2]
    
    # 定义各数据区域ROI
    throttle_roi = frame[int(h*0.8):int(h*0.95), int(w*0.02):int(w*0.12)]  # 油门区域
    brake_roi = frame[int(h*0.8):int(h*0.95), int(w*0.14):int(w*0.24)]    # 刹车区域
    speed_roi = frame[int(h*0.75):int(h*0.9), int(w*0.35):int(w*0.55)]    # 速度区域
    
    # OCR识别各区域
    throttle_text = ocr.ocr(throttle_roi, cls=False)[0][0][1][0] if ocr.ocr(throttle_roi, cls=False) else "0"
    brake_text = ocr.ocr(brake_roi, cls=False)[0][0][1][0] if ocr.ocr(brake_roi, cls=False) else "0"
    speed_text = ocr.ocr(speed_roi, cls=False)[0][0][1][0] if ocr.ocr(speed_roi, cls=False) else "0"
    
    # 转换为数值
    throttle = int(throttle_text) if throttle_text.isdigit() else 0
    brake = int(brake_text) if brake_text.isdigit() else 0
    speed = int(speed_text) if speed_text.isdigit() else 0
    
    return throttle, brake, speed

def process_video(video_path, output_video_path="temp.mp4", output_map_path="track_map.png"):
    """处理整个赛道视频并生成分析结果"""
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    # 提取赛道底图（从第一帧右下角截取）
    ret, first_frame = cap.read()
    if not ret:
        raise ValueError("无法读取视频文件")
    track_map_roi = first_frame[int(height*0.7):int(height*0.98), int(width*0.8):int(width*0.98)]
    track_map = track_map_roi.copy()
    track_h, track_w = track_map.shape[:2]
    
    # 初始化数据存储
    frame_data = []
    min_speeds = {}  # 存储每个弯道的最低速度
    
    # 逐帧处理
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # 提取当前帧数据
        throttle, brake, speed = extract_frame_data(frame)
        
        # 计算赛道位置映射（简化为基于时间的线性映射）
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        track_pos = (frame_idx / cap.get(cv2.CAP_PROP_FRAME_COUNT)) * track_w
        
        # 保存帧数据
        frame_data.append({
            "position": track_pos,
            "throttle": throttle,
            "brake": brake,
            "speed": speed
        })
        
        # 在帧上绘制数据
        cv2.putText(frame, f"Throttle: {throttle}%", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Brake: {brake}%", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, f"Speed: {speed} km/h", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        out.write(frame)
    
    cap.release()
    out.release()
    
    # 识别弯道与最低速度
    if frame_data:
        # 计算速度变化率识别弯道
        speed_changes = [abs(frame_data[i]["speed"] - frame_data[i-1]["speed"]) for i in range(1, len(frame_data))]
        avg_change = np.mean(speed_changes) if speed_changes else 0
        
        # 标记弯道区间
        in_corner = False
        current_corner = []
        for data in frame_data:
            if data["speed"] < np.mean([d["speed"] for d in frame_data]) * 0.7:  # 速度低于平均70%判定为弯道
                current_corner.append(data["speed"])
                in_corner = True
            elif in_corner and current_corner:
                min_speeds[len(min_speeds)] = min(current_corner)
                current_corner = []
                in_corner = False
        
        # 创建热力图
        heat_map = np.zeros_like(track_map, dtype=np.float32)
        for data in frame_data:
            x = int(data["position"])
            if 0 <= x < track_w:
                # 计算颜色透明度
                blue = data["throttle"] / 100.0
                red = data["brake"] / 100.0
                heat_map[:, x] = cv2.addWeighted(heat_map[:, x], 1, 
                                                np.array([0, 0, red*255], dtype=np.float32), red, 0)
                heat_map[:, x] = cv2.addWeighted(heat_map[:, x], 1, 
                                                np.array([blue*255, 0, 0], dtype=np.float32), blue, 0)
        
        # 合并热力图与赛道底图
        result = cv2.addWeighted(track_map, 0.7, heat_map.astype(np.uint8), 0.3, 0)
        
        # 标注弯道最低速度
        for corner_idx, min_speed in min_speeds.items():
            # 计算弯道中心位置（简化处理）
            corner_center_x = int(track_w * (corner_idx + 1) / (len(min_speeds) + 1))
            cv2.putText(result, f"{min_speed} km/h", (corner_center_x, track_h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imwrite(output_map_path, result)
        print(f"分析完成！临时视频已保存至: {output_video_path}")
        print(f"最终赛道地图已保存至: {output_map_path}")

if __name__ == "__main__":
    # 示例调用
    process_video(rf"RaceClips\2026-01-31_12-11-55\2026-01-31_12-21-55_Front.mp4")  # 替换为你的赛道视频路径