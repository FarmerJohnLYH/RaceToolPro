import cv2
import numpy as np
from paddleocr import PaddleOCR
import os

class RaceTrackAnalyzer:
    def __init__(self, video_path):
        self.video_path = video_path
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        self.frame_data = []  # 存储每帧数据
        self.track_map = None  # 赛道地图
        self.track_positions = []  # 赛道坐标点
        
    def extract_frames(self):
        """步骤1：提取视频帧"""
        cap = cv2.VideoCapture(self.video_path)
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # 每10帧处理一次（可根据需要调整）
            if frame_count % 10 == 0:
                self.process_frame(frame, frame_count)
                
            frame_count += 1
            
        cap.release()
        return frame_count
    
    def process_frame(self, frame, frame_id):
        """步骤2：OCR识别数据"""
        height, width = frame.shape[:2]
        
        # 定义各区域ROI（基于示例图片布局）
        roi_throttle = frame[height-150:height-100, 50:150]  # 油门区域
        roi_brake = frame[height-150:height-100, 150:250]    # 刹车区域
        roi_speed = frame[height-120:height-80, width//2-100:width//2+100]  # 速度区域
        roi_track = frame[height-200:height-50, width-250:width-50]  # 赛道地图区域
        
        # OCR识别
        throttle = self.extract_percentage(roi_throttle, "throttle")
        brake = self.extract_percentage(roi_brake, "brake")
        speed = self.extract_speed(roi_speed)
        track_pos = self.extract_track_position(roi_track)
        
        # 存储数据
        data = {
            'frame_id': frame_id,
            'throttle': throttle,
            'brake': brake,
            'speed': speed,
            'track_pos': track_pos,
            'frame': frame
        }
        self.frame_data.append(data)
        
        return data
    
    def extract_percentage(self, roi, type_name):
        """提取百分比数值"""
        result = self.ocr.ocr(roi, cls=True)
        if result and result[0]:
            text = result[0][0][1][0]
            try:
                # 提取数字
                numbers = [int(s) for s in text.split() if s.isdigit()]
                if numbers:
                    return min(100, max(0, numbers[0]))  # 限制在0-100范围
            except:
                pass
        return 0 if type_name == "throttle" else 0
    
    def extract_speed(self, roi):
        """提取速度数值"""
        result = self.ocr.ocr(roi, cls=True)
        if result and result[0]:
            text = result[0][0][1][0]
            try:
                # 提取速度数字（如"164"）
                for word in text.split():
                    if word.isdigit():
                        return int(word)
            except:
                pass
        return 0
    
    def extract_track_position(self, roi):
        """提取赛道位置（简化为ROI中心点）"""
        # 实际应用中需要更复杂的赛道坐标映射
        height, width = roi.shape[:2]
        return (width//2, height//2)
    
    def create_track_map(self):
        """步骤3-7：创建赛道热力图并标注"""
        if not self.frame_data:
            return None
            
        # 创建空白赛道地图（实际应从视频中提取或使用预设地图）
        map_size = (800, 600)
        track_map = np.ones((*map_size, 3), dtype=np.uint8) * 255
        
        # 绘制热力图
        for data in self.frame_data:
            if data['track_pos']:
                x, y = data['track_pos']
                # 缩放坐标到地图尺寸
                x = int(x * map_size[0] / 250)
                y = int(y * map_size[1] / 150)
                
                # 计算颜色
                if data['brake'] > 0:
                    # 红色表示刹车
                    red_intensity = int(255 * data['brake'] / 100)
                    color = (0, 0, red_intensity)
                    cv2.circle(track_map, (x, y), 3, color, -1)
                elif data['throttle'] > 0:
                    # 蓝色表示油门
                    blue_intensity = int(255 * data['throttle'] / 100)
                    color = (blue_intensity, 0, 0)
                    cv2.circle(track_map, (x, y), 3, color, -1)
        
        # 识别弯道并标注最低速度
        corners = self.detect_corners()
        for corner in corners:
            if corner['min_speed'] > 0:
                x, y = corner['position']
                cv2.putText(track_map, f"{corner['min_speed']}km/h", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (0, 0, 0), 2)
        
        self.track_map = track_map
        return track_map
    
    def detect_corners(self):
        """识别弯道和最低弯速"""
        corners = []
        in_corner = False
        corner_start = 0
        min_speed = float('inf')
        corner_pos = None
        
        for i in range(1, len(self.frame_data)-1):
            speed = self.frame_data[i]['speed']
            prev_speed = self.frame_data[i-1]['speed']
            next_speed = self.frame_data[i+1]['speed']
            
            # 速度下降并低于前后帧可能是弯道
            if speed < prev_speed * 0.8 and speed < next_speed * 0.8:
                if not in_corner:
                    in_corner = True
                    corner_start = i
                    min_speed = speed
                    corner_pos = self.frame_data[i]['track_pos']
                else:
                    if speed < min_speed:
                        min_speed = speed
                        corner_pos = self.frame_data[i]['track_pos']
            elif in_corner:
                # 弯道结束
                if min_speed < float('inf') and corner_pos:
                    corners.append({
                        'position': corner_pos,
                        'min_speed': min_speed,
                        'start_frame': corner_start,
                        'end_frame': i
                    })
                in_corner = False
                min_speed = float('inf')
        
        return corners
    
    def save_results(self, output_path="track_map_output.png"):
        """保存结果"""
        if self.track_map is not None:
            cv2.imwrite(output_path, self.track_map)
            print(f"赛道地图已保存至: {output_path}")
            return True
        return False
    
    def create_temp_video(self):
        """步骤3.1：创建临时视频（可选）"""
        if not self.frame_data:
            return
            
        # 获取第一帧的尺寸
        frame_height, frame_width = self.frame_data[0]['frame'].shape[:2]
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('temp.mp4', fourcc, 20.0, (frame_width, frame_height))
        
        for data in self.frame_data:
            frame = data['frame'].copy()
            
            # 在帧上添加数据
            info_text = f"Frame: {data['frame_id']} | Speed: {data['speed']}km/h"
            info_text += f" | Throttle: {data['throttle']}% | Brake: {data['brake']}%"
            
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            out.write(frame)
        
        out.release()
        print("临时视频已保存至: temp.mp4")


def main():
    # 使用示例
    video_path = rf"RaceClips\2026-01-31_12-11-55\2026-01-31_12-21-55_Front.mp4"  # 替换为实际视频路径
    
    if not os.path.exists(video_path):
        print(f"视频文件不存在: {video_path}")
        print("请修改代码中的video_path变量为你的视频文件路径")
        return
    
    # 创建分析器
    analyzer = RaceTrackAnalyzer(video_path)
    
    print("正在提取视频帧...")
    frame_count = analyzer.extract_frames()
    print(f"处理完成，共处理{frame_count}帧")
    
    print("正在创建临时视频...")
    analyzer.create_temp_video()
    
    print("正在生成赛道地图...")
    track_map = analyzer.create_track_map()
    
    if track_map is not None:
        analyzer.save_results("final_track_map.png")
        
        # 显示结果
        cv2.imshow("Track Map", track_map)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()