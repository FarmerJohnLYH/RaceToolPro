
    
    # 定义各数据区域ROI
    throttle_roi = frame[int(h*0.8):int(h*0.95), int(w*0.02):int(w*0.12)]  # 油门区域
    brake_roi = frame[int(h*0.8):int(h*0.95), int(w*0.14):int(w*0.24)]    # 刹车区域
    speed_roi = frame[int(h*0.75):int(h*0.9), int(w*0.35):int(w*0.55)]    # 速度区域
    
    # OCR识别各区域
    throttle_text = ocr.ocr(throttle_roi, cls=False)[0][0][1][0] if ocr.ocr(throttle_roi, cls=False) else "0"
    brake_text = ocr.ocr(brake_roi, cls=False)[0][0][1][0] if ocr.