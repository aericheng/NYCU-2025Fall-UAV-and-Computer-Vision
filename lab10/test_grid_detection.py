"""
測試九宮格檢測功能
用於驗證轉角判斷邏輯是否正確
"""
import cv2
import numpy as np

def test_grid_patterns():
    """測試不同線條模式的九宮格檢測"""
    
    # 建立測試影像 (300x300)
    size = 300
    test_cases = {
        "垂直線": np.zeros((size, size), dtype=np.uint8),
        "水平線": np.zeros((size, size), dtype=np.uint8),
        "左上角": np.zeros((size, size), dtype=np.uint8),
        "左下角": np.zeros((size, size), dtype=np.uint8),
    }
    
    # 繪製垂直線 (中央一條)
    cv2.line(test_cases["垂直線"], (size//2, 0), (size//2, size), 255, 30)
    
    # 繪製水平線 (中央一條)
    cv2.line(test_cases["水平線"], (0, size//2), (size, size//2), 255, 30)
    
    # 繪製左上角 (L 型)
    cv2.line(test_cases["左上角"], (size//2, 0), (size//2, size//2), 255, 30)
    cv2.line(test_cases["左上角"], (0, size//2), (size//2, size//2), 255, 30)
    
    # 繪製左下角 (⌐ 型)
    cv2.line(test_cases["左下角"], (size//2, size//2), (size//2, size), 255, 30)
    cv2.line(test_cases["左下角"], (0, size//2), (size//2, size//2), 255, 30)
    
    # 模擬九宮格檢測
    for name, img in test_cases.items():
        h, w = img.shape
        grid_size = w // 5
        center_x, center_y = w // 2, h // 2
        
        positions = [
            (center_x - grid_size, center_y - grid_size),  # 0: 左上
            (center_x, center_y - grid_size),              # 1: 中上
            (center_x + grid_size, center_y - grid_size),  # 2: 右上
            (center_x - grid_size, center_y),              # 3: 左中
            (center_x, center_y),                          # 4: 中中
            (center_x + grid_size, center_y),              # 5: 右中
            (center_x - grid_size, center_y + grid_size),  # 6: 左下
            (center_x, center_y + grid_size),              # 7: 中下
            (center_x + grid_size, center_y + grid_size),  # 8: 右下
        ]
        
        grid_results = []
        for i, (start_x, start_y) in enumerate(positions):
            x1 = max(0, start_x)
            y1 = max(0, start_y)
            x2 = min(w, start_x + grid_size)
            y2 = min(h, start_y + grid_size)
            
            grid_region = img[y1:y2, x1:x2]
            if grid_region.size > 0:
                white_ratio = np.sum(grid_region == 255) / grid_region.size
                has_line = white_ratio > 0.15
                grid_results.append(has_line)
            else:
                grid_results.append(False)
        
        # 繪製九宮格
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for i, (start_x, start_y) in enumerate(positions):
            x1, y1 = max(0, start_x), max(0, start_y)
            x2 = min(img.shape[1], start_x + grid_size)
            y2 = min(img.shape[0], start_y + grid_size)
            
            color = (0, 255, 0) if grid_results[i] else (0, 0, 255)
            cv2.rectangle(img_color, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_color, str(i), (x1 + 10, y1 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 判斷線條類型
        vertical = grid_results[1] and grid_results[4] and grid_results[7]
        horizontal = grid_results[3] and grid_results[4] and grid_results[5]
        corner_left_up = grid_results[1] and grid_results[3] and not grid_results[7] and not grid_results[5]
        corner_left_down = grid_results[7] and grid_results[3] and not grid_results[1] and not grid_results[5]
        
        result_text = ""
        if corner_left_up:
            result_text = "LEFT_UP CORNER"
        elif corner_left_down:
            result_text = "LEFT_DOWN CORNER"
        elif vertical:
            result_text = "VERTICAL LINE"
        elif horizontal:
            result_text = "HORIZONTAL LINE"
        else:
            result_text = "UNKNOWN"
        
        # 顯示結果
        cv2.putText(img_color, f"{name}: {result_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img_color, f"Grid: {grid_results}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.imshow(name, img_color)
        print(f"\n{name}:")
        print(f"  Grid結果: {grid_results}")
        print(f"  判定: {result_text}")
    
    print("\n按任意鍵關閉視窗...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_grid_patterns()
