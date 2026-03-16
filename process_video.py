from ultralytics import YOLO
import cv2
import json

# --- 配置 ---
MODEL_NAME = "yolo26n-pose.pt"
VIDEO_PATH = "video.mp4"
OUTPUT_JSON_PATH = "tracked_person_keypoints.json"

# --- 加载模型 ---
model = YOLO(MODEL_NAME)

# --- 打开视频 ---
cap = cv2.VideoCapture(VIDEO_PATH)
# ... (省略错误检查)

all_frames_data = {}
frame_count = 0

print("开始逐帧处理视频 (支持多人并进行追踪)...")

# --- 循环处理每一帧 ---
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # --- 关键改动：使用 .track() 方法 ---
    # persist=True 告诉追踪器，在没有检测到目标的帧之间保持对目标的记忆
    # tracker="bytetrack.yaml" 是一个推荐的高性能追踪器配置
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    
    current_frame_persons = []
    
    # 检查是否检测到了任何追踪框
    if results and results[0].boxes and results[0].boxes.id is not None:
        
        # 获取追踪ID
        track_ids = results[0].boxes.id.int().cpu().tolist()
        # 获取对应的关键点
        all_keypoints = results[0].keypoints.xyn
        
        # 遍历每个被追踪到的人
        for i, person_id in enumerate(track_ids):
            
            keypoints_list = all_keypoints[i].cpu().numpy().tolist()
            
            current_frame_persons.append({
                "person_id": person_id, # <-- 这里现在是真正的、唯一的追踪ID！
                "keypoints": keypoints_list
            })

    all_frames_data[f"frame_{frame_count}"] = current_frame_persons
    frame_count += 1
    print(f"\r已处理 {frame_count} 帧...", end="")

# ... (省略释放资源和保存JSON的部分)
cap.release()
print(f"\n视频处理完成！")
with open(OUTPUT_JSON_PATH, 'w') as f:
    json.dump(all_frames_data, f, indent=4)
print(f"带追踪ID的关键点数据已保存到: {OUTPUT_JSON_PATH}")