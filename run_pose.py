from ultralytics import YOLO
import cv2

# --- 目标：使用文档中提到的 yolo26n-pose 模型 ---
MODEL_NAME = "yolo26n-pose.pt"
IMAGE_PATH = 'test_image.png'

print(f"--- 最终尝试 ---")
print(f"正在加载指定的模型: {MODEL_NAME}")
print("-" * 20)

try:
    # 只使用这一行加载，这是最标准的方式
    model = YOLO(MODEL_NAME)
    
    # 运行预测
    results = model(IMAGE_PATH)

    print("\n模型预测完成，正在处理结果...")

    # 可视化
    if results:
        annotated_frame = results[0].plot()
        cv2.imshow("YOLO26 Pose Estimation", annotated_frame)
        cv2.imwrite("yolo26_result.jpg", annotated_frame)
        print("结果已保存到 yolo26_result.jpg")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("未检测到结果。")

except Exception as e:
    print(f"\n程序运行出错: {e}")
    print("\n请将完整的错误信息告诉我，这是解决问题的关键。")

print("\n程序结束。")