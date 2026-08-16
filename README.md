无人机检测数据集
无人机检测数据集，含20198张航拍及地面实拍图像，总计20844个精准标注框。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dd9cd511fff743dba91c795c84675e5f.png)


覆盖无人机飞行中与地面停放等状态，场景多样，适用于低空安防与空域监管等任务。

单类别标注（UAV/drone），YOLO格式即拿即用，已划分训练验证测试集。

适合无人机反制系统、机场净空监测、低空交通管理等科研与项目场景。

|项目|详情|
| ---- | ---- |
|数据集名称|无人机检测数据集|
|图像总数量|20198张|
|标注总数|20844个标注框|
|标注格式|YOLO txt目标检测格式|
|类别|1类：UAV/drone（无人机）|
|样本场景|航拍视角、地面实拍；包含飞行状态、地面停放无人机；多环境复杂背景|
|数据集划分|已划分 train / val / test|
|适用任务|低空安防、反无人机、机场净空监测、低空交通管理、目标检测算法科研开发|
|关键词|无人机检测，反UAV，低空安防，机场净空，YOLO目标检测|

### data.yaml配置
```yaml
path: ./uav_detect_dataset
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: drone
```

### 简易训练代码
```python
from ultralytics import YOLO

#加载预训练权重
model = YOLO("yolo11s.pt")

#模型训练
model.train(
    data="uav_detect_dataset.yaml",
    epochs=80,
    imgsz=640,
    batch=8,
    device=0
)

#模型验证
metrics = model.val()
print(f"mAP@0.5 : {metrics.box.map50:.4f}")
```

### 推理测试代码
```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict("test.jpg", conf=0.25, save=True)
for r in results:
    boxes = r.boxes
    print(f"识别到无人机数量：{len(boxes)}")
```
