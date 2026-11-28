# PCB-AOI-YOLO11: 印制电路板表面缺陷智能检测系统

基于 **Ultralytics YOLO11** 与 **PyQt5 + SQLite** 构建的端到端印制电路板（PCB）AOI 缺陷检测桌面软件与训练工程流水线，支持高分辨率整板滑窗切片推理、本地历史记录追溯及无独显（CPU）环境轻量化运行。

## 核心特性

- **防数据泄露的场景切分流水线**（`tools/voc2yolo.py`、`tools/run_data_pipeline.py`）：针对 PKU-Market-PCB 数据集（10,668 张图像 / 21,664 个标注框）中的旋转增强副本，按文件名前缀映射至 691 个原始场景整组切分（训练集 9,036 / 验证集 1,632），消除随机划分导致的验证集泄露。
- **高分辨率小目标切片推理**（`04_system/src/core/detector.py`）：针对 55.5% 缺陷框边长占比小于 5% 的特性，实现 `640` 滑窗（20% 重叠）+ 均匀起点分布算法 + 坐标映射与按类 NMS 合并，避免大图直接缩放导致微小缺陷丢失。
- **三层解耦桌面端系统**（`04_system/src/`）：界面层（PyQt5）/ 业务层 / 数据层（SQLite 三表持久化）分离，支持单图检测、文件夹批量检测、结果统计与 CSV/JSON 导出；内置 Windows `c10.dll` 导入顺序保护、中文路径字节流读图封装（`imageio.py`）与 GPU/CPU 自动回退。
- **完整实验与自动化自测工具**（`03_training/`、`tools/`）：涵盖 Kaggle 云端训练脚本、四组单变量消融配置（YOLO11n/s、640/1024、Mosaic 开关）、性能基准测速（`bench_infer.py`）与数据层 20 项自动化自测（`selftest_system.py`）。

## 目录结构

```text
pcb-aoi-detection/
├── 03_training/            # 训练脚本、消融配置（configs/*.yaml）与基础权重
├── 04_system/              # PyQt5 桌面端源码（src/）、图标（assets/）与使用说明
├── assets/                 # PCB 示例测试图像
├── tools/                  # 数据转换/体检/切块、推理测速与自动化自测脚本
├── requirements.txt        # 核心运行依赖
└── README.md
```

## 快速开始

```bash
# 1. 创建并激活 Python 3.11 虚拟环境后安装依赖
pip install -r requirements.txt

# 2. 环境与权重自检
python 04_system/src/main.py --dry-run

# 3. 启动桌面检测系统（默认加载 03_training/weights/baseline.pt）
python 04_system/src/main.py

# 4. 命令行批量检测示例
python 04_system/src/main.py --detect assets --conf 0.25 --imgsz 640 --tiling auto

# 5. 运行数据层自动化自测与切片单元测试
python tools/selftest_system.py
python tools/selftest_tile.py
```

## 基准性能（基于 `baseline.pt`）

- **验证集精度**（PKU-Market-PCB 场景划分）：四组对照实验 mAP50 为 `0.9690 ~ 0.9742`（选定高性价比方案：`YOLO11n + 640 + Mosaic`）。
- **无独显 CPU 推理基准**（三次复测中位数）：`600×600` 单图 `63 ms`；`2282×2248` 高清大板 25 块切片推理 `2,087 ms`；软件运行峰值内存约 `1.3 GB`。
