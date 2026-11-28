# 印制电路板AOI检测系统（04_system）

基于 YOLO11 + PySide6 风格的 PyQt5 桌面端检测系统。纯软件，不涉及检测设备硬件。

---

## 一、目录结构

```
04_system/
├─ src/
│  ├─ main.py              入口：界面 / 自检 / 命令行批量检测 / 端到端自测
│  ├─ config.py            全局配置（路径、默认阈值、类别中英文对照、配色）
│  ├─ core/
│  │  └─ detector.py       推理封装：Detector / Detection / DetectResult / draw()
│  ├─ data/
│  │  └─ db.py             SQLite 三张表：image / detection_run / detection
│  ├─ ui/
│  │  └─ main_window.py    主窗口、图像画布、后台检测线程
│  └─ utils/
│     ├─ imageio.py        中文路径安全的读图/写图、QImage 转换
│     └─ exporter.py       导出 CSV / JSON、生成统计文字
└─ results/
   ├─ records.db           检测记录数据库（自动创建）
   ├─ crash.log            崩溃日志（出错时才有）
   └─ *.png / *_det.jpg    界面截图与带框的检测结果图
```

---

## 二、四种运行方式

```powershell
# 进入项目根目录并激活环境
cd pcb-aoi-detection
.\.venv\Scripts\Activate.ps1
```

### 0. 双击快捷方式启动（推荐）

桌面、项目根、`04_system/` 三处各有一个 `印制电路板AOI检测系统.lnk`，双击即开，不弹命令行窗口。快捷方式内部是 `.venv\Scripts\pythonw.exe 04_system\src\main.py`，工作目录固定为项目根，因此与从哪里双击无关。

重建快捷方式与图标（换机器或挪动目录后跑一次）：

```powershell
python tools\make_app_icon.py      # 生成 04_system/assets/app.ico
python tools\make_shortcut.ps1     # 重建 4 个快捷方式
```

### 1. 正常启动界面

```powershell
python 04_system\src\main.py
```

### 2. 启动自检（不开界面，验证依赖与权重）

```powershell
python 04_system\src\main.py --dry-run
```

会打印 Python / OpenCV / PyTorch / CUDA / Ultralytics / PyQt5 版本和权重路径。
**换电脑、换环境后第一件事就是跑这个。**

### 2.5 清空检测记录库（换模型后必做一次）

```powershell
python 04_system\src\main.py --reset-db
```

`04_system/results/records.db` 里存着每次检测的批次与缺陷明细。
**现在库里是拿 COCO 模型跑出来的测试数据（类别是 cell phone / tv 之类），
真模型训好后一定要先清一次**，否则演示时点「结果统计」会翻出这些不属于本课题的类别。
命令会打印清理前后的条数，可反复执行。

### 3. 命令行批量检测（不开界面，适合服务器 / 自动化）

```powershell
python 04_system\src\main.py --detect <图片或文件夹> --conf 0.25 --imgsz 640 --tiling auto
```

会逐张打印 `文件名 | 处数 | 耗时 | [切片数] | 明细`，并把带框的结果图写到 `04_system/results/`。
加 `--no-save` 只看数字不落盘。

`--tiling` 三个取值：

| 值 | 行为 |
| --- | --- |
| `auto`（默认） | 短边 > 960 px 才切片，小图整幅推理 |
| `on` | 强制切片，适合大图批量处理 |
| `off` | 关闭切片，速度最快，但小缺陷容易漏检 |

### 4. 端到端自测（开真界面跑批量，截图并打印结果）

```powershell
python 04_system\src\main.py --gui-batch assets --out 04_system\results\ui_batch.png
```

输出示例：

```
本批检测结果数：5
  medion_main_printed_circuit_board.jpg        4 处     152 ms
状态栏：批量完成：5 张图片，共 10 处缺陷，累计耗时 3.3 s
数据库累计：图片 5 张 / 批次 5 次 / 缺陷 10 处
表格行数：10
✅ 端到端自测通过
```

---

## 三、界面怎么用

1. **选择图片**：单图检测；或 **文件夹批量检测**：把整个目录丢进去
2. **开始检测**：后台线程推理，进度条显示 `i/N`，界面不卡
3. 右侧表格累计显示所有缺陷：序号 / 缺陷类别（中文）/ 置信度 / 中心坐标
4. 底部三个汇总：检测耗时、缺陷总数、置信度阈值
5. **结果统计**：弹窗显示「图片 N 张 · 检测批次 M 次 · 缺陷 K 处」+ 按类别计数
6. **导出结果**：保存对话框里选 `.csv`（Excel 直接打开不乱码）或 `.json`（带 meta 段）
7. **清空**：只清界面，数据库里的历史记录保留
8. **大图切片**（勾选框，默认开）：见下面第四节

> 检测结果会自动入库，所以关掉再开，**导出**和**结果统计**仍然包含历史数据。

---

## 三·五、切片推理（训练与推理口径一致）

训练时数据是 640×640 的切片。如果推理时把 2282×2248 的整图缩到 640，
缺陷又缩回只有几个像素——**训练阶段的切片收益在推理端全丢了**。

系统因此内建切片推理：

```
短边 > 960px 时触发
  → 按 20% 重叠生成均匀分布的切片起点
  → 逐块检测（切片局部坐标）
  → 加上 (x0, y0) 偏移，坐标还原到原图
  → 按类别分组做贪心 NMS，合并重叠区的重复框
```

两个实现细节：

- **起点均匀分布**：直接用 `range(0, L-tile, stride)` 再补一块贴边，会在边缘产生两块
  几乎重合的切片（1280 宽会出现 `[0, 512, 640]`，后两块只差 128 像素），白算一次。
  改成先估块数再均分，既不漏边也不重复。
- **类别感知 NMS**：只在同类别间抑制，否则一个"杂铜"框会把位置相近的"毛刺"框压掉。

状态栏检测完成后会显示「切片 N 块」，可以确认切片真的生效了。

**代价**：耗时随图像面积线性增长。2282×2248 的图约 25 块，CPU 上约 4–6 秒。
对离线检测可以接受；要上高速产线需配 GPU。

---

## 四、数据库（论文 E-R 图对应这三张表）

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `image` | 被检测过的图片 | `path`(唯一) / `name` / `width` / `height` / `created_at` / `updated_at` |
| `detection_run` | 一次检测动作 | `image_id` / `model_name` / `device` / `imgsz` / `conf_thres` / `elapsed_ms` / `n_detections` / `created_at` |
| `detection` | 一条检测结果 | `run_id` / `cls_id` / `cls_name` / `confidence` / `x1,y1,x2,y2` / `created_at` |

关系：`image 1:N detection_run 1:N detection`，外键 `ON DELETE CASCADE`。

想清空重来：

```powershell
Remove-Item 04_system\results\records.db
```

---

## 五、换模型

系统按 `config.candidates_weights()` 的优先级找权重：

```
03_training/weights/baseline.pt   ← 首选
03_training/weights/best.pt
03_training/weights/yolo11n.pt    ← 目前只有这个（COCO 预训练）
```

**训练出真模型后，把 `best.pt` 复制成 `03_training/weights/baseline.pt` 即可，不用改代码。**

如果类别名变了，同步改 `config.py` 里的 `CLASS_CN`（英文 → 中文显示名）。

---

## 六、已知问题与注意事项

### 1. 必须先导入 torch 再导入 PyQt5

先建 `QApplication` 再 `import torch`，会报

```
[WinError 1114] 动态链接库(DLL)初始化例程失败。
Error loading "...\torch\lib\c10.dll" or one of its dependencies.
```

`main.py` 里的 `_preload_torch()` 已经处理了。**自己写新脚本时同样要先 torch 后 Qt。**

### 2. 项目路径不能带中文

`cv2.imread` 遇到中文路径会静默返回 `None`。建议将项目放在全英文路径下（如 `D:\pcb-aoi-detection`）。
读用户选的图片统一走 `utils/imageio.py`（`np.fromfile` + `cv2.imdecode`），不要直接用 `cv2.imread`。

### 3. 首次推理慢

第一次检测要加载模型（约 2–3 秒），之后每张 100–200 ms（CPU）。
界面启动时就已加载好模型，所以这个等待发生在开窗时，不会卡在点击"开始检测"。

### 4. 现在用的是 COCO 模型

`yolo11n.pt` 只认识"人、车、手机"这些日常物体，所以现在检测电路板会得到 `cell phone` 之类的结果——**这是正常的**。
它的作用只是证明整条链路通了。等 `baseline.pt` 训练出来，结果才有意义。

### 5. 界面自检不要用 offscreen

`QT_QPA_PLATFORM=offscreen` 下 `win.grab()` 截出来的图**所有文字会消失**。
要截图就直接用 Windows 原生 Qt 平台（不要设这个环境变量）。

---

## 七、自测

```powershell
# 数据层 + 导出（20 项）
python tools\selftest_system.py

# 界面版面（生成截图）
python 04_system\src\main.py --self-test --out 04_system\results\ui_selftest.png
```

改完代码先跑这两个，再跑 `--gui-batch`，最后再手动开界面点一遍。
