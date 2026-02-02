# SEVIR

SEVIR（Storm Event ImageR）数据集下载与处理工具集。

## 项目简介

本项目提供了从AWS S3下载SEVIR VIL数据集并进行预处理的完整流程。

### 数据说明

- **STORMEVENTS**: 风暴事件数据
- **RANDOMEVENTS**: 随机事件数据
- **SR后缀**: 表示数据包含风暴事件数据(S)和随机事件数据(R)
- **原始分辨率**: 384×384像素，5分钟间隔
- **处理后分辨率**: 128×128像素，10分钟间隔（可通过参数调整）

## 环境要求

- Python 3.9+ (3.12)
- AWS CLI（用于下载数据）
- 依赖库：
  - h5py
  - numpy
  - pandas

## 安装步骤

### 1. 安装AWS CLI

在运行下载脚本前，请确保已安装AWS CLI：

```bash
# Windows
下载并安装: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html

# Linux/macOS
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install
```

### 2. 安装Python依赖

```bash
pip install h5py numpy pandas
```

## 使用方法

### 1. 下载数据

运行下载脚本获取SEVIR VIL数据集：

```bash
bash download_sevir_vil.sh
```

下载完成后，数据目录结构如下：
```
.
├── CATALOG.csv              # 数据目录和元数据
└── vil/                     # VIL数据文件
    ├── 2017/
    ├── 2018/
    └── 2019/
```

**提示**: 如果数据量过大，可以按年份分批下载（脚本中包含注释说明）。

### 2. 数据处理

运行Python脚本进行数据预处理：

```bash
python process_sevir_full.py
```

#### 处理流程

脚本执行以下三个主要步骤：

1. **分析CATALOG.csv**
   - 分析数据缺失情况
   - 按事件类型（STORMEVENTS/RANDOMEVENTS）生成缺失ID列表

2. **数据清洗**
   - 从H5文件中删除缺失序列
   - 可选备份原始文件

3. **时空降采样**
   - 时间降采样：每N帧取1帧（默认2帧，即10分钟间隔）
   - 空间降采样：最大池化（默认3×3，384×384→128×128）
   - 维度重排：[N, H, W, T] → [N, T, H, W]
   - 添加通道维度: [N, T, C, H, W]

#### 可用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--base-dir` | VIL数据目录路径 | `vil` |
| `--catalog-path` | CATALOG.csv文件路径 | `CATALOG.csv` |
| `--output-dir` | 输出目录路径 | `./` |
| `--temporal-factor` | 时间降采样倍数 | 2 |
| `--spatial-pool` | 空间池化大小 | 3 |
| `--missing-threshold` | 缺失值阈值 | 0.0 |
| `--no-remove-missing` | 不删除缺失序列 | - |
| `--no-backup` | 不备份原始文件 | - |
| `--train-name` | 训练集输出文件名 | `SEVIR_VIL_SR_train.h5` |
| `--test-name` | 测试集输出文件名 | `SEVIR_VIL_SR_test.h5` |

## 输出文件

处理完成后，生成以下文件：

- **SEVIR_VIL_SR_train.h5**: 训练集（2017年、2018年、2019上半年）
- **SEVIR_VIL_SR_test.h5**: 测试集（2019下半年）

## 目录结构

```
SEVIR/
├── CATALOG.csv                  # 数据目录（下载后）
├── download_sevir_vil.sh        # 数据下载脚本
├── process_sevir_full.py        # 数据处理脚本
├── SEVIR_VIL_SR_train.h5        # 输出：训练集
├── SEVIR_VIL_SR_test.h5         # 输出：测试集
└── vil/                         # VIL数据目录（下载后）
    ├── 2017/
    ├── 2018/
    └── 2019/
```