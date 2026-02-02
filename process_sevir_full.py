"""
SEVIR VIL 数据集完整处理流程, 整合了从原始数据到最终数据集的所有步骤：
1. 分析 CATALOG.csv, 按 S/R 类型分类生成缺失 ID 列表
2. 从 H5 文件中删除缺失序列
3. 数据处理（降采样、格式转换）
4. 合并为训练集和测试集
"""
import os
import h5py
import shutil
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass, field

# ============================================================================
# 配置类 - 用户可修改的参数
# ============================================================================

@dataclass
class ProcessConfig:
    """数据处理配置参数"""

    # 路径配置
    base_dir: str = None  # vil 目录路径，默认为 script/../vil
    catalog_path: str = None  # CATALOG.csv 路径，默认为 base_dir/../CATALOG.csv
    output_dir: str = None  # 输出目录，默认为 base_dir

    # 下采样参数
    temporal_downsample_factor: int = 2  # 时间降采样倍数（2 = 每2帧取1帧，5min->10min）
    spatial_pool_size: int = 3  # 空间池化大小（3 = 384->128）

    # 数据清洗参数
    remove_missing: bool = True  # 是否删除缺失序列
    backup_files: bool = True  # 是否备份原始 H5 文件
    missing_threshold: float = 0.0  # 缺失值百分比阈值（>此值将被删除）

    # 输出参数
    output_train_name: str = 'SEVIR_VIL_SR_train.h5'
    output_test_name: str = 'SEVIR_VIL_SR_test.h5'

    # 训练/测试集划分
    train_years: List[str] = field(default_factory=lambda: ['2017', '2018', '2019_first_half'])
    test_years: List[str] = field(default_factory=lambda: ['2019_second_half'])

    def __post_init__(self):
        """初始化路径"""
        if self.base_dir is None:
            script_dir = Path(__file__).parent
            self.base_dir = str(script_dir.parent / 'vil')

        if self.catalog_path is None:
            self.catalog_path = str(Path(self.base_dir).parent / 'CATALOG.csv')

        if self.output_dir is None:
            self.output_dir = self.base_dir


# ============================================================================
# 第一步：分析 CATALOG.csv，生成缺失 ID 列表（按 S/R 类型分类）
# ============================================================================

def analyze_catalog_generate_missing_ids(config: ProcessConfig) -> Dict[str, Set[str]]:
    """
    分析 CATALOG.csv, 生成缺失 ID 列表

    Returns:
        Dict with keys 'RANDOMEVENTS' and 'STORMEVENTS', each containing a set of missing IDs
    """
    print("=" * 70)
    print("步骤 1: 分析 CATALOG.csv, 生成缺失 ID 列表")
    print("=" * 70)

    catalog_path = Path(config.catalog_path)
    print(f"读取文件: {catalog_path}")

    if not catalog_path.exists():
        raise FileNotFoundError(f"CATALOG.csv 不存在: {catalog_path}")

    # 读取 CSV
    df = pd.read_csv(catalog_path, usecols=['id', 'img_type', 'pct_missing'])
    print(f"原始数据总行数: {len(df)}")

    # 筛选 VIL 类型
    vil_df = df[df['img_type'] == 'vil'].copy()
    print(f"VIL 类型数据行数: {len(vil_df)}")

    # 添加事件类型列（根据 ID 判断）
    vil_df['event_type'] = vil_df['id'].apply(
        lambda x: 'RANDOMEVENTS' if 'R-' in str(x) else ('STORMEVENTS' if 'S-' in str(x) else 'UNKNOWN')
    )

    # 筛选缺失值
    missing_df = vil_df[vil_df['pct_missing'] > config.missing_threshold]

    print(f"\n缺失值统计:")
    print(f"  总缺失序列数: {len(missing_df)}")

    # 按类型分类
    missing_ids = {'RANDOMEVENTS': set(), 'STORMEVENTS': set(), 'UNKNOWN': set()}

    for _, row in missing_df.iterrows():
        event_type = row['event_type']
        missing_ids[event_type].add(row['id'])

    print(f"  RANDOMEVENTS 缺失: {len(missing_ids['RANDOMEVENTS'])}")
    print(f"  STORMEVENTS 缺失: {len(missing_ids['STORMEVENTS'])}")

    # 保存到文件
    base_dir = Path(config.base_dir)
    for event_type, ids in missing_ids.items():
        if ids:
            output_path = base_dir / f'vil_missing_ids_{event_type[0]}.txt'
            with open(output_path, 'w') as f:
                f.write(f"total count: {len(ids)}\n")
                f.write(f"missing ratio: {len(ids)/len(vil_df)*100:.2f}%\n\n")
                f.write("ID list:\n")
                for id_val in sorted(ids):
                    f.write(f"{id_val}\n")
            print(f"  已保存: {output_path}")

    print(f"\n步骤 1 完成!\n")
    return missing_ids


# ============================================================================
# 第二步：删除缺失序列
# ============================================================================

def remove_missing_sequences(config: ProcessConfig, missing_ids: Dict[str, Set[str]]):
    """
    从 H5 文件中删除缺失序列
    """
    if not config.remove_missing:
        print("跳过步骤 2: 数据清洗已禁用\n")
        return

    print("=" * 70)
    print("步骤 2: 从 H5 文件中删除缺失序列")
    print("=" * 70)

    base_dir = Path(config.base_dir)
    h5_files = list(base_dir.rglob('*.h5'))
    h5_files = [f for f in h5_files if not f.name.endswith('.bak')]  # 排除备份文件

    print(f"找到 {len(h5_files)} 个 H5 文件")

    # 将 ID 转换为 bytes 类型
    missing_ids_bytes = {}
    for event_type, ids in missing_ids.items():
        missing_ids_bytes[event_type] = {id.encode('utf-8') for id in ids}

    # 统计
    total_original = 0
    total_kept = 0
    total_removed = 0

    for h5_path in h5_files:
        filename = h5_path.name

        # 确定文件类型
        if 'RANDOMEVENTS' in filename:
            event_type = 'RANDOMEVENTS'
        elif 'STORMEVENTS' in filename:
            event_type = 'STORMEVENTS'
        else:
            print(f"  跳过未知类型: {filename}")
            continue

        ids_to_remove = missing_ids_bytes.get(event_type, set())

        # 处理文件
        print(f"\n处理: {filename}")

        with h5py.File(h5_path, 'r') as f:
            original_ids = f['id'][:]
            original_data = f['vil'][:]

        original_count = len(original_ids)

        # 找出需要保留的索引
        keep_mask = np.array([id_val not in ids_to_remove for id_val in original_ids])
        keep_count = np.sum(keep_mask)
        remove_count = original_count - keep_count

        print(f"  原始: {original_count}, 保留: {keep_count}, 删除: {remove_count}")

        if remove_count == 0:
            total_original += original_count
            total_kept += keep_count
            continue

        # 提取保留的数据
        kept_ids = original_ids[keep_mask]
        kept_data = original_data[keep_mask]

        # 备份
        if config.backup_files:
            backup_path = h5_path.with_suffix('.h5.bak')
            if not backup_path.exists():
                shutil.copy2(h5_path, backup_path)
                print(f"  已备份: {backup_path}")

        # 写入新数据
        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('id', data=kept_ids)
            f.create_dataset('vil', data=kept_data)

        total_original += original_count
        total_kept += keep_count
        total_removed += remove_count

    print(f"\n步骤 2 完成!")
    print(f"  总原始: {total_original}, 保留: {total_kept}, 删除: {total_removed}")
    print(f"  删除比例: {total_removed/total_original*100:.2f}%\n")


# ============================================================================
# 第三步：数据处理（降采样、格式转换）
# ============================================================================

def max_pool_2d(data: np.ndarray, pool_size: int) -> np.ndarray:
    """空间降采样 - 最大池化"""
    N, H, W, T = data.shape
    new_H = H // pool_size
    new_W = W // pool_size

    reshaped = data.reshape(N, new_H, pool_size, new_W, pool_size, T)
    pooled = reshaped.max(axis=4).max(axis=2)

    return pooled


def temporal_downsample(data: np.ndarray, factor: int) -> np.ndarray:
    """时间降采样"""
    return data[:, :, :, ::factor]


def transpose_dimensions(data: np.ndarray) -> np.ndarray:
    """维度重排 [N, H, W, T] -> [N, T, H, W]"""
    return np.transpose(data, (0, 3, 1, 2))


def process_single_file(filepath: str, config: ProcessConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    处理单个 H5 文件

    Returns:
        (processed_data, event_ids)
    """
    print(f"  处理: {Path(filepath).name}")

    with h5py.File(filepath, 'r') as f:
        vil_data = f['vil'][:]
        event_ids = f['id'][:]

    print(f"    原始形状: {vil_data.shape}")

    # 时间降采样
    vil_data = temporal_downsample(vil_data, config.temporal_downsample_factor)
    print(f"    时间降采样后: {vil_data.shape}")

    # 空间降采样
    vil_data = max_pool_2d(vil_data, config.spatial_pool_size)
    print(f"    空间降采样后: {vil_data.shape}")

    # 维度重排
    vil_data = transpose_dimensions(vil_data)

    # 添加通道维度
    vil_data = np.expand_dims(vil_data, axis=2)
    print(f"    最终形状: {vil_data.shape}")

    return vil_data, event_ids


def get_file_list(base_dir: Path, config: ProcessConfig) -> Tuple[List[str], List[str]]:
    """
    获取训练集和测试集文件列表

    Returns:
        (train_files, test_files)
    """
    print("\n扫描数据文件...")

    all_files = {}

    for year_dir in base_dir.glob('20**'):
        if not year_dir.is_dir():
            continue

        year = year_dir.name
        for h5_file in year_dir.glob('*.h5'):
            if h5_file.name.endswith('.bak'):
                continue

            # 根据文件名和年份分类
            fname = h5_file.name
            is_storm = 'STORMEVENTS' in fname
            is_random = 'RANDOMEVENTS' in fname

            if not (is_storm or is_random):
                continue

            # 判断是训练集还是测试集
            if year == '2019':
                if '0701' in fname or '0901' in fname or '1231' in fname:
                    split = 'test'
                else:
                    split = 'train'
            else:
                split = 'train'

            if split not in all_files:
                all_files[split] = []
            all_files[split].append(str(h5_file))

    train_files = sorted(all_files.get('train', []))
    test_files = sorted(all_files.get('test', []))

    print(f"\n训练集文件 ({len(train_files)}):")
    for f in train_files:
        print(f"  - {Path(f).name}")

    print(f"\n测试集文件 ({len(test_files)}):")
    for f in test_files:
        print(f"  - {Path(f).name}")

    return train_files, test_files


def process_and_merge_files(file_list: List[str], output_path: str, config: ProcessConfig):
    """处理并合并多个文件"""
    print(f"\n{'=' * 70}")
    print(f"处理 {'训练' if 'train' in output_path else '测试'}集 ({len(file_list)} 个文件)")
    print(f"{'=' * 70}")

    all_data = []
    all_ids = []

    for filepath in file_list:
        if not os.path.exists(filepath):
            print(f"  警告: 文件不存在 - {filepath}")
            continue

        data, ids = process_single_file(filepath, config)
        all_data.append(data)
        all_ids.append(ids)

    # 合并
    merged_data = np.concatenate(all_data, axis=0)
    merged_ids = np.concatenate(all_ids, axis=0)

    print(f"\n合并后形状: {merged_data.shape}")
    print(f"总事件数: {len(merged_ids)}")

    # 保存
    print(f"保存到: {output_path}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('vil', data=merged_data)
        f.create_dataset('id', data=merged_ids)

    print(f"已保存: {output_path}\n")


# ============================================================================
# 主流程
# ============================================================================

def main(config: ProcessConfig = None):
    """
    主处理流程

    Args:
        config: 处理配置，如果为 None 则使用默认配置
    """
    if config is None:
        config = ProcessConfig()

    print("\n" + "=" * 70)
    print("SEVIR VIL 数据集完整处理流程")
    print("=" * 70)
    print(f"\n配置参数:")
    print(f"  基础目录: {config.base_dir}")
    print(f"  CATALOG路径: {config.catalog_path}")
    print(f"  输出目录: {config.output_dir}")
    print(f"  时间降采样倍数: {config.temporal_downsample_factor}")
    print(f"  空间池化大小: {config.spatial_pool_size}")
    print(f"  删除缺失序列: {config.remove_missing}")
    print(f"  备份原始文件: {config.backup_files}")
    print()

    # 步骤 1: 分析缺失值
    missing_ids = analyze_catalog_generate_missing_ids(config)

    # 步骤 2: 删除缺失序列
    remove_missing_sequences(config, missing_ids)

    # 步骤 3: 数据处理
    print("=" * 70)
    print("步骤 3: 数据处理（降采样、格式转换）")
    print("=" * 70)

    base_dir = Path(config.base_dir)
    output_dir = Path(config.output_dir)

    train_files, test_files = get_file_list(base_dir, config)

    # 处理训练集
    if train_files:
        train_output = output_dir / config.output_train_name
        process_and_merge_files(train_files, str(train_output), config)

    # 处理测试集
    if test_files:
        test_output = output_dir / config.output_test_name
        process_and_merge_files(test_files, str(test_output), config)

    print("=" * 70)
    print("处理完成!")
    print("=" * 70)
    print(f"\n输出文件:")
    if train_files:
        print(f"  训练集: {output_dir / config.output_train_name}")
    if test_files:
        print(f"  测试集: {output_dir / config.output_test_name}")
    print()


# ============================================================================
# 命令行接口
# ============================================================================

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='SEVIR VIL 数据集完整处理流程',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 路径参数
    parser.add_argument('--base-dir', type=str, default="vil",
                        help='VIL 数据目录路径')
    parser.add_argument('--catalog-path', type=str, default="CATALOG.csv",
                        help='CATALOG.csv 文件路径')
    parser.add_argument('--output-dir', type=str, default="./",
                        help='输出目录路径')

    # 下采样参数
    parser.add_argument('--temporal-factor', type=int, default=2,
                        help='时间降采样倍数（2 = 每2帧取1帧）')
    parser.add_argument('--spatial-pool', type=int, default=3,
                        help='空间池化大小（3 = 384->128）')

    # 处理选项
    parser.add_argument('--no-remove-missing', action='store_true',
                        help='不删除缺失序列')
    parser.add_argument('--no-backup', action='store_true',
                        help='不备份原始 H5 文件')
    parser.add_argument('--missing-threshold', type=float, default=0.0,
                        help='缺失值百分比阈值（>此值将被删除）')

    # 输出文件名
    parser.add_argument('--train-name', type=str, default='SEVIR_VIL_SR_train.h5',
                        help='训练集输出文件名')
    parser.add_argument('--test-name', type=str, default='SEVIR_VIL_SR_test.h5',
                        help='测试集输出文件名')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # 创建配置
    config = ProcessConfig(
        base_dir=args.base_dir,
        catalog_path=args.catalog_path,
        output_dir=args.output_dir,
        temporal_downsample_factor=args.temporal_factor,
        spatial_pool_size=args.spatial_pool,
        remove_missing=not args.no_remove_missing,
        backup_files=not args.no_backup,
        missing_threshold=args.missing_threshold,
        output_train_name=args.train_name,
        output_test_name=args.test_name
    )

    # 执行主流程
    main(config)
