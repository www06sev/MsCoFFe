"""
DroneVehicleRGBT: VisDrone(红外) RGB-T 双模态目标检测数据集。

- 同一文件名（如 00001.jpg）在 trainimg / trainimgr 中分别为 RGB / IR 配对。
- 标注为 VOC XML，目标多为旋转四边形 polygon（4 顶点）；本类将其转为水平外接矩形 HBB。
- 类别经过规范化（合并拼写错误）共 5 类：bus / car / feright_car / truck / van。
- 输出 6 通道张量（RGB 3 + IR 3），由 DualStreamDEIM 在 forward 中切片为两份输入。
- transforms 通过两次同 RNG 调用对 RGB 与 IR 强制施加完全一致的几何变换，
  确保两个模态逐像素对齐。
"""
import os
import copy
import random
import xml.etree.ElementTree as ET
from typing import List, Tuple, Optional

import numpy as np
import torch
from PIL import Image as PILImage

from ._dataset import DetDataset
from .._misc import convert_to_tv_tensor, Image as TVImage
from ...core import register


__all__ = ['DroneVehicleRGBT']


# 类别规范化：处理原始数据中的拼写错误，最终保留 5 个类别。
RAW_TO_CANON = {
    'bus': 'bus',
    'car': 'car',
    'feright_car': 'feright_car',
    'feright car': 'feright_car',
    'freight car': 'feright_car',
    'freight_car': 'feright_car',
    'truck': 'truck',
    'truvk': 'truck',  # 1 个拼写错误样本
    'van': 'van',
}
CANON_CLASSES = ['bus', 'car', 'feright_car', 'truck', 'van']
CLASS_TO_IDX = {c: i for i, c in enumerate(CANON_CLASSES)}


def _polygon_or_bbox_to_xyxy(obj_node) -> Optional[Tuple[float, float, float, float]]:
    """从 <object> 节点抽取 HBB (x1,y1,x2,y2)，兼容 polygon(4 点) / bndbox 两种格式。"""
    poly = obj_node.find('polygon')
    if poly is not None:
        xs, ys = [], []
        for i in (1, 2, 3, 4):
            xn = poly.find(f'x{i}')
            yn = poly.find(f'y{i}')
            if xn is None or yn is None:
                continue
            xs.append(float(xn.text))
            ys.append(float(yn.text))
        if len(xs) < 2 or len(ys) < 2:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    bnd = obj_node.find('bndbox')
    if bnd is not None:
        try:
            return (
                float(bnd.find('xmin').text),
                float(bnd.find('ymin').text),
                float(bnd.find('xmax').text),
                float(bnd.find('ymax').text),
            )
        except Exception:
            return None
    return None


def _set_all_seeds(seed: int) -> None:
    """在每个 __getitem__ 内重置 torch / random / numpy RNG，使两次 transform 调用产生相同的几何变换。"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))


@register()
class DroneVehicleRGBT(DetDataset):
    """VisDrone(红外) 双模态数据集。

    Args:
        rgb_folder: RGB 图像目录（如 .../train/trainimg）。
        ir_folder:  IR 图像目录（如 .../train/trainimgr）。
        ann_folder: VOC XML 目录（默认用 RGB 一侧的 *label/*vallabel/*testlabel）。
        transforms: 由 YAMLConfig 注入的 Compose 对象，会对 RGB 与 IR 各调用一次（同 RNG）。
        night_only: 仅保留夜间样本（按 RGB 灰度均值判别）。默认 False。
        night_threshold: night 判定阈值（灰度均值 < threshold 视为夜间）。
        image_ids: 可选，显式给定 stem 列表（如 ['00001','00002',...]）以替代目录扫描。
    """
    __inject__ = ['transforms']

    def __init__(self,
                 rgb_folder: str,
                 ir_folder: str,
                 ann_folder: str,
                 transforms=None,
                 night_only: bool = False,
                 night_threshold: int = 120,
                 image_ids: Optional[List[str]] = None):
        super().__init__()
        self.rgb_folder = rgb_folder
        self.ir_folder = ir_folder
        self.ann_folder = ann_folder
        self._transforms = transforms
        self.night_only = night_only
        self.night_threshold = night_threshold

        self.classes = CANON_CLASSES
        self.class_to_idx = CLASS_TO_IDX

        # 收集样本 stem（按 RGB 目录为主，要求 IR + 标注都存在）。
        if image_ids is not None:
            stems = list(image_ids)
        else:
            stems = []
            for fn in sorted(os.listdir(rgb_folder)):
                stem, ext = os.path.splitext(fn)
                if ext.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                    continue
                stems.append(stem)

        valid: List[Tuple[str, str, str, str]] = []
        for stem in stems:
            rgb_path = self._find_image(self.rgb_folder, stem)
            ir_path = self._find_image(self.ir_folder, stem)
            xml_path = os.path.join(self.ann_folder, stem + '.xml')
            if rgb_path is None or ir_path is None or not os.path.isfile(xml_path):
                continue
            valid.append((stem, rgb_path, ir_path, xml_path))

        if night_only:
            valid = self._filter_night(valid, night_threshold)

        self.samples = valid
        if len(self.samples) == 0:
            raise RuntimeError(
                f'DroneVehicleRGBT: no samples found under rgb={rgb_folder}, ir={ir_folder}, ann={ann_folder}'
            )

    @staticmethod
    def _find_image(folder: str, stem: str) -> Optional[str]:
        for ext in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
            p = os.path.join(folder, stem + ext)
            if os.path.isfile(p):
                return p
        return None

    @staticmethod
    def _filter_night(samples, threshold: int):
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv2 = None
        kept = []
        for s in samples:
            _, rgb_path, _, _ = s
            try:
                if cv2 is not None:
                    img = cv2.imread(rgb_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    img = cv2.resize(img, (max(1, w // 5), max(1, h // 5)))
                    mean = float(np.mean(img))
                else:
                    pil = PILImage.open(rgb_path).convert('L')
                    pil = pil.resize((pil.width // 5, pil.height // 5))
                    mean = float(np.mean(np.asarray(pil)))
                if mean < threshold:
                    kept.append(s)
            except Exception:
                continue
        return kept

    def __len__(self) -> int:
        return len(self.samples)

    def _parse_xml(self, xml_path: str, w: int, h: int):
        boxes, labels, areas = [], [], []
        try:
            tree = ET.parse(xml_path)
        except Exception:
            return boxes, labels, areas
        root = tree.getroot()
        for obj in root.findall('object'):
            name_node = obj.find('name')
            if name_node is None or name_node.text is None:
                continue
            raw = name_node.text.strip().lower()
            canon = RAW_TO_CANON.get(raw)
            if canon is None:
                continue
            xyxy = _polygon_or_bbox_to_xyxy(obj)
            if xyxy is None:
                continue
            x1, y1, x2, y2 = xyxy
            x1 = max(0.0, min(float(x1), w))
            y1 = max(0.0, min(float(y1), h))
            x2 = max(0.0, min(float(x2), w))
            y2 = max(0.0, min(float(y2), h))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(self.class_to_idx[canon])
            areas.append((x2 - x1) * (y2 - y1))
        return boxes, labels, areas

    def _load_pair(self, idx: int):
        """加载 (rgb_pil, ir_pil, target)：仅供内部 __getitem__ 使用。"""
        stem, rgb_path, ir_path, xml_path = self.samples[idx]
        rgb = PILImage.open(rgb_path).convert('RGB')
        ir = PILImage.open(ir_path).convert('RGB')
        # IR / RGB 必须严格对齐：取 RGB 尺寸为基准，若 IR 尺寸不同则强制 resize 到 RGB 尺寸。
        if ir.size != rgb.size:
            ir = ir.resize(rgb.size, PILImage.BILINEAR)
        w, h = rgb.size

        boxes, labels, areas = self._parse_xml(xml_path, w, h)

        target = {
            'image_id': torch.tensor([idx]),
            'idx': torch.tensor([idx]),
            'orig_size': torch.as_tensor([int(w), int(h)]),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'area': torch.as_tensor(areas, dtype=torch.float32),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64),
        }
        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target['boxes'] = convert_to_tv_tensor(boxes_tensor, key='boxes', spatial_size=(h, w))

        return rgb, ir, target

    def load_item(self, idx: int):
        """返回 (rgb_pil, target)，兼容 coco_utils.convert_to_coco_api 的 (img, targets) 协议。

        该函数仅被评估器提取 GT 使用，只需 image.size + target 即可。"""
        rgb, _ir, target = self._load_pair(idx)
        return rgb, target

    def __getitem__(self, idx: int):
        rgb, ir, target = self._load_pair(idx)

        if self._transforms is None:
            # 无 transform 路径（仅作 sanity 检查使用）。
            from torchvision.transforms.v2 import functional as VF
            rgb_t = VF.pil_to_tensor(rgb).float() / 255.0
            ir_t = VF.pil_to_tensor(ir).float() / 255.0
            img6 = torch.cat([rgb_t, ir_t], dim=0)
            return TVImage(img6), target

        seed = random.randint(0, 2**31 - 1)

        # Pass 1: RGB（target 会被几何变换更新）
        _set_all_seeds(seed)
        rgb_out, target_rgb, _ = self._transforms(rgb, copy.deepcopy(target), self)

        # Pass 2: IR（同 seed → 同几何变换；target 拷贝以避免再次修改）
        _set_all_seeds(seed)
        ir_out, _, _ = self._transforms(ir, copy.deepcopy(target), self)

        # 确保两次输出 spatial size 一致。
        if rgb_out.shape[-2:] != ir_out.shape[-2:]:
            raise RuntimeError(
                f'RGB-T transform shape mismatch: rgb={tuple(rgb_out.shape)} vs ir={tuple(ir_out.shape)}'
            )
        img6 = torch.cat([rgb_out, ir_out], dim=0)
        return TVImage(img6), target_rgb

    def extra_repr(self) -> str:
        return (
            f' rgb_folder: {self.rgb_folder}\n'
            f' ir_folder:  {self.ir_folder}\n'
            f' ann_folder: {self.ann_folder}\n'
            f' samples:    {len(self.samples)}\n'
            f' classes:    {self.classes}\n'
            f' night_only: {self.night_only} (threshold={self.night_threshold})\n'
        )

    @property
    def categories(self):
        # 兼容评估器（如 CocoEvaluator 依赖）。返回 [{id, name}, ...]
        return [{'id': i, 'name': name} for i, name in enumerate(self.classes)]
