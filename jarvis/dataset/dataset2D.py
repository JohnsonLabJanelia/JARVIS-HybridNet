"""
JARVIS-MoCap (https://jarvis-mocap.github.io/jarvis-docs)
Copyright (c) 2022 Timo Hueser.
https://github.com/JARVIS-MoCap/JARVIS-HybridNet
Licensed under GNU Lesser General Public License v2.1
"""

import os, sys, inspect
import numpy as np

if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64, np.longdouble],
        "complex": [np.complex64, np.complex128, np.clongdouble],
        "others": [np.bool_, np.object_, np.str_, np.bytes_],
    }
import cv2
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import imgaug.augmenters as iaa
from imgaug.augmentables import (
    Keypoint,
    KeypointsOnImage,
    BoundingBox,
    BoundingBoxesOnImage,
)

current_dir = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, parent_dir)

from jarvis.dataset.datasetBase import BaseDataset


class Dataset2D(BaseDataset):
    """
    Dataset Class to load 2D datasets in the HybridNet dataset format,
    inherits from BaseDataset class. See HERE for more details.

    :param cfg: handle of the global configuration
    :param set: specifies wether to load training ('train') or validation
                ('val') split. Augmentation will only be applied to
                training split.
    :type set: string
    :param mode: specifies wether center of mass ('center') or keypoint
                 annotations ('keypoints') will be loaded.
    :type mode: string
    """

    def __init__(self, cfg, set="train", mode="CenterDetect", **kwargs):
        dataset_name = cfg.DATASET.DATASET_2D
        super().__init__(cfg, dataset_name, set, **kwargs)
        self.mode = mode
        assert (
            cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE % 64 == 0
        ), "Bounding Box size has to be divisible by 64!"

        img = self._load_image(0)
        width, height = img.shape[1], img.shape[0]
        cfg.DATASET.IMAGE_SIZE = [width, height]

        if self.mode == "CenterDetect":
            cfg.CENTERDETECT.NUM_JOINTS = 1
            img = self._load_image(0)
            self.width, self.height = img.shape[1], img.shape[0]

            self.heatmap_generators = []
            output_sizes = [
                [
                    int(self.cfg.CENTERDETECT.IMAGE_SIZE / 4),
                    int(self.cfg.CENTERDETECT.IMAGE_SIZE / 4),
                ],
                [
                    int(self.cfg.CENTERDETECT.IMAGE_SIZE / 2),
                    int(self.cfg.CENTERDETECT.IMAGE_SIZE / 2),
                ],
            ]
            for output_size in output_sizes:
                self.heatmap_generators.append(
                    HeatmapGenerator(
                        [
                            self.cfg.CENTERDETECT.IMAGE_SIZE,
                            self.cfg.CENTERDETECT.IMAGE_SIZE,
                        ],
                        output_size,
                        cfg.CENTERDETECT.NUM_JOINTS,
                        sigma=-2,
                    )
                )

        elif self.mode == "KeypointDetect":
            self.heatmap_generators = []
            output_sizes = [
                int(cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE / 4),
                int(cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE / 2),
            ]
            for output_size in output_sizes:
                self.heatmap_generators.append(
                    HeatmapGenerator(
                        [
                            cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE,
                            cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE,
                        ],
                        [output_size, output_size],
                        self.num_keypoints[0],
                    )
                )

        self._build_augpipe()
        self.transform = transforms.Compose(
            [Normalizer(mean=cfg.DATASET.MEAN, std=cfg.DATASET.STD)]
        )
        self.cache = self._open_cache()

    def _open_cache(self):
        """The decode-once cache of this split's regions (region_cache.py):
        the small copy of each picture for CenterDetect, the crop around each
        annotation for KeypointDetect. None where no cache directory is
        named."""
        from jarvis.dataset.region_cache import cache_dir_of, open_or_build

        if not cache_dir_of(self.cfg):
            return None
        key = {
            "dataset": os.path.abspath(self.root_dir),
            "set": self.set_name,
            "annotations": self._annotations_fingerprint(),
            "images": len(self.image_ids),
            "cameras": self.cameras_to_use,
        }
        paths = [self._image_path(i) for i in range(len(self.image_ids))]
        if self.mode == "CenterDetect":
            size = int(self.cfg.CENTERDETECT.IMAGE_SIZE)
            key.update(kind="center", size=size)
            specs = [("resize", size)] * len(paths)
            shape = (size, size)
        else:
            size = int(self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE)
            hw = int(size / 2)
            key.update(kind="keypoint", size=size)
            specs = []
            for idx in range(len(self.image_ids)):
                bboxs, _ = self._load_annotations(idx)
                cy = int((bboxs[0][1] + int(bboxs[0][3])) / 2)
                cx = int((bboxs[0][0] + int(bboxs[0][2])) / 2)
                specs.append(("crop", cx, cy, hw, 0))
            shape = (size, size)
        return open_or_build(self.cfg, key, paths, specs, shape)

    def _build_augpipe(self):
        augmentors = []
        if self.mode == "CenterDetect":
            img = self._load_image(0)
            width, height = img.shape[1], img.shape[0]
            scale = 1.0 / self.cfg.CENTERDETECT.IMAGE_SIZE
            self.scale_width = float(width) / self.cfg.CENTERDETECT.IMAGE_SIZE
            self.scale_height = (
                float(height) / self.cfg.CENTERDETECT.IMAGE_SIZE
            )

            augmentors.append(
                iaa.Resize(
                    self.cfg.CENTERDETECT.IMAGE_SIZE, interpolation="linear"
                )
            )

        if not (self.mode == "CenterDetect" and self.set_name == "val"):
            cfg = self.cfg.AUGMENTATION
            if cfg.COLOR_MANIPULATION.ENABLED:
                cman = cfg.COLOR_MANIPULATION
                augmentors.append(
                    iaa.Sometimes(
                        cman.GAUSSIAN_BLUR.PROBABILITY,
                        iaa.GaussianBlur(sigma=cman.GAUSSIAN_BLUR.SIGMA),
                    )
                )
                augmentors.append(
                    iaa.AdditiveGaussianNoise(
                        loc=0,
                        scale=cman.GAUSSIAN_NOISE.SCALE,
                        per_channel=cman.GAUSSIAN_NOISE.PER_CHANNEL_PROBABILITY,
                    )
                )
                augmentors.append(
                    iaa.Sometimes(
                        cman.LINEAR_CONTRAST.PROBABILITY,
                        iaa.LinearContrast(cman.LINEAR_CONTRAST.SCALE),
                    )
                )
                augmentors.append(
                    iaa.Sometimes(
                        cman.MULTIPLY.PROBABILITY,
                        iaa.Multiply(cman.MULTIPLY.SCALE),
                    )
                )
                augmentors.append(
                    iaa.Sometimes(
                        cman.PER_CHANNEL_MULTIPLY.PROBABILITY,
                        iaa.Multiply(
                            cman.PER_CHANNEL_MULTIPLY.SCALE,
                            per_channel=cman.PER_CHANNEL_MULTIPLY.PER_CHANNEL_PROBABILITY,
                        ),
                    )
                )
            if self.mode == "KeypointDetect":
                augmentors.append(iaa.Fliplr(cfg.MIRROR.PROBABILITY))
            augmentors.append(
                iaa.Sometimes(
                    cfg.AFFINE_TRANSFORM.PROBABILITY,
                    iaa.Affine(
                        rotate=cfg.AFFINE_TRANSFORM.ROTATION_RANGE,
                        scale=cfg.AFFINE_TRANSFORM.SCALE_RANGE,
                    ),
                )
            )

        self.augpipe = iaa.Sequential(augmentors, random_order=False)
        # the same without its first step, for a picture the cache has
        # already made small (CenterDetect)
        self.augpipe_small = (
            iaa.Sequential(augmentors[1:], random_order=False)
            if self.mode == "CenterDetect"
            else None
        )

    def __getitem__(self, idx):
        if self.mode == "CenterDetect":
            return self._get_item_center(idx)
        else:
            return self._get_item_keypoints(idx)

    def _get_item_center(self, idx):
        img = None if self.cache is not None else self._load_image(idx)
        bboxs, keypoints = self._load_annotations(idx)

        # center_x = np.mean(np.array(keypoints[:,::3]))
        # center_y = np.mean(np.array(keypoints[:,1::3]))
        animal_size = np.max(
            [bboxs[0][3] - bboxs[0][1], bboxs[0][2] - bboxs[0][0]]
        )
        center_y = (bboxs[0][1] + bboxs[0][3]) / 2
        center_x = (bboxs[0][0] + bboxs[0][2]) / 2

        if bboxs[0][4] != -1:
            center = np.array([[center_x, center_y, 1]])
        else:
            center = np.array([[0.0, 0.0, 1.0]])
        keypoints = center
        if self.cache is not None:
            # the picture comes small from the cache: the centre is put where
            # the resize would have put it, and the rest of the pipeline runs
            size = self.cfg.CENTERDETECT.IMAGE_SIZE
            keypoints_iaa = KeypointsOnImage(
                [
                    Keypoint(
                        x=center[0][0] / self.width * size,
                        y=center[0][1] / self.height * size,
                    )
                ],
                shape=(size, size, 3),
            )
            img, keypoints_aug = self.augpipe_small(
                image=self.cache.image(idx), keypoints=keypoints_iaa
            )
        else:
            keypoints_iaa = KeypointsOnImage(
                [Keypoint(x=center[0][0], y=center[0][1])],
                shape=(self.height, self.width, 3),
            )
            img, keypoints_aug = self.augpipe(
                image=img, keypoints=keypoints_iaa
            )
        if bboxs[0][4] != -1:
            center[0][0] = keypoints_aug[0].x
            center[0][1] = keypoints_aug[0].y
        # a picture without the animal keeps its (0, 0) placeholder, which the
        # trainer's accuracy number leaves out. Moved by the affine
        # augmentation, it was counted as if it were a labelled centre.

        joints = np.zeros((1, 1, 3))
        joints[0, :1, :3] = center.reshape([-1, 3])
        joints_list = [[], []]
        if bboxs[0][4] != -1:
            joints_list = [joints.copy() for _ in range(2)]
        target_list = list()
        for scale_id in range(2):
            target_t = self.heatmap_generators[scale_id](
                joints_list[scale_id], animal_size
            )
            target_list.append(target_t.astype(np.float32))
        sample = [img, target_list, keypoints]
        return self.transform(sample)

    def _get_item_keypoints(self, idx):
        bboxs, keypoints = self._load_annotations(idx)
        animal_size = np.max(
            [bboxs[0][3] - bboxs[0][1], bboxs[0][2] - bboxs[0][0]]
        )
        bbox_hw = int(self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE / 2)
        if self.cache is not None:
            # the crop as the cache holds it, and where it lies in the picture
            img = self.cache.image(idx)
            x0, y0 = (int(v) for v in self.cache.where(idx)[:2])
        else:
            # cut from the picture's 8-bit pixels, then made floats: the same
            # numbers as cutting the floats, without the whole picture as floats
            full = self._load_image_u8(idx)
            center_y = min(
                max(bbox_hw, int((bboxs[0][1] + int(bboxs[0][3])) / 2)),
                full.shape[0] - bbox_hw,
            )
            center_x = min(
                max(bbox_hw, int((bboxs[0][0] + int(bboxs[0][2])) / 2)),
                full.shape[1] - bbox_hw,
            )
            x0, y0 = center_x - bbox_hw, center_y - bbox_hw
            img = (
                full[y0 : y0 + 2 * bbox_hw, x0 : x0 + 2 * bbox_hw, :].astype(
                    np.float32
                )
                / 255.0
            )
        for i in range(0, keypoints.shape[1], 3):
            keypoints[0, i] += -x0
            keypoints[0, i + 1] += -y0

        if self.set_name == "train":
            keypoints_iaa = KeypointsOnImage(
                [
                    Keypoint(x=keypoints[0][i], y=keypoints[0][i + 1])
                    for i in range(0, len(keypoints[0]), 3)
                ],
                shape=(
                    self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE,
                    self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE,
                    3,
                ),
            )
            img, keypoints_aug = self.augpipe(
                image=img, keypoints=keypoints_iaa
            )
            for i, point in enumerate(keypoints_aug.keypoints):
                keypoints[0, i * 3] = point.x
                keypoints[0, i * 3 + 1] = point.y

        keypoints_new = np.empty_like(keypoints)
        for i, keypoint in enumerate(keypoints.reshape((-1, 3))):
            if (
                keypoint[0] < 0
                or keypoint[1] < 0
                or keypoint[0] >= self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE
                or keypoint[1] >= self.cfg.KEYPOINTDETECT.BOUNDING_BOX_SIZE
            ):
                keypoints_new[:, i * 3 : i * 3 + 2] = 0
            else:
                keypoints_new[:, i * 3 : i * 3 + 2] = keypoints[
                    :, i * 3 : i * 3 + 2
                ]
        keypoints = keypoints_new

        joints = np.zeros((1, self.num_keypoints[0], 3))
        joints[0, : self.num_keypoints[0], :3] = np.array(
            keypoints[0]
        ).reshape([-1, 3])
        joints_list = [joints.copy() for _ in range(2)]
        target_list = list()
        for scale_id in range(2):
            target_t = self.heatmap_generators[scale_id](
                joints_list[scale_id], animal_size
            )
            target_list.append(target_t.astype(np.float32))
        sample = [img, target_list, keypoints]
        sample = self.transform(sample)
        return sample

    def __len__(self):
        return len(self.image_ids)

    def get_dataset_config(self):
        """
        Get the recommended configuration for the 2D Dataset. Recommendations
        are computed by analyzing the trainingset, if it is not representative
        of the data you plan to analyze, the parameters might need to be
        adjusted manually
        """
        bboxs = []
        for id in self.image_ids:
            bbox, _ = self._load_annotations(id)
            if len(bbox) != 0:
                bboxs.append(bbox)
        bboxs = np.array(bboxs)
        x_sizes = bboxs[:, 0, 2] - bboxs[:, 0, 0]
        y_sizes = bboxs[:, 0, 3] - bboxs[:, 0, 1]
        # plt.hist(x_sizes, bins='auto')
        # plt.hist(y_sizes, bins='auto')
        # plt.show()
        bbox_min_size = np.max(
            [np.percentile(x_sizes, 98), np.percentile(y_sizes, 98)]
        )
        ind = np.argmax(x_sizes)
        file_name = self.imgs[self.image_ids[ind]]["file_name"]
        path = os.path.join(self.root_dir, self.set_name, file_name)

        final_bbox_suggestion = int(np.ceil((bbox_min_size * 1.20) / 64) * 64)
        return final_bbox_suggestion

    def visualize_sample(self, idx):
        sample = self.__getitem__(idx)
        img = sample[0] * self.cfg.DATASET.STD + self.cfg.DATASET.MEAN
        img = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2BGR)
        heatmaps = sample[1]
        img = cv2.resize(
            img * 255, (heatmaps[1][0].shape[1], heatmaps[1][0].shape[0])
        ).astype(np.uint8)
        colored_heatmap = cv2.applyColorMap(
            heatmaps[1][0].astype(np.uint8), cv2.COLORMAP_JET
        )
        for i in range(1, heatmaps[1].shape[0]):
            colored_heatmap = colored_heatmap + cv2.applyColorMap(
                heatmaps[1][i].astype(np.uint8), cv2.COLORMAP_JET
            )
        img = cv2.addWeighted(img, 1.0, colored_heatmap, 0.4, 0)
        img = cv2.resize(img, (640, 512))
        cv2.imshow("frame", img)
        cv2.waitKey(0)


class Normalizer(object):
    def __init__(self, mean, std):
        # 32-bit: the trainer makes the picture 32-bit anyway, and a large
        # crop's worth of 64-bit floats is a fifth of a sample's time
        self.mean = np.array([[mean]], dtype=np.float32)
        self.std = np.array([[std]], dtype=np.float32)

    def __call__(self, sample):
        image, heatmaps = sample[0], sample[1]
        keypoints = sample[2]
        return [
            (image.astype(np.float32) - self.mean) / self.std,
            heatmaps,
            keypoints,
        ]


class HeatmapGenerator:
    def __init__(self, original_res, output_res, num_joints, sigma=-1):
        self.output_res = output_res
        self.num_joints = num_joints
        self.scale_factor = float(output_res[0]) / float(original_res[0])
        if sigma == -1:
            sigma = 1.5 * self.output_res[0] / 64
            self.fact = 1.0
        elif sigma == -2:
            sigma = 1 * self.output_res[0] / 64
            self.fact = 0.5
        self.sigma = sigma
        size = 6 * sigma + 3
        x = np.arange(0, size, 1, float)
        y = x[:, np.newaxis]
        x0, y0 = 3 * sigma + 1, 3 * sigma + 1
        self.g = 255.0 * np.exp(
            -((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2)
        )

    def __call__(self, joints, size):
        hms = np.zeros(
            (self.num_joints, self.output_res[0], self.output_res[1]),
            dtype=np.float32,
        )

        # sigma = self.fact*size/64.0
        sigma = self.sigma
        size = 6 * sigma + 3
        xx = np.arange(0, size, 1, float)
        yy = xx[:, np.newaxis]
        x0, y0 = 3 * sigma + 1, 3 * sigma + 1
        self.g = 255.0 * np.exp(
            -((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2)
        )
        for p in joints:
            for idx, pt in enumerate(p):
                if pt[0] != 0 or pt[1] != 0:
                    x, y = (
                        int(pt[0] * self.scale_factor),
                        int(pt[1] * self.scale_factor),
                    )
                    if (
                        x < 0
                        or y < 0
                        or x >= self.output_res[1]
                        or y >= self.output_res[0]
                    ):
                        continue

                    ul = (
                        int(np.round(x - 3 * sigma - 1)),
                        int(np.round(y - 3 * sigma - 1)),
                    )
                    br = (
                        int(np.round(x + 3 * sigma + 2)),
                        int(np.round(y + 3 * sigma + 2)),
                    )

                    a = max(0, -ul[1])
                    b = min(br[1], self.output_res[0]) - ul[1]
                    c = max(0, -ul[0])
                    d = min(br[0], self.output_res[1]) - ul[0]

                    aa = max(0, ul[1])
                    bb = min(br[1], self.output_res[0])
                    cc = max(0, ul[0])
                    dd = min(br[0], self.output_res[1])

                    hms[idx, aa:bb, cc:dd] = np.maximum(
                        hms[idx, aa:bb, cc:dd], self.g[a:b, c:d]
                    )
        return hms


if __name__ == "__main__":
    from jarvis.config.project_manager import ProjectManager

    project = ProjectManager()
    project.load("Rat_Full")
    cfg = project.get_cfg()
    print(cfg.DATASET.DATASET_2D)

    training_set = Dataset2D(
        cfg=cfg, set="val", mode="KeypointDetect"
    )  # , cameras_to_use = ['Camera_T', 'Camera_B'])
    print(len(training_set.image_ids))
    for i in range(0, len(training_set.image_ids), 1):
        training_set.visualize_sample(i)
        # print (i)
        # training_set.__getitem__(i)
