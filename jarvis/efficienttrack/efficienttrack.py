"""
JARVIS-MoCap (https://jarvis-mocap.github.io/jarvis-docs)
Copyright (c) 2022 Timo Hueser.
https://github.com/JARVIS-MoCap/JARVIS-HybridNet
Licensed under GNU Lesser General Public License v2.1
"""

import os
import numpy as np
from tqdm import tqdm
import cv2
import time
import csv
import itertools
import streamlit as st

import torch
from torch import nn
from torch.utils.data import DataLoader

from .model import EfficientTrackBackbone
from .loss import HeatmapLoss
import jarvis.efficienttrack.utils as utils
from jarvis.utils.logger import NetLogger, AverageMeter
import jarvis.utils.clp as clp
from jarvis.utils import train_speed

import warnings
#Filter out weird pytorch floordiv deprecation warning, don't know where it's
#coming from so can't really fix it
warnings.filterwarnings("ignore", category=UserWarning)

class EfficientTrack:
    """
    EfficientTrack convenience class, enables easy training and inference with
    using the EfficientTrack Module.

    :param mode: Select wether the network is loaded in training or inference
                 mode
    :type mode: string
    :param cfg: Handle for the global configuration structure
    :param weights: Path to parameter savefile to be loaded
    :type weights: string, optional
    """
    def __init__(self, mode, cfg, weights = None, run_name = None):
        self.mode = mode
        self.main_cfg = cfg
        if mode == 'CenterDetect' or mode == 'CenterDetectInference':
            self.cfg = self.main_cfg.CENTERDETECT
        else:
            self.cfg = self.main_cfg.KEYPOINTDETECT
        self.model = EfficientTrackBackbone(self.cfg,
                    model_size=self.cfg.MODEL_SIZE,
                    output_channels = self.cfg.NUM_JOINTS)
        if mode  == 'KeypointDetect' or mode == 'CenterDetect':
            if run_name == None:
                run_name = "Run_" + time.strftime("%Y%m%d-%H%M%S")

            self.model_savepath = os.path.join(self.main_cfg.savePaths[mode],
                        run_name)
            os.makedirs(self.model_savepath, exist_ok=True)
            self.logger = NetLogger(os.path.join(self.main_cfg.logPaths[mode],
                        run_name))

            self.lossMeter = AverageMeter()
            self.accuracyMeter = AverageMeter()

            self.found_weights = self.load_weights(weights)

            self.criterion = HeatmapLoss(self.cfg, self.mode)
            self.model = self.model.cuda()

            if self.cfg.OPTIMIZER == 'adamw':
                self.optimizer = torch.optim.AdamW(self.model.parameters(),
                            self.cfg.MAX_LEARNING_RATE)
            else:
                self.optimizer = torch.optim.SGD(self.model.parameters(),
                            self.cfg.MAX_LEARNING_RATE, momentum=0.9,
                            nesterov=True)

        elif mode == 'KeypointDetectInference' or 'CenterDetectInference':
            self.load_weights(weights)
            if torch.cuda.is_available():
                self.model = self.model.cuda()
            else:
                clp.info("No GPU available, model is compiled on CPU.")
            self.model.requires_grad_(False)
            self.model.eval()


    def load_weights(self, weights_path = None):
        self._resume_optimizer = None
        self._resume_scheduler = None
        self._resume_epoch = 0
        self._resume_meta = None
        if weights_path == 'latest':
            weights_path =  self.get_latest_weights()
        if weights_path is not None:
            if os.path.isfile(weights_path):
                if torch.cuda.is_available():
                    ckpt = torch.load(weights_path)
                else:
                    ckpt = torch.load(weights_path,
                                map_location=torch.device('cpu'))
                # Detect new-format resume bundle vs legacy weights-only file.
                is_bundle = (isinstance(ckpt, dict)
                            and 'model' in ckpt and 'optimizer' in ckpt)
                if is_bundle:
                    pretrained_dict = ckpt['model']
                else:
                    pretrained_dict = ckpt
                joint_mismatch = (self.mode == "KeypointDetect"
                            and pretrained_dict['final_conv1.weight'].shape[0]
                            != self.cfg.NUM_JOINTS)
                if joint_mismatch:
                    pretrained_dict = {k: v for k, v in pretrained_dict.items()
                                if not k in ['final_conv1.weight',
                                'final_conv2.weight']}
                self.model.load_state_dict(pretrained_dict, strict=False)
                if is_bundle and not joint_mismatch:
                    self._resume_optimizer = ckpt.get('optimizer')
                    self._resume_scheduler = ckpt.get('scheduler')
                    self._resume_epoch = ckpt.get('epoch', 0)
                    self._resume_meta = ckpt.get('meta')
                clp.info(f'Successfully loaded weights: {weights_path}')
                is_training = self.mode in ('CenterDetect', 'KeypointDetect')
                if is_training and self._resume_epoch > 0:
                    clp.info(f'  Resuming from epoch {self._resume_epoch} '
                                f'(optimizer + scheduler state attached).')
                return True
            else:
                return False
        else:
            utils.init_weights(self.model)
            return True


    def load_ecoset_pretrain(self):
        weights_path = os.path.join(self.main_cfg.PARENT_DIR, 'pretrained',
                    'EcoSet', f'EfficientTrack-{self.cfg.MODEL_SIZE}.pth')
        if os.path.isfile(weights_path):
            if torch.cuda.is_available():
                pretrained_dict = torch.load(weights_path)
            else:
                pretrained_dict = torch.load(weights_path,
                            map_location=torch.device('cpu'))
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                        if not k in ['final_conv1.weight', 'final_conv2.weight',
                        'first_conv.pointwise_conv.bias',
                        'first_conv.gn.weight', 'first_conv.gn.bias',
                        'first_conv.pointwise_conv.weight']}
            self.model.load_state_dict(pretrained_dict, strict=False)
            clp.info(f'Successfully loaded EcoSet weights: {weights_path}')
            return True
        else:
            clp.warning(f'Could not load EcoSet weights: {weights_path}')
            return False


    def load_pose_pretrain(self, pose):
        if self.mode == 'CenterDetect' or self.mode == 'CenterDetectInference':
            weights_name = f"EfficientTrack_Center-{self.cfg.MODEL_SIZE}.pth"
        else:
            weights_name = f"EfficientTrack_Keypoints-{self.cfg.MODEL_SIZE}.pth"
        weights_path = os.path.join(self.main_cfg.PARENT_DIR, 'pretrained',
                    pose, weights_name)
        if os.path.isfile(weights_path):
            if torch.cuda.is_available():
                pretrained_dict = torch.load(weights_path)
            else:
                pretrained_dict = torch.load(weights_path,
                            map_location=torch.device('cpu'))
            if (self.mode == "KeypointDetect"
                        and pretrained_dict['final_conv1.weight'].shape[0]
                        != self.cfg.NUM_JOINTS):
                pretrained_dict = {k: v for k, v in pretrained_dict.items()
                            if not k in ['final_conv1.weight',
                            'final_conv2.weight', 'deconv1.weight']}
            self.model.load_state_dict(pretrained_dict, strict=False)
            clp.info(f'Successfully loaded {pose} weights: {weights_path}')
            return True
        else:
            clp.warning(f'Could not load {pose} weights: {weights_path}')
            return False


    def get_latest_weights(self):
        model_dir = ''
        if self.mode == 'CenterDetect' or self.mode == 'CenterDetectInference':
            model_dir = 'CenterDetect'
        else:
            model_dir = 'KeypointDetect'
        search_path = os.path.join(self.main_cfg.PARENT_DIR, 'projects',
                                   self.main_cfg.PROJECT_NAME, 'models',
                                   model_dir)
        dirs = os.listdir(search_path)
        dirs = [os.path.join(search_path, d) for d in dirs]
        dirs.sort(key=lambda x: os.path.getmtime(x))
        dirs.reverse()
        for weights_dir in dirs:
            best_path = os.path.join(weights_dir,
                        f'EfficientTrack-{self.cfg.MODEL_SIZE}_best.pth')
            if os.path.isfile(best_path):
                return best_path
            final_path = os.path.join(weights_dir,
                        f'EfficientTrack-{self.cfg.MODEL_SIZE}_final.pth')
            if os.path.isfile(final_path):
                return final_path
        return None


    def load_latest_weights(self):
        weights_path = self.get_lates_weights()
        if weights_path == None:
            clp.warning("Could not find any recently saved weights for this "
                        "project!")
            return
        self.load_weights(weights_path)


    def train(self, training_set, validation_set, num_epochs, start_epoch = 0,
                streamlitWidgets = None):
        """
        Function to train the network on a given dataset for a set number of
        epochs. Most of the training parameters can be set in the config file.

        :param training_set: training dataset
        :type training_generator: TODO
        :param val_generator: validation dataset
        :type validation_set: TODO
        :param num_epochs: Number of epochs the network is trained for
        :type num_epochs: int
        :param start_epoch: Initial epoch for the training, set this if training
            is continued from an earlier session
        """
        training_generator = train_speed.make_loader(training_set,
                    self.main_cfg, self.cfg.BATCH_SIZE, shuffle = True,
                    drop_last = True)
        val_generator = train_speed.make_loader(validation_set,
                    self.main_cfg, self.cfg.BATCH_SIZE, shuffle = False,
                    drop_last = True)

        # on CUDA: the forward pass in 16-bit floats (the loss is taken in
        # 32-bit: heatmaps go to 255, whose squares do not fit 16-bit floats
        # well), and the convolutions' own memory layout
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        amp = train_speed.use_amp(self.main_cfg, device)
        channels_last = train_speed.use_channels_last(self.main_cfg, device)
        scaler = torch.amp.GradScaler('cuda', enabled = amp)
        if channels_last:
            self.model = self.model.to(memory_format = torch.channels_last)
        speed = train_speed.SpeedMeter(device)
        bench_steps = train_speed.bench_steps()
        print(f'[speed] {self.mode}: device {device}, batch '
              f'{self.cfg.BATCH_SIZE}, {self.main_cfg.DATALOADER_NUM_WORKERS} '
              f'loader workers, mixed precision {"on" if amp else "off"}, '
              f'channels-last {"on" if channels_last else "off"}'
              + (f', epochs cut to {bench_steps} batches' if bench_steps else ''),
              flush = True)

        self._train_num_epochs = num_epochs
        self._train_steps_per_epoch = len(training_generator)
        self.model.train()

        latest_train_loss = 0
        latest_train_acc = 0
        latest_val_loss = 0
        latest_val_acc = 0

        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []

        if (self.cfg.USE_ONECYLCLE):
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer,
                        self.cfg.MAX_LEARNING_RATE,
                        steps_per_epoch=len(training_generator),
                        epochs=num_epochs, div_factor=100)
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        self.optimizer, patience=3, verbose=True,
                        min_lr=0.00005, factor = 0.2)

        if getattr(self, '_resume_optimizer', None) is not None:
            self.optimizer.load_state_dict(self._resume_optimizer)
        if getattr(self, '_resume_scheduler', None) is not None:
            meta = self._resume_meta or {}
            same_shape = (meta.get('num_epochs') == num_epochs
                        and meta.get('steps_per_epoch')
                        == len(training_generator))
            if same_shape:
                self.scheduler.load_state_dict(self._resume_scheduler)
            else:
                clp.warning('Scheduler state not restored: num_epochs or '
                            'dataset size differs from the saved run. '
                            'Continuing with a fresh schedule.')
        start_epoch = max(start_epoch, getattr(self, '_resume_epoch', 0))

        if streamlitWidgets != None:
            streamlitWidgets[2].markdown(
                        f"Epoch {start_epoch + 1}/{num_epochs}")

        best_val_loss = float('inf')
        best_epoch = -1
        stale_val_epochs = 0
        patience = getattr(self.cfg, 'EARLY_STOP_PATIENCE', 0)
        early_stopped = False

        for epoch in range(start_epoch, num_epochs):
            progress_bar = tqdm(training_generator)
            speed.reset()
            for count,data in enumerate(progress_bar):
                speed.got_batch()
                imgs = data[0].permute(0, 3, 1, 2).float()
                heatmaps = data[1]

                imgs = imgs.cuda()
                if channels_last:
                    imgs = imgs.contiguous(memory_format = torch.channels_last)
                heatmaps = list(map(lambda x: x.cuda(non_blocking=True),
                            heatmaps))
                keypoints = np.array(data[2]).reshape(-1,
                            self.cfg.NUM_JOINTS,3)[:,:,:2]

                self.optimizer.zero_grad()
                with torch.autocast('cuda', dtype = torch.float16,
                            enabled = amp):
                    outputs = self.model(imgs)
                if amp:
                    outputs = [o.float() for o in outputs]
                heatmaps_losses = self.criterion(outputs, heatmaps)
                loss = 0
                for idx in range(2):
                    if heatmaps_losses[idx] is not None:
                        heatmaps_loss = heatmaps_losses[idx].mean(dim=0)
                        loss = loss + heatmaps_loss
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
                if self.cfg.USE_ONECYLCLE:
                    self.scheduler.step()
                speed.did_batch(imgs.shape[0])

                outs = outputs[1].clamp(0,255).detach()
                acc = self.calculate_accuracy(outs, keypoints)

                self.lossMeter.update(loss.item())
                if (acc != -1):
                    self.accuracyMeter.update(acc)

                progress_bar.set_description(
                    'Epoch: {}/{}. Loss: {:.5f}. Acc: {:1.3f}'.format(
                        epoch+1, num_epochs, self.lossMeter.read(),
                        self.accuracyMeter.read()))
                if streamlitWidgets != None:
                    streamlitWidgets[1].progress(float(count + 1)
                                / float(len(training_generator)))
                if bench_steps and count + 1 >= bench_steps:
                    break

            print(speed.line(self.mode, epoch + 1), flush = True)
            if not self.cfg.USE_ONECYLCLE:
                self.scheduler.step(self.lossMeter.read())

            self.logger.update_learning_rate(
                        self.optimizer.param_groups[0]['lr'])
            self.logger.update_train_loss(self.lossMeter.read())
            self.logger.update_train_accuracy(self.accuracyMeter.read())
            latest_train_loss = self.lossMeter.read()
            latest_train_acc = self.accuracyMeter.read()
            train_losses.append(latest_train_loss)
            train_accs.append(latest_train_acc)
            self.lossMeter.reset()
            self.accuracyMeter.reset()

            if (epoch + 1) % self.cfg.CHECKPOINT_SAVE_INTERVAL == 0:
                if epoch + 1 < num_epochs:
                    self.save_checkpoint(f'EfficientTrack-'
                                f'{self.cfg.MODEL_SIZE}_Epoch_{epoch+1}.pth',
                                epoch=epoch + 1)
            if epoch + 1 == num_epochs:
                self.save_checkpoint(f'EfficientTrack-'
                            f'{self.cfg.MODEL_SIZE}_final.pth',
                            epoch=epoch + 1)

            if (epoch + 1) % self.cfg.VAL_INTERVAL == 0:
                self.model.eval()
                for val_count, data in enumerate(val_generator):
                    if bench_steps and val_count >= bench_steps:
                        break
                    with torch.no_grad():
                        imgs = data[0].permute(0, 3, 1, 2).float()
                        heatmaps = data[1]
                        keypoints = np.array(data[2]).reshape(-1,
                                    self.cfg.NUM_JOINTS,3)[:,:,:2]
                        imgs = imgs.cuda()
                        if channels_last:
                            imgs = imgs.contiguous(
                                        memory_format = torch.channels_last)
                        heatmaps = list(map(lambda x: x.cuda(non_blocking=True),
                                    heatmaps))

                        with torch.autocast('cuda', dtype = torch.float16,
                                    enabled = amp):
                            outputs = self.model(imgs)
                        if amp:
                            outputs = [o.float() for o in outputs]
                        heatmaps_losses = self.criterion(outputs,
                                    heatmaps)

                        loss = 0
                        for idx in range(2):
                            if heatmaps_losses[idx] is not None:
                                heatmaps_loss = heatmaps_losses[idx].mean(dim=0)
                                loss = loss + heatmaps_loss

                    outs = outputs[1].clamp(0,255).detach()
                    acc = self.calculate_accuracy(outs, keypoints)

                    self.lossMeter.update(loss.item())
                    if (acc != -1):
                        self.accuracyMeter.update(acc)

                print(
                    'Val. Epoch: {}/{}. Loss: {:1.5f}. Acc: {:1.3f}'.format(
                        epoch+1, num_epochs, self.lossMeter.read(),
                        self.accuracyMeter.read()))

                latest_val_loss = self.lossMeter.read()
                val_losses.append(latest_val_loss)
                latest_val_acc = self.accuracyMeter.read()
                if np.isnan(latest_val_acc):
                    latest_val_acc = 0
                val_accs.append(latest_val_acc)
                self.logger.update_val_loss(self.lossMeter.read())
                self.logger.update_val_accuracy(self.accuracyMeter.read())
                self.lossMeter.reset()
                self.accuracyMeter.reset()

                if latest_val_loss < best_val_loss:
                    best_val_loss = latest_val_loss
                    best_epoch = epoch + 1
                    self.save_checkpoint(f'EfficientTrack-'
                                f'{self.cfg.MODEL_SIZE}_best.pth',
                                epoch=epoch + 1)
                    stale_val_epochs = 0
                else:
                    stale_val_epochs += 1
                if patience and stale_val_epochs >= patience:
                    clp.info(f'Early stopping at epoch {epoch+1}: no val '
                                f'improvement for {patience} val intervals '
                                f'(best epoch {best_epoch}, '
                                f'best loss {best_val_loss:.5f}).')
                    early_stopped = True

                self.model.train()
                if streamlitWidgets != None:
                    streamlitWidgets[0].progress(float(epoch + 1)
                                / float(num_epochs))
                    streamlitWidgets[2].markdown(f"Epoch {epoch+1}/{num_epochs}")
                    streamlitWidgets[3].line_chart({'Train Loss': train_losses,
                                'Val Loss': val_losses})
                    streamlitWidgets[4].line_chart(
                                {'Train Accuracy [px]': train_accs,
                                 'Val Accuracy [px]': val_accs})
                    st.session_state[self.mode+'/'+'Train Loss'] = train_losses
                    st.session_state[self.mode+'/'+'Train Accuracy'] = train_accs
                    st.session_state[self.mode+'/'+'Val Loss'] = val_losses
                    st.session_state[self.mode+'/'+'Val Accuracy'] = val_accs
                    st.session_state['results_available'] = True

            if early_stopped:
                self.save_checkpoint(f'EfficientTrack-'
                            f'{self.cfg.MODEL_SIZE}_final.pth',
                            epoch=epoch + 1)
                break


        final_results = {'train_loss': latest_train_loss,
                         'train_acc': latest_train_acc,
                         'val_loss': latest_val_loss,
                         'val_acc': latest_val_acc}
        return final_results


    def calculate_accuracy(self, outs, gt):
        hms = outs.view(outs.shape[0], outs.shape[1], -1)
        m = hms.argmax(2).view(outs.shape[0],
                    outs.shape[1], 1)
        preds = torch.cat((m % outs.shape[2], m
                    // outs.shape[3]),
                    dim=2).cpu().numpy()
        mask = np.sum(gt,axis = 2)
        masked = np.ma.masked_where(mask == 0,
                    np.linalg.norm((preds+0.5)*2-gt,
                    axis = 2))
        if (masked.mask.all()):
            return -1
        return np.nanmean(masked)


    def save_checkpoint(self, name, epoch=None):
        bundle = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': (self.scheduler.state_dict()
                        if getattr(self, 'scheduler', None) is not None
                        else None),
            'epoch': epoch,
            'meta': {
                'num_epochs': getattr(self, '_train_num_epochs', None),
                'steps_per_epoch': getattr(self,
                            '_train_steps_per_epoch', None),
            },
        }
        torch.save(bundle, os.path.join(self.model_savepath, name))
