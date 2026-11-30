import gc
import json
import os
import time
import torch

from tensorboardX import SummaryWriter
from tqdm import tqdm

from datasets.dataloader import num_pairs, pair_metadata
from lib.timer import AverageMeter
from lib.utils import Logger, validate_gradient


def to_device(value, device):
    """Move the tensors of a collated batch, including nested per-pair fields."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


class Trainer(object):
    def __init__(self, args):
        self.config = args
        # parameters
        self.start_epoch = 1
        self.max_epoch = args.max_epoch
        self.save_dir = args.save_dir
        self.device = args.device
        self.verbose = args.verbose
        self.max_points = args.max_points

        self.model = args.model.to(self.device)
        self.optimizer = args.optimizer
        self.scheduler = args.scheduler
        self.scheduler_freq = args.scheduler_freq
        self.snapshot_freq = args.snapshot_freq
        self.snapshot_dir = args.snapshot_dir
        self.benchmark = args.benchmark
        self.iter_size = args.iter_size
        if self.iter_size < 1:
            raise ValueError('iter_size must be positive')
        self.amp = bool(args.get('amp', True) and self.device.type == 'cuda')
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self._accumulation_steps = self.iter_size
        self.max_train_seconds = args.get('max_train_seconds')
        if self.max_train_seconds is not None and self.max_train_seconds <= 0:
            raise ValueError('max_train_seconds must be positive')
        self.training_deadline = None
        self.checkpoint_interval_seconds = args.get('checkpoint_interval_seconds', 300)
        self.verbose_freq = args.verbose_freq

        self.w_circle_loss = args.get('w_circle_loss', 0.)
        self.w_overlap_loss = args.get('w_overlap_loss', 0.)
        self.w_saliency_loss = args.get('w_saliency_loss', 0.)
        self.desc_loss = args.desc_loss

        self.best_loss = 1e5
        self.best_recall = -1e5
        self.writer = SummaryWriter(log_dir=args.tboard_dir)
        self.logger = Logger(args.snapshot_dir)
        self.logger.write(f'#parameters {sum([x.nelement() for x in self.model.parameters()]) / 1000000.} M\n')

        if args.pretrain != '':
            self._load_pretrain(args.pretrain)

        self.loader = dict()
        self.loader['train'] = args.train_loader
        self.loader['val'] = args.val_loader
        self.loader['test'] = args.test_loader

        with open(f'{args.snapshot_dir}/model', 'w') as f:
            f.write(str(self.model))
        f.close()

    def _snapshot(self, epoch, name=None):
        state = {
            'training_regime': self.config.get('training_regime', 'supervised_legacy'),
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'best_recall': self.best_recall,
            'scaler': self.scaler.state_dict()
        }
        if name is None:
            filename = os.path.join(self.save_dir, f'model_{epoch}.pth')
        else:
            filename = os.path.join(self.save_dir, f'model_{name}.pth')
        self.logger.write(f"Save model to {filename}\n")
        torch.save(state, filename)

    def _load_pretrain(self, resume):
        if os.path.isfile(resume):
            state = torch.load(resume, map_location=self.device, weights_only=False)
            if (self.config.get('training_regime') == 'unsupervised' and
                    state.get('training_regime') != 'unsupervised'):
                raise ValueError('An unsupervised run cannot resume from an unverified/supervised checkpoint.')
            self.model.load_state_dict(state['state_dict'])
            self.start_epoch = state['epoch'] + 1
            if 'scaler' in state:
                self.scaler.load_state_dict(state['scaler'])
            self.scheduler.load_state_dict(state['scheduler'])
            self.optimizer.load_state_dict(state['optimizer'])
            self.best_loss = state['best_loss']
            self.best_recall = state['best_recall']

            self.logger.write(f'Successfully load pretrained model from {resume}!\n')
            self.logger.write(f'Current best loss {self.best_loss}\n')
            self.logger.write(f'Current best recall {self.best_recall}\n')
        else:
            raise ValueError(f"=> no checkpoint found at '{resume}'")

    def _get_lr(self, group=0):
        return self.optimizer.param_groups[group]['lr']

    def stats_dict(self):
        stats = dict()
        stats['circle_loss'] = 0.
        stats['recall'] = 0.  # feature match recall, divided by number of ground truth pairs
        stats['saliency_loss'] = 0.
        stats['saliency_recall'] = 0.
        stats['saliency_precision'] = 0.
        stats['overlap_loss'] = 0.
        stats['overlap_recall'] = 0.
        stats['overlap_precision'] = 0.
        return stats

    def stats_meter(self):
        meters = dict()
        stats = self.stats_dict()
        for key, _ in stats.items():
            meters[key] = AverageMeter()
        return meters

    @torch.no_grad()
    def predict(self, inputs):
        self.model.eval()
        with torch.cuda.amp.autocast(enabled=self.amp):
            outputs = self.model(inputs)
        return tuple(value.float() for value in outputs)

    def inference_one_batch(self, inputs, phase):
        if self.config.get('training_regime', 'unsupervised') != 'supervised_legacy':
            raise ValueError('The supervised diagnostic requires explicit training_regime=supervised_legacy.')
        if phase not in ('train', 'val', 'test'):
            raise ValueError(f'unknown phase: {phase}')
        training = phase == 'train'
        self.model.train(training)
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=self.amp):
                feats, overlap, saliency = self.model(inputs)
            # The loss is computed in float32, outside autocast.
            split = int(inputs['stack_lengths'][0][0])
            stats = self.desc_loss(inputs['src_pcd_raw'], inputs['tgt_pcd_raw'],
                                   feats[:split].float(), feats[split:].float(),
                                   inputs['correspondences'], inputs['rot'], inputs['trans'],
                                   overlap.float(), saliency.float(),
                                   compute_saliency=not training or self.w_saliency_loss > 0)
            if training:
                loss = (stats['circle_loss'] * self.w_circle_loss
                        + stats['overlap_loss'] * self.w_overlap_loss
                        + stats['saliency_loss'] * self.w_saliency_loss)
                if not torch.isfinite(loss):
                    diagnostic = dict(inputs=inputs, state_dict=self.model.state_dict(),
                        feature_finite=bool(torch.isfinite(feats).all()),
                        feature_max=float(feats.float().abs().max()),
                        parameters_finite=all(bool(torch.isfinite(parameter).all()) for parameter in self.model.parameters()),
                        stats={key: float(value.detach()) if torch.is_tensor(value) else float(value) for key, value in stats.items()})
                    torch.save(diagnostic, os.path.join(self.snapshot_dir, 'nonfinite_batch.pth'))
                    raise FloatingPointError('training produced a non-finite loss')
                self.scaler.scale(loss / self._accumulation_steps).backward()
        for key in ('circle_loss', 'overlap_loss', 'saliency_loss'):
            stats[key] = float(stats[key].detach())
        return stats

    def inference_one_epoch(self, epoch, phase):
        gc.collect()
        assert phase in ['train', 'val', 'test']
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        phase_started = time.perf_counter()
        last_checkpoint = phase_started
        optimizer_steps = skipped_steps = 0
        processed_pairs = 0
        budget_exhausted = False
        source_counts, target_counts = [], []
        generated_flags = []

        # init stats meter
        stats_meter = self.stats_meter()

        num_iter = len(self.loader[phase])
        c_loader_iter = self.loader[phase].__iter__()

        self.optimizer.zero_grad()
        for c_iter in tqdm(range(num_iter)):  # loop through this epoch
            if (phase == 'train' and self.training_deadline is not None
                    and c_iter % self.iter_size == 0 and time.perf_counter() >= self.training_deadline):
                budget_exhausted = True
                break
            ##################################
            # load inputs to device.
            inputs = next(c_loader_iter)
            cloud_lengths = inputs['stack_lengths'][0].tolist()
            source_counts.extend(int(n) for n in cloud_lengths[0::2])
            target_counts.extend(int(n) for n in cloud_lengths[1::2])
            generated_flags.extend(bool(meta.get('self_view', False)) for meta in pair_metadata(inputs))
            inputs = to_device(inputs, self.device)
            self._accumulation_steps = min(self.iter_size, num_iter - c_iter // self.iter_size * self.iter_size)
            stats = self.inference_one_batch(inputs, phase)
            processed_pairs += num_pairs(inputs)

            # Step at the end of each accumulation group, including a final partial group.
            if phase == 'train' and ((c_iter + 1) % self.iter_size == 0 or c_iter + 1 == num_iter):
                self.scaler.unscale_(self.optimizer)
                if self.amp or validate_gradient(self.model):
                    # With AMP, GradScaler skips steps whose gradients overflow.
                    old_scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                else:
                    raise FloatingPointError('model produced non-finite gradients')
                self.scaler.update()
                if self.scaler.get_scale() < old_scale:
                    skipped_steps += 1
                else:
                    optimizer_steps += 1
                self.optimizer.zero_grad()
                if (self.checkpoint_interval_seconds and
                        time.perf_counter() - last_checkpoint >= self.checkpoint_interval_seconds):
                    self._snapshot(epoch, 'latest')
                    last_checkpoint = time.perf_counter()

            for key, value in stats.items():
                stats_meter[key].update(value)

            if (c_iter + 1) % self.verbose_freq == 0 and self.verbose:
                curr_iter = num_iter * (epoch - 1) + c_iter
                for key, value in stats_meter.items():
                    self.writer.add_scalar(f'{phase}/{key}', value.avg, curr_iter)

                message = f'{phase} Epoch: {epoch} [{c_iter + 1:4d}/{num_iter}]'
                for key, value in stats_meter.items():
                    message += f'{key}: {value.avg:.2f}\t'

                self.logger.write(message + '\n')

        message = f'{phase} Epoch: {epoch}'
        for key, value in stats_meter.items():
            message += f'{key}: {value.avg:.2f}\t'
        self.logger.write(message + '\n')

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        duration = time.perf_counter() - phase_started
        dataset = getattr(self.loader[phase], 'dataset', None)
        planned = len(dataset) if dataset is not None and hasattr(dataset, '__len__') else num_iter
        record = dict(epoch=epoch, phase=phase, pairs=processed_pairs, planned_pairs=planned, batches=num_iter,
                      budget_exhausted=budget_exhausted,
                      duration_seconds=duration, pairs_per_second=processed_pairs / max(duration, 1e-9),
                      optimizer_steps=optimizer_steps, amp_skipped_steps=skipped_steps,
                      learning_rate=self._get_lr(),
                      training_regime=self.config.get('training_regime', 'supervised_legacy'),
                      saliency_metrics_computed=(self.config.get('training_regime') != 'unsupervised'
                                                 and (phase != 'train' or self.w_saliency_loss > 0)),
                      metrics={key: float(meter.avg) for key, meter in stats_meter.items()})
        if source_counts:
            record['input_points'] = dict(
                source_min=min(source_counts), source_max=max(source_counts), source_mean=sum(source_counts) / len(source_counts),
                target_min=min(target_counts), target_max=max(target_counts), target_mean=sum(target_counts) / len(target_counts),
                points_per_second=(sum(source_counts) + sum(target_counts)) / max(duration, 1e-9),
                point_count_cap=self.config.get('max_input_points', 0) or None,
                voxel_size=self.config.get('input_voxel_size'), voxel_method=self.config.get('input_voxel_method', 'barycenter'))
            record['input_points']['generated_view_pairs'] = sum(generated_flags)
            for generated, label in [(False, 'real_pairs'), (True, 'generated_views')]:
                selected = [i for i, flag in enumerate(generated_flags) if flag == generated]
                record['input_points'][label] = dict(pairs=len(selected),
                    source_mean=sum(source_counts[i] for i in selected)/len(selected) if selected else None,
                    target_mean=sum(target_counts[i] for i in selected)/len(selected) if selected else None)
        if self.device.type == 'cuda':
            record.update(peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2 ** 20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2 ** 20)
        with open(os.path.join(self.snapshot_dir, 'metrics.jsonl'), 'a') as handle:
            handle.write(json.dumps(record) + '\n')
        self.logger.write(json.dumps(record) + '\n')

        return stats_meter

    def train(self):
        print('start training...')
        if self.max_train_seconds is not None:
            self.training_deadline = time.perf_counter() + self.max_train_seconds
        for epoch in range(self.start_epoch, self.max_epoch + 1):
            self.inference_one_epoch(epoch, 'train')
            if epoch % self.scheduler_freq == 0:
                self.scheduler.step()

            self._snapshot(epoch, 'latest')
            stats_meter = self.inference_one_epoch(epoch, 'val')

            if stats_meter['circle_loss'].avg < self.best_loss:
                self.best_loss = stats_meter['circle_loss'].avg
                self._snapshot(epoch, 'best_loss')
            if stats_meter['recall'].avg > self.best_recall:
                self.best_recall = stats_meter['recall'].avg
                self._snapshot(epoch, 'best_recall')
            if self.snapshot_freq > 0 and epoch % self.snapshot_freq == 0:
                self._snapshot(epoch)

            # we only add saliency loss when we get descent point-wise features
            if (stats_meter['recall'].avg > 0.3):
                self.w_saliency_loss = 1.
            else:
                self.w_saliency_loss = 0.
            if self.training_deadline is not None and time.perf_counter() >= self.training_deadline:
                self.logger.write('Training time budget reached; checkpoint saved.\n')
                break

        # finish all epoch
        print("Training finish!")

    def eval(self):
        print('Start to evaluate on validation datasets...')
        stats_meter = self.inference_one_epoch(0, 'val')

        for key, value in stats_meter.items():
            print(key, value.avg)



class UnSupTrainer(Trainer):
    """Training loop for the paper's three label-free distribution objectives."""
    def __init__(self, args):
        if args.get('training_regime', 'unsupervised') != 'unsupervised':
            raise ValueError('UnSupTrainer cannot use a supervised training regime')
        args.training_regime = 'unsupervised'
        super().__init__(args)

    def stats_dict(self):
        return {key: 0. for key in ('loss', 'self_consistency', 'cross_consistency',
                                    'local_contrastive', 'estimated_pose_valid', 'local_coverage',
                                    'cross_pseudo', 'feature_variance', 'feature_covariance',
                                    'pseudo_match_fraction', 'pseudo_match_confidence',
                                    'self_view_loss', 'self_view_active', 'self_view_repeatability',
                                    'self_view_positive_cosine', 'self_view_overlap', 'teacher_overlap',
                                    'pseudo_view_loss', 'pseudo_view_active',
                                    'superpoint_consistency', 'superpoint_coverage', 'superpoint_groups',
                                    'local_multiple_candidates', 'self_marginal_residual')}

    def inference_one_batch(self, inputs, phase):
        if phase not in ('train', 'val', 'test'):
            raise ValueError(f'unknown phase: {phase}')
        training = phase == 'train'
        self.model.train(training)
        model_inputs = {key: value for key, value in inputs.items()
                        if key not in ('rot', 'trans', 'correspondences', 'teacher_pose', 'pair_metadata')
                        and not key.startswith(('self_view', 'pseudo_view'))}
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=self.amp):
                outputs = self.model(model_inputs)
            outputs = outputs if isinstance(outputs, list) else [outputs]
            metadata = pair_metadata(inputs)
            if len(metadata) != len(outputs):
                raise ValueError('model outputs and pair metadata disagree on the number of pairs')
            pair_stats = []
            for output, meta in zip(outputs, metadata):
                output['self_view'] = meta.get('self_view', False) if training else False
                if training and 'self_view_pairs' in meta:
                    output['self_view_pairs'] = meta['self_view_pairs']
                if training and 'self_view_visibility' in meta:
                    output['self_view_visibility'] = meta['self_view_visibility']
                output['pseudo_view'] = meta.get('pseudo_view', False) if training else False
                if training and 'pseudo_view_pairs' in meta:
                    output['pseudo_view_pairs'] = meta['pseudo_view_pairs']
                if training and 'teacher_pose' in meta:
                    output['teacher_pose'] = meta['teacher_pose']
                with torch.cuda.amp.autocast(enabled=False):
                    stats = self.desc_loss(output)
                if not torch.isfinite(stats['loss']):
                    self._snapshot(getattr(self, '_active_epoch', 0), 'nonfinite')
                    raise FloatingPointError('non-finite unsupervised distribution objective')
                pair_stats.append(stats)
            # The batch objective is the mean of the per-pair objectives.
            loss = sum(stats['loss'] for stats in pair_stats) / len(pair_stats)
            if training:
                self.scaler.scale(loss / self._accumulation_steps).backward()
        return {key: sum(float(stats[key].detach()) for stats in pair_stats) / len(pair_stats)
                for key in pair_stats[0]}

    @torch.no_grad()
    def predict(self, inputs):
        self.model.eval()
        model_inputs = {key: value for key, value in inputs.items()
                        if key not in ('rot', 'trans', 'correspondences', 'teacher_pose', 'pair_metadata')
                        and not key.startswith(('self_view', 'pseudo_view'))}
        return self.model(model_inputs)

    def train(self):
        if self.max_train_seconds is not None:
            self.training_deadline = time.perf_counter() + self.max_train_seconds
        for epoch in range(self.start_epoch, self.max_epoch + 1):
            self._active_epoch = epoch
            self.inference_one_epoch(epoch, 'train')
            if epoch % self.scheduler_freq == 0:
                self.scheduler.step()
            self._snapshot(epoch, 'latest')
            meters = self.inference_one_epoch(epoch, 'val')
            if meters['loss'].avg < self.best_loss:
                self.best_loss = meters['loss'].avg
                self._snapshot(epoch, 'best_loss')
            if self.snapshot_freq > 0 and epoch % self.snapshot_freq == 0:
                self._snapshot(epoch)
            if self.training_deadline is not None and time.perf_counter() >= self.training_deadline:
                break
