# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
from collections import Counter

import anisvr_cuda
from src.utils import octree_utils

'''
Adaptive sparse voxel pruning and subdivision.
There are three types of data mode to tackle.

1. Per-voxel attribute:
   Each voxel has it's own non-trainable data field.

2. Per-voxel parameters:
   Similar to per-voxel attribute but these are trainable parameters.

3. Grid points parameters:
   The trainable parameters are attached to the eight grid points of each voxel.
   A grid point parameter can be shared by adjacent voxels.

各向异性细分规则：对每个待细分体素，用其 8 个角点的密度计算 x/y/z 方向梯度，
与配置阈值比较，超过阈值的方向进行二分，其余方向不变；若三个方向均未超阈值则三向均分（等价八分）。
'''

class SVAdaptive:

    @torch.no_grad()
    def pruning(self, prune_mask):
        '''
        Prune sparse voxels. The grid points are updated accordingly.

        Input:
            @prune_mask      [N] Mask indicating the voxels to prune.
        '''
        if len(prune_mask.shape) == 2:
            assert prune_mask.shape[1] == 1
            prune_mask = prune_mask.squeeze(1)
        assert prune_mask.shape == (self.num_voxels, )
        kept_idx = (~prune_mask).argwhere().squeeze(1)
        if len(kept_idx) == 0:
            return

        old_vox_key = self.vox_key.clone()

        # Prune non-trainable per-voxel attributes.
        for name in self.per_voxel_attr_lst:
            ori_attr = getattr(self, name)
            new_attr = mask_cat_perm(ori_attr, kept_idx=kept_idx)
            setattr(self, name, new_attr)
            if name == '_subdiv_p' and ori_attr.grad is not None:
                self._subdiv_p.grad = mask_cat_perm(ori_attr.grad, kept_idx=kept_idx)
                self._subdiv_p.requires_grad_()
            del ori_attr
        torch.cuda.empty_cache()

        # Prune per-voxel anisotropic sizes 必须在 grid_pts 前完成，否则 _check_derived_voxel_attr 中 octpath 与 _vox_size_xyz_cells 长度不一致
        if hasattr(self, "_vox_size_xyz_cells") and self._vox_size_xyz_cells is not None:
            self._vox_size_xyz_cells = mask_cat_perm(
                self._vox_size_xyz_cells,
                kept_idx=kept_idx,
            )

        # Prune trainable per-voxel parameters.
        for name in self.per_voxel_param_lst:
            ori_param = getattr(self, name).detach()
            new_param = mask_cat_perm(
                ori_param,
                kept_idx=kept_idx).requires_grad_()
            setattr(self, name, new_param)
            del ori_param, new_param
        torch.cuda.empty_cache()

        # Prune trainable grid points parameters (on voxel corners).
        for name in self.grid_pts_param_lst:
            ori_grid_pts = getattr(self, name).detach()

            # Update parameter
            ori_vox_grid_pts_val = ori_grid_pts[old_vox_key]
            new_vox_val = mask_cat_perm(
                ori_vox_grid_pts_val,
                kept_idx=kept_idx)
            new_param = agg_voxel_into_grid_pts(
                self.num_grid_pts,  # It's the updated one
                self.vox_key,
                new_vox_val).requires_grad_()
            setattr(self, name, new_param)
            del ori_grid_pts, ori_vox_grid_pts_val, new_vox_val, new_param
        torch.cuda.empty_cache()

    @torch.no_grad()
    def update_aniso_split_mask_from_gradient(self, subdivide_mask, thres_x, thres_y, thres_z):
        '''
        按“梯度超过阈值则在该方向二分”的规则更新待细分体素的 _split_mask。
        用体素 8 个角点密度近似 x/y/z 方向梯度：grad_d = 正侧四角点平均 - 负侧四角点平均。
        bit0=x, bit1=y, bit2=z；若某方向 |grad| > thres 则置位。若三者都未超阈值则置 (1,1,1) 做八分。

        Input:
            @subdivide_mask  [N] bool, 将要被细分的体素
            @thres_x, thres_y, thres_z  float, 各方向梯度阈值
        '''
        if not (hasattr(self, '_split_mask') and self._split_mask is not None):
            return
        if subdivide_mask.dim() == 2:
            subdivide_mask = subdivide_mask.squeeze(1)
        subdivide_idx = subdivide_mask.nonzero(as_tuple=False).squeeze(1)
        if subdivide_idx.numel() == 0:
            return
        # 取待细分体素的 8 角点密度 [S, 8, 1]
        vox_key = self.vox_key[subdivide_idx]  # [S, 8]
        density = self._geo_grid_pts[vox_key, :]  # [S, 8, 1]
        d = density.squeeze(-1)  # [S, 8]
        # 角点顺序: 0=(0,0,0), 1=(0,0,1), 2=(0,1,0), 3=(0,1,1), 4=(1,0,0), 5=(1,0,1), 6=(1,1,0), 7=(1,1,1)
        # grad_x = 右面(4,5,6,7) - 左面(0,1,2,3); grad_y = 上(2,3,6,7) - 下(0,1,4,5); grad_z = 前(1,3,5,7) - 后(0,2,4,6)
        grad_x = (d[:, 4] + d[:, 5] + d[:, 6] + d[:, 7] - d[:, 0] - d[:, 1] - d[:, 2] - d[:, 3]) * 0.25
        grad_y = (d[:, 2] + d[:, 3] + d[:, 6] + d[:, 7] - d[:, 0] - d[:, 1] - d[:, 4] - d[:, 5]) * 0.25
        grad_z = (d[:, 1] + d[:, 3] + d[:, 5] + d[:, 7] - d[:, 0] - d[:, 2] - d[:, 4] - d[:, 6]) * 0.25
        abs_grad_x = grad_x.abs()
        abs_grad_y = grad_y.abs()
        abs_grad_z = grad_z.abs()

        from src.config import cfg

        # 若有 _subdiv_priority_xyz（由 loss 对 8 角点密度梯度 dL_dgeos 累积的方向），与密度梯度混合。
        # 整条方向 priority 分支受 aniso_use_priority_dir 控制，默认关闭。
        if getattr(cfg.model, 'aniso_use_priority_dir', False) and getattr(self, '_subdiv_priority_xyz', None) is not None:
            w = getattr(cfg.model, 'aniso_priority_xyz_weight', 0.0)
            if w > 0:
                pxyz = self._subdiv_priority_xyz[subdivide_idx]  # [S, 3]
                psum = pxyz.sum(dim=1, keepdim=True).clamp(min=1e-8)
                pxyz_rel = pxyz / psum  # [S, 3] -> 各轴相对重要性
                abs_grad_x = (1 - w) * abs_grad_x + w * pxyz_rel[:, 0] * thres_x
                abs_grad_y = (1 - w) * abs_grad_y + w * pxyz_rel[:, 1] * thres_y
                abs_grad_z = (1 - w) * abs_grad_z + w * pxyz_rel[:, 2] * thres_z

        # View-aware：根据体素平均视线方向在 x/y/z 轴上的分量，对梯度再做一次轻量加权。
        if getattr(cfg.model, 'aniso_use_view_aware', False) and hasattr(self, '_view_axis_weight'):
            alpha = getattr(cfg.model, 'aniso_view_alpha', 0.5)
            if alpha != 0:
                vw = self._view_axis_weight[subdivide_idx]  # [S,3], 值域大致在 [0,1]
                vsum = vw.sum(dim=1, keepdim=True).clamp(min=1e-6)
                vw_norm = vw / vsum  # 三轴和为 1
                # 以均匀分布 1/3 为基准，>1/3 的轴被放大，<1/3 的轴被抑制
                bias = vw_norm - 1.0 / 3.0
                factor = 1.0 + alpha * bias  # [S,3]
                abs_grad_x = abs_grad_x * factor[:, 0]
                abs_grad_y = abs_grad_y * factor[:, 1]
                abs_grad_z = abs_grad_z * factor[:, 2]

        # 仅当该方向格点数 >= 2 且为偶数时才允许二分，否则 gen_children_aniso 会 assert 失败。
        size_cells = self._vox_size_xyz_cells[subdivide_idx]
        allow_x = (size_cells[:, 0] >= 2) & (size_cells[:, 0] % 2 == 0)
        allow_y = (size_cells[:, 1] >= 2) & (size_cells[:, 1] % 2 == 0)
        allow_z = (size_cells[:, 2] >= 2) & (size_cells[:, 2] % 2 == 0)

        # 使用固定梯度阈值（可能被 priority-dir 轻微重加权），不再做分位数或 size 自适应缩放。
        split_x = ((abs_grad_x > thres_x) & allow_x).to(torch.uint8)
        split_y = ((abs_grad_y > thres_y) & allow_y).to(torch.uint8)
        split_z = ((abs_grad_z > thres_z) & allow_z).to(torch.uint8)
        new_mask = split_x | (split_y << 1) | (split_z << 2)
        # 若三个方向都不分，则在允许的方向中选梯度绝对值最大的进行二分
        no_split = (new_mask == 0)
        if no_split.any():
            abs_grad = torch.stack([abs_grad_x, abs_grad_y, abs_grad_z], dim=1)
            allow = torch.stack([allow_x, allow_y, allow_z], dim=1)
            abs_grad_safe = torch.where(allow, abs_grad, torch.full_like(abs_grad, -1.0))
            max_dim = abs_grad_safe.argmax(dim=1)
            bit_val = torch.tensor([0b001, 0b010, 0b100], dtype=torch.uint8, device=new_mask.device)
            fallback_bits = bit_val[max_dim[no_split]]
            chosen_ok = (max_dim == 0) & allow_x | (max_dim == 1) & allow_y | (max_dim == 2) & allow_z
            first_allowed = torch.where(allow_x, 0, torch.where(allow_y, 1, 2))
            use_bits = torch.where(chosen_ok[no_split], fallback_bits, bit_val[first_allowed[no_split]])
            new_mask[no_split] = use_bits
        self._split_mask[subdivide_idx, 0] = new_mask

    @torch.no_grad()
    def subdividing(self, subdivide_mask):
        '''
        Prune sparse voxels. The grid points are updated accordingly.

        Input:
            @subdivide_mask  [N] Mask indicating the voxels to subdivide.
        '''
        # Compute voxel index to keep and to subdivided
        if len(subdivide_mask.shape) == 2:
            assert subdivide_mask.shape[1] == 1
            subdivide_mask = subdivide_mask.squeeze(1)
        assert subdivide_mask.shape == (self.num_voxels, )
        kept_idx = (~subdivide_mask).argwhere().squeeze(1)
        subdivide_idx = subdivide_mask.argwhere().squeeze(1)
        if len(subdivide_idx) == 0:
            return

        # 各向异性：细分前按梯度与阈值更新 _split_mask，使“超过阈值的方向二分、其余不变”
        if hasattr(self, '_split_mask') and self._split_mask is not None:
            from src.config import cfg
            if getattr(cfg.model, 'aniso_force_isotropic_split', False):
                # Ablation mode: keep voxel selection unchanged, but force
                # every selected voxel to isotropic (1,1,1) split.
                self._split_mask[subdivide_idx, 0] = 0b111
            else:
                self.update_aniso_split_mask_from_gradient(
                    subdivide_mask,
                    getattr(cfg.model, 'aniso_grad_thres_x', 0.1),
                    getattr(cfg.model, 'aniso_grad_thres_y', 0.1),
                    getattr(cfg.model, 'aniso_grad_thres_z', 0.1),
                )

        n_subdiv = len(subdivide_idx)
        # Debug: 待细分体素数量 + 不同细分方式的数量与比例
        if hasattr(self, "_split_mask") and self._split_mask is not None:
            masks = self._split_mask[subdivide_idx].reshape(-1).cpu()
            cnt = Counter()
            for m in masks.tolist():
                key = (m & 1, (m >> 1) & 1, (m >> 2) & 1)
                cnt[key] += 1
            parts = [f" {k}: {v} ({100 * v / n_subdiv:.1f}%)" for k, v in sorted(cnt.items())]
            print(f"[SUBDIVIDING] total={n_subdiv} | split types (x,y,z):" + ", ".join(parts))
        else:
            print(f"[SUBDIVIDING] total={n_subdiv} | split types (x,y,z): (1,1,1): {n_subdiv} (100.0%)  [isotropic]")

        old_vox_key = self.vox_key.clone()

        # Subdivide non-trainable per-voxel attributes.
        # If anisotropic voxel sizes are available, use anisotropic subdivision;
        # otherwise fall back to the original isotropic Octree children.
        if hasattr(self, "_vox_size_xyz_cells") and self._vox_size_xyz_cells is not None:
            child_octpath, child_octlevel, child_size_cells, child_split_mask = \
                octree_utils.gen_children_aniso(
                    self.octpath[subdivide_idx],
                    self._vox_size_xyz_cells[subdivide_idx],
                    self._split_mask[subdivide_idx],
                )

            # Debug: 检查各向异性细分后子体素是否仍然严格位于父体素内部（在虚拟 finest grid 上）。
            # 如果父体素/子体素的 (octpath, size_xyz_cells) 不匹配，就可能导致后续 CUDA 越界。
            if torch.is_grad_enabled() is False:
                try:
                    with torch.no_grad():
                        # 父体素最小角 ijk（虚拟 finest grid）
                        parent_oct = self.octpath[subdivide_idx].reshape(-1, 1)
                        virtual_level = torch.full_like(parent_oct, octree_utils.MAX_NUM_LEVELS, dtype=torch.int8)
                        parent_min_ijk = anisvr_cuda.utils.octpath_2_ijk(parent_oct, virtual_level)  # [S,3]
                        parent_size = self._vox_size_xyz_cells[subdivide_idx].reshape(-1, 3).to(torch.int64)
                        parent_max_ijk = parent_min_ijk + parent_size

                        # 子体素最小角 ijk 与尺寸
                        child_min_ijk = anisvr_cuda.utils.octpath_2_ijk(
                            child_octpath.reshape(-1, 1),
                            torch.full_like(child_octpath.reshape(-1, 1), octree_utils.MAX_NUM_LEVELS, dtype=torch.int8),
                        )  # [M,3]
                        child_size = child_size_cells.reshape(-1, 3).to(torch.int64)
                        child_max_ijk = child_min_ijk + child_size

                        # 根据父索引展开父范围到子（按 n_children_per 重复），以做逐子检查。
                        n_children_per, _valid = octree_utils.aniso_child_count_and_valid_mask(
                            self._split_mask[subdivide_idx, 0], device=self.octpath.device)
                        parent_min_e = parent_min_ijk.repeat_interleave(n_children_per, dim=0)
                        parent_max_e = parent_max_ijk.repeat_interleave(n_children_per, dim=0)

                        # 子最小角 < 父最小角 或 子最大角 > 父最大角 的都是“越界子体素”
                        below_min = (child_min_ijk < parent_min_e).any(dim=1)
                        above_max = (child_max_ijk > parent_max_e).any(dim=1)
                        bad_mask = below_min | above_max
                        if bad_mask.any():
                            bad_idx = bad_mask.nonzero(as_tuple=False).squeeze(1)
                            bad_idx = bad_idx[:8]
                            print("[SVAdaptive.subdividing][DEBUG] aniso child voxel outside parent bounds in virtual grid")
                            print(f"  num_bad_children={int(bad_mask.sum())}, show_first={len(bad_idx)}")
                            print("  sample_child_indices:", bad_idx.tolist())
                            print("  sample_child_octpath:", child_octpath[bad_idx].view(-1).tolist())
                            print("  sample_child_min_ijk:", child_min_ijk[bad_idx].tolist())
                            print("  sample_child_size_cells:", child_size[bad_idx].tolist())
                            print("  sample_child_max_ijk:", child_max_ijk[bad_idx].tolist())
                            # 同时打印对应父体素信息
                            # 通过前缀和还原每个子属于哪个父：这里用 repeat_interleave 已经对齐
                            print("  sample_parent_min_ijk:", parent_min_e[bad_idx].tolist())
                            print("  sample_parent_max_ijk:", parent_max_e[bad_idx].tolist())
                except Exception as e:
                    # debug 块不应影响训练流程，异常时静默略过
                    print(f"[SVAdaptive.subdividing][DEBUG] aniso child containment check failed with exception: {e}")

            special_subdiv = dict(
                octpath=child_octpath,
                octlevel=child_octlevel,
                _split_mask=child_split_mask,
            )
            n_children_per, aniso_valid_8 = octree_utils.aniso_child_count_and_valid_mask(
                self._split_mask[subdivide_idx], device=self.octpath.device)
        else:
            octpath, octlevel = octree_utils.gen_children(
                self.octpath[subdivide_idx],
                self.octlevel[subdivide_idx])
            special_subdiv = dict(
                octpath=octpath,
                octlevel=octlevel,
            )
            n_children_per = None
            aniso_valid_8 = None

        for name in self.per_voxel_attr_lst:
            ori_attr = getattr(self, name)
            if ori_attr is None:
                continue
            if name in special_subdiv:
                subdiv_attr = special_subdiv.pop(name)
            else:
                if name == '_subdiv_priority_xyz':
                    # 子体素方向优先级置零，下一轮 adapt 会重新从 dL_dgeos 累积
                    n_child = n_children_per.sum().item() if n_children_per is not None else (8 * len(subdivide_idx))
                    subdiv_attr = torch.zeros((n_child, 3), dtype=torch.float32, device=ori_attr.device)
                elif n_children_per is not None:
                    subdiv_attr = ori_attr[subdivide_idx].repeat_interleave(n_children_per, dim=0)
                else:
                    subdiv_attr = ori_attr[subdivide_idx].repeat_interleave(8, dim=0)
            new_attr = mask_cat_perm(
                ori_attr,
                kept_idx=kept_idx,
                cat_tensor=subdiv_attr)
            setattr(self, name, new_attr)
            if name == '_subdiv_p' and ori_attr.grad is not None:
                self._subdiv_p.grad = mask_cat_perm(
                    ori_attr.grad,
                    kept_idx=kept_idx,
                    cat_tensor=subdiv_attr)
                self._subdiv_p.requires_grad_()
            del ori_attr, subdiv_attr

        assert len(special_subdiv) == 0
        torch.cuda.empty_cache()

        # 必须在 grid_pts 前更新 _vox_size_xyz_cells，否则 _check_derived_voxel_attr 中 octpath 与 _vox_size_xyz_cells 长度不一致
        if hasattr(self, "_vox_size_xyz_cells") and self._vox_size_xyz_cells is not None:
            if 'child_size_cells' in locals():
                self._vox_size_xyz_cells = mask_cat_perm(
                    self._vox_size_xyz_cells,
                    kept_idx=kept_idx,
                    cat_tensor=child_size_cells,
                )
            else:
                parent_size = self._vox_size_xyz_cells[subdivide_idx]
                child_size_iso = (parent_size // 2).repeat_interleave(8, dim=0)
                self._vox_size_xyz_cells = mask_cat_perm(
                    self._vox_size_xyz_cells,
                    kept_idx=kept_idx,
                    cat_tensor=child_size_iso,
                )

        # Subdivide trainable per-voxel parameters.
        for name in self.per_voxel_param_lst:
            ori_param = getattr(self, name).detach()

            if n_children_per is not None:
                subdiv_param = ori_param[subdivide_idx].repeat_interleave(n_children_per, dim=0)
            else:
                subdiv_param = ori_param[subdivide_idx].repeat_interleave(8, dim=0)
            new_param = mask_cat_perm(
                ori_param,
                kept_idx=kept_idx,
                cat_tensor=subdiv_param).requires_grad_()
            setattr(self, name, new_param)
            del ori_param, subdiv_param, new_param
        torch.cuda.empty_cache()

        # Subdivide grid points parameters (on voxel corners).
        for name in self.grid_pts_param_lst:
            ori_grid_pts = getattr(self, name).detach()

            # Update parameter
            ori_vox_grid_pts_val = ori_grid_pts[old_vox_key]
            interp_8n = subdivide_by_interp(ori_vox_grid_pts_val[subdivide_idx])
            if aniso_valid_8 is not None:
                # 各向异性：只保留实际存在的 M 个子节点对应的插值结果
                valid_flat = aniso_valid_8.view(-1)
                subdiv_vox_grid_pts_val = interp_8n[valid_flat]
            else:
                subdiv_vox_grid_pts_val = interp_8n
            new_vox_val = mask_cat_perm(
                ori_vox_grid_pts_val,
                kept_idx=kept_idx,
                cat_tensor=subdiv_vox_grid_pts_val)
            del ori_grid_pts, ori_vox_grid_pts_val, subdiv_vox_grid_pts_val

            new_param = agg_voxel_into_grid_pts(
                self.num_grid_pts,  # It's the updated one
                self.vox_key,
                new_vox_val).cuda().requires_grad_()
            setattr(self, name, new_param)
            del new_vox_val, new_param
        torch.cuda.empty_cache()

    @torch.no_grad()
    def sh_degree_add1(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @torch.no_grad()
    def compute_training_stat(self, camera_lst):
        '''
        Compute the following statistic of each voxel from the given cameras.
        1. max_w:             the maximum blending weight.
        2. min_samp_interval: the minimum sampling interval (inverse of maximum sampling rate).
        3. view_cnt:          number of cameras with non-zero blending weight.

        Input:
            @camera_lst    [Camera, ...] A list of cameras.
        '''
        self.freeze_vox_geo()
        max_w = torch.zeros([self.num_voxels, 1], dtype=torch.float32, device="cuda")
        min_samp_interval = torch.full([self.num_voxels, 1], 1e30, dtype=torch.float32, device="cuda")
        view_cnt = torch.zeros([self.num_voxels, 1], dtype=torch.float32, device="cuda")
        # View-aware: 累积每个体素被看到时相机视线在 x/y/z 方向上的绝对分量
        view_axis = torch.zeros([self.num_voxels, 3], dtype=torch.float32, device="cuda")
        for camera in camera_lst:
            max_w_i = self.render(camera, color_mode='dontcare', track_max_w=True)['max_w']
            max_w = torch.maximum(max_w, max_w_i)

            vis_idx = (max_w_i > 0).squeeze().argwhere().squeeze()
            zdist = ((self.vox_center[vis_idx] - camera.position) * camera.lookat).sum(-1, keepdims=True)
            samp_interval = zdist * camera.pix_size
            min_samp_interval[vis_idx] = torch.minimum(min_samp_interval[vis_idx], samp_interval)

            view_cnt[vis_idx] += 1

            # 累积该相机视线方向在各轴上的绝对分量（统一用 camera.lookat 近似）
            # 只在 view-aware 开关打开时才有后续使用
            from src.config import cfg
            if getattr(cfg.model, 'aniso_use_view_aware', False):
                dir_abs = camera.lookat / (camera.lookat.norm() + 1e-8)
                dir_abs = dir_abs.abs().reshape(1, 3)  # [1,3]
                view_axis[vis_idx] += dir_abs

        stat_pkg = {
            'max_w': max_w,
            'min_samp_interval': min_samp_interval,
            'view_cnt': view_cnt,
        }
        # 归一化得到 per-voxel、per-axis 的平均 |viewdir|，供各向异性细分时使用
        if getattr(cfg.model, 'aniso_use_view_aware', False):
            valid = (view_cnt.squeeze(1) > 0)
            if valid.any():
                view_axis[valid] = view_axis[valid] / view_cnt[valid]
            self._view_axis_weight = view_axis

        self.unfreeze_vox_geo()
        return stat_pkg


# Some helpful functions
def mask_cat_perm(tensor, kept_idx=None, cat_tensor=None, perm=None):
    '''
    Perform tensor masking, concatenation, and permutation.
    '''
    if kept_idx is None and cat_tensor is None and perm is None:
        raise Exception("No op for mask_cat_perm??")
    device = tensor.device
    if kept_idx is not None:
        tensor = tensor[kept_idx.to(device)]
    if cat_tensor is not None:
        tensor = torch.cat([tensor, cat_tensor.to(device)])
    if perm is not None:
        assert len(perm) == len(tensor)
        tensor = tensor[perm.to(device)]
    return tensor.contiguous()

def agg_voxel_into_grid_pts(num_grid_pts, vox_key, vox_val, reduce='mean'):
    '''
    Aggregate per-voxel data into their eight grid points.
    Input:
        @num_grid_pts  Number of final grid points.
        @vox_key       [N, 8] Index to the eight grid points of each voxel.
        @vox_val       [N, 8, *] Data of the eight grid points of each voxel.
    Output:
        @new_param     [num_grid_pts, *] Grid points data aggregated from vox_val.
    '''
    ch = vox_val.shape[2:]
    device = vox_val.device
    vox_key = vox_key.to(device)
    new_param = torch.zeros([num_grid_pts, *ch], dtype=torch.float32, device=device)
    new_param.index_reduce_(
        dim=0,
        index=vox_key.flatten(),
        source=vox_val.flatten(0,1),
        reduce=reduce,
        include_self=False)
    # Equivalent implementation by old API
    # new_param /= vox_key.flatten().bincount(minlength=num_grid_pts).unsqueeze(-1)
    # new_param.nan_to_num_()
    return new_param.contiguous()

def subdivide_by_interp(vox_val):
    '''
    Subdivide grid point data by trilinear interpolation.
    The subdivided children order is the same as those from `_subdivide_attr` and `gen_children`.
    Input:
        @vox_val       [N, 8, *] Data of the eight grid points of each voxel.
    Output:
        @new_vox_val   [8N, 8, *] Data of the eight grid points of the subdivided voxel.
    '''
    vox_val = vox_val.contiguous()
    main_idx = torch.arange(8, dtype=torch.int64, device=vox_val.device)
    new_vox_val = torch.zeros([len(vox_val), 8, *vox_val.shape[1:]], device=vox_val.device)
    new_vox_val[:, main_idx, main_idx] = vox_val
    new_vox_val[:, main_idx, main_idx^0b001] = 0.5 * (vox_val + vox_val[:, main_idx^0b001])
    new_vox_val[:, main_idx, main_idx^0b010] = 0.5 * (vox_val + vox_val[:, main_idx^0b010])
    new_vox_val[:, main_idx, main_idx^0b100] = 0.5 * (vox_val + vox_val[:, main_idx^0b100])
    new_vox_val[:, main_idx, main_idx^0b011] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b001] + \
        vox_val[:, main_idx^0b010] + \
        vox_val[:, main_idx^0b011]
    )
    new_vox_val[:, main_idx, main_idx^0b101] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b001] + \
        vox_val[:, main_idx^0b100] + \
        vox_val[:, main_idx^0b101]
    )
    new_vox_val[:, main_idx, main_idx^0b110] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b010] + \
        vox_val[:, main_idx^0b100] + \
        vox_val[:, main_idx^0b110]
    )
    new_vox_val[:, main_idx, main_idx^0b111] = vox_val.mean(1, keepdim=True)

    new_vox_val = new_vox_val.reshape(len(vox_val)*8, *vox_val.shape[1:])
    return new_vox_val.contiguous()
