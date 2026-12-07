# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
import anisvr_cuda

from src.utils.image_utils import resize_rendering

class SVRenderer:

    def freeze_vox_geo(self):
        '''
        Freeze grid points parameter and pre-gather them to each voxel.
        '''
        with torch.no_grad():
            self.frozen_vox_geo = anisvr_cuda.renderer.GatherGeoParams.apply(
                self.vox_key,
                torch.arange(self.num_voxels, device="cuda"),
                self._geo_grid_pts
            )
        self._geo_grid_pts.requires_grad = False

    def unfreeze_vox_geo(self):
        '''
        Unfreeze grid points parameter.
        '''
        del self.frozen_vox_geo
        self._geo_grid_pts.requires_grad = True

    def vox_fn(self, idx, cam_pos, color_mode=None, viewdir=None):
        '''
        Per-frame voxel property processing. Two important operations:
        1. Gather grid points parameter into each voxel.
        2. Compute view-dependent color of each voxel.

        Input:
            @idx        Indices for active voxel for current frame.
            @cam_pos    Camera position.
        Output:
            @vox_params A dictionary of the pre-process voxel properties.
        '''

        # Gather the density values at the eight corners of each voxel.
        # It defined a trilinear density field.
        # The final tensor are in shape [#vox, 8]
        if hasattr(self, 'frozen_vox_geo'):
            geos = self.frozen_vox_geo
        else:
            geos = anisvr_cuda.renderer.GatherGeoParams.apply(
                self.vox_key,
                idx,
                self._geo_grid_pts
            )
            # 用 loss 对 8 角点密度的梯度（backward 时传入）累积各轴“细分方向优先级”，供各向异性细分使用
            # 整条分支受 config 开关 aniso_use_priority_dir 控制，默认关闭避免额外开销
            from src.config import cfg
            if getattr(cfg.model, 'aniso_use_priority_dir', False) and getattr(self, '_subdiv_priority_xyz', None) is not None:
                geos.register_hook(lambda g: self._accumulate_priority_xyz(g, idx))

        # Compute voxel colors
        if color_mode is None or color_mode == "sh":
            active_sh_degree = self.active_sh_degree
            color_mode = "sh"
        elif color_mode.startswith("sh"):
            active_sh_degree = int(color_mode[2])
            color_mode = "sh"

        if color_mode == "sh":
            rgbs = anisvr_cuda.renderer.SH_eval.apply(
                active_sh_degree,
                idx,
                self.vox_center,
                cam_pos,
                viewdir, # Ignore above two when viewdir is not None
                self.sh0,
                self.shs,
            )
        elif color_mode == "rand":
            rgbs = torch.rand([self.num_voxels, 3], dtype=torch.float32, device="cuda")
        elif color_mode == "dontcare":
            rgbs = torch.empty([self.num_voxels, 3], dtype=torch.float32, device="cuda")
        else:
            raise NotImplementedError

        # Pack everything
        vox_params = {
            'geos': geos,
            'rgbs': rgbs,
            'subdiv_p': self._subdiv_p, # Dummy param to record subdivision priority
        }
        if vox_params['subdiv_p'] is None:
            vox_params['subdiv_p'] = torch.ones([self.num_voxels, 1], device="cuda")

        return vox_params

    @torch.no_grad()
    def _accumulate_priority_xyz(self, dL_dgeos, idx):
        '''
        在 backward 时由 geos 的 hook 调用。
        用 dL_dgeos [L, 8]（与 geos 同形状）按 8 角点顺序算出 x/y/z 方向梯度并累加到 _subdiv_priority_xyz，
        用于各向异性细分时“沿哪一轴更需要细分”的方向信号。
        '''
        if dL_dgeos is None:
            return
        if idx is None or idx.numel() == 0:
            return

        # dL_dgeos 应与 geos 形状一致：[len(idx), 8]
        if dL_dgeos.dim() != 2 or dL_dgeos.shape[1] != 8:
            # 非预期形状时直接跳过，避免维度不匹配导致训练中断
            return

        d = dL_dgeos
        # 与 adaptive 中角点顺序一致：
        # grad_x = 右(4,5,6,7) - 左(0,1,2,3)
        # grad_y = 上(2,3,6,7) - 下(0,1,4,5)
        # grad_z = 前(1,3,5,7) - 后(0,2,4,6)
        gx = (d[:, 4] + d[:, 5] + d[:, 6] + d[:, 7] - d[:, 0] - d[:, 1] - d[:, 2] - d[:, 3]) * 0.25
        gy = (d[:, 2] + d[:, 3] + d[:, 6] + d[:, 7] - d[:, 0] - d[:, 1] - d[:, 4] - d[:, 5]) * 0.25
        gz = (d[:, 1] + d[:, 3] + d[:, 5] + d[:, 7] - d[:, 0] - d[:, 2] - d[:, 4] - d[:, 6]) * 0.25

        dev = self._subdiv_priority_xyz.device
        idx_flat = idx.view(-1).to(dev)
        if idx_flat.numel() != d.shape[0]:
            # 理论上二者长度应吻合；若不一致则放弃本次累积，避免 index_add_ 报错
            return

        delta = torch.stack([gx.abs(), gy.abs(), gz.abs()], dim=1).to(
            device=dev, dtype=self._subdiv_priority_xyz.dtype)
        self._subdiv_priority_xyz.index_add_(0, idx_flat, delta)

    def render(
            self,
            camera,
            color_mode=None,
            track_max_w=False,
            ss=None,
            output_depth=False,
            output_normal=False,
            output_T=False,
            rand_bg=False,
            use_auto_exposure=False,
            **other_opt):

        ###################################
        # Pre-processing
        ###################################
        if ss is None:
            ss = self.ss
        w_src, h_src = camera.image_width, camera.image_height
        w, h = round(w_src * ss), round(h_src * ss)
        w_ss, h_ss = w / w_src, h / h_src
        if ss != 1.0 and 'gt_color' in other_opt:
            other_opt['gt_color'] = resize_rendering(other_opt['gt_color'], size=(h, w))

        n_samp_per_vox = other_opt.pop('n_samp_per_vox', self.n_samp_per_vox)

        ###################################
        # Call low-level rasterization API
        ###################################
        # Debug/安全检查：体素几何是否正常
        vox_centers = self.vox_center
        vox_lengths = self.vox_size_xyz
        if not torch.isfinite(vox_centers).all():
            bad = ~torch.isfinite(vox_centers)
            idx = bad.any(dim=1).nonzero(as_tuple=False).squeeze(1)
            idx = idx[:8]  # 只打印前几个
            print("[SVRenderer.render][DEBUG] vox_centers has NaN/Inf")
            print("  sample_indices:", idx.tolist())
            print("  sample_vox_centers:", vox_centers[idx].tolist())
            assert False, "SVRenderer.render: vox_centers contains NaN/Inf."
        if not torch.isfinite(vox_lengths).all():
            bad = ~torch.isfinite(vox_lengths)
            idx = bad.any(dim=1).nonzero(as_tuple=False).squeeze(1)
            idx = idx[:8]
            print("[SVRenderer.render][DEBUG] vox_lengths has NaN/Inf")
            print("  sample_indices:", idx.tolist())
            print("  sample_vox_lengths:", vox_lengths[idx].tolist())
            assert False, "SVRenderer.render: vox_lengths contains NaN/Inf."
        if not (vox_lengths > 0).all():
            bad = ~(vox_lengths > 0)
            idx = bad.any(dim=1).nonzero(as_tuple=False).squeeze(1)
            idx = idx[:8]
            print("[SVRenderer.render][DEBUG] vox_lengths has non-positive entries")
            print("  sample_indices:", idx.tolist())
            print("  sample_vox_lengths:", vox_lengths[idx].tolist())
            assert False, "SVRenderer.render: vox_lengths has non-positive entries."

        # 进一步限制几何尺寸和中心在场景范围内的合理上界（避免极端大盒体或完全飞出场景的体素）
        # scene_extent 是包围盒的一半边长。
        max_extent = float(self.scene_extent * 2.0)
        if not (vox_lengths <= max_extent).all():
            bad = (vox_lengths > max_extent)
            idx = bad.any(dim=1).nonzero(as_tuple=False).squeeze(1)
            idx = idx[:8]
            print("[SVRenderer.render][DEBUG] vox_lengths too large compared to scene_extent")
            print(f"  scene_extent={float(self.scene_extent)}, max_extent={max_extent}")
            print("  sample_indices:", idx.tolist())
            print("  sample_vox_lengths:", vox_lengths[idx].tolist())
            print("  sample_vox_centers:", vox_centers[idx].tolist())
            assert False, "SVRenderer.render: vox_lengths too large vs scene_extent."

        # 检查体素中心是否越出场景 AABB（允许极小浮点误差的余量）
        try:
            scene_min = self.scene_min
            scene_max = self.scene_max
        except Exception:
            scene_min = None
            scene_max = None
        if scene_min is not None and scene_max is not None:
            eps = float(self.scene_extent) * 1e-4
            below_min = vox_centers < (scene_min - eps)
            above_max = vox_centers > (scene_max + eps)
            out_mask = below_min | above_max
            if out_mask.any():
                idx = out_mask.any(dim=1).nonzero(as_tuple=False).squeeze(1)
                idx = idx[:8]
                print("[SVRenderer.render][DEBUG] voxel centers outside scene AABB")
                print(f"  scene_min={scene_min.tolist()}, scene_max={scene_max.tolist()}, eps={eps}")
                print("  sample_indices:", idx.tolist())
                print("  sample_vox_centers:", vox_centers[idx].tolist())
                print("  sample_vox_lengths:", vox_lengths[idx].tolist())
                # 不立刻 assert，先让 CUDA 报错与这些越界体素信息一起参考

        raster_settings = anisvr_cuda.renderer.RasterSettings(
            color_mode=color_mode,
            n_samp_per_vox=n_samp_per_vox,
            image_width=w,
            image_height=h,
            tanfovx=camera.tanfovx,
            tanfovy=camera.tanfovy,
            cx=camera.cx * w_ss,
            cy=camera.cy * h_ss,
            w2c_matrix=camera.w2c,
            c2w_matrix=camera.c2w,
            bg_color=float(self.white_background),
            near=camera.near,
            need_depth=output_depth,
            need_normal=output_normal,
            track_max_w=track_max_w,
            normal_grad_scale_fw=getattr(self, "normal_grad_scale_fw", True),
            normal_grad_scale_bw=getattr(self, "normal_grad_scale_bw", True),
            **other_opt)
        color, depth, normal, T, max_w = anisvr_cuda.renderer.rasterize_voxels(
            raster_settings,
            self.octpath,
            vox_centers,
            vox_lengths,
            self.vox_fn)

        ###################################
        # Post-processing and pack output
        ###################################
        if rand_bg:
            color = color + T * torch.rand_like(color, requires_grad=False)
        elif not self.white_background and not self.black_background:
            color = color + T * color.mean((1,2), keepdim=True)

        if use_auto_exposure:
            color = camera.auto_exposure_apply(color)

        render_pkg = {
            'color': color,
            'depth': depth if output_depth else None,
            'normal': normal if output_normal else None,
            'T': T if output_T else None,
            'max_w': max_w,
        }

        for k in ['color', 'depth', 'normal', 'T']:
            render_pkg[f'raw_{k}'] = render_pkg[k]

            # Post process super-sampling
            if render_pkg[k] is not None and render_pkg[k].shape[-2:] != (h_src, w_src):
                render_pkg[k] = resize_rendering(render_pkg[k], size=(h_src, w_src))

        # Clip intensity
        render_pkg['color'] = render_pkg['color'].clamp(0, 1)

        return render_pkg
