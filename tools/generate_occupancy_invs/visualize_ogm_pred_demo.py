# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd

os.environ["QT_QPA_PLATFORM"] = "offscreen"

# The following 3 lines must be before doing anything with mayavi (even importing)
from xvfbwrapper import Xvfb
# vdisplay = Xvfb(width=1920, height=1080)
vdisplay = Xvfb(width=2560, height=1440)
vdisplay.start()

# import setting for mayavi
from mayavi import mlab
mlab.options.offscreen = True
print("Set mlab.options.offscreen={}".format(mlab.options.offscreen))
                    
import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Collect GT INFOs for the whole Rbs(chenchao) Occupancy Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    parser.add_argument(
        "--occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_occ_v0.0.4", help=""
    )
    parser.add_argument(
        "--pred_occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/visual_dirs/invs_v0.0.4_visual_dir", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_occ_v0.0.4_vis_pred", help=""
    )
    parser.add_argument(
        "--save_video_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_occ_v0.0.4_vis_pred_video", help=""
    )
    parser.add_argument(
        "--lidar_gt_pkl_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/dataset/invs_v1.0/infos_val_veh_invs_v1.0_02sweeps_withvelo_filter_True.pkl", help=""
    )
    
    parser.add_argument(
        "--modes", type=str, nargs="+", default=['fv', 'bev'], help=""
    )
    
    # multi_processing
    #---------------------------------------------------------------------------------
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    return parser.parse_args()


# ogm functions
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def render_ogm(occ_path, mode, colors, render_img_path):
    """"""
    voxel_size = 0.5
    # pc_range = [0, -24, -4, 200, 24, 4]
    pc_range = [0, -24, -4, 200, 24, 4]

    # # load ogm
    # #--------------------------------------------------------
    # fov_voxels = np.load(occ_path)
    # fov_voxels = fov_voxels.astype(float)
    # # print(np.unique(fov_voxels[:, -1]))
    # fov_voxels = fov_voxels[fov_voxels[..., 3] > 0]
    # fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
    # fov_voxels[:, 0] += pc_range[0]
    # fov_voxels[:, 1] += pc_range[1]
    # fov_voxels[:, 2] += pc_range[2]
    
    fov_voxels = np.load(occ_path)
    fov_voxels = fov_voxels.astype(float)

    # visualize
    #---------------------------------------------------------------
    # voxel_size = voxel_sizes[0]
    figure = mlab.figure(size=(2560, 1440), bgcolor=(1, 1, 1))
    plt_plot_fov = mlab.points3d(
        fov_voxels[:, 0],
        fov_voxels[:, 1],
        fov_voxels[:, 2],
        fov_voxels[:, 3],
        colormap="viridis",
        # scale_factor=0.95,
        scale_factor=voxel_size - 0.05*voxel_size,
        mode="cube",
        opacity=1.0,
        vmin=0,
        vmax=len(colors)-1,
    )
    plt_plot_fov.glyph.scale_mode = "scale_by_vector"
    plt_plot_fov.module_manager.scalar_lut_manager.lut.table = colors
    
    # draw ego-car
    #---------------------------------------------------------------------
    # RGBA formmat
    ego_colors = np.array(
        [
            [0, 0, 0, 255],
            [0, 0, 0, 255],  # other              white   
        ]
    ).astype(np.uint8)
    mark_points = [[0., 0., 0., 1]]
    for x in [pc_range[0], 0., pc_range[3]]:
        for y in np.arange(pc_range[1], pc_range[4], voxel_size):
            point = [x, y, 0., 1]
            mark_points.append(point)
    for y in [pc_range[1], pc_range[4]]:
        for x in np.arange(pc_range[0], pc_range[3], voxel_size):
            point = [x, y, 0., 1]
            mark_points.append(point)
    mark_points = np.array(mark_points)
    plt_plot_fov = mlab.points3d(
        mark_points[:, 0],
        mark_points[:, 1],
        mark_points[:, 2],
        mark_points[:, 3],
        colormap="viridis",
        # scale_factor=0.95,
        scale_factor=voxel_size,
        mode="cube",
        opacity=1.0,
        vmin=0,
        vmax=len(ego_colors)-1,
    )
    plt_plot_fov.glyph.scale_mode = "scale_by_vector"
    plt_plot_fov.module_manager.scalar_lut_manager.lut.table = ego_colors
    
    # render
    if mode == "bev":
        scene = figure.scene
        scene.camera.position = [ 100.75131739,  0.78265103, 93.21378558]
        scene.camera.focal_point = [ 100.75131739,  0.78265103, 92.21378558]
        scene.camera.view_angle = 60.0
        scene.camera.view_up = [0., 1., 0.]
        scene.camera.clipping_range = [0.01, 10000.]
        scene.camera.compute_view_plane_normal()
        scene.render()
    elif mode == "fv":
        scene = figure.scene
        scene.camera.position = [  -1.75131739, 0.0,  11.71378558]
        scene.camera.focal_point = [  -0.75131739, 0.0,  11.21378558]
        scene.camera.view_angle = 60.0
        scene.camera.view_up = [0.0, 0.0, 1.0]
        scene.camera.clipping_range = [0.01, 10000.]
        scene.camera.compute_view_plane_normal()
        scene.render()
    else:
        raise Exception("ERROR: [ {} ]: Novalid Mode!".format(mode))
        
    
    # save rendered image
    mlab.savefig(render_img_path)
    # Close the figure
    mlab.close(figure)
    return


def process(proc_ordinal, args, frame_names, colors):
    """"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for frame_name in tqdm.tqdm(frame_names):
            
        # Load OGM GTs
        #-------------------------------------------------------------
        occ_path = os.path.join(args.pred_occ_dir, frame_name, "pred.npy")
        if not os.path.exists(occ_path):
            raise Exception("ERROR: [ {} ]: Not Exist!".format(occ_path))
        
        lidar_timestamp = frame_name.split("-")[0]
            
        # render ogm
        #-------------------------------------------------------
        render_ogm_dict = dict()
        for mode in args.modes:
            render_img_path = os.path.join(
                args.save_dir, "{}-NOCOMP_{}.jpg".format(lidar_timestamp, mode))
            if not os.path.exists(render_img_path):
                ##########################################################
                render_ogm(occ_path, mode, colors, render_img_path)
                    
            # load and write into video
            render_img = cv2.imread(render_img_path)
            render_ogm_dict[mode] = render_img
            
        if len(render_ogm_dict) != len(args.modes):
            raise Exception("ERROR: [ {} ]: number of collected ogm is not equal to number of modes!".format(occ_path))
        vis_render_ogms = [render_ogm_dict[mode] for mode in args.modes]
        for render_img in vis_render_ogms:
            if render_img is None or render_img.shape[:2] != (1440, 2560):
                raise Exception("ERROR: [ {} ]: Fail to Render!".format(occ_path))
            
        # visualize
        #----------------------------------------------------------------------------------------------------
        # render ogms
        whole_img_path = os.path.join(args.save_dir, "{}-NOCOMP_vis.jpg".format(lidar_timestamp))
        if not os.path.exists(whole_img_path):
            vis_render_img = cv2.hconcat(vis_render_ogms)
            # print("--- whole_vis_img shape: ", whole_vis_img.shape)
            cv2.putText(
                vis_render_img, lidar_timestamp, (2560-350, 100), 
                font, 2, (0,0,255), thickness=3)
            cv2.imwrite(whole_img_path, vis_render_img)
        exit(-1)
    return

# main functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main(args):
    """"""
    # RGBA formmat
    colors = np.array(
        [
            [0, 0, 0, 255],
            [0, 150, 245, 255],  # vehicle                  blue
            
            [255, 0, 255, 255],  # ground    dark pink
            [230, 230, 250, 255],  # other              white
            
            
        ]
    ).astype(np.uint8)
    
    if not os.path.exists(args.lidar_gt_pkl_path):
        raise Exception("ERROR: [ {} ]: Not Exists!".format(args.lidar_gt_pkl_path))
    split = args.lidar_gt_pkl_path.split("_")[1]
    
    frame_names = os.listdir(args.pred_occ_dir)
    frame_names = sorted(frame_names)
    print("--- number of frame names in split {}: {}".format(split, len(frame_names)))
    
    # initialize save dir
    #---------------------------------------
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(frame_names) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            frame_names_split = frame_names[i*split: (i+1)*split]
        else:
            frame_names_split = frame_names[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, frame_names_split, colors))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(frame_names_split)} frames")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
