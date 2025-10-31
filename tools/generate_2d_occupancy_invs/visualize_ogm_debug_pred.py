# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd
from collections import Counter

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
        description="Collect GT INFOs for the whole invs Occupancy Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    parser.add_argument(
        "--occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_2d_occ_v0.0.4/invs_occ_val", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_2d_v0.0.4_val_vis", help=""
    )
    parser.add_argument(
        "--save_video_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_2d_v0.0.4_val_vis_video", help=""
    )
    parser.add_argument( # 0b8ac9e8-3c9f-4155-9a96-2dd3b4c0e017 which is used for OGM video visualization is from train set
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


# camera functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
from scipy.spatial.transform import Rotation as R

def get_l2c_matrix(line_content):
    """"""
    rotation = np.array([float(line_content[4]), float(line_content[5]),
                         float(line_content[6]), float(line_content[7])])
    translation = np.array([float(line_content[1]), float(line_content[2]),
                            float(line_content[3])])
    # x,y,z,w format
    rotation_mat = R.from_quat(rotation).as_matrix()
    extrinsic = np.eye(4) # homogeneous representation
    extrinsic[0:3, 0:3] = rotation_mat.T
    extrinsic[3, 0:3] = translation
    l2c = np.linalg.inv(extrinsic)
    return l2c


def get_k_matrix(line_content):
    """"""
    intrinsic = [[float(line_content[1]), float(line_content[2]), float(line_content[3])],
                 [float(line_content[4]), float(line_content[5]), float(line_content[6])],
                 [float(line_content[7]), float(line_content[8]), float(line_content[9])]]
    intrinsic = np.array(intrinsic)
    return intrinsic


def get_d_matrix(line_content):
    """"""
    distortion = [float(line_content[1]), float(line_content[2]),
                  float(line_content[3]), float(line_content[4]),
                  float(line_content[5])]
    distortion = np.array(distortion)
    return distortion


def read_calib(calib_path, cam_types):
    """"""
    cam_calib_infos = dict(
        [(cam_type, dict()) for cam_type in cam_types])
    with open(calib_path, 'r') as f:
        for i, line in enumerate(f):
            line_content = line.split()
            # print(line_content)
            if len(line_content) > 0:
                if line_content[0].startswith("calib_") and line_content[0].endswith("_to_velodyne32:"):
                    cam_type = line_content[0].split("_")[1]
                    # print(cam_type)
                    if cam_type in cam_types:
                        l2c = get_l2c_matrix(line_content)
                        cam_calib_infos[cam_type]["l2c"] = l2c # 4x4 numpy.array
                elif line_content[0].endswith("_D:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["distortion"] = get_d_matrix(line_content)
                elif line_content[0].endswith("_K:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["intrinsic"] = get_k_matrix(line_content)
                elif line_content[0].endswith("_image_width:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["width"] = int(line_content[1])
                elif line_content[0].endswith("_image_height:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["height"] = int(line_content[1])
                elif line_content[0].endswith("_image_scale:"):
                    cam_type = line_content[0].split("_")[0]
                    if cam_type in cam_types:
                        cam_calib_infos[cam_type]["scale"] = float(line_content[1])
    return cam_calib_infos


def get_3d_box_corner(x, y, z, l, w, h, theta):
    # upright box
    upper_left_0 = np.array((-l/2, w/2, h/2))
    upper_right_0 = np.array((l/2, w/2, h/2))
    lower_right_0 = np.array((l/2, -w/2, h/2))
    lower_left_0 = np.array((-l/2, -w/2, h/2))
    upper_left_1 = np.array((-l/2, w/2, -h/2))
    upper_right_1 = np.array((l/2, w/2, -h/2))
    lower_right_1 = np.array((l/2, -w/2, -h/2))
    lower_left_1 = np.array((-l/2, -w/2, -h/2))
    unit = np.stack([upper_left_0, upper_right_0, lower_right_0, lower_left_0,
                     upper_left_1, upper_right_1, lower_right_1, lower_left_1])
    # get rotation matrix
    cosval = np.cos(theta)
    sinval = np.sin(theta)
    r = np.array([[cosval, -sinval, 0],
                  [sinval, cosval, 0],
                  [0, 0, 1]])
    # rotate
    rbox = np.matmul(r, np.transpose(unit))
    rbox = np.transpose(rbox)
    # translate
    rtbox = rbox + np.array([x, y, z])
    return rtbox


def cart2homo_3d(xyz: np.ndarray) -> np.ndarray:
    """Convert cartesian coordinates to homogeneous coordinates.

    Args:
        xyz: The point cloud coordinates array.

    Returns:
        The point cloud homogeneous coordinates.

    """
    assert (xyz.shape[1] == 3), "The second dimension of the point cloud should be 3!"
    
    xyz1 = np.ones((xyz.shape[0], 4))
    xyz1[:, :-1] = xyz
    
    return xyz1


def homo2cart_3d(xyz1: np.ndarray) -> np.ndarray:
    """Convert homogeneous coordinates to cartesian coordinates.

    Args:
        xyz1: The point cloud coordinates array.

    Returns:
        The point cloud cartesian coordinates.

    """
    assert (xyz1.shape[1] == 4), "The second dimension of the point cloud should be 4!"
    
    xyz = xyz1[:, :-1] # only true xyz1 format

    return xyz


def transform_extrinsic(xyz, extrinsic):
    xyz1 = cart2homo_3d(xyz)
    transformed_xyz1 = np.dot(xyz1, extrinsic)
    transformed_xyz = homo2cart_3d(transformed_xyz1)
    return transformed_xyz


def transform_intrinsic(xyz, intrinsic):
    """ transformation from camera coordinates to pixel coordinates
    xyz: [N, 3]
    """
    xy_pxl = np.dot(intrinsic, xyz.T).T
    # [N, 2] from homogeneous coordinates to normal pixel coordinates
    xy_pxl = np.array([x / x[2] for x in xy_pxl])[:, :2]
    xy_pxl = np.around(xy_pxl).astype(int)
    return xy_pxl


def visualize_3d_vision(moment_dir, meta, cam_calib_infos, gt):
    """"""
    # resolution of all cams are (1080, 1920, 3)
    cam_types = [
        'obstacle',
        'narrow',
        'wide', # corresponding image is not download or not exist?
        'left-fisheye',
        'right-fisheye',
        'spherical-left-backward',
        'spherical-right-backward',
    ]
    cam_type_map = {
        "bbox2d_left_forward"  : "obstacle", # c1
        "bbox2d_front_fisheye" : "wide", # c2
        "bbox2d_right_forward" : "narrow", # c3
        "bbox2d_left_backward" : "spherical-left-backward", # c4
        "bbox2d_left_fisheye"  : "left-fisheye", # c5
        "bbox2d_right_backward": "spherical-right-backward", # c6
        "bbox2d_right_fisheye" : "right-fisheye", # c7
    }
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 3
    # load images from different cameras
    img_dict = dict()
    for cam_type in cam_types:
        sub_img_path = meta["camera_{}".format(cam_type)]
        if sub_img_path == "-1":
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        else:
            img_path = os.path.join(moment_dir, sub_img_path)
            img = cv2.imread(img_path)
        cv2.putText(
            img, cam_type, (int(img.shape[1]/2)-25*7, 25 * 2),
            font, 2, (0,0,255), thickness=thickness)
        img_dict[cam_type] = img
    #---------------------------------------------------------
    n_objs = len(gt['gt_boxes'])
    for i in range(n_objs):
        color = (0, 0, 255)
        for cam_type, mapped_cam_type in cam_type_map.items():
            if len(cam_calib_infos[mapped_cam_type]) == 0:
                continue
            if transform_extrinsic(
                np.array([[gt['gt_boxes'][i][0], gt['gt_boxes'][i][1], gt['gt_boxes'][i][2]]]), 
                cam_calib_infos[mapped_cam_type]["l2c"])[0][2] < 0:
                continue
            corners = get_3d_box_corner(
                gt['gt_boxes'][i][0], gt['gt_boxes'][i][1], gt['gt_boxes'][i][2], 
                gt['gt_boxes'][i][3], gt['gt_boxes'][i][4], gt['gt_boxes'][i][5],
                gt['gt_boxes'][i][-1])
            corners_cam = transform_extrinsic(corners, cam_calib_infos[mapped_cam_type]["l2c"])
            if np.any(corners_cam[:, 2] < 0):
                continue
            corners_pxl = transform_intrinsic(
                corners_cam, cam_calib_infos[mapped_cam_type]["intrinsic"])

            txt = "{}: {}".format(gt["gt_track_ids"][i], gt["gt_names"][i])
            # # txt = f"{box['class']},1.00,{box['cx']:.2f},{box['cy']:.2f},{box['yaw']:.2f},{box['v']:.2f}"
            # cat_size = cv2.getTextSize(txt, font, fontsize, thickness)[0]
            # cv2.rectangle(cat_box, (corners_pxl[4][0], corners_pxl[4][1] + thickness),
            #                 (corners_pxl[4][0] + cat_size[0], corners_pxl[4][1] + cat_size[1] + 2 * thickness), color,
            #                 -1, lineType=cv2.LINE_AA)
            # img = cv2.addWeighted(img, alpha, cat_box, 1 - alpha, 0)
            # cv2.putText(img, txt, (corners_pxl[4][0], corners_pxl[4][1] + cat_size[1] + thickness),
            #             font, fontsize, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
            
            cv2.putText(
                img_dict[mapped_cam_type], txt, 
                (corners_pxl[:4, 0].min(), max(corners_pxl[:4, 1].min() - 10, 0)),
                font, 2, color, thickness=thickness, lineType=cv2.LINE_AA)

            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[0]), tuple(corners_pxl[1]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[1]), tuple(corners_pxl[2]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[2]), tuple(corners_pxl[3]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[3]), tuple(corners_pxl[0]), 
                color, thickness, lineType=cv2.LINE_AA)

            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[4]), tuple(corners_pxl[5]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[5]), tuple(corners_pxl[6]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[6]), tuple(corners_pxl[7]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[7]), tuple(corners_pxl[4]), 
                color, thickness, lineType=cv2.LINE_AA)

            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[0]), tuple(corners_pxl[4]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[1]), tuple(corners_pxl[5]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[2]), tuple(corners_pxl[6]), 
                color, thickness, lineType=cv2.LINE_AA)
            cv2.line(img_dict[mapped_cam_type], tuple(corners_pxl[3]), tuple(corners_pxl[7]), 
                color, thickness, lineType=cv2.LINE_AA)

    row1 = cv2.hconcat([
        img_dict['spherical-left-backward'], img_dict['obstacle'], 
        img_dict['narrow'], img_dict['spherical-right-backward']
        ])
    row2 = cv2.hconcat([
        img_dict['left-fisheye'], img_dict['right-fisheye'],
        img_dict['wide'], np.zeros_like(img_dict['obstacle'])
        ])
    whole_img = cv2.vconcat([row1, row2])
    cv2.putText(
        whole_img, gt['token'].split("/")[1], (int(whole_img.shape[1]/2)-25*15, 25 * 2),
        font, 2, (0,0,255), thickness=thickness)
    return whole_img

# ogm functions
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def render_2d_ogm(bev_occ_path, colors, render_img_path):
    """
    """
    voxel_size = [0.5, 0.5, 0.5]
    # pc_range = [0, -24, -4, 200, 24, 4]
    pc_range = [0, -24, -4, 200, 24, 4]

    # load ogm
    #--------------------------------------------------------
    bev_occ_name = os.path.basename(bev_occ_path)
    # [N, 7], x_index,y_index+cls+vx,vy+min_z,max_z
    fov_voxels = np.load(bev_occ_path)
    # fov_voxels = fov_voxels.astype(float)
    # # print(np.unique(fov_voxels[:, -1]))
    # fov_voxels = fov_voxels[fov_voxels[..., 3] > 0] # 0 here means ignore
    # fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
    # fov_voxels[:, 0] += pc_range[0]
    # fov_voxels[:, 1] += pc_range[1]
    # fov_voxels[:, 2] += pc_range[2]
    print("+" * 70)
    print("--- Render 2D: ", np.unique(fov_voxels[:, 2]))
    
    # generate 2d ogm of the BEV view from 3D occupancy
    #----------------------------------------------------------------------------------
    # [W, H, Z] correspond to X-axis, Y-axis, Z-axis
    W, H, Z = [int((pc_range[i+3]-pc_range[i])/voxel_size[i]) for i in range(3)]
    grid = np.zeros((W, H, fov_voxels.shape[1]-2)) # 0 here means free
    grid[fov_voxels[:, 0].astype(int), 
          fov_voxels[:, 1].astype(int)] = fov_voxels[:, 2:]
    
    render_2d_ogm = np.zeros((H, W, 3), dtype=np.uint8) # 96, 400
    # print("+" * 70)
    for i in range(H):
        for j in range(W):
            if grid[j, i, 0] == 0:
                render_2d_ogm[H-1-i, j] = [255, 255, 255]
            else:
                render_2d_ogm[H-1-i, j] = colors[int(grid[j, i, 0])][:3][::-1]
    cv2.imwrite(render_img_path, render_2d_ogm)
    return
    

def render_ogm(occ_path, mode, colors, render_img_path):
    """"""
    voxel_size = 0.5
    # pc_range = [0, -24, -4, 200, 24, 4]
    pc_range = [0, -24, -4, 200, 24, 4]

    # load ogm
    #--------------------------------------------------------
    occ_name = os.path.basename(occ_path)
    if occ_name == "pred.npy":
        fov_voxels = np.load(occ_path)
        fov_voxels = fov_voxels.astype(float)
    else:
        fov_voxels = np.load(occ_path)
        fov_voxels = fov_voxels.astype(float)
        # print(np.unique(fov_voxels[:, -1]))
        fov_voxels = fov_voxels[fov_voxels[..., 3] > 0]
        fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
        fov_voxels[:, 0] += pc_range[0]
        fov_voxels[:, 1] += pc_range[1]
        fov_voxels[:, 2] += pc_range[2]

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


def process(proc_ordinal, args, moment_ids, moment2gts, colors):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        moment_dir = os.path.join(args.raw_data_dir, moment_id)

        print("--- moment id: {}".format(moment_id))
        
        # initialize save dir of correspondding moment's visualized results
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        if not os.path.exists(save_moment_dir):
            os.makedirs(save_moment_dir)
        
        # Load GTs
        #-------------------------------------------------------------
        gts = moment2gts[moment_id]
        gts = dict([(gt['token'].split("/")[1], gt) for gt in gts])
        
        # load meta info dict
        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        metas = dict()
        for frame_meta in meta:
            metas[frame_meta['lidar_timestamp']] = frame_meta
        
        # resolution of all cams are (1080, 1920, 3)
        cam_types = [
            'obstacle',
            'narrow',
            'wide', # corresponding image is not download or not exist?
            'left-fisheye',
            'right-fisheye',
            'spherical-left-backward',
            'spherical-right-backward',
        ]
        # load calibrate info
        params_txt_path = os.path.join(moment_dir, "params.txt")
        cam_calib_infos = read_calib(params_txt_path, cam_types)
        
            
        # Load OGM GTs
        #-------------------------------------------------------------
        occ_moment_dir = os.path.join(args.occ_dir, moment_id)
        occ_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy"))
        if len(occ_paths) == 0:
            print("INFO: [ {} ]: No OGM GT FIles".format(occ_moment_dir))
            continue
        
        
        # intialize video writer
        #-------------------------------
        fps = 10
        fourcc = cv2.VideoWriter_fourcc('X', 'V', 'I', 'D')
        vis_video_path = os.path.join(args.save_video_dir, "{}_vis.mp4".format(moment_id))
        if os.path.exists(vis_video_path):
            os.remove(vis_video_path)
        vis_writer = cv2.VideoWriter(vis_video_path, fourcc, fps, (1920 * 4, 1080 * 6))
        font = cv2.FONT_HERSHEY_SIMPLEX
        # sort by timestamp
        occ_paths = sorted(occ_paths, 
            key=lambda occ_path: float(os.path.basename(occ_path).split("-")[0]))
        for occ_path in tqdm.tqdm(occ_paths):
            lidar_timestamp = os.path.basename(occ_path).split("-")[0]
            
            # render 2d ogm
            #----------------------------------------------------------------------
            bev_occ_path = os.path.join(
                os.path.dirname(occ_path),
                "{}-NOCOMP_bev_ogm.npy".format(lidar_timestamp))
            if not os.path.exists(bev_occ_path):
                raise Exception("ERROR: [ {} ]: Not Exists ".format(bev_occ_path))
            render_img_path = os.path.join(
                    save_moment_dir, "{}-NOCOMP_2d_ogm.jpg".format(lidar_timestamp))
            if not os.path.exists(render_img_path):
                render_2d_ogm(bev_occ_path, colors, render_img_path)
    
            # load and write into video
            render_2d_ogm_img = cv2.imread(render_img_path)
            
            if render_2d_ogm_img is None:
                raise Exception("ERROR: [ {} ]: Fail to Render!".format(occ_path))
            
            # visualize corresponding camera images
            #----------------------------------------------------------------------
            gt = gts[lidar_timestamp]
            
            vis_img_path = os.path.join(
                save_moment_dir, "{}-NOCOMP_cam.jpg".format(lidar_timestamp))
            if not os.path.exists(vis_img_path):
                vis_img = visualize_3d_vision(
                    moment_dir, metas[lidar_timestamp], cam_calib_infos, gt)
                cv2.imwrite(vis_img_path, vis_img)
            else:
                vis_img = cv2.imread(vis_img_path)
            
            # render ogm
            #-----------------------------------------
            render_ogm_dict = dict()
            for mode in args.modes:
                render_img_path = os.path.join(
                    save_moment_dir, "{}-NOCOMP_{}.jpg".format(lidar_timestamp, mode))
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
            whole_img_path = os.path.join(save_moment_dir, "{}-NOCOMP_vis.jpg".format(lidar_timestamp))
            if not os.path.exists(whole_img_path):
                vis_render_img = cv2.hconcat(vis_render_ogms)
                # print("--- whole_vis_img shape: ", whole_vis_img.shape)
                cv2.putText(
                    vis_render_img, lidar_timestamp, (2560-350, 100), 
                    font, 2, (0,0,255), thickness=3)
                # cv2.putText(
                #     render_2d_ogm_img, lidar_timestamp, (200-20, 10),  # 96, 400
                #     font, 2, (0,0,255), thickness=3)
                
                resized_vis_render_img = cv2.resize(vis_render_img, (vis_img.shape[1], vis_img.shape[0]))
                resized_render_2d_ogm_img = cv2.resize(render_2d_ogm_img, (vis_img.shape[1], vis_img.shape[0]))
                whole_vis_img = cv2.vconcat([vis_img, resized_vis_render_img, resized_render_2d_ogm_img])
                cv2.imwrite(whole_img_path, whole_vis_img)
            else:
                whole_vis_img = cv2.imread(whole_img_path)
            vis_writer.write(whole_vis_img)
        vis_writer.release()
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
            # [230, 230, 250, 255],  # other              white
            [192, 192, 192, 255],  # other
            
            
        ]
    ).astype(np.uint8)
    
    # load gts
    #---------------------------------------------------
    data_split = os.path.basename(args.lidar_gt_pkl_path).split("_")[1]
    with open(args.lidar_gt_pkl_path, "rb") as f:
        gts = pickle.load(f)
    print("--- number of gt elements(lidar frame): {}".format(len(gts)))
    occ_moment_ids = os.listdir(args.occ_dir)
    print("--- number of occ moment ids: {}".format(len(occ_moment_ids)))
    # refactor into moment level
    moment2gts = dict()
    for gt in tqdm.tqdm(gts):
        moment_id, timestamp = gt['token'].split("/")
        if moment_id not in occ_moment_ids:
            continue
        if moment_id not in moment2gts:
            moment2gts[moment_id] = [gt]
        else:
            moment2gts[moment_id].append(gt)
    # sort each gt sequence by timestamp
    for moment_id in moment2gts:
        moment2gts[moment_id] = sorted(
            moment2gts[moment_id], 
            key=lambda gt: float(gt['token'].split("/")[1]))
    print("--- number of moments with gts and occ: {}".format(len(moment2gts)))

    moment_lens = [len(moment2gts[m]) for m in moment2gts]
    statistics = Counter(moment_lens)
    print("--- statistics of moment's lengths' frequency: ")
    print(statistics)
    print("\n")
    
    moment_ids = list(moment2gts.keys())
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids in split {}: {}".format(data_split, len(moment_ids)))
    
    # moment_ids = ["f8958ed5-2899-4693-a315-6c780afff155"]
    moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]
    
    # initialize save dir
    #---------------------------------------
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    if not os.path.exists(args.save_video_dir):
        os.makedirs(args.save_video_dir)
        
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split][::-1]
        else:
            moment_ids_split = moment_ids[i*split:][::-1]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split, moment2gts, colors))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(moment_ids_split)} moments")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
