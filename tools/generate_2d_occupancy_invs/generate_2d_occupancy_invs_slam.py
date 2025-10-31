# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd
import open3d as o3d

import multiprocessing

from collections import Counter
from pypcd import pypcd, pdutil
from mmcv.ops.points_in_boxes import points_in_boxes_cpu

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Refine and Project Lidar GTs of Lane",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_2d_occ_v0.0.1", help=""
    )
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/exterior-perception-cpfs/training_data/innovusion_add_wide/raw_data", help=""
    )
    parser.add_argument(
        "--raw_data_slam_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_slam", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/bev_data_202310/train/small_objects/sm_inv-front_3919", help=""
    )

    #------------------------------------------------
    parser.add_argument(
        "--label_mapping", type=str, default=r"invs.yaml", help=""
    )
    parser.add_argument(
        "--config_path", type=str, default=r"config.yaml", help=""
    )
    parser.add_argument(
        "--to_mesh", action='store_true', default=False, help=""
    )
    parser.add_argument(
        "--with_semantic", action='store_true', default=False, help=""
    )
    parser.add_argument(
        "--whole_scene_to_mesh", action='store_true', default=False, help=""
    )

    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=5, help="number of processing"
    )
    parser.add_argument(
        "--gpu_ids", type=str, default="0", help="GPU ids"
    )
    return parser.parse_args()


# utils functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def read_pcd(path, slam=False):
    """"""
    pc = pypcd.PointCloud.from_path(path)
    if slam:
        points = np.vstack((
            pc.pc_data['x'],
            pc.pc_data['y'],
            pc.pc_data['z'],
            # pc.pc_data['intensity'],
            pc.pc_data['cluster_id'],
            pc.pc_data['label']
        )).T
    else:
        points = np.vstack((
            pc.pc_data['x'],
            pc.pc_data['y'],
            pc.pc_data['z'],
            pc.pc_data['intensity'],
            pc.pc_data['label']
        )).T
    # print("--- set of lidar sensor ids: {}".format(np.unique(points[:, 4])))
    points = points[(points[:, 4] == 26)]

    points = points[:, :4]
    points = points.astype(np.float32)
    return points


def write_pcd(path, points):
    """"""
    points = points.astype(np.float32)
    pc_data = {
        'x': points[:, 0],
        'y': points[:, 1],
        'z': points[:, 2],
        'intensity': np.zeros_like(points[:, 0]),
    }
    pc_df = pd.DataFrame(pc_data)
    pc = pdutil.data_frame_to_point_cloud(pc_df)
    pc.save_pcd(path, 'binary_compressed')
    return


def parse_gt(object_gts):
    """"""
    bboxes_gt = []
    for object_gt in object_gts:
        bbox_gt = [
            object_gt["cx"], object_gt["cy"], object_gt["cz"],
            object_gt["ext_x"], object_gt["ext_y"], object_gt["ext_z"],
            object_gt["yaw"], object_gt["velocity"][0], object_gt["velocity"][1],
            int(object_gt["track_id"])
        ]
        bboxes_gt.append(bbox_gt)
    bboxes_gt = np.array(bboxes_gt)
    return bboxes_gt


def collect_frame_info(
    gt, moment_dir, slam_moment_dir, metas, config, invs_yaml):
    """"""
    lidar_name = "{}-NOCOMP.pcd".format(gt["timestamp"])
    lidar_path = os.path.join(moment_dir, 'lidar_points', lidar_name)
    slam_lidar_path = os.path.join(slam_moment_dir, 'lidar_points_slam', lidar_name)
    if not os.path.exists(slam_lidar_path):
        print("ERROR: [ {} ]: Correspondding SLAM Lidar Point Frame is Not Exist!".format(lidar_path))
        return None, None, None, None, None

    # process gts of dynamic part
    #----------------------------------------------------------
    moment_id = os.path.basename(moment_dir)
    slam_moment_id = os.path.basename(slam_moment_dir)
    assert slam_moment_id == moment_id, \
        "ERROR: Expect {}, but {} from {}".format(moment_id, slam_moment_id, slam_moment_dir)

    # bbox, cls_id, track_id
    #--------------------------------------------------------------------------------
    learning_map = invs_yaml['learning_map']
    gt_cls_ids = []
    valid_indices = []
    for i, object_gt in enumerate(gt["labels"]):
        if object_gt["category"] not in invs_yaml['labels_reverse']: # it is not right to skip dynamic object of VEHICLES class
            print("ERROR: [ {} ]: Invalid Class Names!".format(object_gt["category"]))
            continue
        if object_gt["category"] in ['TRAFFIC_CONE_BUCKET', 'ROAD_BARRIER', 'TRAFFIC_CONE_STICK']:
            print("INFO: [ {} ]: Static Class, Not Process Now!".format(object_gt["category"]))
            continue
        if object_gt["point_cnt_invs"] <= 0:
            continue
        gt_cls_ids.append(invs_yaml['labels_reverse'][object_gt["category"]])
        valid_indices.append(i)
    
    if len(valid_indices) == 0:
        print("ERROR: [ {} ]: Number of Valid Objects is 0!".format(gt["timestamp"]))
        return None, None, None, None, None
    # cx, cy, cz, ext_x, ext_y, ext_z, yaw, vx, vy, track_id
    bboxes_gt = parse_gt([gt["labels"][index] for index in valid_indices])
    # [cx, cy, cz, ext_x, ext_y, ext_z, vx, vy, yaw]
    # bboxes_gt = gt['gt_boxes'].copy()

    gt_cls_ids = np.array(gt_cls_ids, dtype=bboxes_gt.dtype).reshape((-1, 1))
    gt_cls_ids = np.vectorize(learning_map.__getitem__)(gt_cls_ids) # nice usage

    # gt_track_ids = gt['gt_track_ids'].astype(bboxes_gt.dtype).reshape((-1, 1))
    # bboxes_gt = np.hstack(
    #     (bboxes_gt[:, :6], bboxes_gt[:, -1:], gt_cls_ids, gt_track_ids)) # -1 corresponds to yaw
    # bboxes_gt = np.hstack(
    #     (bboxes_gt[:, :6], bboxes_gt[:, -1:], bboxes_gt[:, -3:-1], gt_cls_ids, gt_track_ids)) # -1 corresponds to yaw
    # cx, cy, cz, ext_x, ext_y, ext_z, yaw, vx, vy, cls_id, track_id
    bboxes_gt = np.hstack(
        (bboxes_gt[:, :7], bboxes_gt[:, -3:-1], gt_cls_ids, bboxes_gt[:, -1:])) # -1 corresponds to yaw
    
    # get dynamic part of point clouds with semantic
    #----------------------------------------------------------
    pc = read_pcd(os.path.join(moment_dir, 'lidar_points',
        lidar_name)) # [N, 4], 3 index intensity
    # pc[:,3] = invs_yaml['labels_occ_reverse']['other']
    
    # x,y,z --> x,y,z-z_dim/2, buttom center
    ########################################################
    bboxes_gt[:, 2] -= bboxes_gt[:, 5] / 2
    # scale bbox to reduce FN
    # bboxes_gt[:, 3] *= 2.0
    # bboxes_gt[:, 4] *= 1.5
    # bboxes_gt[:, 5] *= 1.1
    # [1, N, M] <-- [1, N, 3], [1, M, 7]
    points_in_boxes = points_in_boxes_cpu(
        torch.from_numpy(pc[:, :3][np.newaxis, :, :]),
        torch.from_numpy(bboxes_gt[:, :7][np.newaxis, :, :]))
    # cut dynamic object's point cloud
    object_points_list = []
    indices = []
    for j in range(points_in_boxes.shape[-1]):
        object_points_mask = points_in_boxes[0][:,j].bool()
        object_points = pc[object_points_mask] # [N1, 4], 3 index intensity
        if len(object_points) == 0:
            continue
        
        semantics = np.ones_like(object_points[:,0:1]) * bboxes_gt[j, -2]
        object_points_semantic = np.concatenate([object_points[:, :3], semantics], axis=1) # [N1, 4], 3 index semantic

        object_points_list.append(object_points_semantic)
        indices.append(j)
    bboxes_gt = bboxes_gt[indices]

    # get semantic of ground in static part
    #--------------------------------------------------------------------------------------------
    pc_static = read_pcd(slam_lidar_path, slam=True) # [N, 4], 3 index semantic
    pc_static[pc_static[:, -1] == 1, -1] = invs_yaml['labels_occ_reverse']['ground']
    pc_static[pc_static[:, -1] == 0, -1] = invs_yaml['labels_occ_reverse']['other']
    # get point mask of the vehicle itself
    ego_range = config['self_range']
    oneself_mask = torch.from_numpy(
        (np.abs(pc_static[:, 0]) > ego_range[0]) |
        (np.abs(pc_static[:, 1]) > ego_range[1]) |
        (np.abs(pc_static[:, 2]) > ego_range[2]))
    # get static scene segment, cut out ego-car self-range
    pc_static = pc_static[oneself_mask]
    
    # pose: vcs --> wcs
    #----------------------------------------------------------------------------------------
    if gt["timestamp"] in metas:
        # pose_path = os.path.join(moment_dir, metas[timestamp]['pose'])
        pose_path = os.path.join(slam_moment_dir, 'ego_pose_slam',
            os.path.basename(metas[gt["timestamp"]]['pose']))
        with open(pose_path) as f:
            line = f.read().strip('\n').split(' ')
        pose = [float(x) for x in line]
        pose = pose[:9]
        # vcs --> wcs
        lidar_ego_pose = {
            'timestamp': gt["timestamp"], 
            'rotation': [pose[8], pose[5], pose[6], pose[7]], # w,x,y,z format for pyquaterionion
            'translation': [pose[2], pose[3], pose[4]]
        }
    else:
        print("ERROR: [ {} ]: Lidar Timestamp is not in Meta!".format(
            gt["timestamp"]))
        return None, None, None, None, None

    # calib: scs --> vcs
    #--------------------------------------------------------------------
    lidar_calibrated_sensor = {
        'timestamp': gt["timestamp"],
        'translation': [0., 0., 0.], 
        'rotation': [1., 0., 0., 0.], # w,x,y,z format for pyquaterioion
        'camera_intrinsic': []
    }
    return bboxes_gt, object_points_list, pc_static, lidar_ego_pose, lidar_calibrated_sensor


def collect_moment_info(
    gts, moment_dir, slam_moment_dir, metas, config, invs_yaml, occ_moment_dir):
    """"""
    dict_list = []
    valid_num = 0
    valid_gts = []
    for gt in gts:
        lidar_name = "{}-NOCOMP.pcd".format(gt["timestamp"])
        lidar_path = os.path.join(moment_dir, 'lidar_points', lidar_name)
        # process gt
        bboxes_gt, object_points_list, pc_static, lidar_ego_pose, lidar_calibrated_sensor = \
            collect_frame_info(gt, moment_dir, slam_moment_dir, metas, config, invs_yaml)
        
        if bboxes_gt is None or object_points_list is None or\
            pc_static is None or lidar_ego_pose is None or lidar_calibrated_sensor is None:
            continue

        if valid_num == 0:
            lidar_ego_pose0 = copy.deepcopy(lidar_ego_pose)
            lidar_calibrated_sensor0 = copy.deepcopy(lidar_calibrated_sensor)

        boxes = bboxes_gt[..., :7]

        ################## coordinate conversion to the same (first) LiDAR coordinate  ##################
        # pc, [N, 3], is point cloud of static object
        lidar_pc = lidar_to_world_to_lidar(pc_static.copy(),
            lidar_calibrated_sensor.copy(), lidar_ego_pose.copy(),
            lidar_calibrated_sensor0, lidar_ego_pose0)

        lidar_dict = {"object_tokens": bboxes_gt[..., -1].astype(int).tolist(), # -1 mean track id
            "object_points_list": object_points_list, # list of [N, 4], 3 index semantic
            "lidar_pc": lidar_pc.points, # [4, N]
            "lidar_ego_pose": lidar_ego_pose,
            "lidar_calibrated_sensor": lidar_calibrated_sensor,
            "gt_bbox_3d": bboxes_gt[..., :-2], # x, y, buttom_z, x_dim, y_dim, z_dim, yaw, vx, vy
            "converted_object_category": bboxes_gt[..., -2].astype(int).tolist(), # -2 mean cls id
            "pc_file_name": lidar_path}
        dict_list.append(lidar_dict)
        valid_gts.append(gt)

        # save pc with semantic
        pc_scene_with_semantic = np.vstack(object_points_list + [pc_static])
        pc_file_name = os.path.basename(lidar_path)
        pc_save_path = os.path.join(
            occ_moment_dir, "{}.npy".format(pc_file_name[:-4]))
        np.save(pc_save_path, pc_scene_with_semantic)

        valid_num += 1   
    assert len(dict_list) == len(valid_gts) == valid_num, \
        "EEROR: [ {} ]: Number of Collected Infos is Not RIght!".format(moment_dir)
    if len(valid_gts) == 0:
        lidar_ego_pose0 = None
        lidar_calibrated_sensor0 = None
    return dict_list, valid_gts, lidar_ego_pose0, lidar_calibrated_sensor0


def generate_2d_ogm(
    fov_voxels, pc_range, voxel_size,
    max_z_thresh=2.5, min_z_thresh=-1.5):
    """
    args:
        fov_voxels: [N, 6], x,y,z,cls,vx,vy
    return:
        array: [N, 5], cls+vx,vy+min_z,max_z
    """
    # fov_voxels = fov_voxels.astype(float)
    # # print(np.unique(fov_voxels[:, -1]))
    fov_voxels = fov_voxels[fov_voxels[..., 3] > 0] # 0 here means ignore
    # fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
    # fov_voxels[:, 0] += pc_range[0]
    # fov_voxels[:, 1] += pc_range[1]
    # fov_voxels[:, 2] += pc_range[2]
    
    # generate 2d ogm of the BEV view from 3D occupancy
    #----------------------------------------------------------------------------------
    # [W, H, Z] correspond to X-axis, Y-axis, Z-axis
    W, H, Z = [int((pc_range[i+3]-pc_range[i])/voxel_size[i]) for i in range(3)]
    voxel = np.zeros((W, H, Z, fov_voxels.shape[1]-3)) # 0 here means free, every voxel contains cls,vx,vy
    voxel[fov_voxels[:, 0].astype(int), 
          fov_voxels[:, 1].astype(int), 
          fov_voxels[:, 2].astype(int)] = fov_voxels[:, 3:]
    
    fov_voxels_bev = np.zeros((W, H, 1+2+2)) # 96, 400, 0 here means free, cls+vx,vy+min_z,max_z
    max_z_voxel_index = int((max_z_thresh-pc_range[2])/voxel_size[2])
    min_z_voxel_index = int((min_z_thresh-pc_range[2])/voxel_size[2])
    for i in range(W):
        for j in range(H):
            indices = np.where((voxel[i, j, :, 0] > 0))[0] # indices of occupied voxels
            indices = indices[(indices <= max_z_voxel_index) & (indices >= min_z_voxel_index)]
            if len(indices) == 0:
                # render_2d_ogm[H-1-i, j] = colors[0][:3][::-1]
                fov_voxels_bev[i, j] = [0, np.nan, np.nan, np.nan, np.nan]
            else:
                fov_voxels_bev[i, j] = [
                    voxel[i, j, indices.max(), 0],
                    voxel[i, j, indices.max(), 1],
                    voxel[i, j, indices.max(), 2],
                    pc_range[2] + (indices.min() + 0.5) * voxel_size[2],
                    pc_range[2] + (indices.max() + 0.5) * voxel_size[2]
                ]
    
    bev_indices = np.stack(np.where((fov_voxels_bev[:, :, 0] > 0))).T # [N, 2]
    bev_attributes = fov_voxels_bev[bev_indices[:,0], bev_indices[:,1]] # [N, 5]
    bev_indices = bev_indices.astype(np.float64)
    bev_indices = np.ascontiguousarray(bev_indices)
    bev_ogm = np.concatenate([
        bev_indices, bev_attributes], axis=1) # [N, 7]
    return bev_ogm

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
import chamfer
from nuscenes.utils.data_classes import LidarPointCloud
from pyquaternion import Quaternion
# from mmcv.ops.points_in_boxes import (points_in_boxes_all, points_in_boxes_cpu,
#                                       points_in_boxes_part)
from scipy.spatial.transform import Rotation
from copy import deepcopy

def run_poisson(pcd, depth, n_threads, min_density=None):
    """"""
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, n_threads=8)
    # Post-process the mesh
    if min_density:
        vertices_to_remove = densities < np.quantile(densities, min_density)
        mesh.remove_vertices_by_mask(vertices_to_remove)
    mesh.compute_vertex_normals()

    return mesh, densities

def create_mesh_from_map(buffer, depth, n_threads, min_density=None, point_cloud_original= None):
    """"""
    if point_cloud_original is None:
        pcd = buffer_to_pointcloud(buffer)
    else:
        pcd = point_cloud_original

    return run_poisson(pcd, depth, n_threads, min_density)

def buffer_to_pointcloud(buffer, compute_normals=False):
    """"""
    pcd = o3d.geometry.PointCloud()
    for cloud in buffer:
        pcd += cloud
    if compute_normals:
        pcd.estimate_normals()

    return pcd

def preprocess_cloud(pcd, max_nn=20, normals=None,):
    """"""
    cloud = deepcopy(pcd)
    if normals:
        params = o3d.geometry.KDTreeSearchParamKNN(max_nn)
        cloud.estimate_normals(params)
        cloud.orient_normals_towards_camera_location()
    return cloud

def preprocess(pcd, config):
    """"""
    return preprocess_cloud(pcd, config['max_nn'], normals=True)

def nn_correspondance(verts1, verts2):
    """ for each vertex in verts2 find the nearest vertex in verts1
    Args:
        nx3 np.array's
    Returns:
        ([indices], [distances])
    """
    import open3d as o3d

    indices = []
    distances = []
    if len(verts1) == 0 or len(verts2) == 0:
        return indices, distances

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts1)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    for vert in verts2:
        _, inds, dist = kdtree.search_knn_vector_3d(vert, 1)
        indices.append(inds[0])
        distances.append(np.sqrt(dist[0]))
    return indices, distances

def lidar_to_world_to_lidar(pc,
    lidar_calibrated_sensor,lidar_ego_pose,
    cam_calibrated_sensor, cam_ego_pose):
    """"""
    pc = LidarPointCloud(pc.T)
    pc.rotate(Quaternion(lidar_calibrated_sensor['rotation']).rotation_matrix) # w, x, y, z format
    pc.translate(np.array(lidar_calibrated_sensor['translation']))
    # print("scs-->vcs: ")
    # print(Quaternion(lidar_calibrated_sensor['rotation']).rotation_matrix)
    # print(np.array(lidar_calibrated_sensor['translation']))


    pc.rotate(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_ego_pose['translation']))
    # print("vcs-->wcs: ")
    # print(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
    # print(np.array(lidar_ego_pose['translation']))

    pc.translate(-np.array(cam_ego_pose['translation']))
    pc.rotate(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T)
    # print("wcs-->v0cs: ")
    # print(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T)
    # print(np.dot(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T,
    #     -np.array(cam_ego_pose['translation'])))

    pc.translate(-np.array(cam_calibrated_sensor['translation']))
    pc.rotate(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T)
    # print("v0cs-->s0cs: ")
    # print(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T)
    # print(np.dot(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T,
    #     -np.array(cam_calibrated_sensor['translation'])))
    return pc


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def process(proc_ordinal, gpu_id, args, config, invs_yaml, moment_ids, moment2gts):
    """"""
    # os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(list(map(str, [gpu_id])))
    print("+" * 70)
    print("--- gpu_id: ", gpu_id)
    # print(os.environ["CUDA_VISIBLE_DEVICES"])
    # device = torch.device('cuda:{}'.format(gpu_id))
    torch.cuda.set_device(gpu_id)
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # generate occupancy gts for every moment
    #------------------------------------------------------------------
    # some settings
    voxel_size = config['voxel_size']
    pc_range = config['pc_range']
    occ_size = config['occ_size']
    for moment_id in tqdm.tqdm(moment_ids):
        # load GTs
        #------------------------------------------------------------
        gts = moment2gts[moment_id]
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        slam_moment_dir = os.path.join(args.raw_data_slam_dir, moment_id)
        print("--- moment id: {}".format(moment_id))
        print("--- number of annotated frames: {}".format(len(gts)))
        num_pcd_files = glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd"))
        print("--- number of all frames: {}".format(len(num_pcd_files)))

        # initialize related dir
        #------------------------------------------------------
        # bbox calib pc pc_seman pose
        occ_moment_dir = os.path.join(args.data_dir, moment_id)
        if not os.path.exists(occ_moment_dir):
            os.makedirs(occ_moment_dir)
        else:
            npy_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP.npy"))
            semantic_npy_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy"))
            if len(npy_paths) != 0 and len(semantic_npy_paths) == len(npy_paths): # todo: check exact number of semantic npy files
                continue
            else:
                shutil.rmtree(occ_moment_dir)
                os.makedirs(occ_moment_dir)

        # load Meta
        #---------------------------------------------------------
        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        metas = dict()
        for frame_meta in meta:
            metas[frame_meta['lidar_timestamp']] = frame_meta
        print("--- number of frame metas: {}".format(len(metas)))
        
        # collect LiDAR sequence
        #-------------------------------------------------------------------------------
        dict_list, valid_gts, lidar_ego_pose0, lidar_calibrated_sensor0 = collect_moment_info(
            gts, moment_dir, slam_moment_dir, metas, config, invs_yaml, occ_moment_dir)
        gts = valid_gts

        if len(dict_list) == 0 or len(valid_gts) == 0 or \
            lidar_ego_pose0 is None or lidar_calibrated_sensor0 is None:
            print("ERROR: [ {} ]: No Valid GT!".format(moment_dir))
            continue
        
        # process infos across the whole moment
        #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        ################## concatenate all static scene segments  ########################
        lidar_pc_list = [lidar_dict['lidar_pc'] for lidar_dict in dict_list]
        lidar_pc = np.concatenate(lidar_pc_list, axis=1).T # [N, 4]

        ################## concatenate all object segments (including non-key frames)  ########################
        object_token2semantic = dict()
        for lidar_dict in dict_list:
            for i,object_token in enumerate(lidar_dict['object_tokens']):
                if object_token not in object_token2semantic and \
                    lidar_dict['object_points_list'][i].shape[0] > 0:
                    object_token2semantic[object_token] = lidar_dict['converted_object_category'][i]
        print("--- object_token2semantic: {}".format(object_token2semantic))
        
        object_points_dict = {}
        for query_object_token in object_token2semantic:
            object_points_dict[query_object_token] = []
            for lidar_dict in dict_list:
                for i, object_token in enumerate(lidar_dict['object_tokens']):
                    if query_object_token == object_token:
                        object_points = lidar_dict['object_points_list'][i]
                        if object_points.shape[0] > 0:
                            object_points = object_points[:,:3] - lidar_dict['gt_bbox_3d'][i][:3] # x, y, buttom_z in vcs
                            rots = lidar_dict['gt_bbox_3d'][i][6]
                            Rot = Rotation.from_euler('z', -rots, degrees=False)
                            rotated_object_points = Rot.apply(object_points) # object points [N, 3]
                            object_points_dict[query_object_token].append(rotated_object_points) # object coordinates with orgin in bottom center
                    else:
                        continue
            object_points_dict[query_object_token] = np.concatenate(
                object_points_dict[query_object_token], axis=0) # [N, 3]
        # print('object finish')
        
        # generate occ
        #-------------------------------------------------------------
        i = 0
        # len(dict_list) may not equal to len(gts), 
        # because some elements of gts is parsed as None
        while int(i) < len(gts):
            if i >= len(dict_list): # len(dict_list) must be equal to len(gts)
                print('finish scene!')
                break
            lidar_dict = dict_list[i]
            pc_file_name = os.path.basename(lidar_dict["pc_file_name"])
            ################## convert the static scene to the target coordinate system ##############
            lidar_calibrated_sensor = lidar_dict['lidar_calibrated_sensor']
            lidar_ego_pose = lidar_dict['lidar_ego_pose']
            lidar_pc_i = lidar_to_world_to_lidar(lidar_pc.copy(),
                lidar_calibrated_sensor0.copy(), lidar_ego_pose0.copy(),
                lidar_calibrated_sensor, lidar_ego_pose)
            point_cloud = lidar_pc_i.points.T[:,:3]
            if args.with_semantic:        
                point_cloud_with_semantic = lidar_pc_i.points.T[:,:4]
                point_cloud_with_semantic = np.concatenate(
                    [point_cloud_with_semantic, np.zeros_like(point_cloud_with_semantic[:, :2])], axis=1) # add velocity

            gt_bbox_3d = lidar_dict['gt_bbox_3d']
            locs = gt_bbox_3d[:,0:3] # x, y, bottom_z
            dims = gt_bbox_3d[:,3:6]
            rots = gt_bbox_3d[:,6:7] # [N, 1]
            vels = gt_bbox_3d[:,7:9] # [N, 2]

            ################## bbox placement ##############
            object_points_list = []
            object_semantic_list = []
            for j, object_token in enumerate(lidar_dict['object_tokens']):
                points = object_points_dict[object_token]
                # from object coordinates to lidar coordinates(i.e. vcs)
                Rot = Rotation.from_euler('z', rots[j], degrees=False)
                rotated_object_points = Rot.apply(points)
                points = rotated_object_points + locs[j] # [N, 3], 
                if points.shape[0] >= 5: # if number of points is too small, then not crop object points using gt_bbox_3d
                    # [b, num_point, num_box]
                    points_in_boxes = points_in_boxes_cpu(
                        torch.from_numpy(points[:, :3][np.newaxis, :, :]),
                        torch.from_numpy(gt_bbox_3d[j:j+1, :7][np.newaxis, :]))
                    points = points[points_in_boxes[0,:,0].bool()]

                object_points_list.append(points)
                semantics = np.ones_like(points[:,0:1]) * object_token2semantic[object_token]
                object_vels = np.tile(vels[j:j+1], (points.shape[0], 1))
                object_semantic_list.append(np.concatenate([points[:, :3], semantics, object_vels], axis=1))
            
            ############## concate into whole scene in single lidar frame #################
            scene_points = np.concatenate([point_cloud] + object_points_list) # background and foreground
            if args.with_semantic:
                scene_semantic_points = np.concatenate([point_cloud_with_semantic] + object_semantic_list) # [N, 6], x,y,z,cls,vx,vy
                # save scene
                # pc_save_path = os.path.join(
                #     occ_moment_dir, "{}_scene.npy".format(pc_file_name[:-4]))
                # np.save(pc_save_path, scene_semantic_points)

            ################## remain points with a spatial range ##############
            mask = (scene_points[:, 0] > pc_range[0]) & (scene_points[:, 0] < pc_range[3]) \
                & (scene_points[:, 1] > pc_range[1]) & (scene_points[:, 1] < pc_range[4]) \
                & (scene_points[:, 2] > pc_range[2]) & (scene_points[:, 2] < pc_range[5])
            scene_points = scene_points[mask]

            if args.to_mesh and not args.whole_scene_to_mesh:
                ################## get mesh via Possion Surface Reconstruction ##############
                point_cloud_original = o3d.geometry.PointCloud()
                with_normal2 = o3d.geometry.PointCloud()
                point_cloud_original.points = o3d.utility.Vector3dVector(scene_points[:, :3])
                with_normal = preprocess(point_cloud_original, config)
                with_normal2.points = with_normal.points
                with_normal2.normals = with_normal.normals
                mesh, _ = create_mesh_from_map(
                    None, config['depth'], config['n_threads'],
                    config['min_density'], with_normal2)
                scene_points = np.asarray(mesh.vertices, dtype=float)
            
                ################## remain points with a spatial range ##############
                # print(pc_range[0], pc_range[3])
                mask = (scene_points[:, 0] > pc_range[0]) & (scene_points[:, 0] < pc_range[3]) \
                    & (scene_points[:, 1] > pc_range[1]) & (scene_points[:, 1] < pc_range[4]) \
                    & (scene_points[:, 2] > pc_range[2]) & (scene_points[:, 2] < pc_range[5])
                scene_points = scene_points[mask]
            
            # create 3D OGM from scene
            # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
            ################## convert points to voxels ##############
            pcd_np = scene_points.copy().astype(np.float64)
            pcd_np[:, 0] = (pcd_np[:, 0] - pc_range[0]) / voxel_size[0]
            pcd_np[:, 1] = (pcd_np[:, 1] - pc_range[1]) / voxel_size[1]
            pcd_np[:, 2] = (pcd_np[:, 2] - pc_range[2]) / voxel_size[2]
            pcd_np = np.floor(pcd_np).astype(int) # max integer <= x

            voxel = np.zeros(occ_size) # 0 mean free, 1 mean occupied, how to add unknown later?
            voxel[pcd_np[:, 0], pcd_np[:, 1], pcd_np[:, 2]] = 1 # background and foregroud

            ################## convert voxel coordinates to LiDAR system  ##############
            fov_voxels = np.stack(np.where((voxel > 0))).T
            # dtype of fov_voxels is the key, if int, then it will cause errors
            fov_voxels = fov_voxels.astype(np.float64)
            # This is key, if not using np.ascontiguousarray, even fov_voxels_another == fov_voxels,
            # chamfer_dist will produce different results, because their memories are not same
            fov_voxels = np.ascontiguousarray(fov_voxels)
            # from voxel index coordinates to lidar coordinates(i.e. vcs)
            # fov_voxels[:, :3] = (fov_voxels[:, :3] + 0.5) * voxel_size
            fov_voxels[:, 0] = (fov_voxels[:, 0] + 0.5) * voxel_size[0]
            fov_voxels[:, 1] = (fov_voxels[:, 1] + 0.5) * voxel_size[1]
            fov_voxels[:, 2] = (fov_voxels[:, 2] + 0.5) * voxel_size[2]
            fov_voxels[:, 0] += pc_range[0]
            fov_voxels[:, 1] += pc_range[1]
            fov_voxels[:, 2] += pc_range[2]      

            if args.with_semantic:
                ################## remain points with a spatial range  ##############
                mask = (scene_semantic_points[:, 0] > pc_range[0]) & (scene_semantic_points[:, 0] < pc_range[3]) \
                    & (scene_semantic_points[:, 1] > pc_range[1]) & (scene_semantic_points[:, 1] < pc_range[4]) \
                    & (scene_semantic_points[:, 2] > pc_range[2]) & (scene_semantic_points[:, 2] < pc_range[5])
                scene_semantic_points = scene_semantic_points[mask]
                
                if i == 0:
                    pc_save_path = os.path.join(
                            occ_moment_dir, "{}_scene_crop.npy".format(pc_file_name[:-4]))
                    np.save(pc_save_path, scene_semantic_points)
                
                ################## Nearest Neighbor to assign semantics ##############
                # if 3d surface reconstruction is used , then fov_voxels are dense
                # dense and sparse correspond to number of occupied voxels
                dense_voxels = fov_voxels # [N, 3], fov_voxels have been converted to Lidar system
                sparse_voxels_semantic = scene_semantic_points # [M, 6], x,y,z,cls,vx,vy add trk_id to index related attributes

                x = torch.from_numpy(dense_voxels).cuda().unsqueeze(0).float() # [1, N, 3]
                y = torch.from_numpy(sparse_voxels_semantic[:,:3]).cuda().unsqueeze(0).float() # [1, M, 3]
                d1, d2, idx1, idx2 = chamfer.forward(x,y) # [1, N], [1, M], [1, N], [1, M]
                indices = idx1[0].cpu().numpy()
                
                dense_semantic = sparse_voxels_semantic[:, 3:][np.array(indices)]
                dense_voxels_with_semantic = np.concatenate(
                    [fov_voxels, dense_semantic], axis=1) # [N, 6], x,y,z,cls,vx,vy

                
                # to voxel coordinate
                pcd_np = dense_voxels_with_semantic[:, :3]
                pcd_np[:, 0] = (pcd_np[:, 0] - pc_range[0]) / voxel_size[0]
                pcd_np[:, 1] = (pcd_np[:, 1] - pc_range[1]) / voxel_size[1]
                pcd_np[:, 2] = (pcd_np[:, 2] - pc_range[2]) / voxel_size[2]
                dense_voxels_with_semantic[:, :3] = np.floor(pcd_np).astype(int)
                
                # save
                pc_save_path = os.path.join(
                    occ_moment_dir, "{}_semantic.npy".format(pc_file_name[:-4]))
                np.save(pc_save_path, dense_voxels_with_semantic)
                
                # generate BEV 2D OGM from 3D OGM
                #---------------------------------------------------------------
                bev_ogm = generate_2d_ogm(
                    dense_voxels_with_semantic, pc_range, voxel_size) # [N, 7]
                
                # save
                pc_save_path = os.path.join(
                    occ_moment_dir, "{}_bev_ogm.npy".format(pc_file_name[:-4]))
                np.save(pc_save_path, bev_ogm)
                
                

            i = i + 1
    return


def check_finish(data_dir, raw_data_slam_dir, moment_id):
    """"""
    # slam_moment_dir = os.path.join(raw_data_slam_dir, moment_id)
    # # check slam_moment_dir
    # num_pcd_files = len(glob.glob(os.path.join(slam_moment_dir, "lidar_points_slam", "*.pcd")))
    # num_pose_files = len(glob.glob(os.path.join(slam_moment_dir, "ego_pose_slam", "*.txt")))
    # assert num_pcd_files == num_pose_files, \
    #     "ERROR: [ {} ]: number of pcd files is not equal to number of ego pose files!".format(
    #         slam_moment_dir)
    
    # check occ_moment_dir
    #---------------------------------------------------------------------------------
    occ_moment_dir = os.path.join(data_dir, moment_id)
    finish = False
    if os.path.exists(occ_moment_dir):
        num_occ_paths = len(glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP.npy")))
        num_semantic_occ_paths = len(glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_semantic.npy")))
        crop_scene_paths = glob.glob(os.path.join(occ_moment_dir, "*-NOCOMP_scene_crop.npy"))
        # judge whether has been done
        if num_occ_paths != 0 and num_occ_paths == num_semantic_occ_paths:
            finish = True
    return finish


def main(args):
    """"""
    # initialize save dir
    #---------------------------------------
    if not os.path.exists(args.data_dir):
        os.makedirs(args.data_dir)

    # load settings
    #----------------------------------------------------
    # load config
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    # load label map
    with open(args.label_mapping, 'r') as f:
        invs_yaml = yaml.safe_load(f)
    invs_yaml['labels_reverse'] = dict(
        [(v, k) for k, v in invs_yaml['labels'].items()])
    invs_yaml['labels_occ_reverse'] = dict(
        [(v, k) for k, v in invs_yaml['labels_occ'].items()])

    # load gts
    #---------------------------------------------------
    slam_moment_ids = os.listdir(args.raw_data_slam_dir)
    print("--- number of moment ids in raw_data_slam_dir: {}".format(len(slam_moment_ids)))
    print("--- five head moment ids: \n", slam_moment_ids[:5])
    
    unfinished_moment_ids = []
    for moment_id in tqdm.tqdm(slam_moment_ids):
        occ_moment_dir = os.path.join(args.data_dir, moment_id)
        if not os.path.exists(occ_moment_dir):
            print("INFO: [ {} ]: Not Exist!".format(moment_id))
            unfinished_moment_ids.append(moment_id)
        else:
            if check_finish(args.data_dir, args.raw_data_slam_dir, moment_id):
                print("INFO: [ {} ]: OCC Already Exists!".format(moment_id))
            else:
                print("INFO: [ {} ]: Unfinished!".format(moment_id))
                shutil.rmtree(occ_moment_dir) # clean
                unfinished_moment_ids.append(moment_id)
    print("--- number of unfinished moment ids: {}".format(len(unfinished_moment_ids)))
    
    # load gts
    moment2gts = dict()
    for moment_id in tqdm.tqdm(unfinished_moment_ids):
        # Load GTs of moment
        gt_moment_path = os.path.join(args.gt_data_dir,
            "labels", "{}.json".format(moment_id))
        if not os.path.exists(gt_moment_path):
            raise Exception("ERROR: [ {} ]: Not Exist!".format(gt_moment_path))
        with open(gt_moment_path) as f:
            gts = json.load(f)
        moment2gts[moment_id] = sorted(gts, 
            key=lambda gt: float(gt["timestamp"]))
    print("--- number of moments with gts: {}".format(len(moment2gts)))

    moment_lens = [len(moment2gts[mmt]) for mmt in moment2gts]
    statistics = Counter(moment_lens)
    print("--- statistics of moment's lengths' frequency: ")
    print(statistics)
    print("\n")
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    gpu_ids = list(map(int, args.gpu_ids.split(",")))
    moment_ids = list(sorted(moment2gts.keys())) #
    # moment_ids = ["0caf9a4c-e9de-43e4-ae8f-10862f0e14bc"]
    # moment_ids = ["150124a0-fe04-4989-ac0f-9aab65fa4859"]
    # moment_ids = ["8b97da28-799a-4e63-8f42-89efa9e77a49"]
    

    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, gpu_ids[i%len(gpu_ids)], args, config, invs_yaml, moment_ids_split, moment2gts))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    multiprocessing.set_start_method('forkserver')

    main(parse_args())
