# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch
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
        "--data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs", help=""
    )
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )

    parser.add_argument(
        "--lidar_gt_pkl_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/dataset/invs_v1.0/infos_val_veh_invs_v1.0_02sweeps_withvelo_filter_True.pkl", help=""
    )

    return parser.parse_args()


# utils functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def read_pcd(path):
    pc = pypcd.PointCloud.from_path(path)
    points = np.vstack((
        pc.pc_data['x'],
        pc.pc_data['y'],
        pc.pc_data['z'],
        pc.pc_data['intensity'],
        pc.pc_data['label']
    )).T
    print("--- set of lidar sensor ids: {}".format(np.unique(points[:, 4])))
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


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main(args):
    """"""
    # load gts
    #---------------------------------------------------
    with open(args.lidar_gt_pkl_path, "rb") as f:
        gts = pickle.load(f)
    print("--- number of gt elements(lidar frame): {}".format(len(gts)))
    
    # refactor into moment level
    moment2gts = dict()
    for gt in tqdm.tqdm(gts):
        moment_id, timestamp = gt['token'].split("/")
        if moment_id not in moment2gts:
            moment2gts[moment_id] = [gt]
        else:
            moment2gts[moment_id].append(gt)
    # sort each gt sequence by timestamp
    for moment_id in moment2gts:
        moment2gts[moment_id] = sorted(
            moment2gts[moment_id], 
            key=lambda gt: float(gt['token'].split("/")[1]))
    print("--- number of moments with gts: {}".format(len(moment2gts)))

    moment_lens = [len(moment2gts[m]) for m in moment2gts]
    statistics = Counter(moment_lens)
    print("--- statistics of moment's lengths' frequency: \n")
    print(statistics)

    # generate occupancy gts for every moment
    #------------------------------------------------------------------
    # common defintions
    classes = [
        "SEDAN", "VAN", "TRUCK", "TRAILER", "BUS", "EMERGENCYVEHICLE", "PEDESTRIAN",
        "TRAFFIC_CONE_BUCKET", "BICYCLE", "TRICYCLE", "ROAD_BARRIER", "ANIMAL"]
    cls_id_map = {
        "SEDAN": 1,
        "VAN": 2,
        "TRUCK": 3,
        "TRAILER": 4,
        "BUS": 5,
        "EMERGENCYVEHICLE": 6,
        "PEDESTRIAN": 7,
        "TRAFFIC_CONE_BUCKET": 8,
        "BICYCLE": 9,
        "TRICYCLE": 10,
        "ROAD_BARRIER": 11,
        "ANIMAL": 12,
    }
    pc_range = [0, -100, -5, 400, 100, 5]
    trkid2uid = dict((i, uuid.uuid1().hex) for i in range(1000))
    # bf0fddef-c74d-4779-9a3f-d751de14e64c/2d_3d_bounding_box/1670932171100204544.json
    for moment_id, gts in moment2gts.items():
        moment_dir = os.path.join(args.raw_data_dir, moment_id)

        print("--- moment id: {}".format(moment_id))
        print("--- number of annotated frames: {}".format(len(gts)))
        num_pcd_files = glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd"))
        print("--- number of all frames: {}".format(len(num_pcd_files)))

        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        print("--- number of frame metas: {}".format(len(meta)))
        

        # initialize related dir
        #------------------------------------------------------
        # bbox calib pc pc_seman pose
        occ_moment_dir = os.path.join(args.data_dir, moment_id)
        if os.path.exists(occ_moment_dir):
            shutil.rmtree(occ_moment_dir)
        os.makedirs(occ_moment_dir)
        fields = ['bbox', 'calib', 'pc', 'pc_seman', 'pose']
        for field in fields:
            field_dir = os.path.join(occ_moment_dir, field)
            os.makedirs(field_dir)
        
        
        #-------------------------------------------
        for i, gt in enumerate(gts):
            # process gt
            #---------------------------------------------
            # gt['gt_boxes'] # [N, 9]
            # gt['gt_names'] # [N,]
            # gt['gt_track_ids'] # [N,]
            # print(gt['gt_names'])
            # print(gt['gt_track_ids'], gt['gt_track_ids'].dtype)
            gt_moment_id, timestamp = gt['token'].strip().split("/")
            assert gt_moment_id == moment_id, \
                "ERROR: Expect {}, but {}".format(moment_id, gt_moment_id)

            bboxes_gt = gt['gt_boxes'].copy()
            gt_cls_ids = [cls_id_map[name] for name in gt['gt_names']]
            # print("--- cls id: {}".format(gt_cls_ids))
            gt_cls_ids = np.array(gt_cls_ids, dtype=bboxes_gt.dtype).reshape((-1, 1))
            gt_track_ids = gt['gt_track_ids'].astype(bboxes_gt.dtype).reshape((-1, 1))
            bboxes_gt = np.hstack(
                (bboxes_gt[:, :6], bboxes_gt[:, -1:], gt_cls_ids, gt_track_ids))
            # print(bboxes_gt.shape)
            # indices = np.where(
            #     (bboxes_gt[:, 0] >= pc_range[0]) &
            #     (bboxes_gt[:, 0] <= pc_range[3]) &
            #     (bboxes_gt[:, 1] >= pc_range[1]) &
            #     (bboxes_gt[:, 1] <= pc_range[4]))
            # bboxes_gt = bboxes_gt[indices]
            # print(bboxes_gt.shape)
            
            if len(bboxes_gt) == 0:
                continue

            #------------------------------
            pc = read_pcd(os.path.join(moment_dir, 'lidar_points',
                os.path.basename(gt['lidar_path']))) # [N, 4]
            pc[:,3] = 0
            # mask = (pc[:, 1] > pc_range[0]) & (pc[:, 0] < pc_range[3]) \
            #        & (pc[:, 1] > pc_range[1]) & (pc[:, 1] < pc_range[4]) \
            #        & (pc[:, 2] > pc_range[2]) & (pc[:, 2] < pc_range[5])
            # outrange_pc = pc[~mask]
            # inrange_pc = pc[mask]
            # scene_points = scene_points[mask]
            # print(pc.shape)
            # [1, N, M] <-- [1, N, 3], [1, M, 7]
            bboxes_gt[:, 2] -= bboxes_gt[:, 5] / 2
            points_in_boxes = points_in_boxes_cpu(
                torch.from_numpy(pc[:, :3][np.newaxis, :, :]),
                torch.from_numpy(bboxes_gt[:, :7][np.newaxis, :, :])).numpy()
            # print(type(points_in_boxes), points_in_boxes.shape)
            # for box_indices in points_in_boxes[0]:
            #     if box_indices.sum() > 1:
            #         print(box_indices)
            
            semantic_tile = np.tile(bboxes_gt[:, -2][np.newaxis, :], (len(pc), 1))
            
            semantic = np.sum(
                points_in_boxes[0] * semantic_tile, axis=1)
            pc[:,3] = semantic

            # fit ground
            # inrange_dynamic_pc = inrange_pc[inrange_pc[:,3]!=0]
            # inrange_static_pc = inrange_pc[inrange_pc[:,3]==0]
            points_o3d = o3d.geometry.PointCloud()
            # print("--- ", type(inrange_pc[inrange_pc[:,3]==0]), inrange_pc[inrange_pc[:,3]==0].shape)
            points_o3d.points = o3d.utility.Vector3dVector(pc[:, :3])
            plane_model, index_plane = points_o3d.segment_plane(
                distance_threshold=0.5, ransac_n=3,num_iterations=100)
            pc[np.array(index_plane), 3] = len(cls_id_map)+1
            # pc_semantic = np.vstack((inrange_static_pc, inrange_dynamic_pc, outrange_pc))
            pc[semantic!=0,3] = semantic[semantic!=0]
            pc_semantic = pc


            # save pc_seman
            np.save(os.path.join(occ_moment_dir, "pc_seman", "pc_seman_{}.npy".format(i)),
                pc_semantic)       
            # write_pcd(r"./0.pcd", pc_semantic)
            # save bbox
            np.save(os.path.join(occ_moment_dir, "bbox", "bbox{}.npy".format(i)),
                bboxes_gt[:, :7])
            np.save(os.path.join(occ_moment_dir, "bbox", "object_category{}.npy".format(i)),
                bboxes_gt[:, -2])

            bboxes_gt_token = np.array([trkid2uid[trkid] for trkid in bboxes_gt[:, -1].astype(int)])
            np.save(os.path.join(occ_moment_dir, "bbox", "boxes_token{}.npy".format(i)),
                bboxes_gt_token)
            
            # print(timestamp)
            # save pose
            state = False
            for frame_meta in meta:
                if frame_meta['lidar_timestamp'] == timestamp:
                    state = True
                    break
            if state:
                pose_path = os.path.join(moment_dir, frame_meta['pose'])
                with open(pose_path) as f:
                    line = f.read().strip('\n').split(' ')
                    pose = [float(x) for x in line]
                    pose = pose[:9]
                lidar_ego_pose = {
                    'token': uuid.uuid1().hex, 
                    'timestamp': int(float(timestamp) * 1e-3), 
                    'rotation': [pose[5], -pose[6], -pose[7], -pose[8]], 
                    'translation': [-pose[2], -pose[3], -pose[4]]}
                np.save(os.path.join(occ_moment_dir, "pose", "lidar_ego_pose{}.npy".format(i)),
                    np.array(lidar_ego_pose))
            else:
                raise Exception("ERROR: Not Found timestamp: {} in moment: {}".format(timestamp, moment_id))
            # save calib
            lidar_calibrated_sensor = {
                'token': uuid.uuid1().hex, 
                'sensor_token': uuid.uuid1().hex, 
                'translation': [0., 0., 0.], 
                'rotation': [1., 0., 0., 0.], 
                'camera_intrinsic': []}
            np.save(os.path.join(occ_moment_dir, "calib", "lidar_calibrated_sensor{}.npy".format(i)),
                lidar_calibrated_sensor)
            shutil.copy(os.path.join(moment_dir, 'lidar_points',
                os.path.basename(gt['lidar_path'])), os.path.join(occ_moment_dir, "{}.pcd".format(i)))
            
            break

        
        break
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
