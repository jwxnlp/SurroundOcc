import os, json, glob, shutil, tqdm, argparse, pickle

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    parser.add_argument(
        "--lidar_gt_pkl_path", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/dataset/invs_v1.0/infos_train_veh_invs_v1.0_02sweeps_withvelo_filter_True.pkl", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_invs_slam", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=48, help="number of processing"
    )
    return parser.parse_args()


def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        num_pcd_files = len(glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd")))
        # check
        #---------------------------------------------------------------------------------
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        if os.path.exists(save_moment_dir):
            ego_pose_slam_dir = os.path.join(save_moment_dir, "ego_pose_slam")
            lidar_points_slam_dir = os.path.join(save_moment_dir, "lidar_points_slam")
            merged_pcd_paths = glob.glob(os.path.join(save_moment_dir, "*_merged.pcd"))

            # judge whether has been done
            if len(merged_pcd_paths) == 1 and \
                os.path.exists(merged_pcd_paths[0]) and \
                os.path.exists(ego_pose_slam_dir) and \
                os.path.exists(lidar_points_slam_dir):
                num_json_gts = len(glob.glob(os.path.join(moment_dir, "2d_3d_bounding_box", "*.json")))
                num_ego_pose_slam_files = len(glob.glob(os.path.join(ego_pose_slam_dir, "*.txt")))
                num_lidar_points_slam_files = len(glob.glob(os.path.join(lidar_points_slam_dir, "*.pcd")))
                if num_ego_pose_slam_files == num_json_gts and \
                    num_lidar_points_slam_files == num_json_gts:
                    continue
            # clean
            shutil.rmtree(save_moment_dir)
        os.makedirs(save_moment_dir)

        # run lidar SLAM
        #------------------------------------------------------------
        # export LD_LIBRARY_PATH=/mnt/luci-nas/jiangwei/bin/loam/megatron_libs/
        cmd = "/mnt/luci-nas/jiangwei/bin/loam/run_loam_evaluator -r {} -o {} -m 7 -n {} -d false".format(
            moment_dir, save_moment_dir, max(400, num_pcd_files))
        
        state = os.system(cmd)
        if state != 0:
            shutil.rmtree(save_moment_dir)
            print("ERROR: [ {} ]: Not Finished!".format(cmd))
    return


def main(args):
    """"""
    # load gts
    #---------------------------------------------------
    with open(args.lidar_gt_pkl_path, "rb") as f:
        gts = pickle.load(f)
    print("--- number of gt elements(lidar frame): {}".format(len(gts)))
    
    # refactor into moment level
    moment_ids = set()
    for gt in tqdm.tqdm(gts):
        moment_id, timestamp = gt['token'].split("/")
        moment_ids.add(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print("--- five head moment ids: \n", moment_ids[:5])

    # write moment ids
    # save_dir = r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data"
    # save_mom_path = os.path.join(save_dir, "{}_moment_ids.txt".format("val"))
    # moment_dirs = [os.path.join(args.raw_data_dir, moment_id) for moment_id in moment_ids]
    # with open(save_mom_path, "w") as f:
    #     f.write("\n".join(moment_dirs))
    # exit(-1)

    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]

    # initialize save dir
    #---------------------------------------------
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        print("--- {} processing, {} moments".format(i, len(moment_ids_split)))
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    

    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    