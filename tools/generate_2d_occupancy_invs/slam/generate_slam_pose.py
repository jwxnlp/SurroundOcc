import os, json, glob, shutil, tqdm, argparse, pickle, time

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
        "--raw_data_dir", type=str, default=r"/mnt/exterior-perception-cpfs/training_data/innovusion_add_wide/raw_data", help=""
    )
    parser.add_argument(
        "--slam_tool_dir", type=str, default=r"/mnt/luci-nas/jiangwei/bin/invs_slam_loam_058491", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/bev_data_202310/train/small_objects/sm_inv-front_3919", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_slam", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    return parser.parse_args()


def check_finish(save_dir, raw_data_dir, moment_id):
    """"""
    
    moment_dir = os.path.join(raw_data_dir, moment_id)
    num_pcd_files = len(glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd")))
    num_gt_files = len(glob.glob(os.path.join(moment_dir, "2d_3d_bounding_box_slam", "*.json")))

    # check
    #---------------------------------------------------------------------------------
    save_moment_dir = os.path.join(save_dir, moment_id)
    finish = False
    if os.path.exists(save_moment_dir):
        ego_pose_slam_dir = os.path.join(save_moment_dir, "ego_pose_slam")
        lidar_points_slam_dir = os.path.join(save_moment_dir, "lidar_points_slam")
        merged_pcd_paths = glob.glob(os.path.join(save_moment_dir, "*_merged.pcd"))

        # judge whether has been done
        if len(merged_pcd_paths) == 1 and \
            os.path.exists(merged_pcd_paths[0]) and \
            os.path.exists(ego_pose_slam_dir) and \
            os.path.exists(lidar_points_slam_dir):
            num_ego_pose_slam_files = len(glob.glob(os.path.join(ego_pose_slam_dir, "*.txt")))
            num_lidar_points_slam_files = len(glob.glob(os.path.join(lidar_points_slam_dir, "*.pcd")))
            if num_ego_pose_slam_files == num_gt_files and \
                num_lidar_points_slam_files == num_gt_files:
                finish = True
        # if not finish:
        #     shutil.rmtree(save_moment_dir) # clean
    return finish
    

def process(proc_ordinal, args, moment_ids):
    """"""
    log_txt_path = os.path.join(
        "{}_log".format(args.save_dir), "{}.txt".format(proc_ordinal))
    f = open(log_txt_path, "w")
    N, t = 0, 0
    for moment_id in tqdm.tqdm(moment_ids):
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        # num_pcd_files = len(glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd")))
        num_gt_files = len(glob.glob(os.path.join(moment_dir, "2d_3d_bounding_box_slam", "*.json")))
        # check
        #---------------------------------------------------------------------------------
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        os.makedirs(save_moment_dir)

        # run lidar SLAM
        #------------------------------------------------------------
        # export LD_LIBRARY_PATH=/mnt/luci-nas/jiangwei/bin/loam/libs/
        os.environ['LD_LIBRARY_PATH'] = os.path.join(args.slam_tool_dir, "libs")
        cmd = "{}/run_loam_evaluator -r {} -o {} -m 7 -n {} -d false".format(
            args.slam_tool_dir, moment_dir, save_moment_dir, num_gt_files)
        
        start = time.time()
        state = os.system(cmd)
        end = time.time()
        t += (end - start)
        
        if state != 0:
            shutil.rmtree(save_moment_dir)
            print("ERROR: [ {} ]: Not Finished!".format(cmd))
            f.write(cmd+"\n")
        else:
            N += num_gt_files
            print("+" * 70)
            print("--- avg time consuming every frame: [ {} ]s".format((end - start) / num_gt_files))
    print("+" * 70)
    print("--- total avg time consuming  every frame in process: {}: [ {} ]s".format(proc_ordinal, t / N))
    f.close()
    return


def main(args):
    """"""
    # load gts
    #---------------------------------------------------
    # parse moment ids
    #------------------------------------------
    gt_list_file_path = os.path.join(args.gt_data_dir, "train.list")
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Novalid Moment ID Format!".format(moment_id))
                continue
            moment_ids.append(moment_id)
    raw_moment_ids = [moment_id 
        for moment_id in os.listdir(args.raw_data_dir)
        if len(moment_id) == 36 and moment_id.count('-') == 4]
    
    moment_ids = sorted(set(moment_ids) & set(raw_moment_ids))
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print("--- five head moment ids: \n", moment_ids[:5])
    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]
    # moment_ids = ["001cecc5-6aec-4515-bd00-df3aa77b949d"]

    # initialize save dir
    #---------------------------------------------
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    log_dir = "{}_log".format(args.save_dir)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir)
    
    # collect unfinished moment ids
    #--------------------------------------------------------------------------------------------
    unfinished_moment_ids = []
    for moment_id in tqdm.tqdm(moment_ids):
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        if not os.path.exists(save_moment_dir):
            unfinished_moment_ids.append(moment_id)
        else:
            if check_finish(args.save_dir, args.raw_data_dir, moment_id):
                print("INFO: [ {} ]: SLAM Already Exists!".format(moment_id))
            else:
                save_moment_dir = os.path.join(args.save_dir, moment_id)
                shutil.rmtree(save_moment_dir) # clean
                unfinished_moment_ids.append(moment_id)
    print("--- number of unfinished moment ids: {}".format(len(unfinished_moment_ids)))
    
    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(unfinished_moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = unfinished_moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = unfinished_moment_ids[i*split:]
        print("--- {} processing, {} moments".format(i, len(moment_ids_split)))
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(moment_ids_split)} moments")
        p_list.append(p)

    for p in p_list:
        p.join()
    

    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    