import os, json, glob, shutil, tqdm, argparse
import open3d as o3d
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--visual_dir", type=str, default=r"./data/visual_dir", help=""
    )
    return parser.parse_args()


def main(args):
    """"""
    occ_dirs = sorted(glob.glob(os.path.join(args.visual_dir, "*.semantic")))
    for occ_dir in occ_dirs:
        img_file = os.path.join(occ_dir, '0.jpg')
        ply_file = os.path.join(occ_dir, 'pred.ply')
        
        print("read ply for meshes ...")
        o3d_pcd = o3d.io.read_point_cloud(ply_file)
        
        print("read images ...")
        o3d_img =  o3d.io.read_image(img_file)
        
        o3d.visualization.draw_geometries(
            [o3d_pcd, o3d_img], width=1920, height=1580, left=50, top=50, zoom=0.800, 
            front = [ -0.564815787788708, 0.092934203571498758, 0.81996729183007822 ], 
            lookat =[ 70.868831706748139, -4.271163328010978, -5.2806729696958747 ], 
            up =[ 0.82485492605390609, 0.03414839138744797, 0.56431218162490082 ]
        )

    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    