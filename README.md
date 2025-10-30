[TOC]
# 1. 环境配置
conda环境在阿里云JupyterLab上，激活命令如下：
```bash
source /mnt/3dvision-cpfs/envs/conda/bin/activate 
conda activate surroundocc
```
SurroundOcc项目原始[README.md](https://github.com/weiyithu/SurroundOcc)

# 2. 数据准备

从invs(图达通)标注数据(如vehicle类别的3D目标框标注)生成OGM GT的工具在tools/generate_occupancy_invs路径下，invs的OGM GT生成分两个阶段：
+ 生成单帧的OGM GT
+ 整个数据集的OGM GT的格式化打包  
  
相关代码目录结构如下：  
<repo_root>是SurroundOcc仓所在目录   
SurroundOcc仓切换到invs分支下

```
<repo_root>/tools/generate_occupancy_invs
├── generate_occupancy_invs.py  # 生成单帧OGM GT文件的工具入口
├── invs.yaml  # invs数据相关类别映射配置
├── config.yaml  # 工具配置参数
├── create_invs_gt.py # 整个数据集的OGM GT的格式化打包工具入口

```


激活相关环境：  
因需要用到Lidar点云相关处理(尤其是解码pkl文件)，故用的是CenterPoint的conda环境
```bash
source /mnt/3dvision-cpfs/envs/conda/bin/activate 
conda activate cp_py38
```

## 2.1 生成单帧的OGM GT

运行工具命令：
```bash
cd <repo_root>/tools/generate_occupancy_invs
python generate_occupancy_invs.py \
    ----data_dir "/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_occ_train" \ # 生成的OGM GT文件所放文件夹
    --raw_data_dir "/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs" \ # 图达通数据
    --lidar_gt_pkl_path "/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/dataset/invs_v1.0/infos_train_veh_invs_v1.0_02sweeps_withvelo_filter_True.pkl" \ # 图达通数据的vehicle类别的3D框标注
    --label_mapping "invs.yaml" \ # 类别映射配置yaml文件
    --config_path "config.yaml" \ # 生成OGM GT的配置文件
    --with_semantic \ # semantic occupancy
    --n_proc 16 \ # 进程数
    --gpu_ids "0,1,2,3,4,5,6,7" \ # 每个进程随机的选用GPU(生成GT过程会用到GPU)
```
注：其它命令行参数暂时不用，在后面迭代OGM GT质量时，会不断添加  

生成的OGM GT文件的文件夹目录格式如下：
```
<repo_root>/data/invs_occ_train
├── moment id  # 生成单帧OGM GT文件的工具入口
    ├── <lidar timestamp>-NOCOMP.pcd.semantic.npy  # 对应关键帧lidar的semantic OGM GT
├── ...

```

## 2.2 整个数据集的OGM GT的格式化打包

运行工具命令：
```bash
cd <repo_root>/tools/generate_occupancy_invs
python create_invs_gt.py \
    --raw_data_dir "/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs" \ # 图达通数据，用于获取OGM GT相关的信息， 如camera图片和位姿等
    --occ_dir "/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/invs_occ_train" \ # OGM GT文件所在目录
    --split "train" \ # 训练集或验证集，与occ_dir一致
```
运行完后会在<repo_root>/data文件夹下生成整个数据集的OGM GT格式化打包pkl文件，如invs_infos_train.pkl  


## 2.3 整个数据集的格式
生成的OGM GT文件的文件夹目录格式如下：
```
<repo_root>/data/invs_occ_train
├── moment id
    ├── <lidar timestamp>-NOCOMP.pcd.semantic.npy  # 对应关键帧lidar的semantic OGM GT
├── ...
<repo_root>/data/invs_occ_val
├── moment id
    ├── <lidar timestamp>-NOCOMP.pcd.semantic.npy  # 对应关键帧lidar的semantic OGM GT
├── ...
<repo_root>/data/invs_infos_train.pkl
<repo_root>/data/invs_infos_val.pkl
```


# 3. 使用教程
## 3.1 训练
训练配置文件：<repo_root>/projects/configs/surroundocc/surroundocc_invs.py

关键配置：与单帧OGM GT生成的config.yaml一致
```yaml
mpoint_cloud_range = [0, -24, -4.0, 200, 24, 4.0] # [xmin, ymin, zmin, xmax, ymax, zmax]
occ_size = [400, 96, 16] # dim_x, dim_y, dim_z
use_semantic = True

class_names =  ['vehicle', 'ground', 'other'] # semantic labels

volume_h_ = [48, 24, 12] # corresponds to y 
volume_w_ = [200, 100, 50] # corresponds to x
volume_z_ = [8, 4, 2] # corresponds to z
```

训练指令：（使用surroundocc环境）
```bash
cd <repo_root>
/bin/bash ./tools/dist_train.sh ./projects/configs/surroundocc/surroundocc_invs.py 8  ./work_dirs/surroundocc_invs
```


## 3.2 测试
配置文件同训练，测试指令：
```bash
/bin/bash ./tools/dist_test.sh ./projects/configs/surroundocc/surroundocc_invs.py ./work_dirs/surroundocc_invs/ckpts.pth 8
```

## 3.3 推理及可视化
推理及可视化指令
```bash
cp ./data/invs_infos_val.pkl ./data/infos_inference.pkl
/bin/bash ./tools/dist_inference.sh ./projects/configs/surroundocc/surroundocc_invs_inference.py ./work_dirs/surroundocc_invs/ckpts.pth 8
```
推理结果在<repo_root>/visual_dir路径下，格式如下：
```
<repo_root>/visual_dir
├── OGM GT文件名 # 无.npy后缀
    ├── 0.jpg  # 对应前向obstacle相机图像
    ├── pred.npy  # 预测的OGM, .npy格式，可用np.load读取
    ├── pred.ply  # 预测的OGM, ply格式，可用MeshLab打开
├── ...
```

对推理结果逐个格式化查看命令：
```bash
cd <repo_root>/tools/generate_occupancy_invs
python visualize_ogm.py \
    --visual_dir ./visual_dir
```