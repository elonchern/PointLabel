import numpy as np
import torch 
from PIL import Image
import cv2

def get_xy(size):
    """x 水平 y高低  z深度"""
    _x = np.zeros(size, dtype=np.int32)
    _y = np.zeros(size, dtype=np.int32)

    for i_h in range(size[0]):           # x, y, z
        _x[i_h, :] = i_h                 # x, left-right flip
    for i_w in range(size[1]):
        _y[:, i_w] = i_w                 # y, up-down flip
    
    return _x, _y


def point2cam_label(proj_label, image,img_filename,colorMap):  
    """_summary_

    Args:
        proj_label (_type_): torch.Tensor [1,370,1220]
        image (_type_): torch.Tensor [1,370,1220]
        mask_class (_type_): class number
        mask_color (_type_): list [100,150,245]
        img_filename (_type_): string
    """
    if type(proj_label) is torch.Tensor:
        
        proj_label = proj_label.cpu().numpy()  
        proj_label = proj_label.astype(np.int32) 
        
    if np.amax(proj_label) == 0:
        print('Oops! All voxel is labeled empty.')
        return
        
    # proj_label = proj_label.swapaxes(0,2)  
    # proj_label = proj_label.swapaxes(0,1)      
    # proj_label = proj_label.long()

    # get size
    size = proj_label.shape  
    # Convert to list
    proj_label = proj_label.flatten()
    # Get X Y Z
    _x, _y = get_xy(size)   
    _x = _x.flatten()
    _y = _y.flatten()
    
    # Get R G B
    proj_label[proj_label == 0] = 255  # empty 
    
    # Get X Y Z R G B
    xy_label = zip(_x, _y, proj_label[:])  # python2.7
    xy_label = list(xy_label)  # python3
    xy_label = np.array(xy_label)
    
    img_proj_label = np.zeros((size[0], size[1], 1), dtype=np.uint8)
    for i in range(len(proj_label)):
        img_proj_label[xy_label[i][0],xy_label[i][1],0] = xy_label[i][2]    
    
    # visualize
    img_proj_label[img_proj_label==255] = 0
    img_proj_label = img_proj_label.flatten()

    
    vis_label  = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    
    for i in range(len(img_proj_label)):
        
        
        vis_label[xy_label[i][0],xy_label[i][1],0] = colorMap.get_color_by_index(img_proj_label[i])[0]        
        vis_label[xy_label[i][0],xy_label[i][1],1] = colorMap.get_color_by_index(img_proj_label[i])[1]
        vis_label[xy_label[i][0],xy_label[i][1],2] = colorMap.get_color_by_index(img_proj_label[i])[2]       
      
    # cv2.imwrite(img_filename,vis_label)
    # kernel = np.ones((3,3),np.uint8)                        # 设置kenenel大小     
    # vis_label = cv2.dilate(vis_label,kernel,iterations=1) # 膨胀还原图形


    temp = np.sum(vis_label,axis=2)
    temp = temp[:,:,None]
    # proj_label = proj_label.long()
    ONE = np.ones_like(temp)
    ZERO = np.zeros_like(temp)
    proj_point_mask = np.where(temp!=0,ZERO,ONE)
    
    b_rgb = np.transpose(image[[2, 1, 0], :, :], (1, 2, 0))  # 从 [3, H, W] 转成 [H, W, 3]
    

    # color 
    
    color_point_img = proj_point_mask * b_rgb + vis_label
    




    
    # b_rgb = np.transpose(image[[2, 1, 0], :, :], (1, 2, 0))  # 从 [3, H, W] 转成 [H, W, 3]
    

    # # color 
    # alpha = 1.0  # 你可以调节这个值，比如 0.3 或 0.7
    # color_point_img = (1 - alpha) * b_rgb + alpha * vis_label

    # cv2.imwrite(img_filename,color_point_img)
    color_point_img = np.clip(color_point_img, 0, 255)  # 防止溢出
    color_point_img = Image.fromarray(np.uint8(color_point_img))
    color_point_img.save(img_filename)



def labeled_point2ply(point, point_label, ply_filename,label_config ):  #
    """Save labeled points to disk in colored-point cloud format: x y z r g b, with '.ply' suffix
        vox_labeled.shape: (W, H, D)
    """  
    
    if type(point) is torch.Tensor:
        point = point.numpy()  
        point = point.astype(np.float32) 
    if type(point_label) is torch.Tensor:
        point_label = point_label.numpy()  
        point_label = point_label.astype(np.int32)             
        
            
    # ---- Check data type, numpy ndarray
    if type(point) is not np.ndarray:
        raise Exception("Oops! Type of vox_labeled should be 'numpy.ndarray', not {}.".format(type(point_label)))
    # ---- Check data validation
    if np.amax(point_label) == 0:
        print('Oops! All voxel is labeled empty.')
        return
    
    # ---- Convert to list
    point_label = point_label.flatten()
    # ---- Get X Y Z
    _x = point[:,0].flatten()
    _y = point[:,1].flatten()
    _z = point[:,2].flatten()
    # print('_x.shape', _x.shape)
    # ---- Get R G B
    point_label[point_label == 255] = 0  # empty
    # vox_labeled[vox_labeled == 255] = 12  # ignore
    colorMap = label_config.get_colormap()
    _rgb = colorMap[point_label[:]]
    # print('_rgb.shape:', _rgb.shape)
    # ---- Get X Y Z R G B
    xyz_rgb = zip(_x, _y, _z, _rgb[:, 0], _rgb[:, 1], _rgb[:, 2])  # python2.7
    xyz_rgb = list(xyz_rgb)  # python3
    # print('xyz_rgb.shape-1', xyz_rgb.shape)
    # xyz_rgb = zip(_z, _y, _x, _rgb[:, 0], _rgb[:, 1], _rgb[:, 2])  # 将X轴和Z轴交换，用于meshlab显示
    # ---- Get ply data without empty voxel

    xyz_rgb = np.array(xyz_rgb)
    # print('xyz_rgb.shape-1', xyz_rgb.shape)
    ply_data = xyz_rgb[np.where(point_label > -1)]

    if len(ply_data) == 0:
        raise Exception("Oops!  That was no valid ply data.")
    ply_head = 'ply\n' \
                'format ascii 1.0\n' \
                'element vertex %d\n' \
                'property float x\n' \
                'property float y\n' \
                'property float z\n' \
                'property uchar red\n' \
                'property uchar green\n' \
                'property uchar blue\n' \
                'end_header' % len(ply_data)
    # ---- Save ply data to disk
    np.savetxt(ply_filename, ply_data, fmt="%f %f %f %d %d %d", header=ply_head, comments='')  # It takes 20s
    del point_label, _x, _y, _z, _rgb, xyz_rgb, ply_data, ply_head
    # print('Saved-->{}'.format(ply_filename))   