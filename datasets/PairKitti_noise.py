from random import random
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import torch

def add_gaussian_noise(image, mean=0, variance=0.01):

    """

    向图像添加高斯噪声。

    

    参数:

    image : PIL.Image

        输入图像。

    mean : float

        高斯分布的均值，默认为 0。

    variance : float

        高斯分布的方差，默认为 0.01。

    

    返回:

    noisy_image : PIL.Image

        添加了噪声的图像。

    """

    # 将 PIL.Image 转换为 NumPy 数组

    img_array = np.array(image)

    

    # 获取图像的尺寸

    row, col, ch = img_array.shape

    

    # 生成高斯噪声

    gauss = np.random.normal(mean, np.sqrt(variance), (row, col, ch))

    gauss = gauss.reshape(row, col, ch)

    

    # 将噪声加到图像上

    noisy_img_array = img_array + gauss

    

    # 确保像素值在 0-255 之间

    noisy_img_array = np.clip(noisy_img_array, 0, 255).astype(np.uint8)

    

    # 将 NumPy 数组转换回 PIL.Image

    noisy_image = Image.fromarray(noisy_img_array)


    return noisy_image
class PairKitti_noise(Dataset):

    def __init__(self, path, set_type, stereo, Gauss=0,resize=(128, 256)):
        super(Dataset, self).__init__()
        self.resize = resize
        
        self.ar = []
        idx_path = path + '/data_paths/' + ('KITTI_stereo_' if stereo else 'KITTI_general_') + set_type + '.txt'
        with open(idx_path) as f:
            content = f.readlines()

        for i in range(0, len(content), 2):
            left_id = content[i].strip()
            right_id = content[i + 1].strip()
            self.ar.append((path + '/' + left_id, path + '/' + right_id))
        self.Gauss = Gauss
        if set_type == 'train':
            self.transform = self.train_deterministic_cropping
            
        elif set_type == 'test' or set_type == 'val':
            self.transform = self.test_val_deterministic_cropping
        
        self.inversetransform = transforms.Compose([transforms.ToPILImage()])

    def train_deterministic_cropping(self, img, side_img):
        # Center Crop
        img = TF.center_crop(img, (370, 740))
        side_img = TF.center_crop(side_img, (370, 740))

        # Resize
        img = TF.resize(img, self.resize)
        side_img = TF.resize(side_img, self.resize)

        # Random Horizontal Flip
        if random() > 0.5:
            img = TF.hflip(img)
            side_img = TF.hflip(side_img)

        # Convert to Tensor
        img = transforms.ToTensor()(img)
        side_img = transforms.ToTensor()(side_img)

        return img, side_img
    

    def test_val_deterministic_cropping(self, img, side_img):
        # Center Crop
        img = TF.center_crop(img, (370, 740))
        side_img = TF.center_crop(side_img, (370, 740))

        # Resize
        img = TF.resize(img, self.resize)
        side_img = TF.resize(side_img, self.resize)

        side_img = add_gaussian_noise(side_img)
        # Convert to Tensor
        img = transforms.ToTensor()(img)
        side_img = transforms.ToTensor()(side_img)

        return img, side_img

    def __getitem__(self, index):
        left_path, right_path = self.ar[index]

        img = Image.open(left_path)
        side_img = Image.open(right_path)
        image_pair = self.transform(img, side_img)

        return image_pair[0], image_pair[1]
        
    def __len__(self):
        return len(self.ar)

    def __str__(self):
        return 'KITTI_stereo'


if __name__ == '__main__':
    ds = PairKitti_noise(path='./', set_type='train')
    ds = DataLoader(dataset=ds)
    for data in ds:
        img, cor_img, idx, _ = data
        print(img.shape, idx)
    print(len(ds))
