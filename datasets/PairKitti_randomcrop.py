from random import random
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F


class PairKitti(Dataset):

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
            self.transform = transforms.Compose([transforms.ToTensor(), transforms.RandomCrop((128,256)),
                transforms.RandomHorizontalFlip(p=0.5),transforms.RandomVerticalFlip(p=0.5)])
            
        elif set_type == 'test' or set_type == 'val':
            self.transform = transforms.Compose([transforms.ToTensor()])
            
    def __getitem__(self, index):
        left_path, right_path = self.ar[index]

        img = Image.open(left_path)
        side_img = Image.open(right_path)
        
        image_list = [img, side_img]
        frames = np.concatenate([np.asarray(image) for image in image_list], axis=-1)
        image_pair = torch.chunk(self.transform(frames), 2)

        return image_pair[0], image_pair[1]
        
    def __len__(self):
        return len(self.ar)

    def __str__(self):
        return 'KITTI_stereo'


if __name__ == '__main__':
    ds = PairKitti(path='./', set_type='train')
    ds = DataLoader(dataset=ds)
    for data in ds:
        img, cor_img, idx, _ = data
        print(img.shape, idx)
    print(len(ds))
