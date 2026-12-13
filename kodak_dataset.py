from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import os

class Kodak24(Dataset):
    def __init__(self, root = './Kodak24/'):
        super().__init__()

        self.root = root
        self.picture_list = self.get_files()
        print(self.picture_list)
        self.length = len(self.picture_list)

    def get_files(self):
        kodak_list = os.listdir(self.root)
        return kodak_list
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, index):
        image = Image.open(self.root + self.picture_list[index]).convert("RGB")
        totensor = transforms.ToTensor()
        image = totensor(image)

        return image,image
