import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class FacadesDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.images = os.listdir(root_dir)
        self.transform = transforms.Compose([
            transforms.Resize((256, 512)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        image = Image.open(img_path)

        image = self.transform(image)
        input_img = image[:, :, :256]
        target_img = image[:, :, 256:]

        return input_img, target_img