import xarray as xr
import numpy as np
import torch
import torch
from torch.utils import data
from skimage.transform import rescale
import torch.nn.functional as F

import os
new_directory = './'
os.chdir(new_directory)
os.getcwd()



from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, folder_path, 
                 n_files=3, 
                 mode='last',
                 max_items=None):
        """
        Initialize the dataset by loading only a subset of files
        and optionally limiting the total number of items (e.g. years).

        Args:
            folder_path (str): Path to the folder containing .pth files.
            n_files (int): How many files to load from the folder 
                           (ignored if mode='all').
            mode (str): 'first', 'last', or 'all'.
            max_items (int): If not None, limit the total number of data points
                             from the selected files to at most this value.
        """
        self.folder_path = folder_path
        self.max_items = max_items

        # Gather all .pth files
        all_file_names = [
            f for f in os.listdir(folder_path) if f.endswith('.pth')
        ]
        
        all_file_names.sort()

        if mode == 'first':
            selected_file_names = all_file_names[:n_files]
        elif mode == 'last':
            selected_file_names = all_file_names[-n_files:]
        elif mode == 'all':
            selected_file_names = all_file_names  # Load all files
        else:
            raise ValueError("mode must be 'first', 'last', or 'all'.")

        self.file_paths = [os.path.join(folder_path, f) for f in selected_file_names]
        self.element_counts = self._calculate_element_counts()

        self.cumulative_counts = self._calculate_cumulative_counts()
        self.current_file_data = None
        self.current_file_index = -1

    def _calculate_element_counts(self):
        """
        Calculate the number of elements in each of the selected files,
        optionally respecting self.max_items to limit total.

        Returns:
            list[int]: A list with the number of elements in each file 
                       (possibly reduced for the last partial file if max_items is set).
        """
        element_counts = []
        total_so_far = 0
        
        for file_path in self.file_paths:
            data = torch.load(file_path, weights_only=True)
            num_in_file = len(data)

            if self.max_items is not None:
                can_take = self.max_items - total_so_far
                if can_take <= 0:
                    break
                elif can_take < num_in_file:
                    element_counts.append(can_take)
                    total_so_far += can_take
                    break  # Stop after partial
                else:
                    element_counts.append(num_in_file)
                    total_so_far += num_in_file
            else:
                element_counts.append(num_in_file)
        
        return element_counts

    def _calculate_cumulative_counts(self):
        """
        Compute cumulative sums of element counts to determine file boundaries.

        Returns:
            list[int]: Cumulative boundary indices for each file.
        """
        cumulative = [0]
        for count in self.element_counts:
            cumulative.append(cumulative[-1] + count)
        return cumulative

    def _load_file(self, file_index):
        """
        Load data from the specified file index if it's not already loaded.

        Args:
            file_index (int): Index of the file to load.

        Returns:
            Any: Data from the loaded file.
        """
        if self.current_file_index != file_index:
            file_path = self.file_paths[file_index]
            self.current_file_data = torch.load(file_path, weights_only=True)
            self.current_file_index = file_index
        return self.current_file_data

    def __getitem__(self, index):
        """
        Get the item at the specified index.

        Args:
            index (int): Index of the data item.

        Returns:
            Any: The data item at the specified index.
        """
        for file_index, (start, end) in enumerate(zip(self.cumulative_counts[:-1], 
                                                      self.cumulative_counts[1:])):
            if start <= index < end:
                file_data = self._load_file(file_index)
                local_index = index - start
                return file_data[local_index]
        
        raise IndexError("Index out of range")

    def __len__(self):
        """
        Return the total number of items in the dataset.

        Returns:
            int: Total number of items in the dataset.
        """
        return self.cumulative_counts[-1]





### Dataloader original units (with fw/bw trafo) GFDL ssp585 after QM ###

class GFDL_P_Dataset_64_ssp_2015_2100_original_unit_after_QM(torch.utils.data.Dataset):

    def __init__(self, path="./data/pr_QDM_GFDL_ssp585_r1i1p1f1_original_units_2015_2100.pth"):
        self.size_x = 64
        self.size_y = 64
    

        self.era5_path = path
        self.era5 = None

        # from LR ERA5 (to match embedding alignment)
        self.mean=0.37070283
        self.std=0.39181525
        self.min_value = -0.9461164
        self.max_value = 5.897021

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return torch.tensor(self.era5[index, :, :]).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return self.era5[:,0,0].shape[0]

    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array


    def fw_trafo(self, x):
        """
        Forward transformation: Convert original values into a normalized range of [-1, 1].
        This function reverses the steps in the inverse transformation.
        """
        x = x + 1
        x = np.log10(x)
        x = (x - self.mean) / self.std                         # Undo mean and std scaling
        x = (x - self.min_value) / (self.max_value - self.min_value)  # Undo scaling to [0, 1]
        x = x * 2 - 1                                          # Scale from [0,1] to [-1,1]
        return x

    def bw_trafo(self, x):
        """
        Inverse transformation: Convert normalized [-1, 1] data back to original units.
        """
        x = (x + 1) / 2
        x = x * (self.max_value - self.min_value) + self.min_value
        x = x * self.std
        x = x + self.mean
        x = 10 ** x
        x -= 1
        return x

### Dataloader original units GFDL ssp585 before QM ###
class GFDL_P_Dataset_64_ssp_2015_2100_original_unit_before_QM(torch.utils.data.Dataset):

    def __init__(self, stage):
        self.size_x = 64
        self.size_y = 64
    
        self.splits = {
                "train":  ("2015-01-01", "2100-12-31"),      
                "valid":  ("2011-01-01", "2014-12-01"),  ### mistake everywhere 2014-12-31
                "1950_2014":   ("1950-01-01", "2014-12-01"),
                "ssp370":  ("2015-01-01", "2100-12-31"),
                "2081_2100":  ("2081-01-01", "2100-12-31"),}

        self.era5_path = "./data/pr_day_GFDL-ESM4_ssp585_r1i1p1f1_gr1_2015_2100.nc"

        self.stage = stage
        # 1. load the data and transform it to mm/h
        self.era5 = self.load_era5_data()

        self.era5 = self.era5.sel(time=slice(self.splits[self.stage][0],self.splits[self.stage][1]))
        print("dataset size",self.era5.values.shape)
        self.num_samples = len(self.era5.time.values)
        

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None).pr*24*3600
        return era5


    def __getitem__(self, index):   
        x = torch.from_numpy(self.era5[index,26:90,216:267].values)
        flipped_x = torch.flip(x, dims=(0, 1))
        gfdl = torch.flip(flipped_x, dims=[1])
        
        gfdl_rescale = np.zeros((64, 64))
        gfdl_rescale = rescale(gfdl, scale=(1, 1.25), anti_aliasing=False)
        
        return torch.tensor(gfdl_rescale).float().unsqueeze(0)
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array





### QM of 1995-2014 gfdl ###

class GFDL_P_Dataset_64_1995_2014_original_unit_after_QM(torch.utils.data.Dataset):

    def __init__(self, path="./data/QDM_GFDL_1995_2014_original_units.pth"):
        self.size_x = 64
        self.size_y = 64
        self.era5_path = path
        
        self.era5 = None

        # from LR ERA5 (to match embedding alignment)
        self.mean=0.37070283
        self.std=0.39181525
        self.min_value = -0.9461164
        self.max_value = 5.897021
    
    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return torch.tensor(self.era5[index, :, :]).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return self.era5[:,0,0].shape[0]

    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array


    def fw_trafo(self, x):
        """
        Forward transformation: Convert original values into a normalized range of [-1, 1].
        This function reverses the steps in the inverse transformation.
        """
        # Reverse the inverse transformation:
        #   Inverse: x = ((x + 1)/2 * (max - min) + min) * std + mean
        # Forward:
        x = x + 1
        x = np.log10(x)
        x = (x - self.mean) / self.std                         # Undo mean and std scaling
        x = (x - self.min_value) / (self.max_value - self.min_value)  # Undo scaling to [0, 1]
        x = x * 2 - 1                                          # Scale from [0,1] to [-1,1]
        return x

    def bw_trafo(self, x):
        """
        Inverse transformation: Convert normalized [-1, 1] data back to original units.
        """
        x = (x + 1) / 2
        x = x * (self.max_value - self.min_value) + self.min_value
        x = x * self.std
        x = x + self.mean
        x = 10 ** x
        x = x - 1
        return x



# # QM then bi-linear downscale GFDL - validation   (part of embedding )


class QM_GFDL_LR_Dataset_256(torch.utils.data.Dataset):
    """
    GFDL Dataset that applies ERA5-based normalization and 
    provides an inverse transform for physical interpretation.
    """
    STATS = {
        "mean": 0.37070283,
        "std": 0.39181525,
        "min": -0.9461164,
        "max": 5.897021 }

    def __init__(self, path='data/QM_gfdl_lr_64_training_dataset.pth', target_size=256):
        self.path = path
        self.target_size = target_size
        
        # 1. Load raw data (assumed to be mm/day)
        raw_data = torch.load(self.path,weights_only=True).cpu()
        self.data = self.transform_to_latent(raw_data)
        

    @classmethod
    def transform_to_latent(cls, x):
        """Map physical units (mm/day) to transformed latent space [-1, 1]"""
        if torch.is_tensor(x):
            x = x.numpy()
        # Log-transform
        x = np.log10(x + 1)
        # Standardize using ERA5 stats
        x = (x - cls.STATS["mean"]) / cls.STATS["std"]
        # Min-Max scale to [-1, 1]
        x = (x - cls.STATS["min"]) / (cls.STATS["max"] - cls.STATS["min"])
        x = x * 2 - 1
        
        return torch.from_numpy(x).float()

    @classmethod
    def inverse_transform(cls, x):
        """Map latent space [-1, 1] back to physical units (mm/day)"""
        # 1. Revert Min-Max scaling
        x = (x + 1) / 2
        x = x * (cls.STATS["max"] - cls.STATS["min"]) + cls.STATS["min"]
        # 2. Revert Standardization
        x = (x * cls.STATS["std"]) + cls.STATS["mean"]
        # 3. Revert Log-transform
        x = (10 ** x) - 1
        # Clamp to 0 to prevent negative precipitation artifacts
        return torch.clamp(x, min=0)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        x = self.data[index].unsqueeze(0).unsqueeze(0)
        x = F.interpolate(x, size=(self.target_size, self.target_size), mode='bilinear', align_corners=False)
        return x.squeeze(0)
        

# # GFDL LR to 256

class gfdl_eval_256(data.Dataset):
    def __init__(self, stage):
    
        self.splits = {
            "train":  ("1992-01-01", "2011-01-01"), 
            "valid": ("2011-01-01", "2014-12-01"),  
            "1950_2014": ("1950-01-01", "2014-12-31"),
            "1995_2014": ("1995-01-01", "2014-12-31"),
        }

        self.era5_path = "./data/256_gfdl_1950_2014.nc"
        
        self.stage = stage
        self.era5 = None

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None)
        era5 = era5.sel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return torch.unsqueeze(torch.tensor(self.era5.pr.values[index, :, :]), 0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)
    
    def inverse_dwd_trafo(self, transformed_data):
        mean=0.3138951
        std=0.35952568
        min_value=-0.8730812
        max_value= 6.3121753
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


# # GFDL LR 64

class gfdl_eval(data.Dataset): # this function automatically give 64x64
    def __init__(self, stage):
    
        self.splits = {
            "train":  ("1992-01-01", "2011-01-01"), 
            "valid": ("2011-01-01", "2014-12-01"),  
            "1950_2014": ("1950-01-01", "2014-12-31"),
            "1995_2014": ("1995-01-01", "2014-12-31"),
        }

        self.era5_path = "./data/gfdl_1950_2014.nc"
        
        self.stage = stage
        self.era5 = None

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None)
        era5 = era5.sel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return torch.unsqueeze(torch.tensor(self.era5.pr.values[index, :, :]), 0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)
    
    def inverse_dwd_trafo(self, transformed_data):
        mean=0.3138951
        std=0.35952568
        min_value=-0.8730812
        max_value= 6.3121753
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


# # ERA5 LR to 1d 256

class era5_upscaled_1d_256(data.Dataset):
    def __init__(self, stage):
        self.splits = {
            "train":  ("1992-01-01", "2011-01-01"),      
            "valid":  ("2011-01-02", "2014-12-01"),  
            "test":   (6939, 10226),
        }
        self.era5_path = "./data/era5_upscaled_1d_256_1992_2014.nc"
        self.stage = stage
        self.era5 = None

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None)
        era5 = era5.sel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return torch.unsqueeze(torch.tensor(self.era5.pr.values[index, :, :]), 0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)
    
    def inverse_dwd_trafo(self, transformed_data):
        mean=0.37070283
        std=0.39181525
        min_value=-0.9461164
        max_value= 5.897021
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


# # ERA5 HR at 0.25 256s

class era5_0_25d_256(data.Dataset):
    def __init__(self, stage):
        self.splits = { "train":  ("1992-01-01", "2011-01-01"),      
                        "valid":  ("2011-01-02", "2014-12-01"),  
                        "test":   ("1992-01-01", "2014-12-01"),
                        "all":   ("1995-01-01", "2014-12-01"),
                        "95_14":  ("1995-01-01", "2014-12-31")}

        self.era5_path = "./data/era5_0_25d_256_1992_2014.nc"
        self.stage = stage
        self.era5 = None

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None)
        era5 = era5.sel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return torch.unsqueeze(torch.tensor(self.era5.pr.values[index, :, :]), 0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)
        
    def inverse_dwd_trafo(self, transformed_data):
        mean=0.3700341
        std=0.39072984
        min_value=-0.9470331
        max_value= 6.000293
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


# # dataloader for DM-corrected GFDL 

class SR_BC_GFDL_Dataset_256(torch.utils.data.Dataset):
    """ 
    first load original era5 data at 64x64 (1d) to get mean,std,min,max to do reverse trafo on bias corr. gfdl data
    do inverse trafo with the statisics of era5.. bc data should be similar to era5
    """
    ## data dim = mm/day 
    def __init__(self, path='data/HR_BC_GFDL_dataset.pth'):
        self.path = path

        self.hr_bc_gfdl = torch.load(self.path)
        print("dataset size",self.hr_bc_gfdl.shape)
        self.num_samples = self.hr_bc_gfdl.shape[0]

    def __getitem__(self, index):   
        x = self.hr_bc_gfdl[index]
        return x
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples



def dwd_rv_rainrate_transform_no_clip(raw):
    x = raw.copy()
    x += 1                           
    x = np.log10(x, out=x)
    mu = np.mean(x)
    std = np.std(x)
    x -= mu       
    x /= std
    return x, mu, std

    
    


# Needed for QDM (ERA5 at LR)

class ERA5_P_0_25_to_1_Dataset(torch.utils.data.Dataset):

    def __init__(self, stage):
        self.size_x = 64
        self.size_y = 64
    
        self.splits = {
                "train":  ("1992-01-01", "2011-01-01"),      
                "valid":  ("2011-01-01", "2014-12-01"),  
                "all":  ("1992-01-01", "2014-12-01"),  
                "95_14":  ("1995-01-01", "2014-12-31"),  
                "test":   (6939, 10226),}

        self.era5_path = "data/model_data/era5_daymean_1992_2014.nc"
        
        self.stage = stage
        # 1. load the data and transform it to mm/h
        self.era5 = self.load_era5_data()

        
        # 4. log trafo with threshold + smoothing + Normalize the data m=0, std=1        
        self.era5.values, self.mean, self.std = dwd_rv_rainrate_transform_no_clip(self.era5.values)
        
        # 5. trafo to [-1,1]
        min_value = self.era5.values.min()
        max_value = self.era5.values.max()
        self.min_value = min_value
        self.max_value = max_value
        self.era5.values = (self.era5.values - min_value) / (max_value - min_value)  
        self.era5.values = self.era5.values * 2 - 1 

        self.era5 = self.era5.sel(time=slice(self.splits[self.stage][0],self.splits[self.stage][1]))
        print("dataset size",self.era5.values.shape)
        self.num_samples = len(self.era5.time.values)
        

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None).tp*1000*24 #bc data was m/h 
                                                                    #-> averaged still m/h -> *1000/24 = mm/day
        #print("era5", type(era5),era5.shape)
        resized_era5 = []

        for i in range(era5.shape[0]):
            original_image = era5[i, :, :]
            resized_era5_ = original_image[::4,:][:,::4]
            resized_era5.append(resized_era5_)

        resized_era5_data = np.stack(resized_era5)
        
        resized_era5_da = xr.DataArray(resized_era5_data, dims=('time', 'x', 'y'), coords={'time': era5.time})
        resized_era5_da.attrs = era5.attrs  # Copy attributes
        
    
        print("era5", type(era5),resized_era5_da.shape)
        return resized_era5_da #era5
    
    
    def get_mean_std(self):
        print("mean:",self.mean)
        print("std:",self.std)
        print("min:",self.min_value)
        print("max:",self.max_value)
        return self.mean, self.std, self.min_value, self.max_value
        

    def __getitem__(self, index):   
        x = torch.from_numpy(self.era5.isel(time=index).values)[:self.size_x,:self.size_y].float().unsqueeze(0)
        return x 
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array
    
    def inverse_dwd_trafo(self, transformed_data):
        mean=self.mean
        std=self.std 
        min_value=self.min_value
        max_value=self.max_value
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        # Inverse standardization
        x *= std
        x += mean
        # Inverse log 
        x = 10 ** x
        x -=1
        return x




class load_dataset(data.Dataset):
    def __init__(self, stage, path, batch_size=1,):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all":  (0, 16425),
            "ssp370":  (0, 31390),
            "last10y":  (27740, 31390),
            "first25y": (0, 9450),
            "first30y": (0, 10950),
            "first40y": (0, 14600),
            "last25yssp": (21900, 31350),
            "last25yhist": (6975, 16425),
        }
        self.era5_path = path
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = torch.load(self.era5_path, weights_only=True)
        era5 = era5[self.splits[self.stage][0]: self.splits[self.stage][1]]
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5[index]
        era5_array = era5_slice
        return era5_array

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5)

    def collate_fn(self, batch):
        return torch.stack(batch)
from torch.utils.data import  DataLoader






#### GMD ####


class GFDL_P_Dataset_64_1992_2014_asia(torch.utils.data.Dataset):
    """ from 2010-2014
    Data has lon-resolution: 1.25d, lat-resolution 1d , 
    lat, lon dimension: 26:90,216:267 (64,51) -> data spans the same region on the globe as era5
    data is interpolated to 64,64 pixels -> 1x1 degree
    
    * load in cm & obs data (mm/day)
    * transform the data to mm/h and clip it between [0,128]
    * quantize the data to 1/32
    * log trafo with threshold + smoothing + Normalize the data m=0, std=1     
    * bring data to [-1,1]
    """
    ## data dim = mm/day 
    def __init__(self, stage):
        self.size_x = 64
        self.size_y = 64
    
        self.splits = {
                "train":  ("1992-01-01", "2011-01-01"),      
                "valid":  ("2011-01-01", "2014-12-01"), 
                "1950_2014":   ("1950-01-01", "2014-12-31"),
                "1992_2014":   ("1992-01-01", "2014-12-31"),}
        
        #self.era5_path = "data/model_data/pr_day_GFDL-ESM4_historical_r1i1p1f1_gr1_19500101-20141231_full_time.nc"
        self.era5_path = "./model_data/pr_day_GFDL-ESM4_historical_r1i1p1f1_gr1_19500101-20141231_full_time.nc"
        
        self.stage = stage
        # 1. load the data and transform it to mm/h
        self.era5 = self.load_era5_data()
    
        self.era5.values, self.mean, self.std = dwd_rv_rainrate_transform_no_clip(self.era5.values)
        
        
        # 5. trafo to [-1,1]
        self.min_value = self.era5.values.min()
        self.max_value = self.era5.values.max()
        self.era5.values = (self.era5.values - self.min_value) / (self.max_value - self.min_value)  
        self.era5.values = self.era5.values * 2 - 1 

        self.era5 = self.era5.sel(time=slice(self.splits[self.stage][0],self.splits[self.stage][1]))
        print("dataset size",self.era5.values.shape)
        self.num_samples = len(self.era5.time.values)
        

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None).pr*24*3600
            
        return era5
    
    
    def get_mean_std(self):
        print("mean:",self.mean)
        print("std:",self.std)
        print("min:",self.min_value)
        print("max:",self.max_value)
        return self.mean, self.std, self.min_value, self.max_value
        

    def __getitem__(self, index):   
         # Index the data for Central Asia
        #print("x.shape",self.era5.values.shape)
        #x = torch.from_numpy(self.era5[index, 91:155, 27:78].values)
        x = torch.from_numpy(self.era5[index, :,:].values) 
        #print("x.shape",x.shape)
        flipped_x = torch.flip(x, dims=(0, 1))
        #print("x.shape",flipped_x.shape)
        gfdl = torch.flip(flipped_x, dims=[1])
        #print("x.shape",gfdl.shape)
        
        gfdl_rescale = np.zeros((64, 64))
        gfdl_rescale = rescale(gfdl, scale=(1, 1.25), anti_aliasing=False)
        #print("gfdl_rescale.shape",gfdl_rescale.shape)
        gfdl_rescale = gfdl_rescale[25:89, 42:106]
        return torch.tensor(gfdl_rescale).float().unsqueeze(0)
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array
    def inverse_dwd_trafo(self, transformed_data):
        mean=self.mean
        std=self.std 
        min_value=self.min_value
        max_value=self.max_value
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        # Inverse standardization
        x *= std
        x += mean
        # Inverse log 
        x = 10 ** x
        x -=1
        return x


class ERA5_pr_Dataset_asia(torch.utils.data.Dataset):

    def __init__(self, stage, downsample=True, upsample=False):
        self.size_x = 64
        self.size_y = 64
    
        self.splits = {
                "train":  ("1992-01-01", "2011-01-01"),  
                "train_long":  ("1980-01-01", "2011-01-01"),
                "test_long":  ("2017-01-01", "2020-01-01"),
                "valid":  ("2011-01-01", "2014-12-01"),  
                "all":  ("1992-01-01", "2014-12-01"),  
                "test":   (6939, 10226),}

        self.era5_path =  "./data/era5_daily_total_precipitation_1950_2022.nc"
        
        self.stage = stage
        self.downsample = downsample
        self.upsample = upsample
        
        # 1. load the data and transform it to mm/h
        self.era5 = self.load_era5_data()
        
        # 4. log trafo with threshold + smoothing + Normalize the data m=0, std=1        
        self.era5.values, self.mean, self.std = dwd_rv_rainrate_transform_no_clip(self.era5.values)
        
        # 5. trafo to [-1,1]
        min_value = self.era5.values.min()
        max_value = self.era5.values.max()
        self.min_value = min_value
        self.max_value = max_value
        self.era5.values = (self.era5.values - min_value) / (max_value - min_value)  
        self.era5.values = self.era5.values * 2 - 1 

        self.era5 = self.era5.sel(time=slice(self.splits[self.stage][0],self.splits[self.stage][1]))
        print("dataset size",self.era5.values.shape)
        self.num_samples = len(self.era5.time.values)
        

    def load_era5_data(self):
        # 1. Open the dataset using lazy loading. 
        era5_lazy = xr.open_dataset(self.era5_path, chunks={'time': 100}).precipitation
    
        # 2. Select the geographical region of interest 
        region_lazy = era5_lazy.isel(
            latitude=slice(102, 358), 
            longitude=slice(168, 424))
                
        # 3. Downsample the data.
        if self.downsample:
            print("Downsampling data to 1 degree via subsampling...")
            downsampled_lazy = region_lazy.isel(
                latitude=slice(None, None, 4), 
                longitude=slice(None, None, 4))
        else:
            print("Skipping downsampling, using full resolution for the region.")
            downsampled_lazy = region_lazy
    
        # 4. Load the data into memory.
        era5_computed = downsampled_lazy.compute()
        print(f"Shape after compute: {era5_computed.shape}")
    
        # 5. Apply bilinear upsampling if requested.
        if self.upsample:
            print("Applying 4x bilinear upsampling...")
            era5_numpy = era5_computed.values
            era5_tensor = torch.from_numpy(era5_numpy).float().unsqueeze(1)
            
            upsampled_tensor = F.interpolate(
                era5_tensor,
                scale_factor=4,
                mode='bilinear',
                align_corners=False)
            
            upsampled_numpy = upsampled_tensor.squeeze(1).numpy()
            print(f"Shape after bilinear upsampling: {upsampled_numpy.shape}")
            
            processed_data = xr.DataArray(
                upsampled_numpy,
                dims=['time', 'latitude', 'longitude'],
                coords={'time': era5_computed.time}
            )
        else:
            processed_data = era5_computed
            
        print(f"Final data shape: {processed_data.shape}")
        return processed_data
    
    
    def get_mean_std(self):
        print("mean:",self.mean)
        print("std:",self.std)
        print("min:",self.min_value)
        print("max:",self.max_value)
        return self.mean, self.std, self.min_value, self.max_value
        

    def __getitem__(self, index):   
        x = torch.from_numpy(self.era5.isel(time=index).values).float().unsqueeze(0)
        return x 
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array
    
    def inverse_dwd_trafo(self, transformed_data):
        mean=self.mean
        std=self.std 
        min_value=self.min_value
        max_value=self.max_value
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        # Inverse standardization
        x *= std
        x += mean
        # Inverse log 
        x = 10 ** x
        x -=1
        return x





class QM_gfdl_asia(torch.utils.data.Dataset):

    def __init__(self, path="./data/pr_asia_QDM_GFDL_2011_2014_original_units.pth"):
        self.size_x = 64
        self.size_y = 64
        
        self.path = path
        self.era5_qm = torch.load(self.path).cpu().numpy()
        
        self.era5_qm, self.mean_qm, self.std_qm, self.min_value_qm,self.max_value_qm = self.dwd_rv_rainrate_transform_no_clip_new_era5_proc(self.era5_qm)
        

        self.era5_qm = (self.era5_qm - self.min_value_qm) / (self.max_value_qm - self.min_value_qm)  
        self.era5_qm = self.era5_qm * 2 - 1 
        self.era5_qm = torch.tensor(self.era5_qm)
        
        print("datasets size",self.era5_qm.shape)
        self.num_samples = self.era5_qm.shape[0]
        
    def dwd_rv_rainrate_transform_no_clip_new_era5_proc(self, raw, mu=0.26917705,std=0.38535944,
                                                    min_v=-0.6986098, max_v=6.9537477):

        # this is from LR ERA5 (mean,std,min,max)  (as QM was fit to match lr gfdl to lr era5 )
        # 1. qm 2. trafo qm with its own mu,std,min,max 3. trafo qm back with lr era 5  , 4. US
        x = raw.copy()
        x += 1
        x = np.log10(x, out=x)
        x -= mu       
        x /= std

        return x, mu, std, min_v, max_v
    
    def get_mean_std(self):
        print("mean:",self.mean_qm)
        print("std:",self.std_qm)
        print("min:",self.min_value_qm)
        print("max:",self.max_value_qm)
        return self.mean_qm, self.std_qm, self.min_value_qm, self.max_value_qm
        

    def __getitem__(self, index):   
        x = self.era5_qm[index].unsqueeze(0)
        return x 
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].cpu().numpy()#[0]
        return data_array
    
    def inverse_dwd_trafo(self, transformed_data):
        #"""
        mean=self.mean_qm
        std=self.std_qm
        min_value=self.min_value_qm
        max_value=self.max_value_qm
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x




class MPI_Dataset_64_1992_2014(torch.utils.data.Dataset):

    ## data dim = mm/day 
    def __init__(self, stage):
        self.size_x = 64
        self.size_y = 64
    
        self.splits = {
                "train":  ("1992-01-01", "2011-01-01"),      
                "valid":  ("2011-01-01", "2014-12-01"),  
                "1950_2014":   ("1950-01-01", "2014-12-31"),
                "1992_2014":   ("1992-01-01", "2014-12-31"),}
        
        self.era5_path = "./data/pr_1degree_day_MPI-ESM1-2-HR_historical_r1i1p1f1_gn_1979_2014.nc"

        
        self.stage = stage
        # 1. load the data and transform it to mm/h
        self.era5 = self.load_era5_data()
    

        self.era5.values, self.mean, self.std = dwd_rv_rainrate_transform_no_clip(self.era5.values)
        
        
        # 5. trafo to [-1,1]
        self.min_value = self.era5.values.min()
        self.max_value = self.era5.values.max()
        self.era5.values = (self.era5.values - self.min_value) / (self.max_value - self.min_value)  
        self.era5.values = self.era5.values * 2 - 1 

        self.era5 = self.era5.sel(time=slice(self.splits[self.stage][0],self.splits[self.stage][1]))
        print("dataset size",self.era5.values.shape)
        self.num_samples = len(self.era5.time.values)
        

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path, cache=True, chunks=None).pr*24*3600
            
        return era5
    
    
    def get_mean_std(self):
        print("mean:",self.mean)
        print("std:",self.std)
        print("min:",self.min_value)
        print("max:",self.max_value)
        return self.mean, self.std, self.min_value, self.max_value
        

    def __getitem__(self, index):   
        x = torch.from_numpy(self.era5[index, 90:154, 270:334].values) 
        
        return torch.tensor(x).float().unsqueeze(0)
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
   
    def inverse_dwd_trafo(self, transformed_data):
        mean=self.mean
        std=self.std 
        min_value=self.min_value
        max_value=self.max_value
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        # Inverse standardization
        x *= std
        x += mean
        # Inverse log 
        x = 10 ** x
        x -=1
        return x



class QM_MPI_Dataset(torch.utils.data.Dataset):

    def __init__(self, path="./data/pr_QDM_MPI_2011_2014_original_units.pth"):
        self.size_x = 64
        self.size_y = 64
        
        self.path = path
        self.era5_qm = torch.load(self.path).cpu().numpy()
        
        self.era5_qm, self.mean_qm, self.std_qm, self.min_value_qm,self.max_value_qm = self.dwd_rv_rainrate_transform_no_clip_new_era5_proc(self.era5_qm)
        

        self.era5_qm = (self.era5_qm - self.min_value_qm) / (self.max_value_qm - self.min_value_qm)  
        self.era5_qm = self.era5_qm * 2 - 1 
        self.era5_qm = torch.tensor(self.era5_qm)
        
        print("datasets size",self.era5_qm.shape)
        self.num_samples = self.era5_qm.shape[0]
        
    def dwd_rv_rainrate_transform_no_clip_new_era5_proc(self, raw, mu=0.37070283,std=0.39181525,
                                                    min_v=-0.9461164, max_v=5.897021):
        
        # this is from LR ERA5 (mean,std,min,max)  (as QM was fit to match lr gfdl to lr era5 )
        # 1. qm 2. trafo qm with its own mu,std,min,max 3. trafo qm back with lr era 5  , 4. US
        x = raw.copy()
        x += 1
        x = np.log10(x, out=x)
        x -= mu       
        x /= std

        return x, mu, std, min_v, max_v
    
    def get_mean_std(self):
        print("mean:",self.mean_qm)
        print("std:",self.std_qm)
        print("min:",self.min_value_qm)
        print("max:",self.max_value_qm)
        return self.mean_qm, self.std_qm, self.min_value_qm, self.max_value_qm
        

    def __getitem__(self, index):   
        x = self.era5_qm[index].unsqueeze(0)
        return x 
    
    def size(self):
        return self.num_samples
    
    def __len__(self):
        return self.num_samples
    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].cpu().numpy()#[0]
        return data_array
    
    def inverse_dwd_trafo(self, transformed_data):
        #"""
        mean=self.mean_qm
        std=self.std_qm
        min_value=self.min_value_qm
        max_value=self.max_value_qm
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


# Benchmark QDM-GFDL at 256x256 original units 
class GFDL_load_QDM_benchmark_1995_2014_original_unit(torch.utils.data.Dataset):

    def __init__(self):
        self.size_x = 256
        self.size_y = 256
    
        self.era5_path = "./data/QDM_GFDL_benchmark_1995_2014.pth"
        
        self.era5 = None

        # from LR ERA5 (to match embedding alignment)
        self.mean=0.3700341
        self.std=0.39072984
        self.min_value = -0.9470331
        self.max_value = 6.000293

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return torch.tensor(self.era5[index, :, :]).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = torch.load(self.era5_path)
        return self.era5[:,0,0].shape[0]

    
    def data(self):
        data_array = np.zeros((self.num_samples, self.size_x, self.size_y))
        for i in range(len(self)):
            data_array[i] = self[i].numpy()[0]
        return data_array


    def fw_trafo(self, x):
        """
        Forward transformation: Convert original values into a normalized range of [-1, 1].
        This function reverses the steps in the inverse transformation.
        """
        # Reverse the inverse transformation:
        #   Inverse: x = ((x + 1)/2 * (max - min) + min) * std + mean
        # Forward:
        x = x + 1
        x = np.log10(x)
        x = (x - self.mean) / self.std                         # Undo mean and std scaling
        x = (x - self.min_value) / (self.max_value - self.min_value)  # Undo scaling to [0, 1]
        x = x * 2 - 1                                          # Scale from [0,1] to [-1,1]
        return x

    def bw_trafo(self, x):
        """
        Inverse transformation: Convert normalized [-1, 1] data back to original units.
        """
        x = (x + 1) / 2
        x = x * (self.max_value - self.min_value) + self.min_value
        x = x * self.std
        x = x + self.mean
        x = 10 ** x
        x = x - 1
        return x
    







class QM_GFDL_Ablation_Dataset(data.Dataset):
    def __init__(self, path='data/QM_gfdl_lr_64_training_dataset.pth', mode='z_only'):
        """
        Args:
            path (str): Path to the .pth file containing raw mm/day data.
            mode (str): 'z_only', 'log_z', or 'full_trafo'.
        """
        self.path = path
        self.mode = mode
        self.raw_data = torch.load(self.path).cpu()
                
        # Log-Space Stats (Matches ERA5 training logic)
        self.stats = {
            'mean': 0.37070283,
            'std': 0.39181525,
            'min': -0.9461164,
            'max': 5.897021
        }
        
        # Raw Data Stats (Matches the corrected ERA5 loader)
        self.raw_stats = {
            'mean': 2.8162586, 
            'std': 5.4474081
        }
        
        print(f"GFDL Dataset loaded. Mode: {self.mode}. Raw shape: {self.raw_data.shape}")

    def __getitem__(self, index):
        raw = self.raw_data[index].unsqueeze(0).unsqueeze(0) 
        raw = F.interpolate(raw, scale_factor=4, mode='bilinear').squeeze(0)
        
        if self.mode == 'z_only':
            # (raw - mean) / std
            x = (raw - self.raw_stats['mean']) / (self.raw_stats['std'])
            
        elif self.mode == 'log_z':
            # Log transform + Standardize
            log_x = torch.log10(raw + 1)
            x = (log_x - self.stats['mean']) / self.stats['std']
            
        else: # 'full_trafo'
            # Log + Z-score + Rescale to [-1, 1]
            log_x = torch.log10(raw + 1)
            z = (log_x - self.stats['mean']) / self.stats['std']
            x = (z - self.stats['min']) / (self.stats['max'] - self.stats['min'])
            x = x * 2 - 1
        
        return x

    def __len__(self):
        return self.raw_data.shape[0]
    


class Era5AblationDataset(data.Dataset):
    def __init__(self, stage, resolution='0.25d', mode='z_only'):
        self.stage = stage
        self.mode = mode
        
        # Paths and Global Statistics
        if resolution == '0.25d':
            self.path = "./data/era5_0_25d_256_1992_2014.nc"
            # Stats for Log-Transformed Data
            self.stats = {'mean': 0.37003, 'std': 0.39073, 'min': -0.94703, 'max': 6.00029}
            # Stats for Raw mm/day Data
            self.raw_stats = {'mean': 2.9870631, 'std': 6.2261557}
        else: # 1d
            self.path = "./data/era5_upscaled_1d_256_1992_2014.nc"
            # Stats for Log-Transformed Data
            self.stats = {'mean': 0.37070, 'std': 0.39182, 'min': -0.94612, 'max': 5.89702}
            # Stats for Raw mm/day Data
            self.raw_stats = {'mean': 2.8162739, 'std': 5.4475326}

        self.splits = {
            "train": ("1992-01-01", "2011-01-01"),
            "valid": ("2011-01-02", "2014-12-01"),
            "all":  ("1992-01-01", "2014-12-01")
        }
        
        self.era5 = None

    def load_data(self):
        ds = xr.open_dataset(self.path, cache=True, chunks=None)
        return ds.sel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))

    def decompress_to_raw(self, x):
        """
        Maps back to raw units (mm/day).
        """
        x = (x + 1) / 2
        x = x * (self.stats['max'] - self.stats['min']) + self.stats['min']
        x = (x * self.stats['std']) + self.stats['mean']
        x = (10 ** x) - 1
        return torch.clamp(x, min=0)

    def invert_to_raw(self, x):
        """
        Inference Utility: Maps model output (z-score) back to mm/day.
        """
        if self.mode == 'z_only':
            # Reverse: raw = (z * std) + mean
            return torch.clamp((x * self.raw_stats['std']) + self.raw_stats['mean'], min=0)
            
        if self.mode == 'log_z':
            # Reverse Z-score
            x = (x * self.stats['std']) + self.stats['mean']
            # Reverse Log10
            return torch.clamp((10 ** x) - 1, min=0)

        # For 'full_trafo'
        return self.decompress_to_raw(x)

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_data()
        
        val = torch.tensor(self.era5.pr.values[index, :, :]).unsqueeze(0)

        #If mode is 'full_trafo', return as is.
        if self.mode == 'full_trafo':
            return val

        #For other modes, we map back to raw mm/day first.
        raw = self.decompress_to_raw(val)

        if self.mode == 'z_only':
            return (raw - self.raw_stats['mean']) / self.raw_stats['std']
        
        if self.mode == 'log_z':
            log_x = torch.log10(raw + 1)
            return (log_x - self.stats['mean']) / self.stats['std']

        return val

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_data()
        return len(self.era5.time)